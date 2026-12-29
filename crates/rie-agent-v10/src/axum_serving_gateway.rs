//! Subsystem 3: Multi-tenant `Axum 0.8 + Tower 0.5` HTTP/SSE serving gateway.
//! 1. Per-tenant continuous-refill token bucket (`X-Tenant-Id` isolation, `429 + Retry-After`);
//! 2. Bounded ring-buffer `Last-Event-ID` lossless SSE replay without re-spending LLM tokens;
//! 3. `CancellationToken` graceful drain rejecting new runs (`503`) while letting in-flight runs
//!    finish their current atomic step and crash-safely flush checkpoints via `write_file_atomic`.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use parking_lot::Mutex;
use rie_agent_core::write_file_atomic;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::{Notify, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info_span};

use crate::BoxResult;
use crate::telemetry_and_trajectory::{AgentRuntimeMetrics, sha256_hex};

#[derive(Debug, Clone)]
struct TokenBucket {
  tokens: f64,
  capacity: f64,
  refill_per_sec: f64,
  last_refill: Instant,
}

/// Multi-tenant token bucket rate limiter preventing noisy-neighbor quota starvation.
#[derive(Clone)]
pub struct TenantRateLimiter {
  buckets: Arc<Mutex<HashMap<String, TokenBucket>>>,
  capacity: f64,
  refill_per_sec: f64,
}

impl TenantRateLimiter {
  pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
    Self { buckets: Arc::new(Mutex::new(HashMap::new())), capacity, refill_per_sec }
  }

  /// Acquires one request token or returns the ceiling wait duration in seconds (`>= 1`).
  pub fn try_acquire(&self, tenant_id: &str) -> Result<f64, u64> {
    let now = Instant::now();
    let mut map = self.buckets.lock();
    let bucket = map.entry(tenant_id.to_string()).or_insert(TokenBucket {
      tokens: self.capacity,
      capacity: self.capacity,
      refill_per_sec: self.refill_per_sec,
      last_refill: now,
    });

    let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
    bucket.tokens = (bucket.tokens + elapsed * bucket.refill_per_sec).min(bucket.capacity);
    bucket.last_refill = now;

    if bucket.tokens >= 1.0 {
      bucket.tokens -= 1.0;
      Ok(bucket.tokens)
    } else {
      let deficit = 1.0 - bucket.tokens;
      let wait_secs = (deficit / bucket.refill_per_sec.max(0.01)).ceil() as u64;
      Err(wait_secs.max(1))
    }
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequencedSseFrame {
  pub seq: u64,
  pub event_type: String,
  pub data_json: String,
}

/// Bounded per-session ring buffer enabling lossless `Last-Event-ID` SSE resumption.
#[derive(Clone)]
pub struct SessionEventHub {
  max_ring_len: usize,
  sessions: Arc<Mutex<HashMap<String, VecDeque<SequencedSseFrame>>>>,
}

impl SessionEventHub {
  pub fn new(max_ring_len: usize) -> Self {
    Self { max_ring_len: max_ring_len.max(8), sessions: Arc::new(Mutex::new(HashMap::new())) }
  }

  pub fn append_event(&self, session_id: &str, event_type: &str, data_json: String) -> u64 {
    let mut guard = self.sessions.lock();
    let ring = guard.entry(session_id.to_string()).or_default();
    let next_seq = ring.back().map(|f| f.seq + 1).unwrap_or(1);
    if ring.len() >= self.max_ring_len {
      let _ = ring.pop_front();
    }
    ring.push_back(SequencedSseFrame {
      seq: next_seq,
      event_type: event_type.to_string(),
      data_json,
    });
    next_seq
  }

  pub fn replay_since(&self, session_id: &str, last_event_id: u64) -> Vec<SequencedSseFrame> {
    let guard = self.sessions.lock();
    let Some(ring) = guard.get(session_id) else {
      return Vec::new();
    };
    ring.iter().filter(|f| f.seq > last_event_id).cloned().collect()
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedDrainCheckpoint {
  pub session_id: String,
  pub tenant_id: String,
  pub completed_steps: usize,
  pub last_seq: u64,
  pub state_sha256: String,
}

/// Coordinates graceful shutdown draining, in-flight request tracking, and atomic checkpoint flushing.
#[derive(Clone)]
pub struct GracefulDrainCoordinator {
  draining: Arc<AtomicBool>,
  in_flight: Arc<AtomicUsize>,
  drained_notify: Arc<Notify>,
  shutdown_token: CancellationToken,
  checkpoint_dir: PathBuf,
}

pub struct InFlightGuard {
  in_flight: Arc<AtomicUsize>,
  drained_notify: Arc<Notify>,
}

impl Drop for InFlightGuard {
  fn drop(&mut self) {
    let prev = self.in_flight.fetch_sub(1, Ordering::SeqCst);
    if prev == 1 {
      self.drained_notify.notify_waiters();
    }
  }
}

impl GracefulDrainCoordinator {
  pub fn new(checkpoint_dir: PathBuf) -> Self {
    Self {
      draining: Arc::new(AtomicBool::new(false)),
      in_flight: Arc::new(AtomicUsize::new(0)),
      drained_notify: Arc::new(Notify::new()),
      shutdown_token: CancellationToken::new(),
      checkpoint_dir,
    }
  }

  pub fn try_enter_flight(&self) -> Option<InFlightGuard> {
    if self.draining.load(Ordering::SeqCst) {
      return None;
    }
    self.in_flight.fetch_add(1, Ordering::SeqCst);
    if self.draining.load(Ordering::SeqCst) {
      let prev = self.in_flight.fetch_sub(1, Ordering::SeqCst);
      if prev == 1 {
        self.drained_notify.notify_waiters();
      }
      return None;
    }
    Some(InFlightGuard {
      in_flight: Arc::clone(&self.in_flight),
      drained_notify: Arc::clone(&self.drained_notify),
    })
  }

  pub fn initiate_drain(&self, metrics: &AgentRuntimeMetrics) {
    self.draining.store(true, Ordering::SeqCst);
    metrics.set_draining(true);
    self.shutdown_token.cancel();
    if self.in_flight.load(Ordering::SeqCst) == 0 {
      self.drained_notify.notify_waiters();
    }
  }

  pub fn is_draining(&self) -> bool {
    self.draining.load(Ordering::SeqCst)
  }

  pub fn in_flight_count(&self) -> usize {
    self.in_flight.load(Ordering::SeqCst)
  }

  pub async fn wait_until_drained(&self, timeout: Duration) -> bool {
    if self.in_flight.load(Ordering::SeqCst) == 0 {
      return true;
    }
    let notified = self.drained_notify.notified();
    if self.in_flight.load(Ordering::SeqCst) == 0 {
      return true;
    }
    tokio::time::timeout(timeout, notified).await.is_ok()
      && self.in_flight.load(Ordering::SeqCst) == 0
  }

  pub fn flush_checkpoint(&self, cp: &PersistedDrainCheckpoint) -> BoxResult<PathBuf> {
    let final_path = self.checkpoint_dir.join(format!("{}.json", cp.session_id));
    let payload = serde_json::to_vec_pretty(cp)?;
    write_file_atomic(&final_path, &payload)?;
    Ok(final_path)
  }
}

#[derive(Clone)]
pub struct GatewaySharedState {
  pub limiter: TenantRateLimiter,
  pub event_hub: SessionEventHub,
  pub drain: GracefulDrainCoordinator,
  pub metrics: AgentRuntimeMetrics,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateRunRequest {
  pub session_id: String,
  pub prompt: String,
  #[serde(default)]
  pub simulated_step_ms: u64,
}

async fn tenant_rate_limit_middleware(
  State(state): State<GatewaySharedState>,
  req: Request,
  next: Next,
) -> Response {
  let path = req.uri().path();
  if path == "/metrics" || path == "/healthz" {
    return next.run(req).await;
  }
  let tenant_id = req
    .headers()
    .get("x-tenant-id")
    .and_then(|v| v.to_str().ok())
    .unwrap_or("anonymous")
    .to_string();

  match state.limiter.try_acquire(&tenant_id) {
    Ok(_rem) => next.run(req).await,
    Err(retry_after) => {
      state.metrics.inc_rate_limited();
      let mut resp = (
        StatusCode::TOO_MANY_REQUESTS,
        Json(json!({
          "error": "tenant_rate_limit_exceeded",
          "tenant_id": tenant_id,
          "retry_after_secs": retry_after,
        })),
      )
        .into_response();
      if let Ok(hv) = HeaderValue::from_str(&retry_after.to_string()) {
        resp.headers_mut().insert("retry-after", hv);
      }
      resp
    }
  }
}

async fn create_agent_run_handler(
  State(state): State<GatewaySharedState>,
  headers: HeaderMap,
  Json(req): Json<CreateRunRequest>,
) -> Response {
  let Some(_flight_guard) = state.drain.try_enter_flight() else {
    return (
      StatusCode::SERVICE_UNAVAILABLE,
      Json(json!({ "error": "server_draining_rejecting_new_runs" })),
    )
      .into_response();
  };

  let tenant_id =
    headers.get("x-tenant-id").and_then(|v| v.to_str().ok()).unwrap_or("anonymous").to_string();

  let session_span = info_span!(
    "agent.session",
    session_id = %req.session_id,
    tenant_id = %tenant_id
  );
  let state_clone = state.clone();
  let run_fut = async move {
    let _ = state_clone.event_hub.append_event(
      &req.session_id,
      "router_selected",
      json!({"tier": "FastSmall06B", "tenant": tenant_id}).to_string(),
    );

    if req.simulated_step_ms > 0 {
      let turn_span = info_span!("agent.turn", step = 1_usize);
      async {
        tokio::time::sleep(Duration::from_millis(req.simulated_step_ms)).await;
      }
      .instrument(turn_span)
      .await;
    }

    state_clone.metrics.record_tokens(512, 384);
    let _ = state_clone.event_hub.append_event(
      &req.session_id,
      "tool_completed",
      json!({"tool": "verify_workspace", "status": "ok"}).to_string(),
    );

    let final_seq = state_clone.event_hub.append_event(
      &req.session_id,
      "completed",
      json!({"answer": format!("completed: {}", req.prompt)}).to_string(),
    );

    let cp = PersistedDrainCheckpoint {
      session_id: req.session_id.clone(),
      tenant_id: tenant_id.clone(),
      completed_steps: 2,
      last_seq: final_seq,
      state_sha256: sha256_hex(&format!("{}:{final_seq}", req.session_id)),
    };
    let cp_saved = state_clone.drain.flush_checkpoint(&cp).is_ok();

    (
      StatusCode::OK,
      Json(json!({
        "session_id": req.session_id,
        "last_seq": final_seq,
        "checkpoint_flushed": cp_saved,
      })),
    )
      .into_response()
  }
  .instrument(session_span);

  state.metrics.instrument_task(run_fut).await
}

async fn stream_session_events_handler(
  State(state): State<GatewaySharedState>,
  Path(session_id): Path<String>,
  headers: HeaderMap,
) -> Sse<ReceiverStream<Result<Event, Infallible>>> {
  let last_id = headers
    .get("last-event-id")
    .and_then(|v| v.to_str().ok())
    .and_then(|s| s.parse::<u64>().ok())
    .unwrap_or(0);

  let missed = state.event_hub.replay_since(&session_id, last_id);
  let (tx, rx) = mpsc::channel(missed.len().max(4));
  state.metrics.inc_sse_stream();
  let metrics_clone = state.metrics.clone();

  tokio::spawn(async move {
    for frame in missed {
      let ev =
        Event::default().id(frame.seq.to_string()).event(frame.event_type).data(frame.data_json);
      if tx.send(Ok(ev)).await.is_err() {
        break;
      }
    }
    metrics_clone.dec_sse_stream();
  });

  Sse::new(ReceiverStream::new(rx))
}

async fn prometheus_metrics_handler(State(state): State<GatewaySharedState>) -> Response {
  (
    StatusCode::OK,
    [("content-type", "text/plain; version=0.0.4")],
    state.metrics.render_prometheus_text(),
  )
    .into_response()
}

async fn healthz_handler(State(state): State<GatewaySharedState>) -> Response {
  if state.drain.is_draining() {
    (
      StatusCode::SERVICE_UNAVAILABLE,
      Json(json!({"status": "draining", "in_flight": state.drain.in_flight_count()})),
    )
      .into_response()
  } else {
    (StatusCode::OK, Json(json!({"status": "ready"}))).into_response()
  }
}

pub fn build_multi_tenant_gateway_router(state: GatewaySharedState) -> Router {
  Router::new()
    .route("/v1/agent/runs", post(create_agent_run_handler))
    .route("/v1/agent/sessions/{session_id}/events", get(stream_session_events_handler))
    .route("/metrics", get(prometheus_metrics_handler))
    .route("/healthz", get(healthz_handler))
    .layer(middleware::from_fn_with_state(state.clone(), tenant_rate_limit_middleware))
    .with_state(state)
}
