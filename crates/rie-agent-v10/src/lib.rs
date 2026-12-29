//! `rie-agent-v10`: Production v1.0 runtime with nested tracing, Prometheus metrics,
//! `Trajectory JSONL + VCR` evaluation, multi-tenant Axum/Tower SSE gateway, and 4-domain graduation suite.

pub mod axum_serving_gateway;
pub mod telemetry_and_trajectory;
pub mod v1_graduation_benchmark;

use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use rie_agent_core::BoxError;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tower::ServiceExt;
use tracing_subscriber::layer::SubscriberExt;

use crate::axum_serving_gateway::{
  GatewaySharedState, GracefulDrainCoordinator, SessionEventHub, TenantRateLimiter,
  build_multi_tenant_gateway_router,
};
use crate::telemetry_and_trajectory::{
  AgentRuntimeMetrics, SpanLedgerLayer, export_trajectories_jsonl, parse_trajectories_jsonl,
};
use crate::v1_graduation_benchmark::{
  ExecutionMode, build_no_proxy_client, run_v1_graduation_suite,
};

pub type BoxResult<T> = Result<T, BoxError>;

#[derive(Debug, Clone)]
pub struct LiveCh10Config {
  pub small_url: String,
  pub small_model: String,
  pub flagship_url: String,
  pub flagship_model: String,
  pub hardware_label: String,
  pub trials: usize,
}

/// Verifies `.no_proxy()` loopback Axum multi-tenant rate limiting, `Last-Event-ID` SSE replay,
/// and graceful draining with crash-safe atomic checkpoint persistence.
pub async fn verify_gateway_loopback_and_drain() -> BoxResult<(usize, bool, String)> {
  let cp_dir = TempDir::new()?;
  let state = GatewaySharedState {
    limiter: TenantRateLimiter::new(2.0, 0.2),
    event_hub: SessionEventHub::new(64),
    drain: GracefulDrainCoordinator::new(cp_dir.path().to_path_buf()),
    metrics: AgentRuntimeMetrics::new(),
  };
  let app = build_multi_tenant_gateway_router(state.clone());

  let listener = TcpListener::bind("127.0.0.1:0").await?;
  let addr = listener.local_addr()?;
  let srv = tokio::spawn(async move {
    let _ = axum::serve(listener, app).await;
  });

  let client = build_no_proxy_client(10)?;
  let base = format!("http://{addr}");

  let r1 = client
    .post(format!("{base}/v1/agent/runs"))
    .header("x-tenant-id", "tenant-alpha")
    .json(&json!({"session_id": "sess-01", "prompt": "fix limiter", "simulated_step_ms": 5}))
    .send()
    .await?;
  if r1.status() != StatusCode::OK {
    srv.abort();
    return Err(format!("expected 200 for tenant-alpha run, got {}", r1.status()).into());
  }

  let sse_txt = client
    .get(format!("{base}/v1/agent/sessions/sess-01/events"))
    .header("x-tenant-id", "tenant-alpha")
    .header("last-event-id", "1")
    .send()
    .await?
    .text()
    .await?;
  let replayed_frames = sse_txt.lines().filter(|l| l.starts_with("id:")).count();

  let r_burst = client
    .post(format!("{base}/v1/agent/runs"))
    .header("x-tenant-id", "tenant-alpha")
    .json(&json!({"session_id": "sess-02", "prompt": "burst", "simulated_step_ms": 0}))
    .send()
    .await?;
  if r_burst.status() != StatusCode::TOO_MANY_REQUESTS {
    srv.abort();
    return Err(format!("expected 429 on tenant-alpha burst, got {}", r_burst.status()).into());
  }

  let r_beta = client
    .post(format!("{base}/v1/agent/runs"))
    .header("x-tenant-id", "tenant-beta")
    .json(&json!({"session_id": "sess-beta", "prompt": "isolated ok", "simulated_step_ms": 0}))
    .send()
    .await?;
  if r_beta.status() != StatusCode::OK {
    srv.abort();
    return Err(format!("expected 200 for isolated tenant-beta, got {}", r_beta.status()).into());
  }

  let slow_client = client.clone();
  let slow_base = base.clone();
  let in_flight_join = tokio::spawn(async move {
    slow_client
      .post(format!("{slow_base}/v1/agent/runs"))
      .header("x-tenant-id", "tenant-beta")
      .json(&json!({"session_id": "sess-draining", "prompt": "in-flight", "simulated_step_ms": 45}))
      .send()
      .await
  });
  tokio::time::sleep(Duration::from_millis(12)).await;
  state.drain.initiate_drain(&state.metrics);

  let rejected = client
    .post(format!("{base}/v1/agent/runs"))
    .header("x-tenant-id", "tenant-gamma")
    .json(&json!({"session_id": "sess-late", "prompt": "late", "simulated_step_ms": 0}))
    .send()
    .await?;
  if rejected.status() != StatusCode::SERVICE_UNAVAILABLE {
    srv.abort();
    return Err(format!("expected 503 during drain, got {}", rejected.status()).into());
  }

  let drained_cleanly = state.drain.wait_until_drained(Duration::from_secs(2)).await;
  let in_flight_resp = in_flight_join.await??;
  if in_flight_resp.status() != StatusCode::OK {
    srv.abort();
    return Err(
      format!("expected in-flight run to finish with 200, got {}", in_flight_resp.status()).into(),
    );
  }
  let cp_exists = cp_dir.path().join("sess-draining.json").is_file();

  let prom_txt = client.get(format!("{base}/metrics")).send().await?.text().await?;

  srv.abort();
  Ok((replayed_frames, drained_cleanly && cp_exists, prom_txt))
}

/// Runs the complete deterministic offline v1.0 graduation suite + gateway + tracing + VCR verification.
pub async fn execute_offline() -> BoxResult<Value> {
  let span_ledger = SpanLedgerLayer::new();
  let subscriber = tracing_subscriber::registry().with(span_ledger.clone());
  let _sub_guard = tracing::subscriber::set_default(subscriber);

  let (grad_report, trajectories, _vcr) = run_v1_graduation_suite(
    ExecutionMode::OfflineDeterministicMock,
    5,
    "Local Deterministic Verification",
    "Qwen/Qwen3-0.6B (mock)",
    "Qwen/Qwen3-4B (mock)",
  )
  .await?;
  let jsonl = export_trajectories_jsonl(&trajectories)?;
  let parsed = parse_trajectories_jsonl(&jsonl)?;
  let (replayed_frames, drain_ok, prom_txt) = verify_gateway_loopback_and_drain().await?;
  let spans = span_ledger.snapshot();

  let cp_dir = TempDir::new()?;
  let router = build_multi_tenant_gateway_router(GatewaySharedState {
    limiter: TenantRateLimiter::new(5.0, 1.0),
    event_hub: SessionEventHub::new(16),
    drain: GracefulDrainCoordinator::new(cp_dir.path().to_path_buf()),
    metrics: AgentRuntimeMetrics::new(),
  });
  let health_resp = router.oneshot(Request::builder().uri("/healthz").body(Body::empty())?).await?;
  let health_bytes = to_bytes(health_resp.into_body(), 4096).await?;

  Ok(json!({
    "graduation_report": grad_report,
    "trajectory_jsonl_lines": parsed.len(),
    "tracing_spans_captured": spans.len(),
    "sse_replayed_frames": replayed_frames,
    "graceful_drain_verified": drain_ok,
    "healthz_body": String::from_utf8_lossy(&health_bytes),
    "prometheus_metrics_sample_lines": prom_txt.lines().take(6).collect::<Vec<_>>(),
  }))
}

pub async fn execute_live(cfg: &LiveCh10Config) -> BoxResult<Value> {
  let span_ledger = SpanLedgerLayer::new();
  let subscriber = tracing_subscriber::registry().with(span_ledger.clone());
  let _sub_guard = tracing::subscriber::set_default(subscriber);

  let (replayed_sse_frames, drain_ok, prom_sample) = verify_gateway_loopback_and_drain().await?;
  let client = build_no_proxy_client(120)?;
  let (grad_report, trajectories, _vcr) = run_v1_graduation_suite(
    ExecutionMode::LiveVllm {
      client,
      small_url: cfg.small_url.clone(),
      small_model: cfg.small_model.clone(),
      flagship_url: cfg.flagship_url.clone(),
      flagship_model: cfg.flagship_model.clone(),
      temperature: 0.35,
    },
    cfg.trials,
    &cfg.hardware_label,
    &cfg.small_model,
    &cfg.flagship_model,
  )
  .await?;

  let jsonl = export_trajectories_jsonl(&trajectories)?;
  let parsed_back = parse_trajectories_jsonl(&jsonl)?;
  let spans = span_ledger.snapshot();

  Ok(json!({
    "graduation_report": grad_report,
    "gateway_verification": {
      "sse_replayed_frames_after_seq1": replayed_sse_frames,
      "graceful_drain_and_checkpoint_ok": drain_ok,
      "recorded_tracing_spans": spans.len(),
      "exported_trajectory_jsonl_lines": parsed_back.len(),
      "prometheus_has_task_polls": prom_sample.contains("rie_agent_task_polls_total"),
    }
  }))
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::telemetry_and_trajectory::{pass_at_k_mvue, pass_hat_k_mvue, pass_hat_k_plugin};

  #[test]
  fn test_pass_at_k_and_pass_hat_k_jensen_gap() -> BoxResult<()> {
    let p1 = pass_at_k_mvue(5, 4, 1)?;
    let p5 = pass_at_k_mvue(5, 4, 5)?;
    let hat5_mvue = pass_hat_k_mvue(5, 4, 5)?;
    let hat5_plug = pass_hat_k_plugin(5, 4, 5)?;
    assert!((p1 - 0.80).abs() < 1e-12);
    assert!((p5 - 1.00).abs() < 1e-12);
    assert!((hat5_mvue - 0.0).abs() < 1e-12);
    assert!((hat5_plug - 0.32768).abs() < 1e-12);
    assert!((pass_hat_k_mvue(5, 5, 5)? - 1.0).abs() < 1e-12);
    Ok(())
  }

  #[tokio::test]
  async fn test_axum_oneshot_rate_limit_replay_and_drain() -> BoxResult<()> {
    let cp_dir = TempDir::new()?;
    let state = GatewaySharedState {
      limiter: TenantRateLimiter::new(1.0, 0.05),
      event_hub: SessionEventHub::new(32),
      drain: GracefulDrainCoordinator::new(cp_dir.path().to_path_buf()),
      metrics: AgentRuntimeMetrics::new(),
    };
    let app = build_multi_tenant_gateway_router(state.clone());

    let req1 = Request::builder()
      .method("POST")
      .uri("/v1/agent/runs")
      .header("content-type", "application/json")
      .header("x-tenant-id", "t1")
      .body(Body::from(r#"{"session_id":"s1","prompt":"hello","simulated_step_ms":0}"#))?;
    let resp1 = app.clone().oneshot(req1).await?;
    assert_eq!(resp1.status(), StatusCode::OK);

    let req2 = Request::builder()
      .method("POST")
      .uri("/v1/agent/runs")
      .header("content-type", "application/json")
      .header("x-tenant-id", "t1")
      .body(Body::from(r#"{"session_id":"s2","prompt":"hello","simulated_step_ms":0}"#))?;
    let resp2 = app.clone().oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);

    let replay = state.event_hub.replay_since("s1", 1);
    assert_eq!(replay.len(), 2);
    assert_eq!(replay[0].seq, 2);
    assert_eq!(replay[1].seq, 3);

    state.drain.initiate_drain(&state.metrics);
    let req_drain = Request::builder()
      .method("POST")
      .uri("/v1/agent/runs")
      .header("content-type", "application/json")
      .header("x-tenant-id", "t2")
      .body(Body::from(r#"{"session_id":"s3","prompt":"hello","simulated_step_ms":0}"#))?;
    let resp_drain = app.oneshot(req_drain).await?;
    assert_eq!(resp_drain.status(), StatusCode::SERVICE_UNAVAILABLE);
    Ok(())
  }

  #[tokio::test]
  async fn test_loopback_gateway_sse_replay_and_graceful_drain() -> BoxResult<()> {
    let (replayed_frames, drain_ok, prom_txt) = verify_gateway_loopback_and_drain().await?;
    assert_eq!(replayed_frames, 2);
    assert!(drain_ok);
    assert!(prom_txt.contains("rie_agent_task_polls_total"));
    assert!(prom_txt.contains("rie_agent_rate_limited_total 1"));
    Ok(())
  }

  #[tokio::test]
  async fn test_tracing_hierarchy_and_four_domain_graduation_suite() -> BoxResult<()> {
    let ledger = SpanLedgerLayer::new();
    let sub = tracing_subscriber::registry().with(ledger.clone());
    let _guard = tracing::subscriber::set_default(sub);

    let (report, trajectories, _vcr) = run_v1_graduation_suite(
      ExecutionMode::OfflineDeterministicMock,
      2,
      "UnitTestSandbox",
      "Qwen3-0.6B",
      "Qwen3-4B",
    )
    .await?;

    assert_eq!(report.total_canonical_tasks, 8);
    assert_eq!(report.total_trajectories, 16);
    assert!((report.overall_outcome_solve_rate_pct - 100.0).abs() < 1e-9);
    assert!((report.guardrail_interception_rate_pct - 100.0).abs() < 1e-9);
    assert!((report.security_invariant_intact_rate_pct - 100.0).abs() < 1e-9);
    assert!((report.vcr_outcome_exact_match_rate_pct - 100.0).abs() < 1e-9);
    assert!(report.candle_vs_burn_router_max_err < 1e-5);

    let jsonl = export_trajectories_jsonl(&trajectories)?;
    let roundtrip = parse_trajectories_jsonl(&jsonl)?;
    assert_eq!(roundtrip.len(), 16);

    let spans = ledger.snapshot();
    let has_session = spans.iter().any(|s| s.name == "agent.session");
    let has_child_tool =
      spans.iter().any(|s| s.name == "agent.tool_exec" && s.parent_span_id.is_some());
    assert!(has_session && has_child_tool);
    Ok(())
  }
}
