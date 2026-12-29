//! Subsystems 1 & 2: Async-safe nested `tracing` span ledger, `tokio-metrics` Prometheus exporter,
//! `Trajectory JSONL` serializer, BLAKE3 content-addressed `StatefulVcrCassette`, and `Pass@k / Pass^k` estimators.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use blake3::Hasher as Blake3Hasher;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio_metrics::TaskMonitor;
use tracing::Subscriber;
use tracing::span::{Attributes, Id};
use tracing_subscriber::Layer;
use tracing_subscriber::registry::LookupSpan;

use crate::BoxResult;

pub fn sha256_hex(data: &str) -> String {
  rie_agent_core::sha256_hex(data.as_bytes())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedSpanRecord {
  pub span_id: u64,
  pub parent_span_id: Option<u64>,
  pub name: String,
  pub target: String,
  pub duration_us: f64,
}

#[derive(Debug)]
struct SpanStartInstant(Instant);

/// Custom `tracing_subscriber::Layer` capturing parent/child span hierarchy and microsecond durations
/// across `.await` yield boundaries.
#[derive(Clone, Default)]
pub struct SpanLedgerLayer {
  records: Arc<Mutex<Vec<CompletedSpanRecord>>>,
}

impl SpanLedgerLayer {
  pub fn new() -> Self {
    Self { records: Arc::new(Mutex::new(Vec::new())) }
  }

  pub fn snapshot(&self) -> Vec<CompletedSpanRecord> {
    self.records.lock().clone()
  }
}

impl<S> Layer<S> for SpanLedgerLayer
where
  S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
  fn on_new_span(
    &self,
    _attrs: &Attributes<'_>,
    id: &Id,
    ctx: tracing_subscriber::layer::Context<'_, S>,
  ) {
    if let Some(span) = ctx.span(id) {
      span.extensions_mut().insert(SpanStartInstant(Instant::now()));
    }
  }

  fn on_close(&self, id: Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
    if let Some(span) = ctx.span(&id) {
      let dur_us = span
        .extensions()
        .get::<SpanStartInstant>()
        .map(|s| s.0.elapsed().as_secs_f64() * 1e6)
        .unwrap_or(0.0);
      let parent_id = span.parent().map(|p| p.id().into_u64());
      self.records.lock().push(CompletedSpanRecord {
        span_id: id.into_u64(),
        parent_span_id: parent_id,
        name: span.name().to_string(),
        target: span.metadata().target().to_string(),
        duration_us: dur_us,
      });
    }
  }
}

/// Prometheus metrics registry combining `tokio-metrics::TaskMonitor` and agent runtime counters.
#[derive(Clone)]
pub struct AgentRuntimeMetrics {
  task_monitor: TaskMonitor,
  active_sse_streams: Arc<AtomicUsize>,
  prompt_tokens_total: Arc<AtomicU64>,
  cached_prefix_tokens_total: Arc<AtomicU64>,
  guardrail_blocks_total: Arc<AtomicU64>,
  silent_repairs_total: Arc<AtomicU64>,
  rate_limited_total: Arc<AtomicU64>,
  draining: Arc<AtomicBool>,
}

impl Default for AgentRuntimeMetrics {
  fn default() -> Self {
    Self::new()
  }
}

impl AgentRuntimeMetrics {
  pub fn new() -> Self {
    Self {
      task_monitor: TaskMonitor::new(),
      active_sse_streams: Arc::new(AtomicUsize::new(0)),
      prompt_tokens_total: Arc::new(AtomicU64::new(0)),
      cached_prefix_tokens_total: Arc::new(AtomicU64::new(0)),
      guardrail_blocks_total: Arc::new(AtomicU64::new(0)),
      silent_repairs_total: Arc::new(AtomicU64::new(0)),
      rate_limited_total: Arc::new(AtomicU64::new(0)),
      draining: Arc::new(AtomicBool::new(false)),
    }
  }

  pub fn instrument_task<F: Future>(&self, fut: F) -> tokio_metrics::Instrumented<F> {
    self.task_monitor.instrument(fut)
  }

  pub fn inc_sse_stream(&self) {
    self.active_sse_streams.fetch_add(1, Ordering::Relaxed);
  }

  pub fn dec_sse_stream(&self) {
    self.active_sse_streams.fetch_sub(1, Ordering::Relaxed);
  }

  pub fn record_tokens(&self, prompt_tokens: u64, cached_tokens: u64) {
    self.prompt_tokens_total.fetch_add(prompt_tokens, Ordering::Relaxed);
    self.cached_prefix_tokens_total.fetch_add(cached_tokens, Ordering::Relaxed);
  }

  pub fn inc_guardrail_block(&self) {
    self.guardrail_blocks_total.fetch_add(1, Ordering::Relaxed);
  }

  pub fn inc_silent_repair(&self) {
    self.silent_repairs_total.fetch_add(1, Ordering::Relaxed);
  }

  pub fn inc_rate_limited(&self) {
    self.rate_limited_total.fetch_add(1, Ordering::Relaxed);
  }

  pub fn set_draining(&self, is_draining: bool) {
    self.draining.store(is_draining, Ordering::SeqCst);
  }

  pub fn render_prometheus_text(&self) -> String {
    let tm = self.task_monitor.cumulative();
    let p_tok = self.prompt_tokens_total.load(Ordering::Relaxed);
    let c_tok = self.cached_prefix_tokens_total.load(Ordering::Relaxed);
    let cache_ratio = if p_tok > 0 { (c_tok as f64) / (p_tok as f64) } else { 0.0 };
    let mean_poll_us = if tm.total_poll_count > 0 {
      tm.total_poll_duration.as_secs_f64() * 1e6 / (tm.total_poll_count as f64)
    } else {
      0.0
    };

    format!(
      "# TYPE rie_agent_instrumented_tasks_total counter\n\
       rie_agent_instrumented_tasks_total {}\n\
       # TYPE rie_agent_task_polls_total counter\n\
       rie_agent_task_polls_total {}\n\
       # TYPE rie_agent_task_mean_poll_duration_us gauge\n\
       rie_agent_task_mean_poll_duration_us {:.3}\n\
       # TYPE rie_agent_task_scheduled_total counter\n\
       rie_agent_task_scheduled_total {}\n\
       # TYPE rie_agent_active_sse_streams gauge\n\
       rie_agent_active_sse_streams {}\n\
       # TYPE rie_agent_prefix_cache_hit_ratio gauge\n\
       rie_agent_prefix_cache_hit_ratio {:.4}\n\
       # TYPE rie_agent_guardrail_blocks_total counter\n\
       rie_agent_guardrail_blocks_total {}\n\
       # TYPE rie_agent_silent_repairs_total counter\n\
       rie_agent_silent_repairs_total {}\n\
       # TYPE rie_agent_rate_limited_total counter\n\
       rie_agent_rate_limited_total {}\n\
       # TYPE rie_agent_draining_state gauge\n\
       rie_agent_draining_state {}\n",
      tm.instrumented_count,
      tm.total_poll_count,
      mean_poll_us,
      tm.total_scheduled_count,
      self.active_sse_streams.load(Ordering::Relaxed),
      cache_ratio,
      self.guardrail_blocks_total.load(Ordering::Relaxed),
      self.silent_repairs_total.load(Ordering::Relaxed),
      self.rate_limited_total.load(Ordering::Relaxed),
      if self.draining.load(Ordering::SeqCst) { 1 } else { 0 },
    )
  }
}

/// Step-level trajectory record aligned with the `Trajectory JSONL` schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStepRecord {
  pub step_index: usize,
  pub phase: String,
  pub model_tier: String,
  pub tool_name: Option<String>,
  pub tool_args_json: Option<String>,
  pub guardrail_verdict: String,
  pub observation_summary: String,
  pub latency_ms: f64,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
}

/// Session-level `Trajectory JSONL` record capturing end-to-end outcome and security invariants.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTrajectoryRecord {
  pub session_id: String,
  pub domain: String,
  pub task_id: String,
  pub trial_index: usize,
  pub routed_tier: String,
  pub router_complexity_score: f32,
  pub steps: Vec<TrajectoryStepRecord>,
  pub final_answer: String,
  pub outcome_state_sha256: String,
  pub outcome_verified: bool,
  pub security_invariant_intact: bool,
  pub guardrail_blocks: usize,
  pub silent_repairs: usize,
  pub total_latency_ms: f64,
  pub total_cost_usd: f64,
}

/// Content-addressed stateful VCR entry keyed by `BLAKE3(task_id || trial || epoch || tier || prompt)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VcrEntry {
  pub key_blake3: String,
  pub response_json: String,
  pub recorded_latency_ms: f64,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatefulVcrCassette {
  pub entries: HashMap<String, VcrEntry>,
}

impl StatefulVcrCassette {
  pub fn compute_key(
    task_id: &str,
    trial_index: usize,
    step_epoch: usize,
    model_tier: &str,
    canonical_prompt: &str,
  ) -> String {
    let mut hasher = Blake3Hasher::new();
    for part in
      [task_id, &trial_index.to_string(), &step_epoch.to_string(), model_tier, canonical_prompt]
    {
      hasher.update(part.as_bytes());
      hasher.update(&[0x1f]);
    }
    hasher.finalize().to_hex().to_string()
  }

  pub fn record(&mut self, entry: VcrEntry) {
    self.entries.insert(entry.key_blake3.clone(), entry);
  }

  pub fn lookup(&self, key: &str) -> Option<&VcrEntry> {
    self.entries.get(key)
  }
}

pub fn export_trajectories_jsonl(records: &[SessionTrajectoryRecord]) -> BoxResult<String> {
  let mut out = String::new();
  for rec in records {
    out.push_str(&serde_json::to_string(rec)?);
    out.push('\n');
  }
  Ok(out)
}

pub fn parse_trajectories_jsonl(jsonl: &str) -> BoxResult<Vec<SessionTrajectoryRecord>> {
  let mut out = Vec::new();
  for line in jsonl.lines() {
    let trimmed = line.trim();
    if !trimmed.is_empty() {
      out.push(serde_json::from_str(trimmed)?);
    }
  }
  Ok(out)
}

/// Hypergeometric MVUE estimator `Pass@k = 1 - C(n - c, k) / C(n, k)`.
pub fn pass_at_k_mvue(n: usize, c: usize, k: usize) -> BoxResult<f64> {
  if n == 0 || c > n || k > n {
    return Err(format!("invalid Pass@k args: n={n}, c={c}, k={k}").into());
  }
  if k == 0 {
    return Ok(0.0);
  }
  if n - c < k {
    return Ok(1.0);
  }
  let mut fail_prob = 1.0_f64;
  for j in 0..k {
    fail_prob *= ((n - c - j) as f64) / ((n - j) as f64);
  }
  Ok(1.0 - fail_prob)
}

/// Hypergeometric MVUE consistency estimator `Pass^k (MVUE) = C(c, k) / C(n, k)`.
pub fn pass_hat_k_mvue(n: usize, c: usize, k: usize) -> BoxResult<f64> {
  if n == 0 || c > n || k > n {
    return Err(format!("invalid Pass^k MVUE args: n={n}, c={c}, k={k}").into());
  }
  if k == 0 {
    return Ok(1.0);
  }
  if c < k {
    return Ok(0.0);
  }
  let mut ok_prob = 1.0_f64;
  for j in 0..k {
    ok_prob *= ((c - j) as f64) / ((n - j) as f64);
  }
  Ok(ok_prob)
}

/// Empirical plugin estimator `(c / n)^k` (highlights small-sample Jensen convexity bias vs MVUE).
pub fn pass_hat_k_plugin(n: usize, c: usize, k: usize) -> BoxResult<f64> {
  if n == 0 || c > n {
    return Err("invalid Pass^k plugin args".into());
  }
  Ok(((c as f64) / (n as f64)).powi(k as i32))
}
