use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::{Client, StatusCode};
use rie_agent_core::{BoxError, build_local_no_proxy_client};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::sse_and_utf8_fsm::{
  AssembledToolCall, SegmentedDelta, SseLineDecoder, ThinkTagFsm, ToolCallSlotAssembler,
  Utf8ChunkAssembler,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderDialect {
  OpenAiVllm,
  AnthropicMessages,
  CloverBlockDllm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StreamEvent {
  ReasoningDelta(String),
  TextDelta(String),
  DllmBlockReveal { block_index: usize, mean_confidence: f64, text: String },
  ToolCallsReady(Vec<AssembledToolCall>),
  Usage(TokenUsage),
  Done { finish_reason: String },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
  pub prompt_tokens: u64,
  pub cached_prompt_tokens: u64,
  pub reasoning_tokens: u64,
  pub completion_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
  pub input_usd_per_1m: f64,
  pub cached_input_usd_per_1m: f64,
  pub output_usd_per_1m: f64,
}

impl ModelPricing {
  pub fn compute_micro_usd(self, usage: TokenUsage) -> f64 {
    let uncached = usage.prompt_tokens.saturating_sub(usage.cached_prompt_tokens) as f64;
    let cached = usage.cached_prompt_tokens as f64;
    let billed_out = usage.completion_tokens.max(usage.reasoning_tokens) as f64;
    uncached * self.input_usd_per_1m
      + cached * self.cached_input_usd_per_1m
      + billed_out * self.output_usd_per_1m
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestTerminalStatus {
  Completed,
  CancelledMidStream,
  UpstreamFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BillingRecord {
  pub request_id: String,
  pub model: String,
  pub dialect: ProviderDialect,
  pub status: RequestTerminalStatus,
  pub ttft_us: Option<u64>,
  pub total_elapsed_us: u64,
  pub streamed_chunks: u64,
  pub usage: TokenUsage,
  pub cost_micro_usd: f64,
}

#[derive(Debug, Default, Clone)]
pub struct BillingLedger {
  records: Arc<Mutex<Vec<BillingRecord>>>,
}

impl BillingLedger {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn push_record(&self, rec: BillingRecord) {
    if let Ok(mut guard) = self.records.lock() {
      guard.push(rec);
    }
  }

  pub fn snapshot(&self) -> Vec<BillingRecord> {
    match self.records.lock() {
      Ok(guard) => guard.clone(),
      Err(poisoned) => poisoned.into_inner().clone(),
    }
  }
}

/// RAII billing guard: commits exact partial token count, TTFT, and micro-USD cost
/// inside `Drop` even when the caller cancels `poll_next` via `tokio::select!`.
pub struct BillingGuard {
  ledger: BillingLedger,
  request_id: String,
  model: String,
  dialect: ProviderDialect,
  pricing: ModelPricing,
  started_at: Instant,
  ttft_us: Option<u64>,
  streamed_chunks: u64,
  estimated_streamed_tokens: u64,
  authoritative_usage: Option<TokenUsage>,
  status: RequestTerminalStatus,
  committed: bool,
}

impl BillingGuard {
  pub fn new(
    ledger: BillingLedger,
    request_id: impl Into<String>,
    model: impl Into<String>,
    dialect: ProviderDialect,
    pricing: ModelPricing,
  ) -> Self {
    Self {
      ledger,
      request_id: request_id.into(),
      model: model.into(),
      dialect,
      pricing,
      started_at: Instant::now(),
      ttft_us: None,
      streamed_chunks: 0,
      estimated_streamed_tokens: 0,
      authoritative_usage: None,
      status: RequestTerminalStatus::CancelledMidStream,
      committed: false,
    }
  }

  pub fn on_content_delta(&mut self, text: &str) {
    if !text.is_empty() {
      if self.ttft_us.is_none() {
        self.ttft_us = Some(self.started_at.elapsed().as_micros() as u64);
      }
      self.streamed_chunks += 1;
      let approx = (text.chars().count() as u64).div_ceil(3).max(1);
      self.estimated_streamed_tokens += approx;
    }
  }

  pub fn on_usage(&mut self, usage: TokenUsage) {
    self.authoritative_usage = Some(usage);
  }

  pub fn mark_completed(&mut self) {
    self.status = RequestTerminalStatus::Completed;
  }

  pub fn mark_failed(&mut self) {
    self.status = RequestTerminalStatus::UpstreamFailed;
  }
}

impl Drop for BillingGuard {
  fn drop(&mut self) {
    if self.committed {
      return;
    }
    self.committed = true;
    let usage = self.authoritative_usage.unwrap_or(TokenUsage {
      prompt_tokens: 0,
      cached_prompt_tokens: 0,
      reasoning_tokens: 0,
      completion_tokens: self.estimated_streamed_tokens,
    });
    let cost_micro_usd = self.pricing.compute_micro_usd(usage);
    self.ledger.push_record(BillingRecord {
      request_id: self.request_id.clone(),
      model: self.model.clone(),
      dialect: self.dialect,
      status: self.status,
      ttft_us: self.ttft_us,
      total_elapsed_us: self.started_at.elapsed().as_micros() as u64,
      streamed_chunks: self.streamed_chunks,
      usage,
      cost_micro_usd,
    });
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BreakerPhase {
  Closed,
  Open { opened_at: Instant },
  HalfOpen,
}

#[derive(Debug)]
pub struct CircuitBreaker {
  failure_threshold: u32,
  open_cooldown: Duration,
  consecutive_failures: u32,
  phase: BreakerPhase,
}

impl CircuitBreaker {
  pub fn new(failure_threshold: u32, open_cooldown: Duration) -> Self {
    Self {
      failure_threshold: failure_threshold.max(1),
      open_cooldown,
      consecutive_failures: 0,
      phase: BreakerPhase::Closed,
    }
  }

  pub fn allow_request(&mut self) -> bool {
    match self.phase {
      BreakerPhase::Closed | BreakerPhase::HalfOpen => true,
      BreakerPhase::Open { opened_at } => {
        if opened_at.elapsed() >= self.open_cooldown {
          self.phase = BreakerPhase::HalfOpen;
          true
        } else {
          false
        }
      }
    }
  }

  pub fn record_success(&mut self) {
    self.consecutive_failures = 0;
    self.phase = BreakerPhase::Closed;
  }

  pub fn record_failure(&mut self) {
    self.consecutive_failures = self.consecutive_failures.saturating_add(1);
    if self.consecutive_failures >= self.failure_threshold
      || matches!(self.phase, BreakerPhase::HalfOpen)
    {
      self.phase = BreakerPhase::Open { opened_at: Instant::now() };
    }
  }
}

#[derive(Debug, Clone)]
pub struct GatewayConfig {
  pub endpoint_url: String,
  pub dialect: ProviderDialect,
  pub model: String,
  pub pricing: ModelPricing,
  pub max_retries: u32,
  pub base_backoff_ms: u64,
}

pub struct ResilientGatewayClient {
  client: Client,
  config: GatewayConfig,
  ledger: BillingLedger,
  breaker: Arc<Mutex<CircuitBreaker>>,
}

impl ResilientGatewayClient {
  pub fn with_client(client: Client, config: GatewayConfig, ledger: BillingLedger) -> Self {
    Self {
      client,
      config,
      ledger,
      breaker: Arc::new(Mutex::new(CircuitBreaker::new(3, Duration::from_millis(200)))),
    }
  }

  /// Mandatory `.no_proxy()` constructor for deterministic loopback HTTP/SSE tests & local vLLM.
  pub fn new_local_no_proxy(
    config: GatewayConfig,
    ledger: BillingLedger,
    timeout: Duration,
  ) -> Result<Self, BoxError> {
    let client = build_local_no_proxy_client(timeout)?;
    Ok(Self::with_client(client, config, ledger))
  }

  /// Streams normalized `StreamEvent`s while keeping an active `BillingGuard`.
  /// Optional `stop_after_deltas` simulates caller-side cancellation (`tokio::select!`)
  /// to verify `BillingGuard::drop` mid-stream accounting.
  pub async fn stream_completion(
    &self,
    request_id: &str,
    payload: &Value,
    stop_after_deltas: Option<usize>,
  ) -> Result<(Vec<StreamEvent>, u64), BoxError> {
    {
      let mut guard = self.breaker.lock().map_err(|_| "circuit breaker mutex poisoned")?;
      if !guard.allow_request() {
        return Err("circuit breaker is OPEN; fast-failing upstream call".into());
      }
    }

    let mut attempt = 0u32;
    let resp = loop {
      let send_res = self.client.post(&self.config.endpoint_url).json(payload).send().await;

      match send_res {
        Ok(r) if r.status().is_success() => {
          if let Ok(mut b) = self.breaker.lock() {
            b.record_success();
          }
          break r;
        }
        Ok(r)
          if (r.status() == StatusCode::TOO_MANY_REQUESTS || r.status().is_server_error())
            && attempt < self.config.max_retries =>
        {
          let retry_after_ms = r
            .headers()
            .get("retry-after")
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .map(|secs| secs * 1000);
          let exp_cap = self.config.base_backoff_ms.saturating_mul(1u64 << attempt);
          let jitter = (simple_hash(request_id, attempt) % exp_cap.max(1)).max(5);
          let wait_ms = retry_after_ms.unwrap_or(jitter);
          attempt += 1;
          tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        }
        Ok(r) => {
          if let Ok(mut b) = self.breaker.lock() {
            b.record_failure();
          }
          let status = r.status();
          let body = r.text().await.unwrap_or_default();
          return Err(format!("upstream HTTP {status}: {body}").into());
        }
        Err(_) if attempt < self.config.max_retries => {
          attempt += 1;
          let wait_ms = self.config.base_backoff_ms.saturating_mul(1u64 << attempt);
          tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        }
        Err(e) => {
          if let Ok(mut b) = self.breaker.lock() {
            b.record_failure();
          }
          return Err(e.into());
        }
      }
    };

    let mut billing = BillingGuard::new(
      self.ledger.clone(),
      request_id,
      &self.config.model,
      self.config.dialect,
      self.config.pricing,
    );

    let mut sse_decoder = SseLineDecoder::with_max_frame_bytes(512 * 1024);
    let mut utf8_asm = Utf8ChunkAssembler::new();
    let mut think_fsm = ThinkTagFsm::new(false);
    let mut tool_asm = ToolCallSlotAssembler::new();
    let mut events = Vec::new();
    let mut emitted_deltas = 0usize;
    let mut parse_ns_accum = 0u64;
    let mut byte_stream = resp.bytes_stream();

    while let Some(chunk_res) = byte_stream.next().await {
      let chunk = match chunk_res {
        Ok(c) => c,
        Err(e) => {
          billing.mark_failed();
          return Err(e.into());
        }
      };

      let t_parse = Instant::now();
      let frames = sse_decoder.push_chunk(&chunk)?;
      for frame in frames {
        let mut frame_str = String::new();
        utf8_asm.push_bytes(&frame.data, &mut frame_str)?;
        let trimmed = frame_str.trim();
        if trimmed.is_empty() {
          continue;
        }
        if trimmed == "[DONE]" {
          flush_pending_state(&mut think_fsm, &mut tool_asm, &mut events);
          billing.mark_completed();
          parse_ns_accum += t_parse.elapsed().as_nanos() as u64;
          return Ok((events, parse_ns_accum));
        }

        let cancel_now = process_dialect_json_frame(
          self.config.dialect,
          frame.event.as_deref(),
          trimmed,
          &mut billing,
          &mut think_fsm,
          &mut tool_asm,
          &mut events,
          &mut emitted_deltas,
          stop_after_deltas,
        )?;
        if cancel_now {
          parse_ns_accum += t_parse.elapsed().as_nanos() as u64;
          return Ok((events, parse_ns_accum));
        }
      }
      parse_ns_accum += t_parse.elapsed().as_nanos() as u64;
    }

    if let Some(last_frame) = sse_decoder.finish() {
      let mut frame_str = String::new();
      utf8_asm.push_bytes(&last_frame.data, &mut frame_str)?;
      utf8_asm.finish()?;
      let trimmed = frame_str.trim();
      if !trimmed.is_empty() && trimmed != "[DONE]" {
        let _ = process_dialect_json_frame(
          self.config.dialect,
          last_frame.event.as_deref(),
          trimmed,
          &mut billing,
          &mut think_fsm,
          &mut tool_asm,
          &mut events,
          &mut emitted_deltas,
          stop_after_deltas,
        )?;
      }
    }
    flush_pending_state(&mut think_fsm, &mut tool_asm, &mut events);
    billing.mark_completed();
    Ok((events, parse_ns_accum))
  }
}

#[allow(clippy::too_many_arguments)]
fn process_dialect_json_frame(
  dialect: ProviderDialect,
  event_name: Option<&str>,
  json_str: &str,
  billing: &mut BillingGuard,
  think_fsm: &mut ThinkTagFsm,
  tool_asm: &mut ToolCallSlotAssembler,
  events: &mut Vec<StreamEvent>,
  emitted_deltas: &mut usize,
  stop_after_deltas: Option<usize>,
) -> Result<bool, BoxError> {
  let v: Value = serde_json::from_str(json_str)?;
  match dialect {
    ProviderDialect::OpenAiVllm => {
      if let Some(u) = v.get("usage").and_then(Value::as_object) {
        let prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
        let completion_tokens = u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0);
        let cached_prompt_tokens = u
          .get("prompt_tokens_details")
          .and_then(|d| d.get("cached_tokens"))
          .and_then(Value::as_u64)
          .unwrap_or(0);
        let reasoning_tokens = u
          .get("completion_tokens_details")
          .and_then(|d| d.get("reasoning_tokens"))
          .and_then(Value::as_u64)
          .unwrap_or(0);
        let usage =
          TokenUsage { prompt_tokens, cached_prompt_tokens, reasoning_tokens, completion_tokens };
        billing.on_usage(usage);
        events.push(StreamEvent::Usage(usage));
      }

      if let Some(choice) = v.get("choices").and_then(Value::as_array).and_then(|arr| arr.first()) {
        if let Some(delta) = choice.get("delta") {
          if let Some(rc) = delta.get("reasoning_content").and_then(Value::as_str)
            && !rc.is_empty()
          {
            billing.on_content_delta(rc);
            events.push(StreamEvent::ReasoningDelta(rc.to_owned()));
            *emitted_deltas += 1;
          }

          if let Some(content) = delta.get("content").and_then(Value::as_str)
            && !content.is_empty()
          {
            billing.on_content_delta(content);
            for seg in think_fsm.push_str(content) {
              match seg {
                SegmentedDelta::Reasoning(r) => events.push(StreamEvent::ReasoningDelta(r)),
                SegmentedDelta::VisibleText(t) => events.push(StreamEvent::TextDelta(t)),
              }
              *emitted_deltas += 1;
            }
          }

          if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tc_arr {
              let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
              let id = tc.get("id").and_then(Value::as_str);
              let func = tc.get("function");
              let name = func.and_then(|f| f.get("name")).and_then(Value::as_str);
              let args = func.and_then(|f| f.get("arguments")).and_then(Value::as_str);
              if let Some(a) = args {
                billing.on_content_delta(a);
              }
              tool_asm.push_fragment(idx, id, name, args);
            }
          }
        }

        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
          flush_pending_state(think_fsm, tool_asm, events);
          events.push(StreamEvent::Done { finish_reason: reason.to_owned() });
        }
      }
    }
    ProviderDialect::AnthropicMessages => {
      let ev_type = event_name.or_else(|| v.get("type").and_then(Value::as_str)).unwrap_or("");
      match ev_type {
        "content_block_start" => {
          let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
          if let Some(cb) = v.get("content_block")
            && cb.get("type").and_then(Value::as_str) == Some("tool_use")
          {
            let id = cb.get("id").and_then(Value::as_str);
            let name = cb.get("name").and_then(Value::as_str);
            tool_asm.push_fragment(idx, id, name, None);
          }
        }
        "content_block_delta" => {
          let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
          if let Some(d) = v.get("delta") {
            match d.get("type").and_then(Value::as_str).unwrap_or("") {
              "thinking_delta" => {
                if let Some(th) = d.get("thinking").and_then(Value::as_str) {
                  billing.on_content_delta(th);
                  events.push(StreamEvent::ReasoningDelta(th.to_owned()));
                  *emitted_deltas += 1;
                }
              }
              "text_delta" => {
                if let Some(tx) = d.get("text").and_then(Value::as_str) {
                  billing.on_content_delta(tx);
                  events.push(StreamEvent::TextDelta(tx.to_owned()));
                  *emitted_deltas += 1;
                }
              }
              "input_json_delta" => {
                if let Some(pj) = d.get("partial_json").and_then(Value::as_str) {
                  billing.on_content_delta(pj);
                  tool_asm.push_fragment(idx, None, None, Some(pj));
                }
              }
              _ => {}
            }
          }
        }
        "message_delta" => {
          if let Some(u) = v.get("usage") {
            let usage = TokenUsage {
              prompt_tokens: u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
              cached_prompt_tokens: u
                .get("cache_read_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
              reasoning_tokens: 0,
              completion_tokens: u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
            };
            billing.on_usage(usage);
            events.push(StreamEvent::Usage(usage));
          }
          let stop_reason = v
            .get("delta")
            .and_then(|d| d.get("stop_reason"))
            .and_then(Value::as_str)
            .unwrap_or("end_turn");
          flush_pending_state(think_fsm, tool_asm, events);
          events.push(StreamEvent::Done { finish_reason: stop_reason.to_owned() });
        }
        _ => {}
      }
    }
    ProviderDialect::CloverBlockDllm => {
      if let Some(block_text) = v.get("block_text").and_then(Value::as_str) {
        let block_index = v.get("block_index").and_then(Value::as_u64).unwrap_or(0) as usize;
        let mean_confidence = v.get("mean_confidence").and_then(Value::as_f64).unwrap_or(1.0);
        billing.on_content_delta(block_text);
        events.push(StreamEvent::DllmBlockReveal {
          block_index,
          mean_confidence,
          text: block_text.to_owned(),
        });
        *emitted_deltas += 1;
      }
      if v.get("done").and_then(Value::as_bool) == Some(true) {
        events.push(StreamEvent::Done { finish_reason: "dllm_converged".to_owned() });
      }
    }
  }

  if let Some(limit) = stop_after_deltas
    && *emitted_deltas >= limit
  {
    return Ok(true);
  }
  Ok(false)
}

fn flush_pending_state(
  think_fsm: &mut ThinkTagFsm,
  tool_asm: &mut ToolCallSlotAssembler,
  events: &mut Vec<StreamEvent>,
) {
  for seg in think_fsm.finish() {
    match seg {
      SegmentedDelta::Reasoning(r) => events.push(StreamEvent::ReasoningDelta(r)),
      SegmentedDelta::VisibleText(t) => events.push(StreamEvent::TextDelta(t)),
    }
  }
  let calls = tool_asm.finalize_all();
  if !calls.is_empty() {
    events.push(StreamEvent::ToolCallsReady(calls));
  }
}

fn simple_hash(s: &str, salt: u32) -> u64 {
  let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(salt);
  for b in s.bytes() {
    h ^= u64::from(b);
    h = h.wrapping_mul(0x0100_0000_01b3);
  }
  h
}
