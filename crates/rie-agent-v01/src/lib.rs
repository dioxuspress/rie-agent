//! `rie-agent-v01`: Streaming multi-protocol LLM gateway.
//!
//! Covers:
//! - Zero-quadratic-rescan WHATWG SSE frame decoding backed by `BytesMut`
//! - 4-byte inline `Utf8ChunkAssembler` & cross-chunk `<think>...</think>` FSM
//! - Multi-slot incremental `ToolCallSlotAssembler` (OpenAI/vLLM & Anthropic)
//! - Normalized `StreamEvent` across OpenAI/vLLM, Anthropic Messages, and Clover Block dLLM
//! - `CircuitBreaker`, `429 Retry-After` backoff recovery, and RAII `BillingGuard::drop`

pub mod provider_gateway;
pub mod sse_and_utf8_fsm;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use rie_agent_core::{BoxError, round2};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::provider_gateway::{
  BillingLedger, GatewayConfig, ModelPricing, ProviderDialect, RequestTerminalStatus,
  ResilientGatewayClient, StreamEvent,
};
use crate::sse_and_utf8_fsm::{SseLineDecoder, ThinkTagFsm, Utf8ChunkAssembler};

#[derive(Debug, Serialize, Deserialize)]
pub struct Ch01MetricsReport {
  pub engine_version: String,
  pub single_byte_torture_bytes: usize,
  pub single_byte_replacement_chars: usize,
  pub single_byte_leaked_think_tags: usize,
  pub single_byte_assembled_tool_calls: usize,
  pub anthropic_normalized_events: usize,
  pub clover_dllm_blocks_decoded: usize,
  pub retry_429_recovered: bool,
  pub cancelled_stream_captured_tokens: u64,
  pub cancelled_stream_cost_micro_usd: f64,
  pub local_sse_parse_throughput_mib_s: f64,
  pub live_vllm_benchmark: Option<LiveVllmGatewayMetrics>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LiveVllmGatewayMetrics {
  pub model: String,
  pub reasoning_ttft_ms: f64,
  pub reasoning_total_ms: f64,
  pub reasoning_chars: usize,
  pub visible_answer_chars: usize,
  pub leaked_think_tags: usize,
  pub utf8_replacement_errors: usize,
  pub parallel_tool_calls_decoded: usize,
  pub parallel_tool_names: Vec<String>,
  pub rust_parser_overhead_us_total: f64,
  pub cancelled_midstream_saved_status: String,
  pub cancelled_midstream_captured_tokens: u64,
}

const SINGLE_BYTE_SSE_BODY: &str = concat!(
  ": keep-alive\r\n\r\n",
  "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\r\n\r\n",
  "data: {\"choices\":[{\"delta\":{\"content\":\"nk>正在核查智能体网关 🚀 边界条件 a < b</th\"}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"content\":\"ink>结论：零拷贝解析正常。\"}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"function\":{\"name\":\"read_\",\"arguments\":\"{\\\"path\\\":\"}},{\"index\":1,\"id\":\"call_b\",\"function\":{\"name\":\"grep_code\",\"arguments\":\"{\\\"pat\\\":\\\"fn \"}}]}}]}\n\n",
  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"file\",\"arguments\":\"\\\"src/lib.rs\\\"}\"}},{\"index\":1,\"function\":{\"arguments\":\"main\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
  "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":512,\"completion_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":384},\"completion_tokens_details\":{\"reasoning_tokens\":22}}}\n\n",
  "data: [DONE]\n\n"
);

/// Spawns a local loopback HTTP/SSE mock server injecting 3 adversarial scenarios:
/// 1) `/v1/single-byte-sse`: writes an OpenAI/vLLM SSE body containing 3-byte Chinese UTF-8,
///    4-byte Emoji, split `<think>...</think>`, and 2 interleaved parallel tool calls
///    **1 single byte per TCP write**.
/// 2) `/v1/flaky-anthropic`: returns `429 Too Many Requests` (`Retry-After: 0`) on the 1st call,
///    then streams Anthropic `thinking_delta` + `text_delta` + `input_json_delta` on the 2nd call.
/// 3) `/v1/clover-dllm`: streams Clover Block-Diffusion `DllmBlockReveal` frames.
async fn spawn_adversarial_sse_server() -> Result<(String, tokio::task::JoinHandle<()>), BoxError> {
  let listener = TcpListener::bind("127.0.0.1:0").await?;
  let addr = listener.local_addr()?;
  let base_url = format!("http://{addr}");
  let flaky_hits = Arc::new(AtomicUsize::new(0));

  let handle = tokio::spawn(async move {
    while let Ok((mut sock, _)) = listener.accept().await {
      let hits = Arc::clone(&flaky_hits);
      tokio::spawn(async move {
        let mut req_buf = vec![0u8; 8192];
        let mut read_total = 0usize;
        loop {
          match sock.read(&mut req_buf[read_total..]).await {
            Ok(0) | Err(_) => return,
            Ok(n) => {
              read_total += n;
              if req_buf[..read_total].windows(4).any(|w| w == b"\r\n\r\n") {
                break;
              }
              if read_total == req_buf.len() {
                break;
              }
            }
          }
        }
        let req_head = String::from_utf8_lossy(&req_buf[..read_total]);
        let path = req_head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");

        if path == "/v1/single-byte-sse" {
          let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
          if sock.write_all(header.as_bytes()).await.is_err() {
            return;
          }
          // Extreme 1-byte TCP fragmentation across multi-byte UTF-8 & SSE delimiters
          for &b in SINGLE_BYTE_SSE_BODY.as_bytes() {
            if sock.write_all(&[b]).await.is_err() {
              return;
            }
          }
          let _ = sock.flush().await;
        } else if path == "/v1/flaky-anthropic" {
          let prev = hits.fetch_add(1, Ordering::SeqCst);
          if prev == 0 {
            let resp = "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 19\r\nConnection: close\r\n\r\nrate limit exceeded";
            let _ = sock.write_all(resp.as_bytes()).await;
            return;
          }
          let body = concat!(
            "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"先检查连接池复用\"}}\n\n",
            "event: content_block_delta\ndata: {\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Anthropic 协议已对齐\"}}\n\n",
            "event: content_block_start\ndata: {\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"check_pool\"}}\n\n",
            "event: content_block_delta\ndata: {\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"max_idle\\\":16}\"}}\n\n",
            "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"input_tokens\":300,\"cache_read_input_tokens\":256,\"output_tokens\":45}}\n\n"
          );
          let header =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
          let _ = sock.write_all(header.as_bytes()).await;
          let _ = sock.write_all(body.as_bytes()).await;
        } else if path == "/v1/clover-dllm" {
          let body = concat!(
            "data: {\"block_index\":0,\"mean_confidence\":0.972,\"block_text\":\"fn validate_frame(buf: &[u8]) -> bool { \"}\n\n",
            "data: {\"block_index\":1,\"mean_confidence\":0.964,\"block_text\":\"!buf.is_empty() }\"}\n\n",
            "data: {\"done\":true}\n\n"
          );
          let header =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
          let _ = sock.write_all(header.as_bytes()).await;
          let _ = sock.write_all(body.as_bytes()).await;
        }
      });
    }
  });

  Ok((base_url, handle))
}

async fn run_live_vllm_suite(
  vllm_base: &str,
  model: &str,
) -> Result<LiveVllmGatewayMetrics, BoxError> {
  let ledger = BillingLedger::new();
  let pricing =
    ModelPricing { input_usd_per_1m: 0.40, cached_input_usd_per_1m: 0.10, output_usd_per_1m: 1.20 };
  let gw = ResilientGatewayClient::new_local_no_proxy(
    GatewayConfig {
      endpoint_url: format!("{}/chat/completions", vllm_base.trim_end_matches('/')),
      dialect: ProviderDialect::OpenAiVllm,
      model: model.to_owned(),
      pricing,
      max_retries: 2,
      base_backoff_ms: 50,
    },
    ledger.clone(),
    Duration::from_secs(90),
  )?;

  let t0 = Instant::now();
  let think_payload = json!({
    "model": model,
    "stream": true,
    "stream_options": { "include_usage": true },
    "temperature": 0.0,
    "max_tokens": 320,
    "messages": [
      {
        "role": "user",
        "content": "请用两句话解释为什么 Rust reqwest 连接本机 127.0.0.1 测试服务器必须加 .no_proxy()，并给出结论。"
      }
    ]
  });
  let (events, parse_ns_1) =
    gw.stream_completion("live-qwen3-think-01", &think_payload, None).await?;
  let reasoning_total_ms = t0.elapsed().as_secs_f64() * 1000.0;

  let mut reasoning_buf = String::new();
  let mut visible_buf = String::new();
  for ev in &events {
    match ev {
      StreamEvent::ReasoningDelta(s) => reasoning_buf.push_str(s),
      StreamEvent::TextDelta(s) => visible_buf.push_str(s),
      _ => {}
    }
  }
  let leaked_think_tags = usize::from(
    visible_buf.contains("<think>")
      || visible_buf.contains("</think>")
      || reasoning_buf.contains("<think>")
      || reasoning_buf.contains("</think>"),
  );
  let utf8_replacement_errors =
    visible_buf.chars().chain(reasoning_buf.chars()).filter(|&c| c == '\u{FFFD}').count();

  let tool_payload = json!({
    "model": model,
    "stream": true,
    "stream_options": { "include_usage": true },
    "temperature": 0.0,
    "max_tokens": 256,
    "chat_template_kwargs": { "enable_thinking": false },
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "inspect_crate_manifest",
          "description": "Read Cargo.toml dependencies for a workspace crate",
          "parameters": {
            "type": "object",
            "properties": { "crate_path": { "type": "string" } },
            "required": ["crate_path"],
            "additionalProperties": false
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "search_unwrap_sites",
          "description": "Find bare unwrap calls inside a Rust directory",
          "parameters": {
            "type": "object",
            "properties": { "dir": { "type": "string" } },
            "required": ["dir"],
            "additionalProperties": false
          }
        }
      }
    ],
    "messages": [
      {
        "role": "system",
        "content": "You are a Rust audit agent. Call BOTH inspect_crate_manifest and search_unwrap_sites in parallel in your very first turn."
      },
      {
        "role": "user",
        "content": "Audit crates/gateway Cargo.toml and scan crates/gateway/src for unwrap calls simultaneously."
      }
    ]
  });
  let (tool_events, parse_ns_2) =
    gw.stream_completion("live-qwen3-tools-02", &tool_payload, None).await?;
  let mut parallel_tool_names = Vec::new();
  for ev in &tool_events {
    if let StreamEvent::ToolCallsReady(calls) = ev {
      for c in calls {
        let parsed: serde_json::Value = serde_json::from_str(&c.arguments_json)?;
        if parsed.is_object() {
          parallel_tool_names.push(c.tool_name.clone());
        }
      }
    }
  }

  let _ = gw.stream_completion("live-qwen3-cancel-03", &think_payload, Some(6)).await?;

  let snap = ledger.snapshot();
  let first_rec = snap
    .iter()
    .find(|r| r.request_id == "live-qwen3-think-01")
    .ok_or("missing think billing record")?;
  let cancel_rec = snap
    .iter()
    .find(|r| r.request_id == "live-qwen3-cancel-03")
    .ok_or("missing cancelled billing record")?;

  Ok(LiveVllmGatewayMetrics {
    model: model.to_owned(),
    reasoning_ttft_ms: first_rec.ttft_us.unwrap_or(0) as f64 / 1000.0,
    reasoning_total_ms,
    reasoning_chars: reasoning_buf.chars().count(),
    visible_answer_chars: visible_buf.chars().count(),
    leaked_think_tags,
    utf8_replacement_errors,
    parallel_tool_calls_decoded: parallel_tool_names.len(),
    parallel_tool_names,
    rust_parser_overhead_us_total: (parse_ns_1 + parse_ns_2) as f64 / 1000.0,
    cancelled_midstream_saved_status: format!("{:?}", cancel_rec.status),
    cancelled_midstream_captured_tokens: cancel_rec.usage.completion_tokens,
  })
}

/// Runs the deterministic offline streaming fault-injection suite plus optional live vLLM probe.
pub async fn execute_all(
  live_vllm: Option<(String, String)>,
) -> Result<Ch01MetricsReport, BoxError> {
  let (mock_base, server_task) = spawn_adversarial_sse_server().await?;
  let ledger = BillingLedger::new();
  let pricing =
    ModelPricing { input_usd_per_1m: 1.00, cached_input_usd_per_1m: 0.25, output_usd_per_1m: 3.00 };

  let openai_gw = ResilientGatewayClient::new_local_no_proxy(
    GatewayConfig {
      endpoint_url: format!("{mock_base}/v1/single-byte-sse"),
      dialect: ProviderDialect::OpenAiVllm,
      model: "qwen3-4b-torture".to_owned(),
      pricing,
      max_retries: 2,
      base_backoff_ms: 10,
    },
    ledger.clone(),
    Duration::from_secs(10),
  )?;
  let (ev1, _) =
    openai_gw.stream_completion("req-1byte-full", &json!({"stream": true}), None).await?;

  let mut reasoning_text = String::new();
  let mut visible_text = String::new();
  let mut tool_count = 0usize;
  for ev in &ev1 {
    match ev {
      StreamEvent::ReasoningDelta(r) => reasoning_text.push_str(r),
      StreamEvent::TextDelta(t) => visible_text.push_str(t),
      StreamEvent::ToolCallsReady(calls) => {
        tool_count = calls.len();
        if calls.len() != 2
          || calls[0].tool_name != "read_file"
          || calls[1].tool_name != "grep_code"
        {
          return Err("parallel tool call slot reassembly mismatch".into());
        }
      }
      _ => {}
    }
  }
  let replacement_chars =
    reasoning_text.chars().chain(visible_text.chars()).filter(|&c| c == '\u{FFFD}').count();
  let leaked_tags = usize::from(
    reasoning_text.contains("<think>")
      || reasoning_text.contains("</think>")
      || visible_text.contains("<think>")
      || visible_text.contains("</think>"),
  );
  if replacement_chars != 0 || leaked_tags != 0 || !reasoning_text.contains("🚀") {
    return Err("UTF-8 or <think> FSM failed under 1-byte TCP fragmentation".into());
  }

  let _ = openai_gw.stream_completion("req-cancelled", &json!({"stream": true}), Some(2)).await?;

  let anthropic_gw = ResilientGatewayClient::new_local_no_proxy(
    GatewayConfig {
      endpoint_url: format!("{mock_base}/v1/flaky-anthropic"),
      dialect: ProviderDialect::AnthropicMessages,
      model: "claude-sonnet-compat".to_owned(),
      pricing,
      max_retries: 2,
      base_backoff_ms: 10,
    },
    ledger.clone(),
    Duration::from_secs(10),
  )?;
  let (ev_anth, _) =
    anthropic_gw.stream_completion("req-anthropic-retry", &json!({"stream": true}), None).await?;

  let dllm_gw = ResilientGatewayClient::new_local_no_proxy(
    GatewayConfig {
      endpoint_url: format!("{mock_base}/v1/clover-dllm"),
      dialect: ProviderDialect::CloverBlockDllm,
      model: "clover-block-dllm".to_owned(),
      pricing,
      max_retries: 1,
      base_backoff_ms: 10,
    },
    ledger.clone(),
    Duration::from_secs(10),
  )?;
  let (ev_dllm, _) =
    dllm_gw.stream_completion("req-clover-dllm", &json!({"stream": true}), None).await?;
  let dllm_blocks =
    ev_dllm.iter().filter(|e| matches!(e, StreamEvent::DllmBlockReveal { .. })).count();

  server_task.abort();

  let bench_frame =
    b"data: {\"choices\":[{\"delta\":{\"content\":\"<think>step</think>ok\"}}]}\n\n";
  let reps = 20_000usize;
  let mut payload = Vec::with_capacity(bench_frame.len() * reps);
  for _ in 0..reps {
    payload.extend_from_slice(bench_frame);
  }
  let t_bench = Instant::now();
  let mut dec = SseLineDecoder::with_max_frame_bytes(8 * 1024 * 1024);
  let mut u8_asm = Utf8ChunkAssembler::new();
  let mut fsm = ThinkTagFsm::new(false);
  let mut decoded_frames = 0usize;
  for chunk in payload.chunks(4096) {
    for f in dec.push_chunk(chunk)? {
      let mut s = String::new();
      u8_asm.push_bytes(&f.data, &mut s)?;
      decoded_frames += fsm.push_str(&s).len();
    }
  }
  if decoded_frames == 0 {
    return Err("benchmark decoded zero segments".into());
  }
  let elapsed_s = t_bench.elapsed().as_secs_f64().max(1e-9);
  let throughput_mib_s = (payload.len() as f64 / (1024.0 * 1024.0)) / elapsed_s;

  let records = ledger.snapshot();
  let cancel_rec = records
    .iter()
    .find(|r| r.request_id == "req-cancelled")
    .ok_or("cancelled request missing from BillingLedger")?;
  if cancel_rec.status != RequestTerminalStatus::CancelledMidStream
    || cancel_rec.usage.completion_tokens == 0
  {
    return Err("RAII BillingGuard failed to commit mid-stream cancellation tokens".into());
  }

  let live_vllm_benchmark = if let Some((url, model)) = live_vllm {
    Some(run_live_vllm_suite(&url, &model).await?)
  } else {
    None
  };

  Ok(Ch01MetricsReport {
    engine_version: "rie-agent-v0.1.0".to_owned(),
    single_byte_torture_bytes: SINGLE_BYTE_SSE_BODY.len(),
    single_byte_replacement_chars: replacement_chars,
    single_byte_leaked_think_tags: leaked_tags,
    single_byte_assembled_tool_calls: tool_count,
    anthropic_normalized_events: ev_anth.len(),
    clover_dllm_blocks_decoded: dllm_blocks,
    retry_429_recovered: !ev_anth.is_empty(),
    cancelled_stream_captured_tokens: cancel_rec.usage.completion_tokens,
    cancelled_stream_cost_micro_usd: cancel_rec.cost_micro_usd,
    local_sse_parse_throughput_mib_s: round2(throughput_mib_s),
    live_vllm_benchmark,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::provider_gateway::CircuitBreaker;
  use crate::sse_and_utf8_fsm::{InvalidUtf8Sequence, SegmentedDelta, SseDecodeError};

  #[test]
  fn utf8_and_think_fsm_survive_every_single_byte_boundary() -> Result<(), BoxError> {
    let raw = "<think>推导 Δx ≈ 0.01 且 a < b > c 🚀</think>最终答案：通过！";
    let mut u8_asm = Utf8ChunkAssembler::new();
    let mut fsm = ThinkTagFsm::new(false);
    let mut r_out = String::new();
    let mut v_out = String::new();

    for &b in raw.as_bytes() {
      let mut decoded = String::new();
      u8_asm.push_bytes(&[b], &mut decoded)?;
      for seg in fsm.push_str(&decoded) {
        match seg {
          SegmentedDelta::Reasoning(r) => r_out.push_str(&r),
          SegmentedDelta::VisibleText(v) => v_out.push_str(&v),
        }
      }
    }
    u8_asm.finish()?;
    for seg in fsm.finish() {
      match seg {
        SegmentedDelta::Reasoning(r) => r_out.push_str(&r),
        SegmentedDelta::VisibleText(v) => v_out.push_str(&v),
      }
    }

    assert_eq!(r_out, "推导 Δx ≈ 0.01 且 a < b > c 🚀");
    assert_eq!(v_out, "最终答案：通过！");
    Ok(())
  }

  #[test]
  fn sse_decoder_rejects_oversized_frame_and_utf8_rejects_invalid_bytes() {
    let mut dec = SseLineDecoder::with_max_frame_bytes(32);
    let err = dec.push_chunk(b"data: 0123456789012345678901234567890123456789\n\n");
    assert!(matches!(err, Err(SseDecodeError::FrameTooLarge { limit: 32, .. })));

    let mut u8_asm = Utf8ChunkAssembler::new();
    let mut out = String::new();
    assert_eq!(u8_asm.push_bytes(&[0xff, 0xfe], &mut out), Err(InvalidUtf8Sequence));
  }

  #[test]
  fn circuit_breaker_opens_after_threshold_and_recovers_after_cooldown() {
    let mut cb = CircuitBreaker::new(2, Duration::from_millis(5));
    assert!(cb.allow_request());
    cb.record_failure();
    assert!(cb.allow_request());
    cb.record_failure();
    assert!(!cb.allow_request());
    std::thread::sleep(Duration::from_millis(10));
    assert!(cb.allow_request());
    cb.record_success();
    assert!(cb.allow_request());
  }

  #[tokio::test]
  async fn full_loopback_no_proxy_gateway_suite() -> Result<(), BoxError> {
    let rep = execute_all(None).await?;
    assert_eq!(rep.single_byte_replacement_chars, 0);
    assert_eq!(rep.single_byte_leaked_think_tags, 0);
    assert_eq!(rep.single_byte_assembled_tool_calls, 2);
    assert!(rep.retry_429_recovered);
    assert_eq!(rep.clover_dllm_blocks_decoded, 2);
    assert!(rep.cancelled_stream_captured_tokens > 0);
    Ok(())
  }
}
