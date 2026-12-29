//! `rie-agent-v02`: Typed conversation ADT, prefix-cache preservation, and atomic context compaction.
//!
//! Covers:
//! - Type-level paired `TurnUnit::AtomicToolTransaction` preventing orphan `tool_call_id` 400 errors
//! - Four-zone `PrefixStableBuilder` + `ChainedBlockCacheSimulator` for RadixAttention KV reuse
//! - UTF-8 character-boundary-safe `elide_huge_output` head-tail truncation with SHA-256 URIs
//! - Dual-watermark `WatermarkCompactor` preserving pinned constraints and compaction anchors

pub mod conversation_adt;
pub mod prefix_and_compactor;

use std::time::{Duration, Instant};

use rie_agent_core::{BoxError, build_local_no_proxy_client, round2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::conversation_adt::{
  PairedToolExchange, TurnUnit, flatten_turns_to_wire, validate_wire_pairing,
};
use crate::prefix_and_compactor::{
  ChainedBlockCacheSimulator, PrefixStableBuilder, WatermarkCompactor, elide_huge_output,
  estimate_bpe_tokens,
};

#[derive(Debug, Serialize, Deserialize)]
pub struct Ch02MetricsReport {
  pub engine_version: String,
  pub utf8_elision_cut_trials: usize,
  pub utf8_elision_panics_or_corruptions: usize,
  pub naive_wire_slicing_orphan_failures: usize,
  pub naive_wire_slicing_total_cuts: usize,
  pub naive_wire_slicing_crash_rate_pct: f64,
  pub atomic_compactor_orphan_failures: usize,
  pub atomic_compactor_tokens_before: usize,
  pub atomic_compactor_tokens_after: usize,
  pub simulated_antipattern_cache_hit_pct: f64,
  pub simulated_prefix_stable_cache_hit_pct: f64,
  pub live_vllm_prefix_benchmark: Option<LiveVllmPrefixMetrics>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LiveVllmPrefixMetrics {
  pub model: String,
  pub turns_evaluated: usize,
  pub antipattern_cached_token_ratio_pct: f64,
  pub antipattern_mean_turn_latency_ms: f64,
  pub prefix_stable_cached_token_ratio_pct: f64,
  pub prefix_stable_mean_turn_latency_ms: f64,
  pub latency_speedup_x: f64,
  pub bpe_estimator_mean_rel_error_pct: f64,
  pub live_orphan_slice_http_status: u16,
}

fn build_large_system_constitution() -> String {
  let mut s = String::from(
    "You are rie-agent, a production-grade zero-unwrap Rust systems & AI engineering autonomous agent.\n\
     Core invariants:\n",
  );
  for idx in 1..=140 {
    s.push_str(&format!(
      "Rule {idx:03}: Always enforce 2-space indentation, explicit Result<T, E> propagation, \
       reqwest .no_proxy() on loopback tests, atomic file edits, and bounded Semaphore backpressure \
       across read-only tool waves before mutating workspace barriers.\n"
    ));
  }
  s
}

fn register_standard_tools(builder: &mut PrefixStableBuilder) {
  let specs = [
    (
      "read_file",
      json!({"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"], "additionalProperties": false}),
    ),
    (
      "edit_file",
      json!({"type": "object", "properties": {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, "required": ["path", "target", "replacement"], "additionalProperties": false}),
    ),
    (
      "search_symbol",
      json!({"type": "object", "properties": {"symbol": {"type": "string"}, "crate_dir": {"type": "string"}}, "required": ["symbol"], "additionalProperties": false}),
    ),
    (
      "run_cargo_check",
      json!({"type": "object", "properties": {"package": {"type": "string"}, "offline": {"type": "boolean"}}, "required": ["package"], "additionalProperties": false}),
    ),
  ];
  for (name, schema) in specs {
    builder.register_tool(name, schema);
  }
}

async fn run_live_vllm_prefix_ab(
  vllm_base: &str,
  model: &str,
) -> Result<LiveVllmPrefixMetrics, BoxError> {
  let client = build_local_no_proxy_client(Duration::from_secs(90))?;
  let url = format!("{}/chat/completions", vllm_base.trim_end_matches('/'));
  let base_system = build_large_system_constitution();

  let mut builder = PrefixStableBuilder::new(&base_system);
  register_standard_tools(&mut builder);
  let sorted_tools = builder.sorted_tools_array();

  let _ = client
    .post(&url)
    .json(&json!({
      "model": model,
      "messages": [{"role": "user", "content": "ping"}],
      "temperature": 0.0,
      "max_tokens": 4,
      "chat_template_kwargs": { "enable_thinking": false }
    }))
    .send()
    .await?;

  let queries = [
    "Summarize Rule 03 in one short sentence.",
    "Now check how Rule 12 relates to loopback HTTP tests in one sentence.",
    "Give one sentence on why atomic TurnUnit prevents 400 orphan errors.",
    "Give one sentence on why dynamic timestamps belong in the user epilogue.",
    "Give one sentence on UTF-8 boundary safe head-tail elision.",
    "Give one sentence final checklist summary.",
  ];

  let mut anti_history: Vec<TurnUnit> = Vec::new();
  let mut anti_prompt_toks = 0u64;
  let mut anti_cached_toks = 0u64;
  let mut anti_latencies_ms = Vec::new();

  for (turn_idx, q) in queries.iter().enumerate() {
    let poisoned_sys = format!(
      "[Current UTC Timestamp: 2026-11-22T13:10:{:02}.{:03}Z | Nonce={}]{}",
      turn_idx,
      turn_idx * 137,
      turn_idx * 9973 + 17,
      base_system
    );
    let mut msgs = vec![json!({"role": "system", "content": poisoned_sys})];
    for wm in flatten_turns_to_wire(&anti_history) {
      msgs.push(wm.to_openai_json());
    }
    msgs.push(json!({"role": "user", "content": q}));

    let t0 = Instant::now();
    let resp: Value = client
      .post(&url)
      .json(&json!({
        "model": model,
        "messages": msgs,
        "tools": sorted_tools,
        "temperature": 0.0,
        "max_tokens": 48,
        "chat_template_kwargs": { "enable_thinking": false }
      }))
      .send()
      .await?
      .error_for_status()?
      .json()
      .await?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if turn_idx >= 1 {
      anti_latencies_ms.push(elapsed_ms);
      if let Some(u) = resp.get("usage") {
        anti_prompt_toks += u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
        anti_cached_toks += u
          .get("prompt_tokens_details")
          .and_then(|d| d.get("cached_tokens"))
          .and_then(Value::as_u64)
          .or_else(|| u.get("cached_tokens").and_then(Value::as_u64))
          .unwrap_or(0);
      }
    }
    let reply =
      resp.pointer("/choices/0/message/content").and_then(Value::as_str).unwrap_or("ok").to_owned();
    anti_history.push(TurnUnit::UserTurn { text: (*q).to_owned(), pinned_constraint: false });
    anti_history.push(TurnUnit::AssistantReply { reasoning: None, text: reply });
  }

  let mut stable_history: Vec<TurnUnit> = Vec::new();
  let mut stable_prompt_toks = 0u64;
  let mut stable_cached_toks = 0u64;
  let mut stable_latencies_ms = Vec::new();
  let mut bpe_rel_errors = Vec::new();

  for (turn_idx, q) in queries.iter().enumerate() {
    let epilogue =
      format!("utc_now=2026-11-22T13:12:{:02}Z branch=feat/course-rust-agent-m1", turn_idx);
    let msgs = builder.build_request_messages(&stable_history, q, &epilogue);
    let serialized_for_est = serde_json::to_string(&msgs)?;
    let est_toks = estimate_bpe_tokens(&serialized_for_est)
      + estimate_bpe_tokens(&serde_json::to_string(&sorted_tools)?);

    let t0 = Instant::now();
    let resp: Value = client
      .post(&url)
      .json(&json!({
        "model": model,
        "messages": msgs,
        "tools": sorted_tools,
        "temperature": 0.0,
        "max_tokens": 48,
        "chat_template_kwargs": { "enable_thinking": false }
      }))
      .send()
      .await?
      .error_for_status()?
      .json()
      .await?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(u) = resp.get("usage") {
      let p_toks = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
      let c_toks = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| u.get("cached_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
      if p_toks > 0 {
        let rel = ((est_toks as f64) - (p_toks as f64)).abs() / (p_toks as f64) * 100.0;
        bpe_rel_errors.push(rel);
      }
      if turn_idx >= 1 {
        stable_latencies_ms.push(elapsed_ms);
        stable_prompt_toks += p_toks;
        stable_cached_toks += c_toks;
      }
    }

    let reply =
      resp.pointer("/choices/0/message/content").and_then(Value::as_str).unwrap_or("ok").to_owned();
    stable_history.push(TurnUnit::UserTurn {
      text: format!("{q}\n\n<system_epilogue>\n{epilogue}\n</system_epilogue>"),
      pinned_constraint: false,
    });
    stable_history.push(TurnUnit::AssistantReply { reasoning: None, text: reply });
  }

  let broken_orphan_msgs = json!([
    { "role": "system", "content": "You are an agent." },
    { "role": "tool", "tool_call_id": "call_orphan_99", "content": "{\"ok\":true}" },
    { "role": "user", "content": "Continue." }
  ]);
  let orphan_resp = client
    .post(&url)
    .json(&json!({
      "model": model,
      "messages": broken_orphan_msgs,
      "max_tokens": 16
    }))
    .send()
    .await?;
  let live_orphan_slice_http_status = orphan_resp.status().as_u16();

  let anti_ratio = if anti_prompt_toks > 0 {
    (anti_cached_toks as f64 / anti_prompt_toks as f64) * 100.0
  } else {
    0.0
  };
  let stable_ratio = if stable_prompt_toks > 0 {
    (stable_cached_toks as f64 / stable_prompt_toks as f64) * 100.0
  } else {
    0.0
  };
  let anti_mean_ms = mean_slice(&anti_latencies_ms);
  let stable_mean_ms = mean_slice(&stable_latencies_ms);
  let speedup = if stable_mean_ms > 0.0 { anti_mean_ms / stable_mean_ms } else { 1.0 };

  Ok(LiveVllmPrefixMetrics {
    model: model.to_owned(),
    turns_evaluated: queries.len(),
    antipattern_cached_token_ratio_pct: round2(anti_ratio),
    antipattern_mean_turn_latency_ms: round2(anti_mean_ms),
    prefix_stable_cached_token_ratio_pct: round2(stable_ratio),
    prefix_stable_mean_turn_latency_ms: round2(stable_mean_ms),
    latency_speedup_x: round2(speedup),
    bpe_estimator_mean_rel_error_pct: round2(mean_slice(&bpe_rel_errors)),
    live_orphan_slice_http_status,
  })
}

fn mean_slice(xs: &[f64]) -> f64 {
  if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / (xs.len() as f64) }
}

/// Runs the deterministic offline context compaction & RadixAttention prefix suite.
pub async fn execute_all(
  live_vllm: Option<(String, String)>,
) -> Result<Ch02MetricsReport, BoxError> {
  let mut log_sample = String::new();
  for line in 0..40 {
    log_sample.push_str(&format!(
      "error[E0599]: ───▶ 第 {line} 行连接池借用冲突 🔧 `client.no_proxy()` 未启用\n"
    ));
  }
  let mut cut_trials = 0usize;
  let mut corruptions = 0usize;
  for budget in (32..512).step_by(7) {
    cut_trials += 1;
    let out = elide_huge_output(&log_sample, budget, budget / 2 + 19);
    if out.rendered.contains('\u{FFFD}') || out.artifact_uri.is_none() {
      corruptions += 1;
    }
  }
  if corruptions != 0 {
    return Err("UTF-8 elider produced replacement char or missing artifact URI".into());
  }

  let mut history = Vec::new();
  history.push(TurnUnit::UserTurn {
    text: "Refactor gateway SSE parser to eliminate unwrap() and preserve 2-space rustfmt."
      .to_owned(),
    pinned_constraint: true,
  });
  for step in 0..18 {
    history.push(TurnUnit::AtomicToolTransaction {
      assistant_preamble: format!("Inspecting and patching module {step}"),
      exchanges: vec![
        PairedToolExchange {
          call_id: format!("call_{step}_a"),
          tool_name: "read_file".to_owned(),
          arguments_json: format!("{{\"path\":\"crates/gw/mod_{step}.rs\"}}"),
          result_content: "pub fn handle() { /* 180 lines of source context */ }".repeat(4),
          is_error: false,
        },
        PairedToolExchange {
          call_id: format!("call_{step}_b"),
          tool_name: "run_cargo_check".to_owned(),
          arguments_json: "{\"package\":\"gw\",\"offline\":true}".to_owned(),
          result_content: if step % 5 == 0 {
            "error: unused variable `buf` at line 42".to_owned()
          } else {
            "Finished dev profile in 0.28s".to_owned()
          },
          is_error: step % 5 == 0,
        },
      ],
    });
    history.push(TurnUnit::AssistantReply {
      reasoning: Some("Internal chain-of-thought that should not bloat future turns.".repeat(3)),
      text: format!("Completed verification wave {step}."),
    });
  }

  let wire_before = flatten_turns_to_wire(&history);
  validate_wire_pairing(&wire_before)?;
  let (naive_failures, naive_total_cuts) =
    WatermarkCompactor::naive_slice_failure_rate(&wire_before);
  let naive_crash_pct = (naive_failures as f64 / naive_total_cuts.max(1) as f64) * 100.0;

  let tokens_before = WatermarkCompactor::total_tokens(&history);
  let compactor = WatermarkCompactor {
    high_watermark_tokens: 1800,
    target_watermark_tokens: 900,
    keep_recent_units: 6,
  };
  let did_compact = compactor.compact_if_needed(&mut history);
  if !did_compact {
    return Err("expected WatermarkCompactor to trigger above high_watermark".into());
  }
  let tokens_after = WatermarkCompactor::total_tokens(&history);
  let wire_after = flatten_turns_to_wire(&history);
  let atomic_failures = usize::from(validate_wire_pairing(&wire_after).is_err());
  if atomic_failures != 0 {
    return Err("WatermarkCompactor violated tool_call pairing invariant!".into());
  }

  let sys = build_large_system_constitution();
  let mut builder = PrefixStableBuilder::new(&sys);
  register_standard_tools(&mut builder);

  let mut sim_anti = ChainedBlockCacheSimulator::new(64);
  let mut anti_hits = 0usize;
  let mut anti_blocks = 0usize;

  let mut sim_stable = ChainedBlockCacheSimulator::new(64);
  let mut stable_hits = 0usize;
  let mut stable_blocks = 0usize;

  let mut sim_turns = Vec::new();
  for t in 0..8 {
    let anti_prompt =
      format!("ts=2026-11-22T13:00:{t:02}Z\n{sys}\n{:?}\nq={t}", flatten_turns_to_wire(&sim_turns));
    let (h_a, tot_a) = sim_anti.access_and_populate(anti_prompt.as_bytes());
    if t >= 1 {
      anti_hits += h_a;
      anti_blocks += tot_a;
    }

    let stable_msgs = builder.build_request_messages(
      &sim_turns,
      &format!("Inspect step {t}"),
      &format!("ts=2026-11-22T13:00:{t:02}Z"),
    );
    let stable_bytes = serde_json::to_vec(&stable_msgs)?;
    let (h_s, tot_s) = sim_stable.access_and_populate(&stable_bytes);
    if t >= 1 {
      stable_hits += h_s;
      stable_blocks += tot_s;
    }

    sim_turns
      .push(TurnUnit::UserTurn { text: format!("Inspect step {t}"), pinned_constraint: false });
    sim_turns.push(TurnUnit::AssistantReply { reasoning: None, text: format!("Step {t} clean.") });
  }

  let sim_anti_pct = (anti_hits as f64 / anti_blocks.max(1) as f64) * 100.0;
  let sim_stable_pct = (stable_hits as f64 / stable_blocks.max(1) as f64) * 100.0;

  let live_vllm_prefix_benchmark = if let Some((url, model)) = live_vllm {
    Some(run_live_vllm_prefix_ab(&url, &model).await?)
  } else {
    None
  };

  Ok(Ch02MetricsReport {
    engine_version: "rie-agent-v0.2.0".to_owned(),
    utf8_elision_cut_trials: cut_trials,
    utf8_elision_panics_or_corruptions: corruptions,
    naive_wire_slicing_orphan_failures: naive_failures,
    naive_wire_slicing_total_cuts: naive_total_cuts,
    naive_wire_slicing_crash_rate_pct: round2(naive_crash_pct),
    atomic_compactor_orphan_failures: atomic_failures,
    atomic_compactor_tokens_before: tokens_before,
    atomic_compactor_tokens_after: tokens_after,
    simulated_antipattern_cache_hit_pct: round2(sim_anti_pct),
    simulated_prefix_stable_cache_hit_pct: round2(sim_stable_pct),
    live_vllm_prefix_benchmark,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::conversation_adt::{PairingViolation, WireMessage, WireToolCall};

  #[test]
  fn wire_pairing_rejects_orphan_duplicate_and_unresolved_calls() {
    let orphan = vec![WireMessage {
      role: "tool".to_owned(),
      content: Some("ok".to_owned()),
      tool_calls: Vec::new(),
      tool_call_id: Some("call_ghost".to_owned()),
    }];
    assert!(matches!(
      validate_wire_pairing(&orphan),
      Err(PairingViolation::OrphanToolResult { .. })
    ));

    let duplicate = vec![
      WireMessage {
        role: "assistant".to_owned(),
        content: None,
        tool_calls: vec![WireToolCall {
          id: "c1".to_owned(),
          tool_name: "read".to_owned(),
          arguments_json: "{}".to_owned(),
        }],
        tool_call_id: None,
      },
      WireMessage {
        role: "tool".to_owned(),
        content: Some("a".to_owned()),
        tool_calls: Vec::new(),
        tool_call_id: Some("c1".to_owned()),
      },
      WireMessage {
        role: "tool".to_owned(),
        content: Some("b".to_owned()),
        tool_calls: Vec::new(),
        tool_call_id: Some("c1".to_owned()),
      },
    ];
    assert!(matches!(
      validate_wire_pairing(&duplicate),
      Err(PairingViolation::DuplicateToolResult { .. })
    ));

    let unresolved = vec![WireMessage {
      role: "assistant".to_owned(),
      content: None,
      tool_calls: vec![WireToolCall {
        id: "c_missing".to_owned(),
        tool_name: "read".to_owned(),
        arguments_json: "{}".to_owned(),
      }],
      tool_call_id: None,
    }];
    assert!(matches!(
      validate_wire_pairing(&unresolved),
      Err(PairingViolation::UnresolvedAssistantToolCalls { .. })
    ));
  }

  #[tokio::test]
  async fn context_compactor_and_prefix_cache_invariants() -> Result<(), BoxError> {
    let rep = execute_all(None).await?;
    assert_eq!(rep.utf8_elision_panics_or_corruptions, 0);
    assert!(rep.naive_wire_slicing_crash_rate_pct >= 49.0);
    assert_eq!(rep.atomic_compactor_orphan_failures, 0);
    assert!(rep.atomic_compactor_tokens_after < rep.atomic_compactor_tokens_before);
    assert_eq!(rep.simulated_antipattern_cache_hit_pct, 0.0);
    assert!(rep.simulated_prefix_stable_cache_hit_pct > 85.0);
    Ok(())
  }
}
