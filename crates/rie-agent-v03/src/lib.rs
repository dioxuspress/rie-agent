//! `rie-agent-v03`: Compile-time strict tool contracts & concurrent read-write barrier scheduler.
//!
//! Covers:
//! - `derive_strict_schema<T: JsonSchema>()` with local `$ref` inlining, `BTreeMap` key sorting,
//!   and recursive `"additionalProperties": false` sealing
//! - Actionable `ToolContractError` self-healing prompts grounded in exact schema constraints
//! - `RwBarrierScheduler`: concurrent `JoinSet` + bounded `Semaphore` for `ReadOnly` waves with
//!   key-order-invariant duplicate coalescing, exclusive barriers for `WorkspaceMutating`, and
//!   human approval gates for `ApprovalRequired`

pub mod rw_barrier_scheduler;
pub mod schema_and_contract;

use std::collections::BTreeMap;
use std::time::Duration;

use rie_agent_core::{BoxError, build_local_no_proxy_client, round2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::rw_barrier_scheduler::{
  DispatchStatus, IncomingToolCall, RwBarrierScheduler, VirtualWorkspace,
};
use crate::schema_and_contract::export_openai_tool_spec;

#[derive(Debug, Serialize, Deserialize)]
pub struct Ch03MetricsReport {
  pub engine_version: String,
  pub strict_schemas_additional_props_sealed: bool,
  pub serial_wave_wall_ms: f64,
  pub rw_barrier_wave_wall_ms: f64,
  pub rw_barrier_speedup_x: f64,
  pub coalesced_duplicate_reads: usize,
  pub post_mutation_read_saw_updated_code: bool,
  pub approval_gate_intercepted_drop_table: bool,
  pub contract_violation_caught_unknown_field: bool,
  pub live_vllm_tool_self_healing: Option<LiveVllmToolSelfHealingMetrics>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LiveVllmToolSelfHealingMetrics {
  pub model: String,
  pub malformed_cases_total: usize,
  pub generic_error_recovery_count: usize,
  pub generic_error_recovery_rate_pct: f64,
  pub schemars_diagnostic_recovery_count: usize,
  pub schemars_diagnostic_recovery_rate_pct: f64,
  pub live_parallel_wave_calls_emitted: usize,
}

pub fn sample_workspace(io_delay_ms: u64) -> VirtualWorkspace {
  let mut files = BTreeMap::new();
  files.insert(
    "crates/gw/lib.rs".to_owned(),
    "pub fn connect() { let c = Client::new(); }\n".to_owned(),
  );
  files.insert(
    "crates/gw/sse.rs".to_owned(),
    "pub struct SseLineDecoder { scan_offset: usize }\n".to_owned(),
  );
  files.insert(
    "crates/gw/billing.rs".to_owned(),
    "pub struct BillingGuard { committed: bool }\n".to_owned(),
  );
  files.insert(
    "crates/gw/retry.rs".to_owned(),
    "pub struct CircuitBreaker { failures: u32 }\n".to_owned(),
  );
  VirtualWorkspace::new(files, Duration::from_millis(io_delay_ms))
}

async fn run_live_vllm_self_healing_benchmark(
  vllm_base: &str,
  model: &str,
  scheduler: &RwBarrierScheduler,
) -> Result<LiveVllmToolSelfHealingMetrics, BoxError> {
  let client = build_local_no_proxy_client(Duration::from_secs(90))?;
  let url = format!("{}/chat/completions", vllm_base.trim_end_matches('/'));
  let sc = scheduler.schemas();

  let tools = json!([
    export_openai_tool_spec("read_file", "Read source lines from a workspace file", &sc.read_file),
    export_openai_tool_spec(
      "search_symbol",
      "Search a Rust symbol within a strict SearchScope",
      &sc.search_symbol
    ),
    export_openai_tool_spec(
      "edit_block",
      "Replace an exact block inside a workspace file",
      &sc.edit_block
    )
  ]);

  let cases = [
    (
      "Search for `SseLineDecoder` across all targets.",
      "search_symbol",
      "{\"query\":\"SseLineDecoder\",\"scope\":\"ALL\"}",
    ),
    (
      "Read `crates/gw/lib.rs` lines 1 to 20.",
      "read_file",
      "{\"file_path\":\"crates/gw/lib.rs\",\"from\":1,\"to\":20}",
    ),
    (
      "Search for `BillingGuard` in crate source only.",
      "search_symbol",
      "{\"symbol\":\"BillingGuard\",\"target_scope\":\"src\"}",
    ),
    (
      "Edit `crates/gw/lib.rs` replacing `Client::new()` with `Client::builder().no_proxy().build()?`.",
      "edit_block",
      "{\"file\":\"crates/gw/lib.rs\",\"before\":\"Client::new()\",\"after\":\"Client::builder().no_proxy().build()?\"}",
    ),
    (
      "Search for `CircuitBreaker` in tests only.",
      "search_symbol",
      "{\"symbol\":\"CircuitBreaker\",\"scope\":\"tests\"}",
    ),
    (
      "Read `crates/gw/sse.rs` starting from line 1.",
      "read_file",
      "{\"filename\":\"crates/gw/sse.rs\",\"start_line\":\"1\"}",
    ),
    (
      "Edit `crates/gw/retry.rs` replacing `u32` with `u64`.",
      "edit_block",
      "{\"path\":\"crates/gw/retry.rs\",\"target\":\"u32\",\"replacement\":\"u64\"}",
    ),
    (
      "Read `crates/gw/billing.rs` completely.",
      "read_file",
      "{\"filepath\":\"crates/gw/billing.rs\",\"recursive\":true}",
    ),
  ];

  let ws = sample_workspace(1);
  let mut generic_ok = 0usize;
  let mut diagnostic_ok = 0usize;

  for (idx, (user_goal, tname, bad_args)) in cases.iter().enumerate() {
    let probe = [IncomingToolCall {
      slot_index: 0,
      call_id: format!("bad_{idx}"),
      tool_name: (*tname).to_owned(),
      raw_arguments: (*bad_args).to_owned(),
    }];
    let (probe_out, _) = scheduler.dispatch_batch(&probe, &ws).await?;
    let rich_diag = probe_out.first().map(|o| o.output_payload.clone()).unwrap_or_default();

    for (is_rich, feedback_msg) in [
      (
        false,
        "Error: tool arguments failed validation. Please output corrected JSON arguments only."
          .to_owned(),
      ),
      (true, rich_diag),
    ] {
      let resp: Value = client
        .post(&url)
        .json(&json!({
          "model": model,
          "temperature": 0.0,
          "max_tokens": 128,
          "chat_template_kwargs": { "enable_thinking": false },
          "messages": [
            {
              "role": "system",
              "content": "Output ONLY a raw JSON object representing the corrected arguments for the tool call. Do not wrap in markdown fences."
            },
            { "role": "user", "content": user_goal },
            { "role": "assistant", "content": bad_args },
            { "role": "user", "content": feedback_msg }
          ]
        }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

      let raw_reply =
        resp.pointer("/choices/0/message/content").and_then(Value::as_str).unwrap_or("").trim();
      let cleaned = strip_code_fence(raw_reply);

      let verify = [IncomingToolCall {
        slot_index: 0,
        call_id: format!("retry_{idx}"),
        tool_name: (*tname).to_owned(),
        raw_arguments: cleaned.to_owned(),
      }];
      let (ver_out, _) = scheduler.dispatch_batch(&verify, &ws).await?;
      if ver_out.first().is_some_and(|o| o.status == DispatchStatus::ExecutedOk) {
        if is_rich {
          diagnostic_ok += 1;
        } else {
          generic_ok += 1;
        }
      }
    }
  }

  let wave_resp: Value = client
    .post(&url)
    .json(&json!({
      "model": model,
      "temperature": 0.0,
      "max_tokens": 256,
      "chat_template_kwargs": { "enable_thinking": false },
      "tools": tools,
      "messages": [
        {
          "role": "system",
          "content": "Call read_file on crates/gw/lib.rs, read_file on crates/gw/sse.rs, and search_symbol for BillingGuard in all_targets all in a single parallel turn."
        },
        {
          "role": "user",
          "content": "Inspect lib.rs, sse.rs, and locate BillingGuard right now."
        }
      ]
    }))
    .send()
    .await?
    .error_for_status()?
    .json()
    .await?;

  let emitted_calls = wave_resp
    .pointer("/choices/0/message/tool_calls")
    .and_then(Value::as_array)
    .map(Vec::len)
    .unwrap_or(0);

  let total = cases.len();
  Ok(LiveVllmToolSelfHealingMetrics {
    model: model.to_owned(),
    malformed_cases_total: total,
    generic_error_recovery_count: generic_ok,
    generic_error_recovery_rate_pct: round2((generic_ok as f64 / total as f64) * 100.0),
    schemars_diagnostic_recovery_count: diagnostic_ok,
    schemars_diagnostic_recovery_rate_pct: round2((diagnostic_ok as f64 / total as f64) * 100.0),
    live_parallel_wave_calls_emitted: emitted_calls,
  })
}

fn strip_code_fence(s: &str) -> &str {
  let trimmed = s.trim();
  if let Some(rest) = trimmed.strip_prefix("```json") {
    rest.trim_end_matches("```").trim()
  } else if let Some(rest) = trimmed.strip_prefix("```") {
    rest.trim_end_matches("```").trim()
  } else {
    trimmed
  }
}

/// Runs the deterministic offline strict-schema & read-write barrier scheduler suite.
pub async fn execute_all(
  live_vllm: Option<(String, String)>,
) -> Result<Ch03MetricsReport, BoxError> {
  let scheduler = RwBarrierScheduler::new(8, Duration::from_secs(2))?;
  let sc = scheduler.schemas();
  let sealed = sc.read_file.get("additionalProperties") == Some(&Value::Bool(false))
    && sc.search_symbol.get("additionalProperties") == Some(&Value::Bool(false))
    && sc.edit_block.get("additionalProperties") == Some(&Value::Bool(false));
  if !sealed {
    return Err("derive_strict_schema failed to seal additionalProperties=false".into());
  }

  let batch = vec![
    IncomingToolCall {
      slot_index: 0,
      call_id: "c0".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/lib.rs\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 1,
      call_id: "c1_dup".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{ \"path\" : \"crates/gw/lib.rs\" }".to_owned(),
    },
    IncomingToolCall {
      slot_index: 2,
      call_id: "c2".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/sse.rs\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 3,
      call_id: "c3".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/billing.rs\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 4,
      call_id: "c4".to_owned(),
      tool_name: "search_symbol".to_owned(),
      raw_arguments: "{\"symbol\":\"CircuitBreaker\",\"scope\":\"all_targets\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 5,
      call_id: "c5".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/retry.rs\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 6,
      call_id: "c6_write".to_owned(),
      tool_name: "edit_block".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/lib.rs\",\"old_text\":\"Client::new()\",\"new_text\":\"Client::builder().no_proxy().build()?\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 7,
      call_id: "c7_post_read".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/lib.rs\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 8,
      call_id: "c8_post_search".to_owned(),
      tool_name: "search_symbol".to_owned(),
      raw_arguments: "{\"symbol\":\"no_proxy\",\"scope\":\"crate_src\"}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 9,
      call_id: "c9_danger".to_owned(),
      tool_name: "drop_production_table".to_owned(),
      raw_arguments: "{\"table_name\":\"users\",\"confirm_irreversible\":true}".to_owned(),
    },
    IncomingToolCall {
      slot_index: 10,
      call_id: "c10_bad_schema".to_owned(),
      tool_name: "read_file".to_owned(),
      raw_arguments: "{\"path\":\"crates/gw/lib.rs\",\"hallucinated_flag\":true}".to_owned(),
    },
  ];

  let ws_serial = sample_workspace(25);
  let serial_us = scheduler.dispatch_serial_baseline(&batch, &ws_serial).await?;

  let ws_parallel = sample_workspace(25);
  let (outcomes, stats) = scheduler.dispatch_batch(&batch, &ws_parallel).await?;

  for (pos, item) in outcomes.iter().enumerate() {
    if item.slot_index != pos {
      return Err("RwBarrierScheduler failed to preserve original slot_index order".into());
    }
  }

  let pre_write_saw_old = outcomes[0].output_payload.contains("Client::new()");
  let post_write_saw_new = outcomes[7].output_payload.contains(".no_proxy()")
    && outcomes[8].output_payload.contains("crates/gw/lib.rs");
  let approval_gated = outcomes[9].status == DispatchStatus::SuspendedForApproval;
  let violation_caught = outcomes[10].status == DispatchStatus::ContractViolation
    && outcomes[10].output_payload.contains("TOOL_CONTRACT_VIOLATION");

  if !pre_write_saw_old || !post_write_saw_new || !approval_gated || !violation_caught {
    return Err("RwBarrierScheduler barrier or contract invariant failed".into());
  }

  let serial_ms = serial_us as f64 / 1000.0;
  let parallel_ms = stats.wall_clock_us as f64 / 1000.0;
  let speedup = serial_ms / parallel_ms.max(0.001);

  let live_vllm_tool_self_healing = if let Some((url, model)) = live_vllm {
    Some(run_live_vllm_self_healing_benchmark(&url, &model, &scheduler).await?)
  } else {
    None
  };

  Ok(Ch03MetricsReport {
    engine_version: "rie-agent-v0.3.0".to_owned(),
    strict_schemas_additional_props_sealed: sealed,
    serial_wave_wall_ms: round2(serial_ms),
    rw_barrier_wave_wall_ms: round2(parallel_ms),
    rw_barrier_speedup_x: round2(speedup),
    coalesced_duplicate_reads: stats.coalesced_duplicates,
    post_mutation_read_saw_updated_code: post_write_saw_new,
    approval_gate_intercepted_drop_table: approval_gated,
    contract_violation_caught_unknown_field: violation_caught,
    live_vllm_tool_self_healing,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn strict_schemars_and_rw_barrier_scheduling() -> Result<(), BoxError> {
    let rep = execute_all(None).await?;
    assert!(rep.strict_schemas_additional_props_sealed);
    assert!(rep.rw_barrier_speedup_x > 2.0);
    assert_eq!(rep.coalesced_duplicate_reads, 1);
    assert!(rep.post_mutation_read_saw_updated_code);
    assert!(rep.approval_gate_intercepted_drop_table);
    assert!(rep.contract_violation_caught_unknown_field);
    Ok(())
  }

  #[tokio::test]
  async fn coalescing_is_json_key_order_invariant_and_timeout_is_enforced() -> Result<(), BoxError>
  {
    let scheduler = RwBarrierScheduler::new(4, Duration::from_millis(10))?;
    let ws_fast = sample_workspace(1);
    let reordered_dups = vec![
      IncomingToolCall {
        slot_index: 0,
        call_id: "a".to_owned(),
        tool_name: "search_symbol".to_owned(),
        raw_arguments: "{\"symbol\":\"BillingGuard\",\"scope\":\"all_targets\"}".to_owned(),
      },
      IncomingToolCall {
        slot_index: 1,
        call_id: "b".to_owned(),
        tool_name: "search_symbol".to_owned(),
        raw_arguments: "{\"scope\":\"all_targets\",\"symbol\":\"BillingGuard\"}".to_owned(),
      },
    ];
    let (outs, stats) = scheduler.dispatch_batch(&reordered_dups, &ws_fast).await?;
    assert_eq!(stats.coalesced_duplicates, 1);
    assert_eq!(outs[1].status, DispatchStatus::CoalescedDuplicateOf("a".to_owned()));

    let ws_slow = sample_workspace(60);
    let (timeout_outs, _) = scheduler.dispatch_batch(&reordered_dups[..1], &ws_slow).await?;
    assert_eq!(timeout_outs[0].status, DispatchStatus::TimedOut);
    Ok(())
  }
}
