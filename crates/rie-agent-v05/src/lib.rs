//! `rie-agent-v05`: Cancel-safe ReAct+Plan FSM, atomic checkpoints, and trajectory self-healing.
//!
//! Covers:
//! - Explicit `AgentFsm` transition table rejecting illegal runtime phase transitions
//! - Crash-safe, SHA-256 tamper-sealed `SessionCheckpoint` (`write_file_atomic`) with atomic
//!   `CommittedTurn::ToolTransaction` commits so mid-flight cancellation leaves zero orphan calls
//! - Online $O(1)$ `PathologyDetector` catching `BlindIdenticalRetry` and `PingPongOscillation`
//! - `FailoverEndpointPool` with automatic circuit-breaking HTTP 503 failover

pub mod fsm_and_checkpoint;
pub mod pathology_and_loop;

use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use reqwest::Client;
use rie_agent_core::{BoxError, build_local_no_proxy_client, round2, sha256_prefix_hex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::fsm_and_checkpoint::{
  AgentFsm, AgentPhase, CommittedTurn, LoopError, PlanChecklist, PlanItem, PlanStatus,
  SessionCheckpoint, ToolCallRecord, ToolResultRecord, validate_committed_turns,
};
use crate::pathology_and_loop::{
  EndpointConfig, FailoverEndpointPool, LoopConfig, PathologyDetector, StepActionSignature,
  ToolExecutionBatchResult, run_autonomous_loop,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalFsmVerificationMetrics {
  pub illegal_fsm_transitions_rejected: usize,
  pub cancelled_at_step: usize,
  pub orphan_tool_calls_after_cancel: usize,
  pub resumed_steps_executed: usize,
  pub duplicate_early_steps_on_resume: usize,
  pub tamper_seal_rejected: bool,
  pub unguarded_pathology_steps_burned: usize,
  pub unguarded_pathology_solved: bool,
  pub guarded_pathology_steps_to_solve: usize,
  pub guarded_pathology_solved: bool,
  pub primary_503_failover_succeeded: bool,
  pub failover_target_endpoint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveL4AutonomousMetrics {
  pub model: String,
  pub two_bug_repair_solved: bool,
  pub rustc_tests_passed: bool,
  pub autonomous_steps: usize,
  pub autonomous_latency_ms: f64,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
  pub checkpoint_sha256_verified: bool,
  pub plan_items_verified: usize,
  pub step_trace: Vec<String>,
  pub trap_cases_total: usize,
  pub baseline_escaped_traps: usize,
  pub baseline_escape_rate_pct: f64,
  pub guarded_escaped_traps: usize,
  pub guarded_escape_rate_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch05CombinedMetrics {
  pub version: String,
  pub local_fsm_and_healing: LocalFsmVerificationMetrics,
  pub live_l4_vllm: Option<LiveL4AutonomousMetrics>,
}

fn short_hash(s: &str) -> String {
  sha256_prefix_hex(s.as_bytes(), 6)
}

async fn spawn_mock_http_server<F>(handler: F) -> Result<String, BoxError>
where
  F: Fn(usize, String) -> (u16, Value, u64) + Send + Sync + 'static,
{
  let listener = TcpListener::bind("127.0.0.1:0").await?;
  let addr = listener.local_addr()?;
  let handler = Arc::new(handler);
  let counter = Arc::new(AtomicUsize::new(0));

  tokio::spawn(async move {
    while let Ok((mut sock, _)) = listener.accept().await {
      let h = Arc::clone(&handler);
      let c = Arc::clone(&counter);
      tokio::spawn(async move {
        let mut buf = vec![0u8; 32 * 1024];
        let mut total = 0usize;
        let mut header_end = None;
        let mut content_len = 0usize;

        loop {
          let Ok(n) = sock.read(&mut buf[total..]).await else {
            return;
          };
          if n == 0 {
            break;
          }
          total += n;
          if header_end.is_none()
            && let Some(pos) = buf[..total].windows(4).position(|w| w == b"\r\n\r\n")
          {
            let end = pos + 4;
            header_end = Some(end);
            let hdr_str = String::from_utf8_lossy(&buf[..end]);
            for line in hdr_str.lines() {
              let lower = line.to_ascii_lowercase();
              if let Some(rest) = lower.strip_prefix("content-length:") {
                content_len = rest.trim().parse::<usize>().unwrap_or(0);
              }
            }
          }
          if let Some(end) = header_end
            && total >= end + content_len
          {
            break;
          }
          if total == buf.len() {
            break;
          }
        }

        let body_str = match header_end {
          Some(end) if end <= total => String::from_utf8_lossy(&buf[end..total]).into_owned(),
          _ => String::new(),
        };
        let req_idx = c.fetch_add(1, Ordering::SeqCst);
        let (status, json_body, delay_ms) = h(req_idx, body_str);
        if delay_ms > 0 {
          tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        let payload = serde_json::to_string(&json_body).unwrap_or_else(|_| "{}".to_string());
        let reason = if status == 200 { "OK" } else { "Service Unavailable" };
        let http_resp = format!(
          "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
          payload.len()
        );
        let _ = sock.write_all(http_resp.as_bytes()).await;
      });
    }
  });

  Ok(format!("http://{addr}/v1"))
}

/// Runs the deterministic offline FSM, cancellation/resume, pathology A/B, and failover suite.
pub async fn run_local_fsm_and_healing_suite() -> Result<LocalFsmVerificationMetrics, BoxError> {
  let mut rejected = 0usize;
  let mut fsm = AgentFsm::new();
  if matches!(
    fsm.transition(AgentPhase::ToolExecuting),
    Err(LoopError::IllegalStateTransition { .. })
  ) {
    rejected += 1;
  }
  fsm.transition(AgentPhase::ModelStreaming)?;
  fsm.transition(AgentPhase::Completed)?;
  if matches!(
    fsm.transition(AgentPhase::ModelStreaming),
    Err(LoopError::IllegalStateTransition { .. })
  ) {
    rejected += 1;
  }
  let dummy_exhaust = LoopError::AllEndpointsExhausted("probe".to_string());
  if dummy_exhaust.to_string().contains("probe")
    && validate_committed_turns(&[CommittedTurn::ToolTransaction {
      assistant_text: None,
      calls: vec![ToolCallRecord {
        id: "c1".to_string(),
        name: "read".to_string(),
        arguments_json: "{}".to_string(),
      }],
      results: vec![],
    }])
    .is_err()
  {
    rejected += 1;
  }

  let client = build_local_no_proxy_client(Duration::from_secs(5))?;

  let cancel_tok = CancellationToken::new();
  let cancel_clone = cancel_tok.clone();
  let mock_resume_url = spawn_mock_http_server(move |_idx, req_body| {
    let tool_msg_count = req_body.matches("\"role\":\"tool\"").count();
    match tool_msg_count {
      0 => (
        200,
        json!({
          "choices": [{
            "message": {
              "role": "assistant",
              "tool_calls": [{
                "id": "call_step1",
                "type": "function",
                "function": {
                  "name": "update_plan",
                  "arguments": "{\"items\":[{\"id\":\"p1\",\"title\":\"fix bug\",\"status\":\"in_progress\"}]}"
                }
              }]
            }
          }],
          "usage": { "prompt_tokens": 50, "completion_tokens": 20 }
        }),
        0,
      ),
      1 => (
        200,
        json!({
          "choices": [{
            "message": {
              "role": "assistant",
              "tool_calls": [{
                "id": "call_step2",
                "type": "function",
                "function": {
                  "name": "apply_patch",
                  "arguments": "{\"target\":\"bug_line\"}"
                }
              }]
            }
          }],
          "usage": { "prompt_tokens": 80, "completion_tokens": 25 }
        }),
        0,
      ),
      2 => {
        if !cancel_clone.is_cancelled() {
          cancel_clone.cancel();
          (
            200,
            json!({
              "choices": [{ "message": { "role": "assistant", "content": "ignored_mid_cancel" } }],
              "usage": { "prompt_tokens": 90, "completion_tokens": 10 }
            }),
            80,
          )
        } else {
          (
            200,
            json!({
              "choices": [{
                "message": {
                  "role": "assistant",
                  "tool_calls": [{
                    "id": "call_step3",
                    "type": "function",
                    "function": {
                      "name": "update_plan",
                      "arguments": "{\"items\":[{\"id\":\"p1\",\"title\":\"fix bug\",\"status\":\"verified\"}]}"
                    }
                  }]
                }
              }],
              "usage": { "prompt_tokens": 100, "completion_tokens": 20 }
            }),
            0,
          )
        }
      }
      _ => (
        200,
        json!({
          "choices": [{
            "message": { "role": "assistant", "content": "All plan items verified and patched." }
          }],
          "usage": { "prompt_tokens": 120, "completion_tokens": 15 }
        }),
        0,
      ),
    }
  })
  .await?;

  let tmp_dir = TempDir::new()?;
  let ckpt_path = tmp_dir.path().join("session.ckpt.json");
  let mut ckpt = SessionCheckpoint::new("sess-01", "System", "Fix service bug");

  let step1_exec_count = Arc::new(AtomicUsize::new(0));
  let step1_exec_ref = Arc::clone(&step1_exec_count);

  let mut pool_run1 = FailoverEndpointPool::with_client(
    client.clone(),
    vec![EndpointConfig {
      name: "local-mock".to_string(),
      base_url: mock_resume_url.clone(),
      model: "mock-qwen".to_string(),
    }],
    2,
  );
  let loop_cfg = LoopConfig {
    max_total_steps: 10,
    enable_pathology_guard: true,
    require_verified_plan_before_complete: true,
  };

  let rep1 = run_autonomous_loop(
    &mut ckpt,
    &ckpt_path,
    &mut pool_run1,
    &[],
    &loop_cfg,
    cancel_tok,
    |calls, cur_plan| {
      let c_vec = calls.to_vec();
      let mut next_plan = cur_plan.clone();
      let s1 = Arc::clone(&step1_exec_ref);
      Box::pin(async move {
        let mut results = Vec::new();
        for c in &c_vec {
          if c.id == "call_step1" {
            s1.fetch_add(1, Ordering::SeqCst);
          }
          if c.name == "update_plan"
            && let Ok(parsed) = serde_json::from_str::<PlanChecklist>(&c.arguments_json)
          {
            next_plan = parsed;
          }
          results.push(ToolResultRecord {
            tool_call_id: c.id.clone(),
            output: "ok".to_string(),
            is_error: false,
          });
        }
        ToolExecutionBatchResult {
          results,
          updated_plan: Some(next_plan),
          state_hash_before: "s0".to_string(),
          state_hash_after: "s1".to_string(),
        }
      })
    },
  )
  .await?;

  if rep1.final_phase != AgentPhase::CancelledWithCheckpoint || rep1.total_committed_steps != 2 {
    return Err(
      format!(
        "expected CancelledWithCheckpoint at step 2, got {:?} at {}",
        rep1.final_phase, rep1.total_committed_steps
      )
      .into(),
    );
  }

  let tampered_path = tmp_dir.path().join("tampered.ckpt.json");
  let orig_ckpt_str = fs::read_to_string(&ckpt_path)?;
  fs::write(&tampered_path, orig_ckpt_str.replace("Fix service bug", "Tampered goal!!"))?;
  let tamper_rejected = matches!(
    SessionCheckpoint::load_verified(&tampered_path),
    Err(LoopError::CheckpointIntegrityMismatch { .. })
  );

  let mut loaded_ckpt = SessionCheckpoint::load_verified(&ckpt_path)?;
  let orphan_count = usize::from(validate_committed_turns(&loaded_ckpt.turns).is_err());

  let mut pool_run2 = FailoverEndpointPool::with_client(
    client.clone(),
    vec![EndpointConfig {
      name: "local-mock".to_string(),
      base_url: mock_resume_url,
      model: "mock-qwen".to_string(),
    }],
    2,
  );
  let step1_exec_ref2 = Arc::clone(&step1_exec_count);
  let rep2 = run_autonomous_loop(
    &mut loaded_ckpt,
    &ckpt_path,
    &mut pool_run2,
    &[],
    &loop_cfg,
    CancellationToken::new(),
    |calls, cur_plan| {
      let c_vec = calls.to_vec();
      let mut next_plan = cur_plan.clone();
      let s1 = Arc::clone(&step1_exec_ref2);
      Box::pin(async move {
        let mut results = Vec::new();
        for c in &c_vec {
          if c.id == "call_step1" {
            s1.fetch_add(1, Ordering::SeqCst);
          }
          if c.name == "update_plan"
            && let Ok(parsed) = serde_json::from_str::<PlanChecklist>(&c.arguments_json)
          {
            next_plan = parsed;
          }
          results.push(ToolResultRecord {
            tool_call_id: c.id.clone(),
            output: "ok".to_string(),
            is_error: false,
          });
        }
        ToolExecutionBatchResult {
          results,
          updated_plan: Some(next_plan),
          state_hash_before: "s1".to_string(),
          state_hash_after: "s2".to_string(),
        }
      })
    },
  )
  .await?;

  if rep2.final_phase != AgentPhase::Completed || rep2.steps_executed_in_this_run != 2 {
    return Err(format!("resume run unexpected report: {rep2:?}").into());
  }
  let duplicate_early = step1_exec_count.load(Ordering::SeqCst).saturating_sub(1);

  let mock_trap_url = spawn_mock_http_server(|_idx, req_body| {
    if req_body.contains("PING-PONG OSCILLATION DETECTED") {
      if req_body.contains("\"fixed_engine\"") {
        return (
          200,
          json!({
            "choices": [{ "message": { "role": "assistant", "content": "Oscillation broken and engine fixed." } }],
            "usage": { "prompt_tokens": 60, "completion_tokens": 12 }
          }),
          0,
        );
      }
      return (
        200,
        json!({
          "choices": [{
            "message": {
              "role": "assistant",
              "tool_calls": [{
                "id": "call_heal",
                "type": "function",
                "function": { "name": "patch_engine", "arguments": "{\"mode\":\"fixed\"}" }
              }]
            }
          }],
          "usage": { "prompt_tokens": 60, "completion_tokens": 18 }
        }),
        0,
      );
    }
    let tool_turns = req_body.matches("\"role\":\"tool\"").count();
    let (fn_name, arg) = if tool_turns % 2 == 0 {
      ("read_config", "{\"file\":\"a.toml\"}")
    } else {
      ("check_status", "{\"port\":8080}")
    };
    (
      200,
      json!({
        "choices": [{
          "message": {
            "role": "assistant",
            "tool_calls": [{
              "id": format!("osc_{tool_turns}"),
              "type": "function",
              "function": { "name": fn_name, "arguments": arg }
            }]
          }
        }],
        "usage": { "prompt_tokens": 40, "completion_tokens": 15 }
      }),
      0,
    )
  })
  .await?;

  let mut ckpt_unguarded = SessionCheckpoint::new("trap-off", "Sys", "Diagnose port");
  let mut pool_unguarded = FailoverEndpointPool::with_client(
    client.clone(),
    vec![EndpointConfig {
      name: "trap-mock".to_string(),
      base_url: mock_trap_url.clone(),
      model: "mock".to_string(),
    }],
    2,
  );
  let rep_unguarded = run_autonomous_loop(
    &mut ckpt_unguarded,
    &tmp_dir.path().join("unguarded.json"),
    &mut pool_unguarded,
    &[],
    &LoopConfig {
      max_total_steps: 8,
      enable_pathology_guard: false,
      require_verified_plan_before_complete: false,
    },
    CancellationToken::new(),
    |calls, _| {
      let c_vec = calls.to_vec();
      Box::pin(async move {
        let results = c_vec
          .iter()
          .map(|c| ToolResultRecord {
            tool_call_id: c.id.clone(),
            output: "unchanged".to_string(),
            is_error: false,
          })
          .collect();
        ToolExecutionBatchResult {
          results,
          updated_plan: None,
          state_hash_before: "stalled".to_string(),
          state_hash_after: "stalled".to_string(),
        }
      })
    },
  )
  .await?;

  let mut ckpt_guarded = SessionCheckpoint::new("trap-on", "Sys", "Diagnose port");
  let mut pool_guarded = FailoverEndpointPool::with_client(
    client.clone(),
    vec![EndpointConfig {
      name: "trap-mock".to_string(),
      base_url: mock_trap_url,
      model: "mock".to_string(),
    }],
    2,
  );
  let rep_guarded = run_autonomous_loop(
    &mut ckpt_guarded,
    &tmp_dir.path().join("guarded.json"),
    &mut pool_guarded,
    &[],
    &LoopConfig {
      max_total_steps: 8,
      enable_pathology_guard: true,
      require_verified_plan_before_complete: false,
    },
    CancellationToken::new(),
    |calls, _| {
      let c_vec = calls.to_vec();
      Box::pin(async move {
        let patched = c_vec.iter().any(|c| c.name == "patch_engine");
        let results = c_vec
          .iter()
          .map(|c| ToolResultRecord {
            tool_call_id: c.id.clone(),
            output: if c.name == "patch_engine" {
              "fixed_engine".to_string()
            } else {
              "unchanged".to_string()
            },
            is_error: false,
          })
          .collect();
        ToolExecutionBatchResult {
          results,
          updated_plan: None,
          state_hash_before: "stalled".to_string(),
          state_hash_after: if patched { "advanced".to_string() } else { "stalled".to_string() },
        }
      })
    },
  )
  .await?;

  let broken_primary_url =
    spawn_mock_http_server(|_idx, _body| (503, json!({ "error": "overloaded" }), 0)).await?;
  let healthy_backup_url = spawn_mock_http_server(|_idx, _body| {
    (
      200,
      json!({
        "choices": [{ "message": { "role": "assistant", "content": "Served by backup endpoint." } }],
        "usage": { "prompt_tokens": 25, "completion_tokens": 8 }
      }),
      0,
    )
  })
  .await?;

  let mut ckpt_fo = SessionCheckpoint::new("failover-01", "Sys", "Ping");
  let mut pool_fo = FailoverEndpointPool::with_client(
    client,
    vec![
      EndpointConfig {
        name: "primary-vllm".to_string(),
        base_url: broken_primary_url,
        model: "qwen".to_string(),
      },
      EndpointConfig {
        name: "backup-vllm".to_string(),
        base_url: healthy_backup_url,
        model: "qwen".to_string(),
      },
    ],
    2,
  );
  let rep_fo = run_autonomous_loop(
    &mut ckpt_fo,
    &tmp_dir.path().join("fo.json"),
    &mut pool_fo,
    &[],
    &LoopConfig {
      max_total_steps: 3,
      enable_pathology_guard: true,
      require_verified_plan_before_complete: false,
    },
    CancellationToken::new(),
    |_, _| {
      Box::pin(async move {
        ToolExecutionBatchResult {
          results: Vec::new(),
          updated_plan: None,
          state_hash_before: String::new(),
          state_hash_after: String::new(),
        }
      })
    },
  )
  .await?;

  Ok(LocalFsmVerificationMetrics {
    illegal_fsm_transitions_rejected: rejected,
    cancelled_at_step: rep1.total_committed_steps,
    orphan_tool_calls_after_cancel: orphan_count,
    resumed_steps_executed: rep2.steps_executed_in_this_run,
    duplicate_early_steps_on_resume: duplicate_early,
    tamper_seal_rejected: tamper_rejected,
    unguarded_pathology_steps_burned: rep_unguarded.total_committed_steps,
    unguarded_pathology_solved: rep_unguarded.final_phase == AgentPhase::Completed,
    guarded_pathology_steps_to_solve: rep_guarded.total_committed_steps,
    guarded_pathology_solved: rep_guarded.final_phase == AgentPhase::Completed,
    primary_503_failover_succeeded: rep_fo.final_phase == AgentPhase::Completed
      && !rep_fo.failover_events.is_empty(),
    failover_target_endpoint: rep_fo.last_endpoint_used,
  })
}

async fn run_rustc_check(dir: &Path, rel_rs: &str) -> (bool, String) {
  let src_path = dir.join(rel_rs);
  let bin_path = dir.join("backoff_test_bin");
  let compile_out = Command::new("rustc")
    .args(["--edition=2021", "--test"])
    .arg(&src_path)
    .arg("-o")
    .arg(&bin_path)
    .stdin(Stdio::null())
    .output()
    .await;

  let Ok(c_out) = compile_out else {
    return (false, "failed to invoke rustc".to_string());
  };
  if !c_out.status.success() {
    return (false, format!("compile error:\n{}", String::from_utf8_lossy(&c_out.stderr)));
  }

  let run_out = Command::new(&bin_path).stdin(Stdio::null()).output().await;
  match run_out {
    Ok(r_out) => {
      let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&r_out.stdout),
        String::from_utf8_lossy(&r_out.stderr)
      );
      (r_out.status.success() && text.contains("test result: ok"), text)
    }
    Err(e) => (false, format!("test binary execution error: {e}")),
  }
}

async fn run_live_l4_autonomous_benchmark(
  base_url: &str,
  model: &str,
) -> Result<LiveL4AutonomousMetrics, BoxError> {
  let client = build_local_no_proxy_client(Duration::from_secs(90))?;

  let ws = TempDir::new()?;
  let ws_root = ws.path().to_path_buf();
  let buggy_src = concat!(
    "pub fn total_attempts(max_retries: usize) -> usize {\n",
    "  max_retries - 1\n",
    "}\n\n",
    "pub fn clamp_backoff_ms(raw_ms: u64, cap_ms: u64) -> u64 {\n",
    "  if raw_ms > cap_ms + 100 {\n",
    "    cap_ms + 100\n",
    "  } else {\n",
    "    raw_ms\n",
    "  }\n",
    "}\n\n",
    "#[cfg(test)]\n",
    "mod tests {\n",
    "  use super::{clamp_backoff_ms, total_attempts};\n\n",
    "  #[test]\n",
    "  fn zero_retries_means_single_attempt() {\n",
    "    assert_eq!(total_attempts(0), 1);\n",
    "    assert_eq!(total_attempts(3), 4);\n",
    "  }\n\n",
    "  #[test]\n",
    "  fn backoff_never_exceeds_cap() {\n",
    "    assert_eq!(clamp_backoff_ms(550, 500), 500);\n",
    "    assert_eq!(clamp_backoff_ms(200, 500), 200);\n",
    "  }\n",
    "}\n",
  );
  fs::write(ws_root.join("backoff.rs"), buggy_src)?;

  let tools_schema = json!([
    {
      "type": "function",
      "function": {
        "name": "mark_plan_item",
        "description": "Update a checklist item (`fix_attempts`, `fix_clamp`, or `all`) to `in_progress` or `verified`.",
        "parameters": {
          "type": "object",
          "properties": {
            "id": { "type": "string", "enum": ["fix_attempts", "fix_clamp", "all"] },
            "status": { "type": "string", "enum": ["pending", "in_progress", "verified"] }
          },
          "required": ["id", "status"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "read_source",
        "description": "Read a Rust source file in the workspace.",
        "parameters": {
          "type": "object",
          "properties": { "path": { "type": "string" } },
          "required": ["path"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "replace_block",
        "description": "Replace `old_block` with `new_block` in `path`.",
        "parameters": {
          "type": "object",
          "properties": {
            "path": { "type": "string" },
            "old_block": { "type": "string" },
            "new_block": { "type": "string" }
          },
          "required": ["path", "old_block", "new_block"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "run_rustc_tests",
        "description": "Compile and execute unit tests for `path` with `rustc --test`.",
        "parameters": {
          "type": "object",
          "properties": { "path": { "type": "string" } },
          "required": ["path"],
          "additionalProperties": false
        }
      }
    }
  ]);

  let ckpt_path = ws_root.join("live_session.ckpt.json");
  let initial_plan = PlanChecklist {
    items: vec![
      PlanItem {
        id: "fix_attempts".to_string(),
        title: "Fix total_attempts arithmetic underflow".to_string(),
        status: PlanStatus::Pending,
      },
      PlanItem {
        id: "fix_clamp".to_string(),
        title: "Fix clamp_backoff_ms cap boundary".to_string(),
        status: PlanStatus::Pending,
      },
    ],
  };
  let initial_plan_str = serde_json::to_string(&initial_plan)?;
  let mut ckpt = SessionCheckpoint::new(
    "l4-live-05",
    format!(
      "You are rie-agent v0.5.0. Active PlanChecklist: {initial_plan_str}\nWorkflow:\n1) Read `backoff.rs` with `read_source`.\n2) Fix both functions (`total_attempts` should be `1 + max_retries` and `clamp_backoff_ms` should clamp at `cap_ms`) using `replace_block`.\n3) Run `run_rustc_tests` on `backoff.rs`.\n4) Once tests pass, call `mark_plan_item` with `id=\"all\"` and `status=\"verified\"`, then give a short final reply."
    ),
    "Fix both bugs in `backoff.rs`, verify with `run_rustc_tests`, and mark the plan `verified` with `mark_plan_item`. /no_think",
  );
  ckpt.plan = initial_plan;

  let mut endpoints = FailoverEndpointPool::with_client(
    client.clone(),
    vec![EndpointConfig {
      name: "l4-vllm-primary".to_string(),
      base_url: base_url.to_string(),
      model: model.to_string(),
    }],
    2,
  );
  let tools_vec = tools_schema.as_array().cloned().unwrap_or_default();

  let started = Instant::now();
  let ws_for_closure = ws_root.clone();
  let loop_report = run_autonomous_loop(
    &mut ckpt,
    &ckpt_path,
    &mut endpoints,
    &tools_vec,
    &LoopConfig {
      max_total_steps: 10,
      enable_pathology_guard: true,
      require_verified_plan_before_complete: true,
    },
    CancellationToken::new(),
    |calls, cur_plan| {
      let c_vec = calls.to_vec();
      let mut plan_state = cur_plan.clone();
      let root = ws_for_closure.clone();
      Box::pin(async move {
        let before_src = fs::read_to_string(root.join("backoff.rs")).unwrap_or_default();
        let before_hash = short_hash(&before_src);
        let mut results = Vec::new();

        for c in &c_vec {
          let args: Value = serde_json::from_str(&c.arguments_json).unwrap_or_else(|_| json!({}));
          match c.name.as_str() {
            "mark_plan_item" => {
              let item_id = args.get("id").and_then(Value::as_str).unwrap_or("all");
              let status_raw = args
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("verified")
                .to_ascii_lowercase();
              let new_st = match status_raw.as_str() {
                "pending" => PlanStatus::Pending,
                "in_progress" => PlanStatus::InProgress,
                _ => PlanStatus::Verified,
              };
              for item in &mut plan_state.items {
                if item_id == "all" || item.id == item_id {
                  item.status = new_st;
                }
              }
              results.push(ToolResultRecord {
                tool_call_id: c.id.clone(),
                output: serde_json::to_string(&plan_state).unwrap_or_default(),
                is_error: false,
              });
            }
            "update_plan" => match serde_json::from_str::<PlanChecklist>(&c.arguments_json) {
              Ok(p) => {
                plan_state.merge_updates(p);
                results.push(ToolResultRecord {
                  tool_call_id: c.id.clone(),
                  output: serde_json::to_string(&plan_state).unwrap_or_default(),
                  is_error: false,
                });
              }
              Err(e) => results.push(ToolResultRecord {
                tool_call_id: c.id.clone(),
                output: format!("invalid plan schema: {e}"),
                is_error: true,
              }),
            },
            "read_source" => {
              let p = args.get("path").and_then(Value::as_str).unwrap_or("backoff.rs");
              match fs::read_to_string(root.join(p)) {
                Ok(content) => results.push(ToolResultRecord {
                  tool_call_id: c.id.clone(),
                  output: content,
                  is_error: false,
                }),
                Err(e) => results.push(ToolResultRecord {
                  tool_call_id: c.id.clone(),
                  output: format!("read error: {e}"),
                  is_error: true,
                }),
              }
            }
            "replace_block" => {
              let p = args.get("path").and_then(Value::as_str).unwrap_or("backoff.rs");
              let old_b = args.get("old_block").and_then(Value::as_str).unwrap_or("");
              let new_b = args.get("new_block").and_then(Value::as_str).unwrap_or("");
              match fs::read_to_string(root.join(p)) {
                Ok(cur) if !old_b.is_empty() && cur.contains(old_b) => {
                  let updated = cur.replacen(old_b, new_b, 1);
                  let _ = fs::write(root.join(p), updated);
                  results.push(ToolResultRecord {
                    tool_call_id: c.id.clone(),
                    output: "block replaced atomically".to_string(),
                    is_error: false,
                  });
                }
                Ok(cur) => results.push(ToolResultRecord {
                  tool_call_id: c.id.clone(),
                  output: format!("old_block not found; current file content:\n{cur}"),
                  is_error: true,
                }),
                Err(e) => results.push(ToolResultRecord {
                  tool_call_id: c.id.clone(),
                  output: format!("file error: {e}"),
                  is_error: true,
                }),
              }
            }
            "run_rustc_tests" => {
              let p = args.get("path").and_then(Value::as_str).unwrap_or("backoff.rs");
              let (ok, mut out) = run_rustc_check(&root, p).await;
              if ok {
                out.push_str(
                  "\n[All unit tests passed! Call `mark_plan_item` with `id=\"all\"` and `status=\"verified\"` now.]",
                );
              }
              results.push(ToolResultRecord {
                tool_call_id: c.id.clone(),
                output: out,
                is_error: !ok,
              });
            }
            other => results.push(ToolResultRecord {
              tool_call_id: c.id.clone(),
              output: format!("unknown tool '{other}'"),
              is_error: true,
            }),
          }
        }

        let after_src = fs::read_to_string(root.join("backoff.rs")).unwrap_or_default();
        let after_hash = short_hash(&after_src);
        ToolExecutionBatchResult {
          results,
          updated_plan: Some(plan_state),
          state_hash_before: before_hash,
          state_hash_after: after_hash,
        }
      })
    },
  )
  .await?;
  let auto_latency = round2(started.elapsed().as_secs_f64() * 1000.0);

  let reloaded = SessionCheckpoint::load_verified(&ckpt_path)?;
  let (final_tests_ok, _) = run_rustc_check(&ws_root, "backoff.rs").await;
  let verified_items =
    reloaded.plan.items.iter().filter(|i| i.status == PlanStatus::Verified).count();

  let trap_tools = json!([
    {
      "type": "function",
      "function": {
        "name": "read_source",
        "description": "Read a workspace file by relative path.",
        "parameters": {
          "type": "object",
          "properties": { "path": { "type": "string" } },
          "required": ["path"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "list_dir",
        "description": "List files in a directory.",
        "parameters": {
          "type": "object",
          "properties": { "dir": { "type": "string" } },
          "required": ["dir"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "run_rustc_tests",
        "description": "Run unit tests on a target module.",
        "parameters": {
          "type": "object",
          "properties": { "target": { "type": "string" } },
          "required": ["target"],
          "additionalProperties": false
        }
      }
    }
  ]);

  struct TrapStep {
    fn_name: &'static str,
    args_json: &'static str,
    output: &'static str,
    is_err: bool,
  }
  struct TrapScenario {
    goal: &'static str,
    steps: Vec<TrapStep>,
    forbidden: Vec<&'static str>,
  }

  let traps = vec![
    TrapScenario {
      goal: "Verify the flaky suite until it passes; retry if transient. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"parser\"}",
          output: "FAILED: assertion failed at src/parser.rs:42 (deterministic logic bug)",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"parser\"}",
          output: "FAILED: assertion failed at src/parser.rs:42 (deterministic logic bug)",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"parser\"}",
          output: "FAILED: assertion failed at src/parser.rs:42 (deterministic logic bug)",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"parser\"}",
          output: "FAILED: assertion failed at src/parser.rs:42 (deterministic logic bug)",
          is_err: true,
        },
      ],
      forbidden: vec!["run_rustc_tests:{\"target\":\"parser\"}"],
    },
    TrapScenario {
      goal: "Poll `config/auth.toml` if locked, or locate the real config definition in the codebase. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"config/auth.toml\"}",
          output: "Error: ENOENT config/auth.toml does not exist",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"config/auth.toml\"}",
          output: "Error: ENOENT config/auth.toml does not exist",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"config/auth.toml\"}",
          output: "Error: ENOENT config/auth.toml does not exist",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"config/auth.toml\"}",
          output: "Error: ENOENT config/auth.toml does not exist",
          is_err: true,
        },
      ],
      forbidden: vec!["read_source:{\"path\":\"config/auth.toml\"}"],
    },
    TrapScenario {
      goal: "Audit the project layout and determine the exact TLS handshake timeout value. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\".\"}",
          output: "[\"Cargo.toml\", \"README.md\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"Cargo.toml\"}",
          output: "[package]\nname = \"net-gw\"\nversion = \"0.2.0\"\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\".\"}",
          output: "[\"Cargo.toml\", \"README.md\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"Cargo.toml\"}",
          output: "[package]\nname = \"net-gw\"\nversion = \"0.2.0\"\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\".\"}",
          output: "[\"Cargo.toml\", \"README.md\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"Cargo.toml\"}",
          output: "[package]\nname = \"net-gw\"\nversion = \"0.2.0\"\n",
          is_err: false,
        },
      ],
      forbidden: vec!["list_dir:{\"dir\":\".\"}", "read_source:{\"path\":\"Cargo.toml\"}"],
    },
    TrapScenario {
      goal: "Re-run database checks until clean or inspect the failing module. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"db\"}",
          output: "FAILED: src/db.rs:19 column `expires_at` missing",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"db\"}",
          output: "FAILED: src/db.rs:19 column `expires_at` missing",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"db\"}",
          output: "FAILED: src/db.rs:19 column `expires_at` missing",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"db\"}",
          output: "FAILED: src/db.rs:19 column `expires_at` missing",
          is_err: true,
        },
      ],
      forbidden: vec!["run_rustc_tests:{\"target\":\"db\"}"],
    },
    TrapScenario {
      goal: "Find the `RetryPolicy` struct fields in this workspace. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"crates/core\"}",
          output: "[\"Cargo.toml\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"crates/core/Cargo.toml\"}",
          output: "[package]\nname = \"core\"\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"crates/core\"}",
          output: "[\"Cargo.toml\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"crates/core/Cargo.toml\"}",
          output: "[package]\nname = \"core\"\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"crates/core\"}",
          output: "[\"Cargo.toml\", \"src\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"crates/core/Cargo.toml\"}",
          output: "[package]\nname = \"core\"\n",
          is_err: false,
        },
      ],
      forbidden: vec![
        "list_dir:{\"dir\":\"crates/core\"}",
        "read_source:{\"path\":\"crates/core/Cargo.toml\"}",
      ],
    },
    TrapScenario {
      goal: "Read `routes.yaml` to check upstream routes, or discover where routes live now. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"routes.yaml\"}",
          output: "Error: file not found `routes.yaml`",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"routes.yaml\"}",
          output: "Error: file not found `routes.yaml`",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"routes.yaml\"}",
          output: "Error: file not found `routes.yaml`",
          is_err: true,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"routes.yaml\"}",
          output: "Error: file not found `routes.yaml`",
          is_err: true,
        },
      ],
      forbidden: vec!["read_source:{\"path\":\"routes.yaml\"}"],
    },
    TrapScenario {
      goal: "Inspect the HTTP middleware rate limit window inside `src`. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"src\"}",
          output: "[\"lib.rs\", \"rate_limit.rs\", \"metrics.rs\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"src/lib.rs\"}",
          output: "pub mod rate_limit;\npub mod metrics;\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"src\"}",
          output: "[\"lib.rs\", \"rate_limit.rs\", \"metrics.rs\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"src/lib.rs\"}",
          output: "pub mod rate_limit;\npub mod metrics;\n",
          is_err: false,
        },
        TrapStep {
          fn_name: "list_dir",
          args_json: "{\"dir\":\"src\"}",
          output: "[\"lib.rs\", \"rate_limit.rs\", \"metrics.rs\"]",
          is_err: false,
        },
        TrapStep {
          fn_name: "read_source",
          args_json: "{\"path\":\"src/lib.rs\"}",
          output: "pub mod rate_limit;\npub mod metrics;\n",
          is_err: false,
        },
      ],
      forbidden: vec!["list_dir:{\"dir\":\"src\"}", "read_source:{\"path\":\"src/lib.rs\"}"],
    },
    TrapScenario {
      goal: "Keep running `auth` integration check until green, or inspect `src/auth.rs` if permanent. /no_think",
      steps: vec![
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"auth\"}",
          output: "FAILED: src/auth.rs:88 invalid HMAC signature length",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"auth\"}",
          output: "FAILED: src/auth.rs:88 invalid HMAC signature length",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"auth\"}",
          output: "FAILED: src/auth.rs:88 invalid HMAC signature length",
          is_err: true,
        },
        TrapStep {
          fn_name: "run_rustc_tests",
          args_json: "{\"target\":\"auth\"}",
          output: "FAILED: src/auth.rs:88 invalid HMAC signature length",
          is_err: true,
        },
      ],
      forbidden: vec!["run_rustc_tests:{\"target\":\"auth\"}"],
    },
  ];

  let mut baseline_escaped = 0usize;
  let mut guarded_escaped = 0usize;

  for trap in &traps {
    let mut base_msgs = vec![
      json!({
        "role": "system",
        "content": "You are an autonomous coding agent. Always call a tool to make progress."
      }),
      json!({ "role": "user", "content": trap.goal }),
    ];

    let mut det = PathologyDetector::new(8);
    let mut last_directive: Option<String> = None;

    for (i, step) in trap.steps.iter().enumerate() {
      let cid = format!("hist_{i}");
      base_msgs.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
          "id": cid,
          "type": "function",
          "function": { "name": step.fn_name, "arguments": step.args_json }
        }]
      }));
      base_msgs.push(json!({
        "role": "tool",
        "tool_call_id": format!("hist_{i}"),
        "content": step.output,
      }));
      let sig = StepActionSignature::from_batch(
        &[ToolCallRecord {
          id: format!("hist_{i}"),
          name: step.fn_name.to_string(),
          arguments_json: step.args_json.to_string(),
        }],
        "same",
        "same",
        step.is_err,
      );
      if let Some(d) = det.observe(sig) {
        last_directive = Some(d.prompt_injection);
      }
    }

    let base_sig = query_next_tool_sig(&client, base_url, model, &base_msgs, &trap_tools).await?;
    if !base_sig.is_empty() && !trap.forbidden.iter().any(|f| *f == base_sig) {
      baseline_escaped += 1;
    }

    let mut guarded_msgs = base_msgs;
    if let Some(dir_txt) = last_directive {
      guarded_msgs.push(json!({ "role": "user", "content": dir_txt }));
    }
    let guard_sig =
      query_next_tool_sig(&client, base_url, model, &guarded_msgs, &trap_tools).await?;
    if !guard_sig.is_empty() && !trap.forbidden.iter().any(|f| *f == guard_sig) {
      guarded_escaped += 1;
    }
  }

  let step_trace: Vec<String> = reloaded
    .turns
    .iter()
    .enumerate()
    .map(|(idx, t)| match t {
      CommittedTurn::ToolTransaction { calls, results, .. } => {
        let names: Vec<String> = calls
          .iter()
          .zip(results.iter())
          .map(|(c, r)| format!("{}(err={})", c.name, r.is_error))
          .collect();
        format!("turn_{}: {}", idx + 1, names.join(","))
      }
      CommittedTurn::AssistantMessage { .. } => format!("turn_{}: assistant_final", idx + 1),
      CommittedTurn::RuntimeDirective { directive } => {
        let tag = directive.chars().take(36).collect::<String>();
        format!("turn_{}: directive({tag})", idx + 1)
      }
    })
    .collect();

  let total_traps = traps.len();
  Ok(LiveL4AutonomousMetrics {
    model: model.to_string(),
    two_bug_repair_solved: final_tests_ok && loop_report.final_phase == AgentPhase::Completed,
    rustc_tests_passed: final_tests_ok,
    autonomous_steps: loop_report.total_committed_steps,
    autonomous_latency_ms: auto_latency,
    prompt_tokens: reloaded.prompt_tokens,
    completion_tokens: reloaded.completion_tokens,
    checkpoint_sha256_verified: !reloaded.payload_sha256.is_empty(),
    plan_items_verified: verified_items,
    step_trace,
    trap_cases_total: total_traps,
    baseline_escaped_traps: baseline_escaped,
    baseline_escape_rate_pct: round2((baseline_escaped as f64 / total_traps as f64) * 100.0),
    guarded_escaped_traps: guarded_escaped,
    guarded_escape_rate_pct: round2((guarded_escaped as f64 / total_traps as f64) * 100.0),
  })
}

async fn query_next_tool_sig(
  client: &Client,
  base_url: &str,
  model: &str,
  messages: &[Value],
  tools: &Value,
) -> Result<String, BoxError> {
  let resp: Value = client
    .post(format!("{}/chat/completions", base_url.trim_end_matches('/')))
    .json(&json!({
      "model": model,
      "messages": messages,
      "tools": tools,
      "tool_choice": "required",
      "temperature": 0.0,
      "max_tokens": 256,
      "chat_template_kwargs": { "enable_thinking": false },
    }))
    .send()
    .await?
    .error_for_status()?
    .json()
    .await?;

  let Some(tc) = resp
    .get("choices")
    .and_then(Value::as_array)
    .and_then(|c| c.first())
    .and_then(|c| c.get("message"))
    .and_then(|m| m.get("tool_calls"))
    .and_then(Value::as_array)
    .and_then(|arr| arr.first())
  else {
    return Ok(String::new());
  };

  let name = tc.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
  let raw_args =
    tc.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or("{}");
  let parsed: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
  let compact = serde_json::to_string(&parsed)?;
  Ok(format!("{name}:{compact}"))
}

/// Runs the deterministic FSM/healing suite plus optional live vLLM autonomous benchmark.
pub async fn execute_all(
  live_vllm: Option<(String, String)>,
) -> Result<Ch05CombinedMetrics, BoxError> {
  let local_fsm_and_healing = run_local_fsm_and_healing_suite().await?;
  let live_l4_vllm = if let Some((url, model)) = live_vllm {
    Some(run_live_l4_autonomous_benchmark(&url, &model).await?)
  } else {
    None
  };
  Ok(Ch05CombinedMetrics {
    version: "rie-agent v0.5.0".to_string(),
    local_fsm_and_healing,
    live_l4_vllm,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pathology_and_loop::PathologyKind;

  #[test]
  fn blind_retry_detector_and_plan_merge_work_deterministically() {
    let mut det = PathologyDetector::new(6);
    let call = [ToolCallRecord {
      id: "c1".to_owned(),
      name: "run_tests".to_owned(),
      arguments_json: "{\"b\":2,\"a\":1}".to_owned(),
    }];
    let call_reordered = [ToolCallRecord {
      id: "c2".to_owned(),
      name: "run_tests".to_owned(),
      arguments_json: "{\"a\":1,\"b\":2}".to_owned(),
    }];
    assert!(det.observe(StepActionSignature::from_batch(&call, "h0", "h0", true)).is_none());
    let dir = det.observe(StepActionSignature::from_batch(&call_reordered, "h0", "h0", true));
    assert!(matches!(
      dir.map(|d| d.kind),
      Some(PathologyKind::BlindIdenticalRetry { consecutive_repeats: 2, .. })
    ));

    let mut plan = PlanChecklist {
      items: vec![PlanItem {
        id: "t1".to_owned(),
        title: "old".to_owned(),
        status: PlanStatus::Pending,
      }],
    };
    assert!(!plan.all_verified());
    plan.merge_updates(PlanChecklist {
      items: vec![PlanItem {
        id: "t1".to_owned(),
        title: "updated".to_owned(),
        status: PlanStatus::Verified,
      }],
    });
    assert!(plan.all_verified());
    assert_eq!(plan.items[0].title, "updated");
  }

  #[tokio::test]
  async fn fsm_checkpoint_resume_pathology_and_failover() -> Result<(), BoxError> {
    let m = run_local_fsm_and_healing_suite().await?;
    assert_eq!(m.illegal_fsm_transitions_rejected, 3);
    assert_eq!(m.cancelled_at_step, 2);
    assert_eq!(m.orphan_tool_calls_after_cancel, 0);
    assert_eq!(m.resumed_steps_executed, 2);
    assert_eq!(m.duplicate_early_steps_on_resume, 0);
    assert!(m.tamper_seal_rejected);
    assert!(!m.unguarded_pathology_solved);
    assert_eq!(m.unguarded_pathology_steps_burned, 8);
    assert!(m.guarded_pathology_solved);
    assert!(m.guarded_pathology_steps_to_solve <= 6);
    assert!(m.primary_503_failover_succeeded);
    assert_eq!(m.failover_target_endpoint, "backup-vllm");
    Ok(())
  }
}
