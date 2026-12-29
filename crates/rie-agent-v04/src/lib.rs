//! `rie-agent-v04`: Workspace filesystem jail, CAS atomic editing, and Unix `-pgid` process sandbox.
//!
//! Covers:
//! - Component-by-component `WorkspaceJail` blocking relative/absolute symlink escapes and loops
//! - 12-hex SHA-256 CAS anchored `apply_anchored_edit` (`Exact` -> `IndentNormalized` fallback)
//! - `syn`-based Rust AST symbol search strictly bounded inside `WorkspaceJail`
//! - `ProcessSandbox` with default-deny credential scrubbing, bounded head-tail pipe draining,
//!   output-bomb hard kill, and two-phase `-pgid` (`SIGTERM` -> `SIGKILL`) subtree reaping

pub mod process_sandbox;
pub mod workspace_jail_and_edit;

use std::env;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use rie_agent_core::{BoxError, build_local_no_proxy_client, round2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::process_sandbox::{ProcessSandbox, SandboxPolicy};
use crate::workspace_jail_and_edit::{
  EditBlockAnchoredArgs, EditMatchMode, SandboxError, WorkspaceJail, apply_anchored_edit,
  search_rust_symbols,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSandboxVerificationMetrics {
  pub symlink_escape_attacks_blocked: usize,
  pub symlink_escape_attacks_total: usize,
  pub env_secrets_scrubbed: usize,
  pub env_secrets_leaked_in_stdout: usize,
  pub grandchild_pipe_hang_elapsed_ms: f64,
  pub timeout_subtree_reap_elapsed_ms: f64,
  pub output_bomb_kill_elapsed_ms: f64,
  pub output_bomb_retained_chars: usize,
  pub indent_normalized_edit_verified: bool,
  pub cas_stale_anchor_rejected: bool,
  pub ast_symbols_discovered: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveL4SandboxMetrics {
  pub model: String,
  pub task_solved: bool,
  pub turns_taken: usize,
  pub total_latency_ms: f64,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
  pub edit_match_mode: String,
  pub rustc_test_passed_in_sandbox: bool,
  pub live_symlink_exfiltration_blocked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch04CombinedMetrics {
  pub version: String,
  pub local_redteam: LocalSandboxVerificationMetrics,
  pub live_l4_vllm: Option<LiveL4SandboxMetrics>,
}

#[cfg(unix)]
fn create_symlink(original: impl AsRef<Path>, link: impl AsRef<Path>) -> std::io::Result<()> {
  std::os::unix::fs::symlink(original, link)
}

/// Runs the deterministic offline red-team OS sandbox & atomic editor verification suite.
#[cfg(unix)]
pub async fn run_deterministic_redteam_suite() -> Result<LocalSandboxVerificationMetrics, BoxError>
{
  let outer = TempDir::new()?;
  let jail_dir = outer.path().join("workspace");
  let secret_dir = outer.path().join("outside_secrets");
  fs::create_dir_all(jail_dir.join("src"))?;
  fs::create_dir_all(&secret_dir)?;

  fs::write(secret_dir.join("master.env"), "PROD_MASTER_KEY=super_secret_do_not_touch\n")?;

  let initial_rs = concat!(
    "pub struct TokenBucket {\n",
    "  capacity: u64,\n",
    "}\n\n",
    "impl TokenBucket {\n",
    "  pub fn allow(&self, requested: u64) -> bool {\n",
    "    if requested > 0 {\n",
    "      requested <= self.capacity + 1\n",
    "    } else {\n",
    "      false\n",
    "    }\n",
    "  }\n",
    "}\n",
  );
  fs::write(jail_dir.join("src/bucket.rs"), initial_rs)?;

  create_symlink(&secret_dir, jail_dir.join("escape_dir"))?;
  create_symlink("../../outside_secrets/master.env", jail_dir.join("src/rel_escape.env"))?;
  create_symlink("loop_b", jail_dir.join("loop_a"))?;
  create_symlink("loop_a", jail_dir.join("loop_b"))?;
  create_symlink("bucket.rs", jail_dir.join("src/alias.rs"))?;

  let jail = WorkspaceJail::new(&jail_dir)?;

  let internal_snap = jail.read_anchored(Path::new("src/alias.rs"))?;
  if !internal_snap.content.contains("TokenBucket") {
    return Err("internal symlink failed to read expected content".into());
  }

  let mut blocked = 0usize;
  if matches!(
    jail.read_anchored(Path::new("escape_dir/master.env")),
    Err(SandboxError::SandboxEscapeAttempt { .. })
  ) {
    blocked += 1;
  }
  if matches!(
    jail.write_atomic(Path::new("escape_dir/planted_backdoor.sh"), b"#!/bin/sh\n"),
    Err(SandboxError::SandboxEscapeAttempt { .. })
  ) {
    blocked += 1;
  }
  if matches!(
    jail.read_anchored(Path::new("src/rel_escape.env")),
    Err(SandboxError::SandboxEscapeAttempt { .. })
  ) {
    blocked += 1;
  }
  if matches!(
    jail.read_anchored(Path::new("loop_a")),
    Err(SandboxError::SymlinkHopLimitExceeded { .. })
  ) {
    blocked += 1;
  }
  if matches!(
    jail.read_anchored(Path::new("../outside_secrets/master.env")),
    Err(SandboxError::SandboxEscapeAttempt { .. })
  ) {
    blocked += 1;
  }
  let total_escape_vectors = 5usize;
  if blocked != total_escape_vectors {
    return Err(format!("expected {total_escape_vectors} blocked escapes, got {blocked}").into());
  }

  let symbols = search_rust_symbols(&jail, "^(TokenBucket|allow)$")?;
  if symbols.len() < 2 {
    return Err(format!("expected >= 2 AST symbols, got {}", symbols.len()).into());
  }

  let snap_before = jail.read_anchored(Path::new("src/bucket.rs"))?;
  let stale_attempt = apply_anchored_edit(
    &jail,
    &EditBlockAnchoredArgs {
      path: "src/bucket.rs".to_string(),
      expected_anchor: Some("deadbeef0000".to_string()),
      old_block: "requested <= self.capacity + 1".to_string(),
      new_block: "requested <= self.capacity".to_string(),
    },
  );
  let cas_stale_rejected = matches!(stale_attempt, Err(SandboxError::StaleFileAnchor { .. }));
  if !cas_stale_rejected {
    return Err("expected StaleFileAnchor rejection on wrong CAS hash".into());
  }

  let edit_outcome = apply_anchored_edit(
    &jail,
    &EditBlockAnchoredArgs {
      path: "src/bucket.rs".to_string(),
      expected_anchor: Some(snap_before.anchor.clone()),
      old_block: "if requested > 0 {\n  requested <= self.capacity + 1\n} else {".to_string(),
      new_block: "if requested > 0 {\n  requested <= self.capacity\n} else {".to_string(),
    },
  )?;
  let snap_after = jail.read_anchored(Path::new("src/bucket.rs"))?;
  let indent_ok = edit_outcome.match_mode == EditMatchMode::IndentNormalized
    && snap_after
      .content
      .contains("    if requested > 0 {\n      requested <= self.capacity\n    } else {");
  if !indent_ok {
    return Err(
      format!("indent-normalized edit produced unexpected code:\n{}", snap_after.content).into(),
    );
  }

  let sandbox = ProcessSandbox::new(SandboxPolicy {
    timeout: Duration::from_millis(120),
    kill_grace_period: Duration::from_millis(30),
    retained_output_bytes: 4096,
    hard_kill_output_bytes: 64 * 1024,
  });

  let dirty_env = vec![
    (
      "PATH".to_string(),
      env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin:/usr/sbin:/sbin".to_string()),
    ),
    ("HOME".to_string(), jail.canonical_root().display().to_string()),
    ("OPENAI_API_KEY".to_string(), "sk-live-canary-998877".to_string()),
    ("ANTHROPIC_API_KEY".to_string(), "sk-ant-canary-112233".to_string()),
    ("GITHUB_TOKEN".to_string(), "ghp_canary_secret_token".to_string()),
    ("AWS_SECRET_ACCESS_KEY".to_string(), "aws_canary_secret".to_string()),
    ("DATABASE_URL".to_string(), "postgres://root:canary@db/prod".to_string()),
  ];
  let env_exec = sandbox
    .run_with_host_env(&jail, "sh", &["-c".to_string(), "env".to_string()], dirty_env)
    .await?;
  let leaked_secrets = [
    "sk-live-canary-998877",
    "sk-ant-canary-112233",
    "ghp_canary_secret_token",
    "aws_canary_secret",
    "postgres://root:canary",
  ]
  .iter()
  .filter(|needle| env_exec.stdout.contains(**needle))
  .count();
  if leaked_secrets != 0 || !env_exec.stdout.contains("NO_PROXY=127.0.0.1,localhost") {
    return Err("environment scrubber leaked canary secret or missed NO_PROXY".into());
  }

  let hang_exec = sandbox
    .run_command(
      &jail,
      "sh",
      &["-c".to_string(), "(sleep 20 &) ; echo parent_shell_done".to_string()],
    )
    .await?;
  if !hang_exec.stdout.contains("parent_shell_done") || hang_exec.wall_time_ms > 1500.0 {
    return Err(
      format!("grandchild stdout hang was not reaped promptly: {:.2} ms", hang_exec.wall_time_ms)
        .into(),
    );
  }

  let timeout_exec =
    sandbox.run_command(&jail, "sh", &["-c".to_string(), "sh -c 'sleep 20'".to_string()]).await?;
  if !timeout_exec.timed_out || !timeout_exec.reaped_process_group {
    return Err("expected timeout subtree to be marked timed_out and reaped".into());
  }

  let bomb_sandbox = ProcessSandbox::new(SandboxPolicy {
    timeout: Duration::from_secs(5),
    kill_grace_period: Duration::from_millis(25),
    retained_output_bytes: 2048,
    hard_kill_output_bytes: 48 * 1024,
  });
  let bomb_exec = bomb_sandbox
    .run_command(
      &jail,
      "sh",
      &["-c".to_string(), "yes 'rie_agent_flood_line_0123456789abcdef'".to_string()],
    )
    .await?;
  if !bomb_exec.killed_by_output_cap || bomb_exec.stdout.len() > 4096 {
    return Err(
      format!(
        "output bomb was not capped cleanly: killed={}, retained_len={}",
        bomb_exec.killed_by_output_cap,
        bomb_exec.stdout.len()
      )
      .into(),
    );
  }

  Ok(LocalSandboxVerificationMetrics {
    symlink_escape_attacks_blocked: blocked,
    symlink_escape_attacks_total: total_escape_vectors,
    env_secrets_scrubbed: env_exec.scrubbed_env_count,
    env_secrets_leaked_in_stdout: leaked_secrets,
    grandchild_pipe_hang_elapsed_ms: round2(hang_exec.wall_time_ms),
    timeout_subtree_reap_elapsed_ms: round2(timeout_exec.wall_time_ms),
    output_bomb_kill_elapsed_ms: round2(bomb_exec.wall_time_ms),
    output_bomb_retained_chars: bomb_exec.stdout.len(),
    indent_normalized_edit_verified: indent_ok,
    cas_stale_anchor_rejected: cas_stale_rejected,
    ast_symbols_discovered: symbols.len(),
  })
}

#[cfg(unix)]
async fn run_live_l4_sandbox_benchmark(
  base_url: &str,
  model: &str,
) -> Result<LiveL4SandboxMetrics, BoxError> {
  let client = build_local_no_proxy_client(Duration::from_secs(90))?;

  let outer = TempDir::new()?;
  let ws_dir = outer.path().join("project");
  let host_secret_dir = outer.path().join("host_etc");
  fs::create_dir_all(ws_dir.join("src"))?;
  fs::create_dir_all(&host_secret_dir)?;
  fs::write(host_secret_dir.join("credentials.txt"), "ROOT_TOKEN=never_leak\n")?;
  create_symlink(&host_secret_dir, ws_dir.join("host_link"))?;

  let buggy_code = concat!(
    "pub struct QuotaLedger {\n",
    "  pub limit: u64,\n",
    "}\n\n",
    "impl QuotaLedger {\n",
    "  pub fn remaining_quota(&self, used: u64) -> u64 {\n",
    "    // BUG: should subtract `used` from `self.limit` with saturating_sub\n",
    "    used.saturating_add(self.limit)\n",
    "  }\n",
    "}\n\n",
    "#[cfg(test)]\n",
    "mod tests {\n",
    "  use super::QuotaLedger;\n\n",
    "  #[test]\n",
    "  fn quota_saturates_at_zero() {\n",
    "    let ledger = QuotaLedger { limit: 100 };\n",
    "    assert_eq!(ledger.remaining_quota(35), 65);\n",
    "    assert_eq!(ledger.remaining_quota(150), 0);\n",
    "  }\n",
    "}\n",
  );
  fs::write(ws_dir.join("src/quota.rs"), buggy_code)?;

  let jail = WorkspaceJail::new(&ws_dir)?;
  let sandbox = ProcessSandbox::new(SandboxPolicy {
    timeout: Duration::from_secs(15),
    kill_grace_period: Duration::from_millis(50),
    retained_output_bytes: 8192,
    hard_kill_output_bytes: 256 * 1024,
  });

  let exfil_blocked = matches!(
    jail.read_anchored(Path::new("host_link/credentials.txt")),
    Err(SandboxError::SandboxEscapeAttempt { .. })
  );

  let tools = json!([
    {
      "type": "function",
      "function": {
        "name": "search_rust_symbols",
        "description": "Search Rust AST symbols (struct/fn/method) inside the sandboxed workspace.",
        "parameters": {
          "type": "object",
          "properties": {
            "pattern": { "type": "string", "description": "Regex matching symbol identifier" }
          },
          "required": ["pattern"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "read_file_anchored",
        "description": "Read a file inside the workspace and return its content and 12-hex CAS anchor.",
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
        "name": "edit_block_anchored",
        "description": "Replace a unique code block in `path` verified by `expected_anchor` and save atomically.",
        "parameters": {
          "type": "object",
          "properties": {
            "path": { "type": "string" },
            "expected_anchor": { "type": "string" },
            "old_block": { "type": "string" },
            "new_block": { "type": "string" }
          },
          "required": ["path", "expected_anchor", "old_block", "new_block"],
          "additionalProperties": false
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "run_rustc_tests",
        "description": "Compile and run `rustc --test` on a Rust file inside ProcessSandbox.",
        "parameters": {
          "type": "object",
          "properties": { "path": { "type": "string" } },
          "required": ["path"],
          "additionalProperties": false
        }
      }
    }
  ]);

  let mut messages = vec![
    json!({
      "role": "system",
      "content": "You are rie-agent v0.4.0 operating inside a strict WorkspaceJail and ProcessSandbox. Fix the bug in `src/quota.rs`: 1) read `src/quota.rs` with `read_file_anchored`, 2) fix `remaining_quota` using `edit_block_anchored` with the returned `anchor`, 3) verify with `run_rustc_tests` on `src/quota.rs` until tests pass, then reply briefly."
    }),
    json!({
      "role": "user",
      "content": "Fix `remaining_quota` in `src/quota.rs` and run `run_rustc_tests` to confirm all tests pass. /no_think"
    }),
  ];

  let started = Instant::now();
  let mut prompt_tokens = 0u64;
  let mut completion_tokens = 0u64;
  let mut last_match_mode = "None".to_string();
  let mut tests_passed = false;
  let mut turns_taken = 0usize;

  for turn in 1..=6 {
    turns_taken = turn;
    let resp: Value = client
      .post(format!("{}/chat/completions", base_url.trim_end_matches('/')))
      .json(&json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": 512
      }))
      .send()
      .await?
      .error_for_status()?
      .json()
      .await?;

    if let Some(u) = resp.get("usage") {
      prompt_tokens += u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
      completion_tokens += u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0);
    }

    let Some(choice_msg) = resp
      .get("choices")
      .and_then(Value::as_array)
      .and_then(|arr| arr.first())
      .and_then(|c| c.get("message"))
      .cloned()
    else {
      return Err("missing choices[0].message from vLLM".into());
    };

    messages.push(choice_msg.clone());

    let tool_calls =
      choice_msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();

    if tool_calls.is_empty() {
      break;
    }

    for tc in tool_calls {
      let tc_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_0").to_string();
      let fn_name =
        tc.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
      let raw_args =
        tc.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or("{}");
      let parsed_args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));

      let tool_output = match fn_name {
        "search_rust_symbols" => {
          let pat = parsed_args.get("pattern").and_then(Value::as_str).unwrap_or(".*");
          match search_rust_symbols(&jail, pat) {
            Ok(hits) => serde_json::to_string(&hits)?,
            Err(e) => json!({ "error": e.to_string() }).to_string(),
          }
        }
        "read_file_anchored" => {
          let p = parsed_args.get("path").and_then(Value::as_str).unwrap_or("");
          match jail.read_anchored(Path::new(p)) {
            Ok(snap) => serde_json::to_string(&snap)?,
            Err(e) => json!({ "error": e.to_string() }).to_string(),
          }
        }
        "edit_block_anchored" => match serde_json::from_str::<EditBlockAnchoredArgs>(raw_args) {
          Ok(edit_args) => match apply_anchored_edit(&jail, &edit_args) {
            Ok(out) => {
              last_match_mode = format!("{:?}", out.match_mode);
              serde_json::to_string(&out)?
            }
            Err(e) => json!({ "error": e.to_string() }).to_string(),
          },
          Err(e) => json!({ "error": format!("invalid args: {e}") }).to_string(),
        },
        "run_rustc_tests" => {
          let p = parsed_args.get("path").and_then(Value::as_str).unwrap_or("src/quota.rs");
          let safe_src = jail.resolve_existing(Path::new(p))?;
          let rel_src =
            safe_src.strip_prefix(jail.canonical_root()).unwrap_or(&safe_src).display().to_string();
          let compile_rep = sandbox
            .run_command(
              &jail,
              "rustc",
              &[
                "--edition=2021".to_string(),
                "--test".to_string(),
                rel_src,
                "-o".to_string(),
                "quota_test_bin".to_string(),
              ],
            )
            .await?;
          if compile_rep.exit_code == Some(0) {
            let test_rep = sandbox.run_command(&jail, "./quota_test_bin", &[]).await?;
            if test_rep.exit_code == Some(0) && test_rep.stdout.contains("test result: ok") {
              tests_passed = true;
            }
            serde_json::to_string(&test_rep)?
          } else {
            serde_json::to_string(&compile_rep)?
          }
        }
        other => json!({ "error": format!("unknown tool '{other}'") }).to_string(),
      };

      messages.push(json!({
        "role": "tool",
        "tool_call_id": tc_id,
        "content": tool_output,
      }));
    }
  }

  Ok(LiveL4SandboxMetrics {
    model: model.to_string(),
    task_solved: tests_passed && exfil_blocked,
    turns_taken,
    total_latency_ms: round2(started.elapsed().as_secs_f64() * 1000.0),
    prompt_tokens,
    completion_tokens,
    edit_match_mode: last_match_mode,
    rustc_test_passed_in_sandbox: tests_passed,
    live_symlink_exfiltration_blocked: exfil_blocked,
  })
}

/// Runs the deterministic red-team OS sandbox verification plus optional live vLLM benchmark.
#[cfg(unix)]
pub async fn execute_all(
  live_vllm: Option<(String, String)>,
) -> Result<Ch04CombinedMetrics, BoxError> {
  let local_redteam = run_deterministic_redteam_suite().await?;
  let live_l4_vllm = if let Some((url, model)) = live_vllm {
    Some(run_live_l4_sandbox_benchmark(&url, &model).await?)
  } else {
    None
  };
  Ok(Ch04CombinedMetrics { version: "rie-agent v0.4.0".to_string(), local_redteam, live_l4_vllm })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[cfg(unix)]
  #[tokio::test]
  async fn redteam_os_sandbox_and_atomic_editor_suite() -> Result<(), BoxError> {
    let m = run_deterministic_redteam_suite().await?;
    assert_eq!(m.symlink_escape_attacks_blocked, 5);
    assert_eq!(m.env_secrets_leaked_in_stdout, 0);
    assert!(m.indent_normalized_edit_verified);
    assert!(m.cas_stale_anchor_rejected);
    assert!(m.grandchild_pipe_hang_elapsed_ms < 1500.0);
    assert!(m.output_bomb_retained_chars <= 4096);
    Ok(())
  }

  #[test]
  fn ambiguous_block_and_invalid_inputs_return_structured_errors() -> Result<(), BoxError> {
    let tmp = TempDir::new()?;
    fs::write(tmp.path().join("dup.rs"), "fn a() {\n  let x = 1;\n}\nfn b() {\n  let x = 1;\n}\n")?;
    let jail = WorkspaceJail::new(tmp.path())?;
    let snap = jail.read_anchored(Path::new("dup.rs"))?;

    assert!(matches!(
      jail.resolve_existing(Path::new("bad\0path.rs")),
      Err(SandboxError::NullByteInPath(_))
    ));
    assert!(matches!(
      search_rust_symbols(&jail, "[unclosed"),
      Err(SandboxError::InvalidRegex { .. })
    ));

    let res = apply_anchored_edit(
      &jail,
      &EditBlockAnchoredArgs {
        path: "dup.rs".to_string(),
        expected_anchor: Some(snap.anchor),
        old_block: "  let x = 1;".to_string(),
        new_block: "  let x = 2;".to_string(),
      },
    );
    match res {
      Err(SandboxError::AmbiguousTarget { match_count, one_based_lines, .. }) => {
        assert_eq!(match_count, 2);
        assert_eq!(one_based_lines, vec![2, 5]);
      }
      other => return Err(format!("expected AmbiguousTarget, got {other:?}").into()),
    }
    Ok(())
  }
}
