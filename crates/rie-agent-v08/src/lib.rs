//! `rie-agent-v08`: Reactive multi-agent swarm bus & RAII Git worktree isolation pool.
//!
//! Covers:
//! - Role-based tool capability firewalls (`Coordinator`, `Researcher`, `WorktreeCoder`, `Verifier`)
//! - Event-driven `ReactiveSwarmBus` (`Semaphore` + `mpsc` + `JoinSet` + lock-free `SegQueue` + cascading `CancellationToken`)
//! - CPU-parallel Rayon file scanning & compact digest distillation (eliminating monolithic coordinator token bloat)
//! - Zero-object-copy `WorktreePool` with lossless `git merge-tree --write-tree` conflict detection and RAII `Drop` cleanup

pub mod git_worktree_pool;
pub mod subagent_bus_and_roles;

use std::path::Path;
use std::time::{Duration, Instant};

use reqwest::Client;
use rie_agent_core::{BoxError, build_local_no_proxy_client, round2, sha256_prefix_hex};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

use crate::git_worktree_pool::{MergePrecheck, WorktreePool, run_rustc_test_in_dir};
use crate::subagent_bus_and_roles::{
  ReactiveSwarmBus, SubagentBudget, SubagentDigest, SubagentRole, SubagentTaskSpec, SwarmError,
  ToolCapability, compare_cumulative_coordinator_tokens, parallel_scan_rust_files,
};

pub const BUGGY_CHECKSUM_RS: &str = r#"pub fn rolling_frame_checksum(bytes: &[u8]) -> u32 {
  let mut acc: u32 = 0;
  // BUG: skips last byte because of `bytes.len().saturating_sub(1)` upper bound!
  for idx in 0..bytes.len().saturating_sub(1) {
    acc = acc.wrapping_mul(31).wrapping_add(u32::from(bytes[idx]));
  }
  acc
}
"#;

pub const FIXED_CHECKSUM_RS: &str = r#"pub fn rolling_frame_checksum(bytes: &[u8]) -> u32 {
  let mut acc: u32 = 0;
  for &b in bytes {
    acc = acc.wrapping_mul(31).wrapping_add(u32::from(b));
  }
  acc
}
"#;

pub const BUGGY_QUOTA_RS: &str = r#"pub fn remaining_token_quota(max_quota: u64, consumed: u64) -> u64 {
  // BUG: wrapping_sub underflows to u64::MAX when consumed > max_quota!
  max_quota.wrapping_sub(consumed)
}
"#;

pub const FIXED_QUOTA_RS: &str = r#"pub fn remaining_token_quota(max_quota: u64, consumed: u64) -> u64 {
  max_quota.saturating_sub(consumed)
}
"#;

pub const LIB_RS_WITH_TESTS: &str = r#"pub mod checksum;
pub mod quota;

#[cfg(test)]
mod tests {
  use crate::checksum::rolling_frame_checksum;
  use crate::quota::remaining_token_quota;

  #[test]
  fn checksum_includes_final_byte() {
    assert_eq!(rolling_frame_checksum(&[10, 20]), 10 * 31 + 20);
    assert_eq!(rolling_frame_checksum(&[7]), 7);
  }

  #[test]
  fn quota_never_underflows_past_zero() {
    assert_eq!(remaining_token_quota(1000, 350), 650);
    assert_eq!(remaining_token_quota(500, 900), 0);
  }
}
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineSwarmReport {
  pub researcher_write_blocked: bool,
  pub rayon_files_scanned: usize,
  pub evidence_seal_prefix: String,
  pub monolithic_4turn_tokens: usize,
  pub swarm_4turn_tokens: usize,
  pub coordinator_token_saved_pct: f64,
  pub merged_main_rustc_tests_passed: bool,
  pub merge_tree_conflict_caught: bool,
  pub registered_worktrees_after_cleanup: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveSwarmMetrics {
  pub gpu_model: String,
  pub chat_model: String,
  pub serial_monolithic_wall_ms: f64,
  pub parallel_swarm_wall_ms: f64,
  pub wall_speedup_ratio: f64,
  pub monolithic_coordinator_prompt_tokens: usize,
  pub swarm_coordinator_prompt_tokens: usize,
  pub coordinator_token_reduction_ratio: f64,
  pub merged_main_tests_passed: bool,
  pub rival_conflict_caught_pre_merge: bool,
  pub registered_worktrees_after_cleanup: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch08CombinedMetrics {
  pub version: String,
  pub offline_swarm_worktrees: OfflineSwarmReport,
  pub live_l4_vllm: Option<LiveSwarmMetrics>,
}

pub fn populate_buggy_workspace(repo_root: &Path) -> Result<Vec<String>, SwarmError> {
  let src_dir = repo_root.join("src");
  let docs_dir = repo_root.join("telemetry_logs");
  std::fs::create_dir_all(&src_dir).map_err(|e| SwarmError::Io(e.to_string()))?;
  std::fs::create_dir_all(&docs_dir).map_err(|e| SwarmError::Io(e.to_string()))?;

  std::fs::write(src_dir.join("checksum.rs"), BUGGY_CHECKSUM_RS)
    .map_err(|e| SwarmError::Io(e.to_string()))?;
  std::fs::write(src_dir.join("quota.rs"), BUGGY_QUOTA_RS)
    .map_err(|e| SwarmError::Io(e.to_string()))?;
  std::fs::write(src_dir.join("lib.rs"), LIB_RS_WITH_TESTS)
    .map_err(|e| SwarmError::Io(e.to_string()))?;

  let mut all_rel_files =
    vec!["src/checksum.rs".to_string(), "src/quota.rs".to_string(), "src/lib.rs".to_string()];
  for idx in 0..8 {
    let rel = format!("telemetry_logs/shard_trace_{idx:02}.log");
    let mut noisy = String::with_capacity(2400);
    for line_no in 0..32 {
      noisy.push_str(&format!(
        "[2026-11-22T08:{idx:02}:{line_no:02}Z] INFO gateway::shard_{idx} healthy=true latency_us={} bytes_in=4096\n",
        180 + idx * 7 + line_no
      ));
    }
    std::fs::write(repo_root.join(&rel), noisy).map_err(|e| SwarmError::Io(e.to_string()))?;
    all_rel_files.push(rel);
  }
  Ok(all_rel_files)
}

#[derive(Deserialize)]
struct VllmChatResp {
  choices: Vec<VllmChoice>,
  usage: Option<VllmUsage>,
}

#[derive(Deserialize)]
struct VllmChoice {
  message: VllmMsg,
}

#[derive(Deserialize)]
struct VllmMsg {
  content: Option<String>,
}

#[derive(Deserialize)]
struct VllmUsage {
  prompt_tokens: usize,
}

async fn request_rust_module_fix(
  http: &Client,
  chat_url: &str,
  model: &str,
  module_name: &str,
  buggy_code: &str,
  extra_context: &str,
) -> Result<(String, usize), SwarmError> {
  let url = format!("{}/chat/completions", chat_url.trim_end_matches('/'));
  let prompt = format!(
    "{extra_context}\nFix the Rust bug in `{module_name}` so all unit tests pass. \
     Output ONLY the complete valid Rust source code for `{module_name}` with no markdown fences and no explanation. /no_think\n\n\
     Current `{module_name}`:\n{buggy_code}"
  );
  let body = json!({
    "model": model,
    "temperature": 0.0,
    "max_tokens": 512,
    "chat_template_kwargs": { "enable_thinking": false },
    "messages": [
      { "role": "system", "content": "You are an expert Rust systems programmer. Return pure compilable Rust source code only." },
      { "role": "user", "content": prompt }
    ]
  });
  let resp = http
    .post(&url)
    .json(&body)
    .send()
    .await
    .map_err(|e| SwarmError::Http(format!("vLLM request failed: {e}")))?;
  if !resp.status().is_success() {
    let st = resp.status();
    let txt = resp.text().await.unwrap_or_default();
    return Err(SwarmError::Http(format!("vLLM HTTP {st}: {txt}")));
  }
  let parsed: VllmChatResp =
    resp.json().await.map_err(|e| SwarmError::Http(format!("vLLM JSON error: {e}")))?;
  let raw = parsed.choices.first().and_then(|c| c.message.content.clone()).unwrap_or_default();
  let prompt_toks = parsed.usage.map(|u| u.prompt_tokens).unwrap_or(0);
  Ok((strip_code_fences(&raw), prompt_toks))
}

fn strip_code_fences(raw: &str) -> String {
  let trimmed = raw.trim();
  if let Some(after_open) = trimmed.strip_prefix("```") {
    let body = match after_open.find('\n') {
      Some(nl) => &after_open[nl + 1..],
      None => after_open,
    };
    if let Some(end_fence) = body.rfind("```") {
      return body[..end_fence].trim().to_string();
    }
  }
  trimmed.to_string()
}

async fn ask_coordinator_plan(
  http: &Client,
  chat_url: &str,
  model: &str,
  context_block: &str,
) -> Result<usize, SwarmError> {
  let url = format!("{}/chat/completions", chat_url.trim_end_matches('/'));
  let body = json!({
    "model": model,
    "temperature": 0.0,
    "max_tokens": 192,
    "chat_template_kwargs": { "enable_thinking": false },
    "messages": [
      { "role": "system", "content": "You are the Swarm Coordinator." },
      {
        "role": "user",
        "content": format!(
          "Review the workspace findings below and state a 2-bullet merge verification plan:\n{}\n/no_think",
          context_block
        )
      }
    ]
  });
  let resp = http
    .post(&url)
    .json(&body)
    .send()
    .await
    .map_err(|e| SwarmError::Http(format!("coordinator call failed: {e}")))?;
  let parsed: VllmChatResp =
    resp.json().await.map_err(|e| SwarmError::Http(format!("coordinator JSON error: {e}")))?;
  Ok(parsed.usage.map(|u| u.prompt_tokens).unwrap_or(0))
}

async fn run_live_vllm_swarm_benchmark(
  chat_url: &str,
  chat_model: &str,
  gpu_name: &str,
) -> Result<LiveSwarmMetrics, SwarmError> {
  let http = build_local_no_proxy_client(Duration::from_secs(60))
    .map_err(|e| SwarmError::Http(format!("http build error: {e}")))?;

  let temp_mono = TempDir::new().map_err(|e| SwarmError::Io(e.to_string()))?;
  let mono_pool = WorktreePool::init_repo(temp_mono.path()).await?;
  let all_files = populate_buggy_workspace(mono_pool.repo_root())?;
  mono_pool.commit_main_baseline("initial buggy workspace").await?;

  let mut raw_workspace_dump = String::new();
  for rel in &all_files {
    let txt = std::fs::read_to_string(mono_pool.repo_root().join(rel))
      .map_err(|e| SwarmError::Io(e.to_string()))?;
    raw_workspace_dump.push_str(&format!("=== {rel} ===\n{txt}\n"));
  }

  let t_mono = Instant::now();
  let (_, p_tok1) = request_rust_module_fix(
    &http,
    chat_url,
    chat_model,
    "src/checksum.rs",
    BUGGY_CHECKSUM_RS,
    &raw_workspace_dump,
  )
  .await?;
  let (_, p_tok2) = request_rust_module_fix(
    &http,
    chat_url,
    chat_model,
    "src/quota.rs",
    BUGGY_QUOTA_RS,
    &raw_workspace_dump,
  )
  .await?;
  let p_tok3 = ask_coordinator_plan(&http, chat_url, chat_model, &raw_workspace_dump).await?;
  let serial_wall_ms = t_mono.elapsed().as_secs_f64() * 1000.0;
  let monolithic_prompt_tokens = p_tok1 + p_tok2 + p_tok3;

  let temp_swarm = TempDir::new().map_err(|e| SwarmError::Io(e.to_string()))?;
  let pool = WorktreePool::init_repo(temp_swarm.path()).await?;
  let swarm_files = populate_buggy_workspace(pool.repo_root())?;
  pool.commit_main_baseline("initial buggy workspace").await?;

  let t_swarm = Instant::now();
  let reports = parallel_scan_rust_files(SubagentRole::Researcher, pool.repo_root(), &swarm_files)?;
  let mut compact_digest = String::new();
  for rep in &reports {
    if !rep.suspicious_lines.is_empty() {
      compact_digest.push_str(&format!(
        "- {} (fns={:?}): {:?}\n",
        rep.rel_path, rep.pub_fn_names, rep.suspicious_lines
      ));
    }
  }

  let lease_checksum = pool.lease_branch("feat/fix-checksum", "main").await?;
  let lease_quota = pool.lease_branch("feat/fix-quota", "main").await?;
  let lease_rival = pool.lease_branch("feat/rival-quota-conflict", "main").await?;

  let http_c1 = http.clone();
  let http_c2 = http.clone();
  let url_c1 = chat_url.to_string();
  let url_c2 = chat_url.to_string();
  let mdl_c1 = chat_model.to_string();
  let mdl_c2 = chat_model.to_string();
  let digest_c1 = compact_digest.clone();
  let digest_c2 = compact_digest.clone();

  let coder1 = tokio::spawn(async move {
    let (fixed, _) = request_rust_module_fix(
      &http_c1,
      &url_c1,
      &mdl_c1,
      "src/checksum.rs",
      BUGGY_CHECKSUM_RS,
      &digest_c1,
    )
    .await?;
    lease_checksum.write_rel_file(SubagentRole::WorktreeCoder, "src/checksum.rs", &fixed)?;
    lease_checksum.commit_all("fix(checksum): include final byte in rolling hash").await?;
    Ok::<_, SwarmError>(lease_checksum)
  });

  let coder2 = tokio::spawn(async move {
    let (fixed, _) = request_rust_module_fix(
      &http_c2,
      &url_c2,
      &mdl_c2,
      "src/quota.rs",
      BUGGY_QUOTA_RS,
      &digest_c2,
    )
    .await?;
    lease_quota.write_rel_file(SubagentRole::WorktreeCoder, "src/quota.rs", &fixed)?;
    lease_quota.commit_all("fix(quota): use saturating_sub to prevent underflow").await?;
    Ok::<_, SwarmError>(lease_quota)
  });

  let swarm_coord_tokens =
    ask_coordinator_plan(&http, chat_url, chat_model, &compact_digest).await?;

  let lease_checksum = coder1.await.map_err(|e| SwarmError::Io(format!("coder1 join: {e}")))??;
  let lease_quota = coder2.await.map_err(|e| SwarmError::Io(format!("coder2 join: {e}")))??;

  pool.merge_lease_into_main(SubagentRole::Coordinator, lease_checksum).await?;
  pool.merge_lease_into_main(SubagentRole::Coordinator, lease_quota).await?;

  let (merged_ok, _) = run_rustc_test_in_dir(pool.repo_root(), "src/lib.rs").await?;
  let parallel_wall_ms = t_swarm.elapsed().as_secs_f64() * 1000.0;

  lease_rival.write_rel_file(
    SubagentRole::WorktreeCoder,
    "src/quota.rs",
    "pub fn remaining_token_quota(max_quota: u64, consumed: u64) -> u64 { max_quota.saturating_sub(consumed + 1) }\n",
  )?;
  lease_rival.commit_all("feat(rival): conflicting quota formula").await?;
  let rival_check = pool.precheck_three_way_merge("main", &lease_rival.branch_name).await?;
  let conflict_caught = matches!(rival_check, MergePrecheck::Conflicted { .. });
  drop(lease_rival);

  let remaining_worktrees = pool.registered_worktree_count().await?;
  let reduction = if monolithic_prompt_tokens > 0 {
    1.0 - (swarm_coord_tokens as f64) / (monolithic_prompt_tokens as f64)
  } else {
    0.0
  };

  Ok(LiveSwarmMetrics {
    gpu_model: gpu_name.to_string(),
    chat_model: chat_model.to_string(),
    serial_monolithic_wall_ms: round2(serial_wall_ms),
    parallel_swarm_wall_ms: round2(parallel_wall_ms),
    wall_speedup_ratio: round2(serial_wall_ms / parallel_wall_ms.max(1.0)),
    monolithic_coordinator_prompt_tokens: monolithic_prompt_tokens,
    swarm_coordinator_prompt_tokens: swarm_coord_tokens,
    coordinator_token_reduction_ratio: (reduction * 10_000.0).round() / 10_000.0,
    merged_main_tests_passed: merged_ok,
    rival_conflict_caught_pre_merge: conflict_caught,
    registered_worktrees_after_cleanup: remaining_worktrees,
  })
}

/// Runs deterministic offline multi-agent RBAC, Rayon scan, Git worktree isolation, 3-way
/// merge-tree conflict detection, and RAII cleanup verification, plus optional live vLLM run.
pub async fn execute_all(
  live_target: Option<(String, String, String)>,
) -> Result<Ch08CombinedMetrics, BoxError> {
  let researcher_mutate = SubagentRole::Researcher.enforce(ToolCapability::MutateWorkspace);
  let bus = ReactiveSwarmBus::new(4);
  let root_cancel = CancellationToken::new();

  let digests_res =
    bus
      .execute_fanout(
        root_cancel,
        vec![
          SubagentTaskSpec {
            agent_id: "researcher-1".to_string(),
            role: SubagentRole::Researcher,
            budget: SubagentBudget::default(),
            simulated_steps: 3,
            step_tokens: 1800,
            step_delay_ms: 8,
            raw_payload: "x".repeat(24_000),
            distilled_summary:
              "checksum.rs skips final byte via saturating_sub(1); fix loop range.".to_string(),
          },
          SubagentTaskSpec {
            agent_id: "researcher-2".to_string(),
            role: SubagentRole::Researcher,
            budget: SubagentBudget::default(),
            simulated_steps: 3,
            step_tokens: 1800,
            step_delay_ms: 8,
            raw_payload: "y".repeat(24_000),
            distilled_summary:
              "quota.rs uses wrapping_sub causing u64::MAX underflow; use saturating_sub."
                .to_string(),
          },
        ],
      )
      .await;

  let mut digests: Vec<SubagentDigest> = Vec::new();
  for item in digests_res {
    digests.push(item?);
  }
  let (mono_toks, swarm_toks) = compare_cumulative_coordinator_tokens(600, &digests, 4);

  let temp = TempDir::new()?;
  let pool = WorktreePool::init_repo(temp.path()).await?;
  let files = populate_buggy_workspace(pool.repo_root())?;
  pool.commit_main_baseline("baseline buggy workspace").await?;

  let scan_reports = parallel_scan_rust_files(SubagentRole::Researcher, pool.repo_root(), &files)?;

  let w_checksum = pool.lease_branch("feat/fix-checksum", "main").await?;
  let w_quota = pool.lease_branch("feat/fix-quota", "main").await?;
  let w_conflict = pool.lease_branch("feat/conflict-quota", "main").await?;

  w_checksum.write_rel_file(SubagentRole::WorktreeCoder, "src/checksum.rs", FIXED_CHECKSUM_RS)?;
  w_checksum.commit_all("fix(checksum): full slice iteration").await?;

  w_quota.write_rel_file(SubagentRole::WorktreeCoder, "src/quota.rs", FIXED_QUOTA_RS)?;
  w_quota.commit_all("fix(quota): saturating_sub").await?;

  w_conflict.write_rel_file(
    SubagentRole::WorktreeCoder,
    "src/quota.rs",
    "pub fn remaining_token_quota(max_quota: u64, _consumed: u64) -> u64 { max_quota }\n",
  )?;
  w_conflict.commit_all("fix(quota): conflicting impl").await?;

  pool.merge_lease_into_main(SubagentRole::Coordinator, w_checksum).await?;
  pool.merge_lease_into_main(SubagentRole::Coordinator, w_quota).await?;

  let (main_tests_ok, _) = run_rustc_test_in_dir(pool.repo_root(), "src/lib.rs").await?;
  let conflict_precheck = pool.precheck_three_way_merge("main", &w_conflict.branch_name).await?;
  drop(w_conflict);
  let final_worktree_count = pool.registered_worktree_count().await?;

  let offline = OfflineSwarmReport {
    researcher_write_blocked: researcher_mutate.is_err(),
    rayon_files_scanned: scan_reports.len(),
    evidence_seal_prefix: sha256_prefix_hex(b"rie-agent-v08", 6),
    monolithic_4turn_tokens: mono_toks,
    swarm_4turn_tokens: swarm_toks,
    coordinator_token_saved_pct: round2((1.0 - (swarm_toks as f64) / (mono_toks as f64)) * 100.0),
    merged_main_rustc_tests_passed: main_tests_ok,
    merge_tree_conflict_caught: matches!(conflict_precheck, MergePrecheck::Conflicted { .. }),
    registered_worktrees_after_cleanup: final_worktree_count,
  };

  let live = match live_target {
    Some((chat_url, chat_model, gpu_name)) => {
      Some(run_live_vllm_swarm_benchmark(&chat_url, &chat_model, &gpu_name).await?)
    }
    None => None,
  };

  Ok(Ch08CombinedMetrics {
    version: "rie-agent-v0.8.0".to_string(),
    offline_swarm_worktrees: offline,
    live_l4_vllm: live,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn role_firewall_budget_cap_and_cascading_cancellation() -> Result<(), SwarmError> {
    assert!(SubagentRole::Researcher.enforce(ToolCapability::ReadWorkspace).is_ok());
    assert!(matches!(
      SubagentRole::Researcher.enforce(ToolCapability::MutateWorkspace),
      Err(SwarmError::RoleCapabilityViolation { .. })
    ));

    let bus = ReactiveSwarmBus::new(4);
    let outcomes = bus
      .execute_fanout(
        CancellationToken::new(),
        vec![
          SubagentTaskSpec {
            agent_id: "healthy-researcher".to_string(),
            role: SubagentRole::Researcher,
            budget: SubagentBudget { max_steps: 4, max_tokens: 4000 },
            simulated_steps: 2,
            step_tokens: 800,
            step_delay_ms: 2,
            raw_payload: "raw-content".repeat(200),
            distilled_summary: "concise summary".to_string(),
          },
          SubagentTaskSpec {
            agent_id: "runaway-researcher".to_string(),
            role: SubagentRole::Researcher,
            budget: SubagentBudget { max_steps: 2, max_tokens: 1000 },
            simulated_steps: 6,
            step_tokens: 700,
            step_delay_ms: 2,
            raw_payload: "runaway".to_string(),
            distilled_summary: "never reached".to_string(),
          },
        ],
      )
      .await;
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes.iter().any(Result::is_ok));
    assert!(outcomes.iter().any(|r| matches!(r, Err(SwarmError::BudgetExhausted { .. }))));
    assert!(bus.drained_trail_len() >= 4);

    let cancel_root = CancellationToken::new();
    let trigger = cancel_root.clone();
    tokio::spawn(async move {
      tokio::time::sleep(Duration::from_millis(15)).await;
      trigger.cancel();
    });
    let t0 = Instant::now();
    let cancelled = bus
      .execute_fanout(
        cancel_root,
        (0..4)
          .map(|i| SubagentTaskSpec {
            agent_id: format!("worker-{i}"),
            role: SubagentRole::Researcher,
            budget: SubagentBudget::default(),
            simulated_steps: 10,
            step_tokens: 100,
            step_delay_ms: 500,
            raw_payload: String::new(),
            distilled_summary: String::new(),
          })
          .collect(),
      )
      .await;
    assert!(t0.elapsed() < Duration::from_millis(250));
    assert!(cancelled.iter().all(|r| matches!(r, Err(SwarmError::Cancelled { .. }))));
    Ok(())
  }

  #[tokio::test]
  async fn git_worktree_concurrent_isolation_merge_precheck_and_raii_drop() -> Result<(), SwarmError>
  {
    let dir = TempDir::new().map_err(|e| SwarmError::Io(e.to_string()))?;
    let pool = WorktreePool::init_repo(dir.path()).await?;
    let files = populate_buggy_workspace(pool.repo_root())?;
    pool.commit_main_baseline("initial buggy state").await?;
    assert!(subagent_bus_and_roles::estimate_tokens("sample") >= 1);

    let (baseline_ok, _) = run_rustc_test_in_dir(pool.repo_root(), "src/lib.rs").await?;
    assert!(!baseline_ok);

    let scanned = parallel_scan_rust_files(SubagentRole::Researcher, pool.repo_root(), &files)?;
    assert_eq!(scanned.len(), 11);

    let lease_a = pool.lease_branch("feat/fix-checksum", "main").await?;
    let lease_b = pool.lease_branch("feat/fix-quota", "main").await?;
    let lease_c_conflict = pool.lease_branch("feat/conflict-quota", "main").await?;
    let lease_d_aborted = pool.lease_branch("feat/aborted-experiment", "main").await?;
    assert_eq!(pool.registered_worktree_count().await?, 5);

    drop(lease_d_aborted);
    assert_eq!(pool.registered_worktree_count().await?, 4);

    lease_a.write_rel_file(SubagentRole::WorktreeCoder, "src/checksum.rs", FIXED_CHECKSUM_RS)?;
    assert!(
      lease_a
        .read_rel_file(SubagentRole::Researcher, "src/checksum.rs")?
        .contains("for &b in bytes")
    );
    lease_a.commit_all("fix checksum").await?;

    lease_b.write_rel_file(SubagentRole::WorktreeCoder, "src/quota.rs", FIXED_QUOTA_RS)?;
    lease_b.commit_all("fix quota").await?;

    lease_c_conflict.write_rel_file(
      SubagentRole::WorktreeCoder,
      "src/quota.rs",
      "pub fn remaining_token_quota(_m: u64, _c: u64) -> u64 { 42 }\n",
    )?;
    lease_c_conflict.commit_all("conflicting quota edit").await?;

    pool.merge_lease_into_main(SubagentRole::Coordinator, lease_a).await?;
    pool.merge_lease_into_main(SubagentRole::Coordinator, lease_b).await?;

    let (merged_ok, _) = run_rustc_test_in_dir(pool.repo_root(), "src/lib.rs").await?;
    assert!(merged_ok);

    let conflict_res =
      pool.merge_lease_into_main(SubagentRole::Coordinator, lease_c_conflict).await;
    assert!(matches!(conflict_res, Err(SwarmError::MergeConflict { .. })));

    assert_eq!(pool.registered_worktree_count().await?, 1);
    assert_eq!(pool.active_lease_count(), 0);
    Ok(())
  }
}
