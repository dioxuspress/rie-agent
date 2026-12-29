use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crossbeam::queue::SegQueue;
use rayon::prelude::*;
use rie_agent_core::sha256_hex;
use serde::{Deserialize, Serialize};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info_span};

#[derive(Debug)]
pub enum SwarmError {
  RoleCapabilityViolation { role: SubagentRole, attempted: ToolCapability },
  BudgetExhausted { agent_id: String, reason: String },
  Cancelled { agent_id: String },
  Git(String),
  MergeConflict { branch: String, details: String },
  Io(String),
  Http(String),
}

impl std::fmt::Display for SwarmError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::RoleCapabilityViolation { role, attempted } => {
        write!(f, "role {role:?} is forbidden from invoking capability {attempted:?}")
      }
      Self::BudgetExhausted { agent_id, reason } => {
        write!(f, "subagent `{agent_id}` exhausted budget: {reason}")
      }
      Self::Cancelled { agent_id } => write!(f, "subagent `{agent_id}` cancelled by parent tree"),
      Self::Git(msg) => write!(f, "git error: {msg}"),
      Self::MergeConflict { branch, details } => {
        write!(f, "3-way merge conflict on `{branch}`: {details}")
      }
      Self::Io(msg) => write!(f, "io error: {msg}"),
      Self::Http(msg) => write!(f, "http error: {msg}"),
    }
  }
}

impl std::error::Error for SwarmError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubagentRole {
  Coordinator,
  Researcher,
  WorktreeCoder,
  Verifier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolCapability {
  ReadWorkspace,
  SearchSymbols,
  MutateWorkspace,
  RunCompilerTests,
  ManageWorktreeMerge,
}

impl SubagentRole {
  pub fn allows(self, cap: ToolCapability) -> bool {
    match self {
      Self::Coordinator => matches!(
        cap,
        ToolCapability::ReadWorkspace
          | ToolCapability::SearchSymbols
          | ToolCapability::ManageWorktreeMerge
      ),
      Self::Researcher => {
        matches!(cap, ToolCapability::ReadWorkspace | ToolCapability::SearchSymbols)
      }
      Self::WorktreeCoder => matches!(
        cap,
        ToolCapability::ReadWorkspace
          | ToolCapability::SearchSymbols
          | ToolCapability::MutateWorkspace
          | ToolCapability::RunCompilerTests
      ),
      Self::Verifier => {
        matches!(cap, ToolCapability::ReadWorkspace | ToolCapability::RunCompilerTests)
      }
    }
  }

  pub fn enforce(self, cap: ToolCapability) -> Result<(), SwarmError> {
    if self.allows(cap) {
      Ok(())
    } else {
      Err(SwarmError::RoleCapabilityViolation { role: self, attempted: cap })
    }
  }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SubagentBudget {
  pub max_steps: usize,
  pub max_tokens: usize,
}

impl Default for SubagentBudget {
  fn default() -> Self {
    Self { max_steps: 6, max_tokens: 8_192 }
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentDigest {
  pub agent_id: String,
  pub role: SubagentRole,
  pub raw_intermediate_tokens_isolated: usize,
  pub digest_tokens_returned: usize,
  pub sha256_evidence_seal: String,
  pub summary: String,
  pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SwarmBusEvent {
  Spawned { agent_id: String, role: SubagentRole },
  Completed(SubagentDigest),
  Failed { agent_id: String, error: String },
}

pub fn estimate_tokens(text: &str) -> usize {
  text.len().div_ceil(4).max(1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSymbolReport {
  pub rel_path: String,
  pub approx_tokens: usize,
  pub pub_fn_names: Vec<String>,
  pub suspicious_lines: Vec<String>,
}

/// CPU-parallel workspace scanner powered by `Rayon` work-stealing (`par_iter`),
/// permitted only to roles holding `ToolCapability::SearchSymbols`.
pub fn parallel_scan_rust_files(
  role: SubagentRole,
  root: &Path,
  rel_paths: &[String],
) -> Result<Vec<FileSymbolReport>, SwarmError> {
  role.enforce(ToolCapability::SearchSymbols)?;
  let reports: Vec<FileSymbolReport> = rel_paths
    .par_iter()
    .filter_map(|rel| {
      let full = root.join(rel);
      let text = std::fs::read_to_string(full).ok()?;
      let mut pub_fn_names = Vec::new();
      let mut suspicious_lines = Vec::new();
      for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub fn ")
          && let Some(name) = rest.split('(').next()
        {
          pub_fn_names.push(name.trim().to_string());
        }
        if trimmed.contains("BUG")
          || trimmed.contains("wrapping_sub")
          || trimmed.contains("saturating")
          || trimmed.contains("off-by-one")
          || trimmed.contains("> max_quota")
          || trimmed.contains("< max_quota")
        {
          suspicious_lines.push(format!("L{}: {}", idx + 1, trimmed));
        }
      }
      Some(FileSymbolReport {
        rel_path: rel.clone(),
        approx_tokens: estimate_tokens(&text),
        pub_fn_names,
        suspicious_lines,
      })
    })
    .collect();
  Ok(reports)
}

pub struct SubagentTaskSpec {
  pub agent_id: String,
  pub role: SubagentRole,
  pub budget: SubagentBudget,
  pub simulated_steps: usize,
  pub step_tokens: usize,
  pub step_delay_ms: u64,
  pub raw_payload: String,
  pub distilled_summary: String,
}

/// Event-driven reactive fan-out orchestrator (Zero Polling!):
/// - Bounded concurrency via `tokio::sync::Semaphore`
/// - Reactive wakeup via `mpsc` + `JoinSet`
/// - Lock-free telemetry trail via `crossbeam::queue::SegQueue`
/// - Cascading cancellation via `CancellationToken::child_token()`
pub struct ReactiveSwarmBus {
  max_concurrency: usize,
  telemetry_trail: Arc<SegQueue<SwarmBusEvent>>,
}

impl ReactiveSwarmBus {
  pub fn new(max_concurrency: usize) -> Self {
    Self { max_concurrency: max_concurrency.max(1), telemetry_trail: Arc::new(SegQueue::new()) }
  }

  pub async fn execute_fanout(
    &self,
    parent_cancel: CancellationToken,
    specs: Vec<SubagentTaskSpec>,
  ) -> Vec<Result<SubagentDigest, SwarmError>> {
    let sem = Arc::new(Semaphore::new(self.max_concurrency));
    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<SwarmBusEvent>();
    let mut join_set = JoinSet::new();

    for spec in specs {
      let permit_pool = Arc::clone(&sem);
      let child_cancel = parent_cancel.child_token();
      let tx = event_tx.clone();
      let trail = Arc::clone(&self.telemetry_trail);

      let span = info_span!(
        "subagent_worker",
        agent_id = %spec.agent_id,
        role = ?spec.role
      );

      join_set.spawn(
        async move {
          let Ok(_permit) = permit_pool.acquire_owned().await else {
            return Err(SwarmError::Io("semaphore closed".to_string()));
          };
          let spawn_ev =
            SwarmBusEvent::Spawned { agent_id: spec.agent_id.clone(), role: spec.role };
          trail.push(spawn_ev.clone());
          let _ = tx.send(spawn_ev);

          let t0 = Instant::now();
          let mut used_tokens = 0usize;

          for step_idx in 1..=spec.simulated_steps {
            if step_idx > spec.budget.max_steps {
              let err = SwarmError::BudgetExhausted {
                agent_id: spec.agent_id.clone(),
                reason: format!("step {step_idx} exceeded max_steps={}", spec.budget.max_steps),
              };
              let fail_ev =
                SwarmBusEvent::Failed { agent_id: spec.agent_id, error: err.to_string() };
              trail.push(fail_ev.clone());
              let _ = tx.send(fail_ev);
              return Err(err);
            }

            tokio::select! {
              biased;
              () = child_cancel.cancelled() => {
                let err = SwarmError::Cancelled {
                  agent_id: spec.agent_id.clone(),
                };
                let fail_ev = SwarmBusEvent::Failed {
                  agent_id: spec.agent_id,
                  error: err.to_string(),
                };
                trail.push(fail_ev.clone());
                let _ = tx.send(fail_ev);
                return Err(err);
              }
              () = tokio::time::sleep(std::time::Duration::from_millis(spec.step_delay_ms)) => {}
            }

            used_tokens += spec.step_tokens;
            if used_tokens > spec.budget.max_tokens {
              let err = SwarmError::BudgetExhausted {
                agent_id: spec.agent_id.clone(),
                reason: format!(
                  "used_tokens={used_tokens} exceeded max_tokens={}",
                  spec.budget.max_tokens
                ),
              };
              let fail_ev =
                SwarmBusEvent::Failed { agent_id: spec.agent_id, error: err.to_string() };
              trail.push(fail_ev.clone());
              let _ = tx.send(fail_ev);
              return Err(err);
            }
          }

          let raw_tokens = estimate_tokens(&spec.raw_payload).max(used_tokens);
          let digest = SubagentDigest {
            agent_id: spec.agent_id,
            role: spec.role,
            raw_intermediate_tokens_isolated: raw_tokens,
            digest_tokens_returned: estimate_tokens(&spec.distilled_summary),
            sha256_evidence_seal: sha256_hex(spec.raw_payload.as_bytes()),
            summary: spec.distilled_summary,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
          };
          let done_ev = SwarmBusEvent::Completed(digest.clone());
          trail.push(done_ev.clone());
          let _ = tx.send(done_ev);
          Ok(digest)
        }
        .instrument(span),
      );
    }

    drop(event_tx);

    let drain_events = tokio::spawn(async move {
      let mut count = 0usize;
      while event_rx.recv().await.is_some() {
        count += 1;
      }
      count
    });

    let mut outcomes = Vec::new();
    while let Some(joined) = join_set.join_next().await {
      match joined {
        Ok(res) => outcomes.push(res),
        Err(join_err) => outcomes.push(Err(SwarmError::Io(format!("join error: {join_err}")))),
      }
    }
    let _ = drain_events.await;
    outcomes
  }

  pub fn drained_trail_len(&self) -> usize {
    self.telemetry_trail.len()
  }
}

/// Compares cumulative prompt tokens across `coordinator_turns` between:
/// 1) Monolithic agent stuffing raw intermediate file reads directly into coordinator history;
/// 2) Role-isolated Subagents returning only compact structured `SubagentDigest`s.
pub fn compare_cumulative_coordinator_tokens(
  base_system_tokens: usize,
  digests: &[SubagentDigest],
  coordinator_turns: usize,
) -> (usize, usize) {
  let raw_noise_sum: usize = digests.iter().map(|d| d.raw_intermediate_tokens_isolated).sum();
  let compact_digest_sum: usize = digests.iter().map(|d| d.digest_tokens_returned).sum();

  let mut monolithic_total = 0usize;
  let mut swarm_total = 0usize;
  for turn in 1..=coordinator_turns {
    monolithic_total += base_system_tokens + raw_noise_sum + turn * 90;
    swarm_total += base_system_tokens + compact_digest_sum + turn * 90;
  }
  (monolithic_total, swarm_total)
}
