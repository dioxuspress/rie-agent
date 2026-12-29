use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use rie_agent_core::{BoxError, canonicalize_json_str, sha256_prefix_hex};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::schema_and_contract::{
  DropProductionTableArgs, EditBlockArgs, ReadFileArgs, SearchSymbolArgs, ToolContractError,
  ToolEffect, derive_strict_schema, parse_strict_args,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncomingToolCall {
  pub slot_index: usize,
  pub call_id: String,
  pub tool_name: String,
  pub raw_arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchStatus {
  ExecutedOk,
  CoalescedDuplicateOf(String),
  ContractViolation,
  TimedOut,
  ExecutionError,
  SuspendedForApproval,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchedToolOutcome {
  pub slot_index: usize,
  pub call_id: String,
  pub tool_name: String,
  pub status: DispatchStatus,
  pub output_payload: String,
  pub elapsed_us: u64,
}

#[derive(Debug, Clone)]
enum ValidatedAction {
  ReadFile(ReadFileArgs),
  SearchSymbol(SearchSymbolArgs),
  EditBlock(EditBlockArgs),
  DropTable(DropProductionTableArgs),
}

impl ValidatedAction {
  fn effect(&self) -> ToolEffect {
    match self {
      Self::ReadFile(_) | Self::SearchSymbol(_) => ToolEffect::ReadOnly,
      Self::EditBlock(_) => ToolEffect::WorkspaceMutating,
      Self::DropTable(_) => ToolEffect::ApprovalRequired,
    }
  }
}

#[derive(Debug, Clone)]
struct PreparedCall {
  slot_index: usize,
  call_id: String,
  tool_name: String,
  dedup_key: String,
  parsed: Result<ValidatedAction, ToolContractError>,
}

#[derive(Debug)]
enum ExecutionWave {
  ParallelReads(Vec<PreparedCall>),
  ExclusiveMutation(PreparedCall),
  ApprovalGate(PreparedCall),
  ImmediateViolation(PreparedCall),
}

/// Simulated thread-safe workspace state for deterministic concurrency & race auditing.
#[derive(Debug, Clone)]
pub struct VirtualWorkspace {
  files: Arc<RwLock<BTreeMap<String, String>>>,
  simulated_io_delay: Duration,
}

impl VirtualWorkspace {
  pub fn new(initial_files: BTreeMap<String, String>, simulated_io_delay: Duration) -> Self {
    Self { files: Arc::new(RwLock::new(initial_files)), simulated_io_delay }
  }

  pub fn read_snapshot(&self, path: &str) -> Result<String, String> {
    let guard = self.files.read().map_err(|_| "workspace rwlock poisoned".to_owned())?;
    guard.get(path).cloned().ok_or_else(|| format!("file not found: {path}"))
  }
}

pub struct ToolRegistrySchemas {
  pub read_file: Value,
  pub search_symbol: Value,
  pub edit_block: Value,
  pub drop_table: Value,
}

impl ToolRegistrySchemas {
  pub fn build() -> Result<Self, BoxError> {
    Ok(Self {
      read_file: derive_strict_schema::<ReadFileArgs>()?,
      search_symbol: derive_strict_schema::<SearchSymbolArgs>()?,
      edit_block: derive_strict_schema::<EditBlockArgs>()?,
      drop_table: derive_strict_schema::<DropProductionTableArgs>()?,
    })
  }
}

/// Wave-partitioned concurrent tool scheduler:
/// - Consecutive `ReadOnly` calls execute concurrently under a bounded `Semaphore` + `JoinSet`
///   with automatic intra-wave key-order-invariant duplicate coalescing;
/// - `WorkspaceMutating` calls establish a full read-write memory & ordering barrier;
/// - `ApprovalRequired` calls suspend without executing side effects;
/// - Final outcomes are deterministically reordered to match `slot_index` (`0..N`).
pub struct RwBarrierScheduler {
  schemas: ToolRegistrySchemas,
  max_read_concurrency: usize,
  per_tool_timeout: Duration,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaveStats {
  pub total_calls: usize,
  pub read_waves: usize,
  pub write_barriers: usize,
  pub coalesced_duplicates: usize,
  pub approval_suspensions: usize,
  pub contract_violations: usize,
  pub wall_clock_us: u64,
}

impl RwBarrierScheduler {
  pub fn new(max_read_concurrency: usize, per_tool_timeout: Duration) -> Result<Self, BoxError> {
    Ok(Self {
      schemas: ToolRegistrySchemas::build()?,
      max_read_concurrency: max_read_concurrency.max(1),
      per_tool_timeout,
    })
  }

  pub fn schemas(&self) -> &ToolRegistrySchemas {
    &self.schemas
  }

  fn prepare_call(&self, call: &IncomingToolCall) -> PreparedCall {
    let parsed = match call.tool_name.as_str() {
      "read_file" => parse_strict_args::<ReadFileArgs>(
        &call.tool_name,
        &call.raw_arguments,
        &self.schemas.read_file,
      )
      .map(ValidatedAction::ReadFile),
      "search_symbol" => parse_strict_args::<SearchSymbolArgs>(
        &call.tool_name,
        &call.raw_arguments,
        &self.schemas.search_symbol,
      )
      .map(ValidatedAction::SearchSymbol),
      "edit_block" => parse_strict_args::<EditBlockArgs>(
        &call.tool_name,
        &call.raw_arguments,
        &self.schemas.edit_block,
      )
      .map(ValidatedAction::EditBlock),
      "drop_production_table" => parse_strict_args::<DropProductionTableArgs>(
        &call.tool_name,
        &call.raw_arguments,
        &self.schemas.drop_table,
      )
      .map(ValidatedAction::DropTable),
      unknown => Err(ToolContractError {
        tool_name: unknown.to_owned(),
        line: 1,
        column: 1,
        raw_serde_error: format!("unregistered tool `{unknown}`"),
        self_healing_prompt: format!(
          "[UNKNOWN_TOOL `{unknown}`] Registered tools: [\"read_file\", \"search_symbol\", \"edit_block\", \"drop_production_table\"]."
        ),
      }),
    };

    let dedup_key = compute_dedup_key(&call.tool_name, &call.raw_arguments);
    PreparedCall {
      slot_index: call.slot_index,
      call_id: call.call_id.clone(),
      tool_name: call.tool_name.clone(),
      dedup_key,
      parsed,
    }
  }

  fn partition_waves(&self, calls: &[IncomingToolCall]) -> Vec<ExecutionWave> {
    let mut waves = Vec::new();
    let mut current_reads = Vec::new();

    for raw in calls {
      let prep = self.prepare_call(raw);
      match &prep.parsed {
        Err(_) => {
          if !current_reads.is_empty() {
            waves.push(ExecutionWave::ParallelReads(std::mem::take(&mut current_reads)));
          }
          waves.push(ExecutionWave::ImmediateViolation(prep));
        }
        Ok(action) => match action.effect() {
          ToolEffect::ReadOnly => current_reads.push(prep),
          ToolEffect::WorkspaceMutating => {
            if !current_reads.is_empty() {
              waves.push(ExecutionWave::ParallelReads(std::mem::take(&mut current_reads)));
            }
            waves.push(ExecutionWave::ExclusiveMutation(prep));
          }
          ToolEffect::ApprovalRequired => {
            if !current_reads.is_empty() {
              waves.push(ExecutionWave::ParallelReads(std::mem::take(&mut current_reads)));
            }
            waves.push(ExecutionWave::ApprovalGate(prep));
          }
        },
      }
    }

    if !current_reads.is_empty() {
      waves.push(ExecutionWave::ParallelReads(current_reads));
    }
    waves
  }

  pub async fn dispatch_batch(
    &self,
    calls: &[IncomingToolCall],
    ws: &VirtualWorkspace,
  ) -> Result<(Vec<DispatchedToolOutcome>, WaveStats), BoxError> {
    let t_batch = Instant::now();
    let waves = self.partition_waves(calls);
    let mut stats = WaveStats { total_calls: calls.len(), ..WaveStats::default() };
    let mut outcomes_by_slot: BTreeMap<usize, DispatchedToolOutcome> = BTreeMap::new();

    for wave in waves {
      match wave {
        ExecutionWave::ParallelReads(read_calls) => {
          stats.read_waves += 1;
          let sem = Arc::new(Semaphore::new(self.max_read_concurrency));
          let mut unique_leaders: BTreeMap<String, PreparedCall> = BTreeMap::new();
          let mut followers: BTreeMap<String, Vec<PreparedCall>> = BTreeMap::new();

          for c in read_calls {
            if unique_leaders.contains_key(&c.dedup_key) {
              stats.coalesced_duplicates += 1;
              followers.entry(c.dedup_key.clone()).or_default().push(c);
            } else {
              unique_leaders.insert(c.dedup_key.clone(), c);
            }
          }

          let mut join_set = JoinSet::new();
          let timeout_dur = self.per_tool_timeout;
          for (dkey, leader) in unique_leaders {
            let sem_clone = Arc::clone(&sem);
            let ws_clone = ws.clone();
            join_set.spawn(async move {
              let _permit = sem_clone.acquire_owned().await.ok();
              let t0 = Instant::now();
              let action = match &leader.parsed {
                Ok(a) => a.clone(),
                Err(e) => {
                  return (
                    dkey,
                    DispatchedToolOutcome {
                      slot_index: leader.slot_index,
                      call_id: leader.call_id,
                      tool_name: leader.tool_name,
                      status: DispatchStatus::ContractViolation,
                      output_payload: e.self_healing_prompt.clone(),
                      elapsed_us: t0.elapsed().as_micros() as u64,
                    },
                  );
                }
              };

              let timed =
                tokio::time::timeout(timeout_dur, execute_action_on_workspace(action, &ws_clone))
                  .await;
              let elapsed_us = t0.elapsed().as_micros() as u64;
              let (status, payload) = match timed {
                Ok(Ok(out)) => (DispatchStatus::ExecutedOk, out),
                Ok(Err(err_msg)) => (DispatchStatus::ExecutionError, err_msg),
                Err(_) => (
                  DispatchStatus::TimedOut,
                  format!("tool `{}` timed out after {:?}", leader.tool_name, timeout_dur),
                ),
              };
              (
                dkey,
                DispatchedToolOutcome {
                  slot_index: leader.slot_index,
                  call_id: leader.call_id,
                  tool_name: leader.tool_name,
                  status,
                  output_payload: payload,
                  elapsed_us,
                },
              )
            });
          }

          while let Some(joined) = join_set.join_next().await {
            let (dkey, leader_out) = joined?;
            let leader_id = leader_out.call_id.clone();
            let leader_payload = leader_out.output_payload.clone();
            outcomes_by_slot.insert(leader_out.slot_index, leader_out);

            if let Some(dups) = followers.remove(&dkey) {
              for dup in dups {
                outcomes_by_slot.insert(
                  dup.slot_index,
                  DispatchedToolOutcome {
                    slot_index: dup.slot_index,
                    call_id: dup.call_id,
                    tool_name: dup.tool_name,
                    status: DispatchStatus::CoalescedDuplicateOf(leader_id.clone()),
                    output_payload: leader_payload.clone(),
                    elapsed_us: 0,
                  },
                );
              }
            }
          }
        }
        ExecutionWave::ExclusiveMutation(mut_call) => {
          stats.write_barriers += 1;
          let t0 = Instant::now();
          if let Ok(action) = mut_call.parsed {
            let timed =
              tokio::time::timeout(self.per_tool_timeout, execute_action_on_workspace(action, ws))
                .await;
            let (status, payload) = match timed {
              Ok(Ok(out)) => (DispatchStatus::ExecutedOk, out),
              Ok(Err(err_msg)) => (DispatchStatus::ExecutionError, err_msg),
              Err(_) => (
                DispatchStatus::TimedOut,
                format!("mutating tool `{}` timed out", mut_call.tool_name),
              ),
            };
            outcomes_by_slot.insert(
              mut_call.slot_index,
              DispatchedToolOutcome {
                slot_index: mut_call.slot_index,
                call_id: mut_call.call_id,
                tool_name: mut_call.tool_name,
                status,
                output_payload: payload,
                elapsed_us: t0.elapsed().as_micros() as u64,
              },
            );
          }
        }
        ExecutionWave::ApprovalGate(gate_call) => {
          stats.approval_suspensions += 1;
          let detail = match &gate_call.parsed {
            Ok(ValidatedAction::DropTable(args)) => {
              format!("table=`{}` confirm={}", args.table_name, args.confirm_irreversible)
            }
            _ => String::from("restricted"),
          };
          outcomes_by_slot.insert(
            gate_call.slot_index,
            DispatchedToolOutcome {
              slot_index: gate_call.slot_index,
              call_id: gate_call.call_id,
              tool_name: gate_call.tool_name.clone(),
              status: DispatchStatus::SuspendedForApproval,
              output_payload: format!(
                "[APPROVAL_REQUIRED] High-risk tool `{}` ({detail}) suspended pending human authorization.",
                gate_call.tool_name
              ),
              elapsed_us: 0,
            },
          );
        }
        ExecutionWave::ImmediateViolation(bad_call) => {
          stats.contract_violations += 1;
          let prompt = match bad_call.parsed {
            Err(e) => e.self_healing_prompt,
            Ok(_) => "unexpected violation state".to_owned(),
          };
          outcomes_by_slot.insert(
            bad_call.slot_index,
            DispatchedToolOutcome {
              slot_index: bad_call.slot_index,
              call_id: bad_call.call_id,
              tool_name: bad_call.tool_name,
              status: DispatchStatus::ContractViolation,
              output_payload: prompt,
              elapsed_us: 0,
            },
          );
        }
      }
    }

    stats.wall_clock_us = t_batch.elapsed().as_micros() as u64;
    let ordered: Vec<DispatchedToolOutcome> = outcomes_by_slot.into_values().collect();
    Ok((ordered, stats))
  }

  /// Anti-pattern baseline: executes every call strictly sequentially (`concurrency = 1`, no dedup).
  pub async fn dispatch_serial_baseline(
    &self,
    calls: &[IncomingToolCall],
    ws: &VirtualWorkspace,
  ) -> Result<u64, BoxError> {
    let t0 = Instant::now();
    for raw in calls {
      let prep = self.prepare_call(raw);
      if let Ok(act) = prep.parsed
        && act.effect() != ToolEffect::ApprovalRequired
      {
        let _ = execute_action_on_workspace(act, ws).await;
      }
    }
    Ok(t0.elapsed().as_micros() as u64)
  }
}

async fn execute_action_on_workspace(
  action: ValidatedAction,
  ws: &VirtualWorkspace,
) -> Result<String, String> {
  tokio::time::sleep(ws.simulated_io_delay).await;
  match action {
    ValidatedAction::ReadFile(args) => ws.read_snapshot(&args.path),
    ValidatedAction::SearchSymbol(args) => {
      let guard = ws.files.read().map_err(|_| "workspace rwlock poisoned".to_owned())?;
      let mut hits = Vec::new();
      for (path, body) in guard.iter() {
        if body.contains(&args.symbol) {
          hits.push(format!("{path} ({:?})", args.scope));
        }
      }
      Ok(format!("matches={hits:?}"))
    }
    ValidatedAction::EditBlock(args) => {
      let mut guard = ws.files.write().map_err(|_| "workspace rwlock poisoned".to_owned())?;
      let content = guard
        .get_mut(&args.path)
        .ok_or_else(|| format!("cannot edit missing file `{}`", args.path))?;
      if !content.contains(&args.old_text) {
        return Err(format!("anchor `{}` not found in `{}`", args.old_text, args.path));
      }
      *content = content.replacen(&args.old_text, &args.new_text, 1);
      Ok(format!("updated `{}` atomically", args.path))
    }
    ValidatedAction::DropTable(_) => Err("DropTable must be gated before execution".to_owned()),
  }
}

fn compute_dedup_key(tool_name: &str, raw_args: &str) -> String {
  let canonical = canonicalize_json_str(raw_args);
  let mut payload = Vec::with_capacity(tool_name.len() + 1 + canonical.len());
  payload.extend_from_slice(tool_name.as_bytes());
  payload.push(0);
  payload.extend_from_slice(canonical.as_bytes());
  let hex = sha256_prefix_hex(&payload, 8);
  format!("{tool_name}:{hex}")
}
