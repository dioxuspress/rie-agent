use std::fmt;
use std::fs;
use std::path::Path;

use rie_agent_core::{sha256_hex, write_file_atomic};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug)]
pub enum LoopError {
  IllegalStateTransition { from: AgentPhase, to: AgentPhase },
  OrphanToolPairing(String),
  CheckpointIntegrityMismatch { expected_sha256: String, actual_sha256: String },
  AllEndpointsExhausted(String),
  Io { context: String, message: String },
  Json { context: String, message: String },
}

impl fmt::Display for LoopError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::IllegalStateTransition { from, to } => {
        write!(f, "illegal FSM state transition: {from:?} -> {to:?}")
      }
      Self::OrphanToolPairing(msg) => write!(f, "wire pairing invariant violated: {msg}"),
      Self::CheckpointIntegrityMismatch { expected_sha256, actual_sha256 } => write!(
        f,
        "checkpoint SHA-256 seal mismatch: expected {expected_sha256}, actual {actual_sha256}"
      ),
      Self::AllEndpointsExhausted(detail) => {
        write!(f, "all upstream model endpoints failed: {detail}")
      }
      Self::Io { context, message } => write!(f, "{context}: {message}"),
      Self::Json { context, message } => write!(f, "{context}: {message}"),
    }
  }
}

impl std::error::Error for LoopError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentPhase {
  Idle,
  Planning,
  ModelStreaming,
  PreToolGuard,
  ToolExecuting,
  Observing,
  Completed,
  CancelledWithCheckpoint,
  AbortedByBudget,
}

impl AgentPhase {
  pub fn is_terminal(self) -> bool {
    matches!(self, Self::Completed | Self::CancelledWithCheckpoint | Self::AbortedByBudget)
  }

  pub fn allows_transition_to(self, next: Self) -> bool {
    if self.is_terminal() {
      return false;
    }
    if matches!(next, Self::CancelledWithCheckpoint | Self::AbortedByBudget) {
      return true;
    }
    matches!(
      (self, next),
      (Self::Idle, Self::Planning | Self::ModelStreaming)
        | (Self::Planning, Self::ModelStreaming)
        | (Self::ModelStreaming, Self::PreToolGuard | Self::Observing | Self::Completed)
        | (Self::PreToolGuard, Self::ToolExecuting | Self::Observing)
        | (Self::ToolExecuting, Self::Observing)
        | (Self::Observing, Self::Planning | Self::ModelStreaming | Self::Completed)
    )
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentFsm {
  current: AgentPhase,
  history: Vec<AgentPhase>,
}

impl AgentFsm {
  pub fn new() -> Self {
    Self { current: AgentPhase::Idle, history: vec![AgentPhase::Idle] }
  }

  pub fn from_resumed_phase(resumed: AgentPhase) -> Self {
    let start = if resumed.is_terminal() { AgentPhase::Observing } else { resumed };
    Self { current: start, history: vec![start] }
  }

  pub fn current(&self) -> AgentPhase {
    self.current
  }

  pub fn history(&self) -> &[AgentPhase] {
    &self.history
  }

  pub fn transition(&mut self, next: AgentPhase) -> Result<(), LoopError> {
    if !self.current.allows_transition_to(next) {
      return Err(LoopError::IllegalStateTransition { from: self.current, to: next });
    }
    self.current = next;
    self.history.push(next);
    Ok(())
  }
}

impl Default for AgentFsm {
  fn default() -> Self {
    Self::new()
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
  Pending,
  InProgress,
  Verified,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanItem {
  pub id: String,
  #[serde(default)]
  pub title: String,
  pub status: PlanStatus,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanChecklist {
  pub items: Vec<PlanItem>,
}

impl PlanChecklist {
  pub fn all_verified(&self) -> bool {
    self.items.iter().all(|item| item.status == PlanStatus::Verified)
  }

  pub fn merge_updates(&mut self, incoming: PlanChecklist) {
    for inc in incoming.items {
      if let Some(existing) = self.items.iter_mut().find(|i| i.id == inc.id) {
        existing.status = inc.status;
        if !inc.title.is_empty() {
          existing.title = inc.title;
        }
      } else {
        self.items.push(inc);
      }
    }
  }

  pub fn pending_summaries(&self) -> Vec<String> {
    self
      .items
      .iter()
      .filter(|item| item.status != PlanStatus::Verified)
      .map(|item| format!("{}:{:?}", item.id, item.status))
      .collect()
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
  pub id: String,
  pub name: String,
  pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResultRecord {
  pub tool_call_id: String,
  pub output: String,
  pub is_error: bool,
}

/// Atomic commit unit: an assistant tool-call turn is persisted if and only if
/// every emitted `ToolCallRecord` has its paired `ToolResultRecord`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommittedTurn {
  ToolTransaction {
    assistant_text: Option<String>,
    calls: Vec<ToolCallRecord>,
    results: Vec<ToolResultRecord>,
  },
  AssistantMessage {
    content: String,
  },
  RuntimeDirective {
    directive: String,
  },
}

pub fn validate_committed_turns(turns: &[CommittedTurn]) -> Result<(), LoopError> {
  for (idx, turn) in turns.iter().enumerate() {
    if let CommittedTurn::ToolTransaction { calls, results, .. } = turn {
      if calls.is_empty() || calls.len() != results.len() {
        return Err(LoopError::OrphanToolPairing(format!(
          "turn {idx} has {} tool_calls vs {} tool_results",
          calls.len(),
          results.len()
        )));
      }
      for (call, res) in calls.iter().zip(results.iter()) {
        if call.id != res.tool_call_id {
          return Err(LoopError::OrphanToolPairing(format!(
            "turn {idx} mismatched tool_call_id '{}' vs '{}'",
            call.id, res.tool_call_id
          )));
        }
      }
    }
  }
  Ok(())
}

pub fn build_openai_wire_messages(
  system_prompt: &str,
  user_goal: &str,
  turns: &[CommittedTurn],
) -> Result<Vec<Value>, LoopError> {
  validate_committed_turns(turns)?;
  let mut msgs = Vec::with_capacity(2 + turns.len() * 2);
  msgs.push(json!({ "role": "system", "content": system_prompt }));
  msgs.push(json!({ "role": "user", "content": user_goal }));

  for turn in turns {
    match turn {
      CommittedTurn::ToolTransaction { assistant_text, calls, results } => {
        let wire_calls: Vec<Value> = calls
          .iter()
          .map(|c| {
            json!({
              "id": c.id,
              "type": "function",
              "function": {
                "name": c.name,
                "arguments": c.arguments_json,
              }
            })
          })
          .collect();
        msgs.push(json!({
          "role": "assistant",
          "content": assistant_text.clone().unwrap_or_default(),
          "tool_calls": wire_calls,
        }));
        for r in results {
          msgs.push(json!({
            "role": "tool",
            "tool_call_id": r.tool_call_id,
            "content": r.output,
          }));
        }
      }
      CommittedTurn::AssistantMessage { content } => {
        msgs.push(json!({
          "role": "assistant",
          "content": content,
        }));
      }
      CommittedTurn::RuntimeDirective { directive } => {
        msgs.push(json!({
          "role": "user",
          "content": directive,
        }));
      }
    }
  }
  Ok(msgs)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointPayload {
  session_id: String,
  system_prompt: String,
  user_goal: String,
  committed_steps: usize,
  last_phase: AgentPhase,
  plan: PlanChecklist,
  turns: Vec<CommittedTurn>,
  prompt_tokens: u64,
  completion_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionCheckpoint {
  pub session_id: String,
  pub system_prompt: String,
  pub user_goal: String,
  pub committed_steps: usize,
  pub last_phase: AgentPhase,
  pub plan: PlanChecklist,
  pub turns: Vec<CommittedTurn>,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
  pub payload_sha256: String,
}

impl SessionCheckpoint {
  pub fn new(
    session_id: impl Into<String>,
    system_prompt: impl Into<String>,
    user_goal: impl Into<String>,
  ) -> Self {
    let mut cp = Self {
      session_id: session_id.into(),
      system_prompt: system_prompt.into(),
      user_goal: user_goal.into(),
      committed_steps: 0,
      last_phase: AgentPhase::Idle,
      plan: PlanChecklist::default(),
      turns: Vec::new(),
      prompt_tokens: 0,
      completion_tokens: 0,
      payload_sha256: String::new(),
    };
    cp.payload_sha256 = cp.compute_seal().unwrap_or_default();
    cp
  }

  fn compute_seal(&self) -> Result<String, LoopError> {
    let payload = CheckpointPayload {
      session_id: self.session_id.clone(),
      system_prompt: self.system_prompt.clone(),
      user_goal: self.user_goal.clone(),
      committed_steps: self.committed_steps,
      last_phase: self.last_phase,
      plan: self.plan.clone(),
      turns: self.turns.clone(),
      prompt_tokens: self.prompt_tokens,
      completion_tokens: self.completion_tokens,
    };
    let canonical = serde_json::to_vec(&payload).map_err(|e| LoopError::Json {
      context: "serialize checkpoint payload for SHA-256".to_string(),
      message: e.to_string(),
    })?;
    Ok(sha256_hex(&canonical))
  }

  /// Crash-safe atomic persistence (`write -> sync_all -> rename`) with automatic temp cleanup.
  pub fn save_atomic(&mut self, path: &Path) -> Result<(), LoopError> {
    validate_committed_turns(&self.turns)?;
    self.payload_sha256 = self.compute_seal()?;
    let bytes = serde_json::to_vec_pretty(self).map_err(|e| LoopError::Json {
      context: "serialize SessionCheckpoint".to_string(),
      message: e.to_string(),
    })?;

    write_file_atomic(path, &bytes).map_err(|e| LoopError::Io {
      context: format!("atomic save checkpoint '{}'", path.display()),
      message: e.to_string(),
    })?;
    Ok(())
  }

  pub fn load_verified(path: &Path) -> Result<Self, LoopError> {
    let raw = fs::read_to_string(path).map_err(|e| LoopError::Io {
      context: format!("read checkpoint '{}'", path.display()),
      message: e.to_string(),
    })?;
    let cp: Self = serde_json::from_str(&raw).map_err(|e| LoopError::Json {
      context: format!("parse checkpoint '{}'", path.display()),
      message: e.to_string(),
    })?;
    let expected = cp.compute_seal()?;
    if cp.payload_sha256 != expected {
      return Err(LoopError::CheckpointIntegrityMismatch {
        expected_sha256: cp.payload_sha256,
        actual_sha256: expected,
      });
    }
    validate_committed_turns(&cp.turns)?;
    Ok(cp)
  }
}
