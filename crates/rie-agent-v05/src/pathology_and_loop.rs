use std::collections::VecDeque;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use reqwest::Client;
use rie_agent_core::{canonicalize_json_str, sha256_prefix_hex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info_span};

use crate::fsm_and_checkpoint::{
  AgentFsm, AgentPhase, CommittedTurn, LoopError, PlanChecklist, SessionCheckpoint, ToolCallRecord,
  ToolResultRecord, build_openai_wire_messages,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepActionSignature {
  pub action_hash: String,
  pub readable_summary: String,
  pub state_hash_before: String,
  pub state_hash_after: String,
  pub had_error: bool,
}

impl StepActionSignature {
  pub fn from_batch(
    calls: &[ToolCallRecord],
    state_before: &str,
    state_after: &str,
    had_error: bool,
  ) -> Self {
    let mut parts = Vec::with_capacity(calls.len());
    let mut labels = Vec::with_capacity(calls.len());
    for c in calls {
      let canonical_args = canonicalize_json_str(&c.arguments_json);
      parts.push(format!("{}:{canonical_args}", c.name));
      labels.push(format!("{}({})", c.name, truncate_ascii(&canonical_args, 48)));
    }
    let joined = parts.join("|");
    let hex = sha256_prefix_hex(joined.as_bytes(), 8);
    Self {
      action_hash: hex,
      readable_summary: labels.join(", "),
      state_hash_before: state_before.to_string(),
      state_hash_after: state_after.to_string(),
      had_error,
    }
  }
}

fn truncate_ascii(s: &str, max_chars: usize) -> String {
  let count = s.chars().count();
  if count <= max_chars {
    s.to_string()
  } else {
    let prefix: String = s.chars().take(max_chars).collect();
    format!("{prefix}...")
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PathologyKind {
  BlindIdenticalRetry { action_summary: String, consecutive_repeats: usize },
  PingPongOscillation { leg_a: String, leg_b: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfHealingDirective {
  pub kind: PathologyKind,
  pub prompt_injection: String,
}

/// Online $O(1)$ sliding-window trajectory pathology detector.
#[derive(Debug, Clone)]
pub struct PathologyDetector {
  window: VecDeque<StepActionSignature>,
  max_window: usize,
  detections: Vec<PathologyKind>,
}

impl PathologyDetector {
  pub fn new(max_window: usize) -> Self {
    Self {
      window: VecDeque::with_capacity(max_window.max(4)),
      max_window: max_window.max(4),
      detections: Vec::new(),
    }
  }

  pub fn detections(&self) -> &[PathologyKind] {
    &self.detections
  }

  pub fn observe(&mut self, sig: StepActionSignature) -> Option<SelfHealingDirective> {
    if self.window.len() == self.max_window {
      self.window.pop_front();
    }
    self.window.push_back(sig);

    let len = self.window.len();
    if len >= 2 {
      let prev = &self.window[len - 2];
      let curr = &self.window[len - 1];
      let stalled = curr.state_hash_after == curr.state_hash_before;
      if curr.action_hash == prev.action_hash && (curr.had_error || stalled) {
        let repeats =
          self.window.iter().rev().take_while(|s| s.action_hash == curr.action_hash).count();
        let kind = PathologyKind::BlindIdenticalRetry {
          action_summary: curr.readable_summary.clone(),
          consecutive_repeats: repeats,
        };
        self.detections.push(kind.clone());
        return Some(SelfHealingDirective {
          prompt_injection: format!(
            "[RUNTIME LOOP GUARD - BLIND RETRY BLOCKED]: You repeated `{}` {} times with zero state progress or identical error. Do NOT invoke `{}` with the same arguments again; inspect full source/test output or modify a different target block. /no_think",
            curr.readable_summary, repeats, curr.readable_summary
          ),
          kind,
        });
      }
    }

    if len >= 4 {
      let s0 = &self.window[len - 4];
      let s1 = &self.window[len - 3];
      let s2 = &self.window[len - 2];
      let s3 = &self.window[len - 1];
      let alternating = s3.action_hash == s1.action_hash
        && s2.action_hash == s0.action_hash
        && s3.action_hash != s2.action_hash;
      let net_zero_progress = s3.state_hash_after == s1.state_hash_after;
      if alternating && net_zero_progress {
        let kind = PathologyKind::PingPongOscillation {
          leg_a: s2.readable_summary.clone(),
          leg_b: s3.readable_summary.clone(),
        };
        self.detections.push(kind.clone());
        return Some(SelfHealingDirective {
          prompt_injection: format!(
            "[RUNTIME LOOP GUARD - PING-PONG OSCILLATION DETECTED]: You are oscillating in a period-2 limit cycle between `{}` and `{}` with zero workspace state advancement. Break the cycle immediately by reading the concrete implementation file or applying a targeted fix. /no_think",
            s2.readable_summary, s3.readable_summary
          ),
          kind,
        });
      }
    }

    None
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointConfig {
  pub name: String,
  pub base_url: String,
  pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointFailoverEvent {
  pub from_endpoint: String,
  pub to_endpoint: String,
  pub reason: String,
}

#[derive(Debug, Clone)]
struct EndpointRuntimeState {
  cfg: EndpointConfig,
  consecutive_failures: u32,
  tripped: bool,
}

/// Resilient multi-endpoint OpenAI/vLLM client pool with automatic circuit-breaking failover.
pub struct FailoverEndpointPool {
  client: Client,
  slots: Vec<EndpointRuntimeState>,
  failure_threshold: u32,
  failover_events: Vec<EndpointFailoverEvent>,
}

impl FailoverEndpointPool {
  pub fn with_client(
    client: Client,
    endpoints: Vec<EndpointConfig>,
    failure_threshold: u32,
  ) -> Self {
    let slots = endpoints
      .into_iter()
      .map(|cfg| EndpointRuntimeState { cfg, consecutive_failures: 0, tripped: false })
      .collect();
    Self { client, slots, failure_threshold: failure_threshold.max(1), failover_events: Vec::new() }
  }

  pub fn failover_events(&self) -> &[EndpointFailoverEvent] {
    &self.failover_events
  }

  pub async fn chat_completion(
    &mut self,
    messages: &[Value],
    tools: &[Value],
  ) -> Result<ModelTurnOutput, LoopError> {
    let mut last_err = String::from("no endpoints configured");
    let slot_count = self.slots.len();

    for idx in 0..slot_count {
      if self.slots[idx].tripped {
        continue;
      }

      let mut attempt = 0u32;
      while attempt < self.failure_threshold && !self.slots[idx].tripped {
        attempt += 1;
        let url =
          format!("{}/chat/completions", self.slots[idx].cfg.base_url.trim_end_matches('/'));
        let req_body = json!({
          "model": self.slots[idx].cfg.model,
          "messages": messages,
          "tools": tools,
          "temperature": 0.0,
          "max_tokens": 1024,
          "chat_template_kwargs": { "enable_thinking": false },
        });

        match self.client.post(&url).json(&req_body).send().await {
          Ok(resp) if resp.status().is_success() => {
            let body: Value = resp.json().await.map_err(|e| LoopError::Json {
              context: format!("decode response from '{}'", self.slots[idx].cfg.name),
              message: e.to_string(),
            })?;
            self.slots[idx].consecutive_failures = 0;
            return parse_openai_turn(&body, &self.slots[idx].cfg.name);
          }
          Ok(resp) => {
            last_err = format!("endpoint '{}' HTTP {}", self.slots[idx].cfg.name, resp.status());
            self.slots[idx].consecutive_failures += 1;
          }
          Err(err) => {
            last_err = format!("endpoint '{}' transport error: {err}", self.slots[idx].cfg.name);
            self.slots[idx].consecutive_failures += 1;
          }
        }

        if self.slots[idx].consecutive_failures >= self.failure_threshold {
          self.slots[idx].tripped = true;
          if let Some(next_slot) = self.slots.iter().skip(idx + 1).find(|s| !s.tripped) {
            self.failover_events.push(EndpointFailoverEvent {
              from_endpoint: self.slots[idx].cfg.name.clone(),
              to_endpoint: next_slot.cfg.name.clone(),
              reason: last_err.clone(),
            });
          }
        }
      }
    }

    Err(LoopError::AllEndpointsExhausted(last_err))
  }
}

#[derive(Debug, Clone)]
pub struct ModelTurnOutput {
  pub endpoint_name: String,
  pub assistant_text: Option<String>,
  pub tool_calls: Vec<ToolCallRecord>,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
}

fn parse_openai_turn(body: &Value, endpoint_name: &str) -> Result<ModelTurnOutput, LoopError> {
  let prompt_tokens =
    body.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(Value::as_u64).unwrap_or(0);
  let completion_tokens =
    body.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_u64).unwrap_or(0);

  let msg = body
    .get("choices")
    .and_then(Value::as_array)
    .and_then(|c| c.first())
    .and_then(|c| c.get("message"))
    .ok_or_else(|| LoopError::Json {
      context: "extract choices[0].message".to_string(),
      message: "missing message object".to_string(),
    })?;

  let assistant_text =
    msg.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()).map(ToString::to_string);

  let mut tool_calls = Vec::new();
  if let Some(raw_calls) = msg.get("tool_calls").and_then(Value::as_array) {
    for (idx, tc) in raw_calls.iter().enumerate() {
      let id = tc
        .get("id")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("call_{idx}"));
      let name = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
      let arguments_json = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or("{}")
        .to_string();
      tool_calls.push(ToolCallRecord { id, name, arguments_json });
    }
  }

  Ok(ModelTurnOutput {
    endpoint_name: endpoint_name.to_string(),
    assistant_text,
    tool_calls,
    prompt_tokens,
    completion_tokens,
  })
}

pub type BoxToolFuture<'a> = Pin<Box<dyn Future<Output = ToolExecutionBatchResult> + Send + 'a>>;

pub struct ToolExecutionBatchResult {
  pub results: Vec<ToolResultRecord>,
  pub updated_plan: Option<PlanChecklist>,
  pub state_hash_before: String,
  pub state_hash_after: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopRunReport {
  pub final_phase: AgentPhase,
  pub steps_executed_in_this_run: usize,
  pub total_committed_steps: usize,
  pub prompt_tokens: u64,
  pub completion_tokens: u64,
  pub last_endpoint_used: String,
  pub detections: Vec<PathologyKind>,
  pub failover_events: Vec<EndpointFailoverEvent>,
  pub fsm_trace: Vec<AgentPhase>,
}

pub struct LoopConfig {
  pub max_total_steps: usize,
  pub enable_pathology_guard: bool,
  pub require_verified_plan_before_complete: bool,
}

pub async fn run_autonomous_loop<F>(
  checkpoint: &mut SessionCheckpoint,
  checkpoint_path: &Path,
  endpoints: &mut FailoverEndpointPool,
  tools_schema: &[Value],
  cfg: &LoopConfig,
  cancel_token: CancellationToken,
  mut execute_tools: F,
) -> Result<LoopRunReport, LoopError>
where
  F: for<'a> FnMut(&'a [ToolCallRecord], &'a PlanChecklist) -> BoxToolFuture<'a>,
{
  let mut fsm = if checkpoint.committed_steps == 0 {
    let mut f = AgentFsm::new();
    f.transition(AgentPhase::Planning)?;
    f
  } else {
    AgentFsm::from_resumed_phase(AgentPhase::Observing)
  };

  let mut detector = PathologyDetector::new(12);
  let mut steps_this_run = 0usize;
  let mut last_endpoint = String::from("none");

  loop {
    if cancel_token.is_cancelled() {
      fsm.transition(AgentPhase::CancelledWithCheckpoint)?;
      checkpoint.last_phase = fsm.current();
      checkpoint.save_atomic(checkpoint_path)?;
      break;
    }

    if checkpoint.committed_steps >= cfg.max_total_steps {
      fsm.transition(AgentPhase::AbortedByBudget)?;
      checkpoint.last_phase = fsm.current();
      checkpoint.save_atomic(checkpoint_path)?;
      break;
    }

    let next_step_no = checkpoint.committed_steps + 1;
    fsm.transition(AgentPhase::ModelStreaming)?;

    let wire_messages = build_openai_wire_messages(
      &checkpoint.system_prompt,
      &checkpoint.user_goal,
      &checkpoint.turns,
    )?;

    let span = info_span!(
      "agent_step",
      session_id = %checkpoint.session_id,
      step = next_step_no
    );

    let model_turn_opt = tokio::select! {
      biased;
      _ = cancel_token.cancelled() => None,
      res = endpoints.chat_completion(&wire_messages, tools_schema).instrument(span.clone()) => {
        Some(res?)
      }
    };

    let Some(model_turn) = model_turn_opt else {
      fsm.transition(AgentPhase::CancelledWithCheckpoint)?;
      checkpoint.last_phase = fsm.current();
      checkpoint.save_atomic(checkpoint_path)?;
      break;
    };
    last_endpoint = model_turn.endpoint_name;

    if model_turn.tool_calls.is_empty() {
      let pending = checkpoint.plan.pending_summaries();
      if cfg.require_verified_plan_before_complete
        && !checkpoint.plan.items.is_empty()
        && !checkpoint.plan.all_verified()
      {
        fsm.transition(AgentPhase::Observing)?;
        checkpoint.prompt_tokens += model_turn.prompt_tokens;
        checkpoint.completion_tokens += model_turn.completion_tokens;
        if let Some(txt) = model_turn.assistant_text {
          checkpoint.turns.push(CommittedTurn::AssistantMessage { content: txt });
        }
        let current_plan_json =
          serde_json::to_string(&checkpoint.plan).unwrap_or_else(|_| "{}".to_string());
        checkpoint.turns.push(CommittedTurn::RuntimeDirective {
          directive: format!(
            "[PLAN CHECKLIST INCOMPLETE]: Unverified plan items remain: {pending:?} (current plan: {current_plan_json}). Ensure unit tests pass, then call `mark_plan_item` with `id=\"all\"` and `status=\"verified\"` (or `update_plan`) before finishing. /no_think"
          ),
        });
        checkpoint.committed_steps += 1;
        steps_this_run += 1;
        checkpoint.last_phase = fsm.current();
        checkpoint.save_atomic(checkpoint_path)?;
        continue;
      }

      fsm.transition(AgentPhase::Completed)?;
      checkpoint.prompt_tokens += model_turn.prompt_tokens;
      checkpoint.completion_tokens += model_turn.completion_tokens;
      checkpoint.turns.push(CommittedTurn::AssistantMessage {
        content: model_turn.assistant_text.unwrap_or_else(|| "Task completed.".to_string()),
      });
      checkpoint.committed_steps += 1;
      steps_this_run += 1;
      checkpoint.last_phase = fsm.current();
      checkpoint.save_atomic(checkpoint_path)?;
      break;
    }

    fsm.transition(AgentPhase::PreToolGuard)?;
    fsm.transition(AgentPhase::ToolExecuting)?;

    let batch_opt = tokio::select! {
      biased;
      _ = cancel_token.cancelled() => None,
      batch = execute_tools(&model_turn.tool_calls, &checkpoint.plan) => Some(batch),
    };

    let Some(batch) = batch_opt else {
      fsm.transition(AgentPhase::CancelledWithCheckpoint)?;
      checkpoint.last_phase = fsm.current();
      checkpoint.save_atomic(checkpoint_path)?;
      break;
    };

    fsm.transition(AgentPhase::Observing)?;

    let had_err = batch.results.iter().any(|r| r.is_error);
    let sig = StepActionSignature::from_batch(
      &model_turn.tool_calls,
      &batch.state_hash_before,
      &batch.state_hash_after,
      had_err,
    );

    if let Some(new_plan) = batch.updated_plan {
      checkpoint.plan = new_plan;
    }
    checkpoint.prompt_tokens += model_turn.prompt_tokens;
    checkpoint.completion_tokens += model_turn.completion_tokens;
    checkpoint.turns.push(CommittedTurn::ToolTransaction {
      assistant_text: model_turn.assistant_text,
      calls: model_turn.tool_calls,
      results: batch.results,
    });

    if cfg.enable_pathology_guard
      && let Some(healing) = detector.observe(sig)
    {
      checkpoint
        .turns
        .push(CommittedTurn::RuntimeDirective { directive: healing.prompt_injection });
    }

    checkpoint.committed_steps += 1;
    steps_this_run += 1;
    checkpoint.last_phase = fsm.current();
    checkpoint.save_atomic(checkpoint_path)?;
  }

  Ok(LoopRunReport {
    final_phase: fsm.current(),
    steps_executed_in_this_run: steps_this_run,
    total_committed_steps: checkpoint.committed_steps,
    prompt_tokens: checkpoint.prompt_tokens,
    completion_tokens: checkpoint.completion_tokens,
    last_endpoint_used: last_endpoint,
    detections: detector.detections().to_vec(),
    failover_events: endpoints.failover_events().to_vec(),
    fsm_trace: fsm.history().to_vec(),
  })
}
