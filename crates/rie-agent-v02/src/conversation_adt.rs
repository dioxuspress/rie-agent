use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// A single paired tool invocation + observation bound together at the type level
/// so that an orphan `tool_call_id` cannot be constructed in `TurnUnit` history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedToolExchange {
  pub call_id: String,
  pub tool_name: String,
  pub arguments_json: String,
  pub result_content: String,
  pub is_error: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredCompactionSummary {
  pub compacted_turn_count: usize,
  pub preserved_goals: Vec<String>,
  pub touched_files: Vec<String>,
  pub unresolved_errors: Vec<String>,
}

impl StructuredCompactionSummary {
  pub fn render_anchor_markdown(&self) -> String {
    let goals = if self.preserved_goals.is_empty() {
      "none".to_owned()
    } else {
      self.preserved_goals.join(" | ")
    };
    let files =
      if self.touched_files.is_empty() { "none".to_owned() } else { self.touched_files.join(", ") };
    let errs = if self.unresolved_errors.is_empty() {
      "none".to_owned()
    } else {
      self.unresolved_errors.join(" | ")
    };
    format!(
      "[COMPACTED_HISTORY_ANCHOR turns={}]\n- Goals: {}\n- Modified/Read Files: {}\n- Pending Issues: {}",
      self.compacted_turn_count, goals, files, errs
    )
  }
}

/// Algebraic Data Type representing atomic conversation units.
/// `AtomicToolTransaction` binds the assistant's `tool_calls` array and every
/// corresponding `tool` result message into a single indivisible unit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnUnit {
  UserTurn { text: String, pinned_constraint: bool },
  AssistantReply { reasoning: Option<String>, text: String },
  AtomicToolTransaction { assistant_preamble: String, exchanges: Vec<PairedToolExchange> },
  CompactionAnchor(StructuredCompactionSummary),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireToolCall {
  pub id: String,
  pub tool_name: String,
  pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireMessage {
  pub role: String,
  pub content: Option<String>,
  pub tool_calls: Vec<WireToolCall>,
  pub tool_call_id: Option<String>,
}

impl WireMessage {
  pub fn to_openai_json(&self) -> Value {
    match self.role.as_str() {
      "assistant" if !self.tool_calls.is_empty() => {
        let tc_json: Vec<Value> = self
          .tool_calls
          .iter()
          .map(|tc| {
            json!({
              "id": tc.id,
              "type": "function",
              "function": {
                "name": tc.tool_name,
                "arguments": tc.arguments_json,
              }
            })
          })
          .collect();
        json!({
          "role": "assistant",
          "content": self.content.clone().unwrap_or_default(),
          "tool_calls": tc_json,
        })
      }
      "tool" => json!({
        "role": "tool",
        "tool_call_id": self.tool_call_id.clone().unwrap_or_default(),
        "content": self.content.clone().unwrap_or_default(),
      }),
      role => json!({
        "role": role,
        "content": self.content.clone().unwrap_or_default(),
      }),
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairingViolation {
  OrphanToolResult { index: usize, call_id: String },
  UnresolvedAssistantToolCalls { missing_ids: Vec<String> },
  DuplicateToolResult { index: usize, call_id: String },
}

impl std::fmt::Display for PairingViolation {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::OrphanToolResult { index, call_id } => {
        write!(f, "400 Bad Request: orphan tool result at message[{index}] for call_id={call_id}")
      }
      Self::UnresolvedAssistantToolCalls { missing_ids } => {
        write!(f, "400 Bad Request: assistant tool_calls missing results for {missing_ids:?}")
      }
      Self::DuplicateToolResult { index, call_id } => {
        write!(
          f,
          "400 Bad Request: duplicate tool result at message[{index}] for call_id={call_id}"
        )
      }
    }
  }
}

impl std::error::Error for PairingViolation {}

/// Flattens `TurnUnit` sequence into OpenAI/Anthropic wire messages while preserving
/// strict contiguous pairing between `assistant(tool_calls)` and `tool(tool_call_id)`.
pub fn flatten_turns_to_wire(turns: &[TurnUnit]) -> Vec<WireMessage> {
  let mut out = Vec::with_capacity(turns.len() * 2);
  for unit in turns {
    match unit {
      TurnUnit::UserTurn { text, .. } => out.push(WireMessage {
        role: "user".to_owned(),
        content: Some(text.clone()),
        tool_calls: Vec::new(),
        tool_call_id: None,
      }),
      TurnUnit::AssistantReply { text, .. } => out.push(WireMessage {
        role: "assistant".to_owned(),
        content: Some(text.clone()),
        tool_calls: Vec::new(),
        tool_call_id: None,
      }),
      TurnUnit::AtomicToolTransaction { assistant_preamble, exchanges } => {
        if exchanges.is_empty() {
          continue;
        }
        let calls = exchanges
          .iter()
          .map(|ex| WireToolCall {
            id: ex.call_id.clone(),
            tool_name: ex.tool_name.clone(),
            arguments_json: ex.arguments_json.clone(),
          })
          .collect();
        out.push(WireMessage {
          role: "assistant".to_owned(),
          content: Some(assistant_preamble.clone()),
          tool_calls: calls,
          tool_call_id: None,
        });
        for ex in exchanges {
          out.push(WireMessage {
            role: "tool".to_owned(),
            content: Some(ex.result_content.clone()),
            tool_calls: Vec::new(),
            tool_call_id: Some(ex.call_id.clone()),
          });
        }
      }
      TurnUnit::CompactionAnchor(summary) => out.push(WireMessage {
        role: "user".to_owned(),
        content: Some(summary.render_anchor_markdown()),
        tool_calls: Vec::new(),
        tool_call_id: None,
      }),
    }
  }
  out
}

/// Validates wire-level message sequence exactly as strict OpenAI/Anthropic/vLLM endpoints do.
pub fn validate_wire_pairing(messages: &[WireMessage]) -> Result<(), PairingViolation> {
  let mut expected_ids: BTreeSet<String> = BTreeSet::new();
  let mut seen_in_batch: BTreeSet<String> = BTreeSet::new();

  for (idx, msg) in messages.iter().enumerate() {
    if msg.role == "tool" {
      let cid = msg.tool_call_id.clone().unwrap_or_default();
      if seen_in_batch.contains(&cid) {
        return Err(PairingViolation::DuplicateToolResult { index: idx, call_id: cid });
      }
      if !expected_ids.remove(&cid) {
        return Err(PairingViolation::OrphanToolResult { index: idx, call_id: cid });
      }
      seen_in_batch.insert(cid);
    } else {
      if !expected_ids.is_empty() {
        return Err(PairingViolation::UnresolvedAssistantToolCalls {
          missing_ids: expected_ids.into_iter().collect(),
        });
      }
      seen_in_batch.clear();
      if msg.role == "assistant" && !msg.tool_calls.is_empty() {
        for tc in &msg.tool_calls {
          expected_ids.insert(tc.id.clone());
        }
      }
    }
  }

  if !expected_ids.is_empty() {
    return Err(PairingViolation::UnresolvedAssistantToolCalls {
      missing_ids: expected_ids.into_iter().collect(),
    });
  }
  Ok(())
}
