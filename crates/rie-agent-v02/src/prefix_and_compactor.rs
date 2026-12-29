use std::collections::{BTreeMap, BTreeSet};

use rie_agent_core::{canonicalize_json, sha256_prefix_hex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::conversation_adt::{
  StructuredCompactionSummary, TurnUnit, WireMessage, flatten_turns_to_wire,
};

/// Calibrated hybrid BPE token estimator for mixed Rust/JSON ASCII + CJK text.
pub fn estimate_bpe_tokens(text: &str) -> usize {
  if text.is_empty() {
    return 0;
  }
  let mut ascii_bytes = 0usize;
  let mut cjk_or_multibyte_chars = 0usize;
  let mut punct_or_whitespace = 0usize;

  for ch in text.chars() {
    if ch.is_ascii() {
      if ch.is_ascii_alphanumeric() || ch == '_' {
        ascii_bytes += 1;
      } else {
        punct_or_whitespace += 1;
      }
    } else {
      cjk_or_multibyte_chars += 1;
    }
  }

  let id_toks = ascii_bytes.div_ceil(4);
  let punct_toks = punct_or_whitespace.div_ceil(2);
  let cjk_toks = (cjk_or_multibyte_chars * 9).div_ceil(10);
  (id_toks + punct_toks + cjk_toks).max(1)
}

pub fn estimate_turn_tokens(unit: &TurnUnit) -> usize {
  match unit {
    TurnUnit::UserTurn { text, .. } => 6 + estimate_bpe_tokens(text),
    TurnUnit::AssistantReply { text, .. } => 6 + estimate_bpe_tokens(text),
    TurnUnit::AtomicToolTransaction { assistant_preamble, exchanges } => {
      let mut sum = 8 + estimate_bpe_tokens(assistant_preamble);
      for ex in exchanges {
        sum += 12
          + estimate_bpe_tokens(&ex.tool_name)
          + estimate_bpe_tokens(&ex.arguments_json)
          + estimate_bpe_tokens(&ex.result_content);
      }
      sum
    }
    TurnUnit::CompactionAnchor(s) => 8 + estimate_bpe_tokens(&s.render_anchor_markdown()),
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElidedOutput {
  pub rendered: String,
  pub original_bytes: usize,
  pub elided_bytes: usize,
  pub artifact_uri: Option<String>,
}

/// UTF-8 character-boundary-safe head-tail elider for huge tool outputs (e.g. compiler logs).
/// Guarantees zero panics on 3-byte CJK / box-drawing `───▶` / 4-byte emoji boundaries.
pub fn elide_huge_output(
  raw: &str,
  head_budget_bytes: usize,
  tail_budget_bytes: usize,
) -> ElidedOutput {
  let total = raw.len();
  let budget_sum = head_budget_bytes.saturating_add(tail_budget_bytes);
  if total <= budget_sum.saturating_add(96) {
    return ElidedOutput {
      rendered: raw.to_owned(),
      original_bytes: total,
      elided_bytes: 0,
      artifact_uri: None,
    };
  }

  let safe_head_end = floor_utf8_boundary(raw, head_budget_bytes.min(total));
  let raw_tail_start = total.saturating_sub(tail_budget_bytes);
  let safe_tail_start = ceil_utf8_boundary(raw, raw_tail_start).max(safe_head_end);

  let elided_bytes = safe_tail_start.saturating_sub(safe_head_end);
  let elided_lines = raw[safe_head_end..safe_tail_start].bytes().filter(|&b| b == b'\n').count();

  let digest_hex = sha256_prefix_hex(raw.as_bytes(), 8);
  let uri = format!("artifact://sha256-{digest_hex}");

  let rendered = format!(
    "{}\n... [elided {} bytes across {} lines; full output persisted at {}] ...\n{}",
    &raw[..safe_head_end],
    elided_bytes,
    elided_lines,
    uri,
    &raw[safe_tail_start..]
  );

  ElidedOutput { rendered, original_bytes: total, elided_bytes, artifact_uri: Some(uri) }
}

fn floor_utf8_boundary(s: &str, mut index: usize) -> usize {
  if index >= s.len() {
    return s.len();
  }
  while index > 0 && !s.is_char_boundary(index) {
    index -= 1;
  }
  index
}

fn ceil_utf8_boundary(s: &str, mut index: usize) -> usize {
  if index >= s.len() {
    return s.len();
  }
  while index < s.len() && !s.is_char_boundary(index) {
    index += 1;
  }
  index
}

/// Four-Zone Prefix-Stable Prompt Builder maximizing `vLLM` / `SGLang` RadixAttention KV reuse:
/// Zone 1: Immutable static system constitution
/// Zone 2: Deterministically sorted canonical tool schemas (`BTreeMap`)
/// Zone 3: Append-only conversation history (`TurnUnit` wire sequence)
/// Zone 4: Ephemeral runtime state (timestamp, git status) appended ONLY to the latest user epilogue.
pub struct PrefixStableBuilder {
  static_system_constitution: String,
  canonical_tools: BTreeMap<String, Value>,
}

impl PrefixStableBuilder {
  pub fn new(static_system_constitution: impl Into<String>) -> Self {
    Self {
      static_system_constitution: static_system_constitution.into(),
      canonical_tools: BTreeMap::new(),
    }
  }

  pub fn register_tool(&mut self, name: impl Into<String>, schema: Value) {
    self.canonical_tools.insert(name.into(), canonicalize_json(&schema));
  }

  pub fn sorted_tools_array(&self) -> Vec<Value> {
    self
      .canonical_tools
      .iter()
      .map(|(name, params)| {
        json!({
          "type": "function",
          "function": {
            "name": name,
            "parameters": params,
          }
        })
      })
      .collect()
  }

  pub fn build_request_messages(
    &self,
    history: &[TurnUnit],
    latest_user_query: &str,
    ephemeral_runtime_epilogue: &str,
  ) -> Vec<Value> {
    let mut msgs = Vec::with_capacity(history.len() * 2 + 2);
    msgs.push(json!({
      "role": "system",
      "content": self.static_system_constitution,
    }));

    for wm in flatten_turns_to_wire(history) {
      msgs.push(wm.to_openai_json());
    }

    let user_combined = if ephemeral_runtime_epilogue.is_empty() {
      latest_user_query.to_owned()
    } else {
      format!(
        "{latest_user_query}\n\n<system_epilogue>\n{ephemeral_runtime_epilogue}\n</system_epilogue>"
      )
    };
    msgs.push(json!({
      "role": "user",
      "content": user_combined,
    }));
    msgs
  }
}

/// Simulates `vLLM` / `SGLang` chained prefix-block hashing (`H_b = SHA256(H_{b-1} || block_b)`)
/// over serialized prompt bytes (64 bytes ~= 16 BPE tokens per KV block).
#[derive(Debug, Default)]
pub struct ChainedBlockCacheSimulator {
  block_bytes: usize,
  cached_hashes: BTreeSet<[u8; 32]>,
}

impl ChainedBlockCacheSimulator {
  pub fn new(block_bytes: usize) -> Self {
    Self { block_bytes: block_bytes.max(16), cached_hashes: BTreeSet::new() }
  }

  /// Returns `(hit_blocks, total_full_blocks)`.
  pub fn access_and_populate(&mut self, serialized_prompt: &[u8]) -> (usize, usize) {
    let mut parent = [0u8; 32];
    let mut hits = 0usize;
    let mut total = 0usize;

    for chunk in serialized_prompt.chunks_exact(self.block_bytes) {
      total += 1;
      let mut hasher = Sha256::new();
      hasher.update(parent);
      hasher.update(chunk);
      let digest: [u8; 32] = hasher.finalize().into();
      if self.cached_hashes.contains(&digest) {
        hits += 1;
      } else {
        self.cached_hashes.insert(digest);
      }
      parent = digest;
    }
    (hits, total)
  }
}

/// Dual-watermark atomic context compactor:
/// When total estimated tokens exceed `high_watermark`, evicts oldest unpinned `TurnUnit`s
/// strictly at `TurnUnit` boundaries down to `target_watermark`, summarizing touched files
/// and errors into a `CompactionAnchor` while keeping `keep_recent_units` verbatim.
pub struct WatermarkCompactor {
  pub high_watermark_tokens: usize,
  pub target_watermark_tokens: usize,
  pub keep_recent_units: usize,
}

impl WatermarkCompactor {
  pub fn total_tokens(history: &[TurnUnit]) -> usize {
    history.iter().map(estimate_turn_tokens).sum()
  }

  pub fn compact_if_needed(&self, history: &mut Vec<TurnUnit>) -> bool {
    let before = Self::total_tokens(history);
    if before <= self.high_watermark_tokens || history.len() <= self.keep_recent_units {
      return false;
    }

    let split_limit = history.len().saturating_sub(self.keep_recent_units);
    let mut goals = Vec::new();
    let mut touched_files = BTreeSet::new();
    let mut unresolved_errors = Vec::new();
    let mut retained_prefix = Vec::new();
    let mut compacted_count = 0usize;
    let mut running_tokens = before;

    for (idx, unit) in history.drain(..split_limit).enumerate() {
      if running_tokens <= self.target_watermark_tokens {
        retained_prefix.push(unit);
        continue;
      }
      let unit_toks = estimate_turn_tokens(&unit);
      match unit {
        TurnUnit::UserTurn { text, pinned_constraint: true } => {
          goals.push(text.clone());
          retained_prefix.push(TurnUnit::UserTurn { text, pinned_constraint: true });
        }
        TurnUnit::UserTurn { text, .. } => {
          if idx == 0 || goals.len() < 3 {
            let brief: String = text.chars().take(80).collect();
            goals.push(brief);
          }
          running_tokens = running_tokens.saturating_sub(unit_toks);
          compacted_count += 1;
        }
        TurnUnit::AssistantReply { .. } => {
          running_tokens = running_tokens.saturating_sub(unit_toks);
          compacted_count += 1;
        }
        TurnUnit::AtomicToolTransaction { exchanges, .. } => {
          for ex in &exchanges {
            if let Ok(v) = serde_json::from_str::<Value>(&ex.arguments_json)
              && let Some(p) = v.get("path").and_then(Value::as_str)
            {
              touched_files.insert(p.to_owned());
            }
            if ex.is_error && unresolved_errors.len() < 4 {
              let err_brief: String = ex.result_content.chars().take(96).collect();
              unresolved_errors.push(format!("{}: {}", ex.tool_name, err_brief));
            }
          }
          running_tokens = running_tokens.saturating_sub(unit_toks);
          compacted_count += 1;
        }
        TurnUnit::CompactionAnchor(prev) => {
          compacted_count += prev.compacted_turn_count;
          for g in prev.preserved_goals {
            if goals.len() < 4 && !goals.contains(&g) {
              goals.push(g);
            }
          }
          for f in prev.touched_files {
            touched_files.insert(f);
          }
          for e in prev.unresolved_errors {
            if unresolved_errors.len() < 4 {
              unresolved_errors.push(e);
            }
          }
          running_tokens = running_tokens.saturating_sub(unit_toks);
        }
      }
    }

    if compacted_count == 0 {
      let mut rebuilt = retained_prefix;
      rebuilt.append(history);
      *history = rebuilt;
      return false;
    }

    let anchor = TurnUnit::CompactionAnchor(StructuredCompactionSummary {
      compacted_turn_count: compacted_count,
      preserved_goals: goals,
      touched_files: touched_files.into_iter().collect(),
      unresolved_errors,
    });

    let mut rebuilt = Vec::with_capacity(1 + retained_prefix.len() + history.len());
    rebuilt.push(anchor);
    rebuilt.extend(retained_prefix);
    rebuilt.append(history);
    *history = rebuilt;
    true
  }

  /// Helper demonstrating why naive raw-message tail slicing breaks pairing.
  pub fn naive_slice_failure_rate(wire: &[WireMessage]) -> (usize, usize) {
    let mut failures = 0usize;
    let mut trials = 0usize;
    for cut in 1..wire.len() {
      trials += 1;
      if crate::conversation_adt::validate_wire_pairing(&wire[cut..]).is_err() {
        failures += 1;
      }
    }
    (failures, trials)
  }
}
