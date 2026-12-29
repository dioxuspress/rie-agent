use std::collections::BTreeMap;

use bytes::{Buf, Bytes, BytesMut};
use serde::{Deserialize, Serialize};

/// Decoded Server-Sent Events (SSE) frame following WHATWG specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
  pub event: Option<String>,
  pub id: Option<String>,
  pub data: Bytes,
}

/// Zero-quadratic-rescan SSE line & event frame decoder backed by `BytesMut`.
/// Protects against small-slice buffer retention by copying compact payloads
/// when the backing allocation is >= 8x larger than the extracted frame.
pub struct SseLineDecoder {
  buf: BytesMut,
  scan_offset: usize,
  cur_event: Option<String>,
  cur_id: Option<String>,
  cur_data: BytesMut,
  has_data_lines: bool,
  max_frame_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseDecodeError {
  FrameTooLarge { limit: usize, observed: usize },
  InvalidHeaderUtf8,
}

impl std::fmt::Display for SseDecodeError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::FrameTooLarge { limit, observed } => {
        write!(f, "SSE frame size {observed} exceeds limit {limit}")
      }
      Self::InvalidHeaderUtf8 => write!(f, "invalid UTF-8 in SSE field header"),
    }
  }
}

impl std::error::Error for SseDecodeError {}

impl SseLineDecoder {
  pub fn with_max_frame_bytes(max_frame_bytes: usize) -> Self {
    Self {
      buf: BytesMut::with_capacity(4096),
      scan_offset: 0,
      cur_event: None,
      cur_id: None,
      cur_data: BytesMut::with_capacity(1024),
      has_data_lines: false,
      max_frame_bytes,
    }
  }

  pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, SseDecodeError> {
    if self.buf.len().saturating_add(chunk.len()) > self.max_frame_bytes {
      return Err(SseDecodeError::FrameTooLarge {
        limit: self.max_frame_bytes,
        observed: self.buf.len().saturating_add(chunk.len()),
      });
    }
    self.buf.extend_from_slice(chunk);
    let mut frames = Vec::new();

    loop {
      let search_slice = &self.buf[self.scan_offset..];
      let Some(rel_nl) = search_slice.iter().position(|&b| b == b'\n') else {
        self.scan_offset = self.buf.len();
        break;
      };
      let nl_idx = self.scan_offset + rel_nl;
      let mut line_bytes = self.buf.split_to(nl_idx + 1);
      self.scan_offset = 0;

      // Strip trailing '\n' and optional '\r'
      line_bytes.truncate(line_bytes.len().saturating_sub(1));
      if line_bytes.last() == Some(&b'\r') {
        line_bytes.truncate(line_bytes.len().saturating_sub(1));
      }

      if line_bytes.is_empty() {
        if let Some(frame) = self.flush_current_event() {
          frames.push(frame);
        }
        continue;
      }

      // SSE comment heartbeat line starting with ':'
      if line_bytes.first() == Some(&b':') {
        continue;
      }

      let (field, raw_val) = match line_bytes.iter().position(|&b| b == b':') {
        Some(colon) => {
          let after = &line_bytes[colon + 1..];
          let val = after.strip_prefix(b" ").unwrap_or(after);
          (&line_bytes[..colon], val)
        }
        None => (&line_bytes[..], &[][..]),
      };

      match field {
        b"data" => {
          let added = raw_val.len().saturating_add(usize::from(self.has_data_lines));
          if self.cur_data.len().saturating_add(added) > self.max_frame_bytes {
            return Err(SseDecodeError::FrameTooLarge {
              limit: self.max_frame_bytes,
              observed: self.cur_data.len().saturating_add(added),
            });
          }
          if self.has_data_lines {
            self.cur_data.extend_from_slice(b"\n");
          }
          self.cur_data.extend_from_slice(raw_val);
          self.has_data_lines = true;
        }
        b"event" => {
          let s = std::str::from_utf8(raw_val).map_err(|_| SseDecodeError::InvalidHeaderUtf8)?;
          self.cur_event = Some(s.to_owned());
        }
        b"id" if !raw_val.contains(&0) => {
          let s = std::str::from_utf8(raw_val).map_err(|_| SseDecodeError::InvalidHeaderUtf8)?;
          self.cur_id = Some(s.to_owned());
        }
        _ => {}
      }
    }
    Ok(frames)
  }

  pub fn finish(&mut self) -> Option<SseFrame> {
    if !self.buf.is_empty() {
      let rem = self.buf.split();
      if let Some(rest) = rem.strip_prefix(b"data:") {
        let val = rest.strip_prefix(b" ").unwrap_or(rest);
        if self.has_data_lines {
          self.cur_data.extend_from_slice(b"\n");
        }
        self.cur_data.extend_from_slice(val);
        self.has_data_lines = true;
      }
    }
    self.flush_current_event()
  }

  fn flush_current_event(&mut self) -> Option<SseFrame> {
    if !self.has_data_lines && self.cur_event.is_none() {
      return None;
    }
    self.has_data_lines = false;
    let raw = self.cur_data.split();
    let data = if self.cur_data.capacity() >= raw.len().saturating_mul(8).max(4096) {
      Bytes::copy_from_slice(&raw)
    } else {
      raw.freeze()
    };
    if self.buf.is_empty() && self.buf.capacity() > 65_536 {
      self.buf = BytesMut::with_capacity(4096);
    }
    Some(SseFrame { event: self.cur_event.take(), id: self.cur_id.take(), data })
  }
}

/// Inline 4-byte tail buffer reassembling multi-byte UTF-8 code points split across TCP chunks
/// with zero heap allocation on incomplete trailing sequences and zero `\u{FFFD}` corruption.
#[derive(Debug, Default, Clone)]
pub struct Utf8ChunkAssembler {
  tail: [u8; 4],
  tail_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidUtf8Sequence;

impl std::fmt::Display for InvalidUtf8Sequence {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "malformed UTF-8 byte sequence in stream")
  }
}

impl std::error::Error for InvalidUtf8Sequence {}

impl Utf8ChunkAssembler {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn push_bytes(
    &mut self,
    mut input: &[u8],
    out: &mut String,
  ) -> Result<(), InvalidUtf8Sequence> {
    if self.tail_len > 0 && !input.is_empty() {
      let take = (4 - self.tail_len).min(input.len());
      let mut scratch = [0u8; 8];
      scratch[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
      scratch[self.tail_len..self.tail_len + take].copy_from_slice(&input[..take]);
      let combined = &scratch[..self.tail_len + take];

      match std::str::from_utf8(combined) {
        Ok(valid) => {
          out.push_str(valid);
          self.tail_len = 0;
          input.advance(take);
        }
        Err(err) => {
          let valid_up = err.valid_up_to();
          if valid_up > 0 {
            if let Ok(prefix) = std::str::from_utf8(&combined[..valid_up]) {
              out.push_str(prefix);
            }
            let consumed_from_input = valid_up.saturating_sub(self.tail_len);
            self.tail_len = 0;
            input.advance(consumed_from_input);
          } else if err.error_len().is_none() {
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&input[..take]);
            self.tail_len += take;
            return Ok(());
          } else {
            return Err(InvalidUtf8Sequence);
          }
        }
      }
    }

    if input.is_empty() {
      return Ok(());
    }

    match std::str::from_utf8(input) {
      Ok(valid) => {
        out.push_str(valid);
        Ok(())
      }
      Err(err) => {
        if err.error_len().is_some() {
          return Err(InvalidUtf8Sequence);
        }
        let valid_up = err.valid_up_to();
        if let Ok(valid_prefix) = std::str::from_utf8(&input[..valid_up]) {
          out.push_str(valid_prefix);
        }
        let rem = &input[valid_up..];
        self.tail[..rem.len()].copy_from_slice(rem);
        self.tail_len = rem.len();
        Ok(())
      }
    }
  }

  pub fn finish(&mut self) -> Result<(), InvalidUtf8Sequence> {
    if self.tail_len == 0 {
      Ok(())
    } else {
      self.tail_len = 0;
      Err(InvalidUtf8Sequence)
    }
  }
}

/// Output segment emitted by the cross-chunk `<think>...</think>` finite state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SegmentedDelta {
  Reasoning(String),
  VisibleText(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkPhase {
  Outside,
  InsideThink,
}

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

/// Streaming `<think>...</think>` finite state machine immune to arbitrary token/byte splits
/// (e.g. `"<th"` + `"ink>"` or `"</thi"` + `"nk>"`), false prefixes (`"x < y"`), and pre-opened
/// `<think>` chat templates.
#[derive(Debug, Clone)]
pub struct ThinkTagFsm {
  phase: ThinkPhase,
  pending: String,
}

impl ThinkTagFsm {
  pub fn new(start_inside_think: bool) -> Self {
    Self {
      phase: if start_inside_think { ThinkPhase::InsideThink } else { ThinkPhase::Outside },
      pending: String::new(),
    }
  }

  pub fn push_str(&mut self, text: &str) -> Vec<SegmentedDelta> {
    if text.is_empty() {
      return Vec::new();
    }
    self.pending.push_str(text);
    let mut out = Vec::new();

    loop {
      let target = match self.phase {
        ThinkPhase::Outside => OPEN_TAG,
        ThinkPhase::InsideThink => CLOSE_TAG,
      };

      if let Some(pos) = self.pending.find(target) {
        let before = self.pending[..pos].to_owned();
        if !before.is_empty() {
          out.push(self.wrap_segment(before));
        }
        self.pending.drain(..pos + target.len());
        self.phase = match self.phase {
          ThinkPhase::Outside => ThinkPhase::InsideThink,
          ThinkPhase::InsideThink => ThinkPhase::Outside,
        };
        continue;
      }

      let keep_suffix = longest_tag_prefix_at_end(&self.pending, target);
      let safe_emit_len = self.pending.len().saturating_sub(keep_suffix);
      if safe_emit_len > 0 {
        let chunk = self.pending[..safe_emit_len].to_owned();
        self.pending.drain(..safe_emit_len);
        out.push(self.wrap_segment(chunk));
      }
      break;
    }
    out
  }

  pub fn finish(&mut self) -> Vec<SegmentedDelta> {
    if self.pending.is_empty() {
      return Vec::new();
    }
    let rem = std::mem::take(&mut self.pending);
    vec![self.wrap_segment(rem)]
  }

  fn wrap_segment(&self, content: String) -> SegmentedDelta {
    match self.phase {
      ThinkPhase::Outside => SegmentedDelta::VisibleText(content),
      ThinkPhase::InsideThink => SegmentedDelta::Reasoning(content),
    }
  }
}

fn longest_tag_prefix_at_end(haystack: &str, tag: &str) -> usize {
  let max_k = haystack.len().min(tag.len().saturating_sub(1));
  for k in (1..=max_k).rev() {
    let start = haystack.len() - k;
    if haystack.is_char_boundary(start) && haystack[start..] == tag[..k] {
      return k;
    }
  }
  0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledToolCall {
  pub slot_index: usize,
  pub call_id: String,
  pub tool_name: String,
  pub arguments_json: String,
}

#[derive(Debug, Default)]
struct PartialToolSlot {
  call_id: String,
  tool_name: String,
  arguments_buf: String,
}

/// Deterministic multi-slot incremental tool-call JSON fragment accumulator
/// supporting interleaved OpenAI/`vLLM` `delta.tool_calls` and Anthropic `input_json_delta`.
#[derive(Debug, Default)]
pub struct ToolCallSlotAssembler {
  slots: BTreeMap<usize, PartialToolSlot>,
}

impl ToolCallSlotAssembler {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn push_fragment(
    &mut self,
    slot_index: usize,
    call_id: Option<&str>,
    tool_name: Option<&str>,
    args_delta: Option<&str>,
  ) {
    let entry = self.slots.entry(slot_index).or_default();
    if let Some(id) = call_id
      && !id.is_empty()
    {
      entry.call_id = id.to_owned();
    }
    if let Some(name) = tool_name
      && !name.is_empty()
    {
      entry.tool_name.push_str(name);
    }
    if let Some(delta) = args_delta {
      entry.arguments_buf.push_str(delta);
    }
  }

  pub fn finalize_all(&mut self) -> Vec<AssembledToolCall> {
    let taken = std::mem::take(&mut self.slots);
    taken
      .into_iter()
      .map(|(slot_index, slot)| AssembledToolCall {
        slot_index,
        call_id: if slot.call_id.is_empty() {
          format!("call_slot_{slot_index}")
        } else {
          slot.call_id
        },
        tool_name: slot.tool_name,
        arguments_json: if slot.arguments_buf.is_empty() {
          "{}".to_owned()
        } else {
          slot.arguments_buf
        },
      })
      .collect()
  }
}
