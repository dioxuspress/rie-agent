use std::collections::VecDeque;
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

use regex::Regex;
use rie_agent_core::{sha256_prefix_hex, write_file_atomic};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use syn::{ImplItem, Item};

const MAX_SYMLINK_HOPS: usize = 16;

#[derive(Debug)]
pub enum SandboxError {
  NullByteInPath(String),
  SymlinkHopLimitExceeded { requested: String, max_hops: usize },
  SandboxEscapeAttempt { requested: String, resolved: String, jail_root: String },
  StaleFileAnchor { path: String, expected_anchor: String, actual_anchor: String },
  TargetNotFound { path: String },
  AmbiguousTarget { path: String, match_count: usize, one_based_lines: Vec<usize> },
  InvalidRegex { pattern: String, reason: String },
  InvalidProcessGroupId(u32),
  Io { context: String, message: String },
}

impl fmt::Display for SandboxError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::NullByteInPath(p) => write!(f, "path contains NUL byte: {p:?}"),
      Self::SymlinkHopLimitExceeded { requested, max_hops } => {
        write!(f, "symlink hop limit ({max_hops}) exceeded while resolving '{requested}'")
      }
      Self::SandboxEscapeAttempt { requested, resolved, jail_root } => write!(
        f,
        "sandbox escape blocked: '{requested}' resolved to '{resolved}' outside jail '{jail_root}'"
      ),
      Self::StaleFileAnchor { path, expected_anchor, actual_anchor } => write!(
        f,
        "CAS anchor mismatch on '{path}': expected '{expected_anchor}', actual '{actual_anchor}' (re-read file before editing)"
      ),
      Self::TargetNotFound { path } => write!(
        f,
        "target code block not found in '{path}' (neither exact nor indent-normalized match)"
      ),
      Self::AmbiguousTarget { path, match_count, one_based_lines } => write!(
        f,
        "target code block matched {match_count} locations in '{path}' at lines {one_based_lines:?}; include surrounding context lines to disambiguate"
      ),
      Self::InvalidRegex { pattern, reason } => {
        write!(f, "invalid regex '{pattern}': {reason}")
      }
      Self::InvalidProcessGroupId(pid) => {
        write!(f, "refusing signal operation on unsafe pid/pgid {pid}")
      }
      Self::Io { context, message } => write!(f, "{context}: {message}"),
    }
  }
}

impl std::error::Error for SandboxError {}

/// Capability-style filesystem jail that resolves every path component and symlink hop
/// before permitting any read or write operation.
#[derive(Debug, Clone)]
pub struct WorkspaceJail {
  canonical_root: PathBuf,
}

impl WorkspaceJail {
  pub fn new(root: impl AsRef<Path>) -> Result<Self, SandboxError> {
    let raw_root = root.as_ref();
    let canonical_root = fs::canonicalize(raw_root).map_err(|e| SandboxError::Io {
      context: format!("canonicalize workspace root '{}'", raw_root.display()),
      message: e.to_string(),
    })?;
    Ok(Self { canonical_root })
  }

  pub fn canonical_root(&self) -> &Path {
    &self.canonical_root
  }

  /// Resolves a path that must already exist inside the workspace jail.
  pub fn resolve_existing(&self, candidate: &Path) -> Result<PathBuf, SandboxError> {
    let resolved = self.resolve_internal(candidate, false)?;
    if !resolved.exists() {
      return Err(SandboxError::Io {
        context: format!("resolve existing '{}'", candidate.display()),
        message: "file or directory does not exist".to_string(),
      });
    }
    Ok(resolved)
  }

  /// Resolves a destination path for atomic creation/modification, allowing non-existent
  /// leaf components while strictly resolving symlinks on every existing ancestor.
  pub fn resolve_for_write(&self, candidate: &Path) -> Result<PathBuf, SandboxError> {
    self.resolve_internal(candidate, true)
  }

  fn resolve_internal(
    &self,
    candidate: &Path,
    allow_missing_tail: bool,
  ) -> Result<PathBuf, SandboxError> {
    let raw_str = candidate.to_string_lossy().into_owned();
    if raw_str.contains('\0') {
      return Err(SandboxError::NullByteInPath(raw_str));
    }

    let mut cur =
      if candidate.is_absolute() { PathBuf::from("/") } else { self.canonical_root.clone() };

    let mut token_queue: VecDeque<PathToken> =
      candidate.components().map(PathToken::from).collect();
    let mut symlink_hops = 0usize;
    let mut entered_missing_tail = false;

    while let Some(tok) = token_queue.pop_front() {
      match tok {
        PathToken::Root => {
          cur = PathBuf::from("/");
          entered_missing_tail = false;
        }
        PathToken::CurDir => {}
        PathToken::ParentDir => {
          if !candidate.is_absolute() && cur == self.canonical_root {
            return Err(SandboxError::SandboxEscapeAttempt {
              requested: raw_str,
              resolved: cur
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "/".to_string()),
              jail_root: self.canonical_root.display().to_string(),
            });
          }
          cur.pop();
        }
        PathToken::Normal(seg) => {
          cur.push(&seg);
          if entered_missing_tail {
            continue;
          }
          match fs::symlink_metadata(&cur) {
            Ok(meta) => {
              if meta.file_type().is_symlink() {
                symlink_hops += 1;
                if symlink_hops > MAX_SYMLINK_HOPS {
                  return Err(SandboxError::SymlinkHopLimitExceeded {
                    requested: raw_str,
                    max_hops: MAX_SYMLINK_HOPS,
                  });
                }
                let link_target = fs::read_link(&cur).map_err(|e| SandboxError::Io {
                  context: format!("read_link '{}'", cur.display()),
                  message: e.to_string(),
                })?;
                cur.pop();
                let new_tokens: Vec<PathToken> =
                  link_target.components().map(PathToken::from).collect();
                for t in new_tokens.into_iter().rev() {
                  token_queue.push_front(t);
                }
              }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound && allow_missing_tail => {
              entered_missing_tail = true;
            }
            Err(err) => {
              return Err(SandboxError::Io {
                context: format!("stat component '{}'", cur.display()),
                message: err.to_string(),
              });
            }
          }
        }
      }
    }

    if !cur.starts_with(&self.canonical_root) {
      return Err(SandboxError::SandboxEscapeAttempt {
        requested: raw_str,
        resolved: cur.display().to_string(),
        jail_root: self.canonical_root.display().to_string(),
      });
    }

    Ok(cur)
  }

  /// Reads a UTF-8 file inside the jail and returns its content plus a 12-hex SHA-256 CAS anchor.
  pub fn read_anchored(&self, rel_or_abs: &Path) -> Result<AnchoredFileSnapshot, SandboxError> {
    let safe_path = self.resolve_existing(rel_or_abs)?;
    let content = fs::read_to_string(&safe_path).map_err(|e| SandboxError::Io {
      context: format!("read '{}'", safe_path.display()),
      message: e.to_string(),
    })?;
    let anchor = compute_anchor(&content);
    let line_count = content.lines().count();
    let rel_display =
      safe_path.strip_prefix(&self.canonical_root).unwrap_or(&safe_path).display().to_string();
    Ok(AnchoredFileSnapshot { relative_path: rel_display, anchor, line_count, content })
  }

  /// Atomically writes `bytes` to `rel_or_abs` inside the jail via same-directory temp file,
  /// `File::sync_all()`, atomic POSIX `rename(2)`, and parent directory sync.
  pub fn write_atomic(&self, rel_or_abs: &Path, bytes: &[u8]) -> Result<String, SandboxError> {
    let target_path = self.resolve_for_write(rel_or_abs)?;
    let parent = target_path.parent().ok_or_else(|| SandboxError::Io {
      context: format!("parent of '{}'", target_path.display()),
      message: "target has no parent directory".to_string(),
    })?;
    if !parent.starts_with(&self.canonical_root) {
      return Err(SandboxError::SandboxEscapeAttempt {
        requested: rel_or_abs.display().to_string(),
        resolved: parent.display().to_string(),
        jail_root: self.canonical_root.display().to_string(),
      });
    }

    write_file_atomic(&target_path, bytes).map_err(|e| SandboxError::Io {
      context: format!("atomic write '{}'", target_path.display()),
      message: e.to_string(),
    })?;

    Ok(compute_anchor_bytes(bytes))
  }
}

#[derive(Debug, Clone)]
enum PathToken {
  Root,
  CurDir,
  ParentDir,
  Normal(std::ffi::OsString),
}

impl From<Component<'_>> for PathToken {
  fn from(c: Component<'_>) -> Self {
    match c {
      Component::Prefix(_) | Component::RootDir => Self::Root,
      Component::CurDir => Self::CurDir,
      Component::ParentDir => Self::ParentDir,
      Component::Normal(s) => Self::Normal(s.to_os_string()),
    }
  }
}

pub fn compute_anchor(text: &str) -> String {
  compute_anchor_bytes(text.as_bytes())
}

pub fn compute_anchor_bytes(bytes: &[u8]) -> String {
  sha256_prefix_hex(bytes, 6)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchoredFileSnapshot {
  pub relative_path: String,
  pub anchor: String,
  pub line_count: usize,
  pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EditMatchMode {
  Exact,
  IndentNormalized,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditBlockAnchoredArgs {
  pub path: String,
  pub expected_anchor: Option<String>,
  pub old_block: String,
  pub new_block: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditBlockOutcome {
  pub relative_path: String,
  pub previous_anchor: String,
  pub new_anchor: String,
  pub match_mode: EditMatchMode,
  pub matched_start_line: usize,
}

/// Applies a CAS-anchored, uniqueness-checked block edit (`Exact` first, then
/// `IndentNormalized` fallback with base-indentation preservation) and commits via `write_atomic`.
pub fn apply_anchored_edit(
  jail: &WorkspaceJail,
  args: &EditBlockAnchoredArgs,
) -> Result<EditBlockOutcome, SandboxError> {
  if args.old_block.is_empty() {
    return Err(SandboxError::TargetNotFound { path: args.path.clone() });
  }
  let snapshot = jail.read_anchored(Path::new(&args.path))?;
  if let Some(expected) = &args.expected_anchor
    && expected != &snapshot.anchor
  {
    return Err(SandboxError::StaleFileAnchor {
      path: snapshot.relative_path,
      expected_anchor: expected.clone(),
      actual_anchor: snapshot.anchor,
    });
  }

  let exact_positions: Vec<usize> =
    snapshot.content.match_indices(&args.old_block).map(|(idx, _)| idx).collect();

  let (updated, mode, start_line) = match exact_positions.len() {
    1 => {
      let byte_idx = exact_positions[0];
      let line_no = 1 + snapshot.content[..byte_idx].bytes().filter(|&b| b == b'\n').count();
      let mut out = String::with_capacity(
        snapshot
          .content
          .len()
          .saturating_sub(args.old_block.len())
          .saturating_add(args.new_block.len()),
      );
      out.push_str(&snapshot.content[..byte_idx]);
      out.push_str(&args.new_block);
      out.push_str(&snapshot.content[byte_idx + args.old_block.len()..]);
      (out, EditMatchMode::Exact, line_no)
    }
    n if n > 1 => {
      let line_nos = exact_positions
        .into_iter()
        .map(|idx| 1 + snapshot.content[..idx].bytes().filter(|&b| b == b'\n').count())
        .collect();
      return Err(SandboxError::AmbiguousTarget {
        path: snapshot.relative_path,
        match_count: n,
        one_based_lines: line_nos,
      });
    }
    _ => replace_indent_normalized(
      &snapshot.relative_path,
      &snapshot.content,
      &args.old_block,
      &args.new_block,
    )?,
  };

  let new_anchor = jail.write_atomic(Path::new(&args.path), updated.as_bytes())?;
  Ok(EditBlockOutcome {
    relative_path: snapshot.relative_path,
    previous_anchor: snapshot.anchor,
    new_anchor,
    match_mode: mode,
    matched_start_line: start_line,
  })
}

fn leading_spaces(line: &str) -> usize {
  line.bytes().take_while(|&b| b == b' ').count()
}

fn min_non_empty_indent(lines: &[&str]) -> usize {
  lines.iter().filter(|l| !l.trim().is_empty()).map(|l| leading_spaces(l)).min().unwrap_or(0)
}

fn strip_base_indent(lines: &[&str], base: usize) -> Vec<String> {
  lines
    .iter()
    .map(|l| {
      if l.trim().is_empty() {
        String::new()
      } else {
        let cut = base.min(leading_spaces(l));
        l[cut..].trim_end_matches('\r').to_string()
      }
    })
    .collect()
}

fn replace_indent_normalized(
  rel_path: &str,
  file_text: &str,
  old_block: &str,
  new_block: &str,
) -> Result<(String, EditMatchMode, usize), SandboxError> {
  let file_lines: Vec<&str> = file_text.split('\n').collect();
  let old_lines_raw: Vec<&str> = old_block.trim_end_matches('\n').split('\n').collect();
  let new_lines_raw: Vec<&str> = new_block.trim_end_matches('\n').split('\n').collect();

  if old_lines_raw.is_empty() || old_lines_raw.len() > file_lines.len() {
    return Err(SandboxError::TargetNotFound { path: rel_path.to_string() });
  }

  let old_base = min_non_empty_indent(&old_lines_raw);
  let old_deindented = strip_base_indent(&old_lines_raw, old_base);
  let win = old_lines_raw.len();

  let mut hits: Vec<(usize, usize)> = Vec::new();
  for start in 0..=(file_lines.len() - win) {
    let candidate_slice = &file_lines[start..start + win];
    let cand_base = min_non_empty_indent(candidate_slice);
    let cand_deindented = strip_base_indent(candidate_slice, cand_base);
    if cand_deindented == old_deindented {
      hits.push((start, cand_base));
    }
  }

  match hits.len() {
    0 => Err(SandboxError::TargetNotFound { path: rel_path.to_string() }),
    n if n > 1 => Err(SandboxError::AmbiguousTarget {
      path: rel_path.to_string(),
      match_count: n,
      one_based_lines: hits.into_iter().map(|(s, _)| s + 1).collect(),
    }),
    _ => {
      let (start_idx, file_base_indent) = hits[0];
      let new_base = min_non_empty_indent(&new_lines_raw);
      let new_deindented = strip_base_indent(&new_lines_raw, new_base);
      let pad = " ".repeat(file_base_indent);
      let reindented_new: Vec<String> = new_deindented
        .into_iter()
        .map(|l| if l.is_empty() { String::new() } else { format!("{pad}{l}") })
        .collect();

      let mut out_lines: Vec<String> = Vec::with_capacity(
        file_lines.len().saturating_sub(win).saturating_add(reindented_new.len()),
      );
      for l in &file_lines[..start_idx] {
        out_lines.push((*l).to_string());
      }
      out_lines.extend(reindented_new);
      for l in &file_lines[start_idx + win..] {
        out_lines.push((*l).to_string());
      }
      Ok((out_lines.join("\n"), EditMatchMode::IndentNormalized, start_idx + 1))
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustSymbolHit {
  pub relative_path: String,
  pub kind: String,
  pub symbol_name: String,
}

/// Walks `.rs` files strictly inside `WorkspaceJail`, parses them with `syn::parse_file`,
/// and extracts top-level and inherent/trait `impl` symbols matching `pattern`.
pub fn search_rust_symbols(
  jail: &WorkspaceJail,
  pattern: &str,
) -> Result<Vec<RustSymbolHit>, SandboxError> {
  let re = Regex::new(pattern).map_err(|e| SandboxError::InvalidRegex {
    pattern: pattern.to_string(),
    reason: e.to_string(),
  })?;

  let mut rs_files = Vec::new();
  collect_jailed_rs_files(jail, jail.canonical_root(), &mut rs_files)?;
  rs_files.sort();

  let mut hits = Vec::new();
  for path in rs_files {
    let rel = path.strip_prefix(jail.canonical_root()).unwrap_or(&path).display().to_string();
    let src = fs::read_to_string(&path).map_err(|e| SandboxError::Io {
      context: format!("read rust source '{rel}'"),
      message: e.to_string(),
    })?;
    if let Ok(syntax) = syn::parse_file(&src) {
      for item in &syntax.items {
        collect_item_symbols(&rel, item, &re, &mut hits);
      }
    }
  }
  Ok(hits)
}

fn collect_jailed_rs_files(
  jail: &WorkspaceJail,
  dir: &Path,
  out: &mut Vec<PathBuf>,
) -> Result<(), SandboxError> {
  let entries = fs::read_dir(dir).map_err(|e| SandboxError::Io {
    context: format!("read_dir '{}'", dir.display()),
    message: e.to_string(),
  })?;
  for entry_res in entries {
    let entry = entry_res
      .map_err(|e| SandboxError::Io { context: "dir entry".to_string(), message: e.to_string() })?;
    let name = entry.file_name();
    let name_str = name.to_string_lossy();
    if name_str == ".git" || name_str == "target" || name_str.starts_with(".rie_atomic_") {
      continue;
    }
    let candidate = entry.path();
    let Ok(resolved) = jail.resolve_existing(&candidate) else {
      continue;
    };
    if resolved.is_dir() {
      collect_jailed_rs_files(jail, &resolved, out)?;
    } else if resolved.extension().and_then(|s| s.to_str()) == Some("rs") {
      out.push(resolved);
    }
  }
  Ok(())
}

fn collect_item_symbols(rel_path: &str, item: &Item, re: &Regex, hits: &mut Vec<RustSymbolHit>) {
  match item {
    Item::Fn(f) => {
      let name = f.sig.ident.to_string();
      if re.is_match(&name) {
        hits.push(RustSymbolHit {
          relative_path: rel_path.to_string(),
          kind: "fn".to_string(),
          symbol_name: name,
        });
      }
    }
    Item::Struct(s) => {
      let name = s.ident.to_string();
      if re.is_match(&name) {
        hits.push(RustSymbolHit {
          relative_path: rel_path.to_string(),
          kind: "struct".to_string(),
          symbol_name: name,
        });
      }
    }
    Item::Enum(e) => {
      let name = e.ident.to_string();
      if re.is_match(&name) {
        hits.push(RustSymbolHit {
          relative_path: rel_path.to_string(),
          kind: "enum".to_string(),
          symbol_name: name,
        });
      }
    }
    Item::Trait(t) => {
      let name = t.ident.to_string();
      if re.is_match(&name) {
        hits.push(RustSymbolHit {
          relative_path: rel_path.to_string(),
          kind: "trait".to_string(),
          symbol_name: name,
        });
      }
    }
    Item::Impl(imp) => {
      for sub in &imp.items {
        if let ImplItem::Fn(m) = sub {
          let name = m.sig.ident.to_string();
          if re.is_match(&name) {
            hits.push(RustSymbolHit {
              relative_path: rel_path.to_string(),
              kind: "method".to_string(),
              symbol_name: name,
            });
          }
        }
      }
    }
    _ => {}
  }
}
