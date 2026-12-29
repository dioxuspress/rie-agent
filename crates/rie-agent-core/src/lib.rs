//! Shared zero-`unwrap()` engineering primitives across the `rie-agent` workspace.
//!
//! Consolidates genuinely repeated low-level invariants across all progressive runtime crates:
//! - Deterministic `BTreeMap`-sorted JSON canonicalization for prefix-cache & dedup stability
//! - Lowercase hexadecimal SHA-256 full/prefix digests
//! - Crash-safe POSIX atomic file writes (`create_new` temp -> `sync_all` -> `rename` -> dir sync)
//! - Mandatory `.no_proxy()` loopback HTTP client construction for local tests & vLLM servers
//! - Unified CLI argument parsing (`--live-vllm`, `--model`, `--metrics-out`)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::Client;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Standard boxed thread-safe error type used by workspace benchmarks and examples.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

static ATOMIC_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Recursively sorts every JSON object's keys via `BTreeMap` so serialized JSON bytes
/// are 100% deterministic across processes, platforms, and turns.
pub fn canonicalize_json(value: &Value) -> Value {
  match value {
    Value::Object(map) => {
      let sorted: BTreeMap<String, Value> =
        map.iter().map(|(k, v)| (k.clone(), canonicalize_json(v))).collect();
      let mut out = Map::with_capacity(sorted.len());
      for (k, v) in sorted {
        out.insert(k, v);
      }
      Value::Object(out)
    }
    Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
    other => other.clone(),
  }
}

/// Parses and canonicalizes a JSON string; falls back to trimmed input if `raw` is not valid JSON.
pub fn canonicalize_json_str(raw: &str) -> String {
  match serde_json::from_str::<Value>(raw) {
    Ok(val) => {
      serde_json::to_string(&canonicalize_json(&val)).unwrap_or_else(|_| raw.trim().to_owned())
    }
    Err(_) => raw.trim().to_owned(),
  }
}

/// Computes a full 64-character lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
  sha256_prefix_hex(bytes, 32)
}

/// Computes the first `take_bytes` bytes (up to 32) of the SHA-256 digest as lowercase hex.
pub fn sha256_prefix_hex(bytes: &[u8], take_bytes: usize) -> String {
  let mut hasher = Sha256::new();
  hasher.update(bytes);
  let digest = hasher.finalize();
  let count = take_bytes.min(digest.len());
  let mut out = String::with_capacity(count * 2);
  for &b in digest.iter().take(count) {
    let _ = write!(&mut out, "{b:02x}");
  }
  out
}

/// Atomically writes `bytes` to `target_path` via a same-directory temp file:
/// `create_new` -> `write_all` -> `sync_all` -> `rename` -> parent dir `sync_all`.
/// Cleans up the temporary file if any step fails before rename.
pub fn write_file_atomic(target_path: &Path, bytes: &[u8]) -> io::Result<()> {
  let parent = target_path.parent().ok_or_else(|| {
    io::Error::new(io::ErrorKind::InvalidInput, "atomic write target has no parent directory")
  })?;
  fs::create_dir_all(parent)?;

  let seq = ATOMIC_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
  let tmp_path = parent.join(format!(".rie_atomic_{}_{seq}.tmp", std::process::id()));

  let write_result = (|| -> io::Result<()> {
    let mut tmp = OpenOptions::new().write(true).create_new(true).open(&tmp_path)?;
    tmp.write_all(bytes)?;
    tmp.sync_all()?;
    drop(tmp);

    fs::rename(&tmp_path, target_path)?;
    if let Ok(dir_handle) = File::open(parent) {
      let _ = dir_handle.sync_all();
    }
    Ok(())
  })();

  if write_result.is_err() {
    let _ = fs::remove_file(&tmp_path);
  }
  write_result
}

/// Builds a `reqwest::Client` with `.no_proxy()` explicitly enabled so loopback test servers
/// (`127.0.0.1`) and local vLLM endpoints are never hijacked by host HTTP/SOCKS proxies.
pub fn build_local_no_proxy_client(timeout: Duration) -> Result<Client, reqwest::Error> {
  Client::builder().no_proxy().timeout(timeout).build()
}

/// Rounds a floating-point metric to 2 decimal places for stable JSON reporting.
pub fn round2(value: f64) -> f64 {
  (value * 100.0).round() / 100.0
}

/// Common CLI options shared by `rie-agent-v01` through `rie-agent-v10` binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkCliArgs {
  pub live_vllm: Option<String>,
  pub model: String,
  pub metrics_out: Option<String>,
}

impl BenchmarkCliArgs {
  /// Parses `--live-vllm <url>`, `--model <id>`, and `--metrics-out <path>` from process args.
  pub fn parse_from_env() -> Self {
    Self::parse_from_iter(std::env::args().skip(1))
  }

  /// Parses CLI options from an arbitrary iterator (testable without mutating process args).
  pub fn parse_from_iter<I, S>(iter: I) -> Self
  where
    I: IntoIterator<Item = S>,
    S: Into<String>,
  {
    let args: Vec<String> = iter.into_iter().map(Into::into).collect();
    let mut live_vllm = None;
    let mut model = "Qwen/Qwen3-4B".to_owned();
    let mut metrics_out = None;

    let mut idx = 0usize;
    while idx < args.len() {
      match args[idx].as_str() {
        "--live-vllm" if idx + 1 < args.len() => {
          live_vllm = Some(args[idx + 1].clone());
          idx += 2;
        }
        "--model" if idx + 1 < args.len() => {
          model = args[idx + 1].clone();
          idx += 2;
        }
        "--metrics-out" if idx + 1 < args.len() => {
          metrics_out = Some(args[idx + 1].clone());
          idx += 2;
        }
        _ => {
          idx += 1;
        }
      }
    }

    Self { live_vllm, model, metrics_out }
  }

  /// Returns `(live_url, model)` when `--live-vllm` was provided.
  pub fn live_target(&self) -> Option<(String, String)> {
    self.live_vllm.as_ref().map(|url| (url.clone(), self.model.clone()))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use serde_json::json;
  use tempfile::TempDir;
  use tokio::io::{AsyncReadExt, AsyncWriteExt};
  use tokio::net::TcpListener;

  #[test]
  fn canonicalize_json_is_key_order_invariant() {
    let a = json!({"z": 1, "a": {"d": true, "b": [3, 2, 1]}});
    let b = json!({"a": {"b": [3, 2, 1], "d": true}, "z": 1});
    assert_eq!(canonicalize_json(&a), canonicalize_json(&b));
    assert_eq!(
      canonicalize_json_str("{\"b\":2,\"a\":1}"),
      canonicalize_json_str("{\"a\": 1, \"b\": 2}")
    );
  }

  #[test]
  fn sha256_vectors_match_rfc() {
    assert_eq!(
      sha256_hex(b"abc"),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(sha256_prefix_hex(b"abc", 6), "ba7816bf8f01");
  }

  #[test]
  fn write_file_atomic_persists_without_leaving_temp_files() -> Result<(), BoxError> {
    let dir = TempDir::new()?;
    let target = dir.path().join("nested/state.json");
    write_file_atomic(&target, br#"{"ok":true}"#)?;
    assert_eq!(fs::read_to_string(&target)?, r#"{"ok":true}"#);

    let leftovers: Vec<_> = fs::read_dir(dir.path().join("nested"))?
      .filter_map(Result::ok)
      .filter(|e| e.file_name().to_string_lossy().starts_with(".rie_atomic_"))
      .collect();
    assert!(leftovers.is_empty());
    Ok(())
  }

  #[test]
  fn benchmark_cli_args_parses_all_flags() {
    let parsed = BenchmarkCliArgs::parse_from_iter([
      "--live-vllm",
      "http://127.0.0.1:8000/v1",
      "--model",
      "Qwen/Qwen3-8B",
      "--metrics-out",
      "out.json",
    ]);
    assert_eq!(
      parsed.live_target(),
      Some(("http://127.0.0.1:8000/v1".to_owned(), "Qwen/Qwen3-8B".to_owned()))
    );
    assert_eq!(parsed.metrics_out.as_deref(), Some("out.json"));
  }

  #[tokio::test]
  async fn local_no_proxy_client_reaches_loopback() -> Result<(), BoxError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv = tokio::spawn(async move {
      if let Ok((mut sock, _)) = listener.accept().await {
        let mut buf = [0u8; 1024];
        let _ = sock.read(&mut buf).await;
        let _ = sock
          .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
          .await;
      }
    });

    let client = build_local_no_proxy_client(Duration::from_secs(5))?;
    let text = client.get(format!("http://{addr}/health")).send().await?.text().await?;
    assert_eq!(text, "ok");
    srv.abort();
    Ok(())
  }
}
