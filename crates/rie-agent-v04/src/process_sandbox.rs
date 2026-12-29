use std::collections::{BTreeMap, VecDeque};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::Notify;

use crate::workspace_jail_and_edit::{SandboxError, WorkspaceJail};

const SAFE_ENV_ALLOWLIST: &[&str] = &[
  "PATH",
  "HOME",
  "TMPDIR",
  "TMP",
  "TEMP",
  "LANG",
  "LC_ALL",
  "LC_CTYPE",
  "TERM",
  "USER",
  "CARGO_HOME",
  "RUSTUP_HOME",
  "CARGO_TARGET_DIR",
  "RUSTFLAGS",
];

const SECRET_SUBSTRINGS: &[&str] = &[
  "KEY",
  "TOKEN",
  "SECRET",
  "PASSWORD",
  "PASSWD",
  "CREDENTIAL",
  "AUTH",
  "COOKIE",
  "SESSION",
  "PRIVATE",
  "DATABASE_URL",
  "REDIS_URL",
  "AWS_",
  "GCP_",
  "ANTHROPIC_",
  "OPENAI_",
];

#[derive(Debug, Clone)]
pub struct SandboxPolicy {
  pub timeout: Duration,
  pub kill_grace_period: Duration,
  pub retained_output_bytes: usize,
  pub hard_kill_output_bytes: usize,
}

impl Default for SandboxPolicy {
  fn default() -> Self {
    Self {
      timeout: Duration::from_secs(10),
      kill_grace_period: Duration::from_millis(50),
      retained_output_bytes: 16 * 1024,
      hard_kill_output_bytes: 512 * 1024,
    }
  }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScrubbedEnvReport {
  pub kept_vars: BTreeMap<String, String>,
  pub scrubbed_keys: Vec<String>,
}

/// Default-deny environment sanitizer: keeps only allowlisted system variables,
/// rejects any variable name matching secret substrings, and pins loopback `NO_PROXY`.
pub fn scrub_environment<I>(host_vars: I) -> ScrubbedEnvReport
where
  I: IntoIterator<Item = (String, String)>,
{
  let mut kept = BTreeMap::new();
  let mut scrubbed = Vec::new();

  for (k, v) in host_vars {
    let upper = k.to_ascii_uppercase();
    let looks_secret = SECRET_SUBSTRINGS.iter().any(|pat| upper.contains(pat));
    let in_allowlist = SAFE_ENV_ALLOWLIST.iter().any(|&allowed| k == allowed);

    if in_allowlist && !looks_secret {
      kept.insert(k, v);
    } else {
      scrubbed.push(k);
    }
  }

  scrubbed.sort();
  kept.insert("NO_PROXY".to_string(), "127.0.0.1,localhost".to_string());
  kept.insert("no_proxy".to_string(), "127.0.0.1,localhost".to_string());
  kept.insert("GIT_TERMINAL_PROMPT".to_string(), "0".to_string());

  ScrubbedEnvReport { kept_vars: kept, scrubbed_keys: scrubbed }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CommandExecutionReport {
  pub exit_code: Option<i32>,
  pub timed_out: bool,
  pub killed_by_output_cap: bool,
  pub reaped_process_group: bool,
  pub wall_time_ms: f64,
  pub stdout: String,
  pub stderr: String,
  pub stdout_total_bytes: usize,
  pub stderr_total_bytes: usize,
  pub stdout_truncated_bytes: usize,
  pub stderr_truncated_bytes: usize,
  pub scrubbed_env_count: usize,
}

#[derive(Debug, Clone)]
pub struct ProcessSandbox {
  policy: SandboxPolicy,
}

impl ProcessSandbox {
  pub fn new(policy: SandboxPolicy) -> Self {
    Self { policy }
  }

  pub async fn run_command(
    &self,
    jail: &WorkspaceJail,
    program: &str,
    args: &[String],
  ) -> Result<CommandExecutionReport, SandboxError> {
    self.run_with_host_env(jail, program, args, std::env::vars()).await
  }

  pub async fn run_with_host_env<I>(
    &self,
    jail: &WorkspaceJail,
    program: &str,
    args: &[String],
    host_vars: I,
  ) -> Result<CommandExecutionReport, SandboxError>
  where
    I: IntoIterator<Item = (String, String)>,
  {
    let started = Instant::now();
    let env_report = scrub_environment(host_vars);

    let mut cmd = Command::new(program);
    cmd
      .args(args)
      .current_dir(jail.canonical_root())
      .env_clear()
      .envs(&env_report.kept_vars)
      .stdin(Stdio::null())
      .stdout(Stdio::piped())
      .stderr(Stdio::piped());

    #[cfg(unix)]
    {
      cmd.process_group(0);
    }

    let mut child = cmd.spawn().map_err(|e| SandboxError::Io {
      context: format!("spawn sandboxed command '{program}'"),
      message: e.to_string(),
    })?;

    let raw_pid = child.id().ok_or_else(|| SandboxError::Io {
      context: format!("obtain child pid for '{program}'"),
      message: "child exited before pid query".to_string(),
    })?;

    let stdout_pipe = child.stdout.take().ok_or_else(|| SandboxError::Io {
      context: "capture child stdout pipe".to_string(),
      message: "missing stdout handle".to_string(),
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| SandboxError::Io {
      context: "capture child stderr pipe".to_string(),
      message: "missing stderr handle".to_string(),
    })?;

    let bomb_tripped = Arc::new(AtomicBool::new(false));
    let bomb_notify = Arc::new(Notify::new());

    let retained = self.policy.retained_output_bytes.max(512);
    let hard_cap = self.policy.hard_kill_output_bytes.max(retained);

    let out_task = tokio::spawn(drain_bounded_pipe(
      stdout_pipe,
      retained,
      hard_cap,
      Arc::clone(&bomb_tripped),
      Arc::clone(&bomb_notify),
    ));
    let err_task = tokio::spawn(drain_bounded_pipe(
      stderr_pipe,
      retained,
      hard_cap,
      Arc::clone(&bomb_tripped),
      Arc::clone(&bomb_notify),
    ));

    let mut timed_out = false;
    let mut killed_by_output_cap = false;

    let status_opt = tokio::select! {
      biased;
      _ = bomb_notify.notified() => {
        killed_by_output_cap = true;
        None
      }
      _ = tokio::time::sleep(self.policy.timeout) => {
        timed_out = true;
        None
      }
      wait_res = child.wait() => {
        let st = wait_res.map_err(|e| SandboxError::Io {
          context: format!("wait child '{program}'"),
          message: e.to_string(),
        })?;
        Some(st)
      }
    };

    let reaped_group = reap_unix_process_group(raw_pid, self.policy.kill_grace_period).await?;

    let final_status = match status_opt {
      Some(st) => st,
      None => child.wait().await.map_err(|e| SandboxError::Io {
        context: format!("reap leader '{program}' after group signal"),
        message: e.to_string(),
      })?,
    };

    let out_summary = out_task.await.map_err(|e| SandboxError::Io {
      context: "join stdout drainer".to_string(),
      message: e.to_string(),
    })?;
    let err_summary = err_task.await.map_err(|e| SandboxError::Io {
      context: "join stderr drainer".to_string(),
      message: e.to_string(),
    })?;

    if bomb_tripped.load(Ordering::Acquire) {
      killed_by_output_cap = true;
    }

    Ok(CommandExecutionReport {
      exit_code: final_status.code(),
      timed_out,
      killed_by_output_cap,
      reaped_process_group: reaped_group,
      wall_time_ms: started.elapsed().as_secs_f64() * 1000.0,
      stdout: out_summary.rendered,
      stderr: err_summary.rendered,
      stdout_total_bytes: out_summary.total_bytes,
      stderr_total_bytes: err_summary.total_bytes,
      stdout_truncated_bytes: out_summary.truncated_bytes,
      stderr_truncated_bytes: err_summary.truncated_bytes,
      scrubbed_env_count: env_report.scrubbed_keys.len(),
    })
  }
}

struct DrainedPipe {
  rendered: String,
  total_bytes: usize,
  truncated_bytes: usize,
}

async fn drain_bounded_pipe<R>(
  mut reader: R,
  retained_limit: usize,
  hard_kill_limit: usize,
  bomb_tripped: Arc<AtomicBool>,
  bomb_notify: Arc<Notify>,
) -> DrainedPipe
where
  R: AsyncRead + Unpin,
{
  let head_cap = retained_limit / 2;
  let tail_cap = retained_limit.saturating_sub(head_cap);
  let mut head: Vec<u8> = Vec::with_capacity(head_cap.min(8192));
  let mut tail: VecDeque<u8> = VecDeque::with_capacity(tail_cap.min(8192));
  let mut total_bytes = 0usize;
  let mut buf = [0u8; 4096];

  loop {
    let n = match reader.read(&mut buf).await {
      Ok(0) => break,
      Ok(n) => n,
      Err(_) => break,
    };
    total_bytes = total_bytes.saturating_add(n);

    for &b in &buf[..n] {
      if head.len() < head_cap {
        head.push(b);
      } else if tail_cap > 0 {
        if tail.len() == tail_cap {
          tail.pop_front();
        }
        tail.push_back(b);
      }
    }

    if total_bytes > hard_kill_limit && !bomb_tripped.swap(true, Ordering::AcqRel) {
      bomb_notify.notify_one();
      break;
    }
  }

  let kept_bytes = head.len().saturating_add(tail.len());
  let truncated_bytes = total_bytes.saturating_sub(kept_bytes);

  let rendered = if truncated_bytes == 0 {
    let mut combined = head;
    combined.extend(tail);
    String::from_utf8_lossy(&combined).into_owned()
  } else {
    let tail_vec: Vec<u8> = tail.into_iter().collect();
    let head_str = String::from_utf8_lossy(&head);
    let tail_str = String::from_utf8_lossy(&tail_vec);
    format!("{head_str}\n...[ProcessSandbox elided {truncated_bytes} middle bytes]...\n{tail_str}")
  };

  DrainedPipe { rendered, total_bytes, truncated_bytes }
}

/// Two-phase `-pgid` process group reaper (`SIGTERM` -> grace poll -> `SIGKILL`).
/// Returns `true` if at least one member of the process group was still alive and signaled.
#[cfg(unix)]
pub async fn reap_unix_process_group(
  leader_pid: u32,
  grace_period: Duration,
) -> Result<bool, SandboxError> {
  let pgid =
    i32::try_from(leader_pid).map_err(|_| SandboxError::InvalidProcessGroupId(leader_pid))?;
  if pgid <= 1 {
    return Err(SandboxError::InvalidProcessGroupId(leader_pid));
  }
  let neg_pgid = -pgid;

  if !unix_pgid_alive(neg_pgid) {
    return Ok(false);
  }

  // SAFETY: `pgid` was verified `> 1`, so `neg_pgid < -1`. Passing a strictly negative
  // value `< -1` to POSIX `kill(2)` signals only the isolated process group `pgid`
  // (never `0` caller group, `-1` broadcast, or `1` init) and performs no memory dereference.
  let _ = unsafe { libc::kill(neg_pgid, libc::SIGTERM) };

  let deadline = Instant::now() + grace_period;
  while Instant::now() < deadline {
    if !unix_pgid_alive(neg_pgid) {
      return Ok(true);
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
  }

  if unix_pgid_alive(neg_pgid) {
    // SAFETY: Same invariant (`neg_pgid < -1`), escalating to `SIGKILL` for survivors
    // that ignored `SIGTERM` past `grace_period`.
    let _ = unsafe { libc::kill(neg_pgid, libc::SIGKILL) };
  }
  Ok(true)
}

#[cfg(unix)]
fn unix_pgid_alive(neg_pgid: libc::pid_t) -> bool {
  if neg_pgid >= -1 {
    return false;
  }
  // SAFETY: `kill(neg_pgid, 0)` with `sig == 0` performs kernel existence/permission check
  // on process group `-neg_pgid` without delivering a signal or touching user memory.
  let rc = unsafe { libc::kill(neg_pgid, 0) };
  if rc == 0 {
    return true;
  }
  std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
pub async fn reap_unix_process_group(
  _leader_pid: u32,
  _grace_period: Duration,
) -> Result<bool, SandboxError> {
  Ok(false)
}
