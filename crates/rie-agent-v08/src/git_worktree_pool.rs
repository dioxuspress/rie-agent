use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::subagent_bus_and_roles::{SubagentRole, SwarmError, ToolCapability};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MergePrecheck {
  Clean { tree_oid: String },
  Conflicted { details: String },
}

/// Zero-object-copy `git worktree` pool isolating concurrent coding subagents onto independent
/// branches and working directories while sharing `.git/objects`.
#[derive(Clone)]
pub struct WorktreePool {
  repo_root: PathBuf,
  worktrees_dir: PathBuf,
  active_branches: Arc<Mutex<HashSet<String>>>,
}

pub struct WorktreeLease {
  repo_root: PathBuf,
  lease_dir: PathBuf,
  pub branch_name: String,
  active_branches: Arc<Mutex<HashSet<String>>>,
  disarmed: bool,
}

impl WorktreeLease {
  pub fn path(&self) -> &Path {
    &self.lease_dir
  }

  pub fn write_rel_file(
    &self,
    role: SubagentRole,
    rel_path: &str,
    content: &str,
  ) -> Result<(), SwarmError> {
    role.enforce(ToolCapability::MutateWorkspace)?;
    let full = self.lease_dir.join(rel_path);
    if let Some(parent) = full.parent() {
      std::fs::create_dir_all(parent).map_err(|e| SwarmError::Io(e.to_string()))?;
    }
    std::fs::write(full, content).map_err(|e| SwarmError::Io(e.to_string()))
  }

  pub fn read_rel_file(&self, role: SubagentRole, rel_path: &str) -> Result<String, SwarmError> {
    role.enforce(ToolCapability::ReadWorkspace)?;
    std::fs::read_to_string(self.lease_dir.join(rel_path))
      .map_err(|e| SwarmError::Io(e.to_string()))
  }

  pub async fn run_rustc_tests(
    &self,
    role: SubagentRole,
    entry_rel: &str,
  ) -> Result<(bool, String), SwarmError> {
    role.enforce(ToolCapability::RunCompilerTests)?;
    run_rustc_test_in_dir(&self.lease_dir, entry_rel).await
  }

  pub async fn commit_all(&self, message: &str) -> Result<String, SwarmError> {
    run_git(&self.lease_dir, &["add", "-A"]).await?;
    run_git(&self.lease_dir, &["commit", "-m", message]).await?;
    let head = run_git(&self.lease_dir, &["rev-parse", "--short", "HEAD"]).await?;
    Ok(head.trim().to_string())
  }
}

impl Drop for WorktreeLease {
  fn drop(&mut self) {
    if !self.disarmed {
      let _ = StdCommand::new("git")
        .arg("-C")
        .arg(&self.repo_root)
        .args(["worktree", "remove", "--force"])
        .arg(&self.lease_dir)
        .output();
      let _ =
        StdCommand::new("git").arg("-C").arg(&self.repo_root).args(["worktree", "prune"]).output();
      self.active_branches.lock().remove(&self.branch_name);
    }
  }
}

impl WorktreePool {
  pub async fn init_repo(base_dir: &Path) -> Result<Self, SwarmError> {
    let repo_root = base_dir.join("repo_main");
    let worktrees_dir = base_dir.join("worktree_leases");
    std::fs::create_dir_all(&repo_root).map_err(|e| SwarmError::Io(e.to_string()))?;
    std::fs::create_dir_all(&worktrees_dir).map_err(|e| SwarmError::Io(e.to_string()))?;

    run_git(&repo_root, &["init", "-b", "main"]).await?;
    Ok(Self { repo_root, worktrees_dir, active_branches: Arc::new(Mutex::new(HashSet::new())) })
  }

  pub fn repo_root(&self) -> &Path {
    &self.repo_root
  }

  pub async fn commit_main_baseline(&self, message: &str) -> Result<String, SwarmError> {
    run_git(&self.repo_root, &["add", "-A"]).await?;
    run_git(&self.repo_root, &["commit", "-m", message]).await?;
    let oid = run_git(&self.repo_root, &["rev-parse", "--short", "HEAD"]).await?;
    Ok(oid.trim().to_string())
  }

  pub async fn lease_branch(
    &self,
    branch_name: &str,
    base_ref: &str,
  ) -> Result<WorktreeLease, SwarmError> {
    let safe_dir_name = branch_name.replace('/', "__");
    let lease_dir = self.worktrees_dir.join(safe_dir_name);
    let lease_str =
      lease_dir.to_str().ok_or_else(|| SwarmError::Io("non-UTF8 lease path".to_string()))?;

    run_git(&self.repo_root, &["worktree", "add", "-b", branch_name, lease_str, base_ref]).await?;
    self.active_branches.lock().insert(branch_name.to_string());

    Ok(WorktreeLease {
      repo_root: self.repo_root.clone(),
      lease_dir,
      branch_name: branch_name.to_string(),
      active_branches: Arc::clone(&self.active_branches),
      disarmed: false,
    })
  }

  /// Lossless in-memory 3-way merge precheck via `git merge-tree` without touching `main` index.
  pub async fn precheck_three_way_merge(
    &self,
    target_ref: &str,
    branch_name: &str,
  ) -> Result<MergePrecheck, SwarmError> {
    let write_tree = Command::new("git")
      .arg("-C")
      .arg(&self.repo_root)
      .args(["merge-tree", "--write-tree", target_ref, branch_name])
      .output()
      .await
      .map_err(|e| SwarmError::Git(format!("spawn git merge-tree failed: {e}")))?;

    let stdout = String::from_utf8_lossy(&write_tree.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&write_tree.stderr).trim().to_string();

    if write_tree.status.success() {
      let tree_oid = stdout.lines().next().unwrap_or_default().to_string();
      return Ok(MergePrecheck::Clean { tree_oid });
    }

    if stderr.contains("unknown option") || stderr.contains("usage:") {
      let base = run_git(&self.repo_root, &["merge-base", target_ref, branch_name]).await?;
      let classic =
        run_git(&self.repo_root, &["merge-tree", base.trim(), target_ref, branch_name]).await?;
      if classic.contains("+<<<<<<<") || classic.contains("changed in both") {
        return Ok(MergePrecheck::Conflicted { details: classic });
      }
      return Ok(MergePrecheck::Clean { tree_oid: "classic-merge-tree-clean".to_string() });
    }

    Ok(MergePrecheck::Conflicted { details: if stdout.is_empty() { stderr } else { stdout } })
  }

  pub async fn merge_lease_into_main(
    &self,
    coordinator_role: SubagentRole,
    mut lease: WorktreeLease,
  ) -> Result<String, SwarmError> {
    coordinator_role.enforce(ToolCapability::ManageWorktreeMerge)?;
    match self.precheck_three_way_merge("main", &lease.branch_name).await? {
      MergePrecheck::Clean { .. } => {}
      MergePrecheck::Conflicted { details } => {
        return Err(SwarmError::MergeConflict { branch: lease.branch_name.clone(), details });
      }
    }

    let msg = format!("Merge isolated subagent branch {}", lease.branch_name);
    run_git(&self.repo_root, &["merge", "--no-ff", "-m", &msg, &lease.branch_name]).await?;

    let lease_str = lease
      .lease_dir
      .to_str()
      .ok_or_else(|| SwarmError::Io("non-UTF8 lease path".to_string()))?
      .to_string();
    let _ = run_git(&self.repo_root, &["worktree", "remove", "--force", &lease_str]).await;
    let _ = run_git(&self.repo_root, &["worktree", "prune"]).await;
    self.active_branches.lock().remove(&lease.branch_name);
    lease.disarmed = true;

    let head = run_git(&self.repo_root, &["rev-parse", "--short", "HEAD"]).await?;
    Ok(head.trim().to_string())
  }

  pub async fn registered_worktree_count(&self) -> Result<usize, SwarmError> {
    let out = run_git(&self.repo_root, &["worktree", "list", "--porcelain"]).await?;
    let count = out.lines().filter(|line| line.starts_with("worktree ")).count();
    Ok(count)
  }

  pub fn active_lease_count(&self) -> usize {
    self.active_branches.lock().len()
  }
}

pub async fn run_rustc_test_in_dir(
  dir: &Path,
  entry_rel: &str,
) -> Result<(bool, String), SwarmError> {
  let bin_path = dir.join(".rie_test_bin");
  let compile = Command::new("rustc")
    .current_dir(dir)
    .args(["--edition=2021", "--test", entry_rel, "-o"])
    .arg(&bin_path)
    .output()
    .await
    .map_err(|e| SwarmError::Io(format!("rustc spawn failed: {e}")))?;

  if !compile.status.success() {
    let err_txt = String::from_utf8_lossy(&compile.stderr).to_string();
    return Ok((false, err_txt));
  }

  let run = Command::new(&bin_path)
    .current_dir(dir)
    .output()
    .await
    .map_err(|e| SwarmError::Io(format!("test binary exec failed: {e}")))?;
  let _ = std::fs::remove_file(&bin_path);

  let combined =
    format!("{}\n{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
  Ok((run.status.success(), combined))
}

async fn run_git(cwd: &Path, args: &[&str]) -> Result<String, SwarmError> {
  let out = Command::new("git")
    .arg("-C")
    .arg(cwd)
    .args([
      "-c",
      "user.name=rie-agent",
      "-c",
      "user.email=agent@rie.local",
      "-c",
      "commit.gpgsign=false",
    ])
    .args(args)
    .output()
    .await
    .map_err(|e| SwarmError::Git(format!("git {args:?} spawn failed: {e}")))?;

  if !out.status.success() {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    return Err(SwarmError::Git(format!(
      "git {args:?} failed: {} {}",
      stderr.trim(),
      stdout.trim()
    )));
  }
  Ok(String::from_utf8_lossy(&out.stdout).to_string())
}
