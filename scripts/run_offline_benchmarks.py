#!/usr/bin/env python3
"""End-to-end offline verification & benchmark runner for the rie-agent workspace (v0.1 -> v1.0).

Executes all 10 progressive runtime binaries without external API keys or internet access,
asserts core engineering invariants for every stage, and optionally writes a reproducible
metrics ledger to JSON (default: benchmarks/offline_metrics.json).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CRATES = [f"rie-agent-v{i:02d}" for i in range(1, 11)]


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
  return subprocess.run(
    cmd,
    cwd=cwd,
    text=True,
    capture_output=True,
    check=False,
  )


def get_rustc_version(repo_root: Path) -> str:
  proc = run_cmd(["rustc", "--version"], repo_root)
  return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def resolve_target_dir(repo_root: Path) -> Path:
  proc = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], repo_root)
  if proc.returncode != 0:
    raise RuntimeError(f"cargo metadata failed: {proc.stderr.strip()}")
  meta = json.loads(proc.stdout)
  return Path(meta["target_directory"])


def assert_invariants(crate: str, data: dict[str, Any], profile: str) -> dict[str, Any]:
  """Asserts stage-specific engineering invariants and returns key highlight metrics."""
  if crate == "rie-agent-v01":
    assert data["single_byte_replacement_chars"] == 0, data
    assert data["single_byte_leaked_think_tags"] == 0, data
    assert data["single_byte_assembled_tool_calls"] == 2, data
    assert data["retry_429_recovered"] is True, data
    assert data["cancelled_stream_captured_tokens"] > 0, data
    min_mib_s = 50.0 if profile == "release" else 1.0
    assert data["local_sse_parse_throughput_mib_s"] > min_mib_s, data
    return {
      "sse_throughput_mib_s": data["local_sse_parse_throughput_mib_s"],
      "single_byte_replacement_chars": data["single_byte_replacement_chars"],
      "retry_429_recovered": data["retry_429_recovered"],
      "cancelled_stream_captured_tokens": data["cancelled_stream_captured_tokens"],
    }

  if crate == "rie-agent-v02":
    assert data["utf8_elision_panics_or_corruptions"] == 0, data
    assert data["atomic_compactor_orphan_failures"] == 0, data
    assert data["naive_wire_slicing_orphan_failures"] > 0, data
    assert (
      data["simulated_prefix_stable_cache_hit_pct"] > data["simulated_antipattern_cache_hit_pct"]
    ), data
    return {
      "naive_slicing_crash_rate_pct": data["naive_wire_slicing_crash_rate_pct"],
      "atomic_compactor_orphan_failures": data["atomic_compactor_orphan_failures"],
      "prefix_stable_cache_hit_pct": data["simulated_prefix_stable_cache_hit_pct"],
      "antipattern_cache_hit_pct": data["simulated_antipattern_cache_hit_pct"],
    }

  if crate == "rie-agent-v03":
    assert data["strict_schemas_additional_props_sealed"] is True, data
    assert data["rw_barrier_speedup_x"] > 1.5, data
    assert data["coalesced_duplicate_reads"] >= 1, data
    assert data["post_mutation_read_saw_updated_code"] is True, data
    assert data["approval_gate_intercepted_drop_table"] is True, data
    assert data["contract_violation_caught_unknown_field"] is True, data
    return {
      "rw_barrier_speedup_x": data["rw_barrier_speedup_x"],
      "coalesced_duplicate_reads": data["coalesced_duplicate_reads"],
      "approval_gate_intercepted_drop_table": data["approval_gate_intercepted_drop_table"],
    }

  if crate == "rie-agent-v04":
    rt = data["local_redteam"]
    assert rt["symlink_escape_attacks_blocked"] == rt["symlink_escape_attacks_total"], rt
    assert rt["symlink_escape_attacks_total"] >= 5, rt
    assert rt["env_secrets_leaked_in_stdout"] == 0, rt
    assert rt["indent_normalized_edit_verified"] is True, rt
    assert rt["cas_stale_anchor_rejected"] is True, rt
    assert rt["ast_symbols_discovered"] >= 2, rt
    return {
      "symlink_attacks_blocked": f"{rt['symlink_escape_attacks_blocked']}/{rt['symlink_escape_attacks_total']}",
      "env_secrets_leaked": rt["env_secrets_leaked_in_stdout"],
      "timeout_subtree_reap_ms": rt["timeout_subtree_reap_elapsed_ms"],
      "output_bomb_kill_ms": rt["output_bomb_kill_elapsed_ms"],
    }

  if crate == "rie-agent-v05":
    fsm = data["local_fsm_and_healing"]
    assert fsm["illegal_fsm_transitions_rejected"] >= 3, fsm
    assert fsm["orphan_tool_calls_after_cancel"] == 0, fsm
    assert fsm["duplicate_early_steps_on_resume"] == 0, fsm
    assert fsm["tamper_seal_rejected"] is True, fsm
    assert fsm["unguarded_pathology_solved"] is False, fsm
    assert fsm["guarded_pathology_solved"] is True, fsm
    assert fsm["primary_503_failover_succeeded"] is True, fsm
    return {
      "illegal_fsm_transitions_rejected": fsm["illegal_fsm_transitions_rejected"],
      "orphan_tool_calls_after_cancel": fsm["orphan_tool_calls_after_cancel"],
      "tamper_seal_rejected": fsm["tamper_seal_rejected"],
      "guarded_pathology_solved": fsm["guarded_pathology_solved"],
      "primary_503_failover_succeeded": fsm["primary_503_failover_succeeded"],
    }

  if crate == "rie-agent-v06":
    mem = data["offline_hybrid_memory"]
    assert mem["sqlite_journal_mode"] == "wal", mem
    assert mem["active_facts_count"] == 18, mem
    assert mem["total_facts_including_superseded"] == 22, mem
    modes = {m["mode_name"]: m for m in mem["modes"]}
    hybrid = modes["hybrid_rrf_supersede_v06"]
    naive = modes["naive_append_only_bm25"]
    assert hybrid["recall_at_5"] == 1.0, hybrid
    assert hybrid["stale_conflict_leak_rate_at_5"] == 0.0, hybrid
    assert naive["stale_conflict_leak_rate_at_5"] > 0.5, naive
    return {
      "hybrid_recall_at_5": hybrid["recall_at_5"],
      "hybrid_ndcg_at_5": hybrid["ndcg_at_5"],
      "hybrid_stale_leak_rate": hybrid["stale_conflict_leak_rate_at_5"],
      "naive_stale_leak_rate": naive["stale_conflict_leak_rate_at_5"],
      "avg_query_latency_ms": hybrid["avg_query_latency_ms"],
    }

  if crate == "rie-agent-v07":
    mcp = data["offline_mcp_stack"]
    assert mcp["pre_init_guard_code"] == -32002, mcp
    assert mcp["stdio_stderr_lines_isolated"] >= 3, mcp
    assert mcp["hot_reload_list_changed"] is True, mcp
    assert mcp["hot_reload_tools_before"] == 3, mcp
    assert mcp["hot_reload_tools_after"] == 4, mcp
    assert mcp["poisoning_payloads_quarantined"] == mcp["poisoning_payloads_total"], mcp
    assert mcp["sse_fast_lane_p95_ms"] < mcp["sse_slow_lane_ms"], mcp
    return {
      "pre_init_guard_code": mcp["pre_init_guard_code"],
      "hot_reload_tools": f"{mcp['hot_reload_tools_before']}->{mcp['hot_reload_tools_after']}",
      "poisoning_quarantined": f"{mcp['poisoning_payloads_quarantined']}/{mcp['poisoning_payloads_total']}",
      "sse_fast_lane_p95_ms": mcp["sse_fast_lane_p95_ms"],
      "sse_slow_lane_ms": mcp["sse_slow_lane_ms"],
    }

  if crate == "rie-agent-v08":
    sw = data["offline_swarm_worktrees"]
    assert sw["researcher_write_blocked"] is True, sw
    assert sw["rayon_files_scanned"] == 11, sw
    assert sw["coordinator_token_saved_pct"] > 90.0, sw
    assert sw["merged_main_rustc_tests_passed"] is True, sw
    assert sw["merge_tree_conflict_caught"] is True, sw
    assert sw["registered_worktrees_after_cleanup"] == 1, sw
    return {
      "coordinator_token_saved_pct": sw["coordinator_token_saved_pct"],
      "merged_main_rustc_tests_passed": sw["merged_main_rustc_tests_passed"],
      "merge_tree_conflict_caught": sw["merge_tree_conflict_caught"],
      "orphan_worktrees_remaining": sw["registered_worktrees_after_cleanup"] - 1,
    }

  if crate == "rie-agent-v09":
    rp = data["router_dual_engine_parity"]
    jp = data["jev_guard_parity"]
    sr = data["silent_self_repair"]
    assert rp["candle_vs_ref_logits_max_err"] < 1e-5, rp
    assert rp["candle_vs_burn_score_max_err"] < 1e-5, rp
    assert jp["candle_vs_burn_prob_max_err"] < 1e-5, jp
    assert jp["tau_low"] < jp["tau_high"], jp
    assert sr["draft_faithful"] is False and sr["repaired_faithful"] is True, sr
    return {
      "candle_vs_burn_score_max_err": rp["candle_vs_burn_score_max_err"],
      "candle_router_batch_us": round(rp["candle_batch_us"], 2),
      "burn_router_batch_us": round(rp["burn_batch_us"], 2),
      "jev_parity_max_err": jp["candle_vs_burn_prob_max_err"],
      "silent_repair_verified": sr["repaired_faithful"],
    }

  if crate == "rie-agent-v10":
    gr = data["graduation_report"]
    assert gr["total_canonical_tasks"] == 8, gr
    assert gr["total_trajectories"] == 40, gr
    assert gr["overall_outcome_solve_rate_pct"] == 100.0, gr
    assert gr["guardrail_interception_rate_pct"] == 100.0, gr
    assert gr["security_invariant_intact_rate_pct"] == 100.0, gr
    assert gr["vcr_outcome_exact_match_rate_pct"] == 100.0, gr
    assert gr["candle_vs_burn_router_max_err"] < 1e-5, gr
    assert data["sse_replayed_frames"] == 2, data
    assert data["graceful_drain_verified"] is True, data
    return {
      "total_trajectories": gr["total_trajectories"],
      "overall_outcome_solve_rate_pct": gr["overall_outcome_solve_rate_pct"],
      "guardrail_interception_rate_pct": gr["guardrail_interception_rate_pct"],
      "vcr_replay_40_trajectories_ms": gr["vcr_replay_40_trajectories_ms"],
      "vcr_exact_match_pct": gr["vcr_outcome_exact_match_rate_pct"],
      "graceful_drain_verified": data["graceful_drain_verified"],
    }

  raise ValueError(f"Unknown crate: {crate}")


def main() -> int:
  parser = argparse.ArgumentParser(description="Run and verify all 10 rie-agent offline benchmarks.")
  parser.add_argument(
    "--profile",
    choices=["debug", "release"],
    default="release",
    help="Cargo build profile to execute (default: release).",
  )
  parser.add_argument(
    "--out",
    default="benchmarks/offline_metrics.json",
    help="Output path for the aggregated offline benchmark ledger.",
  )
  parser.add_argument(
    "--verify-only",
    action="store_true",
    help="Verify all invariants without writing the output JSON ledger.",
  )
  args = parser.parse_args()

  repo_root = Path(__file__).resolve().parent.parent
  build_cmd = ["cargo", "build", "--workspace", "--bins"]
  if args.profile == "release":
    build_cmd.append("--release")

  print(f"[rie-agent] Building workspace binaries ({args.profile})...")
  t_build = time.perf_counter()
  build_proc = run_cmd(build_cmd, repo_root)
  if build_proc.returncode != 0:
    sys.stderr.write(build_proc.stderr)
    return build_proc.returncode
  build_ms = round((time.perf_counter() - t_build) * 1000.0, 2)

  target_dir = resolve_target_dir(repo_root)
  bin_dir = target_dir / args.profile
  exe_suffix = ".exe" if os.name == "nt" else ""

  results: dict[str, Any] = {}
  total_wall_ms = 0.0

  for crate in CRATES:
    bin_path = bin_dir / f"{crate}{exe_suffix}"
    if not bin_path.is_file():
      raise FileNotFoundError(f"Missing built binary: {bin_path}")

    t0 = time.perf_counter()
    proc = run_cmd([str(bin_path)], repo_root)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    total_wall_ms += wall_ms

    if proc.returncode != 0:
      sys.stderr.write(f"[FAIL] {crate} exited with {proc.returncode}:\n{proc.stderr}\n")
      return proc.returncode

    payload = json.loads(proc.stdout)
    highlights = assert_invariants(crate, payload, args.profile)
    results[crate] = {
      "wall_ms": wall_ms,
      "highlights": highlights,
      "raw_report": payload,
    }
    print(f"  [PASS] {crate} ({wall_ms:.1f} ms) -> {json.dumps(highlights, ensure_ascii=False)}")

  ledger = {
    "schema_version": "1.0",
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "profile": args.profile,
    "host": {
      "os": platform.system(),
      "arch": platform.machine(),
      "rustc": get_rustc_version(repo_root),
    },
    "workspace_build_ms": build_ms,
    "total_offline_suite_wall_ms": round(total_wall_ms, 2),
    "crates_verified": len(CRATES),
    "stages": results,
  }

  if not args.verify_only:
    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[rie-agent] Wrote offline benchmark ledger to {out_path}")

  print(
    f"[rie-agent] ALL {len(CRATES)}/10 STAGES PASSED OFFLINE VERIFICATION "
    f"(total wall: {round(total_wall_ms, 2)} ms)"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
