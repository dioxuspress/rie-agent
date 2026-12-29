# rie-agent

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-agent/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**Zero-Python, zero-`unwrap()`, offline-verifiable Pure-Rust Autonomous AI Agent Runtime**—progressing from a single-byte-fragmentation-proof SSE gateway (`v0.1.0`) to a multi-tenant Axum/Tower serving runtime with embedded Candle/Burn complexity routing, Mondrian split-conformal `Jev` anti-injection guardrails, and BLAKE3 VCR trajectory evaluation (`v1.0.0`).

`rie-agent` consolidates **11 crates** (`rie-agent-core` + `rie-agent-v01` through `rie-agent-v10`) inside a single Rust 2024 Cargo Workspace. Every crate enforces workspace-wide `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`, and `rust::unsafe_op_in_unsafe_fn = "deny"`. All **32 unit tests** and all **10 progressive CLI end-to-end benchmarks** run 100% offline with zero external API keys (`5.41 s` total in release mode), while every stage also supports `--live-vllm` execution against real GPU inference endpoints.

- **Companion 10-Chapter / 40-Lesson Column (Chinese)**: [Building Production AI Agent Systems from Scratch in Rust](https://rustineverything.app/course/rust-agent)
- **Engineering Case Study**: [rustineverything.app/case/rie-agent](https://rustineverything.app/case/rie-agent) · [rie-agent × rie-eval Guardrails](https://rustineverything.app/case/rie-agent-eval)
- **Sister Pure-Rust AI Repository**: [`dioxuspress/rie-rl`](https://github.com/dioxuspress/rie-rl) (13-Crate Burn RL Engine & Rust × Python Bridges)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-agent v1.0.0 Pure-Rust Autonomous AI Agent Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map (11 Crates) & Verified Benchmark Ledger

Every crate is both a reusable library (`src/lib.rs`) and a runnable CLI benchmark (`src/main.rs`). Offline release results come directly from [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json); live GPU baselines were recorded on **NVIDIA L4 (24 GB)** running `vLLM 0.34.0` (`Qwen/Qwen3-4B`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-Embedding-0.6B`).

| Crate | Version | Core Systems & Invariants | Verified Offline Release (`benchmarks/offline_metrics.json`) | Live NVIDIA L4 vLLM Baseline |
| :--- | :---: | :--- | :--- | :--- |
| [`rie-agent-core`](crates/rie-agent-core) | `0.1.0` | `BTreeMap` JSON canonicalization, SHA-256, POSIX `write_file_atomic`, `.no_proxy()` client, CLI args | `5/5` unit tests; crash-safe atomic write leaves `0` temp files | Shared across all 10 runtime crates |
| [`rie-agent-v01`](crates/rie-agent-v01) | `0.1.0` | Zero-quadratic `SseLineDecoder`, 4B UTF-8 & `<think>` FSM, OpenAI/Anthropic/Clover dLLM, 429 backoff, RAII `BillingGuard` | **`175.41 MiB/s`** SSE; `0` `U+FFFD` & `0` leaked tags under 1-byte TCP split; `17` cancelled tokens metered | `42.90 ms` TTFT; `2` parallel tool calls; `0` leaked `<think>` tags; `9` cancelled tokens captured |
| [`rie-agent-v02`](crates/rie-agent-v02) | `0.2.0` | `AtomicToolTransaction` pairing ADT, 4-zone `PrefixStableBuilder`, UTF-8-safe head-tail elision, `WatermarkCompactor` | Naive slicing crash `50.0%` (`36/72`) -> **`0`** orphans; Prefix KV hit **`99.46%`** vs `0.0%` | **`2.10×`** turn latency speedup (`3,063 ms -> 1,462 ms`) |
| [`rie-agent-v03`](crates/rie-agent-v03) | `0.3.0` | Compile-time `schemars` strict schema (`additionalProperties: false`, `$ref` inline), `ToolContractError`, `RwBarrierScheduler` | RW barrier **`3.02×`** speedup (`240.2 ms -> 79.5 ms`); duplicate read coalescing; `DROP TABLE` gated | Self-healing recovery `0.0% -> 75.0%` (`6/8`) vs generic errors |
| [`rie-agent-v04`](crates/rie-agent-v04) | `0.4.0` | Component-wise `WorkspaceJail`, 12-hex SHA-256 CAS atomic editor, `syn` AST search, env scrubbing & Unix `-pgid` subtree reaper | **`5/5`** symlink escapes blocked; **`0`** secrets leaked; `-pgid` reap `153.69 ms`; output bomb kill `37.74 ms` | 4-turn autonomous patch passes `rustc --test` in sandbox; live symlink exfil blocked |
| [`rie-agent-v05`](crates/rie-agent-v05) | `0.5.0` | Explicit `AgentFsm`, SHA-256 tamper-sealed checkpoints, $O(1)$ `PathologyDetector` (`Ping-Pong` / blind retry), 503 failover pool | `3` illegal transitions rejected; **`0`** orphans & `0` duplicate steps on resume; oscillation healed; 503 failover OK | 2-bug autonomous fix in 4 turns; trap escape **`75% -> 100%`** (`8/8`) |
| [`rie-agent-v06`](crates/rie-agent-v06) | `0.6.0` | `CodeCjkTokenizer`, SQLite WAL episodic log + `superseded_by` lineage, Tantivy `0.27` BM25 + `Candle 0.11` dense RRF | Recall@5 **`1.0`**, NDCG@5 **`1.0`**, stale leak **`0.0%`** (vs naive `100%`), `5.62 ms/query` | Recall@5 **`1.0`**, NDCG@5 `0.958`, stale hallucination **`50% -> 0%`**, `5.92 ms/query` |
| [`rie-agent-v07`](crates/rie-agent-v07) | `0.7.0` | Pure-Rust MCP `2025-03-26` server/client (stderr-isolated Stdio + Axum HTTP/SSE mux), `list_changed` hot-reload, `ToolPoisoningFirewall` | Pre-init `-32002`; hot-reload `3 -> 4`; **`4/4`** poison payloads quarantined; SSE fast lane **`0.82 ms`** vs `88.11 ms` | Poisoning stripped `100%`; canary hijack **`25% -> 0%`**; SSE fast lane **`0.33 ms`** |
| [`rie-agent-v08`](crates/rie-agent-v08) | `0.8.0` | RBAC capability firewall, `ReactiveSwarmBus` (`Semaphore` + `SegQueue` + cascading cancel), Rayon scan, RAII `WorktreePool` + `git merge-tree` | Coordinator tokens **`-93.29%`**; merged `main` `rustc --test` pass; conflict pre-caught; **`0`** orphan worktrees | **`4.85×`** wall speedup (`16.13 s -> 3.33 s`); coordinator tokens **`-99.57%`** (`36,187 -> 155`) |
| [`rie-agent-v09`](crates/rie-agent-v09) | `0.9.0` | Dual-engine `Candle 0.11` + `Burn 0.22.1 Flex` complexity router, Mondrian conformal `Jev` Pre-Tool guardrails, Silent Self-Repair | Router parity **`4.66e-10`** (`Burn 8.17 µs`); `Jev` parity **`2.98e-8`**; loopback silent self-repair pass | PyTorch parity `<= 2.38e-7`; `Burn 15.81 µs`; hijack **`75% -> 0%`**; repair **`0% -> 87.5%`** |
| [`rie-agent-v10`](crates/rie-agent-v10) | `1.0.0` | Async nested `tracing`, `tokio-metrics` Prometheus, `Trajectory JSONL` + BLAKE3 VCR, `Pass@k / Pass^k` MVUE, Axum multi-tenant SSE gateway | `40/40` solve (`100%`), `100%` guardrail block, VCR replay **`1.44 ms`** (`100%` match), `Last-Event-ID` & atomic drain OK | `40` trajectories **`87.5%`** solve (`100%` Rust/SQL/Red-team), `100%` security intact, VCR **`22.78 ms`** |

---

## Quick Start (100% Offline, Zero API Keys)

### 1. Format, Strict Zero-`unwrap()` Clippy & All 32 Unit Tests

```bash
git clone https://github.com/dioxuspress/rie-agent.git && cd rie-agent
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. Run the 10-Stage Offline End-to-End Verification & Benchmark Suite

Executes every compiled binary (`rie-agent-v01` through `rie-agent-v10`) including real child-process Stdio MCP servers (`--mcp-stdio-server`), loopback Axum/SSE servers (`.no_proxy()`), real `git worktree` + `git merge-tree` repos, Unix `-pgid` process groups, real `rustc --test` sandboxes, and 40-trajectory BLAKE3 VCR replay:

```bash
# Release benchmark + write reproducible ledger to benchmarks/offline_metrics.json (~5.4s runtime)
python3 scripts/run_offline_benchmarks.py --profile release --out benchmarks/offline_metrics.json

# Fast CI verification without modifying benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile debug --verify-only
```

### 3. Run Any Individual Progressive Crate (Offline or Against Live vLLM)

```bash
# Offline deterministic JSON report for any stage (v01..v10)
cargo run --release -p rie-agent-v07
cargo run --release -p rie-agent-v10

# Optional: run against a local OpenAI-compatible vLLM endpoint (uses .no_proxy() safely)
cargo run --release -p rie-agent-v01 -- --live-vllm http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B
cargo run --release -p rie-agent-v10 -- \
  --live-vllm \
  --small-url http://127.0.0.1:8001/v1 --small-model Qwen/Qwen3-0.6B \
  --flagship-url http://127.0.0.1:8000/v1 --flagship-model Qwen/Qwen3-4B \
  --trials 5 --metrics-out live_v10_metrics.json
```

---

## Core Engineering Guarantees

1. **No Panics in Production Runtime Paths**: Workspace `[workspace.lints.clippy]` denies `unwrap_used`, `expect_used`, and `undocumented_unsafe_blocks`, while `[workspace.lints.rust]` denies `unsafe_op_in_unsafe_fn`. Every failure mode (HTTP 429/503, corrupted checkpoint bytes, symlink escape, malformed tool JSON, timeout, merge conflict, tenant burst) is modeled as an explicit typed error or recovery state.
2. **Protocol & State-Machine Invariants Enforced by Types**:
   - `TurnUnit::AtomicToolTransaction` makes orphan `tool_call_id` compaction states unrepresentable.
   - `BTreeMap` canonicalization guarantees key-order-invariant JSON for RadixAttention KV prefix cache reuse and read-wave deduplication.
   - `write_file_atomic` (`create_new` -> `write_all` -> `sync_all` -> `rename` -> directory `sync_all`, with temp cleanup on error) guarantees crash-safe checkpoints on both FSM cancellation (`v05`) and Axum graceful shutdown drain (`v10`).
3. **Real OS-Level Isolation Instead of String Heuristics**:
   - `WorkspaceJail` resolves paths component-by-component with symlink hop limits rather than trusting `!path.contains("..")`.
   - `ProcessSandbox` scrubs host credentials by default and isolates children in Unix `process_group(0)` so timeouts send `SIGTERM -> SIGKILL` to `-pgid`, reaping daemonized grandchildren cleanly.
   - `WorktreePool` isolates concurrent subagent edits on real Git worktrees with RAII `Drop` pruning and lossless `git merge-tree --write-tree` pre-merge conflict detection.
4. **In-Process Microsecond Routing & Statistically Calibrated Guardrails**:
   - Complexity routing (`v09`) and 4-aspect × 5-level `Jev` safety scoring run in-process on `Candle 0.11` and `Burn 0.22.1 Flex` (`~8 µs` per batch, parity `<= 2.98e-8`), paired with Mondrian split-conformal dual thresholds (`Allow` / `Block` / `SuspendHitlApproval`) and deterministic `BLAKE3` VCR trajectory replay (`v10`).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
