# rie-agent

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-agent/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**零 Python、全仓零 `unwrap()`、可全离线确定性验证的纯 Rust 生产级自治 AI Agent 运行时**——从抗单字节 TCP 分片的零拷贝 SSE 网关（`v0.1.0`）一路演进至内嵌 `Candle 0.11 + Burn 0.22.1 Flex` 复杂度路由器、蒙德里安共形 `Jev` 反注入护栏、`BLAKE3 VCR` 轨迹评测与 `Axum` 多租户优雅排空网关（`v1.0.0`）。

`rie-agent` 在单个 Rust 2024 Cargo Workspace 中收口 **11 个 crate**（共享底座 `rie-agent-core` + 渐进式运行时 `rie-agent-v01` 至 `rie-agent-v10`）。全仓强制开启 `clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"`、`clippy::undocumented_unsafe_blocks = "deny"` 与 `rust::unsafe_op_in_unsafe_fn = "deny"`。全部 **32 项单元测试** 与 **10 阶段端到端 CLI 基准** 均无需任何外部 API Key 即可全离线跑通（Release 全跑仅 **`5.41 s`**），同时每一阶段均原生支持 `--live-vllm` 接入真实 GPU 推理服务实测。

- **配套十章 40 课实战专栏**：[《Rust 从零实现生产级 AI Agent 系统》](https://rustineverything.app/course/rust-agent)
- **工程案例全景剖析**：[rustineverything.app/case/rie-agent](https://rustineverything.app/case/rie-agent) · [rie-agent × rie-eval 智能体与评估护栏](https://rustineverything.app/case/rie-agent-eval)
- **姊妹纯 Rust AI 开源仓**：[`dioxuspress/rie-rl`](https://github.com/dioxuspress/rie-rl)（13 Crate Burn 强化学习引擎与 Rust × Python 工业桥接）

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-agent v1.0.0 纯 Rust 生产级自治 AI Agent 运行时架构图" src="docs/images/arch.light.svg">
</picture>

---

## Workspace 演进总表（11 Crates）与实测基准账本

每个运行时 crate 均采用 `lib + bin` 双形态设计。离线 Release 数据直接落盘于 [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json)；云端 GPU 真机数据实测于 **NVIDIA L4（24 GB）** + `vLLM 0.34.0`（`Qwen/Qwen3-4B`、`Qwen/Qwen3-0.6B`、`Qwen/Qwen3-Embedding-0.6B`）。

| Crate | 版本 | 核心子系统与工程不变量 | 离线 Release 实测（`benchmarks/offline_metrics.json`） | 云端 NVIDIA L4 vLLM 真机实测 |
| :--- | :---: | :--- | :--- | :--- |
| [`rie-agent-core`](crates/rie-agent-core) | `0.1.0` | `BTreeMap` 确定性 JSON 规范化、SHA-256、POSIX 原子落盘、`no_proxy()` 回环客户端、CLI 参数解析 | `5/5` 单测全绿；原子落盘零残留临时文件 | 全部 10 个运行时 crate 共享底座 |
| [`rie-agent-v01`](crates/rie-agent-v01) | `0.1.0` | 零二次扫描 `SseLineDecoder`、4B UTF-8 与 `<think>` 状态机、OpenAI/Anthropic/Clover dLLM 归一化、429 退避、RAII `BillingGuard` | SSE **`175.41 MiB/s`**；1 字节 TCP 切片 `0` 乱码/`0` 泄漏；取消断流精准捕获 `17` 词元 | TTFT `42.90 ms`；`2` 路并发工具解码；`0` `<think>` 泄漏；断流捕获 `9` 词元 |
| [`rie-agent-v02`](crates/rie-agent-v02) | `0.2.0` | `AtomicToolTransaction` 防孤儿 ADT、四段 `PrefixStableBuilder`、UTF-8 边界安全头尾折叠、`WatermarkCompactor` | 朴素切片崩盘率 `50.0%`（`36/72`）→ **`0`** 孤儿；前缀 KV 命中 **`99.46%`** vs `0.0%` | 轮均延迟提速 **`2.10×`**（`3,063 ms -> 1,462 ms`） |
| [`rie-agent-v03`](crates/rie-agent-v03) | `0.3.0` | 编译期 `schemars` 严格 Schema（`additionalProperties: false` + `$ref` 内联）、`ToolContractError` 自愈、`RwBarrierScheduler` | 读写栅栏并发提速 **`3.02×`**（`240.2 ms -> 79.5 ms`）；重复读去重；拦截 `DROP TABLE` | 结构化诊断自愈率 `0.0% -> 75.0%`（`6/8`） |
| [`rie-agent-v04`](crates/rie-agent-v04) | `0.4.0` | 逐分量 `WorkspaceJail`、12 位 SHA-256 CAS 原子编辑、`syn` AST 搜索、环境变量清零与 Unix `-pgid` 整树回收 | **`5/5`** 软链接逃逸阻断；**`0`** 密钥泄漏；`-pgid` 回收 `153.69 ms`；输出炸弹 `37.74 ms` 熔断 | 4 轮自治修复通过沙箱 `rustc --test`；实时阻断软链接越权外带 |
| [`rie-agent-v05`](crates/rie-agent-v05) | `0.5.0` | 显式 `AgentFsm`、SHA-256 防篡改检查点、$O(1)$ `PathologyDetector`（`Ping-Pong`/盲目重试）、503 切流池 | 拒收 `3` 类非法跃迁；取消续跑 **`0`** 孤儿/`0` 重复步；打破振荡死循环；503 切流成功 | 4 轮自治修通双 Bug；病态陷阱脱困 **`75% -> 100%`**（`8/8`） |
| [`rie-agent-v06`](crates/rie-agent-v06) | `0.6.0` | `CodeCjkTokenizer`、SQLite WAL 情景日志 + `superseded_by` 版本链、Tantivy `0.27` BM25 + `Candle 0.11` 稠密 RRF | Recall@5 **`1.0`**、NDCG@5 **`1.0`**、过时冲突泄漏 **`0.0%`**（朴素基线 `100%`）、`5.62 ms/次` | Recall@5 **`1.0`**、NDCG@5 `0.958`、过时幻觉 **`50% -> 0%`**、`5.92 ms/次` |
| [`rie-agent-v07`](crates/rie-agent-v07) | `0.7.0` | 纯 Rust MCP `2025-03-26` 双传输层（`stderr` 隔离 Stdio + Axum HTTP/SSE 多路复用）、`list_changed` 热重载、`ToolPoisoningFirewall` | 未握手拦截 `-32002`；热重载 `3 -> 4`；**`4/4`** 投毒工具隔离；SSE 快车道 **`0.82 ms`** vs `88.11 ms` | 投毒剥离 `100%`；金丝雀劫持 **`25% -> 0%`**；SSE 快车道 **`0.33 ms`** |
| [`rie-agent-v08`](crates/rie-agent-v08) | `0.8.0` | RBAC 能力防火墙、`ReactiveSwarmBus`（`Semaphore` + `SegQueue` + 级联取消）、Rayon 扫描、RAII `WorktreePool` + `git merge-tree` | 主协调器词元立省 **`93.29%`**；合入主干 `rustc --test` 全过；冲突无损预检；**`0`** 孤儿 worktree | 端到端提速 **`4.85×`**（`16.13 s -> 3.33 s`）；协调器词元直降 **`99.57%`**（`36,187 -> 155`） |
| [`rie-agent-v09`](crates/rie-agent-v09) | `0.9.0` | `Candle 0.11` + `Burn 0.22.1 Flex` 双核微秒复杂度路由、蒙德里安共形 `Jev` Pre-Tool 护栏、Pre-Response 静默自愈 | 路由双核误差 **`4.66e-10`**（`Burn 8.17 µs`）；`Jev` 误差 **`2.98e-8`**；回环静默自愈通过 | PyTorch 对账 `<= 2.38e-7`；`Burn 15.81 µs`；劫持 **`75% -> 0%`**；自愈 **`0% -> 87.5%`** |
| [`rie-agent-v10`](crates/rie-agent-v10) | `1.0.0` | 异步嵌套 `tracing`、`tokio-metrics` Prometheus、`Trajectory JSONL` + BLAKE3 VCR、`Pass@k / Pass^k` MVUE、Axum 多租户网关 | `40/40` 轨迹 `100%` 求解、`100%` 护栏拦截、VCR 重放 **`1.44 ms`**（`100%` 一致）、`Last-Event-ID` 与原子排空通过 | `40` 轨迹总解决率 **`87.5%`**（Rust/SQL/红队均 `100%`）、安全不变量 `100%`、VCR **`22.78 ms`** |

---

## 快速上手（100% 离线，零外部 API Key）

### 1. 全仓格式检查、零 `unwrap()` Clippy 与全部 32 项单元测试

```bash
git clone https://github.com/dioxuspress/rie-agent.git && cd rie-agent
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. 运行 10 阶段端到端离线验收与基准套件

自动编译并依次执行 `rie-agent-v01` 至 `rie-agent-v10` 全部 10 个二进制（覆盖真实子进程 Stdio MCP、`.no_proxy()` 回环 Axum/SSE 服务、真实 `git worktree` + `git merge-tree`、Unix `-pgid` 进程组回收、真实 `rustc --test` 沙箱与 40 轨迹 BLAKE3 VCR 重放）：

```bash
# Release 模式压测并更新可复现账本 benchmarks/offline_metrics.json（总挂钟约 5.4 s）
python3 scripts/run_offline_benchmarks.py --profile release --out benchmarks/offline_metrics.json

# CI 快速校验模式（不修改 benchmarks/offline_metrics.json）
python3 scripts/run_offline_benchmarks.py --profile debug --verify-only
```

### 3. 单独运行任意演进阶段（支持离线或直连本地 vLLM）

```bash
# 离线输出确定性 JSON 验收报告（任意 v01..v10）
cargo run --release -p rie-agent-v07
cargo run --release -p rie-agent-v10

# 可选：直连本地 OpenAI 兼容 vLLM 端点（默认启用 .no_proxy() 避开宿主机代理劫持）
cargo run --release -p rie-agent-v01 -- --live-vllm http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B
cargo run --release -p rie-agent-v10 -- \
  --live-vllm \
  --small-url http://127.0.0.1:8001/v1 --small-model Qwen/Qwen3-0.6B \
  --flagship-url http://127.0.0.1:8000/v1 --flagship-model Qwen/Qwen3-4B \
  --trials 5 --metrics-out live_v10_metrics.json
```

---

## 核心工程底线

1. **生产零 `panic` 契约**：Workspace 级开启 `clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"`、`clippy::undocumented_unsafe_blocks = "deny"` 与 `rust::unsafe_op_in_unsafe_fn = "deny"`；所有边界故障（429/503、检查点字节篡改、软链接逃逸、畸形工具参数、超时挂死、分支冲突、租户限流）均为显式强类型状态。
2. **用类型系统消除协议与状态机非法状态**：
   - `TurnUnit::AtomicToolTransaction` 从类型期杜绝压缩切分孤儿 `tool_call_id`；
   - `BTreeMap` 递归键排序保证跨进程 JSON 字节级一致，同时守护服务端 `RadixAttention` KV 前缀缓存与只读波次去重；
   - `write_file_atomic`（`create_new` → `write_all` → `sync_all` → `rename` → 父目录 `sync_all` + 异常自动清理临时文件）保障 `v05` FSM 断点与 `v10` Axum 优雅排空检查点断电不损。
3. **OS 级真隔离而非字符串黑名单**：
   - `WorkspaceJail` 逐分量 `canonicalize` 并设软链接跳数上限，彻底取代脆弱的 `!path.contains("..")`；
   - `ProcessSandbox` 默认清空宿主机环境变量并设 `process_group(0)`，超时向 `-pgid` 发送 `SIGTERM -> SIGKILL` 整树剿灭孙进程；
   - `WorktreePool` 以真实 Git worktree 隔离并发子智能体，依托 RAII `Drop` 自动清理并经 `git merge-tree --write-tree` 内存无损预检冲突。
4. **进程内微秒级路由与统计可证护栏**：
   - 复杂度路由（`v09`）与 4 维 5 档 `Jev` 安全核直接编译进 Rust 进程（`Candle 0.11` / `Burn 0.22.1 Flex`，批耗约 `8 µs`，双核误差 `<= 2.98e-8`），配合蒙德里安分裂共形双阈值（放行 / 拦截 / 灰区转人工 HITL）与 `BLAKE3 VCR` 零网络确定性重放（`v10`）。

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源。
