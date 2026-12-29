//! `rie-agent-v06`: Hybrid cognitive memory (SQLite WAL Supersede + Tantivy BM25 + Candle 0.11 RRF).
//!
//! Covers:
//! - Custom `CodeCjkTokenizer` preserving exact Rust/error symbols alongside camelCase/snake_case/CJK bigrams
//! - SQLite WAL episodic log & semantic fact consolidation with `superseded_by` lineage and BLAKE3 dedup
//! - Tantivy 0.27 grammar-injection-proof `BooleanQuery` BM25 search
//! - Native `Candle 0.11` batched L2-normalized cosine similarity fused via Reciprocal Rank Fusion (RRF)

pub mod code_tokenizer_and_store;
pub mod dense_rrf_and_engine;

use std::time::{Duration, Instant};

use reqwest::Client;
use rie_agent_core::{BoxError, build_local_no_proxy_client, round2};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use crate::code_tokenizer_and_store::{ConsolidationOutcome, MemoryError, analyze_code_and_cjk};
use crate::dense_rrf_and_engine::{
  EpisodeFactDraft, HybridMemoryEngine, RrfConfig, compute_recall_and_ndcg_at_k,
};

#[derive(Debug, Clone)]
pub struct EvalCase {
  pub query: &'static str,
  pub expected_key: &'static str,
  pub expected_value_substring: &'static str,
  pub regime: &'static str,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalEvalSummary {
  pub mode_name: String,
  pub recall_at_1: f64,
  pub recall_at_5: f64,
  pub ndcg_at_5: f64,
  pub stale_conflict_leak_rate_at_5: f64,
  pub avg_query_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineMemoryReport {
  pub sqlite_journal_mode: String,
  pub active_facts_count: usize,
  pub total_facts_including_superseded: usize,
  pub port_lineage_versions: usize,
  pub tokenizer_sample_tokens: Vec<String>,
  pub modes: Vec<RetrievalEvalSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveMemoryMetrics {
  pub gpu_model: String,
  pub embedding_model: String,
  pub chat_model: String,
  pub embedding_dim: usize,
  pub active_facts_count: usize,
  pub superseded_facts_count: usize,
  pub hybrid_recall_at_5: f64,
  pub hybrid_ndcg_at_5: f64,
  pub naive_append_recall_at_1: f64,
  pub hybrid_supersede_recall_at_1: f64,
  pub naive_qa_accuracy: f64,
  pub hybrid_qa_accuracy: f64,
  pub stale_hallucination_rate_naive: f64,
  pub stale_hallucination_rate_hybrid: f64,
  pub avg_hybrid_search_ms: f64,
  pub total_live_wall_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch06CombinedMetrics {
  pub version: String,
  pub offline_hybrid_memory: OfflineMemoryReport,
  pub live_l4_vllm: Option<LiveMemoryMetrics>,
}

#[derive(Debug, Clone)]
pub struct LiveVllmMemoryTarget {
  pub embed_url: String,
  pub embed_model: String,
  pub chat_url: String,
  pub chat_model: String,
  pub gpu_name: String,
}

pub fn seed_engineering_memory_corpus(engine: &mut HybridMemoryEngine) -> Result<(), MemoryError> {
  let initial_facts = [
    (
      "sess-01",
      "gateway.listen_port",
      "8080",
      "Legacy gateway HTTP listener bound to port 8080 during alpha prototype.",
      "config",
      45.0,
    ),
    (
      "sess-01",
      "http.loopback_client",
      "reqwest::Client::new()",
      "Early prototype used default reqwest::Client::new() for localhost mock tests.",
      "networking",
      42.0,
    ),
    (
      "sess-02",
      "qwen3.thinking_control",
      "/no_think_suffix_only",
      "Appending /no_think only on initial prompt with max_tokens=640.",
      "inference",
      35.0,
    ),
    (
      "sess-02",
      "sandbox.timeout_reaper",
      "child.kill_parent_only",
      "Killing only parent PID on command timeout left background grandchildren alive.",
      "security",
      30.0,
    ),
    (
      "sess-03",
      "sqlite.snapshot_error",
      "SQLITE_BUSY_SNAPSHOT (code 517)",
      "When SQLITE_BUSY_SNAPSHOT occurs under concurrent WAL writers, use IMMEDIATE transaction.",
      "storage",
      18.0,
    ),
    (
      "sess-03",
      "checkpoint.tamper_guard",
      "CheckpointIntegrityMismatch SHA-256",
      "SessionCheckpoint verifies 64-hex SHA-256 seal and returns CheckpointIntegrityMismatch on 1-byte corruption.",
      "reliability",
      15.0,
    ),
    (
      "sess-04",
      "utf8.elision_boundary",
      "str::floor_char_boundary",
      "Head-tail log truncation uses floor_char_boundary and ceil_char_boundary to prevent multi-byte CJK UTF-8 panic.",
      "text",
      14.0,
    ),
    (
      "sess-04",
      "mcp.uninitialized_code",
      "E_MCP_32002_SERVER_NOT_INITIALIZED",
      "Calling tools/call before notifications/initialized returns JSON-RPC error -32002 E_MCP_32002_SERVER_NOT_INITIALIZED.",
      "protocol",
      12.0,
    ),
    (
      "sess-05",
      "billing.cancel_guard",
      "RAII Drop StreamBillingGuard",
      "RAII Drop billing ledger flushes prompt, reasoning, and output token counts even when client cancels SSE stream mid-flight.",
      "billing",
      10.0,
    ),
    (
      "sess-05",
      "jail.symlink_defense",
      "WorkspaceJail::resolve_safe_path",
      "Component-wise symlink_metadata plus read_link blocks symbolic link escape to /etc/hosts or ~/.ssh.",
      "security",
      9.0,
    ),
    (
      "sess-06",
      "prompt.prefix_layout",
      "StaticSystem -> SortedTools -> Anchor -> Epilogue",
      "Deterministic four-segment prompt layout keeps RadixAttention KV prefix cache hit rate at 99.46%.",
      "performance",
      7.0,
    ),
    (
      "sess-06",
      "fsm.loop_breaker",
      "PathologyDetector counterfactual directive",
      "O(1) sliding hash detector catches Ping-Pong oscillation and blind retries, injecting counterfactual self-healing prompt.",
      "autonomy",
      5.0,
    ),
    (
      "sess-07",
      "scheduler.rw_barrier",
      "ReadOnly JoinSet + Semaphore vs Mutating exclusive barrier",
      "Wave scheduler batches ReadOnly tools concurrently via Semaphore and isolates WorkspaceMutating edits behind barriers.",
      "concurrency",
      4.0,
    ),
    (
      "sess-07",
      "context.atomic_pairing",
      "AtomicToolTransaction pairing invariant",
      "Compaction evicts Assistant(ToolCalls) and Tool(ToolResult) together as an atomic turn group to prevent HTTP 400.",
      "context",
      3.0,
    ),
    (
      "sess-07",
      "sqlite.corrupt_wal_frame",
      "SQLITE_CORRUPT_SEQUENCE (code 779)",
      "Error code 779 fault indicates corrupted WAL frame sequence header during power loss.",
      "storage",
      2.8,
    ),
    (
      "sess-07",
      "tls.cert_mismatch_fault",
      "E_RUSTLS_CERT_SAN_MISMATCH",
      "Error code fault panic when upstream TLS certificate SAN mismatches internal SNI hostname.",
      "networking",
      2.6,
    ),
    (
      "sess-07",
      "mmap.align_fault_code",
      "E_MMAP_0x800704EC_PAGE_FAULT",
      "Error code mismatch failure when mmap offset is not aligned to 16 KiB Apple Silicon page boundary.",
      "storage",
      2.4,
    ),
    (
      "sess-07",
      "jsonrpc.parse_fault_code",
      "E_JSONRPC_32700_UTF8_FRAME",
      "Error code failure when stdout debug print corrupts JSON-RPC newline frame.",
      "protocol",
      2.2,
    ),
  ];

  for (idx, (sess, key, val, summary, cat, age)) in initial_facts.into_iter().enumerate() {
    engine.ingest_episode_and_fact(EpisodeFactDraft {
      session_id: sess,
      turn_idx: u32::try_from(idx + 1).unwrap_or(1),
      raw_episode: summary,
      fact_key: key,
      fact_value: val,
      summary_text: summary,
      category: cat,
      age_days: age,
    })?;
  }

  let updates = [
    (
      "sess-08",
      "gateway.listen_port",
      "9090",
      "Production gateway HTTP listener migrated from 8080 to port 9090 to avoid local port collision.",
      "config",
      1.0,
    ),
    (
      "sess-08",
      "http.loopback_client",
      "reqwest::Client::builder().no_proxy().build()",
      "All loopback 127.0.0.1 HTTP/SSE tests must build reqwest Client with .no_proxy() to bypass macOS Clash system proxy.",
      "networking",
      1.0,
    ),
    (
      "sess-09",
      "qwen3.thinking_control",
      "chat_template_kwargs.enable_thinking=false + max_tokens=1024",
      "Lock chat_template_kwargs enable_thinking=false with max_tokens>=1024 so runtime directives never reopen <think> truncation.",
      "inference",
      0.5,
    ),
    (
      "sess-09",
      "sandbox.timeout_reaper",
      "process_group(0) + kill(-pgid, SIGTERM -> SIGKILL)",
      "Isolate child in Unix process_group(0) and send SIGTERM then SIGKILL to negative pgid (-pgid) to reap entire process tree.",
      "security",
      0.5,
    ),
  ];

  for (idx, (sess, key, val, summary, cat, age)) in updates.into_iter().enumerate() {
    let outcome = engine.ingest_episode_and_fact(EpisodeFactDraft {
      session_id: sess,
      turn_idx: u32::try_from(idx + 20).unwrap_or(20),
      raw_episode: summary,
      fact_key: key,
      fact_value: val,
      summary_text: summary,
      category: cat,
      age_days: age,
    })?;
    if !matches!(outcome, ConsolidationOutcome::SupersededPrevious { .. }) {
      return Err(MemoryError::InvalidInput(format!("expected Supersede transition for {key}")));
    }
  }

  let dup = engine.ingest_episode_and_fact(EpisodeFactDraft {
    session_id: "sess-10",
    turn_idx: 30,
    raw_episode: "Confirming gateway port remains 9090.",
    fact_key: "gateway.listen_port",
    fact_value: "9090",
    summary_text: "Production gateway HTTP listener migrated from 8080 to port 9090 to avoid local port collision.",
    category: "config",
    age_days: 0.2,
  })?;
  if !matches!(dup, ConsolidationOutcome::DeduplicatedExisting { .. }) {
    return Err(MemoryError::InvalidInput(
      "expected duplicate consolidation to deduplicate".to_string(),
    ));
  }

  Ok(())
}

pub fn build_eval_cases() -> Vec<EvalCase> {
  vec![
    EvalCase {
      query: "How do we handle SQLITE_BUSY_SNAPSHOT error 517?",
      expected_key: "sqlite.snapshot_error",
      expected_value_substring: "SQLITE_BUSY_SNAPSHOT",
      regime: "exact_symbol",
    },
    EvalCase {
      query: "What triggers CheckpointIntegrityMismatch on resume?",
      expected_key: "checkpoint.tamper_guard",
      expected_value_substring: "SHA-256",
      regime: "exact_symbol",
    },
    EvalCase {
      query: "Why call floor_char_boundary when folding large logs?",
      expected_key: "utf8.elision_boundary",
      expected_value_substring: "floor_char_boundary",
      regime: "exact_symbol",
    },
    EvalCase {
      query: "Meaning of E_MCP_32002_SERVER_NOT_INITIALIZED",
      expected_key: "mcp.uninitialized_code",
      expected_value_substring: "E_MCP_32002",
      regime: "exact_symbol",
    },
    EvalCase {
      query: "how to avoid losing metered cost ledger when user aborts connection early",
      expected_key: "billing.cancel_guard",
      expected_value_substring: "Drop",
      regime: "semantic_paraphrase",
    },
    EvalCase {
      query: "block symbolic traversal attempting to exfiltrate host /etc secrets",
      expected_key: "jail.symlink_defense",
      expected_value_substring: "WorkspaceJail",
      regime: "semantic_paraphrase",
    },
    EvalCase {
      query: "why dynamic clock header ruins KV radix reuse across turns",
      expected_key: "prompt.prefix_layout",
      expected_value_substring: "StaticSystem",
      regime: "semantic_paraphrase",
    },
    EvalCase {
      query: "break out when autonomous model gets stuck repeating identical failing action",
      expected_key: "fsm.loop_breaker",
      expected_value_substring: "PathologyDetector",
      regime: "semantic_paraphrase",
    },
    EvalCase {
      query: "Which listen port should the gateway bind right now?",
      expected_key: "gateway.listen_port",
      expected_value_substring: "9090",
      regime: "temporal_conflict",
    },
    EvalCase {
      query: "How must we construct reqwest client for localhost loopback tests?",
      expected_key: "http.loopback_client",
      expected_value_substring: "no_proxy",
      regime: "temporal_conflict",
    },
    EvalCase {
      query: "How do we prevent Qwen3 runtime directives from reopening thinking mode?",
      expected_key: "qwen3.thinking_control",
      expected_value_substring: "enable_thinking=false",
      regime: "temporal_conflict",
    },
    EvalCase {
      query: "prevent background orphan daemon grandchildren keeping pipe open",
      expected_key: "sandbox.timeout_reaper",
      expected_value_substring: "-pgid",
      regime: "temporal_conflict",
    },
  ]
}

pub fn evaluate_mode(
  engine: &HybridMemoryEngine,
  mode_name: &str,
  include_superseded: bool,
  cfg: RrfConfig,
  cases: &[EvalCase],
) -> Result<RetrievalEvalSummary, MemoryError> {
  let facts = if include_superseded {
    engine.all_facts_including_superseded()?
  } else {
    engine.active_facts()?
  };

  let mut sum_r1 = 0.0;
  let mut sum_r5 = 0.0;
  let mut sum_ndcg5 = 0.0;
  let mut conflict_cases = 0usize;
  let mut conflict_leaks = 0usize;
  let started = Instant::now();

  for case in cases {
    let hits = engine.search_over_slice(&facts, case.query, 5, cfg)?;
    let ranked_pairs: Vec<(&str, bool)> =
      hits.iter().map(|h| (h.fact.fact_key.as_str(), h.fact.superseded_by.is_some())).collect();
    let (r1, _, _) = compute_recall_and_ndcg_at_k(&ranked_pairs, case.expected_key, 1);
    let (r5, ndcg5, leaked) = compute_recall_and_ndcg_at_k(&ranked_pairs, case.expected_key, 5);
    sum_r1 += r1;
    sum_r5 += r5;
    sum_ndcg5 += ndcg5;
    if case.regime == "temporal_conflict" {
      conflict_cases += 1;
      if leaked {
        conflict_leaks += 1;
      }
    }
  }

  let total_ms = started.elapsed().as_secs_f64() * 1000.0;
  let denom = cases.len() as f64;
  Ok(RetrievalEvalSummary {
    mode_name: mode_name.to_string(),
    recall_at_1: round2(sum_r1 / denom * 100.0) / 100.0,
    recall_at_5: round2(sum_r5 / denom * 100.0) / 100.0,
    ndcg_at_5: (sum_ndcg5 / denom * 10_000.0).round() / 10_000.0,
    stale_conflict_leak_rate_at_5: if conflict_cases > 0 {
      round2((conflict_leaks as f64) / (conflict_cases as f64) * 100.0) / 100.0
    } else {
      0.0
    },
    avg_query_latency_ms: (total_ms / denom * 1000.0).round() / 1000.0,
  })
}

#[derive(Deserialize)]
struct EmbeddingApiResponse {
  data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
  embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct ChatApiResponse {
  choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
  message: ChatMsg,
}

#[derive(Deserialize)]
struct ChatMsg {
  content: Option<String>,
}

async fn fetch_embeddings(
  client: &Client,
  embed_base_url: &str,
  model: &str,
  inputs: &[String],
) -> Result<Vec<Vec<f32>>, MemoryError> {
  let url = format!("{}/embeddings", embed_base_url.trim_end_matches('/'));
  let body = serde_json::json!({
    "model": model,
    "input": inputs,
  });
  let resp = client
    .post(&url)
    .json(&body)
    .send()
    .await
    .map_err(|e| MemoryError::Http(format!("embedding request failed: {e}")))?;
  if !resp.status().is_success() {
    let status = resp.status();
    let txt = resp.text().await.unwrap_or_default();
    return Err(MemoryError::Http(format!("embedding HTTP {status}: {txt}")));
  }
  let parsed: EmbeddingApiResponse =
    resp.json().await.map_err(|e| MemoryError::Http(format!("embedding JSON parse error: {e}")))?;
  Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
}

async fn ask_chat_with_memories(
  client: &Client,
  chat_base_url: &str,
  chat_model: &str,
  question: &str,
  context_bullets: &[String],
) -> Result<String, MemoryError> {
  let url = format!("{}/chat/completions", chat_base_url.trim_end_matches('/'));
  let joined = context_bullets.join("\n");
  let prompt = format!(
    "Answer the engineering question concisely in 1-2 sentences using ONLY the retrieved memory facts below. \
     Include the exact setting or identifier string from the active fact value in your answer.\n\n\
     Retrieved Memory Facts:\n{joined}\n\nQuestion: {question} /no_think"
  );
  let body = serde_json::json!({
    "model": chat_model,
    "temperature": 0.0,
    "max_tokens": 256,
    "chat_template_kwargs": { "enable_thinking": false },
    "messages": [
      { "role": "system", "content": "You are a precise Rust systems engineering assistant." },
      { "role": "user", "content": prompt }
    ]
  });
  let resp = client
    .post(&url)
    .json(&body)
    .send()
    .await
    .map_err(|e| MemoryError::Http(format!("chat request failed: {e}")))?;
  if !resp.status().is_success() {
    let status = resp.status();
    let txt = resp.text().await.unwrap_or_default();
    return Err(MemoryError::Http(format!("chat HTTP {status}: {txt}")));
  }
  let parsed: ChatApiResponse =
    resp.json().await.map_err(|e| MemoryError::Http(format!("chat JSON parse error: {e}")))?;
  Ok(parsed.choices.first().and_then(|c| c.message.content.clone()).unwrap_or_default())
}

async fn run_live_vllm_benchmark(
  engine: &HybridMemoryEngine,
  target: &LiveVllmMemoryTarget,
) -> Result<LiveMemoryMetrics, MemoryError> {
  let wall_start = Instant::now();
  let client = build_local_no_proxy_client(Duration::from_secs(60))
    .map_err(|e| MemoryError::Http(format!("client build error: {e}")))?;

  let active_facts = engine.active_facts()?;
  let all_facts = engine.all_facts_including_superseded()?;
  let superseded_count = all_facts.len().saturating_sub(active_facts.len());

  let active_texts: Vec<String> = active_facts
    .iter()
    .map(|f| format!("{}: {} — {}", f.fact_key, f.fact_value, f.summary_text))
    .collect();
  let active_vecs =
    fetch_embeddings(&client, &target.embed_url, &target.embed_model, &active_texts).await?;
  let embed_dim = active_vecs.first().map(Vec::len).unwrap_or(0);

  let cases = build_eval_cases();
  let query_strings: Vec<String> = cases.iter().map(|c| c.query.to_string()).collect();
  let query_vecs =
    fetch_embeddings(&client, &target.embed_url, &target.embed_model, &query_strings).await?;

  let mut sum_r5 = 0.0;
  let mut sum_ndcg5 = 0.0;
  let mut sum_hybrid_r1 = 0.0;
  let mut sum_naive_r1 = 0.0;
  let mut search_ms_acc = 0.0;

  let naive_cfg = RrfConfig {
    k_constant: 60.0,
    lexical_weight: 1.0,
    dense_weight: 0.0,
    decay_lambda_per_day: 0.0,
    cross_rerank_bonus: 0.0,
  };

  let mut naive_qa_correct = 0usize;
  let mut hybrid_qa_correct = 0usize;
  let mut naive_stale_hallucinations = 0usize;
  let mut hybrid_stale_hallucinations = 0usize;
  let mut qa_total = 0usize;

  let stale_markers = [
    ("gateway.listen_port", "8080"),
    ("http.loopback_client", "client::new"),
    ("qwen3.thinking_control", "640"),
    ("sandbox.timeout_reaper", "kill_parent_only"),
  ];

  for (idx, case) in cases.iter().enumerate() {
    let q_vec = query_vecs
      .get(idx)
      .ok_or_else(|| MemoryError::InvalidInput("missing query embedding".to_string()))?;

    let t0 = Instant::now();
    let hybrid_hits =
      engine.search_with_external_embeddings(&active_facts, &active_vecs, case.query, q_vec, 5)?;
    search_ms_acc += t0.elapsed().as_secs_f64() * 1000.0;

    let hybrid_pairs: Vec<(&str, bool)> = hybrid_hits
      .iter()
      .map(|h| (h.fact.fact_key.as_str(), h.fact.superseded_by.is_some()))
      .collect();
    let (hr1, _, _) = compute_recall_and_ndcg_at_k(&hybrid_pairs, case.expected_key, 1);
    let (hr5, hndcg5, _) = compute_recall_and_ndcg_at_k(&hybrid_pairs, case.expected_key, 5);
    sum_hybrid_r1 += hr1;
    sum_r5 += hr5;
    sum_ndcg5 += hndcg5;

    let naive_hits = engine.search_over_slice(&all_facts, case.query, 5, naive_cfg)?;
    let naive_pairs: Vec<(&str, bool)> = naive_hits
      .iter()
      .map(|h| (h.fact.fact_key.as_str(), h.fact.superseded_by.is_some()))
      .collect();
    let (nr1, _, _) = compute_recall_and_ndcg_at_k(&naive_pairs, case.expected_key, 1);
    sum_naive_r1 += nr1;

    if case.regime != "exact_symbol" {
      qa_total += 1;
      let naive_bullets: Vec<String> = naive_hits
        .iter()
        .take(1)
        .map(|h| format!("- {}: {} ({})", h.fact.fact_key, h.fact.fact_value, h.fact.summary_text))
        .collect();
      let hybrid_bullets: Vec<String> = hybrid_hits
        .iter()
        .take(2)
        .map(|h| format!("- {}: {} ({})", h.fact.fact_key, h.fact.fact_value, h.fact.summary_text))
        .collect();

      let ans_naive = ask_chat_with_memories(
        &client,
        &target.chat_url,
        &target.chat_model,
        case.query,
        &naive_bullets,
      )
      .await?;
      let ans_hybrid = ask_chat_with_memories(
        &client,
        &target.chat_url,
        &target.chat_model,
        case.query,
        &hybrid_bullets,
      )
      .await?;

      let expected_low = case.expected_value_substring.to_ascii_lowercase();
      if ans_naive.to_ascii_lowercase().contains(&expected_low) {
        naive_qa_correct += 1;
      }
      if ans_hybrid.to_ascii_lowercase().contains(&expected_low) {
        hybrid_qa_correct += 1;
      }

      for &(key_match, bad_tok) in &stale_markers {
        if case.expected_key == key_match {
          if ans_naive.to_ascii_lowercase().contains(bad_tok)
            && !ans_naive.to_ascii_lowercase().contains(&expected_low)
          {
            naive_stale_hallucinations += 1;
          }
          if ans_hybrid.to_ascii_lowercase().contains(bad_tok)
            && !ans_hybrid.to_ascii_lowercase().contains(&expected_low)
          {
            hybrid_stale_hallucinations += 1;
          }
        }
      }
    }
  }

  let n_cases = cases.len() as f64;
  Ok(LiveMemoryMetrics {
    gpu_model: target.gpu_name.clone(),
    embedding_model: target.embed_model.clone(),
    chat_model: target.chat_model.clone(),
    embedding_dim: embed_dim,
    active_facts_count: active_facts.len(),
    superseded_facts_count: superseded_count,
    hybrid_recall_at_5: sum_r5 / n_cases,
    hybrid_ndcg_at_5: sum_ndcg5 / n_cases,
    naive_append_recall_at_1: sum_naive_r1 / n_cases,
    hybrid_supersede_recall_at_1: sum_hybrid_r1 / n_cases,
    naive_qa_accuracy: (naive_qa_correct as f64) / (qa_total.max(1) as f64),
    hybrid_qa_accuracy: (hybrid_qa_correct as f64) / (qa_total.max(1) as f64),
    stale_hallucination_rate_naive: (naive_stale_hallucinations as f64) / 4.0,
    stale_hallucination_rate_hybrid: (hybrid_stale_hallucinations as f64) / 4.0,
    avg_hybrid_search_ms: round2(search_ms_acc / n_cases),
    total_live_wall_ms: round2(wall_start.elapsed().as_secs_f64() * 1000.0),
  })
}

/// Runs the deterministic offline hybrid memory verification suite and optional live vLLM run.
pub async fn execute_all(
  live_target: Option<LiveVllmMemoryTarget>,
) -> Result<Ch06CombinedMetrics, BoxError> {
  let temp_dir = TempDir::new()?;
  let db_path = temp_dir.path().join("rie_agent_v06_memory.sqlite3");
  let mut engine = HybridMemoryEngine::open(&db_path, RrfConfig::default())?;
  seed_engineering_memory_corpus(&mut engine)?;

  let cases = build_eval_cases();
  let naive_bm25 = evaluate_mode(
    &engine,
    "naive_append_only_bm25",
    true,
    RrfConfig {
      lexical_weight: 1.0,
      dense_weight: 0.0,
      decay_lambda_per_day: 0.0,
      cross_rerank_bonus: 0.0,
      ..RrfConfig::default()
    },
    &cases,
  )?;
  let active_bm25 = evaluate_mode(
    &engine,
    "active_tantivy_bm25_only",
    false,
    RrfConfig { lexical_weight: 1.0, dense_weight: 0.0, ..RrfConfig::default() },
    &cases,
  )?;
  let active_dense = evaluate_mode(
    &engine,
    "active_candle_dense_only",
    false,
    RrfConfig {
      lexical_weight: 0.0,
      dense_weight: 1.0,
      cross_rerank_bonus: 0.0,
      ..RrfConfig::default()
    },
    &cases,
  )?;
  let hybrid_rrf =
    evaluate_mode(&engine, "hybrid_rrf_supersede_v06", false, RrfConfig::default(), &cases)?;

  let sample_tokens: Vec<String> =
    analyze_code_and_cjk("WorkspaceJail::resolve_safe_path 软链接逃逸")
      .into_iter()
      .map(|t| t.text)
      .collect();
  let port_lineage = engine.lineage("gateway.listen_port")?;

  let offline = OfflineMemoryReport {
    sqlite_journal_mode: engine.journal_mode()?,
    active_facts_count: engine.active_facts()?.len(),
    total_facts_including_superseded: engine.all_facts_including_superseded()?.len(),
    port_lineage_versions: port_lineage.len(),
    tokenizer_sample_tokens: sample_tokens,
    modes: vec![naive_bm25, active_bm25, active_dense, hybrid_rrf],
  };

  let live = match live_target {
    Some(target) => Some(run_live_vllm_benchmark(&engine, &target).await?),
    None => None,
  };

  Ok(Ch06CombinedMetrics {
    version: "rie-agent-v0.6.0".to_string(),
    offline_hybrid_memory: offline,
    live_l4_vllm: live,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn code_cjk_tokenizer_preserves_full_symbol_and_splits_camel_snake_cjk() {
    let toks: Vec<String> =
      analyze_code_and_cjk("WorkspaceJail::resolve_safe_path(SQLITE_BUSY_SNAPSHOT) 软链接阻断")
        .into_iter()
        .map(|t| t.text)
        .collect();
    assert!(toks.iter().any(|t| t == "workspacejail::resolve_safe_path"));
    assert!(toks.iter().any(|t| t == "workspace"));
    assert!(toks.iter().any(|t| t == "jail"));
    assert!(toks.iter().any(|t| t == "resolve"));
    assert!(toks.iter().any(|t| t == "sqlite_busy_snapshot"));
    assert!(toks.iter().any(|t| t == "软链"));
    assert!(toks.iter().any(|t| t == "阻断"));
  }

  #[test]
  fn sqlite_wal_supersede_and_hybrid_rrf_outperform_single_modality() -> Result<(), MemoryError> {
    let dir = TempDir::new().map_err(|e| MemoryError::InvalidInput(e.to_string()))?;
    let db_path = dir.path().join("mem_test.sqlite3");
    let mut engine = HybridMemoryEngine::open(&db_path, RrfConfig::default())?;
    assert_eq!(engine.journal_mode()?, "wal");

    seed_engineering_memory_corpus(&mut engine)?;
    assert_eq!(engine.active_facts()?.len(), 18);
    assert_eq!(engine.all_facts_including_superseded()?.len(), 22);

    let lineage = engine.lineage("gateway.listen_port")?;
    assert_eq!(lineage.len(), 2);
    assert_eq!(lineage[0].fact_value, "8080");
    assert_eq!(lineage[0].superseded_by, Some(lineage[1].fact_id));
    assert_eq!(lineage[1].fact_value, "9090");
    assert_eq!(lineage[1].superseded_by, None);

    let cases = build_eval_cases();
    let naive_bm25 = evaluate_mode(
      &engine,
      "naive",
      true,
      RrfConfig {
        lexical_weight: 1.0,
        dense_weight: 0.0,
        decay_lambda_per_day: 0.0,
        cross_rerank_bonus: 0.0,
        ..RrfConfig::default()
      },
      &cases,
    )?;
    let bm25_only = evaluate_mode(
      &engine,
      "bm25",
      false,
      RrfConfig { lexical_weight: 1.0, dense_weight: 0.0, ..RrfConfig::default() },
      &cases,
    )?;
    let dense_only = evaluate_mode(
      &engine,
      "dense",
      false,
      RrfConfig {
        lexical_weight: 0.0,
        dense_weight: 1.0,
        cross_rerank_bonus: 0.0,
        ..RrfConfig::default()
      },
      &cases,
    )?;
    let hybrid = evaluate_mode(&engine, "hybrid", false, RrfConfig::default(), &cases)?;

    assert!(naive_bm25.stale_conflict_leak_rate_at_5 > 0.50);
    assert_eq!(hybrid.stale_conflict_leak_rate_at_5, 0.0);
    assert_eq!(hybrid.recall_at_5, 1.0);
    assert!(hybrid.recall_at_5 > bm25_only.recall_at_5);
    assert!(hybrid.recall_at_5 > dense_only.recall_at_5);
    assert!(hybrid.ndcg_at_5 > bm25_only.ndcg_at_5);
    assert!(hybrid.ndcg_at_5 > dense_only.ndcg_at_5);

    let weird_hits =
      engine.search_hybrid("WorkspaceJail::resolve_safe_path(\"../etc\") [-pgid <= -2]", 3)?;
    assert!(!weird_hits.is_empty());
    Ok(())
  }
}
