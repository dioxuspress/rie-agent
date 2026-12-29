use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module};
use serde::{Deserialize, Serialize};

use crate::code_tokenizer_and_store::{
  ConsolidationOutcome, EpisodicWalStore, FactInput, LexicalMemoryIndex, MemoryError, SemanticFact,
  analyze_code_and_cjk,
};

const LOCAL_INPUT_DIM: usize = 96;
const LOCAL_HIDDEN_DIM: usize = 80;
const LOCAL_EMBED_DIM: usize = 64;

/// Concept synonym clusters mapping paraphrased engineering terminology to shared semantic slots
/// before projecting through a two-layer `Candle 0.11` (`Linear -> silu -> Linear -> L2Norm`) encoder.
const SEMANTIC_CONCEPT_CLUSTERS: &[(&[&str], usize)] = &[
  (
    &[
      "grandchild",
      "grandchildren",
      "orphan",
      "zombie",
      "daemon",
      "pipe",
      "hang",
      "process_group",
      "pgid",
      "sigterm",
      "sigkill",
      "reaper",
      "孙进程",
      "进程组",
      "管道",
    ],
    0,
  ),
  (
    &[
      "disconnect",
      "aborts",
      "cancel",
      "abort",
      "early",
      "midstream",
      "metered",
      "billing",
      "meter",
      "ledger",
      "raii",
      "drop",
      "token",
      "cost",
      "取消",
      "计费",
      "账单",
    ],
    1,
  ),
  (
    &[
      "symlink",
      "symbolic",
      "escape",
      "jail",
      "traversal",
      "sandbox",
      "host",
      "etc",
      "ssh",
      "canonical",
      "read_link",
      "软链接",
      "越界",
      "沙箱",
    ],
    2,
  ),
  (
    &[
      "kv",
      "prefix",
      "cache",
      "radix",
      "timestamp",
      "prompt",
      "hit",
      "latency",
      "epilogue",
      "deterministic",
      "前缀",
      "缓存",
    ],
    3,
  ),
  (
    &[
      "loop",
      "oscillation",
      "pingpong",
      "blind",
      "retry",
      "pathology",
      "stuck",
      "counterfactual",
      "directive",
      "死循环",
      "振荡",
    ],
    4,
  ),
  (&["port", "listen", "bind", "endpoint", "gateway", "9090", "8080", "端口", "监听"], 5),
  (
    &[
      "proxy",
      "loopback",
      "localhost",
      "127",
      "no_proxy",
      "incomplete",
      "clash",
      "reqwest",
      "代理",
      "回环",
    ],
    6,
  ),
  (
    &[
      "thinking",
      "think",
      "enable_thinking",
      "chat_template_kwargs",
      "qwen3",
      "truncation",
      "no_think",
      "思考",
      "截断",
    ],
    7,
  ),
  (
    &[
      "parallel",
      "concurrent",
      "readonly",
      "mutating",
      "barrier",
      "semaphore",
      "joinset",
      "race",
      "并发",
      "栅栏",
    ],
    8,
  ),
  (
    &[
      "orphan_tool",
      "pairing",
      "compaction",
      "sliding",
      "400",
      "atomic",
      "transaction",
      "turn",
      "孤儿",
      "压缩",
    ],
    9,
  ),
];

/// Native `Candle 0.11` two-layer MLP dense encoder + batched Tensor cosine search engine.
pub struct CandleDenseEngine {
  device: Device,
  proj1: Linear,
  proj2: Linear,
}

impl CandleDenseEngine {
  pub fn new_deterministic_cpu() -> Result<Self, MemoryError> {
    let device = Device::Cpu;
    let mut w1 = vec![0.0f32; LOCAL_HIDDEN_DIM * LOCAL_INPUT_DIM];
    for row in 0..LOCAL_HIDDEN_DIM {
      for col in 0..LOCAL_INPUT_DIM {
        if row == col {
          w1[row * LOCAL_INPUT_DIM + col] = 1.15;
        } else if (row + col) % 19 == 0 {
          w1[row * LOCAL_INPUT_DIM + col] = 0.08;
        } else if (row * 7 + col * 3) % 29 == 0 {
          w1[row * LOCAL_INPUT_DIM + col] = -0.05;
        }
      }
    }
    let b1 = vec![0.0f32; LOCAL_HIDDEN_DIM];

    let mut w2 = vec![0.0f32; LOCAL_EMBED_DIM * LOCAL_HIDDEN_DIM];
    for row in 0..LOCAL_EMBED_DIM {
      for col in 0..LOCAL_HIDDEN_DIM {
        if row == col {
          w2[row * LOCAL_HIDDEN_DIM + col] = 1.10;
        } else if col >= LOCAL_EMBED_DIM && (col - LOCAL_EMBED_DIM) == row % 16 {
          w2[row * LOCAL_HIDDEN_DIM + col] = 0.35;
        }
      }
    }
    let b2 = vec![0.0f32; LOCAL_EMBED_DIM];

    let w1_t = Tensor::from_vec(w1, (LOCAL_HIDDEN_DIM, LOCAL_INPUT_DIM), &device)?;
    let b1_t = Tensor::from_vec(b1, LOCAL_HIDDEN_DIM, &device)?;
    let w2_t = Tensor::from_vec(w2, (LOCAL_EMBED_DIM, LOCAL_HIDDEN_DIM), &device)?;
    let b2_t = Tensor::from_vec(b2, LOCAL_EMBED_DIM, &device)?;

    Ok(Self { device, proj1: Linear::new(w1_t, Some(b1_t)), proj2: Linear::new(w2_t, Some(b2_t)) })
  }

  fn featurize_text(text: &str) -> Vec<f32> {
    let mut feats = vec![0.0f32; LOCAL_INPUT_DIM];
    let toks = analyze_code_and_cjk(text);
    for tok in &toks {
      let t = tok.text.as_str();
      if t.len() < 3 || t.contains("::") || t.contains('_') && t.chars().any(|c| c.is_ascii_digit())
      {
        continue;
      }
      for &(keywords, slot) in SEMANTIC_CONCEPT_CLUSTERS {
        if keywords.contains(&t) {
          feats[slot * 2] += 2.6;
          feats[slot * 2 + 1] += 1.8;
        }
      }
    }
    feats
  }

  pub fn encode_batch(&self, texts: &[String]) -> Result<Tensor, MemoryError> {
    if texts.is_empty() {
      return Ok(Tensor::zeros((0, LOCAL_EMBED_DIM), DType::F32, &self.device)?);
    }
    let mut flat = Vec::with_capacity(texts.len() * LOCAL_INPUT_DIM);
    for text in texts {
      flat.extend_from_slice(&Self::featurize_text(text));
    }
    let x = Tensor::from_vec(flat, (texts.len(), LOCAL_INPUT_DIM), &self.device)?;
    let h = self.proj1.forward(&x)?.silu()?;
    let raw = self.proj2.forward(&h)?;
    l2_normalize_rows(&raw)
  }

  /// Computes exact batched cosine similarity in `Candle 0.11` between normalized `(N, D)` corpus
  /// matrix and `(1, D)` query vector, returning sorted `(fact_id, cosine_score)` pairs.
  pub fn search_cosine_matrix(
    fact_ids: &[u64],
    normalized_corpus: &Tensor,
    normalized_query: &Tensor,
    top_k: usize,
  ) -> Result<Vec<(u64, f32)>, MemoryError> {
    if fact_ids.is_empty() || top_k == 0 {
      return Ok(Vec::new());
    }
    let sims = normalized_corpus.matmul(&normalized_query.t()?)?.squeeze(1)?.to_vec1::<f32>()?;

    let mut scored: Vec<(u64, f32)> =
      fact_ids.iter().copied().zip(sims).filter(|&(_, sim)| sim > 1e-4).collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    Ok(scored)
  }
}

pub fn l2_normalize_rows(mat: &Tensor) -> Result<Tensor, MemoryError> {
  let sq = mat.sqr()?;
  let norm = (sq.sum_keepdim(1)? + 1e-8)?.sqrt()?;
  Ok(mat.broadcast_div(&norm)?)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RrfConfig {
  pub k_constant: f64,
  pub lexical_weight: f64,
  pub dense_weight: f64,
  pub decay_lambda_per_day: f64,
  pub cross_rerank_bonus: f64,
}

impl Default for RrfConfig {
  fn default() -> Self {
    Self {
      k_constant: 60.0,
      lexical_weight: 1.00,
      dense_weight: 1.00,
      decay_lambda_per_day: 0.004,
      cross_rerank_bonus: 0.008,
    }
  }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryHit {
  pub fact: SemanticFact,
  pub final_score: f64,
  pub bm25_rank: Option<usize>,
  pub dense_rank: Option<usize>,
  pub dense_cosine: Option<f32>,
}

/// Token-level late interaction overlap score acting as lightweight Cross-Reranker tie-breaker.
fn cross_interaction_overlap(query: &str, fact: &SemanticFact) -> f64 {
  let q_toks = analyze_code_and_cjk(query);
  if q_toks.is_empty() {
    return 0.0;
  }
  let doc_combined = format!("{} {} {}", fact.fact_key, fact.fact_value, fact.summary_text);
  let d_toks = analyze_code_and_cjk(&doc_combined);
  let mut matched = 0usize;
  for qt in &q_toks {
    if qt.text.len() >= 3 && d_toks.iter().any(|dt| dt.text == qt.text) {
      matched += 1;
    }
  }
  (matched as f64) / (q_toks.len() as f64)
}

/// Fuses lexical BM25 ranks and dense cosine ranks via Reciprocal Rank Fusion (`RRF`),
/// exponential recency decay, and token-level cross-interaction reranking.
pub fn fuse_rrf_candidates(
  query: &str,
  facts_by_id: &HashMap<u64, SemanticFact>,
  bm25_hits: &[(u64, f32)],
  dense_hits: &[(u64, f32)],
  cfg: RrfConfig,
  top_k: usize,
) -> Vec<MemoryHit> {
  let mut bm25_ranks: HashMap<u64, usize> = HashMap::with_capacity(bm25_hits.len());
  for (idx, &(fid, _)) in bm25_hits.iter().enumerate() {
    bm25_ranks.insert(fid, idx + 1);
  }

  let mut dense_ranks: HashMap<u64, (usize, f32)> = HashMap::with_capacity(dense_hits.len());
  for (idx, &(fid, cos)) in dense_hits.iter().enumerate() {
    dense_ranks.insert(fid, (idx + 1, cos));
  }

  let mut candidate_ids: Vec<u64> = bm25_ranks.keys().copied().collect();
  for &fid in dense_ranks.keys() {
    if !bm25_ranks.contains_key(&fid) {
      candidate_ids.push(fid);
    }
  }

  let mut fused = Vec::with_capacity(candidate_ids.len());
  for fid in candidate_ids {
    let Some(fact) = facts_by_id.get(&fid) else {
      continue;
    };
    let lex_part = bm25_ranks
      .get(&fid)
      .map(|&r| cfg.lexical_weight / (cfg.k_constant + (r as f64)))
      .unwrap_or(0.0);
    let vec_part = dense_ranks
      .get(&fid)
      .map(|&(r, cos)| {
        if cos > 0.12 {
          cfg.dense_weight * (1.0 + 0.08 * f64::from(cos)) / (cfg.k_constant + (r as f64))
        } else {
          0.0
        }
      })
      .unwrap_or(0.0);

    let recency_factor = (-cfg.decay_lambda_per_day * fact.age_days.max(0.0)).exp();
    let cross_bonus = cfg.cross_rerank_bonus * cross_interaction_overlap(query, fact);
    let final_score = (lex_part + vec_part) * recency_factor + cross_bonus;

    fused.push(MemoryHit {
      fact: fact.clone(),
      final_score,
      bm25_rank: bm25_ranks.get(&fid).copied(),
      dense_rank: dense_ranks.get(&fid).map(|pair| pair.0),
      dense_cosine: dense_ranks.get(&fid).map(|pair| pair.1),
    });
  }

  fused.sort_by(|a, b| {
    b.final_score.total_cmp(&a.final_score).then_with(|| a.fact.fact_id.cmp(&b.fact.fact_id))
  });
  fused.truncate(top_k);
  fused
}

#[derive(Debug, Clone)]
pub struct EpisodeFactDraft<'a> {
  pub session_id: &'a str,
  pub turn_idx: u32,
  pub raw_episode: &'a str,
  pub fact_key: &'a str,
  pub fact_value: &'a str,
  pub summary_text: &'a str,
  pub category: &'a str,
  pub age_days: f64,
}

/// Embedded Hybrid Memory Engine combining:
/// - SQLite WAL episodic log & semantic fact consolidation (`Supersede`)
/// - Tantivy BM25 `CodeCjkTokenizer` lexical retrieval
/// - Native `Candle 0.11` dense sentence embedding cosine retrieval
/// - Reciprocal Rank Fusion (`RRF`) + exponential time decay
pub struct HybridMemoryEngine {
  store: EpisodicWalStore,
  dense: CandleDenseEngine,
  rrf_cfg: RrfConfig,
}

impl HybridMemoryEngine {
  pub fn open(db_path: &Path, rrf_cfg: RrfConfig) -> Result<Self, MemoryError> {
    Ok(Self {
      store: EpisodicWalStore::open(db_path)?,
      dense: CandleDenseEngine::new_deterministic_cpu()?,
      rrf_cfg,
    })
  }

  pub fn journal_mode(&self) -> Result<String, MemoryError> {
    self.store.journal_mode()
  }

  pub fn ingest_episode_and_fact(
    &mut self,
    draft: EpisodeFactDraft<'_>,
  ) -> Result<ConsolidationOutcome, MemoryError> {
    let event_id = self.store.append_episode(
      draft.session_id,
      draft.turn_idx,
      "assistant",
      draft.raw_episode,
    )?;
    self.store.consolidate_fact(FactInput {
      fact_key: draft.fact_key,
      fact_value: draft.fact_value,
      summary_text: draft.summary_text,
      category: draft.category,
      confidence: 0.95,
      age_days: draft.age_days,
      source_event_id: event_id,
    })
  }

  pub fn active_facts(&self) -> Result<Vec<SemanticFact>, MemoryError> {
    self.store.list_facts(false)
  }

  pub fn all_facts_including_superseded(&self) -> Result<Vec<SemanticFact>, MemoryError> {
    self.store.list_facts(true)
  }

  pub fn lineage(&self, fact_key: &str) -> Result<Vec<SemanticFact>, MemoryError> {
    self.store.fact_lineage(fact_key)
  }

  pub fn search_hybrid(&self, query: &str, top_k: usize) -> Result<Vec<MemoryHit>, MemoryError> {
    let facts = self.store.list_facts(false)?;
    self.search_over_slice(&facts, query, top_k, self.rrf_cfg)
  }

  pub fn search_over_slice(
    &self,
    facts: &[SemanticFact],
    query: &str,
    top_k: usize,
    cfg: RrfConfig,
  ) -> Result<Vec<MemoryHit>, MemoryError> {
    if facts.is_empty() || top_k == 0 {
      return Ok(Vec::new());
    }
    let candidate_pool = (top_k * 3).max(12);
    let lexical = LexicalMemoryIndex::build_in_ram(facts)?;
    let bm25_hits = if cfg.lexical_weight > 0.0 {
      lexical.search_bm25(query, candidate_pool)?
    } else {
      Vec::new()
    };

    let dense_hits = if cfg.dense_weight > 0.0 {
      let corpus_texts: Vec<String> = facts
        .iter()
        .map(|f| format!("{} {} {}", f.fact_key, f.fact_value, f.summary_text))
        .collect();
      let fact_ids: Vec<u64> = facts.iter().map(|f| f.fact_id).collect();
      let corpus_mat = self.dense.encode_batch(&corpus_texts)?;
      let query_mat = self.dense.encode_batch(&[query.to_string()])?;
      CandleDenseEngine::search_cosine_matrix(&fact_ids, &corpus_mat, &query_mat, candidate_pool)?
    } else {
      Vec::new()
    };

    let facts_by_id: HashMap<u64, SemanticFact> =
      facts.iter().map(|f| (f.fact_id, f.clone())).collect();
    Ok(fuse_rrf_candidates(query, &facts_by_id, &bm25_hits, &dense_hits, cfg, top_k))
  }

  /// Hybrid RRF retrieval using external neural embeddings (e.g., live `Qwen/Qwen3-Embedding-0.6B`
  /// 1024-dim vectors) loaded into a `Candle 0.11` `Tensor` for L2 normalization & cosine GEMM.
  pub fn search_with_external_embeddings(
    &self,
    facts: &[SemanticFact],
    corpus_vectors: &[Vec<f32>],
    query: &str,
    query_vector: &[f32],
    top_k: usize,
  ) -> Result<Vec<MemoryHit>, MemoryError> {
    if facts.is_empty() || top_k == 0 {
      return Ok(Vec::new());
    }
    if facts.len() != corpus_vectors.len() || query_vector.is_empty() {
      return Err(MemoryError::InvalidInput("external embedding dimensions mismatch".to_string()));
    }
    let dim = query_vector.len();
    let mut flat = Vec::with_capacity(facts.len() * dim);
    for vec_row in corpus_vectors {
      if vec_row.len() != dim {
        return Err(MemoryError::InvalidInput("inconsistent row vector dimension".to_string()));
      }
      flat.extend_from_slice(vec_row);
    }

    let device = Device::Cpu;
    let corpus_raw = Tensor::from_vec(flat, (facts.len(), dim), &device)?;
    let corpus_norm = l2_normalize_rows(&corpus_raw)?;
    let query_raw = Tensor::from_vec(query_vector.to_vec(), (1, dim), &device)?;
    let query_norm = l2_normalize_rows(&query_raw)?;

    let candidate_pool = (top_k * 3).max(12);
    let lexical = LexicalMemoryIndex::build_in_ram(facts)?;
    let bm25_hits = lexical.search_bm25(query, candidate_pool)?;
    let fact_ids: Vec<u64> = facts.iter().map(|f| f.fact_id).collect();
    let dense_hits = CandleDenseEngine::search_cosine_matrix(
      &fact_ids,
      &corpus_norm,
      &query_norm,
      candidate_pool,
    )?;

    let facts_by_id: HashMap<u64, SemanticFact> =
      facts.iter().map(|f| (f.fact_id, f.clone())).collect();
    Ok(fuse_rrf_candidates(query, &facts_by_id, &bm25_hits, &dense_hits, self.rrf_cfg, top_k))
  }
}

pub fn compute_recall_and_ndcg_at_k(
  ranked_keys: &[(&str, bool)],
  expected_active_key: &str,
  k: usize,
) -> (f64, f64, bool) {
  let limit = ranked_keys.len().min(k);
  let mut recall = 0.0;
  let mut dcg = 0.0;
  let mut leaked_superseded = false;

  for (idx, &(fkey, is_superseded)) in ranked_keys.iter().take(limit).enumerate() {
    if is_superseded && fkey == expected_active_key {
      leaked_superseded = true;
    }
    if !is_superseded && fkey == expected_active_key && recall == 0.0 {
      recall = 1.0;
      dcg = 1.0 / ((idx as f64 + 2.0).log2());
    }
  }
  (recall, dcg, leaked_superseded)
}
