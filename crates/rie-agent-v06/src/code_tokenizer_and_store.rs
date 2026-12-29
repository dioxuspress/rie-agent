use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{
  FAST, Field, IndexRecordOption, STORED, Schema, TextFieldIndexing, TextOptions, Value,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};
use tantivy::{Index, IndexReader, ReloadPolicy, TantivyDocument, Term};

#[derive(Debug)]
pub enum MemoryError {
  Sqlite(rusqlite::Error),
  Tantivy(tantivy::TantivyError),
  Candle(candle_core::Error),
  Http(String),
  InvalidInput(String),
}

impl std::fmt::Display for MemoryError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Sqlite(err) => write!(f, "sqlite error: {err}"),
      Self::Tantivy(err) => write!(f, "tantivy error: {err}"),
      Self::Candle(err) => write!(f, "candle error: {err}"),
      Self::Http(msg) => write!(f, "http error: {msg}"),
      Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
    }
  }
}

impl std::error::Error for MemoryError {}

impl From<rusqlite::Error> for MemoryError {
  fn from(value: rusqlite::Error) -> Self {
    Self::Sqlite(value)
  }
}

impl From<tantivy::TantivyError> for MemoryError {
  fn from(value: tantivy::TantivyError) -> Self {
    Self::Tantivy(value)
  }
}

impl From<candle_core::Error> for MemoryError {
  fn from(value: candle_core::Error) -> Self {
    Self::Candle(value)
  }
}

pub const CODE_CJK_TOKENIZER_NAME: &str = "code_cjk";

fn is_cjk_char(ch: char) -> bool {
  matches!(
    ch as u32,
    0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
  )
}

fn is_ident_connector(ch: char) -> bool {
  ch.is_ascii_alphanumeric() || matches!(ch, '_' | ':' | '.' | '-')
}

fn is_ascii_stopword(tok: &str) -> bool {
  matches!(
    tok,
    "a"
      | "an"
      | "and"
      | "are"
      | "as"
      | "at"
      | "be"
      | "by"
      | "do"
      | "for"
      | "from"
      | "get"
      | "gets"
      | "how"
      | "if"
      | "in"
      | "into"
      | "is"
      | "it"
      | "must"
      | "now"
      | "of"
      | "on"
      | "or"
      | "out"
      | "right"
      | "should"
      | "the"
      | "to"
      | "we"
      | "what"
      | "when"
      | "which"
      | "why"
      | "with"
  )
}

/// Tokenizes engineering text containing Rust identifiers (`WorkspaceJail::resolve_safe_path`),
/// SCREAMING_SNAKE error codes (`SQLITE_BUSY_SNAPSHOT`), versioned dotted keys, and CJK text.
/// Emits both exact composite symbols (high IDF) and split camelCase/snake_case/CJK bigrams.
pub fn analyze_code_and_cjk(text: &str) -> Vec<Token> {
  let mut tokens = Vec::new();
  let mut position = 0usize;
  let chars: Vec<(usize, char)> = text.char_indices().collect();
  let n = chars.len();
  let mut i = 0usize;

  while i < n {
    let (start_byte, ch) = chars[i];
    if is_cjk_char(ch) {
      let run_start = i;
      while i < n && is_cjk_char(chars[i].1) {
        i += 1;
      }
      let run = &chars[run_start..i];
      for (idx, &(b_from, c_cur)) in run.iter().enumerate() {
        let b_to = b_from + c_cur.len_utf8();
        tokens.push(Token {
          offset_from: b_from,
          offset_to: b_to,
          position,
          text: c_cur.to_string(),
          position_length: 1,
        });
        position += 1;
        if idx + 1 < run.len() {
          let (next_from, c_next) = run[idx + 1];
          let bigram_to = next_from + c_next.len_utf8();
          let mut bg = String::with_capacity(c_cur.len_utf8() + c_next.len_utf8());
          bg.push(c_cur);
          bg.push(c_next);
          tokens.push(Token {
            offset_from: b_from,
            offset_to: bigram_to,
            position,
            text: bg,
            position_length: 1,
          });
          position += 1;
        }
      }
    } else if ch.is_ascii_alphanumeric() || ch == '_' {
      let run_start = i;
      while i < n && is_ident_connector(chars[i].1) {
        i += 1;
      }
      let mut run_end = i;
      while run_end > run_start && matches!(chars[run_end - 1].1, ':' | '.' | '-') {
        run_end -= 1;
      }
      if run_end <= run_start {
        continue;
      }
      let end_byte = chars[run_end - 1].0 + chars[run_end - 1].1.len_utf8();
      let raw_symbol = &text[start_byte..end_byte];
      let lowered_full = raw_symbol.to_ascii_lowercase();

      let sub_spans = split_camel_and_snake(raw_symbol, start_byte);
      if sub_spans.len() > 1 {
        tokens.push(Token {
          offset_from: start_byte,
          offset_to: end_byte,
          position,
          text: lowered_full,
          position_length: 1,
        });
        position += 1;
      }
      for (sub_from, sub_to, sub_text) in sub_spans {
        if !sub_text.is_empty() && !is_ascii_stopword(&sub_text) {
          tokens.push(Token {
            offset_from: sub_from,
            offset_to: sub_to,
            position,
            text: sub_text,
            position_length: 1,
          });
          position += 1;
        }
      }
    } else {
      i += 1;
    }
  }

  tokens
}

fn split_camel_and_snake(symbol: &str, base_offset: usize) -> Vec<(usize, usize, String)> {
  let mut out = Vec::new();
  let chars: Vec<(usize, char)> = symbol.char_indices().collect();
  let n = chars.len();
  let mut seg_start: Option<usize> = None;

  for idx in 0..n {
    let (rel_byte, ch) = chars[idx];
    if !ch.is_ascii_alphanumeric() {
      if let Some(s_byte) = seg_start.take() {
        out.push((
          base_offset + s_byte,
          base_offset + rel_byte,
          symbol[s_byte..rel_byte].to_ascii_lowercase(),
        ));
      }
      continue;
    }

    if let Some(s_byte) = seg_start {
      let prev_ch = chars[idx - 1].1;
      let next_is_lower = idx + 1 < n && chars[idx + 1].1.is_ascii_lowercase();
      let camel_boundary = (prev_ch.is_ascii_lowercase() && ch.is_ascii_uppercase())
        || (prev_ch.is_ascii_uppercase() && ch.is_ascii_uppercase() && next_is_lower)
        || (prev_ch.is_ascii_alphabetic() && ch.is_ascii_digit())
        || (prev_ch.is_ascii_digit() && ch.is_ascii_alphabetic());

      if camel_boundary {
        out.push((
          base_offset + s_byte,
          base_offset + rel_byte,
          symbol[s_byte..rel_byte].to_ascii_lowercase(),
        ));
        seg_start = Some(rel_byte);
      }
    } else {
      seg_start = Some(rel_byte);
    }
  }

  if let Some(s_byte) = seg_start {
    out.push((
      base_offset + s_byte,
      base_offset + symbol.len(),
      symbol[s_byte..].to_ascii_lowercase(),
    ));
  }

  out
}

pub struct VecTokenStream {
  tokens: Vec<Token>,
  cursor: Option<usize>,
  empty: Token,
}

impl TokenStream for VecTokenStream {
  fn advance(&mut self) -> bool {
    let next = match self.cursor {
      None => 0,
      Some(idx) => idx + 1,
    };
    if next < self.tokens.len() {
      self.cursor = Some(next);
      true
    } else {
      false
    }
  }

  fn token(&self) -> &Token {
    self.cursor.and_then(|idx| self.tokens.get(idx)).unwrap_or(&self.empty)
  }

  fn token_mut(&mut self) -> &mut Token {
    if let Some(idx) = self.cursor
      && let Some(tok) = self.tokens.get_mut(idx)
    {
      return tok;
    }
    &mut self.empty
  }
}

#[derive(Clone, Default)]
pub struct CodeCjkTokenizer;

impl Tokenizer for CodeCjkTokenizer {
  type TokenStream<'a> = VecTokenStream;

  fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
    VecTokenStream { tokens: analyze_code_and_cjk(text), cursor: None, empty: Token::default() }
  }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticFact {
  pub fact_id: u64,
  pub fact_key: String,
  pub fact_value: String,
  pub summary_text: String,
  pub category: String,
  pub confidence: f64,
  pub age_days: f64,
  pub superseded_by: Option<u64>,
  pub source_event_id: i64,
  pub content_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsolidationOutcome {
  InsertedFresh { fact_id: u64 },
  DeduplicatedExisting { fact_id: u64 },
  SupersededPrevious { old_fact_id: u64, new_fact_id: u64 },
}

#[derive(Debug, Clone)]
pub struct FactInput<'a> {
  pub fact_key: &'a str,
  pub fact_value: &'a str,
  pub summary_text: &'a str,
  pub category: &'a str,
  pub confidence: f64,
  pub age_days: f64,
  pub source_event_id: i64,
}

/// Three-tier cognitive persistence store backed by SQLite WAL:
/// - Tier 2 (`episodic_events`): immutable append-only session turn log.
/// - Tier 3 (`semantic_facts`): consolidated facts with `Supersede` version chains.
pub struct EpisodicWalStore {
  conn: Connection,
}

impl EpisodicWalStore {
  pub fn open(db_path: &Path) -> Result<Self, MemoryError> {
    let conn = Connection::open(db_path)?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;

    conn.execute_batch(
      "CREATE TABLE IF NOT EXISTS episodic_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        turn_idx INTEGER NOT NULL,
        role TEXT NOT NULL,
        raw_text TEXT NOT NULL,
        blake3_hash TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS semantic_facts (
        fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
        fact_key TEXT NOT NULL,
        fact_value TEXT NOT NULL,
        summary_text TEXT NOT NULL,
        category TEXT NOT NULL,
        confidence REAL NOT NULL,
        age_days REAL NOT NULL,
        superseded_by INTEGER NULL,
        source_event_id INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        FOREIGN KEY(source_event_id) REFERENCES episodic_events(event_id)
      );
      CREATE INDEX IF NOT EXISTS idx_semantic_facts_key_active
        ON semantic_facts(fact_key, superseded_by);",
    )?;

    Ok(Self { conn })
  }

  pub fn journal_mode(&self) -> Result<String, MemoryError> {
    let mode: String = self.conn.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;
    Ok(mode.to_ascii_lowercase())
  }

  pub fn append_episode(
    &self,
    session_id: &str,
    turn_idx: u32,
    role: &str,
    raw_text: &str,
  ) -> Result<i64, MemoryError> {
    let digest = blake3::hash(raw_text.as_bytes()).to_hex().to_string();
    self.conn.execute(
      "INSERT INTO episodic_events (session_id, turn_idx, role, raw_text, blake3_hash)
       VALUES (?1, ?2, ?3, ?4, ?5)",
      params![session_id, turn_idx, role, raw_text, digest],
    )?;
    Ok(self.conn.last_insert_rowid())
  }

  /// Consolidates a newly distilled fact against active semantic memory:
  /// - Identical `(fact_key, fact_value)` fingerprint -> deduplicates without bloat.
  /// - Conflicting `fact_value` for an active `fact_key` -> inserts new fact and marks old `superseded_by`.
  pub fn consolidate_fact(
    &mut self,
    input: FactInput<'_>,
  ) -> Result<ConsolidationOutcome, MemoryError> {
    if input.fact_key.trim().is_empty() {
      return Err(MemoryError::InvalidInput("fact_key must not be empty".to_string()));
    }
    let normalized_pair =
      format!("{}={}", input.fact_key.trim().to_ascii_lowercase(), input.fact_value.trim());
    let content_hash = blake3::hash(normalized_pair.as_bytes()).to_hex().to_string();

    let tx = self.conn.transaction()?;
    let existing: Option<(i64, String)> = tx
      .query_row(
        "SELECT fact_id, content_hash
         FROM semantic_facts
         WHERE fact_key = ?1 AND superseded_by IS NULL
         ORDER BY fact_id DESC
         LIMIT 1",
        params![input.fact_key],
        |row| Ok((row.get(0)?, row.get(1)?)),
      )
      .optional()?;

    if let Some((old_id_i64, old_hash)) = existing {
      let old_fact_id = u64::try_from(old_id_i64).unwrap_or(0);
      if old_hash == content_hash {
        tx.execute(
          "UPDATE semantic_facts
           SET confidence = MAX(confidence, ?1), age_days = MIN(age_days, ?2)
           WHERE fact_id = ?3",
          params![input.confidence, input.age_days, old_id_i64],
        )?;
        tx.commit()?;
        return Ok(ConsolidationOutcome::DeduplicatedExisting { fact_id: old_fact_id });
      }

      tx.execute(
        "INSERT INTO semantic_facts
         (fact_key, fact_value, summary_text, category, confidence, age_days, superseded_by, source_event_id, content_hash)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8)",
        params![
          input.fact_key,
          input.fact_value,
          input.summary_text,
          input.category,
          input.confidence,
          input.age_days,
          input.source_event_id,
          content_hash
        ],
      )?;
      let new_id_i64 = tx.last_insert_rowid();
      tx.execute(
        "UPDATE semantic_facts SET superseded_by = ?1 WHERE fact_id = ?2",
        params![new_id_i64, old_id_i64],
      )?;
      tx.commit()?;
      return Ok(ConsolidationOutcome::SupersededPrevious {
        old_fact_id,
        new_fact_id: u64::try_from(new_id_i64).unwrap_or(0),
      });
    }

    tx.execute(
      "INSERT INTO semantic_facts
       (fact_key, fact_value, summary_text, category, confidence, age_days, superseded_by, source_event_id, content_hash)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8)",
      params![
        input.fact_key,
        input.fact_value,
        input.summary_text,
        input.category,
        input.confidence,
        input.age_days,
        input.source_event_id,
        content_hash
      ],
    )?;
    let new_id_i64 = tx.last_insert_rowid();
    tx.commit()?;
    Ok(ConsolidationOutcome::InsertedFresh { fact_id: u64::try_from(new_id_i64).unwrap_or(0) })
  }

  pub fn list_facts(&self, include_superseded: bool) -> Result<Vec<SemanticFact>, MemoryError> {
    let sql = if include_superseded {
      "SELECT fact_id, fact_key, fact_value, summary_text, category, confidence, age_days,
              superseded_by, source_event_id, content_hash
       FROM semantic_facts
       ORDER BY fact_id ASC"
    } else {
      "SELECT fact_id, fact_key, fact_value, summary_text, category, confidence, age_days,
              superseded_by, source_event_id, content_hash
       FROM semantic_facts
       WHERE superseded_by IS NULL
       ORDER BY fact_id ASC"
    };

    let mut stmt = self.conn.prepare(sql)?;
    let rows = stmt.query_map([], map_semantic_fact_row)?;
    let mut facts = Vec::new();
    for row in rows {
      facts.push(row?);
    }
    Ok(facts)
  }

  pub fn fact_lineage(&self, fact_key: &str) -> Result<Vec<SemanticFact>, MemoryError> {
    let mut stmt = self.conn.prepare(
      "SELECT fact_id, fact_key, fact_value, summary_text, category, confidence, age_days,
              superseded_by, source_event_id, content_hash
       FROM semantic_facts
       WHERE fact_key = ?1
       ORDER BY fact_id ASC",
    )?;
    let rows = stmt.query_map(params![fact_key], map_semantic_fact_row)?;
    let mut lineage = Vec::new();
    for row in rows {
      lineage.push(row?);
    }
    Ok(lineage)
  }
}

fn map_semantic_fact_row(row: &rusqlite::Row<'_>) -> Result<SemanticFact, rusqlite::Error> {
  let id_i64: i64 = row.get(0)?;
  let sup_opt: Option<i64> = row.get(7)?;
  Ok(SemanticFact {
    fact_id: u64::try_from(id_i64).unwrap_or(0),
    fact_key: row.get(1)?,
    fact_value: row.get(2)?,
    summary_text: row.get(3)?,
    category: row.get(4)?,
    confidence: row.get(5)?,
    age_days: row.get(6)?,
    superseded_by: sup_opt.map(|v| u64::try_from(v).unwrap_or(0)),
    source_event_id: row.get(8)?,
    content_hash: row.get(9)?,
  })
}

/// Tantivy BM25 lexical index using `CodeCjkTokenizer` and grammar-injection-proof `BooleanQuery`.
pub struct LexicalMemoryIndex {
  index: Index,
  reader: IndexReader,
  fact_id_field: Field,
  searchable_field: Field,
}

impl LexicalMemoryIndex {
  pub fn build_in_ram(facts: &[SemanticFact]) -> Result<Self, MemoryError> {
    let mut schema_builder = Schema::builder();
    let fact_id_field = schema_builder.add_u64_field("fact_id", FAST | STORED);
    let indexing = TextFieldIndexing::default()
      .set_tokenizer(CODE_CJK_TOKENIZER_NAME)
      .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text_opts = TextOptions::default().set_indexing_options(indexing);
    let searchable_field = schema_builder.add_text_field("searchable", text_opts);
    let schema = schema_builder.build();

    let index = Index::create_in_ram(schema);
    index.tokenizers().register(CODE_CJK_TOKENIZER_NAME, CodeCjkTokenizer);

    let mut writer = index.writer(15_000_000)?;
    for fact in facts {
      let mut doc = TantivyDocument::default();
      doc.add_u64(fact_id_field, fact.fact_id);
      let combined =
        format!("{} {} {} {}", fact.fact_key, fact.fact_value, fact.category, fact.summary_text);
      doc.add_text(searchable_field, &combined);
      writer.add_document(doc)?;
    }
    writer.commit()?;

    let reader = index.reader_builder().reload_policy(ReloadPolicy::Manual).try_into()?;
    reader.reload()?;

    Ok(Self { index, reader, fact_id_field, searchable_field })
  }

  pub fn search_bm25(&self, raw_query: &str, top_k: usize) -> Result<Vec<(u64, f32)>, MemoryError> {
    if top_k == 0 {
      return Ok(Vec::new());
    }
    let query_tokens = analyze_code_and_cjk(raw_query);
    if query_tokens.is_empty() {
      return Ok(Vec::new());
    }

    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(query_tokens.len());
    for tok in query_tokens {
      let term = Term::from_field_text(self.searchable_field, &tok.text);
      let term_query = TermQuery::new(term, IndexRecordOption::WithFreqs);
      clauses.push((Occur::Should, Box::new(term_query)));
    }
    let _ = &self.index;
    let boolean_query = BooleanQuery::new(clauses);
    let searcher = self.reader.searcher();
    let top_docs = searcher.search(&boolean_query, &TopDocs::with_limit(top_k).order_by_score())?;

    let mut hits = Vec::with_capacity(top_docs.len());
    for (score, doc_addr) in top_docs {
      let doc: TantivyDocument = searcher.doc(doc_addr)?;
      if let Some(id_val) = doc.get_first(self.fact_id_field).and_then(|v| v.as_u64()) {
        hits.push((id_val, score));
      }
    }
    Ok(hits)
  }
}
