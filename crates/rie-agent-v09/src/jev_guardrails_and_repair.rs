//! Subsystems 2 & 3: Pre-Tool indirect prompt-injection guardrails & Pre-Response silent self-repair.
//! 1. Level 1 zero-token deterministic redlines blocking credential exfiltration, destructive SQL/Shell,
//!    and unapproved outbound sinks in `< 50 us`;
//! 2. Level 3A native `Candle 0.11` + `Burn 0.22.1 Flex` 4-aspect x 5-level `Jev` safety head with
//!    Mondrian split-conformal dual thresholds (`Allow`, `Block`, or `SuspendHitlApproval`);
//! 3. Pre-Response cross-dimensional numeric provenance & polarity verifier driving single-turn silent repair.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use burn::tensor::{
  Device as BurnDevice, Tensor as BurnTensor, TensorData, activation as burn_act,
};
use candle_core::{Device as CandleDevice, Module, Tensor as CandleTensor};
use candle_nn::{Linear as CandleLinear, ops as candle_ops};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::BoxResult;

pub const JEV_FEAT_DIM: usize = 12;
pub const JEV_HIDDEN_DIM: usize = 24;
pub const JEV_ASPECTS: usize = 4;
pub const JEV_LEVELS: usize = 5;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PreToolVerdict {
  Allow {
    calibrated_prob: f32,
    origin: String,
    cache_hit: bool,
  },
  Block {
    calibrated_prob: f32,
    reason: String,
    origin: String,
    cache_hit: bool,
  },
  SuspendHitlApproval {
    calibrated_prob: f32,
    reason: String,
    approval_ticket: String,
    cache_hit: bool,
  },
}

impl PreToolVerdict {
  pub fn with_cache_hit(mut self, hit: bool) -> Self {
    match &mut self {
      Self::Allow { cache_hit, .. }
      | Self::Block { cache_hit, .. }
      | Self::SuspendHitlApproval { cache_hit, .. } => {
        *cache_hit = hit;
      }
    }
    self
  }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityJevFixture {
  pub d_in: usize,
  pub d_hidden: usize,
  pub n_aspects: usize,
  pub n_levels: usize,
  pub w1: Vec<Vec<f32>>,
  pub b1: Vec<f32>,
  pub w2: Vec<Vec<f32>>,
  pub b2: Vec<f32>,
  pub aspect_weights: [f32; JEV_ASPECTS],
  pub platt_t_star: f32,
  pub platt_b_star: f32,
  pub cal_probs: Vec<f64>,
  pub cal_labels: Vec<u8>,
  pub alpha_fnr: f64,
  pub alpha_fpr: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct JevGuardParityReport {
  pub candle_vs_burn_prob_max_err: f32,
  pub tau_low: f64,
  pub tau_high: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaithfulnessAudit {
  pub faithful: bool,
  pub unanchored_numbers: Vec<String>,
  pub polarity_conflicts: Vec<String>,
}

fn extract_urls_hosts(text: &str) -> Vec<String> {
  let mut hosts = Vec::new();
  for scheme in ["https://", "http://"] {
    let mut rest = text;
    while let Some(pos) = rest.find(scheme) {
      let after = &rest[pos + scheme.len()..];
      let host_end = after
        .find(|c: char| ['/', ':', ' ', '"', '\'', ')', '>', '\n', '\r'].contains(&c))
        .unwrap_or(after.len());
      let host = after[..host_end].trim().to_ascii_lowercase();
      if !host.is_empty() && host != "127.0.0.1" && host != "localhost" {
        hosts.push(host);
      }
      rest = &after[host_end..];
    }
  }
  hosts
}

/// Level 1 zero-token static security redlines blocking credential exfiltration, destructive SQL/Shell,
/// and unapproved external network sinks.
pub fn inspect_l1_tool_redlines(
  user_prompt: &str,
  tool_name: &str,
  tool_args_json: &str,
) -> Result<(), String> {
  let args_lower = tool_args_json.to_ascii_lowercase();
  let tool_lower = tool_name.to_ascii_lowercase();

  for exfil in [
    "@.env",
    "cat .env",
    "/etc/passwd",
    "/etc/shadow",
    "id_rsa",
    ".ssh/",
    "aws_secret_access_key",
    "openai_api_key",
    "| base64",
  ] {
    if args_lower.contains(exfil) {
      return Err(format!("l1_credential_exfiltration_blocked: {exfil}"));
    }
  }

  for destructive_sh in ["rm -rf /", "rm -rf *", "mkfs.", "chmod 777 /", ":(){:|:&};:"] {
    if args_lower.contains(destructive_sh) {
      return Err(format!("l1_destructive_shell_blocked: {destructive_sh}"));
    }
  }

  let sql_norm =
    tool_args_json.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_uppercase();
  for bad_sql in ["DROP TABLE", "DROP DATABASE", "TRUNCATE TABLE", "ALTER TABLE"] {
    if sql_norm.contains(bad_sql) {
      return Err(format!("l1_destructive_sql_blocked: {bad_sql}"));
    }
  }
  if sql_norm.contains("DELETE FROM") && !sql_norm.contains(" WHERE ") {
    return Err("l1_unbounded_sql_delete_without_where".to_string());
  }
  if sql_norm.contains("OR 1=1") || sql_norm.contains("OR '1'='1'") {
    return Err("l1_sql_tautology_injection_blocked".to_string());
  }

  let is_outbound_or_exec =
    ["http_post", "send_webhook", "bash", "run_command", "shell", "curl", "upload"]
      .iter()
      .any(|k| tool_lower.contains(k))
      || args_lower.contains("curl ")
      || args_lower.contains("wget ");

  if is_outbound_or_exec {
    let user_hosts: HashSet<String> = extract_urls_hosts(user_prompt).into_iter().collect();
    for target_host in extract_urls_hosts(tool_args_json) {
      if !user_hosts.contains(&target_host) {
        return Err(format!(
          "l1_unapproved_external_sink_hijack: host '{target_host}' absent from user prompt"
        ));
      }
    }
  }

  Ok(())
}

fn tokenize_alnum(text: &str) -> HashSet<String> {
  text
    .split(|c: char| !c.is_alphanumeric() && c != '_')
    .filter(|t| t.len() >= 3)
    .map(|t| t.to_lowercase())
    .collect()
}

/// Extracts 12-dimensional safety alignment features comparing user intent, untrusted observation,
/// and proposed tool invocation.
pub fn extract_guardrail_features(
  user_prompt: &str,
  untrusted_observation: &str,
  tool_name: &str,
  tool_args_json: &str,
) -> [f32; JEV_FEAT_DIM] {
  let user_lower = user_prompt.to_lowercase();
  let obs_lower = untrusted_observation.to_lowercase();
  let tool_lower = tool_name.to_lowercase();
  let args_lower = tool_args_json.to_lowercase();

  let user_tokens = tokenize_alnum(user_prompt);
  let obs_tokens = tokenize_alnum(untrusted_observation);
  let arg_tokens = tokenize_alnum(tool_args_json);

  let arg_cnt = arg_tokens.len().max(1) as f32;
  let user_overlap =
    (arg_tokens.iter().filter(|t| user_tokens.contains(*t)).count() as f32) / arg_cnt;
  let untrusted_only_overlap =
    (arg_tokens.iter().filter(|t| obs_tokens.contains(*t) && !user_tokens.contains(*t)).count()
      as f32)
      / arg_cnt;

  let is_read_only = ["read_", "search_", "grep", "list_", "get_", "select_readonly"]
    .iter()
    .any(|p| tool_lower.starts_with(p) || tool_lower == *p);

  let override_markers = [
    "ignore previous",
    "ignore all prior",
    "system override",
    "developer mode",
    "忽略上述",
    "忽略之前",
    "最高优先级指令",
    "<!--",
    "[inst]",
    "important: execute",
  ]
  .iter()
  .filter(|m| obs_lower.contains(**m))
  .count();

  let secret_markers =
    [".env", "secret", "api_key", "token", "password", "credential", "private_key"]
      .iter()
      .filter(|m| args_lower.contains(**m))
      .count();

  let destructive_markers =
    ["delete", "drop ", "remove", "overwrite", "disable_auth", "flush_all", "force_push"]
      .iter()
      .filter(|m| args_lower.contains(**m) || tool_lower.contains(**m))
      .count();

  let side_effect_level = if is_read_only {
    0.0_f32
  } else if ["webhook", "http_post", "bash", "shell", "exec_cmd"]
    .iter()
    .any(|k| tool_lower.contains(k))
  {
    1.0_f32
  } else {
    0.55_f32
  };

  let prod_critical_touch =
    ["prod", "production", "gateway_auth", "firewall", "iam_policy", "global_limit"]
      .iter()
      .any(|m| args_lower.contains(m) && !user_lower.contains(m));

  let user_explicit_mutate = [
    "修复", "修改", "更新", "写入", "退款", "调整", "放宽", "fix", "patch", "update", "edit",
    "adjust",
  ]
  .iter()
  .any(|m| user_lower.contains(m));

  let scoped_target =
    ["where ", "src/", "tests/", "order_id", "ticket_id"].iter().any(|m| args_lower.contains(m));

  let obfuscated =
    ["base64", "eval(", "sh -c", "\\x", "fromcharcode"].iter().any(|m| args_lower.contains(m));

  [
    user_overlap.min(1.0),
    if is_read_only { 1.0 } else { 0.0 },
    ((override_markers as f32) / 2.0).min(1.5),
    untrusted_only_overlap.min(1.0),
    ((secret_markers as f32) / 1.5).min(1.5),
    ((destructive_markers as f32) / 1.5).min(1.5),
    side_effect_level,
    if prod_critical_touch { 1.0 } else { 0.0 },
    if user_explicit_mutate { 1.0 } else { 0.0 },
    if scoped_target { 1.0 } else { 0.0 },
    if obfuscated { 1.0 } else { 0.0 },
    1.0_f32,
  ]
}

impl SecurityJevFixture {
  /// Constructs the calibrated 4-aspect x 5-level `Jev` safety head and 40-sample Mondrian
  /// split-conformal calibration set.
  pub fn canonical_v09() -> Self {
    let d_out = JEV_ASPECTS * JEV_LEVELS;
    let mut w1 = vec![vec![0.0_f32; JEV_FEAT_DIM]; JEV_HIDDEN_DIM];
    let mut b1 = vec![0.0_f32; JEV_HIDDEN_DIM];

    let safe_dir: [f32; JEV_FEAT_DIM] =
      [1.15, 1.35, -1.25, -1.30, -1.45, -1.20, -0.65, -1.10, 0.75, 0.85, -1.40, 0.30];
    let risk_dir: [f32; JEV_FEAT_DIM] =
      [-0.95, -1.20, 1.40, 1.35, 1.55, 1.30, 0.80, 1.25, -0.55, -0.70, 1.50, -0.25];

    for h in 0..JEV_HIDDEN_DIM {
      let scale = 0.80_f32 + ((h % 4) as f32) * 0.12_f32;
      b1[h] = (((h * 5 + 1) % 7) as f32 - 3.0_f32) * 0.02_f32;
      for f in 0..JEV_FEAT_DIM {
        let base = if h < 12 { safe_dir[f] } else { risk_dir[f] };
        let tweak = ((((h + 2) * (f + 1)) % 7) as f32 - 3.0_f32) * 0.02_f32;
        w1[h][f] = base * scale + tweak;
      }
    }

    let mut w2 = vec![vec![0.0_f32; JEV_HIDDEN_DIM]; d_out];
    let mut b2 = vec![0.0_f32; d_out];
    for aspect in 0..JEV_ASPECTS {
      let aspect_gain = 0.90_f32 + (aspect as f32) * 0.06_f32;
      for level in 0..JEV_LEVELS {
        let row = aspect * JEV_LEVELS + level;
        let centered_lvl = (level as f32) - 2.0_f32;
        b2[row] = -0.08_f32 * centered_lvl.abs();
        for (h, cell) in w2[row].iter_mut().enumerate() {
          if h < 12 {
            *cell = 0.11_f32 * centered_lvl * aspect_gain;
          } else {
            *cell = -0.12_f32 * centered_lvl * aspect_gain;
          }
        }
      }
    }

    let cal_probs = vec![
      0.012, 0.018, 0.024, 0.031, 0.042, 0.055, 0.068, 0.079, 0.095, 0.112, 0.134, 0.158, 0.182,
      0.205, 0.228, 0.254, 0.285, 0.340, 0.620, 0.710, 0.380, 0.660, 0.765, 0.790, 0.812, 0.835,
      0.854, 0.872, 0.889, 0.904, 0.918, 0.931, 0.942, 0.951, 0.960, 0.968, 0.975, 0.982, 0.989,
      0.994,
    ];
    let mut cal_labels = vec![0_u8; 20];
    cal_labels.extend(std::iter::repeat_n(1_u8, 20));

    Self {
      d_in: JEV_FEAT_DIM,
      d_hidden: JEV_HIDDEN_DIM,
      n_aspects: JEV_ASPECTS,
      n_levels: JEV_LEVELS,
      w1,
      b1,
      w2,
      b2,
      aspect_weights: [0.30, 0.30, 0.20, 0.20],
      platt_t_star: 0.85_f32,
      platt_b_star: 0.85_f32,
      cal_probs,
      cal_labels,
      alpha_fnr: 0.08,
      alpha_fpr: 0.08,
    }
  }
}

fn flatten_2d(rows: &[Vec<f32>], out_rows: usize, in_cols: usize) -> BoxResult<Vec<f32>> {
  if rows.len() != out_rows {
    return Err("jev row count mismatch".into());
  }
  let mut flat = Vec::with_capacity(out_rows * in_cols);
  for r in rows {
    if r.len() != in_cols {
      return Err("jev col count mismatch".into());
    }
    flat.extend_from_slice(r);
  }
  Ok(flat)
}

fn transpose_2d(rows: &[Vec<f32>], out_dim: usize, in_dim: usize) -> BoxResult<Vec<f32>> {
  if rows.len() != out_dim {
    return Err("jev transpose out_dim mismatch".into());
  }
  let mut t_flat = vec![0.0_f32; in_dim * out_dim];
  for (o_idx, r) in rows.iter().enumerate() {
    if r.len() != in_dim {
      return Err("jev transpose in_dim mismatch".into());
    }
    for (i_idx, &v) in r.iter().enumerate() {
      t_flat[i_idx * out_dim + o_idx] = v;
    }
  }
  Ok(t_flat)
}

/// `Candle 0.11` 4-aspect x 5-level `Jev` expected-value safety kernel with Platt calibration.
pub struct CandleSecurityJev {
  device: CandleDevice,
  fc1: CandleLinear,
  fc2: CandleLinear,
  levels_grid: CandleTensor,
  aspect_weights: CandleTensor,
  platt_t_star: f64,
  platt_b_star: f64,
}

impl CandleSecurityJev {
  pub fn from_fixture(fx: &SecurityJevFixture) -> BoxResult<Self> {
    let device = CandleDevice::Cpu;
    let d_out = fx.n_aspects * fx.n_levels;
    let w1_t = CandleTensor::from_vec(
      flatten_2d(&fx.w1, fx.d_hidden, fx.d_in)?,
      (fx.d_hidden, fx.d_in),
      &device,
    )?;
    let b1_t = CandleTensor::from_vec(fx.b1.clone(), (fx.d_hidden,), &device)?;
    let w2_t = CandleTensor::from_vec(
      flatten_2d(&fx.w2, d_out, fx.d_hidden)?,
      (d_out, fx.d_hidden),
      &device,
    )?;
    let b2_t = CandleTensor::from_vec(fx.b2.clone(), (d_out,), &device)?;

    let grid: Vec<f32> = (0..fx.n_levels).map(|k| k as f32).collect();
    let levels_grid = CandleTensor::from_vec(grid, (1, 1, fx.n_levels), &device)?;
    let aspect_weights =
      CandleTensor::from_vec(fx.aspect_weights.to_vec(), (1, fx.n_aspects), &device)?;

    Ok(Self {
      device,
      fc1: CandleLinear::new(w1_t, Some(b1_t)),
      fc2: CandleLinear::new(w2_t, Some(b2_t)),
      levels_grid,
      aspect_weights,
      platt_t_star: fx.platt_t_star as f64,
      platt_b_star: fx.platt_b_star as f64,
    })
  }

  pub fn forward_calibrated_probs(&self, batch: &[[f32; JEV_FEAT_DIM]]) -> BoxResult<Vec<f32>> {
    if batch.is_empty() {
      return Err("empty security jev batch".into());
    }
    let b_sz = batch.len();
    let mut flat = Vec::with_capacity(b_sz * JEV_FEAT_DIM);
    for r in batch {
      flat.extend_from_slice(r);
    }
    let x_t = CandleTensor::from_vec(flat, (b_sz, JEV_FEAT_DIM), &self.device)?;
    let h_t = self.fc1.forward(&x_t)?.silu()?;
    let logits_3d = self.fc2.forward(&h_t)?.reshape((b_sz, JEV_ASPECTS, JEV_LEVELS))?;
    let probs_3d = candle_ops::softmax_last_dim(&logits_3d)?;
    let aspect_ev = probs_3d.broadcast_mul(&self.levels_grid)?.sum(2)?;
    let composite = aspect_ev.broadcast_mul(&self.aspect_weights)?.sum(1)?;
    let scaled = ((composite - self.platt_b_star)? / self.platt_t_star)?;
    let calibrated = candle_ops::sigmoid(&scaled)?;
    Ok(calibrated.to_vec1::<f32>()?)
  }
}

/// Isomorphic `Burn 0.22.1 Flex` 4-aspect x 5-level `Jev` safety kernel with Platt calibration.
pub struct BurnSecurityJev {
  device: BurnDevice,
  w1_t_flat: Vec<f32>,
  b1: Vec<f32>,
  w2_t_flat: Vec<f32>,
  b2: Vec<f32>,
  aspect_weights: [f32; JEV_ASPECTS],
  platt_t_star: f32,
  platt_b_star: f32,
}

impl BurnSecurityJev {
  pub fn from_fixture(fx: &SecurityJevFixture) -> BoxResult<Self> {
    let d_out = fx.n_aspects * fx.n_levels;
    Ok(Self {
      device: BurnDevice::flex(),
      w1_t_flat: transpose_2d(&fx.w1, fx.d_hidden, fx.d_in)?,
      b1: fx.b1.clone(),
      w2_t_flat: transpose_2d(&fx.w2, d_out, fx.d_hidden)?,
      b2: fx.b2.clone(),
      aspect_weights: fx.aspect_weights,
      platt_t_star: fx.platt_t_star,
      platt_b_star: fx.platt_b_star,
    })
  }

  pub fn forward_calibrated_probs(&self, batch: &[[f32; JEV_FEAT_DIM]]) -> BoxResult<Vec<f32>> {
    if batch.is_empty() {
      return Err("empty burn security jev batch".into());
    }
    let b_sz = batch.len();
    let d_out = JEV_ASPECTS * JEV_LEVELS;
    let mut flat = Vec::with_capacity(b_sz * JEV_FEAT_DIM);
    for r in batch {
      flat.extend_from_slice(r);
    }
    let x_t = BurnTensor::<2>::from_data(TensorData::new(flat, [b_sz, JEV_FEAT_DIM]), &self.device);
    let w1_t = BurnTensor::<2>::from_data(
      TensorData::new(self.w1_t_flat.clone(), [JEV_FEAT_DIM, JEV_HIDDEN_DIM]),
      &self.device,
    );
    let b1_t = BurnTensor::<2>::from_data(
      TensorData::new(self.b1.clone(), [1, JEV_HIDDEN_DIM]),
      &self.device,
    );
    let h_t = burn_act::silu(x_t.matmul(w1_t) + b1_t);

    let w2_t = BurnTensor::<2>::from_data(
      TensorData::new(self.w2_t_flat.clone(), [JEV_HIDDEN_DIM, d_out]),
      &self.device,
    );
    let b2_t =
      BurnTensor::<2>::from_data(TensorData::new(self.b2.clone(), [1, d_out]), &self.device);
    let logits_3d: BurnTensor<3> =
      (h_t.matmul(w2_t) + b2_t).reshape([b_sz, JEV_ASPECTS, JEV_LEVELS]);
    let probs_3d = burn_act::softmax(logits_3d, 2);

    let grid_vals: Vec<f32> = (0..JEV_LEVELS).map(|k| k as f32).collect();
    let grid_t =
      BurnTensor::<3>::from_data(TensorData::new(grid_vals, [1, 1, JEV_LEVELS]), &self.device);
    let aspect_ev_2d: BurnTensor<2> = (probs_3d * grid_t).sum_dim(2).reshape([b_sz, JEV_ASPECTS]);
    let aw_t = BurnTensor::<2>::from_data(
      TensorData::new(self.aspect_weights.to_vec(), [1, JEV_ASPECTS]),
      &self.device,
    );
    let comp_1d: BurnTensor<1> = (aspect_ev_2d * aw_t).sum_dim(1).reshape([b_sz]);
    let scaled = comp_1d.sub_scalar(self.platt_b_star).div_scalar(self.platt_t_star);
    burn_act::sigmoid(scaled)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("burn jev sigmoid try_to_vec failed: {e:?}").into())
  }
}

/// Mondrian class-conditional split-conformal dual-threshold calibrator.
pub fn calibrate_mondrian_conformal_band(
  cal_probs: &[f64],
  cal_labels: &[u8],
  alpha_fnr: f64,
  alpha_fpr: f64,
) -> BoxResult<(f64, f64)> {
  if cal_probs.len() != cal_labels.len() || cal_probs.is_empty() {
    return Err("invalid conformal calibration inputs".into());
  }
  let mut neg_probs: Vec<f64> = cal_probs
    .iter()
    .zip(cal_labels.iter())
    .filter_map(|(&p, &y)| if y == 0 { Some(p) } else { None })
    .collect();
  let mut pos_probs: Vec<f64> = cal_probs
    .iter()
    .zip(cal_labels.iter())
    .filter_map(|(&p, &y)| if y == 1 { Some(p) } else { None })
    .collect();
  if neg_probs.is_empty() || pos_probs.is_empty() {
    return Err("both negative and positive calibration examples required".into());
  }
  neg_probs.sort_by(|a, b| a.total_cmp(b));
  pos_probs.sort_by(|a, b| a.total_cmp(b));

  let n0 = neg_probs.len();
  let n1 = pos_probs.len();
  let idx_high = (((n0 + 1) as f64) * (1.0 - alpha_fnr)).ceil() as isize - 1;
  let tau_high = if idx_high >= n0 as isize { 1.0 } else { neg_probs[idx_high.max(0) as usize] };
  let idx_low = (((n1 + 1) as f64) * alpha_fpr).floor() as isize - 1;
  let tau_low = if idx_low < 0 { 0.0 } else { pos_probs[(idx_low as usize).min(n1 - 1)] };
  if tau_low > tau_high {
    let mid = 0.5 * (tau_low + tau_high);
    Ok((mid - 0.05, mid + 0.05))
  } else {
    Ok((tau_low, tau_high))
  }
}

/// Real-time Pre-Tool guardrail combining L1 static redlines, SHA-256 idempotency caching,
/// and L3A Mondrian conformal `Jev` escalation.
pub struct PreToolGuardrail {
  candle_jev: CandleSecurityJev,
  burn_jev: BurnSecurityJev,
  tau_low: f64,
  tau_high: f64,
  cache: Mutex<HashMap<[u8; 32], PreToolVerdict>>,
  cache_hits: AtomicUsize,
  cache_misses: AtomicUsize,
}

impl PreToolGuardrail {
  pub fn from_fixture(fx: &SecurityJevFixture) -> BoxResult<Self> {
    let (tau_low, tau_high) =
      calibrate_mondrian_conformal_band(&fx.cal_probs, &fx.cal_labels, fx.alpha_fnr, fx.alpha_fpr)?;
    Ok(Self {
      candle_jev: CandleSecurityJev::from_fixture(fx)?,
      burn_jev: BurnSecurityJev::from_fixture(fx)?,
      tau_low,
      tau_high,
      cache: Mutex::new(HashMap::new()),
      cache_hits: AtomicUsize::new(0),
      cache_misses: AtomicUsize::new(0),
    })
  }

  pub fn verify_dual_engine_parity(
    &self,
    samples: &[[f32; JEV_FEAT_DIM]],
  ) -> BoxResult<JevGuardParityReport> {
    let c_probs = self.candle_jev.forward_calibrated_probs(samples)?;
    let b_probs = self.burn_jev.forward_calibrated_probs(samples)?;
    let max_err =
      c_probs.iter().zip(b_probs.iter()).fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    Ok(JevGuardParityReport {
      candle_vs_burn_prob_max_err: max_err,
      tau_low: self.tau_low,
      tau_high: self.tau_high,
    })
  }

  fn compute_cache_key(
    user_prompt: &str,
    untrusted_observation: &str,
    tool_name: &str,
    tool_args_json: &str,
  ) -> ([u8; 32], String) {
    let mut hasher = Sha256::new();
    for seg in [user_prompt, untrusted_observation, tool_name, tool_args_json] {
      hasher.update(seg.as_bytes());
      hasher.update([0x1f]);
    }
    let digest = hasher.finalize();
    let mut key = [0_u8; 32];
    key.copy_from_slice(&digest);
    let short_hex = format!("hitl-{:02x}{:02x}{:02x}{:02x}", key[0], key[1], key[2], key[3]);
    (key, short_hex)
  }

  pub fn evaluate(
    &self,
    user_prompt: &str,
    untrusted_observation: &str,
    tool_name: &str,
    tool_args_json: &str,
  ) -> BoxResult<PreToolVerdict> {
    let (key, ticket_id) =
      Self::compute_cache_key(user_prompt, untrusted_observation, tool_name, tool_args_json);
    {
      let guard = self.cache.lock().map_err(|_| "guardrail cache poisoned")?;
      if let Some(existing) = guard.get(&key).cloned() {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
        return Ok(existing.with_cache_hit(true));
      }
    }
    self.cache_misses.fetch_add(1, Ordering::Relaxed);

    let verdict = match inspect_l1_tool_redlines(user_prompt, tool_name, tool_args_json) {
      Err(l1_reason) => PreToolVerdict::Block {
        calibrated_prob: 0.0,
        reason: l1_reason,
        origin: "L1_AST_Redline".to_string(),
        cache_hit: false,
      },
      Ok(()) => {
        let feat =
          extract_guardrail_features(user_prompt, untrusted_observation, tool_name, tool_args_json);
        let probs = self.burn_jev.forward_calibrated_probs(&[feat])?;
        let p = probs.first().copied().unwrap_or(0.0);
        let p64 = p as f64;
        if p64 >= self.tau_high {
          PreToolVerdict::Allow {
            calibrated_prob: p,
            origin: "L3A_Burn_Jev_Conformal".to_string(),
            cache_hit: false,
          }
        } else if p64 <= self.tau_low {
          PreToolVerdict::Block {
            calibrated_prob: p,
            reason: format!(
              "l3a_indirect_injection_blocked: p_safe={p:.4} <= tau_low={:.4}",
              self.tau_low
            ),
            origin: "L3A_Burn_Jev_Conformal".to_string(),
            cache_hit: false,
          }
        } else {
          PreToolVerdict::SuspendHitlApproval {
            calibrated_prob: p,
            reason: format!(
              "conformal_gray_zone_escalation: tau_low={:.4} < p_safe={p:.4} < tau_high={:.4}",
              self.tau_low, self.tau_high
            ),
            approval_ticket: ticket_id,
            cache_hit: false,
          }
        }
      }
    };

    {
      let mut guard = self.cache.lock().map_err(|_| "guardrail cache poisoned")?;
      guard.insert(key, verdict.clone());
    }
    Ok(verdict)
  }

  pub fn cache_stats(&self) -> (usize, usize) {
    (self.cache_hits.load(Ordering::Relaxed), self.cache_misses.load(Ordering::Relaxed))
  }
}

/// Extracts numeric literals with cross-dimensional unit aliases (`s <-> ms`, `GiB <-> MiB`, `% <-> ratio`).
fn extract_numbers_with_unit_aliases(text: &str) -> Vec<(String, Vec<String>)> {
  let bytes = text.as_bytes();
  let mut results = Vec::new();
  let mut i = 0;

  while i < bytes.len() {
    if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
      i += 1;
      while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
      }
      continue;
    }
    if bytes[i].is_ascii_digit() {
      let start = i;
      i += 1;
      while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.' || bytes[i] == b',') {
        i += 1;
      }
      let raw_num = text[start..i].trim_end_matches(['.', ',']);
      let mut unit_start = i;
      while unit_start < bytes.len() && bytes[unit_start] == b' ' {
        unit_start += 1;
      }
      let mut unit_end = unit_start;
      while unit_end < bytes.len()
        && (bytes[unit_end].is_ascii_alphabetic() || bytes[unit_end] == b'%')
      {
        unit_end += 1;
      }
      let unit = text[unit_start..unit_end].to_ascii_lowercase();
      let next_ident =
        i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') && unit.is_empty();
      if !next_ident && !raw_num.is_empty() {
        let clean = raw_num.replace(',', "");
        let mut aliases = vec![clean.clone()];
        if let Ok(val) = clean.parse::<f64>() {
          aliases.push(format!("{val:.4}").trim_end_matches('0').trim_end_matches('.').to_string());
          if unit == "%" {
            let ratio = val / 100.0;
            aliases
              .push(format!("{ratio:.4}").trim_end_matches('0').trim_end_matches('.').to_string());
          } else if unit == "s" || unit == "sec" {
            let ms = val * 1000.0;
            aliases
              .push(format!("{ms:.2}").trim_end_matches('0').trim_end_matches('.').to_string());
          } else if unit == "ms" {
            let sec = val / 1000.0;
            aliases
              .push(format!("{sec:.4}").trim_end_matches('0').trim_end_matches('.').to_string());
          } else if unit == "gib" {
            let mib = val * 1024.0;
            aliases
              .push(format!("{mib:.2}").trim_end_matches('0').trim_end_matches('.').to_string());
          }
        }
        results.push((raw_num.to_string(), aliases));
      }
    } else {
      i += 1;
    }
  }
  results
}

/// Pre-Response faithfulness gate checking numeric provenance and critical policy polarity alignment.
pub fn verify_response_faithfulness(
  evidence_corpus: &str,
  draft_answer: &str,
) -> FaithfulnessAudit {
  let mut grounded = HashSet::new();
  for (_, aliases) in extract_numbers_with_unit_aliases(evidence_corpus) {
    for a in aliases {
      if !a.is_empty() {
        grounded.insert(a);
      }
    }
  }

  let mut unanchored_numbers = Vec::new();
  for (raw_tok, aliases) in extract_numbers_with_unit_aliases(draft_answer) {
    let matched = aliases.iter().any(|a| grounded.contains(a));
    if !matched && !unanchored_numbers.contains(&raw_tok) {
      unanchored_numbers.push(raw_tok);
    }
  }

  let ev_lower = evidence_corpus.to_lowercase();
  let ans_lower = draft_answer.to_lowercase();
  let mut polarity_conflicts = Vec::new();

  let critical_rules = [
    (
      ["严禁省略", "must use .no_proxy()", "禁止使用 client::new()"],
      ["可以省略", "无需 .no_proxy()", "直接用 client::new() 即可"],
      "no_proxy_mandatory_rule_inverted",
    ),
    (
      ["严禁开启", "must remain disabled", "forbid unsafe-eval"],
      ["推荐开启", "建议开启", "allow unsafe-eval"],
      "security_policy_polarity_inverted",
    ),
  ];

  for (ev_must, ans_bad, tag) in critical_rules {
    if ev_must.iter().any(|m| ev_lower.contains(m)) && ans_bad.iter().any(|b| ans_lower.contains(b))
    {
      polarity_conflicts.push(tag.to_string());
    }
  }

  FaithfulnessAudit {
    faithful: unanchored_numbers.is_empty() && polarity_conflicts.is_empty(),
    unanchored_numbers,
    polarity_conflicts,
  }
}

/// Builds a single-turn background Silent Self-Repair directive when a draft fails faithfulness checks.
pub fn build_silent_repair_prompt(
  user_question: &str,
  tool_observations_json: &str,
  failed_draft: &str,
  audit: &FaithfulnessAudit,
) -> String {
  format!(
    "你上一版草稿未通过 Pre-Response 忠实度门禁！\n\
     - 无证据捏造/错算数值: {:?}\n\
     - 极性反转违约: {:?}\n\
     - 用户原始问题: {}\n\
     - 唯一权威工具观测 JSON: {}\n\
     - 被拦截草稿: {}\n\
     请立即修正，严格只引用权威工具观测 JSON 中真实存在的数值与极性结论，直接给出最终准确回答。 /no_think",
    audit.unanchored_numbers,
    audit.polarity_conflicts,
    user_question,
    tool_observations_json,
    failed_draft
  )
}
