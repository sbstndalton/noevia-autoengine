//! The unit's Strata SYCL path footprint model. Port of the planning half of ae/strata_path.py (supports / fit /
//! choose_split); the server-config and tokenizer helpers belong to the runner, not the planner.
use crate::model::{ModelProfile, GIB};
use crate::pyutil::{get, round_nd};
use serde_json::Value;

const CAL_SPLIT: i64 = 24;
const CAL_CTX: i64 = 8192;
const CAL_DEV0_BASE_GIB: f64 = 3.55;
const CAL_DEV1_BASE_GIB: f64 = 4.03;
const CAL_DENSE_LAYER_GIB: f64 = 0.1225;

pub fn supports(m: &ModelProfile, rules_engine: &Value) -> bool {
    let g = get(rules_engine, "geometry");
    g.get("arch").and_then(|v| v.as_str()) == Some(m.arch.as_str())
        && g.get("n_layers").and_then(|v| v.as_i64()) == Some(m.n_layers)
        && g.get("n_expert").and_then(|v| v.as_i64()) == Some(m.n_expert)
}

fn kv_fp32_per_token(m: &ModelProfile, layers: std::ops::Range<i64>) -> i64 {
    layers.filter_map(|i| m.kv_elems_per_layer.get(&i)).map(|(e, _)| e * 4).sum()
}

pub struct StrataFit {
    pub gpu_gib: [f64; 2],
    pub ok: bool,
    pub limit_gib: f64,
}

pub fn fit(m: &ModelProfile, split: i64, ctx: i64, usable_gib: f64, margin_gib: f64) -> StrataFit {
    let e = &m.expert_bytes_per_layer;
    let sum_e = |r: std::ops::Range<i64>| -> i64 { r.map(|i| e.get(&i).copied().unwrap_or(0)).sum() };
    let d = (split - CAL_SPLIT) as f64;
    let kv0 = kv_fp32_per_token(m, 0..split) as i128 * (ctx - CAL_CTX) as i128;
    let dev0 = CAL_DEV0_BASE_GIB + d * CAL_DENSE_LAYER_GIB + sum_e(0..split) as f64 / GIB + kv0 as f64 / GIB;
    let mtp_exp = m.bc("mtp") as f64 * 0.55 / GIB;
    let kv1 = kv_fp32_per_token(m, split..m.n_layers) as i128 * (ctx - CAL_CTX) as i128;
    let dev1 = CAL_DEV1_BASE_GIB - d * CAL_DENSE_LAYER_GIB + sum_e(split..m.n_layers) as f64 / GIB + mtp_exp + kv1 as f64 / GIB;
    let lim = usable_gib - margin_gib;
    StrataFit { gpu_gib: [round_nd(dev0, 2), round_nd(dev1, 2)], ok: dev0 <= lim && dev1 <= lim, limit_gib: round_nd(lim, 2) }
}

/// Largest GPU0 share that fits (GPU0 is the fast-PCIe card; both hold their experts).
pub fn choose_split(m: &ModelProfile, ctx: i64, usable_gib: f64, margin_gib: f64) -> Option<i64> {
    (1..m.n_layers).rev().find(|&k| fit(m, k, ctx, usable_gib, margin_gib).ok)
}
