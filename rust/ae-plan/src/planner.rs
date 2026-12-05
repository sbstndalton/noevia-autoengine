//! Planner: engine + placement for a GGUF on this hardware, from measured rules, then <= 3 candidates.
//! Port of ae/planner.py. Configs are JSON objects (the same dicts the Python planner builds and the runner reads).
use crate::ceilings::{ceiling, Placement};
use crate::model::{ModelProfile, GIB};
use crate::probe::Hardware;
use crate::pyutil::{as_f64, as_int, get, int, json_dumps_sorted, num, py_eq, py_repr, round_nd, truthy};
use crate::rules::{model_class, Rules};
use crate::strata_path;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

pub const DEFAULT_MODELS_ROOT: &str = "/srv/noevia-models";

/// The models directory (AE_MODELS_ROOT overrides it; the tests build a throw-away tree).
pub fn models_root() -> String {
    std::env::var("AE_MODELS_ROOT").unwrap_or_else(|_| DEFAULT_MODELS_ROOT.to_string())
}

pub fn kv_bytes_per_elem(t: &str) -> f64 {
    match t {
        "f16" | "bf16" => 2.0,
        "q8_0" => 34.0 / 32.0,
        "q4_0" => 18.0 / 32.0,
        "f32" => 4.0,
        _ => 2.0,
    }
}

// ------------------------------------------------------------------ config

pub fn config_id(cfg: &Value) -> String {
    let mut c = Map::new();
    for (k, v) in cfg.as_object().unwrap() {
        if !matches!(k.as_str(), "label" | "why" | "predicted" | "start") {
            c.insert(k.clone(), v.clone());
        }
    }
    let h = Sha256::digest(json_dumps_sorted(&Value::Object(c)).as_bytes());
    let hex: String = h.iter().map(|b| format!("{:02x}", b)).collect();
    hex[..12].to_string()
}

/// `env` starts with AE_LOAD_HYGIENE=1 (council r2 item 2): no MAP_POPULATE of the whole file, and file pages dropped
/// after each tensor is copied out of the mapping (GPU uploads, CPU_REPACK experts).
pub fn base_config(_m: &ModelProfile, gguf_rel: &str, ctx: i64, rules: &Rules) -> Value {
    let mut cfg = json!({
        "engine": "llamacpp", "image": rules.fact_s("baseline_image", "prod"), "gguf": gguf_rel,
        "devices": [0], "split_mode": "none", "tensor_split": null, "n_cpu_moe": 0,
        "ctx": ctx, "ubatch": 1024, "batch": 2048, "fa": true, "kv_type": "f16", "kv_offload": true,
        "spec": null, "threads": null, "no_warmup": false, "mem_limit_gb": null, "env": {"AE_LOAD_HYGIENE": "1"}
    });
    // council r5 item 3: --spec-draft-n-ubatch for the draft context, per model (rules facts.draft_ubatch_by_model);
    // absent = today's argv and plans. Only meaningful with a separate-file draft: enumerate_variants drops it otherwise.
    let by_model = rules.fact("draft_ubatch_by_model", json!({}));
    let dub = get(&by_model, &model_key(gguf_rel));
    if truthy(dub) {
        set(&mut cfg, "draft_ubatch", json!(as_int(dub).unwrap_or(0)));
    }
    cfg
}

fn set(c: &mut Value, k: &str, v: Value) {
    c.as_object_mut().unwrap().insert(k.to_string(), v);
}

/// dict(cfg, k=v, ...) on a copy
fn with(cfg: &Value, kv: Vec<(&str, Value)>) -> Value {
    let mut c = cfg.clone();
    for (k, v) in kv {
        set(&mut c, k, v);
    }
    c
}

fn cfg_str<'a>(c: &'a Value, k: &str) -> &'a str {
    get(c, k).as_str().unwrap_or("")
}

fn devices(c: &Value) -> Vec<usize> {
    get(c, "devices").as_array().map(|a| a.iter().map(|x| as_int(x).unwrap_or(0) as usize).collect()).unwrap_or_default()
}

fn tensor_split(c: &Value) -> Option<Vec<f64>> {
    match get(c, "tensor_split") {
        Value::Array(a) if !a.is_empty() => Some(a.iter().map(|x| as_f64(x).unwrap_or(0.0)).collect()),
        _ => None,
    }
}

fn n_cpu_moe(c: &Value) -> i64 {
    as_int(get(c, "n_cpu_moe")).unwrap_or(0)
}

// SSD expert tier (our llama.cpp build with the ported InferSSD sink, ITERATIONS 020a/025c/025d): every routed expert
// lives on the host (RAM page cache + NVMe) and the tier caches hot experts in the VRAM left after the dense weights.
pub const SSD_SINK: &str = "inferssd-sink";
pub const SSD_ALIAS_TSV: &str = "{ssd_alias_tsv}";
pub const SSD_CLASS: &str = "moe-ssd-tiered";

pub fn is_ssd_tier(cfg: &Value) -> bool {
    get(cfg, "tiered_by").as_str() == Some(SSD_SINK)
}

/// Observation / lever class of a config: the SSD tier is its own memory regime (moe-ssd-tiered).
pub fn config_class(m: &ModelProfile, cfg: &Value, kv_ram: bool) -> &'static str {
    if is_ssd_tier(cfg) {
        return SSD_CLASS;
    }
    model_class(m.is_moe(), devices(cfg).len(), n_cpu_moe(cfg) != 0 || kv_ram)
}

/// Index of the card holding the draft head: `--spec-draft-device SYCLk` in extra_args, else the last card.
fn draft_device(cfg: &Value, n: usize) -> usize {
    let args: Vec<String> = get(cfg, "extra_args").as_array().map(|a| a.iter().map(crate::pyutil::py_str).collect()).unwrap_or_default();
    for i in 0..args.len().saturating_sub(1) {
        let d = &args[i + 1];
        if args[i] == "--spec-draft-device" && d.starts_with("SYCL") && d.len() > 4 && d[4..].chars().all(|c| c.is_ascii_digit()) {
            if let Ok(k) = d[4..].parse::<usize>() {
                if k < n {
                    return k;
                }
            }
        }
    }
    n - 1
}

/// ae/store.py model_key: shard-less basename + 6 hex of sha256(gguf_rel).
pub fn model_key(gguf_rel: &str) -> String {
    use std::sync::OnceLock;
    static SHARD: OnceLock<Regex> = OnceLock::new();
    static BAD: OnceLock<Regex> = OnceLock::new();
    let base = Path::new(gguf_rel).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let base = SHARD.get_or_init(|| Regex::new(r"-0000\d-of-0000\d").unwrap()).replace_all(&base, "").into_owned();
    let base = base.strip_suffix(".gguf").unwrap_or(&base).to_string();
    let h = Sha256::digest(gguf_rel.as_bytes());
    let hex: String = h.iter().map(|b| format!("{:02x}", b)).collect();
    let clean = BAD.get_or_init(|| Regex::new(r"[^A-Za-z0-9_.-]").unwrap()).replace_all(&base, "_").into_owned();
    format!("{}-{}", clean, &hex[..6])
}

pub fn tier_key(gguf: &str, image_ref: &str, cfg: &Value) -> String {
    format!("{}|{}|{}", model_key(gguf), image_ref, if truthy(get(cfg, "spec")) { "head" } else { "nohead" })
}

/// --ssd-vram-budget / --ssd-vram-budget-pinned = learned free VRAM - margin (default 1.5 GiB per card; GPU0 keeps at
/// least the largest learned compute buffer of the model + 512 MiB, 025e); empty if not learned yet.
pub fn tier_budget_args(rules: &Rules, gguf: &str, image_ref: &str, cfg: &Value, geom: Option<&str>) -> Vec<String> {
    let tbl = rules.fact("ssd_tier_free_mib", json!({}));
    let f = get(&tbl, &tier_key(gguf, image_ref, cfg));
    if !truthy(f) {
        return vec![];
    }
    let margin = rules.fact_f("ssd_tier_margin_mib", 1536.0) as i64;
    let learned: Vec<f64> = rules.buffers().iter()
        .filter(|b| geom.is_some() && get(b, "geom").as_str() == geom)
        .map(|b| as_f64(get(b, "compute_mib_max")).unwrap_or(0.0))
        .collect();
    let lmax = learned.iter().cloned().fold(0.0f64, f64::max);
    let margin0 = margin.max(lmax as i64 + 512);
    let b0 = (as_int(get(f, "dev0")).unwrap_or(0) - margin0).max(0);
    let b1 = (as_int(get(f, "dev1")).unwrap_or(0) - margin).max(0);
    vec!["--ssd-vram-budget".into(), (b0 * (1 << 20)).to_string(), "--ssd-vram-budget-pinned".into(), (b1 * (1 << 20)).to_string()]
}

// ------------------------------------------------------------------ placement / fit

#[derive(Clone, Debug)]
pub struct PerGpu {
    pub gpu: usize,
    pub weights: i64,
    pub experts: i64,
    pub kv: i64,
    pub compute: i64,
    pub total: i64,
    pub usable: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Fit {
    pub ok: bool,
    pub per_gpu: Vec<PerGpu>,
    pub cpu_expert_bytes: i64,
    pub ram_budget: i64,
    pub nvme_bytes: i64,
    pub reasons: Vec<String>,
}

/// The draft context's ubatch when it is set and a separate-file draft (a head GGUF) runs, else 0.
fn draft_ubatch_of(cfg: &Value) -> i64 {
    if truthy(get(get(cfg, "spec"), "model")) { as_int(get(cfg, "draft_ubatch")).unwrap_or(0) } else { 0 }
}

/// Compute term of the draft card with `draft_ubatch` set (council r5 item 3; see ae/planner.py draft_compute_bytes).
/// Without `draft_ubatch` the term is `cb` unchanged.
fn draft_compute_bytes(rules: &Rules, cfg: &Value, ubatch: i64, cb: i64) -> i64 {
    let dub = draft_ubatch_of(cfg);
    if dub == 0 {
        return cb;
    }
    let per = rules.fact_f("draft_compute_mib_per_ubatch_token", 1.31);
    let mib = (1u64 << 20) as f64;
    (cb + (per * (dub - ubatch) as f64 * mib) as i64).max((per * dub as f64 * mib) as i64)
}

pub fn compute_buffer_bytes(rules: &Rules, ubatch: i64, geom: Option<&str>) -> i64 {
    let bufs = rules.buffers();
    let own: Vec<f64> = bufs
        .iter()
        .filter(|b| geom.map_or(false, |g| !g.is_empty() && get(b, "geom").as_str() == Some(g)) && truthy(get(b, "ubatch")))
        .map(|b| as_f64(get(b, "compute_mib_max")).unwrap_or(0.0) * ubatch as f64 / as_f64(get(b, "ubatch")).unwrap_or(1.0))
        .collect();
    if !own.is_empty() {
        let mx = own.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        return (mx * 1.1 * (1u64 << 20) as f64) as i64;
    }
    let seen: Vec<f64> = bufs
        .iter()
        .filter(|b| as_f64(get(b, "ubatch")) == Some(ubatch as f64) && !truthy(get(b, "geom")))
        .map(|b| as_f64(get(b, "compute_mib_max")).unwrap_or(0.0))
        .collect();
    if !seen.is_empty() {
        let mx = seen.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        return (mx * 1.1 * (1u64 << 20) as f64) as i64;
    }
    let base = rules.fact_f("compute_buffer_base_gib", 0.35);
    let per = rules.fact_f("compute_buffer_gib_per_1024_ubatch", 0.35);
    ((base + per * ubatch as f64 / 1024.0) * GIB) as i64
}

pub fn usable_vram(rules: &Rules, hw: &Hardware, i: usize, tiered: bool) -> i64 {
    // a device the hardware document does not have (a two-card config on a one-card host)
    let Some(g) = hw.gpus.get(i) else { return 0 };
    let mut usable = rules.fact_f("vram_usable_gib", 15.92) * GIB;
    usable = usable.min(g.vram_bytes as f64);
    let margin = if tiered { rules.fact_f("tiered_vram_margin_gib", 1.5) } else { rules.fact_f("vram_margin_gib", 0.5) };
    (usable - margin * GIB) as i64
}

pub fn ram_budget(rules: &Rules, hw: &Hardware) -> i64 {
    let reserve = rules.fact_f("ram_reserve_gb", 18.0) * 1e9;
    let resident = rules.fact_f("resident_services_gb", 13.0) * 1e9;
    let cap = rules.fact_f("ram_tier_cap_gb", 31.0) * 1e9;
    (cap.min(hw.ram_total as f64 - reserve - resident)).max(0.0) as i64
}

/// llama.cpp -sm layer: block i goes to the first device whose cumulative split share reaches i/(n_layers+1).
pub fn layer_device(i: i64, n_layers: i64, ts: &Option<Vec<f64>>, n_dev: usize) -> usize {
    if n_dev == 1 {
        return 0;
    }
    let ones = vec![1.0; n_dev];
    let ts = ts.as_ref().unwrap_or(&ones);
    let tot: f64 = ts.iter().sum();
    let mut cum = 0.0;
    let x = i as f64 / (n_layers + 1) as f64;
    for (d, w) in ts.iter().enumerate() {
        cum += w / tot;
        if x <= cum + 1e-9 {
            return d;
        }
    }
    n_dev - 1
}

/// -ts that puts exactly blocks [0, n0) on GPU0 and the rest + output on GPU1.
pub fn ts_for_blocks(n0: i64, n_layers: i64) -> Value {
    json!([2 * n0 - 1, 2 * (n_layers + 1) - (2 * n0 - 1)])
}

pub fn placement(m: &ModelProfile, hw: &Hardware, cfg: &Value, rules: &Rules) -> (Placement, Fit) {
    let devs = devices(cfg);
    let n = devs.len();
    let l = m.n_layers;
    let tensor_mode = n > 1 && cfg_str(cfg, "split_mode") == "tensor";
    let ts = tensor_split(cfg);
    let kv_type = match get(cfg, "kv_type") { Value::String(s) => s.as_str(), _ => "f16" };
    let kvb = kv_bytes_per_elem(kv_type);
    let ncm = n_cpu_moe(cfg);
    let ctx = as_int(get(cfg, "ctx")).unwrap_or(0);
    let mut w = vec![0i64; n];
    let mut ew = vec![0i64; n];
    let mut kv = vec![0i64; n];
    let mut cpu_exp = 0i64;
    let ssd = is_ssd_tier(cfg);
    for i in 0..l {
        let mut lb = m.layer_bytes.get(&i).copied().unwrap_or(0);
        let mut eb = m.expert_bytes_per_layer.get(&i).copied().unwrap_or(0);
        if ssd || i < ncm {
            cpu_exp += eb;
            lb -= eb;
            eb = 0;
        }
        let mut layer_kv = 0i64;
        if let Some((elems, swa)) = m.kv_elems_per_layer.get(&i) {
            let toks = if *swa && m.swa_window != 0 { ctx.min(m.swa_window) } else { ctx };
            layer_kv = (*elems as f64 * kvb * toks as f64) as i64;
        }
        if tensor_mode {
            let share: Vec<f64> = match &ts {
                Some(t) => { let s: f64 = t.iter().sum(); t.iter().map(|x| x / s).collect() }
                None => vec![1.0 / n as f64; n],
            };
            for d in 0..n {
                w[d] += (lb as f64 * share[d]) as i64;
                ew[d] += (eb as f64 * share[d]) as i64;
                kv[d] += (layer_kv as f64 * share[d]) as i64;
            }
        } else {
            let d = layer_device(i, l, &ts, n);
            w[d] += lb;
            ew[d] += eb;
            kv[d] += layer_kv;
        }
    }
    let out = if m.tied_output { m.bc("embed") } else { m.bc("output") };
    let mut unread = vec![0i64; n];
    if tensor_mode {
        for d in 0..n {
            w[d] += out / n as i64;
        }
    } else {
        w[n - 1] += out;
    }
    let sp = get(cfg, "spec");
    let sp_type = get(sp, "type").as_str().unwrap_or("");
    let dd = draft_device(cfg, n);
    if sp_type == "draft-mtp" && !truthy(get(sp, "model")) {
        let mtp = m.bc("mtp");
        w[dd] += mtp;
        unread[dd] += mtp;
    } else if truthy(get(sp, "bytes")) {
        let b = as_int(get(sp, "bytes")).unwrap_or(0);
        w[dd] += b;
        unread[dd] += b;
    }
    let gpu0w = truthy(get(cfg, "gpu0w_gpu1kv"));
    if gpu0w && n == 2 {
        let (sw, se, sk): (i64, i64, i64) = (w.iter().sum(), ew.iter().sum(), kv.iter().sum());
        w = vec![sw, 0];
        ew = vec![se, 0];
        kv = vec![0, sk];
    }
    let kv_offload = match get(cfg, "kv_offload") { Value::Null => true, v => truthy(v) };
    let kv_ram = !kv_offload;
    if kv_ram {
        kv = vec![0; n];
    }
    let mut pl = Placement {
        gpu_bytes: w.clone(),
        gpu_expert_bytes: ew.clone(),
        cpu_expert_bytes: cpu_exp,
        nvme_expert_bytes: 0,
        kv_tier_ram: kv_ram,
        kv_bytes: kv.iter().sum(),
        parallel: tensor_mode,
        gpu_unread_bytes: unread,
    };
    let mut fit = Fit { ok: true, cpu_expert_bytes: cpu_exp, ram_budget: ram_budget(rules, hw), ..Default::default() };
    let ubatch = as_int(get(cfg, "ubatch")).unwrap_or(0);
    let cb = compute_buffer_bytes(rules, ubatch, Some(&m.geometry()));
    let cbd = draft_compute_bytes(rules, cfg, ubatch, cb);
    for d in 0..n {
        let gi = devs[d];
        let cbg = if d == dd { cbd } else { cb };
        let tot = w[d] + kv[d] + if !(gpu0w && d == 0) { cbg } else { 0 };
        let u = usable_vram(rules, hw, gi, ncm != 0 || ssd);
        fit.per_gpu.push(PerGpu { gpu: gi, weights: w[d], experts: ew[d], kv: kv[d], compute: cbg, total: tot, usable: u });
        if tot > u {
            fit.ok = false;
            fit.reasons.push(format!("gpu{} needs {:.2} GiB > usable {:.2} GiB", gi, tot as f64 / GIB, u as f64 / GIB));
        }
    }
    if cpu_exp > fit.ram_budget {
        fit.nvme_bytes = cpu_exp - fit.ram_budget;
        pl.nvme_expert_bytes = fit.nvme_bytes;
        pl.cpu_expert_bytes = fit.ram_budget;
        fit.reasons.push(format!(
            "CPU experts {:.1} GB exceed RAM budget {:.1} GB: {:.1} GB stream from NVMe",
            cpu_exp as f64 / 1e9, fit.ram_budget as f64 / 1e9, fit.nvme_bytes as f64 / 1e9
        ));
    }
    (pl, fit)
}

// ------------------------------------------------------------------ prediction

pub fn split_label(cfg: &Value) -> String {
    if devices(cfg).len() == 1 { "none".into() } else { cfg_str(cfg, "split_mode").to_string() }
}

fn r(x: f64, nd: usize) -> Value {
    num(round_nd(x, nd))
}

pub struct Predicted {
    pub fit_ok: bool,
    pub nvme_gb: f64,
    pub latency_s: f64,
    pub value: Value,
}

pub fn predict(m: &ModelProfile, hw: &Hardware, cfg: &Value, rules: &Rules) -> Predicted {
    let (pl, mut fit) = placement(m, hw, cfg, rules);
    let engine = cfg_str(cfg, "engine");
    if engine.starts_with("strata") {
        let ls = as_int(get(cfg, "layer_split")).unwrap_or(0);
        let sf = strata_path::fit(m, ls, as_int(get(cfg, "ctx")).unwrap_or(0), rules.fact_f("vram_usable_gib", 15.66), rules.fact_f("vram_margin_gib", 0.4));
        fit.ok = sf.ok;
        fit.reasons = if sf.ok {
            vec![]
        } else {
            vec![format!("strata footprint {} GiB > {}", py_repr(&json!([sf.gpu_gib[0], sf.gpu_gib[1]])), crate::pyutil::f64_repr(sf.limit_gib))]
        };
        for (g, gib) in fit.per_gpu.iter_mut().zip(sf.gpu_gib.iter()) {
            g.total = (gib * GIB) as i64;
        }
    }
    let cls = config_class(m, cfg, pl.kv_tier_ram);
    let ctx_fill = rules.fact_i("workload_ctx_fill", 4096);
    let ubatch = as_int(get(cfg, "ubatch")).unwrap_or(0);
    let c = ceiling(m, hw, &pl, ctx_fill, ubatch, kv_bytes_per_elem(cfg_str(cfg, "kv_type")));
    let split = split_label(cfg);
    let image = cfg_str(cfg, "image");
    let geom = m.geometry();
    let (eff_tg, basis_tg) = rules.efficiency("tg", cls, engine, image, &split, Some(&geom));
    let (eff_pp, basis_pp) = rules.efficiency("pp", cls, engine, image, &split, Some(&geom));
    let mut overhead_ms = 0.0;
    if split == "tensor" {
        overhead_ms = m.n_layers as f64 * rules.fact_f("tensor_sync_ms_per_layer", 0.3);
    }
    let t_tok = if c.decode_tps != 0.0 { (1e3 / c.decode_tps) / eff_tg + overhead_ms } else { f64::INFINITY };
    let mut tg = 1e3 / t_tok;
    let mut pp = c.prefill_tps * eff_pp;
    let mut gains = Map::new();
    let spec = get(cfg, "spec");
    if truthy(spec) {
        let lever = format!("spec:{}", crate::pyutil::py_str(get(spec, "type")));
        let (g_tg, n_tg) = rules.lever_gain(&lever, cls, engine, "tg");
        let (g_pp, _) = rules.lever_gain(&lever, cls, engine, "pp");
        tg *= g_tg;
        pp *= g_pp;
        gains.insert(lever, json!({"tg": g_tg, "pp": g_pp, "n": n_tg}));
    }
    if truthy(get(get(cfg, "env"), "LLAMA_MTP_DRAFT_VOCAB")) && truthy(spec) {
        let (mut g, _) = rules.lever_gain("feat:mtp_trim", cls, engine, "tg");
        if g == 1.0 {
            g = rules.fact_f("mtp_trim_gain", 1.163);
        }
        tg *= g;
        gains.insert("feat:mtp_trim".into(), json!({"tg": g}));
    }
    let kvt = get(cfg, "kv_type");
    if !matches!(kvt.as_str(), Some("f16") | Some("bf16")) {
        let key = format!("kv:{}", crate::pyutil::py_str(kvt));
        let (g, _) = rules.lever_gain(&key, cls, engine, "tg");
        tg *= g;
        gains.insert(key, json!({"tg": g}));
    }
    let wl = rules.fact("workload", json!({"prompt": 4096, "gen": 512}));
    let latency = as_f64(get(&wl, "prompt")).unwrap() / pp.max(1e-9) + as_f64(get(&wl, "gen")).unwrap() / tg.max(1e-9);
    let ms: Map<String, Value> = c.decode_ms_by_tier.iter().map(|(k, v)| (k.clone(), r(*v, 3))).collect();
    let value = json!({
        "cls": cls, "split": split, "fit": fit.ok, "fit_reasons": fit.reasons,
        "per_gpu_gib": fit.per_gpu.iter().map(|g| r(g.total as f64 / GIB, 2)).collect::<Vec<_>>(),
        "cpu_expert_gb": r(fit.cpu_expert_bytes as f64 / 1e9, 2), "nvme_gb": r(fit.nvme_bytes as f64 / 1e9, 2),
        "ceiling": {"tg": r(c.decode_tps, 2), "pp": r(c.prefill_tps, 1), "bound": c.bound, "ms": ms},
        "eff": {"tg": r(eff_tg, 3), "tg_basis": basis_tg, "pp": r(eff_pp, 3), "pp_basis": basis_pp},
        "overhead_ms": r(overhead_ms, 2), "gains": gains,
        "tg": r(tg, 2), "pp": r(pp, 1), "latency_s": r(latency, 2)
    });
    let latency_s = as_f64(&value["latency_s"]).unwrap();
    Predicted { fit_ok: fit.ok, nvme_gb: as_f64(&value["nvme_gb"]).unwrap(), latency_s, value }
}

// ------------------------------------------------------------------ variant enumeration

/// One card (a single-GPU hardware document, e.g. production on GPU0 only): the experts of the first n_cpu_moe
/// blocks live in RAM, the smallest n_cpu_moe that fits. KV moves to RAM only when every expert in RAM still does not
/// fit (owner rule: KV to RAM before quantising); the ctx is never lowered.
fn tiered_one_card(m: &ModelProfile, hw: &Hardware, cfg: &Value, rules: &Rules) -> Option<Value> {
    for kv_offload in [true, false] {
        let mut c = with(cfg, vec![("devices", json!([0])), ("split_mode", json!("none")), ("tensor_split", Value::Null),
            ("kv_offload", json!(kv_offload))]);
        for ncm in 1..=m.n_layers {
            set(&mut c, "n_cpu_moe", int(ncm));
            if placement(m, hw, &c, rules).1.ok {
                return Some(c);
            }
        }
    }
    None
}

/// Both cards, layer split. The slow-PCIe card (GPU1) takes the LAST blocks fully resident; GPU0 takes the rest
/// with as many expert layers as fit; experts of the first n_cpu_moe blocks live in RAM. One card: tiered_one_card.
fn tiered_layout(m: &ModelProfile, hw: &Hardware, cfg: &Value, rules: &Rules) -> Option<Value> {
    if hw.gpus.len() < 2 {
        return tiered_one_card(m, hw, cfg, rules);
    }
    let l = m.n_layers;
    let mut c = with(cfg, vec![("devices", json!([0, 1])), ("split_mode", json!("layer"))]);
    let mut best: Option<i64> = None;
    let mut n0 = l - 1;
    while n0 > 0 {
        set(&mut c, "tensor_split", ts_for_blocks(n0, l));
        set(&mut c, "n_cpu_moe", int(n0));
        let (_, fit) = placement(m, hw, &c, rules);
        if fit.per_gpu[1].total > fit.per_gpu[1].usable {
            break;
        }
        if fit.per_gpu[0].total <= fit.per_gpu[0].usable {
            best = Some(n0);
        } else {
            break;
        }
        n0 -= 1;
    }
    let n0 = best?;
    set(&mut c, "tensor_split", ts_for_blocks(n0, l));
    let mut ncm = n0;
    while ncm > 0 {
        set(&mut c, "n_cpu_moe", int(ncm - 1));
        let (_, fit) = placement(m, hw, &c, rules);
        if fit.per_gpu[0].total > fit.per_gpu[0].usable {
            break;
        }
        ncm -= 1;
    }
    set(&mut c, "n_cpu_moe", int(ncm));
    if ncm == 0 {
        return None;
    }
    Some(c)
}

/// Two cards, everything in VRAM. -ts biased to GPU0: the largest share that still leaves GPU1 headroom.
fn balanced_split(m: &ModelProfile, hw: &Hardware, cfg: &Value, rules: &Rules, mode: &str) -> Option<Value> {
    let l = m.n_layers;
    let mut c = with(cfg, vec![("devices", json!([0, 1])), ("split_mode", json!(mode))]);
    let bias = rules.fact_f("ts_bias_gpu0", 0.55);
    if mode == "tensor" {
        for s0 in [50i64, 55, 60] {
            set(&mut c, "tensor_split", if s0 != 50 { json!([s0, 100 - s0]) } else { Value::Null });
            if placement(m, hw, &c, rules).1.ok {
                return Some(c);
            }
        }
        return None;
    }
    let mut best: Option<i64> = None;
    let mut n0 = l;
    while n0 > 0 {
        set(&mut c, "tensor_split", ts_for_blocks(n0, l));
        let (_, fit) = placement(m, hw, &c, rules);
        if fit.ok {
            let share = n0 as f64 / (l + 1) as f64;
            if best.map_or(true, |b| (share - bias).abs() < (b as f64 / (l + 1) as f64 - bias).abs()) {
                best = Some(n0);
            }
        }
        n0 -= 1;
    }
    let best = best?;
    set(&mut c, "tensor_split", ts_for_blocks(best, l));
    Some(c)
}

/// glob.glob(dir/<*>/.../*.gguf) with `depth` path components below `dir` (hidden names skipped like glob does).
fn glob_gguf(dir: &str, depth: usize) -> Vec<String> {
    fn visible_children(d: &str) -> Vec<(String, bool)> {
        let Ok(rd) = std::fs::read_dir(d) else { return vec![] };
        rd.filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with('.') { return None; }
                let is_dir = Path::new(d).join(&n).is_dir();
                Some((n, is_dir))
            })
            .collect()
    }
    let mut level = vec![dir.to_string()];
    for _ in 0..depth.saturating_sub(1) {
        let mut next = Vec::new();
        for d in &level {
            for (n, is_dir) in visible_children(d) {
                if is_dir {
                    next.push(format!("{}/{}", d, n));
                }
            }
        }
        level = next;
    }
    let mut out = Vec::new();
    for d in &level {
        for (n, _) in visible_children(d) {
            if n.ends_with(".gguf") {
                out.push(format!("{}/{}", d, n));
            }
        }
    }
    out
}

fn norm_key(t: &str) -> String {
    use std::sync::OnceLock;
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[_.\s]+").unwrap()).replace_all(t, "-").into_owned()
}

fn first_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Draft heads for speculative decoding: the model's own MTP/NextN layers, a sibling MTP / EAGLE3 / DFlash / DSpark
/// drafter GGUF next to the model (or under candidates/), and n-gram lookup for code models.
pub fn discover_drafts(m: &ModelProfile, gguf_rel: &str, rules: &Rules) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    if m.has_mtp() {
        out.push(json!({"type": "draft-mtp", "n_max": rules.fact("mtp_draft_n", json!(3))}));
    }
    let root = models_root();
    let full = format!("{}/{}", root, gguf_rel);
    let d = Path::new(&full).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let basename = Path::new(gguf_rel).file_name().unwrap().to_string_lossy().into_owned();
    let re_base = Regex::new(r"(?i)(-UD)?-(I?Q\d|Q\d|BF16|F16).*$").unwrap();
    let base = re_base.replace_all(&basename, "").to_lowercase();
    let mut cands: Vec<String> = Vec::new();
    cands.extend(glob_gguf(&d, 1));
    cands.extend(glob_gguf(&d, 2));
    let cr = format!("{}/candidates", root);
    cands.extend(glob_gguf(&cr, 2));
    cands.extend(glob_gguf(&cr, 3));
    cands.extend(glob_gguf(&cr, 4));
    let set_: BTreeSet<String> = cands.into_iter().collect();
    let re_stem = Regex::new(r"^(mtp-)|(\.eagle3.*|-speculator.*|-dflash.*|-dspark.*|\.gguf)$").unwrap();
    let abs_model = normalize_path(&full);
    for f in set_ {
        let n = Path::new(&f).file_name().unwrap().to_string_lossy().to_lowercase();
        if normalize_path(&f) == abs_model {
            continue;
        }
        let same_dir = Path::new(&f).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default() == d;
        let kind = if n.starts_with("mtp-") { "draft-mtp" } else if n.contains("eagle3") { "draft-eagle3" }
            else if n.contains("dflash") { "draft-dflash" } else if n.contains("dspark") { "draft-dspark" } else { continue };
        let stem = re_stem.replace_all(&n, "").into_owned();
        let (key_b, key_n, key_s) = (first_chars(&norm_key(&base), 11), norm_key(&n), first_chars(&norm_key(&stem), 11));
        if same_dir || (!key_b.is_empty() && key_n.contains(&key_b)) || (!key_s.is_empty() && norm_key(&base).contains(&key_s)) {
            let n_max = if kind == "draft-mtp" { rules.fact("mtp_attached_draft_n", json!(2)) }
                else if kind == "draft-dflash" { rules.fact("dflash_draft_n", json!(15)) } else { json!(6) };
            let rel = f.strip_prefix(&format!("{}/", root)).unwrap_or(&f).to_string();
            out.push(json!({"type": kind, "model": rel, "n_max": n_max, "bytes": std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0)}));
        }
    }
    if out.is_empty() && Regex::new(r"(?i)coder|code").unwrap().is_match(gguf_rel) {
        out.push(json!({"type": "ngram-simple", "size_m": rules.fact("ngram_size_m", json!(8))}));
    }
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut uniq = Vec::new();
    for x in out {
        let k = (crate::pyutil::py_str(get(&x, "type")), py_repr(get(&x, "model")));
        if seen.insert(k) {
            uniq.push(x);
        }
    }
    uniq
}

/// os.path.abspath (lexical)
fn normalize_path(p: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in p.split('/') {
        match c {
            "" | "." => {}
            ".." => { parts.pop(); }
            c => parts.push(c),
        }
    }
    format!("/{}", parts.join("/"))
}

fn mem_limit(rules: &Rules, cpu_expert_bytes: i64, host: i64) -> Value {
    let cap = rules.fact_f("ram_tier_cap_gb", 31.0);
    let head = rules.fact_f("ram_tier_headroom_gb", 3.0);
    int((cap.min((cpu_expert_bytes + host) as f64 / 1e9 + head) + 0.999) as i64)
}

fn merge_env(cfg: &Value, k: &str, v: Value) -> Value {
    let mut env = match get(cfg, "env") { Value::Object(o) => o.clone(), _ => Map::new() };
    env.insert(k.to_string(), v);
    Value::Object(env)
}

/// Tensor-split env: GGML_SYCL_DEV2DEV_MEMCPY=2 plus the image's own `tensor_env` (e.g. SYCL_ENABLE_DEFAULT_CONTEXTS=0, 017b).
fn tensor_env(cfg: &Value, info: &Value) -> Value {
    let mut env = merge_env(cfg, "GGML_SYCL_DEV2DEV_MEMCPY", json!("2"));
    if let (Value::Object(e), Value::Object(extra)) = (&mut env, get(info, "tensor_env")) {
        for (k, v) in extra {
            e.insert(k.clone(), v.clone());
        }
    }
    env
}

/// An SSD-tier image that only serves the ssd-tier layout (it is not the default build yet: goal 3).
pub fn ssd_only_image(info: &Value) -> bool {
    truthy(get(get(info, "features"), "ssd_tier")) && truthy(get(info, "ssd_tier_only"))
}

/// The measured best config for a MoE that does not fit VRAM (ITERATIONS 025d, 13.96 t/s @4K on Flash-Next IQ3_XXS):
/// every routed expert on the SSD sink, dense weights -sm layer biased to GPU0, the attached MTP head on GPU0 with
/// verify batches through the sink (union).
fn ssd_tier_variants(m: &ModelProfile, hw: &Hardware, base: &Value, img: &str, info: &Value, specs: &[Value], gguf_rel: &str, rules: &Rules) -> Vec<Value> {
    let feats = get(info, "features");
    let ub = rules.fact("ssd_tier_ubatch", json!(1024));
    let by_model = rules.fact("ssd_tier_ts_by_model", json!({}));
    let mk = model_key(gguf_rel);
    let own = get(&by_model, &mk);
    let ts = if truthy(own) { own.clone() } else { rules.fact("ssd_tier_ts", json!([83, 15])) };
    let env = match get(info, "ssd_env") { Value::Object(o) => Value::Object(o.clone()), _ => json!({}) };
    let lay = with(base, vec![("image", json!(img)), ("devices", json!([0, 1])), ("split_mode", json!("layer")), ("tensor_split", ts),
        ("n_cpu_moe", json!(0)), ("ubatch", ub.clone()), ("batch", ub), ("threads", rules.fact("ssd_tier_threads", json!(16))),
        ("no_warmup", json!(true)), ("mem_limit_gb", rules.fact("ram_tier_cap_gb", json!(31))), ("env", env), ("tiered_by", json!(SSD_SINK))]);
    // an attached MTP head (a separate GGUF) drafts through the sink; without one the tier runs head-off
    let heads: Vec<&Value> = specs.iter().filter(|sp| truthy(sp) && get(sp, "type").as_str() == Some("draft-mtp") && truthy(get(sp, "model"))).collect();
    let picks: Vec<Option<&Value>> = if heads.is_empty() { vec![None] } else { vec![Some(heads[0])] };
    let image_ref = match get(info, "ref") { Value::String(r) => r.clone(), _ => img.to_string() };
    let geom = m.geometry();
    let mut out = Vec::new();
    for sp in picks {
        let mut v = lay.clone();
        if let Some(sp) = sp {
            set(&mut v, "spec", with(sp, vec![("n_max", rules.fact("ssd_mtp_n", json!(2)))]));
        }
        let mut args: Vec<String> = vec!["--ssd-expert-source".into(), SSD_ALIAS_TSV.into()];
        args.extend(get(info, "ssd_args").as_array().map(|a| a.iter().map(crate::pyutil::py_str).collect::<Vec<_>>()).unwrap_or_default());
        args.extend(tier_budget_args(rules, gguf_rel, &image_ref, &v, Some(&geom)));
        if sp.is_some() {
            args.extend(["--spec-draft-device".to_string(), "SYCL0".to_string()]);
        }
        set(&mut v, "extra_args", json!(args));
        if !placement(m, hw, &v, rules).1.ok {
            continue;
        }
        if truthy(get(feats, "moe_q4_0_reorder")) && m.is_moe() {
            let env = merge_env(&v, "GGML_SYCL_MOE_Q4_0_REORDER", json!("1"));
            set(&mut v, "env", env);
        }
        set(&mut v, "label", json!(format!("{}/ssd-tier{}", img, if sp.is_some() { "+mtp" } else { "" })));
        out.push(v);
    }
    out
}

/// Measured layout lever (020a vs 010b, same model): where an ssd-tier variant exists and `layout:ssd-tier` measured on
/// THIS geometry pays on decode without costing prefill beyond pp_noise, the n-cpu-moe tiered variants rank after it.
fn rank_after_ssd(m: &ModelProfile, out: &mut [Value], rules: &Rules) {
    if !out.iter().any(is_ssd_tier) {
        return;
    }
    let noise = rules.fact_f("noise", 0.03);
    let pp_noise = rules.fact_f("pp_noise", 0.05);
    let geom = m.geometry();
    for v in out.iter_mut() {
        if n_cpu_moe(v) == 0 || is_ssd_tier(v) {
            continue;
        }
        let cls = cfg_str(get(v, "predicted"), "cls").to_string();
        let engine = cfg_str(v, "engine").to_string();
        let (g_tg, n) = rules.geom_lever_gain("layout:ssd-tier", &cls, &engine, "tg", &geom);
        let (g_pp, _) = rules.geom_lever_gain("layout:ssd-tier", &cls, &engine, "pp", &geom);
        if n != 0 && g_tg > 1.0 + noise && g_pp > 1.0 - pp_noise {
            let rb = json!({"layout": "ssd-tier", "lever": "layout:ssd-tier", "tg": g_tg, "pp": g_pp, "n": n});
            v.as_object_mut().unwrap().get_mut("predicted").unwrap().as_object_mut().unwrap().insert("ranked_below".into(), rb);
        }
    }
}

pub fn enumerate_variants(m: &ModelProfile, hw: &Hardware, gguf_rel: &str, ctx: i64, rules: &Rules, available_images: Option<&[String]>) -> Vec<Value> {
    let base = base_config(m, gguf_rel, ctx, rules);
    let all_images = rules.images();
    let imgs: Vec<String> = all_images
        .iter()
        .filter(|(k, v)| {
            v.get("engine").and_then(|e| e.as_str()).unwrap_or("llamacpp") == "llamacpp"
                && available_images.map_or(true, |a| v.get("ref").and_then(|x| x.as_str()).map_or(false, |r| a.iter().any(|y| y == r)) || a.iter().any(|y| y == *k))
                && !truthy(get(v, "disabled"))
        })
        .map(|(k, _)| k.clone())
        .collect();
    let mut out: Vec<Value> = Vec::new();
    let mut specs: Vec<Value> = vec![Value::Null];
    specs.extend(discover_drafts(m, gguf_rel, rules));
    let is_moe = m.is_moe();
    let two = hw.gpus.len() >= 2; // the two-card layouts (split, KV-only card, SSD tier, Strata) need a second card
    for img in &imgs {
        let info = &all_images[img];
        let mut layouts: Vec<(&str, Value)> = Vec::new();
        let one = with(&base, vec![("image", json!(img))]);
        let both = rules.fact_b("require_both_gpus", false) && two;
        let fits_one = placement(m, hw, &one, rules).1.ok;
        if fits_one && both && rules.fact_b("try_kv_only_split", false) {
            let rr = with(&base, vec![("image", json!(img)), ("devices", json!([0, 1])), ("split_mode", json!("layer")), ("tensor_split", json!([0, 1])),
                ("gpu0w_gpu1kv", json!(true)), ("override_tensor", json!(["blk\\..*=SYCL0", "output.*=SYCL0"]))]);
            if placement(m, hw, &rr, rules).1.ok {
                layouts.push(("gpu0w-gpu1kv", rr));
            }
        }
        if fits_one && (!both || rules.fact_b("one_gpu_weights_rule", true)) {
            layouts.push(("one-card", one.clone()));
        }
        // 031b: no LLAMA_SPLIT_MODE_TENSOR for some architectures in our build (deepseek2 / MLA: GLM-4.7-Flash)
        let tensor_arch_ok = match rules.fact("tensor_split_unsupported_arch", json!(["deepseek2"])) {
            Value::Array(a) => !a.iter().any(|x| x.as_str() == Some(m.arch.as_str())),
            _ => true,
        };
        let tensor_ok = truthy(get(info, "tensor_split_ok")) && tensor_arch_ok;
        if !fits_one && two {
            if let Some(lay) = balanced_split(m, hw, &with(&base, vec![("image", json!(img))]), rules, "layer") {
                layouts.push(("layer", lay));
            }
            if tensor_ok {
                if let Some(mut ten) = balanced_split(m, hw, &with(&base, vec![("image", json!(img))]), rules, "tensor") {
                    let env = tensor_env(&ten, info);
                    set(&mut ten, "env", env);
                    layouts.push(("tensor", ten));
                }
            }
        }
        if two && !layouts.is_empty() && !is_moe && tensor_ok && layouts[0].0 == "one-card"
            && rules.fact_b("try_tensor_for_one_card_dense", true) && !rules.fact_b("one_gpu_weights_rule", true)
        {
            if let Some(mut ten) = balanced_split(m, hw, &with(&base, vec![("image", json!(img))]), rules, "tensor") {
                let env = tensor_env(&ten, info);
                set(&mut ten, "env", env);
                layouts.push(("tensor", ten));
            }
        }
        let ssd_only = ssd_only_image(info);
        let needs_tier = layouts.is_empty() && is_moe;       // does not fit one card or a balanced two-card split
        if ssd_only {
            layouts.clear();
        }
        if needs_tier && !ssd_only {
            let tu = rules.fact("tiered_ubatch", json!(2048));
            let tb = with(&base, vec![("image", json!(img)), ("ubatch", tu.clone()), ("batch", tu), ("no_warmup", json!(true)),
                ("threads", rules.fact("tiered_threads", json!(16)))]);
            if let Some(mut t) = tiered_layout(m, hw, &tb, rules) {
                let (_, fit) = placement(m, hw, &t, rules);
                let host = m.bc("embed");
                set(&mut t, "mem_limit_gb", mem_limit(rules, fit.cpu_expert_bytes, host));
                layouts.push(("tiered", t));
            }
        }
        for (name, lay) in &layouts {
            for sp in &specs {
                let mut v = lay.clone();
                set(&mut v, "spec", sp.clone());
                let has_sp = truthy(sp);
                if has_sp && *name == "tiered" {
                    if rules.fact("mtp_on_tiered", json!(true)) == json!(false) {
                        continue;
                    }
                    let tb2 = with(lay, vec![("spec", sp.clone()), ("tensor_split", Value::Null), ("n_cpu_moe", json!(0))]);
                    let Some(mut v2) = tiered_layout(m, hw, &tb2, rules) else { continue };
                    let (_, f2) = placement(m, hw, &v2, rules);
                    set(&mut v2, "mem_limit_gb", mem_limit(rules, f2.cpu_expert_bytes, m.bc("embed")));
                    v = v2;
                }
                if has_sp && !placement(m, hw, &v, rules).1.ok {
                    continue;
                }
                let feats = get(info, "features");
                // 017a: the trimmed head could not be cut from a tensor-split output tensor (meta-backend chunk assert);
                // images with trimts (feature mtp_trim_tensor, master 6dad3f6+) can (0616 G2 pass, lead 23:49Z)
                if has_sp && get(sp, "type").as_str() == Some("draft-mtp") && !truthy(get(sp, "model")) && truthy(get(feats, "mtp_trim"))
                    && (get(&v, "split_mode").as_str() != Some("tensor") || truthy(get(feats, "mtp_trim_tensor")))
                {
                    let vocab = crate::pyutil::py_str(&rules.fact("mtp_trim_vocab", json!(98304)));
                    let env = merge_env(&v, "LLAMA_MTP_DRAFT_VOCAB", json!(vocab));
                    set(&mut v, "env", env);
                }
                if truthy(get(feats, "moe_q4_0_reorder")) && is_moe {
                    let env = merge_env(&v, "GGML_SYCL_MOE_Q4_0_REORDER", json!("1"));
                    set(&mut v, "env", env);
                }
                let suffix = if has_sp { format!("+{}", get(sp, "type").as_str().unwrap_or("").replace("draft-", "")) } else { String::new() };
                set(&mut v, "label", json!(format!("{}/{}{}", img, name, suffix)));
                out.push(v);
            }
        }
        if needs_tier && two && truthy(get(get(info, "features"), "ssd_tier")) {
            out.extend(ssd_tier_variants(m, hw, &base, img, info, &specs, gguf_rel, rules));
        }
    }
    // KV policy: f16 on GPU first; KV to RAM before quantising; quantise only as last resort
    if out.is_empty() {
        for img in &imgs {
            if ssd_only_image(&all_images[img]) {
                continue;
            }
            for (kvt, off) in [("f16", false), ("q8_0", true)] {
                let mut v = with(&base, vec![("image", json!(img)), ("kv_type", json!(kvt)), ("kv_offload", json!(off))]);
                if placement(m, hw, &v, rules).1.ok {
                    set(&mut v, "label", json!(format!("{}/one-card/kv-{}{}", img, kvt, if off { "" } else { "-ram" })));
                    out.push(v);
                    break;
                }
            }
        }
    }
    if two {
        out.extend(strata_variants(m, hw, gguf_rel, ctx, rules));
    }
    for v in out.iter_mut() {
        if get(v, "draft_ubatch") != &Value::Null && !truthy(get(get(v, "spec"), "model")) {
            v.as_object_mut().unwrap().remove("draft_ubatch");     // no separate draft file runs: nothing for the flag to size
        }
        let p = predict(m, hw, v, rules);
        set(v, "predicted", p.value);
    }
    rank_after_ssd(m, &mut out, rules);
    out
}

/// Strata SYCL path: every expert resident on the two cards, MTP drafts.
pub fn strata_variants(m: &ModelProfile, _hw: &Hardware, gguf_rel: &str, ctx: i64, rules: &Rules) -> Vec<Value> {
    let mut out = Vec::new();
    for (name, e) in rules.engines().iter() {
        if !name.starts_with("strata-q36") || !truthy(get(e, "servable")) || !strata_path::supports(m, e) {
            continue;
        }
        if ctx > as_int(get(e, "max_ctx")).unwrap_or(0) {
            continue;
        }
        let Some(k) = strata_path::choose_split(m, ctx, rules.fact_f("vram_usable_gib", 15.66), rules.fact_f("vram_margin_gib", 0.4)) else { continue };
        let sps: Vec<Value> = if m.has_mtp() { vec![Value::Null, json!({"type": "draft-mtp", "n_max": rules.fact("mtp_draft_n", json!(3))})] } else { vec![Value::Null] };
        for sp in sps {
            let bin = e.get("binary").and_then(|b| b.as_str()).unwrap_or("");
            let bin = bin.split("engine/strata/").last().unwrap_or("");
            let bin = if bin.is_empty() { "build-sycl-aot/strata-q36" } else { bin };
            let v = json!({"engine": name, "image": "strata",
                "runtime_image": e.get("runtime_image").cloned().unwrap_or(json!("dfd8e9bfdc67")),
                "binary": bin, "gguf": gguf_rel, "devices": [0, 1], "split_mode": "layer", "layer_split": k,
                "tensor_split": ts_for_blocks(k, m.n_layers), "n_cpu_moe": 0, "ctx": ctx, "ubatch": 512, "batch": 512,
                "fa": true, "kv_type": "f32", "kv_offload": true, "spec": sp, "threads": null, "no_warmup": false,
                "mem_limit_gb": null, "env": {}, "label": format!("strata/layer{}{}", k, if truthy(&sp) { "+mtp" } else { "" })});
            out.push(v);
        }
    }
    out
}

/// Strata engines are geometry-specific builds: report them.
pub fn strata_option(m: &ModelProfile, ctx: i64, rules: &Rules) -> Value {
    for (name, e) in rules.engines().iter() {
        if !name.starts_with("strata") {
            continue;
        }
        let g = get(e, "geometry");
        if g.get("arch").and_then(|v| v.as_str()) != Some(m.arch.as_str())
            || g.get("n_layers").and_then(|v| v.as_i64()) != Some(m.n_layers)
            || g.get("n_expert").and_then(|v| v.as_i64()) != Some(m.n_expert)
        {
            continue;
        }
        let meas = e.get("measured").cloned().unwrap_or(json!({}));
        return json!({"engine": name, "servable": truthy(get(e, "servable")), "max_ctx": get(e, "max_ctx"),
            "fits_ctx": (ctx as f64) <= as_f64(e.get("max_ctx").unwrap_or(&json!(0))).unwrap_or(0.0), "measured": meas,
            "reason": e.get("reason").cloned().unwrap_or(json!(""))});
    }
    Value::Null
}

pub fn inferssd_option(rules: &Rules) -> Value {
    let engines = rules.engines();
    let e = engines.get("inferssd").cloned().unwrap_or(json!({}));
    json!({"engine": "inferssd", "status": e.get("status").cloned().unwrap_or(json!("unproven")),
        "reason": e.get("reason").cloned().unwrap_or(json!(""))})
}

// ------------------------------------------------------------------ measured-best override

pub const MEASURED_BEST_VOLATILE: [&str; 6] = ["label", "why", "predicted", "role", "step", "start"];

pub fn image_available(rules: &Rules, img: &str, available_images: Option<&[String]>) -> bool {
    let images = rules.images();
    let Some(info) = images.get(img) else { return false };
    !truthy(get(info, "disabled"))
        && available_images.map_or(true, |a| info.get("ref").and_then(|x| x.as_str()).map_or(false, |r| a.iter().any(|y| y == r)) || a.iter().any(|y| y == img))
}

fn pos_num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| *x > 0.0),
        _ => None,
    }
}

/// rules.measured_best[model_key]: the best config measured on the ae-speed yardstick (ITERATIONS 041a/043a). It beats
/// every physics prediction for this model: planned as `<image>/measured-best` with the measured tg/pp (the physics
/// prediction kept beside it). Ignored when its image is not available, its gguf is another model, or the measurement is
/// incomplete. Above its measured ctx (council r5 item 1) it is planned at the requested ctx as
/// `<image>/measured-best@<measured ctx>` when the physics fit passes or a rules.measured_fit row shows the same config
/// loaded at >= that ctx; else ignored.
pub fn measured_best_variant(m: &ModelProfile, hw: &Hardware, gguf_rel: &str, ctx: i64, rules: &Rules, available_images: Option<&[String]>) -> Option<Value> {
    let e = rules.data.get("measured_best")?.as_object()?.get(&model_key(gguf_rel))?;
    let src = e.as_object()?.get("config")?.as_object()?;
    let meas = get(e, "measured");
    let tg = pos_num(get(meas, "tg"))?;
    let pp = pos_num(get(meas, "pp"))?;
    if src.get("gguf").and_then(|g| g.as_str()) != Some(gguf_rel) {
        return None;
    }
    let c = match src.get("ctx") {
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.as_i64()?,
        _ => return None,
    };
    let img = src.get("image")?.as_str()?;
    if !image_available(rules, img, available_images) {
        return None;
    }
    let mut cfg = base_config(m, gguf_rel, c, rules);
    for (k, v) in src {
        if !MEASURED_BEST_VOLATILE.contains(&k.as_str()) {
            set(&mut cfg, k, v.clone());
        }
    }
    set(&mut cfg, "label", json!(format!("{}/measured-best", img)));
    let mut fit_basis: Option<String> = None;
    if c < ctx {
        set(&mut cfg, "ctx", json!(ctx));
        if placement(m, hw, &cfg, rules).1.ok {
            fit_basis = Some("physics".into());
        } else {
            let row = measured_fit_row(m, gguf_rel, &cfg, rules)?;
            fit_basis = Some(format!("measured_fit {}", crate::pyutil::py_str(get(&row, "src"))));
        }
        set(&mut cfg, "label", json!(format!("{}/measured-best@{}", img, c)));
    }
    let phys = predict(m, hw, &cfg, rules).value;
    let wl = rules.fact("workload", json!({"prompt": 4096, "gen": 512}));
    let latency = as_f64(get(&wl, "prompt")).unwrap() / pp.max(1e-9) + as_f64(get(&wl, "gen")).unwrap() / tg.max(1e-9);
    let mut pred = phys.clone();
    let physics = json!({"tg": phys["tg"].clone(), "pp": phys["pp"].clone(), "latency_s": phys["latency_s"].clone()});
    set(&mut pred, "tg", r(tg, 2));
    set(&mut pred, "pp", r(pp, 1));
    set(&mut pred, "latency_s", r(latency, 2));
    set(&mut pred, "basis", json!("measured-best"));
    set(&mut pred, "measured", meas.clone());
    set(&mut pred, "measured_src", get(e, "src").clone());
    set(&mut pred, "physics", physics);
    if let Some(fb) = fit_basis {
        // the measurement was at ctx c; the fit at the requested ctx is the physics one or a measured load
        set(&mut pred, "measured_ctx", json!(c));
        set(&mut pred, "fit_basis", json!(fb));
        set(&mut pred, "fit", json!(true));
        set(pred.get_mut("physics").unwrap(), "fit", phys["fit"].clone());
    }
    set(&mut cfg, "predicted", pred);
    Some(cfg)
}

/// Keys that do not decide whether a config loads at a ctx: the image (same engine), its env switches, the ctx itself.
pub const MEASURED_FIT_IGNORE: [&str; 8] = ["label", "why", "predicted", "role", "step", "image", "env", "ctx"];

fn int_val(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.as_i64(),
        _ => None,
    }
}

/// The config's keys that decide a load at a ctx; an empty or null value counts as absent (`extra_args: []`).
fn fit_key(cfg: &Value) -> Value {
    let mut o = Map::new();
    for (k, v) in cfg.as_object().unwrap() {
        let empty = match v {
            Value::Null => true,
            Value::Array(a) => a.is_empty(),
            Value::Object(x) => x.is_empty(),
            _ => false,
        };
        if !empty && !MEASURED_FIT_IGNORE.contains(&k.as_str()) {
            o.insert(k.clone(), v.clone());
        }
    }
    Value::Object(o)
}

/// rules.measured_fit: configs measured to load and run at a ctx (0513 tools/fit128k.py, -c 135168, ~128K-token
/// prompt). The first ok row of this model whose config (on base_config) equals cfg on every key but
/// MEASURED_FIT_IGNORE, with the same engine and a ctx >= cfg's; else None.
pub fn measured_fit_row(m: &ModelProfile, gguf_rel: &str, cfg: &Value, rules: &Rules) -> Option<Value> {
    let want = fit_key(cfg);
    let ctx = int_val(cfg.get("ctx")).unwrap_or(0);
    let key = model_key(gguf_rel);
    for row in rules.measured_fit() {
        let Some(rc) = row.get("config").and_then(|c| c.as_object()) else { continue };
        if row.get("model").and_then(|x| x.as_str()) != Some(key.as_str()) || row.get("ok") != Some(&Value::Bool(true)) {
            continue;
        }
        let Some(c) = int_val(rc.get("ctx")) else { continue };
        if c < ctx || rc.get("gguf").and_then(|g| g.as_str()) != Some(gguf_rel) {
            continue;
        }
        let mut full = base_config(m, gguf_rel, c, rules);
        for (k, v) in rc {
            set(&mut full, k, v.clone());
        }
        if py_eq(&fit_key(&full), &want) {
            return Some(row.clone());
        }
    }
    None
}

/// An unmeasured variant whose physics tg is above this multiple of the model's measured tg ranks below the others.
pub const MEASURED_TG_RATIO_MAX: f64 = 1.5;

/// Above the measured ctx (council r5 item 1): physics predictions far above what the model measured (Flash-Next tiered
/// ~103 t/s physics vs 18.1 measured) rank below the others, so a dropped measured-best does not hand the plan to an
/// unmeasured layout (upstream/tiered).
fn rank_below_measured(gguf_rel: &str, ctx: i64, variants: &mut [Value], rules: &Rules) {
    let Some(e) = rules.data.get("measured_best").and_then(|t| t.as_object()).and_then(|t| t.get(&model_key(gguf_rel))) else { return };
    let Some(src) = e.get("config").and_then(|c| c.as_object()) else { return };
    let (Some(tg), Some(c)) = (pos_num(get(get(e, "measured"), "tg")), int_val(src.get("ctx"))) else { return };
    if ctx <= c {
        return;
    }
    for v in variants.iter_mut() {
        let p = v.as_object_mut().unwrap().get_mut("predicted").unwrap().as_object_mut().unwrap();
        if p.get("ranked_below").map_or(false, truthy) || p.get("basis").and_then(|b| b.as_str()) == Some("measured-best") {
            continue;
        }
        let ptg = p.get("tg").and_then(as_f64).unwrap_or(0.0);
        if ptg > MEASURED_TG_RATIO_MAX * tg {
            p.insert("ranked_below".into(), json!({"lever": "measured-best", "tg": p["tg"].clone(), "measured_tg": num(tg), "max_ratio": num(MEASURED_TG_RATIO_MAX)}));
        }
    }
}

// ------------------------------------------------------------------ candidate choice

pub const LEVERS: [&str; 8] = ["image", "split_mode", "spec", "kv_type", "ubatch", "n_cpu_moe", "tensor_split", "gpu0w_gpu1kv"];

fn diff(a: &Value, b: &Value) -> Vec<&'static str> {
    LEVERS.iter().copied().filter(|k| !py_eq(get(a, k), get(b, k))).collect()
}

fn pred_latency(v: &Value) -> f64 {
    as_f64(get(get(v, "predicted"), "latency_s")).unwrap_or(f64::INFINITY)
}

pub struct PlanArgs<'a> {
    pub ctx: Option<i64>,
    pub reference: Option<Value>,
    pub available_images: Option<&'a [String]>,
    pub budget: usize,
}

/// The launch's start sequence (council r2 item 4): `cachectl preload` of what the load reads (all but the CPU experts
/// and the PLE table, then the draft GGUF), started with the container. Derived from the config, so it is not part of
/// config_id. llama.cpp configs only; the SSD tier streams its experts and gets none.
pub fn start_block(cfg: &Value) -> Option<Value> {
    if cfg_str(cfg, "engine") != "llamacpp" || is_ssd_tier(cfg) {
        return None;
    }
    let draft = get(get(cfg, "spec"), "model");
    Some(json!({"preload": {"gguf": get(cfg, "gguf").clone(), "n_cpu_moe": n_cpu_moe(cfg),
                            "draft": if truthy(draft) { draft.clone() } else { Value::Null }, "threads": 8}}))
}

fn set_start(cfg: &mut Value) {
    if let Some(st) = start_block(cfg) {
        set(cfg, "start", st);
    }
}

pub fn plan(m: &ModelProfile, hw: &Hardware, gguf_rel: &str, rules: &Rules, a: &PlanArgs) -> Value {
    let ctx = a.ctx.filter(|c| *c != 0).unwrap_or_else(|| rules.fact_i("ctx_default", 32768));
    let mut variants: Vec<Value> = enumerate_variants(m, hw, gguf_rel, ctx, rules, a.available_images)
        .into_iter()
        .filter(|v| {
            let p = get(v, "predicted");
            truthy(get(p, "fit")) || as_f64(get(p, "nvme_gb")).unwrap_or(0.0) > 0.0
        })
        .collect();
    rank_below_measured(gguf_rel, ctx, &mut variants, rules);
    let ranked_below = |v: &Value| truthy(get(get(v, "predicted"), "ranked_below"));
    variants.sort_by(|x, y| ranked_below(x).cmp(&ranked_below(y)).then(pred_latency(x).partial_cmp(&pred_latency(y)).unwrap()));
    let mb = measured_best_variant(m, hw, gguf_rel, ctx, rules, a.available_images);
    let has_mb = mb.is_some();
    if let Some(mb) = mb {
        // measured beats predicted: ranked first; an enumerated variant with the same config is the same candidate
        let mid = config_id(&mb);
        let mut v2 = vec![mb];
        v2.extend(variants.into_iter().filter(|v| config_id(v) != mid));
        variants = v2;
    }
    let mut chosen: Vec<Value> = Vec::new();
    if let Some(reference) = &a.reference {
        let mut rf = reference.clone();
        if !rf.as_object().unwrap().contains_key("label") {
            set(&mut rf, "label", json!("reference"));
        }
        set(&mut rf, "role", json!("reference"));
        let p = predict(m, hw, &rf, rules);
        set(&mut rf, "predicted", p.value);
        chosen.push(rf);
    } else {
        let baseline = rules.fact_s("baseline_image", "prod");
        // (the measured-best variant is the best-predicted candidate, not the reference, unless it is the only one)
        let others: &[Value] = if has_mb && variants.len() > 1 { &variants[1..] } else { &variants[..] };
        let cons: Vec<&Value> = others.iter().filter(|v| !truthy(get(v, "spec")) && cfg_str(v, "image") == baseline).collect();
        let pick = cons.first().copied().or(others.first());
        if let Some(p) = pick {
            let mut rf = p.clone();
            set(&mut rf, "role", json!("reference"));
            chosen.push(rf);
        }
    }
    let mut ids: HashSet<String> = chosen.iter().map(config_id).collect();
    let best = variants.iter().find(|v| !ids.contains(&config_id(v))).cloned();
    if let Some(best) = best.filter(|_| chosen.len() < a.budget) {
        let best_is_mb = has_mb && config_id(&best) == config_id(&variants[0]);
        let mut best = best;
        set(&mut best, "role", json!("best-predicted"));
        chosen.push(best.clone());
        ids.insert(config_id(&best));
        // ablation: one lever away from the anchor (crit "without:X"); spec first (it touches output)
        let ablation_of = |anchor: &Value| -> Option<Value> {
            let ref_diff: HashSet<&str> = diff(anchor, &chosen[0]).into_iter().collect();
            let rest = ["image", "split_mode", "kv_type", "n_cpu_moe", "ubatch"];
            let mut order: Vec<&str> = vec!["spec"];
            order.extend(rest.iter().filter(|l| ref_diff.contains(*l)));
            order.extend(rest.iter().filter(|l| !ref_diff.contains(*l)));
            for lever in order {
                let follow: HashSet<&str> = if lever == "spec" { ["tensor_split", "n_cpu_moe"].into() } else { ["tensor_split"].into() };
                let mut opts: Vec<&Value> = variants
                    .iter()
                    .filter(|v| {
                        if ids.contains(&config_id(v)) {
                            return false;
                        }
                        let d = diff(v, anchor);
                        !d.is_empty() && d.contains(&lever) && d.iter().filter(|x| !follow.contains(*x)).count() == 1 && d.iter().filter(|x| !follow.contains(*x)).all(|x| *x == lever)
                    })
                    .collect();
                // prefer stepping back to the reference's value of the lever (attributes the gain)
                opts.sort_by(|x, y| {
                    let kx = !py_eq(get(x, lever), get(&chosen[0], lever));
                    let ky = !py_eq(get(y, lever), get(&chosen[0], lever));
                    kx.cmp(&ky).then(pred_latency(x).partial_cmp(&pred_latency(y)).unwrap())
                });
                if let Some(o) = opts.first() {
                    return Some((*o).clone());
                }
            }
            None
        };
        let mut anchor: Option<Value> = Some(best.clone());
        let mut abl = ablation_of(&best);
        if abl.is_none() && best_is_mb {
            // nothing is one lever away from the measured best: the ablation of the best physics prediction, as
            // without the override
            anchor = variants[1..].iter().find(|v| !ids.contains(&config_id(v))).cloned();
            abl = anchor.as_ref().and_then(|a| ablation_of(a));
        }
        // several engine paths: the third pass goes to the best variant of the OTHER path
        let best_engine = cfg_str(&best, "engine").to_string();
        let other = variants.iter().find(|v| {
            cfg_str(v, "engine") != best_engine
                && !ids.contains(&config_id(v))
                && !(!chosen.is_empty() && cfg_str(v, "engine") == cfg_str(&chosen[0], "engine") && cfg_str(v, "engine") == best_engine)
        });
        let n_engines: HashSet<&str> = variants.iter().map(|v| cfg_str(v, "engine")).collect();
        if let (Some(o), true) = (other, n_engines.len() > 1) {
            let mut o = o.clone();
            set(&mut o, "role", json!("best-other-path"));
            chosen.push(o);
            abl = None;
        }
        if let Some(mut ab) = abl.filter(|_| chosen.len() < a.budget) {
            let role = format!("ablation:{}", diff(&ab, anchor.as_ref().unwrap())[0]);
            set(&mut ab, "role", json!(role));
            chosen.push(ab);
        }
    }
    chosen.truncate(a.budget);
    for v in chosen.iter_mut().chain(variants.iter_mut()) {
        set_start(v);
    }
    json!({"model": m.name, "fingerprint": m.fingerprint, "gguf": gguf_rel, "ctx": ctx, "hardware": hw.fingerprint(),
        "candidates": chosen, "variants": variants, "strata": strata_option(m, ctx, rules), "inferssd": inferssd_option(rules)})
}

#[cfg(test)]
mod tests {
    //! One-card and two-card hardware documents on synthetic models (no GGUF, no rules file): a single-GPU host
    //! plans single-device candidates and never indexes a second card.
    use super::*;

    const G: i64 = 1 << 30;
    const CTX: i64 = 131072;

    fn hw(n: usize) -> Hardware {
        let gpu = |i: usize| json!({"render": format!("renderD{}", 128 + i), "index": i, "pci": format!("0000:0{}:00.0", 4 + i),
            "device_id": "0xe212", "name": "Arc Pro B50", "vram_bytes": 16 * G, "mem_bw_gbs": 224.0, "fp16_tflops": 85.0,
            "pcie_gts": 32.0, "pcie_width": 8, "pcie_gbs": 31.5, "pcie_meas_gbs": 26.6, "mem_bw_meas_gbs": null});
        Hardware::from_json(&json!({"gpus": (0..n).map(gpu).collect::<Vec<_>>(), "ram_total": 64 * G, "ram_available": 40 * G,
            "ram_bw_gbs": 76.8, "ram_bw_measured": false, "cpu_model": "test", "cpu_threads": 24, "nvme_gbs": 1.1,
            "nvme_measured": true}))
        .unwrap()
    }

    fn rules() -> Rules {
        Rules { data: json!({"facts": {}, "images": {"prod": {"ref": "prod"}}}) }
    }

    /// `n_layers` blocks of `dense_gib` (+ `expert_gib` routed experts) each, 0.5 GiB output, `kv_elems` K+V
    /// elements per token per block.
    fn model(n_layers: i64, dense_gib: f64, expert_gib: f64, kv_elems: i64) -> ModelProfile {
        let mut m = ModelProfile { name: "synthetic".into(), arch: "test".into(), n_layers, kv_layers: n_layers, ..Default::default() };
        let (d, e) = ((dense_gib * G as f64) as i64, (expert_gib * G as f64) as i64);
        for i in 0..n_layers {
            m.layer_bytes.insert(i, d + e);
            m.kv_elems_per_layer.insert(i, (kv_elems, false));
            if e > 0 {
                m.expert_bytes_per_layer.insert(i, e);
            }
        }
        m.bytes_by_class.insert("attn".into(), d * n_layers);
        m.bytes_by_class.insert("output".into(), G / 2);
        m.params_by_class.insert("attn".into(), (d * n_layers) as u64);
        if e > 0 {
            m.n_expert = 128;
            m.n_expert_used = 8;
            m.bytes_by_class.insert("experts".into(), e * n_layers);
            m.params_by_class.insert("experts".into(), (e * n_layers) as u64);
        }
        m.n_params = ((d + e) * n_layers) as u64;
        m
    }

    fn plan_of(m: &ModelProfile, n_gpus: usize) -> Value {
        let a = PlanArgs { ctx: Some(CTX), reference: None, available_images: None, budget: 3 };
        plan(m, &hw(n_gpus), "candidates/synthetic.gguf", &rules(), &a)
    }

    fn cands(p: &Value) -> Vec<Value> {
        p["candidates"].as_array().cloned().unwrap_or_default()
    }

    #[test]
    fn one_gpu_moe_tiers_experts_to_ram_on_one_card() {
        let m = model(30, 0.1, 0.6, 64); // ~21.5 GiB: more than one card
        let p = plan_of(&m, 1);
        let c = cands(&p);
        assert!(!c.is_empty(), "no candidates: {}", p);
        for v in p["variants"].as_array().unwrap() {
            assert_eq!(v["devices"], json!([0]), "{}", v["label"]);
            assert_eq!(v["split_mode"], json!("none"));
            assert_eq!(v["ctx"], json!(CTX));
        }
        let t = &c[0];
        assert_eq!(t["label"], json!("prod/tiered"));
        assert_eq!(t["predicted"]["fit"], json!(true));
        assert_eq!(t["predicted"]["per_gpu_gib"].as_array().unwrap().len(), 1);
        let ncm = as_int(&t["n_cpu_moe"]).unwrap();
        assert!(ncm > 0 && ncm < m.n_layers);
        // the smallest n_cpu_moe that fits: one fewer expert layer in RAM does not
        let fewer = with(t, vec![("n_cpu_moe", json!(ncm - 1))]);
        assert!(!placement(&m, &hw(1), &fewer, &rules()).1.ok);
        assert_eq!(t["kv_offload"], json!(true));
    }

    #[test]
    fn one_gpu_moe_moves_kv_to_ram_when_all_experts_in_ram_do_not_fit() {
        let m = model(30, 0.3, 0.5, 2048); // 9 GiB dense + ~30 GiB KV at 128K: only KV in RAM fits
        let c = cands(&plan_of(&m, 1));
        assert!(!c.is_empty());
        assert_eq!(c[0]["devices"], json!([0]));
        assert_eq!(c[0]["kv_offload"], json!(false));
        assert_eq!(c[0]["ctx"], json!(CTX));
        assert!(as_int(&c[0]["n_cpu_moe"]).unwrap() > 0);
    }

    #[test]
    fn one_gpu_dense_kv_to_ram_keeps_128k() {
        let m = model(40, 0.3, 0.0, 512); // 12.5 GiB weights + 5 GiB f16 KV at 128K
        let c = cands(&plan_of(&m, 1));
        assert!(!c.is_empty());
        assert_eq!(c[0]["label"], json!("prod/one-card/kv-f16-ram"));
        assert_eq!(c[0]["devices"], json!([0]));
        assert_eq!(c[0]["kv_offload"], json!(false));
        assert_eq!(c[0]["kv_type"], json!("f16"));
        assert_eq!(c[0]["ctx"], json!(CTX));
    }

    #[test]
    fn one_gpu_dense_too_big_plans_nothing_without_panicking() {
        let m = model(40, 0.5, 0.0, 64); // 20.5 GiB of weights: no one-card layout exists
        let p = plan_of(&m, 1);
        assert!(cands(&p).is_empty());
        assert!(p["variants"].as_array().unwrap().is_empty());
    }

    #[test]
    fn one_gpu_fitting_model_is_one_card() {
        let m = model(30, 0.2, 0.0, 64);
        let c = cands(&plan_of(&m, 1));
        assert_eq!(c[0]["label"], json!("prod/one-card"));
        assert_eq!(c[0]["devices"], json!([0]));
    }

    #[test]
    fn two_card_config_on_one_gpu_fails_the_fit_without_panicking() {
        let m = model(30, 0.1, 0.6, 64);
        let r = rules();
        let cfg = with(&base_config(&m, "candidates/synthetic.gguf", CTX, &r), vec![("devices", json!([0, 1])),
            ("split_mode", json!("tensor"))]);
        let p = predict(&m, &hw(1), &cfg, &r);
        assert!(!p.fit_ok);
        let cfg = with(&cfg, vec![("split_mode", json!("layer")), ("tensor_split", ts_for_blocks(15, 30))]);
        assert!(!predict(&m, &hw(1), &cfg, &r).fit_ok);
    }

    #[test]
    fn two_gpu_split_and_tiered_use_both_cards() {
        // fits two cards fully resident: layer split
        let c = cands(&plan_of(&model(30, 0.1, 0.6, 64), 2));
        assert!(!c.is_empty());
        assert!(c.iter().all(|v| v["devices"] == json!([0, 1]) && v["split_mode"] == json!("layer")));
        // more than two cards: the two-card tiered layout
        let c = cands(&plan_of(&model(30, 0.1, 1.2, 64), 2));
        assert!(!c.is_empty());
        assert_eq!(c[0]["label"], json!("prod/tiered"));
        assert_eq!(c[0]["devices"], json!([0, 1]));
        assert!(as_int(&c[0]["n_cpu_moe"]).unwrap() > 0);
        // dense, more than one card: layer split
        let c = cands(&plan_of(&model(40, 0.5, 0.0, 64), 2));
        assert_eq!(c[0]["devices"], json!([0, 1]));
        assert_eq!(c[0]["label"], json!("prod/layer"));
    }
}
