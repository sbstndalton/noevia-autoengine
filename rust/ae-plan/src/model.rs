//! Model profile: what a GGUF costs per token, derived only from its metadata and tensor table. Port of ae/model.py.
use crate::gguf::{read_gguf, Gguf};
use crate::pyutil::{as_int, py_str, round0, truthy};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const GIB: f64 = (1u64 << 30) as f64;

/// (class, layer) for a tensor name.
pub fn classify(name: &str, mtp_from: Option<i64>) -> (&'static str, Option<i64>) {
    if name.starts_with("token_embd") || name.starts_with("per_layer_token_embd") {
        return ("embed", None);
    }
    if name.starts_with("output") || name.starts_with("rope_") || name.starts_with("per_layer") {
        return ("output", None);
    }
    let blk = name.strip_prefix("blk.").and_then(|r| {
        let (d, rest) = r.split_once('.')?;
        if d.is_empty() || !d.chars().all(|c| c.is_ascii_digit()) || rest.is_empty() {
            return None;
        }
        Some((d.parse::<i64>().ok()?, rest))
    });
    let Some((layer, rest)) = blk else {
        return if name.starts_with("nextn") || name.starts_with("mtp") { ("mtp", None) } else { ("output", None) };
    };
    if let Some(m) = mtp_from {
        if layer >= m {
            return ("mtp", Some(layer));
        }
    }
    if rest.contains("_exps") {
        return ("experts", Some(layer));
    }
    if rest.contains("_shexp") || rest.starts_with("ffn_gate_inp") || rest.contains("exp_probs") {
        return ("shexp", Some(layer));
    }
    if rest.starts_with("ffn_gate") || rest.starts_with("ffn_up") || rest.starts_with("ffn_down") {
        return ("dense", Some(layer));
    }
    ("attn", Some(layer))
}

#[derive(Clone, Debug, Default)]
pub struct ModelProfile {
    pub path: String,
    pub name: String,
    pub arch: String,
    pub file_bytes: u64,
    pub n_layers: i64,
    pub n_mtp_layers: i64,
    pub n_params: u64,
    pub n_expert: i64,
    pub n_expert_used: i64,
    pub n_embd: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim_k: i64,
    pub head_dim_v: i64,
    pub ctx_train: i64,
    pub kv_layers: i64,
    pub swa_layers: i64,
    pub swa_window: i64,
    pub mla_kv_dim: i64,
    pub bytes_by_class: BTreeMap<String, i64>,
    pub params_by_class: BTreeMap<String, u64>,
    /// layer -> (K+V elements per token, is_swa)
    pub kv_elems_per_layer: BTreeMap<i64, (i64, bool)>,
    pub tied_output: bool,
    pub expert_bytes_per_layer: BTreeMap<i64, i64>,
    pub layer_bytes: BTreeMap<i64, i64>,
    pub quant_mix: BTreeMap<String, i64>,
    pub fingerprint: String,
    /// one sequence's recurrent state = the bytes of one context checkpoint (0: no recurrent layers)
    pub recurrent_state_bytes: i64,
    /// width of the hidden row an MTP head carries between steps (n_embd x hyper-connections)
    pub n_embd_out: i64,
}

impl ModelProfile {
    /// The same document Python's `ModelProfile.to_dict()` (dataclasses.asdict) gives, after a JSON round trip.
    pub fn to_json(&self) -> Value {
        let mp = |m: &BTreeMap<i64, i64>| Value::Object(m.iter().map(|(k, v)| (k.to_string(), Value::from(*v))).collect());
        let bc = |m: &BTreeMap<String, i64>| Value::Object(m.iter().map(|(k, v)| (k.clone(), Value::from(*v))).collect());
        serde_json::json!({
            "path": self.path, "name": self.name, "arch": self.arch, "file_bytes": self.file_bytes, "n_layers": self.n_layers,
            "n_mtp_layers": self.n_mtp_layers, "n_params": self.n_params, "n_expert": self.n_expert,
            "n_expert_used": self.n_expert_used, "n_embd": self.n_embd, "n_head": self.n_head, "n_head_kv": self.n_head_kv,
            "head_dim_k": self.head_dim_k, "head_dim_v": self.head_dim_v, "ctx_train": self.ctx_train,
            "kv_layers": self.kv_layers, "swa_layers": self.swa_layers, "swa_window": self.swa_window,
            "mla_kv_dim": self.mla_kv_dim, "bytes_by_class": bc(&self.bytes_by_class),
            "params_by_class": Value::Object(self.params_by_class.iter().map(|(k, v)| (k.clone(), Value::from(*v))).collect()),
            "kv_elems_per_layer": Value::Object(self.kv_elems_per_layer.iter().map(|(k, (e, s))| (k.to_string(), serde_json::json!([e, s]))).collect()),
            "tied_output": self.tied_output, "expert_bytes_per_layer": mp(&self.expert_bytes_per_layer),
            "layer_bytes": mp(&self.layer_bytes), "quant_mix": bc(&self.quant_mix), "fingerprint": self.fingerprint,
            "recurrent_state_bytes": self.recurrent_state_bytes, "n_embd_out": self.n_embd_out,
        })
    }
    pub fn bc(&self, k: &str) -> i64 {
        *self.bytes_by_class.get(k).unwrap_or(&0)
    }
    pub fn geometry(&self) -> String {
        format!("{}:{}:{}:{}", self.arch, self.n_layers, self.n_expert, round0(self.n_params as f64 / 1e8))
    }
    pub fn is_moe(&self) -> bool {
        self.n_expert > 1 && self.bc("experts") > 0
    }
    pub fn has_mtp(&self) -> bool {
        self.n_mtp_layers > 0
    }
    pub fn gpu_static_bytes(&self) -> i64 {
        let out = if self.tied_output { self.bc("embed") } else { self.bc("output") };
        self.bc("attn") + self.bc("dense") + self.bc("shexp") + out
    }
    pub fn expert_fraction_used(&self) -> f64 {
        if self.is_moe() { self.n_expert_used as f64 / self.n_expert as f64 } else { 1.0 }
    }
    pub fn active_params(&self) -> i64 {
        let p = &self.params_by_class;
        let mut n: u64 = p.iter().filter(|(k, _)| !matches!(k.as_str(), "embed" | "mtp" | "experts")).map(|(_, v)| *v).sum();
        if self.tied_output {
            n += p.get("embed").copied().unwrap_or(0);
        }
        (n as f64 + p.get("experts").copied().unwrap_or(0) as f64 * self.expert_fraction_used()) as i64
    }
    /// KV cache bytes for one sequence of ctx tokens.
    pub fn kv_bytes(&self, ctx: i64, bpe: f64) -> i64 {
        if self.mla_kv_dim != 0 {
            let per_tok = self.kv_layers as f64 * self.mla_kv_dim as f64 * bpe;
            return (per_tok * ctx as f64) as i64;
        }
        if !self.kv_elems_per_layer.is_empty() {
            let mut tot = 0.0f64;
            for (elems, is_swa) in self.kv_elems_per_layer.values() {
                let toks = if *is_swa && self.swa_window != 0 { ctx.min(self.swa_window) } else { ctx };
                tot += *elems as f64 * bpe * toks as f64;
            }
            return tot as i64;
        }
        let per_layer_tok = self.n_head_kv as f64 * (self.head_dim_k + self.head_dim_v) as f64 * bpe;
        (self.kv_layers as f64 * per_layer_tok * ctx as f64) as i64
    }
}

/// `_first`: a list collapses to its largest non-zero entry.
fn first(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Array(a)) => {
            let nz: Vec<i64> = a.iter().filter(|x| truthy(x)).filter_map(as_int).collect();
            nz.into_iter().max().unwrap_or(default)
        }
        Some(Value::Null) | None => default,
        Some(x) => as_int(x).unwrap_or(default),
    }
}

pub fn model_fingerprint(g: &Gguf) -> String {
    let mut h = Sha256::new();
    for p in &g.paths {
        let base = std::path::Path::new(p).file_name().unwrap().to_string_lossy().into_owned();
        let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        h.update(format!("{}:{};", base, size).as_bytes());
    }
    for t in &g.tensors {
        let shape = match t.shape.len() {
            1 => format!("({},)", t.shape[0]),
            _ => format!("({})", t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
        };
        h.update(format!("{}:{}:{}:{};", t.name, shape, t.ggml_type, t.offset).as_bytes());
    }
    for k in ["general.architecture", "general.name", "general.file_type", "general.quantized_by"] {
        let v = g.kv.get(k).map(py_str).unwrap_or_else(|| "None".into());
        h.update(format!("{}={};", k, v).as_bytes());
    }
    let hex: String = h.finalize().iter().map(|b| format!("{:02x}", b)).collect();
    hex[..16].to_string()
}

fn geti(g: &Gguf, key: &str, default: i64) -> i64 {
    match g.get(key) {
        Some(v) if truthy(v) => as_int(v).unwrap_or(default),
        Some(_) => 0,
        None => default,
    }
}

pub fn profile_from_gguf(g: &Gguf, name: Option<&str>) -> ModelProfile {
    let n_blocks = g.get("block_count").and_then(as_int).unwrap_or(0);
    let n_mtp = geti(g, "nextn_predict_layers", 0);
    let mtp_from = if n_mtp != 0 { Some(n_blocks - n_mtp) } else { None };
    let mut bytes_by_class: BTreeMap<String, i64> = BTreeMap::new();
    let mut exp_layer: BTreeMap<i64, i64> = BTreeMap::new();
    let mut layer_bytes: BTreeMap<i64, i64> = BTreeMap::new();
    let mut quant: BTreeMap<String, i64> = BTreeMap::new();
    let mut n_params: u64 = 0;
    let mut params_by_class: BTreeMap<String, u64> = BTreeMap::new();
    let mut k_dim: BTreeMap<i64, i64> = BTreeMap::new();
    let mut v_dim: BTreeMap<i64, i64> = BTreeMap::new();
    let mut attn_k_layers: BTreeSet<i64> = BTreeSet::new();
    let mut mla_layers: BTreeSet<i64> = BTreeSet::new();
    let mut recr_layers: BTreeSet<i64> = BTreeSet::new();
    for t in &g.tensors {
        let (cls, layer) = classify(&t.name, mtp_from);
        *bytes_by_class.entry(cls.into()).or_insert(0) += t.nbytes;
        *quant.entry(t.type_name()).or_insert(0) += t.nbytes;
        *params_by_class.entry(cls.into()).or_insert(0) += t.n_elements();
        if cls != "mtp" {
            n_params += t.n_elements();
        }
        if let (Some(layer), true) = (layer, cls != "mtp") {
            *layer_bytes.entry(layer).or_insert(0) += t.nbytes;
            if cls == "experts" {
                *exp_layer.entry(layer).or_insert(0) += t.nbytes;
            }
            let rest = t.name.splitn(3, '.').nth(2).unwrap_or("");
            let dim = || (if t.shape.len() > 1 { t.shape[1] } else { t.shape[0] }) as i64;
            if rest == "attn_k.weight" {
                attn_k_layers.insert(layer);
                k_dim.insert(layer, dim());
            } else if rest == "attn_v.weight" {
                v_dim.insert(layer, dim());
            }
            if rest.starts_with("attn_kv_a_mqa") {
                mla_layers.insert(layer);
            }
            if rest == "ssm_conv1d.weight" {
                recr_layers.insert(layer);
            }
        }
    }
    let n_layers = n_blocks - n_mtp;
    let n_head = first(g.get("attention.head_count"), 0);
    let hk_default = g.get("attention.head_count_kv");
    let n_head_kv = {
        let v = if hk_default.is_none() { n_head } else { first(hk_default, 0) };
        if v != 0 { v } else { n_head }
    };
    let n_embd = g.get("embedding_length").and_then(as_int).unwrap_or(0);
    let hd = if n_head != 0 { n_embd.div_euclid(n_head) } else { 0 };
    let hk = match g.get("attention.key_length") { None => hd, Some(v) => if truthy(v) { as_int(v).unwrap_or(hd) } else { hd } };
    let hv = match g.get("attention.value_length") { None => hd, Some(v) => if truthy(v) { as_int(v).unwrap_or(hd) } else { hd } };
    let window = geti(g, "attention.sliding_window", 0);
    let diff: BTreeSet<i64> = attn_k_layers.difference(&mla_layers).copied().collect();
    let mut kv_layers = if !diff.is_empty() { diff.len() as i64 } else if mla_layers.is_empty() { n_layers } else { 0 };
    let pattern = g.get("attention.sliding_window_pattern");
    let mut swa_layers = 0;
    let mut swa_set: BTreeSet<i64> = BTreeSet::new();
    match pattern {
        Some(Value::Array(p)) if window != 0 => {
            if p.len() as i64 >= n_layers {
                swa_layers = (0..n_layers).filter(|&i| truthy(&p[i as usize]) && attn_k_layers.contains(&i)).count() as i64;
            }
            for i in 0..(n_layers.min(p.len() as i64)) {
                if truthy(&p[i as usize]) {
                    swa_set.insert(i);
                }
            }
        }
        Some(pv @ Value::Number(_)) if window != 0 && as_int(pv).unwrap_or(0) > 1 => {
            let pat = as_int(pv).unwrap();
            swa_layers = (0..n_layers).filter(|&i| (i + 1) % pat != 0 && attn_k_layers.contains(&i)).count() as i64;
            for i in 0..n_layers {
                if (i + 1) % pat != 0 {
                    swa_set.insert(i);
                }
            }
        }
        _ => {}
    }
    kv_layers -= swa_layers;
    let mut kv_elems = BTreeMap::new();
    for (&i, &k) in &k_dim {
        if mla_layers.contains(&i) {
            continue;
        }
        kv_elems.insert(i, (k + v_dim.get(&i).copied().unwrap_or(k), swa_set.contains(&i)));
    }
    let mut mla_dim = 0;
    if !mla_layers.is_empty() {
        mla_dim = g.get("attention.kv_lora_rank").and_then(as_int).unwrap_or(512) + g.get("rope.dimension_count").and_then(as_int).unwrap_or(64);
        kv_layers = mla_layers.len() as i64;
    }
    let fallback_name = std::path::Path::new(&g.paths[0]).file_name().unwrap().to_string_lossy().into_owned();
    let gen_name = g.kv.get("general.name").filter(|v| truthy(v)).map(py_str);
    let hc = geti(g, "hyper_connection.count", 0);
    ModelProfile {
        path: g.paths[0].clone(),
        name: name.map(|s| s.to_string()).unwrap_or_else(|| gen_name.unwrap_or(fallback_name)),
        arch: g.arch(),
        file_bytes: g.file_bytes(),
        n_layers,
        n_mtp_layers: n_mtp,
        n_params,
        n_expert: geti(g, "expert_count", 0),
        n_expert_used: geti(g, "expert_used_count", 0),
        n_embd,
        n_head,
        n_head_kv,
        head_dim_k: hk,
        head_dim_v: hv,
        ctx_train: geti(g, "context_length", 0),
        kv_layers,
        swa_layers,
        swa_window: window,
        mla_kv_dim: mla_dim,
        bytes_by_class,
        params_by_class,
        kv_elems_per_layer: kv_elems,
        tied_output: !g.tensors.iter().any(|t| t.name == "output.weight"),
        expert_bytes_per_layer: exp_layer,
        layer_bytes,
        quant_mix: quant,
        fingerprint: model_fingerprint(g),
        recurrent_state_bytes: recurrent_state_bytes(g, recr_layers.len() as i64, n_embd),
        n_embd_out: if hc > 1 { n_embd * hc } else { n_embd },
    }
}

/// f32 recurrent rows of one sequence, as llama.cpp allocates them (llama-hparams.cpp n_embd_r / n_embd_s /
/// ple_conv_state): per delta-net / Mamba layer (d_conv - 1) x (d_inner + 2 x n_group x d_state) conv history plus
/// d_state x d_inner state, and the PLE conv history row of each PLE layer. Flash-Next IQ3_XXS: 36 layers x 817,152 +
/// 92,160 floats = 112.57 MiB (server log: R 4.22 + S 108.00 + P 0.35 MiB per rs_seq).
pub fn recurrent_state_bytes(g: &Gguf, n_recr: i64, n_embd: i64) -> i64 {
    if n_recr == 0 {
        return 0;
    }
    let gi = |k: &str| geti(g, k, 0);
    let (d_conv, d_inner, d_state, n_group) = (gi("ssm.conv_kernel"), gi("ssm.inner_size"), gi("ssm.state_size"), gi("ssm.group_count"));
    let per_layer = (d_conv - 1).max(0) * (d_inner + 2 * n_group * d_state) + d_state * d_inner;
    let (ple_k, ngram, heads) = (gi("ple.conv_kernel"), gi("ple.ngram_size"), gi("ple.heads_per_ngram"));
    let ple = if ple_k != 0 && (ngram - 1) * heads != 0 { (ple_k - 1) * ngram * gi("hyper_connection.count") * n_embd } else { 0 };
    let n_ple = match g.get("ple.layers") {
        None => 0,
        Some(Value::Array(a)) => a.len() as i64,
        Some(v) => if truthy(v) { 1 } else { 0 },
    };
    4 * (n_recr * per_layer + n_ple * ple)
}

pub fn load_profile(path: &str, name: Option<&str>) -> Result<ModelProfile, String> {
    Ok(profile_from_gguf(&read_gguf(path)?, name))
}
