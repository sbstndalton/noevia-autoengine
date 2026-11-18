//! Physics ceilings (roofline) for decode and prefill of a placement. Port of ae/ceilings.py.
use crate::model::ModelProfile;
use crate::probe::Hardware;

const GB: f64 = 1e9;

#[derive(Clone, Debug, Default)]
pub struct Placement {
    pub gpu_bytes: Vec<i64>,
    pub gpu_expert_bytes: Vec<i64>,
    pub cpu_expert_bytes: i64,
    pub nvme_expert_bytes: i64,
    pub kv_tier_ram: bool,
    pub kv_bytes: i64,
    pub parallel: bool,
    pub gpu_unread_bytes: Vec<i64>,
}

pub struct Ceiling {
    pub decode_tps: f64,
    pub prefill_tps: f64,
    /// insertion-ordered (gpu0.., ram, nvme, kv)
    pub decode_ms_by_tier: Vec<(String, f64)>,
    pub bound: String,
}

pub fn decode_ceiling(m: &ModelProfile, hw: &Hardware, pl: &Placement, ctx_fill: i64, kv_bpe: f64) -> (f64, Vec<(String, f64)>) {
    let frac = m.expert_fraction_used();
    let mut ms: Vec<(String, f64)> = Vec::new();
    for (i, (b, eb)) in pl.gpu_bytes.iter().zip(&pl.gpu_expert_bytes).enumerate() {
        // a device the hardware document does not have: placement already fails the fit
        let Some(g) = hw.gpus.get(i) else { continue };
        let bw = g.bw_gbs() * GB;
        let unread = pl.gpu_unread_bytes.get(i).copied().unwrap_or(0);
        let read = (b - eb - unread) as f64 + *eb as f64 * frac;
        ms.push((format!("gpu{}", i), read / bw * 1e3));
    }
    let n = pl.gpu_bytes.len();
    let have = ms.len(); // the gpu tiers pushed above (fewer than n when the document lacks a device)
    if pl.parallel && n > 1 && have > 0 {
        let slowest = ms.iter().take(have).map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
        for t in ms.iter_mut().take(have) {
            t.1 = slowest / n as f64;
        }
    }
    let ram_read = pl.cpu_expert_bytes as f64 * frac;
    if ram_read != 0.0 {
        ms.push(("ram".into(), ram_read / (hw.ram_bw_gbs * GB) * 1e3));
    }
    if pl.nvme_expert_bytes != 0 {
        ms.push(("nvme".into(), pl.nvme_expert_bytes as f64 * frac / (hw.nvme_gbs * GB) * 1e3));
    }
    if ctx_fill != 0 {
        let kvb = m.kv_bytes(ctx_fill, kv_bpe) as f64;
        if pl.kv_tier_ram {
            ms.push(("kv".into(), kvb / (hw.ram_bw_gbs.min(hw.gpus[0].h2d_gbs()) * GB) * 1e3));
        } else {
            let g = &hw.gpus[0];
            let mut kv = kvb / (g.bw_gbs() * GB) * 1e3;
            if pl.parallel {
                kv /= n as f64;
            }
            ms.push(("kv".into(), kv));
        }
    }
    let total: f64 = ms.iter().map(|x| x.1).sum();
    (if total != 0.0 { 1e3 / total } else { 0.0 }, ms)
}

pub fn prefill_ceiling(m: &ModelProfile, hw: &Hardware, pl: &Placement, ubatch: i64) -> f64 {
    let tot: i64 = {
        let s: i64 = pl.gpu_bytes.iter().filter(|b| **b != 0).sum();
        if s != 0 { s } else { 1 }
    };
    let mut t_compute = 0.0;
    for (g, b) in hw.gpus.iter().zip(&pl.gpu_bytes) {
        if *b != 0 {
            t_compute += (2 * m.active_params() as i128 * ubatch as i128) as f64 * (*b as f64 / tot as f64) / (g.fp16_tflops * 1e12);
        }
    }
    if pl.parallel {
        t_compute /= (pl.gpu_bytes.iter().filter(|b| **b != 0).count().max(1)) as f64;
    }
    let mut t_stream = 0.0;
    if pl.cpu_expert_bytes != 0 || pl.nvme_expert_bytes != 0 {
        t_stream = (pl.cpu_expert_bytes + pl.nvme_expert_bytes) as f64 / (hw.gpus[0].h2d_gbs() * GB);
        if pl.nvme_expert_bytes != 0 {
            t_stream += pl.nvme_expert_bytes as f64 / (hw.nvme_gbs * GB);
        }
    }
    let t = t_compute + t_stream;
    if t != 0.0 { ubatch as f64 / t } else { 0.0 }
}

pub fn ceiling(m: &ModelProfile, hw: &Hardware, pl: &Placement, ctx_fill: i64, ubatch: i64, kv_bpe: f64) -> Ceiling {
    let (d, ms) = decode_ceiling(m, hw, pl, ctx_fill, kv_bpe);
    let p = prefill_ceiling(m, hw, pl, ubatch);
    let mut bound = "none".to_string();
    let mut best = f64::NEG_INFINITY;
    for (k, v) in &ms {
        if *v > best {
            best = *v;
            bound = k.clone();
        }
    }
    Ceiling { decode_tps: d, prefill_tps: p, decode_ms_by_tier: ms, bound }
}
