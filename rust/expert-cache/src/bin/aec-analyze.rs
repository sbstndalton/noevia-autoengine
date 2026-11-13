//! aec-analyze: Flash-Next routing profile + tier-policy simulation over a decode routing trace.
//!
//! usage: aec-analyze --trace trace.bin --experts experts.tsv [--marks result.json] [--gpu1-gib 11] [--gpu0-gib 8]
//!        [--ram-gib 16] [--json out.json] [--rank-out ranking.tsv] [--synthetic TOKENS]
//!
//! Output: text report on stdout, the same as JSON with --json, and with --rank-out the (layer, expert) ranking of the
//! whole trace by selection count (the input a ranked preload uses).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use expert_cache::model::Experts;
use expert_cache::sim::{self, PinnedCfg, Policy, Score, TierCfg};
use expert_cache::trace::{self, Token};

struct Args {
    trace: Option<String>,
    experts: String,
    marks: Option<String>,
    gpu1_gib: f64,
    gpu0_gib: f64,
    ram_gib: f64,
    json: Option<String>,
    rank_out: Option<String>,
    synthetic: usize,
    profile: Option<String>,
}

fn args() -> Args {
    let mut a = Args {
        trace: None,
        experts: String::new(),
        marks: None,
        gpu1_gib: 11.0,
        gpu0_gib: 8.0,
        ram_gib: 16.0,
        json: None,
        rank_out: None,
        synthetic: 0,
        profile: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let val = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--trace" => a.trace = Some(val),
            "--experts" => a.experts = val,
            "--marks" => a.marks = Some(val),
            "--gpu1-gib" => a.gpu1_gib = val.parse().expect("--gpu1-gib"),
            "--gpu0-gib" => a.gpu0_gib = val.parse().expect("--gpu0-gib"),
            "--ram-gib" => a.ram_gib = val.parse().expect("--ram-gib"),
            "--json" => a.json = Some(val),
            "--rank-out" => a.rank_out = Some(val),
            "--synthetic" => a.synthetic = val.parse().expect("--synthetic"),
            "--profile" => a.profile = Some(val),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    a
}

/// The marks of a profile run: (name, trace byte offset, profile row) at each phase start.
fn read_marks(path: &str) -> Vec<(String, u64, u64)> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = Vec::new();
    let num = |obj: &str, key: &str| {
        obj.split(key).nth(1).and_then(|s| s.trim().split(|c: char| !c.is_ascii_digit()).next()).and_then(|s| s.parse::<u64>().ok())
    };
    if let Some(at) = text.find("\"marks\"") {
        for obj in text[at..].split('{').skip(1) {
            let obj = &obj[..obj.find('}').unwrap_or(obj.len())];
            let name = obj.split("\"name\":").nth(1).and_then(|s| s.split('"').nth(1)).map(str::to_string);
            if let (Some(n), Some(b), Some(r)) = (name, num(obj, "\"trace_bytes\":"), num(obj, "\"profile_rows\":")) {
                let end = n == "end";
                out.push((n, b, r));
                if end {
                    break;
                }
            }
        }
    }
    out
}

/// Per decode token time from the sink profile (profile.tsv: one row per MoE layer call), per run phase.
fn profile_report(path: &str, marks: &[(String, u64, u64)], rep: &mut Report) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let col = |n: &str| head.iter().position(|h| *h == n);
    let (ph, tok, tot, cw, wio, oth) =
        (col("phase"), col("token"), col("total_us"), col("compute_wall_us"), col("wait_io_us"), col("other_wall_us"));
    let (Some(ph), Some(tok), Some(tot), Some(cw), Some(wio), Some(oth)) = (ph, tok, tot, cw, wio, oth) else { return };
    // phase name of profile row i
    let phase_of = |i: u64| marks.iter().rev().find(|m| m.2 <= i).map(|m| m.0.as_str()).unwrap_or("load");
    // the profile's token field restarts per request: a phase's decode tokens = its rows / MoE layers per token
    let mut acc: BTreeMap<String, (BTreeMap<u64, ()>, [f64; 4], u64)> = BTreeMap::new();
    let mut layer_ids: BTreeMap<u64, ()> = BTreeMap::new();
    for (i, line) in lines.enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < head.len() || f[ph] != "decode" {
            continue;
        }
        let v = |c: usize| f[c].parse::<f64>().unwrap_or(0.0);
        let name = phase_of(i as u64);
        let key = if name.starts_with("chat") { "chat" } else if name.starts_with("code") { "code" } else if name.starts_with("long") { "long" } else if name.starts_with("fill4k") { name } else { name };
        let e = acc.entry(key.to_string()).or_default();
        let _ = tok;
        if let Some(lc) = col("layer") {
            layer_ids.insert(f[lc].parse::<u64>().unwrap_or(0), ());
        }
        e.1[0] += v(tot);
        e.1[1] += v(cw);
        e.1[2] += v(wio);
        e.1[3] += v(oth);
        e.2 += 1;
    }
    rep.line("\nsink decode time per token (profile; ms; the rest of the token is the GPU graph + tier sync):".into());
    rep.line(format!("  {:<10} {:>7} {:>8} {:>9} {:>9} {:>9} {:>9}", "phase", "tokens", "layers/t", "sink_ms", "cpu_ms", "io_wait", "other"));
    let mut js = Vec::new();
    let per_tok = layer_ids.len().max(1) as f64;
    for (k, (_, s, rows)) in &acc {
        let n = (*rows as f64 / per_tok).max(1.0);
        rep.line(format!(
            "  {:<10} {:>7.0} {:>8.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2}",
            k, n, per_tok, s[0] / n / 1e3, s[1] / n / 1e3, s[2] / n / 1e3, s[3] / n / 1e3
        ));
        js.push(format!("{{\"phase\":\"{k}\",\"tokens\":{n:.0},\"sink_ms\":{:.3},\"cpu_ms\":{:.3},\"io_wait_ms\":{:.3},\"other_ms\":{:.3}}}",
            s[0] / n / 1e3, s[1] / n / 1e3, s[2] / n / 1e3, s[3] / n / 1e3));
    }
    rep.put("profile", format!("[{}]", js.join(",")));
}

/// One phase name per token from the profile run's marks (trace byte offset at each phase start).
fn phases(tokens: &[Token], marks: Option<&str>) -> Vec<String> {
    let mut m: Vec<(u64, String)> = Vec::new();
    if let Some(path) = marks {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        // minimal scan of "marks": [{"name": "...", ..., "trace_bytes": N, ...}] (stdlib-only JSON reading)
        if let Some(at) = text.find("\"marks\"") {
            for obj in text[at..].split('{').skip(1) {
                let end = obj.find('}').unwrap_or(obj.len());
                let obj = &obj[..end];
                let name = obj.split("\"name\":").nth(1).and_then(|s| s.split('"').nth(1)).map(str::to_string);
                let bytes = obj
                    .split("\"trace_bytes\":")
                    .nth(1)
                    .and_then(|s| s.trim().split(|c: char| !c.is_ascii_digit()).next())
                    .and_then(|s| s.parse::<u64>().ok());
                if let (Some(n), Some(b)) = (name, bytes) {
                    m.push((b, n));
                }
                if obj.contains("\"end\"") {
                    break;
                }
            }
        }
    }
    tokens
        .iter()
        .map(|t| {
            m.iter().rev().find(|(b, _)| *b <= t.offset).map(|(_, n)| n.clone()).unwrap_or_else(|| "all".into())
        })
        .collect()
}

fn category(phase: &str) -> &'static str {
    if phase.starts_with("chat") {
        "chat"
    } else if phase.starts_with("code") {
        "code"
    } else if phase.starts_with("long") || phase.starts_with("fill4k") {
        "long"
    } else if phase == "bench" {
        "bench"
    } else {
        "all"
    }
}

fn synthetic(n_tokens: usize, n_layers: usize, n_experts: usize) -> Vec<Token> {
    // Zipf(1.0) per layer over a per-layer permutation, plus token-to-token stickiness (40 % repeat)
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let weights: Vec<f64> = (1..=n_experts).map(|r| 1.0 / r as f64).collect();
    let total: f64 = weights.iter().sum();
    let cdf: Vec<f64> = weights.iter().scan(0.0, |s, w| { *s += w / total; Some(*s) }).collect();
    let perms: Vec<Vec<u16>> = (0..n_layers)
        .map(|l| {
            let mut p: Vec<u16> = (0..n_experts as u16).collect();
            p.rotate_left((l * 37) % n_experts);
            p
        })
        .collect();
    let mut prev: Vec<Vec<u16>> = vec![Vec::new(); n_layers];
    (0..n_tokens)
        .map(|ti| Token {
            segment: (ti / 256) as u32,
            offset: ti as u64,
            id: Some((ti % 61) as i32),
            layers: (0..n_layers)
                .map(|l| {
                    let mut s: Vec<u16> = Vec::new();
                    while s.len() < 10 {
                        let e = if !prev[l].is_empty() && rnd() < 0.4 {
                            prev[l][(rnd() * prev[l].len() as f64) as usize % prev[l].len()]
                        } else {
                            let u = rnd();
                            perms[l][cdf.partition_point(|&c| c < u).min(n_experts - 1)]
                        };
                        if !s.contains(&e) {
                            s.push(e);
                        }
                    }
                    prev[l] = s.clone();
                    (l as u16, s)
                })
                .collect(),
        })
        .collect()
}

fn pad(b: u64, a: u64) -> u64 {
    b.div_ceil(a) * a
}

struct Report {
    text: String,
    json: BTreeMap<String, String>,
}

impl Report {
    fn line(&mut self, s: String) {
        self.text.push_str(&s);
        self.text.push('\n');
    }
    fn put(&mut self, k: &str, v: String) {
        self.json.insert(k.to_string(), v);
    }
}

fn main() {
    let a = args();
    let ex = if a.experts.is_empty() {
        let mut e = Experts::default();
        e.bytes = vec![vec![3_200_000; 512]; 48];
        e
    } else {
        Experts::load(&a.experts).expect("experts.tsv")
    };
    let (nl, ne) = (ex.n_layers(), ex.n_experts());
    let tokens: Vec<Token> = if a.synthetic > 0 {
        synthetic(a.synthetic, nl, ne)
    } else {
        let recs = trace::read(a.trace.as_deref().expect("--trace")).expect("trace");
        trace::decode_tokens(&recs)
    };
    let bytes: Vec<u64> = (0..nl * ne).map(|k| ex.get(k / ne, k % ne)).collect();
    let mut rep = Report { text: String::new(), json: BTreeMap::new() };
    let ph = phases(&tokens, a.marks.as_deref());

    // ---- geometry: slot strides (SYCL tier pads each role to 4 KiB; the RAM cache pages each role)
    let max_expert = bytes.iter().copied().max().unwrap_or(0);
    let gpu_stride = pad(max_expert, 3 * 4096) + 3 * 4096;
    let ram_stride = pad(max_expert, 4096) + 3 * 4096;
    let gib = (1u64 << 30) as f64;
    let g1 = (a.gpu1_gib * gib / gpu_stride as f64) as usize;
    let g0 = (a.gpu0_gib * gib / gpu_stride as f64) as usize;
    let rs = (a.ram_gib * gib / ram_stride as f64) as usize;
    let routed_bytes: u64 = bytes.iter().sum();
    rep.line(format!(
        "model: {nl} layers x {ne} experts, routed {:.1} GB, expert {:.2}-{:.2} MB (mean {:.2}); stride gpu {:.2} MB ram {:.2} MB",
        routed_bytes as f64 / 1e9,
        bytes.iter().copied().filter(|&b| b > 0).min().unwrap_or(0) as f64 / 1e6,
        max_expert as f64 / 1e6,
        routed_bytes as f64 / (nl * ne) as f64 / 1e6,
        gpu_stride as f64 / 1e6,
        ram_stride as f64 / 1e6
    ));
    rep.line(format!(
        "slots: gpu1 {g1} ({:.1} GiB)  gpu0 {g0} ({:.1} GiB)  ram {rs} ({:.1} GiB)  = {:.1} % of {} experts",
        a.gpu1_gib,
        a.gpu0_gib,
        a.ram_gib,
        100.0 * (g1 + g0 + rs) as f64 / (nl * ne) as f64,
        nl * ne
    ));
    rep.put("slots", format!("{{\"gpu1\":{g1},\"gpu0\":{g0},\"ram\":{rs}}}"));

    // ---- trace summary
    let n_tok = tokens.len();
    let mut per_phase: BTreeMap<String, usize> = BTreeMap::new();
    for p in &ph {
        *per_phase.entry(p.clone()).or_default() += 1;
    }
    let accesses: usize = tokens.iter().map(|t| t.layers.iter().map(|(_, v)| v.len()).sum::<usize>()).sum();
    let layers_per_tok = tokens.iter().map(|t| t.layers.len()).sum::<usize>() as f64 / n_tok.max(1) as f64;
    rep.line(format!(
        "trace: {n_tok} decode tokens, {} segments, {accesses} expert selections, {:.1} MoE layers/token, {:.2} experts/layer",
        tokens.last().map_or(0, |t| t.segment + 1),
        layers_per_tok,
        accesses as f64 / (n_tok as f64 * layers_per_tok).max(1.0)
    ));
    rep.line(format!("phases: {per_phase:?}"));
    rep.put("tokens", n_tok.to_string());

    // ---- frequency, skew and coverage
    let rank = sim::rank_by_frequency(&tokens, nl, ne);
    let total_sel: u64 = rank.iter().map(|r| r.1).sum();
    let used = rank.iter().filter(|r| r.1 > 0).count();
    let mut cover = String::new();
    let mut cov_json = Vec::new();
    for frac in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] {
        let n = (frac * (nl * ne) as f64) as usize;
        let c: u64 = rank.iter().take(n).map(|r| r.1).sum();
        let pct = 100.0 * c as f64 / total_sel.max(1) as f64;
        let _ = write!(cover, " top{:.0}%={:.1}%", frac * 100.0, pct);
        cov_json.push(format!("[{frac},{pct:.2}]"));
    }
    rep.line(format!(
        "skew (oracle static, global): experts ever used {used}/{} ({:.1} %); selections covered by the hottest x % of experts:{cover}",
        nl * ne,
        100.0 * used as f64 / (nl * ne) as f64
    ));
    rep.put("coverage", format!("[{}]", cov_json.join(",")));
    // per layer: entropy and the share the layer's top 10 % take
    let mut per_layer = vec![vec![0u64; ne]; nl];
    for &(k, c) in &rank {
        per_layer[k as usize / ne][k as usize % ne] = c;
    }
    let mut lay = String::new();
    let mut lay_json = Vec::new();
    for (l, counts) in per_layer.iter().enumerate() {
        let tot: u64 = counts.iter().sum();
        if tot == 0 {
            continue;
        }
        let h: f64 = counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / tot as f64;
                -p * p.log2()
            })
            .sum();
        let mut s = counts.clone();
        s.sort_unstable_by(|a, b| b.cmp(a));
        let top10: u64 = s.iter().take(ne / 10).sum();
        let top10p = 100.0 * top10 as f64 / tot as f64;
        if l % 4 == 0 {
            let _ = write!(lay, " L{l}:H={h:.1},t10={top10p:.0}%");
        }
        lay_json.push(format!("[{l},{h:.3},{top10p:.2}]"));
    }
    rep.line(format!("per layer (entropy bits of {:.1} max, share of the layer's top 10 %):{lay}", (ne as f64).log2()));
    rep.put("per_layer", format!("[{}]", lay_json.join(",")));

    // ---- temporal reuse and next-layer predictability
    let mut reuse1 = 0u64;
    let mut reuse8 = 0u64;
    let mut sel = 0u64;
    let mut hist: Vec<Vec<HashSet<u16>>> = vec![Vec::new(); nl];
    for t in &tokens {
        for (l, ids) in &t.layers {
            let l = *l as usize;
            if l >= nl {
                continue;
            }
            let h = &mut hist[l];
            for e in ids {
                sel += 1;
                if h.last().is_some_and(|s| s.contains(e)) {
                    reuse1 += 1;
                }
                if h.iter().rev().take(8).any(|s| s.contains(e)) {
                    reuse8 += 1;
                }
            }
            h.push(ids.iter().copied().collect());
            if h.len() > 8 {
                h.remove(0);
            }
        }
    }
    rep.line(format!(
        "temporal reuse (same layer): previous token {:.1} %, last 8 tokens {:.1} %",
        100.0 * reuse1 as f64 / sel.max(1) as f64,
        100.0 * reuse8 as f64 / sel.max(1) as f64
    ));
    rep.put("reuse", format!("[{:.4},{:.4}]", reuse1 as f64 / sel.max(1) as f64, reuse8 as f64 / sel.max(1) as f64));
    // co-activation table layer l -> l+1, trained on even segments, scored on odd segments: recall@k of the next layer
    let mut co: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); ne]; nl];
    for l in 0..nl {
        for e in 0..ne {
            co[l][e] = Vec::new();
        }
    }
    let mut table: BTreeMap<(usize, u16), BTreeMap<u16, u32>> = BTreeMap::new();
    for t in tokens.iter().filter(|t| t.segment % 2 == 0) {
        for w in t.layers.windows(2) {
            let (l0, a0) = (&w[0].0, &w[0].1);
            let (l1, a1) = (&w[1].0, &w[1].1);
            if *l1 != *l0 + 1 {
                continue;
            }
            for &x in a0 {
                let row = table.entry((*l0 as usize, x)).or_default();
                for &y in a1 {
                    *row.entry(y).or_default() += 1;
                }
            }
        }
    }
    let mut recall = BTreeMap::<usize, (u64, u64, u64)>::new(); // k -> (co hits, prev-token hits, union hits)
    let mut denom = 0u64;
    let mut prev_tok: Vec<Vec<u16>> = vec![Vec::new(); nl];
    for t in tokens.iter() {
        let test = t.segment % 2 == 1;
        for w in t.layers.windows(2) {
            let (l0, a0) = (w[0].0 as usize, &w[0].1);
            let (l1, a1) = (w[1].0 as usize, &w[1].1);
            if l1 != l0 + 1 || l1 >= nl {
                continue;
            }
            if test {
                let mut score: BTreeMap<u16, u32> = BTreeMap::new();
                for &x in a0 {
                    if let Some(row) = table.get(&(l0, x)) {
                        for (&y, &c) in row {
                            *score.entry(y).or_default() += c;
                        }
                    }
                }
                let mut ranked: Vec<(u16, u32)> = score.into_iter().collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                denom += a1.len() as u64;
                for k in [10usize, 20, 40, 64] {
                    let top: HashSet<u16> = ranked.iter().take(k).map(|r| r.0).collect();
                    let prev: HashSet<u16> = prev_tok[l1].iter().copied().collect();
                    let e = recall.entry(k).or_default();
                    for y in a1 {
                        e.0 += top.contains(y) as u64;
                        e.1 += prev.contains(y) as u64;
                        // union: previous token's set plus the co-activation top (k - |prev|)
                        let fill: HashSet<u16> = ranked
                            .iter()
                            .map(|r| r.0)
                            .filter(|x| !prev.contains(x))
                            .take(k.saturating_sub(prev.len()))
                            .collect();
                        e.2 += (prev.contains(y) || fill.contains(y)) as u64;
                    }
                }
            }
        }
        for (l, ids) in &t.layers {
            if (*l as usize) < nl {
                prev_tok[*l as usize] = ids.clone();
            }
        }
    }
    let mut rl = String::new();
    let mut rj = Vec::new();
    for (k, (c, p, u)) in &recall {
        let d = denom.max(1) as f64;
        let _ = write!(rl, " k={k}: coact {:.1}% prev-token {:.1}% union {:.1}%;", 100.0 * *c as f64 / d, 100.0 * *p as f64 / d, 100.0 * *u as f64 / d);
        rj.push(format!("[{k},{:.4},{:.4},{:.4}]", *c as f64 / d, *p as f64 / d, *u as f64 / d));
    }
    rep.line(format!("next-layer prediction recall (train even segments, test odd):{rl}"));
    rep.put("next_layer_recall", format!("[{}]", rj.join(",")));

    // ---- tier-4 (Engram-style routing table): the experts a layer selects, predicted from the token ids alone
    if tokens.iter().any(|t| t.id.is_some()) {
        type Table = std::collections::HashMap<(u16, u64), BTreeMap<u16, u32>>;
        let (mut uni, mut bi): (Table, Table) = (Default::default(), Default::default());
        let key2 = |a: i32, b: i32| ((a as u32 as u64) << 32) | (b as u32 as u64);
        let mut prev: Option<i32> = None;
        let mut last_seg = u32::MAX;
        for t in &tokens {
            if t.segment != last_seg {
                prev = None;
                last_seg = t.segment;
            }
            let Some(id) = t.id else { prev = None; continue };
            if t.segment % 2 == 0 {
                for (l, ids) in &t.layers {
                    for &e in ids {
                        *uni.entry((*l, id as u32 as u64)).or_default().entry(e).or_default() += 1;
                        if let Some(p) = prev {
                            *bi.entry((*l, key2(p, id))).or_default().entry(e).or_default() += 1;
                        }
                    }
                }
            }
            prev = Some(id);
        }
        let mut hits = BTreeMap::<usize, (u64, u64)>::new(); // k -> (uni-or-bi hits, uni hits)
        let (mut denom, mut covered_bi, mut covered_uni, mut layers_tested) = (0u64, 0u64, 0u64, 0u64);
        prev = None;
        last_seg = u32::MAX;
        let top = |row: Option<&BTreeMap<u16, u32>>, k: usize| -> HashSet<u16> {
            let Some(row) = row else { return HashSet::new() };
            let mut v: Vec<(&u16, &u32)> = row.iter().collect();
            v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            v.into_iter().take(k).map(|x| *x.0).collect()
        };
        for t in &tokens {
            if t.segment != last_seg {
                prev = None;
                last_seg = t.segment;
            }
            let Some(id) = t.id else { prev = None; continue };
            if t.segment % 2 == 1 {
                for (l, ids) in &t.layers {
                    layers_tested += 1;
                    let u = uni.get(&(*l, id as u32 as u64));
                    let b = prev.and_then(|p| bi.get(&(*l, key2(p, id))));
                    covered_uni += u.is_some() as u64;
                    covered_bi += b.is_some() as u64;
                    denom += ids.len() as u64;
                    for k in [10usize, 20, 40] {
                        let pu = top(u, k);
                        let pb = if b.is_some() { top(b, k) } else { pu.clone() };
                        let e = hits.entry(k).or_default();
                        for x in ids {
                            e.0 += pb.contains(x) as u64;
                            e.1 += pu.contains(x) as u64;
                        }
                    }
                }
            }
            prev = Some(id);
        }
        let d = denom.max(1) as f64;
        let lt = layers_tested.max(1) as f64;
        let mut line = String::new();
        let mut js = Vec::new();
        for (k, (b, u)) in &hits {
            let _ = write!(line, " k={k}: bigram->unigram {:.1}% unigram {:.1}%;", 100.0 * *b as f64 / d, 100.0 * *u as f64 / d);
            js.push(format!("[{k},{:.4},{:.4}]", *b as f64 / d, *u as f64 / d));
        }
        rep.line(format!(
            "tier-4 routing table (keys seen in even segments: unigram {:.1} %, bigram {:.1} % of odd-segment layers): recall{line}",
            100.0 * covered_uni as f64 / lt,
            100.0 * covered_bi as f64 / lt
        ));
        rep.put("routing_table_recall", format!("[{}]", js.join(",")));
    }

    // ---- policy simulation
    let current = |name: &str| Policy {
        name: name.into(),
        pinned: PinnedCfg::Promote { slots: g1, warmup: 32 },
        gpu0: TierCfg { slots: g0, score: Score::Decay(16.0), guarded: true, per_layer: false, min_count: 2.5 },
        ram: TierCfg { slots: rs, score: Score::Decay(2.0), guarded: false, per_layer: true, min_count: 0.0 },
        exclusive: false,
        ram_heat_all: false,
    };
    // splits: (calibration tokens, test tokens, label)
    let even: Vec<Token> = tokens.iter().filter(|t| t.segment % 2 == 0).cloned().collect();
    let odd: Vec<Token> = tokens.iter().filter(|t| t.segment % 2 == 1).cloned().collect();
    let cats: Vec<&str> = ph.iter().map(|p| category(p)).collect();
    let cal_cat: Vec<Token> = tokens.iter().zip(&cats).filter(|(_, c)| matches!(**c, "bench" | "chat")).map(|(t, _)| t.clone()).collect();
    let test_cat: Vec<Token> = tokens.iter().zip(&cats).filter(|(_, c)| matches!(**c, "code" | "long")).map(|(t, _)| t.clone()).collect();
    let mut splits: Vec<(&str, &[Token], &[Token])> = vec![("all (ranked on itself = oracle)", &tokens, &tokens), ("odd segments (ranked on even)", &even, &odd)];
    if !cal_cat.is_empty() && !test_cat.is_empty() {
        splits.push(("code+long (ranked on bench+chat)", &cal_cat, &test_cat));
    }
    let mut sim_json = Vec::new();
    for (label, cal, test) in splits {
        let r = sim::rank_by_frequency(cal, nl, ne);
        let keys: Vec<u32> = r.iter().map(|x| x.0).collect();
        let top = |from: usize, n: usize| keys.iter().skip(from).take(n).copied().collect::<Vec<u32>>();
        let static_tier = |n| TierCfg { slots: n, score: Score::Decay(f64::INFINITY), guarded: true, per_layer: false, min_count: 0.0 };
        let policies = vec![
            current("current (promote@32, gpu0 decay16 guarded, ram count_decay2 per-layer)"),
            Policy { name: "A: ranked GPU1 preload".into(), pinned: PinnedCfg::Static(top(0, g1)), ..current("") },
            Policy {
                name: "B: A + gpu0 decay256 guarded".into(),
                pinned: PinnedCfg::Static(top(0, g1)),
                gpu0: TierCfg { slots: g0, score: Score::Decay(256.0), guarded: true, per_layer: false, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "C: B + ram decay256 global guarded, exclusive".into(),
                pinned: PinnedCfg::Static(top(0, g1)),
                gpu0: TierCfg { slots: g0, score: Score::Decay(256.0), guarded: true, per_layer: false, min_count: 0.0 },
                ram: TierCfg { slots: rs, score: Score::Decay(256.0), guarded: true, per_layer: false, min_count: 0.0 },
                exclusive: true,
                ram_heat_all: true,
            },
            Policy {
                name: "D: C with ram LRU (always admit)".into(),
                pinned: PinnedCfg::Static(top(0, g1)),
                gpu0: TierCfg { slots: g0, score: Score::Decay(256.0), guarded: true, per_layer: false, min_count: 0.0 },
                ram: TierCfg { slots: rs, score: Score::Lru, guarded: false, per_layer: false, min_count: 0.0 },
                exclusive: true,
                ram_heat_all: true,
            },
            Policy {
                name: "E: C with ram decay32".into(),
                pinned: PinnedCfg::Static(top(0, g1)),
                gpu0: TierCfg { slots: g0, score: Score::Decay(256.0), guarded: true, per_layer: false, min_count: 0.0 },
                ram: TierCfg { slots: rs, score: Score::Decay(32.0), guarded: true, per_layer: false, min_count: 0.0 },
                exclusive: true,
                ram_heat_all: true,
            },
            Policy {
                name: "R1: current + ram decay32 global guarded, exclusive".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(32.0), guarded: true, per_layer: false, min_count: 0.0 },
                exclusive: true,
                ram_heat_all: true,
                ..current("")
            },
            Policy {
                name: "R2: current + ram LRU global".into(),
                ram: TierCfg { slots: rs, score: Score::Lru, guarded: false, per_layer: false, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "R3: current + ram count_decay h=32 per-layer (AE_RAM_HALF_LIFE=32)".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(32.0), guarded: false, per_layer: true, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "R4: current + ram count_decay h=8 per-layer".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(8.0), guarded: false, per_layer: true, min_count: 0.0 },
                ..current("")
            },
            Policy { name: "R5: current + ram exclusive only".into(), exclusive: true, ..current("") },
            Policy { name: "R6: current + ram heat from all accesses".into(), ram_heat_all: true, ..current("") },
            Policy {
                name: "R7: current + ram guarded per-layer h=2".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(2.0), guarded: true, per_layer: true, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "R8: current + ram global h=2 (uniform -> global)".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(2.0), guarded: false, per_layer: false, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "R9: current + ram exclusive + heat all + h=32 per-layer".into(),
                ram: TierCfg { slots: rs, score: Score::Decay(32.0), guarded: false, per_layer: true, min_count: 0.0 },
                exclusive: true,
                ram_heat_all: true,
                ..current("")
            },
            Policy {
                name: "A1: current + ram ARC per-layer".into(),
                ram: TierCfg { slots: rs, score: Score::Arc, guarded: false, per_layer: true, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "A2: current + ram ARC global".into(),
                ram: TierCfg { slots: rs, score: Score::Arc, guarded: false, per_layer: false, min_count: 0.0 },
                ..current("")
            },
            Policy {
                name: "A3: current + ram ARC global, exclusive".into(),
                ram: TierCfg { slots: rs, score: Score::Arc, guarded: false, per_layer: false, min_count: 0.0 },
                exclusive: true,
                ..current("")
            },
            Policy {
                name: "G2: current + gpu0 min count 4".into(),
                gpu0: TierCfg { slots: g0, score: Score::Decay(16.0), guarded: true, per_layer: false, min_count: 4.0 },
                ..current("")
            },
            Policy {
                name: "G1: current + gpu0 half-life 64".into(),
                gpu0: TierCfg { slots: g0, score: Score::Decay(64.0), guarded: true, per_layer: false, min_count: 2.5 },
                ..current("")
            },
            Policy {
                name: "F: all static ranked (gpu1, gpu0, ram = next ranks; no admission)".into(),
                pinned: PinnedCfg::Static(top(0, g1 + g0)),
                gpu0: TierCfg { slots: 0, ..static_tier(0) },
                ram: TierCfg { slots: 0, ..static_tier(0) },
                exclusive: true,
                ram_heat_all: true,
            },
        ];
        // F's RAM: static ranks g1+g0 .. +rs, simulated as pinned too but counted as RAM below
        rep.line(format!("\nsimulation [{label}] tokens cal {} test {}:", cal.len(), test.len()));
        rep.line(format!("  {:<74} {:>6} {:>6} {:>6} {:>6} {:>9} {:>8}", "policy", "gpu1%", "gpu0%", "ram%", "nvme%", "nvmeMB/t", "upl/tok"));
        for p in &policies {
            let mut res = sim::run(p, test, &bytes, nl, ne);
            if p.name.starts_with("F:") {
                // split the static set's hits into the GPU part (first g1 + g0 ranks) and a static RAM part
                let ram_set: HashSet<u32> = top(g1 + g0, rs).into_iter().collect();
                let mut ram_hits = 0u64;
                let mut ram_bytes = 0u64;
                let mut all = 0u64;
                for t in test {
                    for (l, ids) in &t.layers {
                        for &e in ids {
                            let k = *l as u32 * ne as u32 + e as u32;
                            if ram_set.contains(&k) {
                                ram_hits += 1;
                                ram_bytes += bytes[k as usize];
                            }
                            all += 1;
                        }
                    }
                }
                let _ = all;
                res.ram = ram_hits;
                res.nvme -= ram_hits.min(res.nvme);
                res.nvme_bytes -= ram_bytes.min(res.nvme_bytes);
                res.ram_hit_bytes = ram_bytes;
                // F's GPU set is g1 + g0 static: report the g0 share as gpu0
                let g0_set: HashSet<u32> = top(g1, g0).into_iter().collect();
                let mut g0_hits = 0u64;
                for t in test {
                    for (l, ids) in &t.layers {
                        for &e in ids {
                            g0_hits += g0_set.contains(&(*l as u32 * ne as u32 + e as u32)) as u64;
                        }
                    }
                }
                res.gpu0 = g0_hits;
                res.gpu1 -= g0_hits.min(res.gpu1);
            }
            rep.line(format!(
                "  {:<74} {:>6.1} {:>6.1} {:>6.1} {:>6.1} {:>9.1} {:>8.1}",
                p.name,
                100.0 * res.rate(res.gpu1),
                100.0 * res.rate(res.gpu0),
                100.0 * res.rate(res.ram),
                100.0 * res.rate(res.nvme),
                res.nvme_mb_per_token(),
                res.gpu0_uploads as f64 / res.tokens.max(1) as f64
            ));
            sim_json.push(format!(
                "{{\"split\":\"{label}\",\"policy\":\"{}\",\"gpu1\":{:.4},\"gpu0\":{:.4},\"ram\":{:.4},\"nvme\":{:.4},\"nvme_mb_tok\":{:.2},\"gpu0_upload_mb_tok\":{:.2}}}",
                p.name,
                res.rate(res.gpu1),
                res.rate(res.gpu0),
                res.rate(res.ram),
                res.rate(res.nvme),
                res.nvme_mb_per_token(),
                res.gpu0_upload_bytes as f64 / res.tokens.max(1) as f64 / 1e6
            ));
        }
    }
    rep.put("sim", format!("[{}]", sim_json.join(",")));
    if let Some(p) = &a.profile {
        let marks = a.marks.as_deref().map(read_marks).unwrap_or_default();
        profile_report(p, &marks, &mut rep);
    }
    print!("{}", rep.text);
    if let Some(path) = &a.json {
        let body: Vec<String> = rep.json.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        std::fs::write(path, format!("{{{}}}\n", body.join(","))).expect("--json");
    }
    if let Some(path) = &a.rank_out {
        let mut s = String::from("layer\texpert\tcount\tbytes\n");
        for (k, c) in rank.iter().filter(|r| r.1 > 0) {
            let _ = writeln!(s, "{}\t{}\t{}\t{}", *k as usize / ne, *k as usize % ne, c, bytes[*k as usize]);
        }
        std::fs::write(path, s).expect("--rank-out");
    }
}
