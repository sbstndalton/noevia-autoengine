//! union-stats: how big is a verify batch's expert union on real decode routing?
//!
//! Reads an `AECT0001` trace (written by the sink's `aec_trace_route`), cuts each request's decode tokens into
//! non-overlapping windows of 2, 3 and 4 consecutive tokens (a simulated verify batch), plans every MoE layer of
//! every window through `verify_batch::plan::plan` and reports the union size U per layer (mean / p50 / p90) against
//! ntok x k, plus the overlap o between consecutive tokens' expert sets (|A n B| / k) and what the plan's estimate
//! U ~ k (1 + (ntok - 1)(1 - o)) predicts from it.
//!
//! Usage: union-stats <trace.bin>   (markdown on stdout)

use std::collections::BTreeMap;
use verify_batch::{plan, trace};

fn pct(sorted: &[usize], p: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize; // nearest rank
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn mean_usize(v: &[usize]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<usize>() as f64 / v.len() as f64 }
}

fn mean_f(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

struct Window {
    u: BTreeMap<u16, Vec<usize>>, // layer -> union sizes
    mult_hist: Vec<u64>,          // multiplicity -> union members
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: union-stats <trace.bin>");
        std::process::exit(2);
    }
    let bytes = match std::fs::read(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{}: {e}", args[1]);
            std::process::exit(1);
        }
    };
    let recs = match trace::parse(&bytes) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{}: {e}", args[1]);
            std::process::exit(1);
        }
    };
    let (mut n_begin, mut n_begin_dec, mut n_route, mut n_prefill) = (0usize, 0usize, 0usize, 0usize);
    for r in &recs {
        match r {
            trace::Record::Begin { decode, .. } => {
                n_begin += 1;
                n_begin_dec += *decode as usize;
            }
            trace::Record::Route { .. } => n_route += 1,
            trace::Record::Prefill { .. } => n_prefill += 1,
        }
    }
    let tokens = trace::decode_tokens(&recs);
    let mut k_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut layer_hist: BTreeMap<usize, usize> = BTreeMap::new();
    for t in &tokens {
        *layer_hist.entry(t.layers.len()).or_default() += 1;
        for (_, ids) in &t.layers {
            *k_hist.entry(ids.len()).or_default() += 1;
        }
    }
    let k = k_hist.iter().max_by_key(|(_, &c)| c).map(|(&k, _)| k).unwrap_or(0);
    let mut segs: BTreeMap<u32, Vec<&trace::Token>> = BTreeMap::new();
    for t in &tokens {
        segs.entry(t.segment).or_default().push(t);
    }

    println!("trace: `{}` ({} bytes)\n", args[1], bytes.len());
    println!("- records: {} begin ({} decode), {} route, {} prefill", n_begin, n_begin_dec, n_route, n_prefill);
    println!("- decode tokens: {} in {} request segments (tokens per segment: {})", tokens.len(), segs.len(),
        segs.values().map(|v| v.len().to_string()).collect::<Vec<_>>().join(", "));
    println!("- MoE layers per token: {:?}; experts per route (k): {:?}; using k = {}\n", layer_hist, k_hist, k);
    if tokens.len() < 2 || k == 0 {
        println!("not enough decode routing in this trace for verify-batch statistics");
        return;
    }

    let layer_map = |t: &trace::Token| -> BTreeMap<u16, Vec<i32>> { t.layers.iter().cloned().collect() };

    // overlap between consecutive tokens (lag 1) and lag 2, per layer
    let mut o1: BTreeMap<u16, Vec<f64>> = BTreeMap::new();
    let mut o2_all: Vec<f64> = Vec::new();
    for toks in segs.values() {
        let maps: Vec<_> = toks.iter().map(|t| layer_map(t)).collect();
        for lag in [1usize, 2] {
            for i in lag..maps.len() {
                for (layer, a) in &maps[i] {
                    if let Some(b) = maps[i - lag].get(layer) {
                        let shared = a.iter().filter(|e| b.contains(e)).count();
                        let o = shared as f64 / k as f64;
                        if lag == 1 { o1.entry(*layer).or_default().push(o) } else { o2_all.push(o) }
                    }
                }
            }
        }
    }
    let o_all: Vec<f64> = o1.values().flatten().copied().collect();
    let o_mean = mean_f(&o_all);

    let mut windows: BTreeMap<usize, Window> = BTreeMap::new();
    for ntok in [2usize, 3, 4] {
        let mut w = Window { u: BTreeMap::new(), mult_hist: vec![0; ntok + 1] };
        for toks in segs.values() {
            for chunk in toks.chunks_exact(ntok) {
                let maps: Vec<_> = chunk.iter().map(|t| layer_map(t)).collect();
                for layer in maps[0].keys() {
                    if !maps.iter().all(|m| m.contains_key(layer)) {
                        continue;
                    }
                    let mut ids = vec![-1i32; ntok * k];
                    for (t, m) in maps.iter().enumerate() {
                        for (j, &e) in m[layer].iter().take(k).enumerate() {
                            ids[t * k + j] = e;
                        }
                    }
                    let p = plan::plan(&ids, ntok, k, None).expect("valid plan input");
                    w.u.entry(*layer).or_default().push(p.uni.len());
                    for &m in &p.mult {
                        w.mult_hist[m as usize] += 1;
                    }
                }
            }
        }
        windows.insert(ntok, w);
    }

    println!("## Summary (all layers)\n");
    println!("overlap o (lag 1, |A n B| / k): mean {:.3}, over {} consecutive (token, layer) pairs; lag 2: mean {:.3}\n",
        o_mean, o_all.len(), mean_f(&o2_all));
    println!("| ntok | windows | layer samples | ntok x k | mean U | p50 | p90 | min | max | U / k (read multiplier) | plan estimate k(1+(ntok-1)(1-o)) | union members by multiplicity (1..ntok) |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (&ntok, w) in &windows {
        let mut all: Vec<usize> = w.u.values().flatten().copied().collect();
        all.sort_unstable();
        let nwin = segs.values().map(|v| v.len() / ntok).sum::<usize>();
        let tot: u64 = w.mult_hist.iter().sum();
        let hist = (1..=ntok).map(|m| format!("{:.1}%", 100.0 * w.mult_hist[m] as f64 / tot.max(1) as f64)).collect::<Vec<_>>().join(" / ");
        println!("| {} | {} | {} | {} | {:.2} | {} | {} | {} | {} | {:.3} | {:.2} | {} |", ntok, nwin, all.len(), ntok * k,
            mean_usize(&all), pct(&all, 50.0), pct(&all, 90.0), all.first().unwrap_or(&0), all.last().unwrap_or(&0),
            mean_usize(&all) / k as f64, k as f64 * (1.0 + (ntok as f64 - 1.0) * (1.0 - o_mean)), hist);
    }

    println!("\n## Per request segment\n");
    println!("| segment | decode tokens | o (lag 1) | mean U ntok=3 | U/k ntok=3 |");
    println!("|---|---|---|---|---|");
    for (seg, toks) in &segs {
        let maps: Vec<_> = toks.iter().map(|t| layer_map(t)).collect();
        let mut os = Vec::new();
        for i in 1..maps.len() {
            for (layer, a) in &maps[i] {
                if let Some(b) = maps[i - 1].get(layer) {
                    os.push(a.iter().filter(|e| b.contains(e)).count() as f64 / k as f64);
                }
            }
        }
        let mut us = Vec::new();
        for chunk in maps.chunks_exact(3) {
            for (layer, a) in &chunk[0] {
                let (Some(b), Some(c)) = (chunk[1].get(layer), chunk[2].get(layer)) else { continue };
                let mut u: Vec<i32> = a.iter().chain(b).chain(c).copied().collect();
                u.sort_unstable();
                u.dedup();
                us.push(u.len());
            }
        }
        println!("| {} | {} | {:.3} | {:.2} | {:.3} |", seg, toks.len(), mean_f(&os), mean_usize(&us), mean_usize(&us) / k as f64);
    }

    println!("\n## Per layer\n");
    println!("U as mean / p50 / p90 (ntok x k = {} / {} / {}).\n", 2 * k, 3 * k, 4 * k);
    println!("| layer | o (lag 1) | U ntok=2 | U ntok=3 | U ntok=4 |");
    println!("|---|---|---|---|---|");
    for (layer, os) in &o1 {
        let cell = |ntok: usize| -> String {
            let mut v = windows[&ntok].u.get(layer).cloned().unwrap_or_default();
            v.sort_unstable();
            if v.is_empty() { "-".into() } else { format!("{:.2} / {} / {}", mean_usize(&v), pct(&v, 50.0), pct(&v, 90.0)) }
        };
        println!("| {} | {:.3} | {} | {} | {} |", layer, mean_f(os), cell(2), cell(3), cell(4));
    }
}
