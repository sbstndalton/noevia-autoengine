//! route-stats: SSD-tier view of an AECT0001 decode routing trace (b50-ssd, li78 Stage 0 item 3).
//!
//! Usage: route-stats <trace.bin> [--layer-bytes layer_bytes.tsv] [--budgets-gb 4,8,16,24,32] [--k 10,20]
//!
//! `layer_bytes.tsv` = `layer \t bytes of one expert (all roles)` (tools/gguf_experts.py --layer-tsv); without it every
//! expert counts 1.87 MB (Flash-Next IQ3_XXS median). Splits the trace in halves: train (pin ranking, co-occurrence)
//! and test. Prints one JSON object.
use hot_experts::route_stats::{decode_tokens, lru, lru_prefetch, next_layer_recall, pinned, reuse_prev_token, Predictor};
use hot_experts::trace;
use std::collections::HashMap;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = a.first().expect("usage: route-stats <trace.bin> [--layer-bytes F] [--budgets-gb L] [--k L]");
    let (mut lb, mut budgets, mut ks) = (None, vec![2.0, 4.0, 8.0, 16.0, 24.0, 32.0, 40.0], vec![10usize, 20, 40]);
    let mut i = 1;
    while i + 1 < a.len() {
        match a[i].as_str() {
            "--layer-bytes" => lb = Some(a[i + 1].clone()),
            "--budgets-gb" => budgets = a[i + 1].split(',').map(|x| x.parse().unwrap()).collect(),
            "--k" => ks = a[i + 1].split(',').map(|x| x.parse().unwrap()).collect(),
            x => panic!("unknown arg {x}"),
        }
        i += 2;
    }
    let per_layer: HashMap<u16, u64> = lb
        .map(|p| {
            std::fs::read_to_string(&p).unwrap().lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty())
                .map(|l| {
                    let mut f = l.split('\t');
                    (f.next().unwrap().parse().unwrap(), f.next().unwrap().trim().parse().unwrap())
                })
                .collect()
        })
        .unwrap_or_default();
    let bytes = |l: u16| *per_layer.get(&l).unwrap_or(&1_868_800);
    let recs = trace::parse(&std::fs::read(path).unwrap()).unwrap();
    let toks = decode_tokens(&recs);
    let n = toks.len();
    let (train, test) = toks.split_at(n / 2);
    let routes: u64 = toks.iter().map(|t| t.iter().map(|(_, ids)| ids.len() as u64).sum::<u64>()).sum();
    let layers: std::collections::BTreeSet<u16> = toks.iter().flat_map(|t| t.iter().map(|(l, _)| *l)).collect();
    let bytes_per_token: f64 =
        toks.iter().map(|t| t.iter().map(|(l, ids)| bytes(*l) * ids.len() as u64).sum::<u64>() as f64).sum::<f64>() / n as f64;
    let mut out = format!(
        "{{\"trace\":\"{path}\",\"tokens\":{n},\"layers\":{},\"routes_per_token\":{:.2},\"expert_bytes_per_token_mb\":{:.1},\"reuse_prev_token\":{:.4}",
        layers.len(), routes as f64 / n as f64, bytes_per_token / 1e6, reuse_prev_token(&toks)
    );
    let mut cache = Vec::new();
    for &g in &budgets {
        let cap = (g * 1e9) as u64;
        // LRU over the whole trace, first quarter as warm-up; static pin ranked on train, measured on test
        let l = lru(&toks, &bytes, cap, n / 4);
        let p = pinned(train, test, &bytes, cap);
        cache.push(format!(
            "{{\"gb\":{g},\"lru_hit\":{:.4},\"lru_miss_mb_per_token\":{:.1},\"pin_hit\":{:.4},\"pin_miss_mb_per_token\":{:.1}}}",
            l.hit_rate(), l.miss_bytes_per_token() / 1e6, p.hit_rate(), p.miss_bytes_per_token() / 1e6
        ));
    }
    out += &format!(",\"cache\":[{}]", cache.join(","));
    // prefetch of layer L during layer L-1 (test half; LRU budget as above). demand = what decode waits for
    let mut pf = Vec::new();
    for &g in &budgets {
        let cap = (g * 1e9) as u64;
        let base = lru_prefetch(train, test, &bytes, cap, 0, Predictor::PrevToken);
        for (name, p) in [("prev", Predictor::PrevToken), ("cooc", Predictor::Cooc), ("union", Predictor::Union)] {
            for k in [10usize, 20] {
                let r = lru_prefetch(train, test, &bytes, cap, k, p);
                let t = r.tokens.max(1) as f64;
                pf.push(format!(
                    "{{\"gb\":{g},\"pred\":\"{name}\",\"k\":{k},\"demand_mb_per_token\":{:.1},\"no_prefetch_mb_per_token\":{:.1},\"prefetch_mb_per_token\":{:.1},\"prefetch_useful\":{:.3}}}",
                    r.demand_miss_bytes as f64 / t / 1e6, base.demand_miss_bytes as f64 / t / 1e6, r.prefetch_bytes as f64 / t / 1e6,
                    r.prefetch_used as f64 / r.prefetch_reads.max(1) as f64
                ));
            }
        }
    }
    out += &format!(",\"prefetch\":[{}]", pf.join(","));
    let rec: Vec<String> = ks
        .iter()
        .map(|&k| {
            let r = next_layer_recall(train, test, k);
            format!("{{\"k\":{k},\"cooc\":{:.4},\"freq\":{:.4},\"prev_token\":{:.4}}}", r.cooc, r.freq, r.prev_token)
        })
        .collect();
    out += &format!(",\"next_layer_recall\":[{}]}}", rec.join(","));
    println!("{out}");
}
