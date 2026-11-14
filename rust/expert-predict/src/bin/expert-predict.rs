//! expert-predict: build the `AEP00001` next-layer predictor table from an AECT0001 decode trace, or evaluate it.
//!
//! Usage:
//!   expert-predict build <trace.bin> -o table.aep [--n-expert N] [--row-k K] [--all]
//!   expert-predict eval  <trace.bin> [--n-expert N] [--row-k K]
//!   expert-predict sim   <trace.bin> --bytes layer-bytes.tsv [--caps 8,16,24,32] [--gbps 4.0] [--token-ms 54]
//!                        [--warmup 300]
//!
//! `build` trains on the training split (every third request segment held out) unless `--all` is given; the engine
//! table should use `--all`. `eval` prints held-out recall@M per mode (same split as tools/route_predict.py).
//! `sim` replays the whole trace through an LRU RAM cache (GB = 1e9 bytes) with and without next-layer prefetch and
//! prints SSD stall per held-out token (src/sim.rs); `--token-ms` is the warm compute time of one decode token.

use expert_predict::sim::{read_layer_bytes, simulate, Cfg, Insert, Source};
use expert_predict::{recall, split, trace, Mode, Table, DEFAULT_ROW_K};

fn usage() -> ! {
    eprintln!("usage: expert-predict build <trace.bin> -o table.aep [--n-expert N] [--row-k K] [--all]\n       expert-predict eval <trace.bin> [--n-expert N] [--row-k K]\n       expert-predict sim <trace.bin> --bytes layer-bytes.tsv [--caps 8,16,24,32] [--gbps 4.0] [--token-ms 54] [--warmup 300]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| usage());
    let input = args.get(1).cloned().unwrap_or_else(|| usage());
    let (mut out, mut n_expert, mut row_k, mut all) = (None, 512usize, DEFAULT_ROW_K, false);
    let (mut bytes_path, mut caps, mut gbps, mut token_ms, mut warmup) = (None, vec![8.0, 16.0, 24.0, 32.0], 4.0f64, 54.0f64, 300usize);
    let mut i = 2;
    while i < args.len() {
        let val = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
        let num = |s: String| s.parse::<usize>().unwrap_or_else(|_| usage());
        match args[i].as_str() {
            "-o" => { out = Some(val(i)); i += 1; }
            "--n-expert" => { n_expert = num(val(i)); i += 1; }
            "--row-k" => { row_k = num(val(i)); i += 1; }
            "--all" => all = true,
            "--bytes" => { bytes_path = Some(val(i)); i += 1; }
            "--caps" => { caps = val(i).split(',').map(|x| x.parse::<f64>().unwrap_or_else(|_| usage())).collect(); i += 1; }
            "--gbps" => { gbps = val(i).parse().unwrap_or_else(|_| usage()); i += 1; }
            "--token-ms" => { token_ms = val(i).parse().unwrap_or_else(|_| usage()); i += 1; }
            "--warmup" => { warmup = num(val(i)); i += 1; }
            _ => usage(),
        }
        i += 1;
    }
    let bytes = std::fs::read(&input).unwrap_or_else(|e| { eprintln!("{input}: {e}"); std::process::exit(1) });
    let recs = trace::parse(&bytes).unwrap_or_else(|e| { eprintln!("{input}: {e}"); std::process::exit(1) });
    let tokens = trace::decode_tokens(&recs);
    let (train, test) = split(&tokens);
    let fit: Vec<&trace::Token> = if all { tokens.iter().collect() } else { train.clone() };
    let table = Table::build(&fit, n_expert, row_k).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("{} decode tokens (train {} / test {}), {} MoE layers", tokens.len(), train.len(), test.len(), table.layers.len());
    match cmd.as_str() {
        "build" => {
            let path = out.unwrap_or_else(|| usage());
            let b = table.to_bytes();
            std::fs::write(&path, &b).unwrap_or_else(|e| { eprintln!("{path}: {e}"); std::process::exit(1) });
            eprintln!("wrote {path} ({} bytes, row_k {row_k}, fit on {})", b.len(), if all { "all tokens" } else { "the training split" });
        }
        "eval" => {
            // evaluate through the serialised table, so quantisation of the probabilities is included
            let table = Table::from_bytes(&table.to_bytes()).unwrap();
            println!("mode    M=10   M=16   M=32   M=64");
            for (name, mode) in [("static", Mode::Static), ("prev", Mode::Prev), ("markov", Mode::Markov), ("mix", Mode::Mix)] {
                let r: Vec<String> = [10, 16, 32, 64].iter().map(|&m| format!("{:.3}", recall(&table, &test, m, mode))).collect();
                println!("{name:<7} {}", r.join("  "));
            }
        }
        "sim" => {
            let path = bytes_path.unwrap_or_else(|| usage());
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| { eprintln!("{path}: {e}"); std::process::exit(1) });
            let lb = read_layer_bytes(&text).unwrap_or_else(|e| { eprintln!("{path}: {e}"); std::process::exit(1) });
            let bytes = |l: u16| *lb.get(&l).unwrap_or_else(|| { eprintln!("{path}: no bytes for layer {l}"); std::process::exit(1) });
            let table = Table::from_bytes(&table.to_bytes()).unwrap();
            let test_segs: std::collections::HashSet<u32> = test.iter().map(|t| t.segment).collect();
            let count: Vec<bool> = tokens.iter().enumerate().map(|(i, t)| i >= warmup && test_segs.contains(&t.segment)).collect();
            let n_layers = table.layers.len() as f64;
            let window = (gbps * 1e9 * token_ms / 1e3 / n_layers) as u64;
            println!("counted {} held-out tokens after warm-up {warmup}; SSD {gbps} GB/s, compute {token_ms} ms/token, window {:.2} MB/layer",
                count.iter().filter(|&&c| c).count(), window as f64 / 1e6);
            println!("cap_GB  config                   demand_MB  prefetch_MB  useful  stall_ms  token_ms  gain");
            for &cap_gb in &caps {
                let base = Cfg { cap: (cap_gb * 1e9) as u64, source: Source::None, m: 0, insert: Insert::Hot, touch_resident: false, window_bytes: window, cancel: true };
                let mut runs: Vec<(String, Cfg)> = vec![("none".into(), base)];
                runs.push(("oracle m10 cancel".into(), Cfg { source: Source::Oracle, m: 10, ..base }));
                runs.push(("oracle m10 unlimited".into(), Cfg { source: Source::Oracle, m: 10, window_bytes: u64::MAX, ..base }));
                for pct in [37u32, 50, 70] {
                    runs.push((format!("hint@recall{pct} m10 cancel"), Cfg { source: Source::Recall(pct), m: 10, ..base }));
                    runs.push((format!("hint@recall{pct} m20 cancel"), Cfg { source: Source::Recall(pct), m: 20, ..base }));
                }
                for m in [10usize, 16, 32] {
                    runs.push((format!("mix m{m} cancel"), Cfg { source: Source::Predict, m, ..base }));
                    runs.push((format!("mix m{m} nocancel"), Cfg { source: Source::Predict, m, cancel: false, ..base }));
                }
                // b50-ssd route-stats model: resident candidates refreshed, prefetched experts at the LRU end
                runs.push(("mix m16 cancel cold-insert".into(), Cfg { source: Source::Predict, m: 16, insert: Insert::Cold, ..base }));
                runs.push(("mix m16 nocancel touch".into(), Cfg { source: Source::Predict, m: 16, cancel: false, touch_resident: true, ..base }));
                let mut base_ms = 0.0;
                for (name, c) in runs {
                    let r = simulate(&table, &tokens, &count, &bytes, c);
                    let ms = token_ms + r.stall_ms(gbps);
                    if c.source == Source::None {
                        base_ms = ms;
                    }
                    println!("{cap_gb:<7} {name:<26} {:>8.1}  {:>11.1}  {:>6.2}  {:>8.2}  {:>8.2}  {:>+5.1}%",
                        r.per_token(r.demand_bytes) / 1e6, r.per_token(r.prefetch_bytes) / 1e6, r.useful(), r.stall_ms(gbps), ms,
                        100.0 * (base_ms / ms - 1.0));
                }
            }
        }
        _ => usage(),
    }
}
