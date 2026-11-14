//! expert-predict: build the `AEP00001` next-layer predictor table from an AECT0001 decode trace, or evaluate it.
//!
//! Usage:
//!   expert-predict build <trace.bin> -o table.aep [--n-expert N] [--row-k K] [--all]
//!   expert-predict eval  <trace.bin> [--n-expert N] [--row-k K]
//!
//! `build` trains on the training split (every third request segment held out) unless `--all` is given; the engine
//! table should use `--all`. `eval` prints held-out recall@M per mode (same split as tools/route_predict.py).

use expert_predict::{recall, split, trace, Mode, Table, DEFAULT_ROW_K};

fn usage() -> ! {
    eprintln!("usage: expert-predict build <trace.bin> -o table.aep [--n-expert N] [--row-k K] [--all]\n       expert-predict eval <trace.bin> [--n-expert N] [--row-k K]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| usage());
    let input = args.get(1).cloned().unwrap_or_else(|| usage());
    let (mut out, mut n_expert, mut row_k, mut all) = (None, 512usize, DEFAULT_ROW_K, false);
    let mut i = 2;
    while i < args.len() {
        let val = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
        let num = |s: String| s.parse::<usize>().unwrap_or_else(|_| usage());
        match args[i].as_str() {
            "-o" => { out = Some(val(i)); i += 1; }
            "--n-expert" => { n_expert = num(val(i)); i += 1; }
            "--row-k" => { row_k = num(val(i)); i += 1; }
            "--all" => all = true,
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
        _ => usage(),
    }
}
