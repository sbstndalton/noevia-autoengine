//! hot-experts: AECT0001 decode routing trace -> ranked hot.tsv for the engine's static hot-expert pin.
//!
//! Usage: hot-experts <trace.bin> [-o hot.tsv] [--n-expert N] [--min-count N] [--k-max K] [--layers a-b,c]
//!
//! The ranking goes to `-o` (stdout if absent); a summary (tokens, skew, how much of the routes the first N lines
//! cover) goes to stderr. Enable in the engine with `AE_HOT_EXPERTS=<hot.tsv>` (engine/llama/HOTX.md).

use hot_experts::{count_decode_routes, mean_top_k_share, parse_layers, rank, ranking_share, trace, write_tsv, RankOpts};

fn usage() -> ! {
    eprintln!("usage: hot-experts <trace.bin> [-o hot.tsv] [--n-expert N] [--min-count N] [--k-max K] [--layers a-b,c]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut n_expert: Option<usize> = None;
    let mut opts = RankOpts::default();
    let mut i = 0;
    let value = |i: usize| -> &String { args.get(i + 1).unwrap_or_else(|| usage()) };
    while i < args.len() {
        let num = |s: &String| -> u64 {
            s.parse().unwrap_or_else(|_| {
                eprintln!("not a number: {s}");
                usage()
            })
        };
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(value(i).clone());
                i += 1;
            }
            "--n-expert" => {
                n_expert = Some(num(value(i)) as usize);
                i += 1;
            }
            "--min-count" => {
                opts.min_count = num(value(i));
                i += 1;
            }
            "--k-max" => {
                opts.k_max = num(value(i)) as usize;
                i += 1;
            }
            "--layers" => {
                opts.layers = parse_layers(value(i)).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    usage()
                });
                i += 1;
            }
            "-h" | "--help" => usage(),
            s if s.starts_with('-') => {
                eprintln!("unknown option {s}");
                usage()
            }
            s => {
                if input.replace(s.to_string()).is_some() {
                    usage();
                }
            }
        }
        i += 1;
    }
    let input = input.unwrap_or_else(|| usage());

    let bytes = std::fs::read(&input).unwrap_or_else(|e| {
        eprintln!("cannot read {input}: {e}");
        std::process::exit(1);
    });
    let records = trace::parse(&bytes).unwrap_or_else(|e| {
        eprintln!("{input}: {e}");
        std::process::exit(1);
    });
    let counts = count_decode_routes(&records, n_expert);
    if counts.tokens() == 0 {
        eprintln!("{input}: no decode routes");
        std::process::exit(1);
    }
    let ranking = rank(&counts, &opts);
    let n_exp = n_expert.unwrap_or_else(|| counts.routes.values().map(|v| v.len()).max().unwrap_or(0));

    let header = vec![
        format!("hot-experts ranking (rust/hot-experts) from {input}"),
        format!(
            "{} decode tokens, {} MoE layers, {} experts per layer; {} ranked pairs; prefill records ignored: {}, non-decode routes ignored: {}",
            counts.tokens(),
            counts.routes.len(),
            n_exp,
            ranking.len(),
            counts.skipped_prefill,
            counts.skipped_non_decode
        ),
        "ranked by p = decode routes / decode tokens of the layer (global, best first); the engine takes lines in order while its VRAM budget lasts".to_string(),
    ];
    let text = write_tsv(&ranking, &header);
    match &output {
        Some(path) => std::fs::write(path, &text).unwrap_or_else(|e| {
            eprintln!("cannot write {path}: {e}");
            std::process::exit(1);
        }),
        None => print!("{text}"),
    }

    eprintln!("{}", header[1]);
    if counts.out_of_range > 0 {
        eprintln!("expert ids >= --n-expert dropped: {}", counts.out_of_range);
    }
    eprintln!("per-layer skew (mean over layers, share of the layer's decode routes):");
    for pct in [5usize, 10, 20, 30, 50] {
        let k = (n_exp * pct).div_ceil(100).max(1);
        eprintln!("  top {pct:>2} % ({k:>3} experts): {:5.1} %", 100.0 * mean_top_k_share(&counts, k));
    }
    let n_layers = counts.routes.len().max(1);
    eprintln!("first N lines of the ranking (what a budget of N experts pins), share of all ranked layers' routes:");
    for per_layer in [16usize, 32, 51, 64, 102, 128, 256] {
        let n = per_layer * n_layers;
        if n > ranking.len() + n_layers * 16 {
            break;
        }
        eprintln!("  {n:>6} lines (~{per_layer:>3}/layer): {:5.1} %", 100.0 * ranking_share(&counts, &ranking, n));
    }
    if let Some(path) = output {
        eprintln!("wrote {} lines to {path}", ranking.len());
    }
}
