//! b50-report: per-window summary of a b50link trace (JSON lines from libb50link.so).
//!
//!   b50-report TRACE.jsonl [--json]
//!
//! Windows are bracketed by marks `<name>:start` and `<name>:end[:k=v...]`; the harness puts the server's
//! token counts into the end label (`tokens=N`, `draft_n=D`, `draft_acc=A`). Per window it prints passes per
//! llama context (ctx 0 = first context seen = the target in llama-server, 1 = the MTP/draft context),
//! host waits, copies by direction, launches, allreduces, and per-token / per-target-pass figures.
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Default)]
struct Win {
    name: String,
    kv: BTreeMap<String, f64>,
    sums: BTreeMap<String, u64>,
    ctx_passes: BTreeMap<i64, (u64, u64, u64)>, // n, dec_ns, wall_us
    wall_us: u64,
}

const BLOCKING: [&str; 6] = ["evt", "cl", "fence", "queue", "device", "synclist"];

fn sum_prefix(w: &Win, f: impl Fn(&str) -> bool) -> u64 {
    w.sums.iter().filter(|(k, _)| f(k)).map(|(_, v)| *v).sum()
}

fn per(v: f64, d: f64) -> f64 {
    if d > 0.0 {
        v / d
    } else {
        f64::NAN
    }
}

fn analyse(w: &Win) -> Map<String, Value> {
    let mut m = Map::new();
    let g = |k: &str| *w.sums.get(k).unwrap_or(&0);
    let wait_n: u64 = BLOCKING.iter().map(|s| g(&format!("s_{s}_n"))).sum();
    let wait_ns: u64 = BLOCKING.iter().map(|s| g(&format!("s_{s}_ns"))).sum();
    let poll_n = g("s_evt_poll_n") + g("s_cl_poll_n") + g("s_query_n");
    let cls = |c: &str, what: &str| sum_prefix(w, |k| k.starts_with(&format!("c_{c}_d")) && k.ends_with(what));
    let launches = sum_prefix(w, |k| k.starts_with("o_launch_d"));
    let tgt = w.ctx_passes.get(&0).map(|p| p.0).unwrap_or(0);
    let dft = w.ctx_passes.get(&1).map(|p| p.0).unwrap_or(0);
    let tokens = w.kv.get("tokens").copied().unwrap_or(0.0);
    m.insert("window".into(), Value::from(w.name.clone()));
    m.insert("wall_ms".into(), Value::from(w.wall_us as f64 / 1e3));
    m.insert("tokens".into(), Value::from(tokens));
    m.insert("target_passes".into(), Value::from(tgt));
    m.insert("draft_passes".into(), Value::from(dft));
    for (c, (n, dns, wall)) in &w.ctx_passes {
        m.insert(format!("ctx{c}_passes"), Value::from(*n));
        m.insert(format!("ctx{c}_in_pass_ms"), Value::from(*dns as f64 / 1e6));
        m.insert(format!("ctx{c}_wall_ms"), Value::from(*wall as f64 / 1e3));
    }
    let rows: Vec<(&str, f64)> = vec![
        ("host_waits", wait_n as f64),
        ("host_wait_ms", wait_ns as f64 / 1e6),
        ("polls", poll_n as f64),
        ("allreduce", g("m_allreduce_n") as f64),
        ("allreduce_ms", g("m_allreduce_ns") as f64 / 1e6),
        ("launches", launches as f64),
        ("h2d", (cls("h2d_pin", "_n") + cls("h2d_page", "_n")) as f64),
        ("h2d_kb", (cls("h2d_pin", "_b") + cls("h2d_page", "_b")) as f64 / 1024.0),
        ("d2h", (cls("d2h_pin", "_n") + cls("d2h_page", "_n")) as f64),
        ("d2h_kb", (cls("d2h_pin", "_b") + cls("d2h_page", "_b")) as f64 / 1024.0),
        ("pageable_copies", (cls("h2d_page", "_n") + cls("d2h_page", "_n")) as f64),
        ("d2d_same", cls("d2d_same", "_n") as f64),
        ("d2d_peer", cls("d2d_peer", "_n") as f64),
        ("copy_append_ms", sum_prefix(w, |k| k.starts_with("c_") && k.ends_with("_ns")) as f64 / 1e6),
        ("barriers", sum_prefix(w, |k| k.starts_with("o_barrier_d")) as f64),
        ("event_waits_on_device", sum_prefix(w, |k| k.starts_with("o_waitev_d")) as f64),
        ("submits", (g("m_exec") + g("m_imm_append")) as f64),
    ];
    for (k, v) in &rows {
        m.insert(k.to_string(), Value::from(*v));
        m.insert(format!("{k}_per_token"), Value::from(per(*v, tokens)));
        m.insert(format!("{k}_per_target_pass"), Value::from(per(*v, tgt as f64)));
    }
    for (k, v) in &w.kv {
        m.insert(format!("label_{k}"), Value::from(*v));
    }
    let mut raw = Map::new();
    for (k, v) in &w.sums {
        raw.insert(k.clone(), Value::from(*v));
    }
    m.insert("raw".into(), Value::Object(raw));
    m
}

fn fmt(v: &Value) -> String {
    match v.as_f64() {
        Some(x) if x.is_nan() => "-".into(),
        Some(x) if x.fract() == 0.0 && x.abs() < 1e12 => format!("{x:.0}"),
        Some(x) => format!("{x:.2}"),
        None => v.to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: b50-report TRACE.jsonl [--json]");
        std::process::exit(2);
    };
    let json = args.iter().any(|a| a == "--json");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2)
    });
    let mut open: Option<Win> = None;
    let mut done: Vec<Win> = Vec::new();
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
        if let Some(label) = v.get("mark").and_then(|m| m.as_str()) {
            let parts: Vec<&str> = label.split(':').collect();
            match parts.get(1).copied() {
                Some("start") => open = Some(Win { name: parts[0].to_string(), ..Default::default() }),
                Some("end") => {
                    if let Some(mut w) = open.take() {
                        for kv in &parts[2..] {
                            for p in kv.split(',') {
                                if let Some((k, x)) = p.split_once('=') {
                                    if let Ok(f) = x.parse::<f64>() {
                                        w.kv.insert(k.to_string(), f);
                                    }
                                }
                            }
                        }
                        done.push(w);
                    }
                }
                _ => {}
            }
            continue;
        }
        let Some(w) = open.as_mut() else { continue };
        let Some(obj) = v.as_object() else { continue };
        let ctx = obj.get("ctx").and_then(|c| c.as_i64()).unwrap_or(-1);
        let wall = obj.get("wall_us").and_then(|c| c.as_u64()).unwrap_or(0);
        w.wall_us += wall;
        if ctx >= 0 {
            let e = w.ctx_passes.entry(ctx).or_default();
            e.0 += 1;
            e.1 += obj.get("m_dec_ns").and_then(|c| c.as_u64()).unwrap_or(0);
            e.2 += wall;
        }
        for (k, x) in obj {
            if matches!(k.as_str(), "i" | "t_us" | "ctx" | "wall_us") {
                continue;
            }
            if let Some(n) = x.as_u64() {
                *w.sums.entry(k.clone()).or_default() += n;
            }
        }
    }
    let res: Vec<Map<String, Value>> = done.iter().map(analyse).collect();
    if json {
        for r in &res {
            println!("{}", Value::Object(r.clone()));
        }
        return;
    }
    let keys = [
        "host_waits", "host_wait_ms", "polls", "allreduce", "allreduce_ms", "launches", "h2d", "h2d_kb", "d2h", "d2h_kb",
        "pageable_copies", "d2d_same", "d2d_peer", "copy_append_ms", "barriers", "event_waits_on_device", "submits",
    ];
    for r in &res {
        println!(
            "## {}  wall {} ms, tokens {}, target passes {}, draft passes {}",
            fmt(&r["window"]).trim_matches('"'),
            fmt(&r["wall_ms"]),
            fmt(&r["tokens"]),
            fmt(&r["target_passes"]),
            fmt(&r["draft_passes"])
        );
        for c in 0..4 {
            if let Some(n) = r.get(&format!("ctx{c}_passes")) {
                println!(
                    "ctx{c}: {} passes, {} ms inside llama_process, {} ms wall",
                    fmt(n),
                    fmt(&r[&format!("ctx{c}_in_pass_ms")]),
                    fmt(&r[&format!("ctx{c}_wall_ms")])
                );
            }
        }
        println!("| metric | total | per token | per target pass |\n|---|---|---|---|");
        for k in keys {
            println!("| {k} | {} | {} | {} |", fmt(&r[k]), fmt(&r[&format!("{k}_per_token")]), fmt(&r[&format!("{k}_per_target_pass")]));
        }
        println!();
    }
}
