//! cachectl: page-cache state of a GGUF and of a running server (INTEGRATION-PLAN.md protocol C1 rule 3).
//!
//!   cachectl classes   --gguf FIRST_SHARD [--n-cpu-moe N]                 bytes per tensor class
//!   cachectl residency --gguf FIRST_SHARD [--n-cpu-moe N] [--since PREV]  resident bytes per class (mincore) + meminfo;
//!                                                                          --since: pages added per class since PREV
//!   cachectl faults    (--pid N | --cgroup DIR | --container NAME)        major-fault counter (take a delta)
//!   cachectl drop      --gguf FIRST_SHARD [--n-cpu-moe N] [--class a,b]   posix_fadvise(DONTNEED) ("cold", rule 7)
//!   cachectl prewarm   --gguf FIRST_SHARD --rank hot.tsv [--n-cpu-moe N] [--budget-gb X] [--threads 8] [--chunk-mib 8] [--dry-run]
//!                      [--max-mbps M]                                      read-rate cap over all readers (default none)
//!                                                                          read the ranked CPU experts (pread); threads > 1:
//!                                                                          sorted + merged ranges on N readers; 1: rank order
//!   cachectl preload   --gguf FIRST_SHARD [--n-cpu-moe N] [--draft DRAFT.gguf] [--threads 8] [--chunk-mib 8] [--max-mbps M] [--dry-run]
//!                      [--no-repack]                                       (the launch has --no-repack: no repacked experts)
//!                                                                          read what the load reads (all but the CPU experts
//!                                                                          not repacked at load and the PLE table, then the draft whole), file
//!                                                                          order, <= 8 readers, idle I/O class (council r2 item 4)
//!   cachectl sample    --gguf FIRST_SHARD [--n-cpu-moe N] --container NAME --out FILE.jsonl
//!                      [--interval-s 5] --deadline-s S                    one JSON line per interval until S or exit
//!   cachectl budget                                                       the S0.4 RAM budget from this process's view
//! All output is one JSON object per line. --n-cpu-moe defaults to 42 (the Flash-Next default).

use cachectl::{class_ranges, gguf, sys, Class, GB};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn usage() -> ! {
    eprintln!("usage: cachectl classes|residency|faults|drop|prewarm|preload|sample|budget [options] (see the source header)");
    std::process::exit(2)
}

struct Args(BTreeMap<String, String>);

impl Args {
    fn parse(v: &[String]) -> Args {
        let mut m = BTreeMap::new();
        let mut i = 0;
        while i < v.len() {
            let k = v[i].strip_prefix("--").unwrap_or_else(|| usage()).to_string();
            // a bare flag (`--json`: output is always JSON) takes no value
            match v.get(i + 1).filter(|x| !x.starts_with("--")) {
                Some(val) => {
                    m.insert(k, val.clone());
                    i += 2;
                }
                None => {
                    m.insert(k, "1".into());
                    i += 1;
                }
            }
        }
        Args(m)
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(String::as_str)
    }
    fn req(&self, k: &str) -> &str {
        self.get(k).unwrap_or_else(|| {
            eprintln!("cachectl: --{k} is required");
            std::process::exit(2)
        })
    }
    fn num(&self, k: &str, d: f64) -> f64 {
        self.get(k).map(|v| v.parse().unwrap_or_else(|_| usage())).unwrap_or(d)
    }
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("cachectl: {e}");
    std::process::exit(1)
}

fn load(a: &Args) -> (gguf::Gguf, u32) {
    let g = gguf::read(Path::new(a.req("gguf"))).unwrap_or_else(|e| die(format!("{}: {e}", a.req("gguf"))));
    (g, a.num("n-cpu-moe", 42.0) as u32)
}

fn residency_json(g: &gguf::Gguf, ncm: u32) -> String {
    let maps: Vec<sys::Map> = g.paths.iter().map(|p| sys::Map::open(p).unwrap_or_else(|e| die(format!("{p:?}: {e}")))).collect();
    let mut parts = Vec::new();
    let (mut tb, mut tr) = (0u64, 0u64);
    for (c, rs) in class_ranges(g, ncm) {
        let b: u64 = rs.iter().map(|r| r.len).sum();
        let r: u64 = rs.iter().map(|r| maps[r.shard].resident_bytes(r.off, r.len).unwrap_or(0).min(r.len)).sum();
        tb += b;
        tr += r;
        parts.push(format!("\"{}\":{{\"bytes\":{b},\"resident\":{r},\"frac\":{:.4}}}", c.name(), frac(r, b)));
    }
    let mi = sys::meminfo().unwrap_or_default();
    format!(
        "{{\"at\":{:.1},\"n_cpu_moe\":{ncm},\"classes\":{{{}}},\"total\":{{\"bytes\":{tb},\"resident\":{tr},\"frac\":{:.4}}},\
         \"mem_available\":{},\"cached\":{},\"mlocked\":{}}}",
        now(), parts.join(","), frac(tr, tb), mi.available, mi.cached, mi.mlocked
    )
}

/// Pages added per class between a saved `residency` line (the last line of `prev`) and `now` (council r1 item 3,
/// opus-3 #5): in a MADV_RANDOM range (the per-layer n-gram table) one major fault adds one page, elsewhere a fault adds
/// up to the read-around window. Negative = evicted. `now` is printed too, so the next delta can start from it.
fn residency_delta(prev: &str, now: &str) -> String {
    let prev = prev.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or("");
    let page = sys::page_size() as i64;
    let parts: Vec<String> = Class::ALL.iter().filter_map(|c| {
        let (_, r1) = cachectl::snapshot_class(now, c.name())?;
        let (_, r0) = cachectl::snapshot_class(prev, c.name()).unwrap_or((0, 0));
        let d = r1 as i64 - r0 as i64;
        Some(format!("\"{}\":{{\"bytes_added\":{d},\"pages_added\":{}}}", c.name(), d / page))
    }).collect();
    let dt = match (cachectl::snapshot_at(prev), cachectl::snapshot_at(now)) {
        (Some(a), Some(b)) => format!("{:.1}", b - a),
        _ => "null".into(),
    };
    format!("{{\"since_s\":{dt},\"page\":{page},\"added\":{{{}}},\"now\":{now}}}", parts.join(","))
}

fn frac(a: u64, b: u64) -> f64 {
    if b == 0 { 0.0 } else { a as f64 / b as f64 }
}

fn container_cgroup(name: &str) -> PathBuf {
    let out = std::process::Command::new("docker").args(["inspect", "-f", "{{.Id}}", name]).output()
        .unwrap_or_else(|e| die(format!("docker inspect: {e}")));
    let id = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if id.is_empty() {
        die(format!("no container {name}"));
    }
    PathBuf::from(format!("/sys/fs/cgroup/system.slice/docker-{id}.scope"))
}

fn faults(a: &Args) -> (String, u64) {
    if let Some(p) = a.get("pid") {
        let pid: u32 = p.parse().unwrap_or_else(|_| usage());
        return (format!("pid {pid}"), sys::pid_majflt(pid).unwrap_or_else(|e| die(e)));
    }
    let dir = match (a.get("cgroup"), a.get("container")) {
        (Some(d), _) => PathBuf::from(d),
        (None, Some(n)) => container_cgroup(n),
        _ => usage(),
    };
    (dir.display().to_string(), sys::cgroup_stat(&dir, "pgmajfault").unwrap_or_else(|e| die(format!("{dir:?}: {e}"))))
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").ok()
        .map(|t| t.split_whitespace().take(3).collect::<Vec<_>>().join(","))
        .unwrap_or_default()
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = v.first() else { usage() };
    let a = Args::parse(&v[1..]);
    match cmd.as_str() {
        "classes" => {
            let (g, ncm) = load(&a);
            let parts: Vec<String> = class_ranges(&g, ncm).iter()
                .map(|(c, rs)| format!("\"{}\":{}", c.name(), rs.iter().map(|r| r.len).sum::<u64>())).collect();
            println!("{{\"n_cpu_moe\":{ncm},\"bytes\":{{{}}},\"shards\":{}}}", parts.join(","), g.paths.len());
        }
        "residency" => {
            let (g, ncm) = load(&a);
            let now_json = residency_json(&g, ncm);
            match a.get("since") {
                None => println!("{now_json}"),
                Some(prev) => println!("{}", residency_delta(&std::fs::read_to_string(prev).unwrap_or_else(|e| die(format!("{prev}: {e}"))), &now_json)),
            }
        }
        "faults" => {
            let (src, n) = faults(&a);
            println!("{{\"at\":{:.1},\"source\":\"{src}\",\"majflt\":{n}}}", now());
        }
        "drop" => {
            let (g, ncm) = load(&a);
            let want: Vec<Class> = match a.get("class") {
                Some(s) => s.split(',').map(|x| Class::parse(x.trim()).unwrap_or_else(|| die(format!("unknown class {x}")))).collect(),
                None => Class::ALL.to_vec(),
            };
            let files: Vec<File> = g.paths.iter().map(|p| File::open(p).unwrap_or_else(|e| die(e))).collect();
            let mut n = 0u64;
            for (c, rs) in class_ranges(&g, ncm) {
                if want.contains(&c) {
                    for r in rs {
                        sys::fadvise_dontneed(&files[r.shard], r.off, r.len).unwrap_or_else(|e| die(e));
                        n += r.len;
                    }
                }
            }
            println!("{{\"dropped_advised\":{n},\"classes\":\"{}\"}}", want.iter().map(|c| c.name()).collect::<Vec<_>>().join(","));
        }
        "prewarm" => {
            let (g, ncm) = load(&a);
            let rank = hot_experts::read_tsv(&std::fs::read_to_string(a.req("rank")).unwrap_or_else(|e| die(e)))
                .unwrap_or_else(|e| die(e));
            let budget = (a.num("budget-gb", f64::INFINITY) * GB as f64) as u64;
            let threads = a.num("threads", 8.0) as usize;
            let chunk = (a.num("chunk-mib", 8.0) * (1u64 << 20) as f64) as u64;
            let plan = cachectl::prewarm_plan(&g.tensors, ncm, &rank, budget);
            if a.get("dry-run").is_some() {
                println!("{{\"dry_run\":true,\"experts\":{},\"legacy_bytes\":{},\"legacy_reads\":{},\"unique_bytes\":{},\"ranges\":{}}}",
                         plan.experts, plan.legacy_bytes, plan.legacy.len(), plan.bytes, plan.ranges.len());
                return;
            }
            let files: Vec<File> = g.paths.iter().map(|p| File::open(p).unwrap_or_else(|e| die(e))).collect();
            let max_mbps = a.get("max-mbps").map(|v| v.parse::<f64>().unwrap_or_else(|_| usage()));
            let pacer = cachectl::Pacer::new(max_mbps);
            let t0 = Instant::now();
            let done = if threads <= 1 {
                // today's path: rank order, one expert slice at a time, 4 MiB preads, queue depth 1
                let mut buf = vec![0u8; 4 << 20];
                plan.legacy.iter()
                    .map(|r| {
                        pacer.take(r.len);
                        sys::read_through(&files[r.shard], r.off, r.len, &mut buf).unwrap_or_else(|x| die(x))
                    })
                    .sum()
            } else {
                cachectl::prewarm_read(&files, &plan.ranges, threads, chunk, &pacer).unwrap_or_else(|x| die(x))
            };
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "{{\"prewarmed_bytes\":{done},\"experts\":{},\"secs\":{secs:.1},\"threads\":{},\"ranges\":{},\"unique_bytes\":{},\"gb_per_s\":{:.2},\"max_mbps\":{}}}",
                plan.experts, threads.max(1), if threads <= 1 { plan.legacy.len() } else { plan.ranges.len() }, plan.bytes,
                done as f64 / GB as f64 / secs.max(1e-6),
                max_mbps.map(|m| m.to_string()).unwrap_or_else(|| "null".into())
            );
        }
        "preload" => {
            let (g, ncm) = load(&a);
            let draft = a.get("draft").map(PathBuf::from);
            let draft_len = draft.as_ref().map(|d| std::fs::metadata(d).unwrap_or_else(|e| die(format!("{d:?}: {e}"))).len());
            let plan = cachectl::preload_plan(&g, ncm, a.get("no-repack").is_none(), draft_len.as_slice());
            let threads = (a.num("threads", 8.0) as usize).clamp(1, 8);
            let chunk = (a.num("chunk-mib", 8.0) * (1u64 << 20) as f64) as u64;
            if a.get("dry-run").is_some() {
                println!("{{\"dry_run\":true,\"main_bytes\":{},\"draft_bytes\":{},\"ranges\":{}}}", plan.main_bytes, plan.extra_bytes, plan.ranges.len());
                return;
            }
            let ionice = sys::ioprio_idle().is_ok();
            let mut files: Vec<File> = g.paths.iter().map(|p| File::open(p).unwrap_or_else(|e| die(e))).collect();
            if let Some(d) = &draft {
                files.push(File::open(d).unwrap_or_else(|e| die(format!("{d:?}: {e}"))));
            }
            let max_mbps = a.get("max-mbps").map(|v| v.parse::<f64>().unwrap_or_else(|_| usage()));
            let pacer = cachectl::Pacer::new(max_mbps);
            let t0 = Instant::now();
            let done = cachectl::prewarm_read(&files, &plan.ranges, threads, chunk, &pacer).unwrap_or_else(|x| die(x));
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "{{\"preloaded_bytes\":{done},\"main_bytes\":{},\"draft_bytes\":{},\"secs\":{secs:.2},\"threads\":{threads},\"ranges\":{},\"gb_per_s\":{:.2},\"ionice_idle\":{ionice},\"max_mbps\":{},\"t_start\":{:.2},\"t_end\":{:.2}}}",
                plan.main_bytes, plan.extra_bytes, plan.ranges.len(), done as f64 / GB as f64 / secs.max(1e-6),
                max_mbps.map(|m| m.to_string()).unwrap_or_else(|| "null".into()), now() - secs, now()
            );
        }
        "sample" => {
            let (g, ncm) = load(&a);
            let name = a.req("container").to_string();
            let out = a.req("out");
            let interval = a.num("interval-s", 5.0).max(0.5);
            let deadline = Instant::now() + std::time::Duration::from_secs_f64(a.num("deadline-s", 0.0).clamp(1.0, 7200.0));
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap_or_else(|e| die(e));
            use std::io::Write;
            let mut dir: Option<PathBuf> = None;
            while Instant::now() < deadline {
                if dir.is_none() {
                    let o = std::process::Command::new("docker").args(["inspect", "-f", "{{.Id}}", &name]).output();
                    let id = o.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
                    if !id.is_empty() {
                        dir = Some(PathBuf::from(format!("/sys/fs/cgroup/system.slice/docker-{id}.scope")));
                    }
                }
                let mf = dir.as_ref().and_then(|d| sys::cgroup_stat(d, "pgmajfault").ok());
                let unev = dir.as_ref().and_then(|d| sys::cgroup_stat(d, "unevictable").ok());
                if dir.is_some() && mf.is_none() {
                    dir = None; // the container is gone: a later run reuses the name, look it up again
                }
                let r = residency_json(&g, ncm);
                let line = format!(
                    "{{\"container\":\"{name}\",\"majflt\":{},\"unevictable\":{},\"loadavg\":\"{}\",{}",
                    mf.map(|x| x.to_string()).unwrap_or_else(|| "null".into()),
                    unev.map(|x| x.to_string()).unwrap_or_else(|| "null".into()), loadavg(), &r[1..]
                );
                let _ = writeln!(f, "{line}");
                std::thread::sleep(std::time::Duration::from_secs_f64(interval));
            }
        }
        "budget" => {
            let bi = cachectl::budget_inputs_from_env();
            println!(
                "{{\"budget\":{},\"mem_available\":{},\"floor\":{},\"margin\":{},\"cgroup_headroom\":{}}}",
                cachectl::budget(&bi), bi.mem_available, bi.floor, bi.margin,
                bi.cgroup_headroom.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
            );
        }
        _ => usage(),
    }
}
