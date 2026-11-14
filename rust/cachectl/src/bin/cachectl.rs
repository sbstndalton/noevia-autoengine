//! cachectl: page-cache state of a GGUF and of a running server (INTEGRATION-PLAN.md protocol C1 rule 3).
//!
//!   cachectl classes   --gguf FIRST_SHARD [--n-cpu-moe N]                 bytes per tensor class
//!   cachectl residency --gguf FIRST_SHARD [--n-cpu-moe N]                 resident bytes per class (mincore) + meminfo
//!   cachectl faults    (--pid N | --cgroup DIR | --container NAME)        major-fault counter (take a delta)
//!   cachectl drop      --gguf FIRST_SHARD [--n-cpu-moe N] [--class a,b]   posix_fadvise(DONTNEED) ("cold", rule 7)
//!   cachectl prewarm   --gguf FIRST_SHARD --rank hot.tsv [--n-cpu-moe N] [--budget-gb X] [--skip-repacked]
//!                                                                          read CPU experts in rank order (pread)
//!   cachectl sample    --gguf FIRST_SHARD [--n-cpu-moe N] --container NAME --out FILE.jsonl
//!                      [--interval-s 5] --deadline-s S                    one JSON line per interval until S or exit
//!   cachectl budget                                                       the S0.4 RAM budget from this process's view
//! All output is one JSON object per line. --n-cpu-moe defaults to 42 (the Flash-Next default).
//! On an AVX2 host the CPU experts that ggml-cpu repacks at load are their own class, cpu_repacked (
//! cpu_experts residency excludes them; prewarm still reads them unless `--skip-repacked`, for when a preload reads
//! them ahead of the load); `--no-repack` (the launch has llama's --no-repack) keeps them in cpu_experts.

use cachectl::{class_ranges, gguf, sys, Class, GB};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn usage() -> ! {
    eprintln!("usage: cachectl classes|residency|faults|drop|prewarm|sample|budget [options] (see the source header)");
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

/// GGUF, `--n-cpu-moe`, and whether the CPU experts are repacked (AVX2 host, no `--no-repack`).
fn load(a: &Args) -> (gguf::Gguf, u32, bool) {
    let g = gguf::read(Path::new(a.req("gguf"))).unwrap_or_else(|e| die(format!("{}: {e}", a.req("gguf"))));
    (g, a.num("n-cpu-moe", 42.0) as u32, cachectl::host_repacks() && a.get("no-repack").is_none())
}

fn residency_json(g: &gguf::Gguf, ncm: u32, rp: bool) -> String {
    let maps: Vec<sys::Map> = g.paths.iter().map(|p| sys::Map::open(p).unwrap_or_else(|e| die(format!("{p:?}: {e}")))).collect();
    let mut parts = Vec::new();
    let (mut tb, mut tr) = (0u64, 0u64);
    for (c, rs) in class_ranges(g, ncm, rp) {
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
            let (g, ncm, rp) = load(&a);
            let parts: Vec<String> = class_ranges(&g, ncm, rp).iter()
                .map(|(c, rs)| format!("\"{}\":{}", c.name(), rs.iter().map(|r| r.len).sum::<u64>())).collect();
            println!("{{\"n_cpu_moe\":{ncm},\"bytes\":{{{}}},\"shards\":{}}}", parts.join(","), g.paths.len());
        }
        "residency" => {
            let (g, ncm, rp) = load(&a);
            println!("{}", residency_json(&g, ncm, rp));
        }
        "faults" => {
            let (src, n) = faults(&a);
            println!("{{\"at\":{:.1},\"source\":\"{src}\",\"majflt\":{n}}}", now());
        }
        "drop" => {
            let (g, ncm, rp) = load(&a);
            let want: Vec<Class> = match a.get("class") {
                Some(s) => s.split(',').map(|x| Class::parse(x.trim()).unwrap_or_else(|| die(format!("unknown class {x}")))).collect(),
                None => Class::ALL.to_vec(),
            };
            let files: Vec<File> = g.paths.iter().map(|p| File::open(p).unwrap_or_else(|e| die(e))).collect();
            let mut n = 0u64;
            for (c, rs) in class_ranges(&g, ncm, rp) {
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
            let (g, ncm, rp) = load(&a);
            let rank = hot_experts::read_tsv(&std::fs::read_to_string(a.req("rank")).unwrap_or_else(|e| die(e)))
                .unwrap_or_else(|e| die(e));
            let budget = (a.num("budget-gb", f64::INFINITY) * GB as f64) as u64;
            let mut by_layer: BTreeMap<u32, Vec<&gguf::Tensor>> = BTreeMap::new();
            for t in &g.tensors {
                // repacked experts are copied out of the mapping at load (their pages are dead after it), but until
                // a preload reads them they stay in the prewarm; --skip-repacked leaves them out
                let c = cachectl::classify_tensor(t, ncm, rp);
                if c == Class::CpuExperts || (c == Class::CpuRepacked && a.get("skip-repacked").is_none()) {
                    by_layer.entry(cachectl::expert_layer(&t.name).unwrap_or(u32::MAX)).or_default().push(t);
                }
            }
            let files: Vec<File> = g.paths.iter().map(|p| File::open(p).unwrap_or_else(|e| die(e))).collect();
            let mut buf = vec![0u8; 4 << 20];
            let (mut done, mut experts, t0) = (0u64, 0u64, Instant::now());
            for (l, e, _) in rank {
                let Some(ts) = by_layer.get(&l) else { continue };
                let need: u64 = ts.iter().map(|t| t.nbytes / t.shape.last().copied().unwrap_or(1).max(1)).sum();
                if done + need > budget {
                    break;
                }
                for t in ts {
                    let n_e = t.shape.last().copied().unwrap_or(1).max(1);
                    if e as u64 >= n_e {
                        continue;
                    }
                    let stride = t.nbytes / n_e;
                    done += sys::read_through(&files[t.shard], t.offset + e as u64 * stride, stride, &mut buf).unwrap_or_else(|x| die(x));
                }
                experts += 1;
            }
            println!("{{\"prewarmed_bytes\":{done},\"experts\":{experts},\"secs\":{:.1}}}", t0.elapsed().as_secs_f64());
        }
        "sample" => {
            let (g, ncm, rp) = load(&a);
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
                let r = residency_json(&g, ncm, rp);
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
