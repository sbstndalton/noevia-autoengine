//! ssd-matrix: the li78 Stage-0 disk matrix (fio stand-in: fio is not installed on MS02 and there is no sudo).
//!
//! ```text
//! ssd-matrix --disk p310=FILE [--disk p3=FILE] [--concurrent] [--stripe MANIFEST]
//!            [--sizes 131072,262144,524288,1048576] [--depths 1,2,4,8,16,32] [--modes pool,uring]
//!            [--secs 3] [--tag T] [--out results.jsonl]
//! ```
//! Every read is O_DIRECT (cold by construction: no page cache), random, 4 KiB-aligned, `size` bytes.
//! - each `--disk` alone, per (mode, size, depth)
//! - `--concurrent`: all disks at once with the same (mode, size, depth) each; per-disk and summed GB/s
//! - `--stripe`: logical reads over the manifest's source, striped vs plain (source only), same offsets
//! `pool` = depth threads doing pread (a striped read's pieces run one after another inside its thread);
//! `uring` = one ring, depth logical reads in flight (every piece of each in flight at once).
//! One JSON line per point on stdout (and appended to --out).
use std::io::Write;
use std::time::{Duration, Instant};
use stripe_read::uring::UringReader;
use stripe_read::{AlignedBuf, Manifest, Source};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn offset(&mut self, size: u64, len: u64) -> u64 {
        (self.next() % (size - len)) / 4096 * 4096
    }
}

#[derive(Default)]
struct Stats {
    bytes: u64,
    reads: u64,
    secs: f64,
    lat_us: Vec<u32>,
    errors: u64,
}

impl Stats {
    fn gbs(&self) -> f64 {
        self.bytes as f64 / self.secs / 1e9
    }
    fn pct(&mut self, p: f64) -> u32 {
        if self.lat_us.is_empty() {
            return 0;
        }
        self.lat_us.sort_unstable();
        self.lat_us[((self.lat_us.len() - 1) as f64 * p) as usize]
    }
    fn merge(&mut self, o: Stats) {
        self.bytes += o.bytes;
        self.reads += o.reads;
        self.secs = self.secs.max(o.secs);
        self.lat_us.extend(o.lat_us);
        self.errors += o.errors;
    }
}

fn run(src: &Source, mode: &str, size: usize, depth: usize, secs: f64, seed: u64) -> Stats {
    let dur = Duration::from_secs_f64(secs);
    let t0 = Instant::now();
    let mut st = Stats::default();
    if mode == "pool" {
        let parts: Vec<Stats> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..depth)
                .map(|t| {
                    s.spawn(move || {
                        let mut buf = AlignedBuf::new(size);
                        let mut r = Rng(seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1)));
                        let mut st = Stats::default();
                        while t0.elapsed() < dur {
                            let off = r.offset(src.size(), size as u64);
                            let a = Instant::now();
                            match src.read_at(&mut buf.as_mut_slice()[..size], off) {
                                Ok(n) => st.bytes += n as u64,
                                Err(_) => st.errors += 1,
                            }
                            st.lat_us.push(a.elapsed().as_micros() as u32);
                            st.reads += 1;
                        }
                        st.secs = t0.elapsed().as_secs_f64();
                        st
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for p in parts {
            st.merge(p);
        }
    } else {
        let mut ur = UringReader::new(src).expect("io_uring_setup (seccomp?)");
        let bufs: Vec<AlignedBuf> = (0..depth).map(|_| AlignedBuf::new(size)).collect();
        let mut started: Vec<Instant> = vec![t0; depth];
        let mut free: Vec<usize> = (0..depth).collect();
        let mut r = Rng(seed);
        let mut live = 0;
        loop {
            while t0.elapsed() < dur && !free.is_empty() {
                let b = free.pop().unwrap();
                let off = r.offset(src.size(), size as u64);
                started[b] = Instant::now();
                // SAFETY: bufs[b] is free until its Done comes back, and outlives the ring
                assert!(unsafe { ur.submit(off, size as u64, bufs[b].as_ptr(), b as u64) }, "ring full");
                live += 1;
            }
            if live == 0 {
                break;
            }
            for d in ur.reap(1) {
                let b = d.tag as usize;
                st.lat_us.push(started[b].elapsed().as_micros() as u32);
                st.reads += 1;
                match d.result {
                    Ok(()) => st.bytes += size as u64,
                    Err(_) => st.errors += 1,
                }
                live -= 1;
                free.push(b);
            }
        }
        st.secs = t0.elapsed().as_secs_f64();
    }
    st
}

fn line(tag: &str, kind: &str, target: &str, mode: &str, size: usize, depth: usize, st: &mut Stats, extra: &str) -> String {
    let (p50, p99) = (st.pct(0.5), st.pct(0.99));
    format!(
        "{{\"tag\":\"{tag}\",\"kind\":\"{kind}\",\"target\":\"{target}\",\"mode\":\"{mode}\",\"size\":{size},\"depth\":{depth},\"gbs\":{:.3},\"reads\":{},\"errors\":{},\"p50_us\":{},\"p99_us\":{},\"secs\":{:.2}{extra}}}",
        st.gbs(), st.reads, st.errors, p50, p99, st.secs
    )
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.parse().expect("number list")).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mut disks, mut stripe, mut concurrent) = (Vec::<(String, String)>::new(), None::<String>, false);
    let (mut sizes, mut depths) = (vec![131072, 262144, 524288, 1048576], vec![1, 2, 4, 8, 16, 32]);
    let (mut modes, mut secs, mut tag, mut out) = (vec!["pool".to_string(), "uring".to_string()], 3.0f64, String::new(), None::<String>);
    let mut i = 1;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--disk" => {
                let (n, f) = v.split_once('=').expect("--disk NAME=FILE");
                disks.push((n.into(), f.into()));
            }
            "--stripe" => stripe = Some(v),
            "--concurrent" => {
                concurrent = true;
                i -= 1;
            }
            "--sizes" => sizes = list(&v),
            "--depths" => depths = list(&v),
            "--modes" => modes = v.split(',').map(String::from).collect(),
            "--secs" => secs = v.parse().unwrap(),
            "--tag" => tag = v,
            "--out" => out = Some(v),
            x => panic!("unknown arg {x}"),
        }
        i += 2;
    }
    let mut outf = out.map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).expect("--out"));
    let mut emit = |s: String| {
        println!("{s}");
        if let Some(f) = outf.as_mut() {
            writeln!(f, "{s}").unwrap();
        }
    };
    let srcs: Vec<(String, Source)> = disks.iter().map(|(n, f)| (n.clone(), Source::open_plain(f).expect(f))).collect();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for mode in &modes {
        for &size in &sizes {
            for &depth in &depths {
                seed = seed.wrapping_add(0x9E37_79B9);
                for (n, s) in &srcs {
                    let mut st = run(s, mode, size, depth, secs, seed);
                    emit(line(&tag, "alone", n, mode, size, depth, &mut st, ""));
                }
                if concurrent && srcs.len() > 1 {
                    let parts: Vec<Stats> = std::thread::scope(|sc| {
                        let hs: Vec<_> = srcs.iter().map(|(_, s)| sc.spawn(move || run(s, mode, size, depth, secs, seed))).collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let per: Vec<String> = parts.iter().zip(&srcs).map(|(p, (n, _))| format!("\"{n}\":{:.3}", p.gbs())).collect();
                    let mut sum = Stats::default();
                    for p in parts {
                        sum.merge(p);
                    }
                    emit(line(&tag, "concurrent", "sum", mode, size, depth, &mut sum, &format!(",\"per\":{{{}}}", per.join(","))));
                }
                if let Some(m) = &stripe {
                    let man = Manifest::load(m).expect("--stripe manifest");
                    if let Some(r) = man.stale_reason() {
                        panic!("stale stripe: {r}");
                    }
                    let plain = Source::open_plain(&man.src).unwrap();
                    let striped = Source::open_striped(man.clone()).unwrap();
                    for (kind, s) in [("plain", &plain), ("striped", &striped)] {
                        let mut st = run(s, mode, size, depth, secs, seed);
                        emit(line(&tag, kind, &man.pattern, mode, size, depth, &mut st, &format!(",\"unit\":{}", man.unit)));
                    }
                }
            }
        }
    }
}
