//! trace-replay: cold expert reads of a real decode routing trace, plain vs striped (b50-ssd cold A/B).
//!
//! ```text
//! trace-replay --trace trace.bin --experts experts.json [--stripe M1.stripe[:M2.stripe]] [--tokens 300]
//!              [--budget-gb 0] [--modes plain,striped] [--skip 0] [--tag T] [--out results.jsonl]
//! ```
//! `experts.json` = `tools/gguf_experts.py FILES --json` (file, tensor offset, bytes per expert slice of every
//! routed-expert tensor). For each decode token, layer by layer (decode cannot know layer L+1's experts before layer
//! L ran), every routed expert's gate/up/down slices are read at once through io_uring with O_DIRECT, so each read is
//! cold. Slices are widened to 4 KiB alignment (as the engine's ring does). `--budget-gb` simulates a RAM expert cache
//! (global LRU over (layer, expert)): hits issue no read. Reports per-token read time and effective GB/s.
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::time::Instant;
use stripe_read::uring::UringReader;
use stripe_read::{AlignedBuf, Manifest, Source};
use verify_batch::trace;

struct Slice {
    file: usize,
    off: u64,
    len: u64,
}

fn field<'a>(obj: &'a str, key: &str) -> &'a str {
    let k = format!("\"{key}\": ");
    let i = obj.find(&k).unwrap_or_else(|| panic!("experts.json lacks {key}")) + k.len();
    let rest = &obj[i..];
    let end = if rest.starts_with('"') { rest[1..].find('"').unwrap() + 2 } else { rest.find([',', '}', ']']).unwrap_or(rest.len()) };
    rest[..end].trim_matches('"')
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mut tr, mut ex, mut stripes, mut ntok, mut budget) = (String::new(), String::new(), String::new(), 300usize, 0.0f64);
    let (mut modes, mut skip, mut tag, mut out) = ("plain,striped".to_string(), 0usize, String::new(), None::<String>);
    let mut i = 1;
    while i + 1 < a.len() {
        let v = a[i + 1].clone();
        match a[i].as_str() {
            "--trace" => tr = v,
            "--experts" => ex = v,
            "--stripe" => stripes = v,
            "--tokens" => ntok = v.parse().unwrap(),
            "--budget-gb" => budget = v.parse().unwrap(),
            "--modes" => modes = v,
            "--skip" => skip = v.parse().unwrap(),
            "--tag" => tag = v,
            "--out" => out = Some(v),
            x => panic!("unknown arg {x}"),
        }
        i += 2;
    }
    // experts.json: a flat list of objects, one per routed-expert tensor (python json.dumps: `"key": value`)
    let text = std::fs::read_to_string(&ex).expect("--experts");
    let mut files: Vec<String> = Vec::new();
    let mut by_layer: BTreeMap<u16, Vec<(usize, u64, u64)>> = BTreeMap::new(); // layer -> (file, tensor off, bytes/expert)
    for obj in text.split("}, {") {
        let f = field(obj, "file").to_string();
        let name = field(obj, "name");
        let layer: u16 = name.split('.').nth(1).unwrap().parse().unwrap();
        let fi = files.iter().position(|x| *x == f).unwrap_or_else(|| {
            files.push(f.clone());
            files.len() - 1
        });
        by_layer.entry(layer).or_default().push((fi, field(obj, "offset").parse().unwrap(), field(obj, "expert_bytes").parse().unwrap()));
    }
    let slices = |layer: u16, e: u16| -> Vec<Slice> {
        by_layer[&layer]
            .iter()
            .map(|&(f, off, b)| {
                let s = off + e as u64 * b;
                let (lo, hi) = (s / 4096 * 4096, (s + b).div_ceil(4096) * 4096);
                Slice { file: f, off: lo, len: hi - lo }
            })
            .collect()
    };
    let expert_bytes = |layer: u16| -> u64 { by_layer[&layer].iter().map(|x| x.2).sum() };
    // decode tokens (same grouping as hot-experts route-stats)
    let recs = trace::parse(&std::fs::read(&tr).expect("--trace")).unwrap();
    let mut toks: Vec<Vec<(u16, Vec<u16>)>> = Vec::new();
    let mut cur: Vec<(u16, Vec<u16>)> = Vec::new();
    let mut decode = true;
    for r in &recs {
        match r {
            trace::Record::Begin { decode: d, .. } => {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
                decode = *d;
            }
            trace::Record::Route { layer, ids } if decode => {
                if cur.last().is_some_and(|(l, _)| *l >= *layer) {
                    toks.push(std::mem::take(&mut cur));
                }
                cur.push((*layer, ids.iter().copied().filter(|&e| e != u16::MAX).collect()));
            }
            _ => {}
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    let toks: Vec<_> = toks.into_iter().skip(skip).take(ntok).collect();
    let manifests: Vec<Manifest> = stripes.split(':').filter(|s| !s.is_empty()).map(|m| Manifest::load(m).unwrap()).collect();
    for m in &manifests {
        if let Some(r) = m.stale_reason() {
            panic!("stale stripe {}: {r}", m.side);
        }
    }
    let mut outf = out.map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap());
    let max_slice = by_layer.values().flatten().map(|x| x.2 + 8192).max().unwrap() as usize;
    let max_reads = by_layer.values().map(|v| v.len()).max().unwrap() * 64;
    let bufs: Vec<AlignedBuf> = (0..max_reads).map(|_| AlignedBuf::new(max_slice)).collect();
    for mode in modes.split(',') {
        let srcs: Vec<Source> = files
            .iter()
            .map(|f| {
                let canon = std::fs::canonicalize(f).unwrap();
                match manifests.iter().find(|m| std::path::Path::new(&m.src) == canon) {
                    Some(m) if mode == "striped" => Source::open_striped(m.clone()).unwrap(),
                    _ => Source::open_plain(f).unwrap(),
                }
            })
            .collect();
        let striped_files = srcs.iter().filter(|s| s.is_striped()).count();
        let mut rings: Vec<UringReader> = srcs.iter().map(|s| UringReader::new(s).expect("io_uring")).collect();
        // simulated RAM cache
        let cap = (budget * 1e9) as u64;
        let mut stamp_of: HashMap<(u16, u16), u64> = HashMap::new();
        let mut by_stamp: BTreeMap<u64, (u16, u16)> = BTreeMap::new();
        let (mut used, mut clock) = (0u64, 0u64);
        let (mut bytes, mut reads, mut hits) = (0u64, 0u64, 0u64);
        let mut per_tok_ms: Vec<f64> = Vec::new();
        let t0 = Instant::now();
        for tok in &toks {
            let ta = Instant::now();
            for (layer, ids) in tok {
                let mut n = 0usize;
                for &e in ids {
                    clock += 1;
                    if cap > 0 {
                        let k = (*layer, e);
                        if let Some(s) = stamp_of.insert(k, clock) {
                            by_stamp.remove(&s);
                            by_stamp.insert(clock, k);
                            hits += 1;
                            continue;
                        }
                        by_stamp.insert(clock, k);
                        used += expert_bytes(*layer);
                        while used > cap {
                            let (&s, &old) = by_stamp.iter().next().unwrap();
                            by_stamp.remove(&s);
                            stamp_of.remove(&old);
                            used -= expert_bytes(old.0);
                        }
                    }
                    for s in slices(*layer, e) {
                        // SAFETY: bufs[n] is not reused until this layer's reads are all reaped below
                        assert!(unsafe { rings[s.file].submit(s.off, s.len, bufs[n].as_ptr(), n as u64) }, "ring full");
                        n += 1;
                        bytes += s.len;
                        reads += 1;
                    }
                }
                let mut left = n;
                while left > 0 {
                    for r in rings.iter_mut().filter(|r| r.in_flight() > 0) {
                        // reap whatever each ring has; one blocking wait on the first busy ring per pass
                        let done = r.reap(1);
                        for d in &done {
                            d.result.as_ref().expect("read");
                        }
                        left -= done.len();
                        break;
                    }
                }
            }
            per_tok_ms.push(ta.elapsed().as_secs_f64() * 1e3);
        }
        let secs = t0.elapsed().as_secs_f64();
        let mut s = per_tok_ms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = per_tok_ms.iter().sum::<f64>() / per_tok_ms.len().max(1) as f64;
        let line = format!(
            "{{\"tag\":\"{tag}\",\"kind\":\"replay\",\"mode\":\"{mode}\",\"striped_files\":{striped_files},\"tokens\":{},\"budget_gb\":{budget},\"reads\":{reads},\"hits\":{hits},\"gb\":{:.3},\"secs\":{secs:.2},\"gbs\":{:.3},\"tok_ms_mean\":{mean:.1},\"tok_ms_p50\":{:.1},\"tok_ms_p90\":{:.1},\"read_tps_cap\":{:.2}}}",
            toks.len(), bytes as f64 / 1e9, bytes as f64 / secs / 1e9, s[s.len() / 2], s[s.len() * 9 / 10], 1000.0 / mean
        );
        println!("{line}");
        if let Some(f) = outf.as_mut() {
            writeln!(f, "{line}").unwrap();
        }
    }
}
