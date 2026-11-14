//! Page-cache control for mmap'd GGUF weights (autoengine, MIT; INTEGRATION-PLAN.md S0.1, S0.3, S0.4).
//!
//! * `gguf`: the tensor table (byte ranges per tensor, per shard).
//! * [`classify`]: tensor class from the placement (`--n-cpu-moe N`): dense (uploaded to a GPU), GPU experts,
//!   CPU experts (read through the mmap on every decode token), CPU lookups (token / per-layer embedding tables,
//!   sparse get_rows on the host).
//! * `sys`: mincore residency, major-fault counters (pid or cgroup), `posix_fadvise(DONTNEED)`, /proc/meminfo.
//! * [`plan_lock`]: the ranked RAM expert cache plan (hot.tsv order, budget = MemAvailable - floor - margin, capped by
//!   the cgroup's headroom); [`lock_slices`] runs it (`MADV_POPULATE_READ` + `mlock`); the C ABI
//!   `ae_cachectl_ram_cache` is what the engine calls (dlopen, only with `AE_RAM_EXPERTS=1`).
//!
//! Ideas from vmtouch (BSD-3, no code copied) and the li62 moeio survey rows.

pub mod gguf;
pub mod sys;

use std::collections::{BTreeMap, HashSet};

pub const GB: u64 = 1_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    Dense,
    GpuExperts,
    CpuExperts,
    CpuLookup,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::Dense, Class::GpuExperts, Class::CpuExperts, Class::CpuLookup];
    pub fn name(self) -> &'static str {
        match self {
            Class::Dense => "dense",
            Class::GpuExperts => "gpu_experts",
            Class::CpuExperts => "cpu_experts",
            Class::CpuLookup => "cpu_lookup",
        }
    }
    pub fn parse(s: &str) -> Option<Class> {
        Class::ALL.iter().copied().find(|c| c.name() == s)
    }
}

/// `blk.<L>.ffn_{up,gate,down}_exps.weight` (also the merged `ffn_gate_up_exps`) -> layer.
pub fn expert_layer(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (l, t) = rest.split_once('.')?;
    let l = l.parse::<u32>().ok()?;
    let is = t.starts_with("ffn_") && (t.contains("_exps.") || t.ends_with("_exps"));
    is.then_some(l)
}

/// Class of a tensor for llama.cpp's `--n-cpu-moe N` (routed experts of layers 0..N-1 stay in host memory; every
/// other weight is uploaded to a GPU with `-ngl 99`, except the embedding lookup tables, which stay on the host).
pub fn classify(name: &str, n_cpu_moe: u32) -> Class {
    if let Some(l) = expert_layer(name) {
        return if l < n_cpu_moe { Class::CpuExperts } else { Class::GpuExperts };
    }
    if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        return Class::CpuLookup;
    }
    Class::Dense
}

/// A byte range of one shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub shard: usize,
    pub off: u64,
    pub len: u64,
}

/// Byte ranges per class.
pub fn class_ranges(g: &gguf::Gguf, n_cpu_moe: u32) -> BTreeMap<Class, Vec<Range>> {
    let mut m: BTreeMap<Class, Vec<Range>> = BTreeMap::new();
    for t in &g.tensors {
        m.entry(classify(&t.name, n_cpu_moe)).or_default().push(Range { shard: t.shard, off: t.offset, len: t.nbytes });
    }
    m
}

/// What `cachectl prewarm` reads: `legacy` = today's read list (rank order, one expert slice per tensor, duplicates
/// kept), `ranges` = the same byte set sorted by (shard, offset) with overlapping and adjacent ranges merged.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PrewarmPlan {
    pub legacy: Vec<Range>,
    pub ranges: Vec<Range>,
    /// rank entries taken (the old `experts` count)
    pub experts: u64,
    /// sum of `legacy` lengths (the old `prewarmed_bytes`, duplicates counted twice)
    pub legacy_bytes: u64,
    /// sum of `ranges` lengths (unique bytes)
    pub bytes: u64,
}

/// The CPU-expert prewarm selection (council r1 item 3). The selection is exactly the old per-expert loop of
/// `cachectl prewarm`: rank lines in order, layers without CPU experts skipped, stop at the first expert whose slices
/// do not fit `budget` (counted over the bytes read so far), expert ids past a tensor's expert count skipped in that
/// tensor only. Only the read order changes: `ranges` is sorted and merged, so N readers sweep the file in order.
pub fn prewarm_plan(tensors: &[gguf::Tensor], n_cpu_moe: u32, rank: &[(u32, u32, u64)], budget: u64) -> PrewarmPlan {
    let mut by_layer: BTreeMap<u32, Vec<&gguf::Tensor>> = BTreeMap::new();
    for t in tensors {
        if classify(&t.name, n_cpu_moe) == Class::CpuExperts {
            by_layer.entry(expert_layer(&t.name).unwrap_or(u32::MAX)).or_default().push(t);
        }
    }
    let n_exp = |t: &gguf::Tensor| t.shape.last().copied().unwrap_or(1).max(1);
    let mut p = PrewarmPlan::default();
    for &(l, e, _) in rank {
        let Some(ts) = by_layer.get(&l) else { continue };
        let need: u64 = ts.iter().map(|t| t.nbytes / n_exp(t)).sum();
        if p.legacy_bytes + need > budget {
            break;
        }
        for t in ts {
            if e as u64 >= n_exp(t) {
                continue;
            }
            let stride = t.nbytes / n_exp(t);
            p.legacy.push(Range { shard: t.shard, off: t.offset + e as u64 * stride, len: stride });
            p.legacy_bytes += stride;
        }
        p.experts += 1;
    }
    p.ranges = merge_ranges(&p.legacy);
    p.bytes = p.ranges.iter().map(|r| r.len).sum();
    p
}

/// What `cachectl preload` reads (council r2 item 4): the bytes the load itself reads, in file order. That is every
/// tensor of the main GGUF except the CPU experts (read later by `prewarm`, needed only at the first request) and the
/// per-layer embedding table (a lazy range, never read at load), then each extra file (the `--model-draft` GGUF) whole.
/// `token_embd` stays in: today's load reads it too (MAP_POPULATE on the 27B, WILLNEED on Flash-Next).
/// With `repack`, the CPU experts ggml-cpu repacks at load stay in too: the load copies them out of the mapping (lead
/// 11:51Z: prewarm skips them since r2-hygiene, so without this nothing reads those 5.71 GiB ahead).
/// Extra file `i` is shard `n_main_shards + i` in `ranges`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreloadPlan {
    pub ranges: Vec<Range>,
    pub main_bytes: u64,
    pub extra_bytes: u64,
}

/// ggml-cpu's x86 AVX2 repack predicate (Q4_0, Q4_K, IQ4_NL, MXFP4 with `ne[1] % 8 == 0`; `shape` in GGUF order).
/// The same rule as r2-hygiene's `repacked_on_avx2`; use that one once both branches are in master.
fn preload_repacked(ggml_type: u32, shape: &[u64]) -> bool {
    matches!(ggml_type, 2 | 12 | 20 | 39) && shape.get(1).is_some_and(|n| n % 8 == 0)
}

pub fn preload_skips(t: &gguf::Tensor, n_cpu_moe: u32, repack: bool) -> bool {
    t.name == "per_layer_token_embd.weight"
        || (classify(&t.name, n_cpu_moe) == Class::CpuExperts && !(repack && preload_repacked(t.ggml_type, &t.shape)))
}

/// File order reads ahead of the loader only while it uploads its contexts in (lazy, buffer-type name) order
/// (CPU_REPACK, SYCL0, SYCL1); tests/test_loader_order.py fails if the fork's loader changes that.
pub fn preload_plan(g: &gguf::Gguf, n_cpu_moe: u32, repack: bool, extra_sizes: &[u64]) -> PreloadPlan {
    let main: Vec<Range> = g.tensors.iter().filter(|t| !preload_skips(t, n_cpu_moe, repack))
        .map(|t| Range { shard: t.shard, off: t.offset, len: t.nbytes }).collect();
    let mut ranges = merge_ranges(&main);
    let main_bytes = ranges.iter().map(|r| r.len).sum();
    let n = g.paths.len();
    let extra: Vec<Range> = extra_sizes.iter().enumerate().filter(|(_, l)| **l > 0)
        .map(|(i, l)| Range { shard: n + i, off: 0, len: *l }).collect();
    ranges.extend(extra.iter().copied());
    PreloadPlan { ranges, main_bytes, extra_bytes: extra.iter().map(|r| r.len).sum() }
}

/// Sort by (shard, offset) and merge overlapping or touching ranges; empty ranges are dropped.
pub fn merge_ranges(rs: &[Range]) -> Vec<Range> {
    let mut v: Vec<Range> = rs.iter().copied().filter(|r| r.len > 0).collect();
    v.sort_by_key(|r| (r.shard, r.off));
    let mut out: Vec<Range> = Vec::with_capacity(v.len());
    for r in v {
        if let Some(last) = out.last_mut() {
            if last.shard == r.shard && r.off <= last.off + last.len {
                last.len = last.len.max(r.off + r.len - last.off);
                continue;
            }
        }
        out.push(r);
    }
    out
}

/// Cut ranges into pieces of at most `chunk` bytes, in order (the work items of the parallel prewarm).
pub fn split_ranges(rs: &[Range], chunk: u64) -> Vec<Range> {
    let chunk = chunk.max(1);
    let mut out = Vec::new();
    for r in rs {
        let mut o = 0;
        while o < r.len {
            let k = (r.len - o).min(chunk);
            out.push(Range { shard: r.shard, off: r.off + o, len: k });
            o += k;
        }
    }
    out
}

/// A read-rate cap shared by all prewarm readers (`--max-mbps`; the NVMe scheduler is `none`, so ionice does not
/// protect Kev/Laya). `take(n)` books n bytes and sleeps until the running total fits `rate` bytes/s since the start.
pub struct Pacer {
    rate: Option<u64>,
    t0: std::time::Instant,
    booked: std::sync::atomic::AtomicU64,
}

impl Pacer {
    /// `max_mbps` in MB/s (10^6 bytes); None or 0 = no cap.
    pub fn new(max_mbps: Option<f64>) -> Pacer {
        let rate = max_mbps.filter(|m| *m > 0.0 && m.is_finite()).map(|m| (m * 1e6) as u64).filter(|r| *r > 0);
        Pacer { rate, t0: std::time::Instant::now(), booked: std::sync::atomic::AtomicU64::new(0) }
    }
    pub fn take(&self, n: u64) {
        let Some(rate) = self.rate else { return };
        let total = self.booked.fetch_add(n, std::sync::atomic::Ordering::Relaxed) + n;
        let due = std::time::Duration::from_secs_f64(total as f64 / rate as f64);
        if let Some(wait) = due.checked_sub(self.t0.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}

/// Read `ranges` through the page cache (pread into a scratch buffer) on `threads` workers. Work items are `chunk`-byte
/// pieces taken in file order from a shared counter, so the disk sees `threads` nearby requests at once instead of
/// queue depth 1. Returns the bytes read; the first error stops all workers.
pub fn prewarm_read(files: &[std::fs::File], ranges: &[Range], threads: usize, chunk: u64, pacer: &Pacer)
                    -> std::io::Result<u64> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let items = split_ranges(ranges, chunk);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let threads = threads.clamp(1, 64).min(items.len().max(1));
    let buf_len = chunk.clamp(4096, 4 << 20) as usize;
    let parts: Vec<std::io::Result<u64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let (items, next, stop, pacer) = (&items, &next, &stop, pacer);
                sc.spawn(move || {
                    let mut buf = vec![0u8; buf_len];
                    let mut done = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(r) = items.get(i) else { break };
                        let f = files.get(r.shard).ok_or_else(|| {
                            stop.store(true, Ordering::Relaxed);
                            std::io::Error::other(format!("no file for shard {}", r.shard))
                        })?;
                        pacer.take(r.len);
                        match sys::read_through(f, r.off, r.len, &mut buf) {
                            Ok(n) => done += n,
                            Err(e) => {
                                stop.store(true, Ordering::Relaxed);
                                return Err(e);
                            }
                        }
                    }
                    Ok(done)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(std::io::Error::other("worker panicked")))).collect()
    });
    let mut total = 0;
    for p in parts {
        total += p?;
    }
    Ok(total)
}

/// `"<class>":{"bytes":B,"resident":R` -> (B, R) from a `cachectl residency` line (no JSON crate in this tool).
pub fn snapshot_class(json: &str, class: &str) -> Option<(u64, u64)> {
    let i = json.find(&format!("\"{class}\":{{\"bytes\":"))?;
    let rest = &json[i + class.len() + 12..];
    let num = |s: &str| -> Option<u64> { s[..s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len())].parse().ok() };
    let b = num(rest)?;
    let j = rest.find("\"resident\":")?;
    Some((b, num(&rest[j + 11..])?))
}

/// One time from a snapshot: `"at":T`.
pub fn snapshot_at(json: &str) -> Option<f64> {
    let i = json.find("\"at\":")?;
    let s = &json[i + 5..];
    s[..s.find([',', '}']).unwrap_or(s.len())].trim().parse().ok()
}

/// One expert tensor in memory (C ABI layout): `n_expert` slices of `stride` bytes from `base`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExpertTensor {
    pub layer: u32,
    pub n_expert: u32,
    pub base: *const u8,
    pub stride: u64,
}

/// One memory slice to lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    pub addr: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LockPlan {
    pub slices: Vec<Slice>,
    pub experts: usize,
    pub bytes: u64,
    /// bytes of every CPU expert passed in (locked + tail)
    pub total_bytes: u64,
    /// share of the ranking's decode routes (CPU layers only) covered by the locked experts
    pub route_share: f64,
    pub ranked_cpu_entries: usize,
}

/// The lock order: ranking lines in file order (best first), only (layer, expert) pairs that exist in `tensors`,
/// each pair = its slice in every expert tensor of that layer (up, gate, down); a strict prefix that fits `budget`.
/// Everything after the first pair that does not fit stays on plain mmap (the tail).
pub fn plan_lock(tensors: &[ExpertTensor], ranking: &[(u32, u32, u64)], budget: u64) -> LockPlan {
    let mut by_layer: BTreeMap<u32, Vec<&ExpertTensor>> = BTreeMap::new();
    let mut total = 0u64;
    for t in tensors {
        total += t.stride * t.n_expert as u64;
        by_layer.entry(t.layer).or_default().push(t);
    }
    let mut seen = HashSet::new();
    let mut p = LockPlan { total_bytes: total, ..Default::default() };
    let (mut routes_all, mut routes_locked) = (0u64, 0u64);
    let mut full = false;
    for &(layer, expert, count) in ranking {
        let Some(ts) = by_layer.get(&layer) else { continue };
        if ts.iter().any(|t| expert >= t.n_expert) || !seen.insert((layer, expert)) {
            continue;
        }
        p.ranked_cpu_entries += 1;
        routes_all += count;
        if full {
            continue;
        }
        let need: u64 = ts.iter().map(|t| t.stride).sum();
        if p.bytes + need > budget {
            full = true;
            continue;
        }
        for t in ts {
            p.slices.push(Slice { addr: t.base as usize + (expert as u64 * t.stride) as usize, len: t.stride as usize });
        }
        p.bytes += need;
        p.experts += 1;
        routes_locked += count;
    }
    p.route_share = if routes_all > 0 { routes_locked as f64 / routes_all as f64 } else { 0.0 };
    p
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetInputs {
    pub mem_available: u64,
    pub floor: u64,
    pub margin: u64,
    /// cgroup memory.max minus its anon bytes (None = no limit)
    pub cgroup_headroom: Option<u64>,
    /// explicit cap (AE_RAM_EXPERTS_BUDGET_MIB)
    pub cap: Option<u64>,
}

/// budget = MemAvailable - floor - margin (plan S0.4: 18 GB watchdog floor + 4 GB margin), never above the cgroup's
/// headroom minus the margin (locked pages are charged to the container) or the explicit cap.
pub fn budget(b: &BudgetInputs) -> u64 {
    let mut x = b.mem_available.saturating_sub(b.floor + b.margin);
    if let Some(h) = b.cgroup_headroom {
        x = x.min(h.saturating_sub(b.margin));
    }
    if let Some(c) = b.cap {
        x = x.min(c);
    }
    x
}

#[derive(Debug, Clone, Default)]
pub struct LockResult {
    pub locked_bytes: u64,
    pub populate_unsupported: bool,
    pub error: Option<String>,
    pub secs: f64,
}

fn page_align(s: Slice, page: usize) -> (usize, usize) {
    let a = s.addr & !(page - 1);
    let e = (s.addr + s.len).div_ceil(page) * page;
    (a, e - a)
}

/// `MADV_POPULATE_READ` (Linux 5.14+, read faults without locking) then `mlock` on each slice, in plan order, on
/// `threads` workers (contiguous chunks, so a failure leaves a prefix of each chunk locked). Stops at the first mlock
/// error (RLIMIT_MEMLOCK: the container needs `--ulimit memlock=-1`).
pub fn lock_slices(slices: &[Slice], threads: usize) -> LockResult {
    let t0 = std::time::Instant::now();
    let page = sys::page_size();
    let threads = threads.clamp(1, 64);
    let chunk = slices.len().div_ceil(threads).max(1);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let parts: Vec<(u64, bool, Option<String>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = slices
            .chunks(chunk)
            .map(|part| {
                let stop = &stop;
                sc.spawn(move || {
                    let (mut locked, mut nopop, mut err) = (0u64, false, None);
                    for s in part {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        let (a, l) = page_align(*s, page);
                        if !nopop {
                            if let Err(e) = sys::madvise_populate_read(a, l) {
                                // EINVAL: kernel without MADV_POPULATE_READ; mlock faults the pages in anyway
                                if e.raw_os_error() == Some(libc::EINVAL) {
                                    nopop = true;
                                } else {
                                    err = Some(format!("MADV_POPULATE_READ: {e}"));
                                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        if let Err(e) = sys::mlock(a, l) {
                            err = Some(format!("mlock after {locked} bytes in this worker: {e}"));
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        locked += l as u64;
                    }
                    (locked, nopop, err)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or((0, false, Some("worker panicked".into())))).collect()
    });
    let mut r = LockResult { secs: t0.elapsed().as_secs_f64(), ..Default::default() };
    for (l, np, e) in parts {
        r.locked_bytes += l;
        r.populate_unsupported |= np;
        if r.error.is_none() {
            r.error = e;
        }
    }
    r
}

fn env_u64(k: &str) -> Option<u64> {
    std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

/// Budget inputs from this process's view: /proc/meminfo and its own cgroup (inside a container with a private
/// cgroup namespace /sys/fs/cgroup is the container's), env overrides AE_RAM_EXPERTS_FLOOR_GB (18),
/// AE_RAM_EXPERTS_MARGIN_GB (4), AE_RAM_EXPERTS_BUDGET_MIB (cap).
pub fn budget_inputs_from_env() -> BudgetInputs {
    let mi = sys::meminfo().unwrap_or_default();
    BudgetInputs {
        mem_available: mi.available,
        floor: env_u64("AE_RAM_EXPERTS_FLOOR_GB").unwrap_or(18) * GB,
        margin: env_u64("AE_RAM_EXPERTS_MARGIN_GB").unwrap_or(4) * GB,
        cgroup_headroom: sys::own_cgroup_headroom(),
        cap: env_u64("AE_RAM_EXPERTS_BUDGET_MIB").map(|m| m << 20),
    }
}

/// The whole S0.4 step for the engine: read the ranking, size the budget, lock, and describe it in one line.
pub fn ram_cache(tensors: &[ExpertTensor], rank_path: &str) -> (u64, String) {
    let text = match std::fs::read_to_string(rank_path) {
        Ok(t) => t,
        Err(e) => return (0, format!("cannot read ranking {rank_path}: {e}; RAM expert cache off")),
    };
    let ranking = match hot_experts::read_tsv(&text) {
        Ok(r) => r,
        Err(e) => return (0, format!("bad ranking {rank_path}: {e}; RAM expert cache off")),
    };
    let bi = budget_inputs_from_env();
    let b = budget(&bi);
    let p = plan_lock(tensors, &ranking, b);
    // the tail stays on plain mmap: MADV_RANDOM so a tail fault reads only its own pages, not readahead of neighbouring
    // (cold) experts into the little page cache the cgroup has left (AE_RAM_EXPERTS_TAIL_RANDOM=0 keeps the default)
    let random = std::env::var("AE_RAM_EXPERTS_TAIL_RANDOM").map(|v| v != "0").unwrap_or(true);
    if random {
        for t in tensors {
            let s = Slice { addr: t.base as usize, len: (t.stride * t.n_expert as u64) as usize };
            let (a, l) = page_align(s, sys::page_size());
            unsafe { libc::madvise(a as *mut libc::c_void, l, libc::MADV_RANDOM) };
        }
    }
    let threads = env_u64("AE_RAM_EXPERTS_THREADS").unwrap_or(8) as usize;
    let r = lock_slices(&p.slices, threads);
    let after = sys::meminfo().unwrap_or_default();
    let msg = format!(
        "locked {:.2} GB = {} of {} ranked CPU experts ({:.1} % of their ranked routes) in {:.1} s; CPU experts {:.2} GB, \
         tail {:.2} GB on mmap; budget {:.2} GB (MemAvailable {:.2} GB - floor {:.0} - margin {:.0}, cgroup headroom {}, cap {}); \
         MemAvailable after {:.2} GB; tail MADV_RANDOM {}{}{}",
        r.locked_bytes as f64 / GB as f64, p.experts, p.ranked_cpu_entries, 100.0 * p.route_share, r.secs,
        p.total_bytes as f64 / GB as f64, p.total_bytes.saturating_sub(r.locked_bytes) as f64 / GB as f64,
        b as f64 / GB as f64, bi.mem_available as f64 / GB as f64, bi.floor as f64 / GB as f64, bi.margin as f64 / GB as f64,
        bi.cgroup_headroom.map(|h| format!("{:.2} GB", h as f64 / GB as f64)).unwrap_or_else(|| "none".into()),
        bi.cap.map(|h| format!("{:.2} GB", h as f64 / GB as f64)).unwrap_or_else(|| "none".into()),
        after.available as f64 / GB as f64, random,
        if r.populate_unsupported { "; MADV_POPULATE_READ unsupported (mlock faulted the pages)" } else { "" },
        r.error.as_ref().map(|e| format!("; STOPPED: {e}")).unwrap_or_default(),
    );
    (r.locked_bytes, msg)
}

/// C ABI for the engine (engine/llama/src/llama-model-loader.cpp, behind AE_RAM_EXPERTS=1). Writes a NUL-terminated
/// one-line summary into `msg` and returns the locked bytes.
///
/// # Safety
/// `t` points to `n` valid entries whose `base`/`stride`/`n_expert` describe mapped memory; `rank_path` is a
/// NUL-terminated string; `msg` has room for `msg_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ae_cachectl_ram_cache(t: *const ExpertTensor, n: usize, rank_path: *const libc::c_char,
                                               msg: *mut libc::c_char, msg_len: usize) -> u64 {
    let ts = if t.is_null() || n == 0 { &[][..] } else { std::slice::from_raw_parts(t, n) };
    let path = if rank_path.is_null() { String::new() } else {
        std::ffi::CStr::from_ptr(rank_path).to_string_lossy().into_owned()
    };
    let (locked, text) = ram_cache(ts, &path);
    if !msg.is_null() && msg_len > 0 {
        let b = text.as_bytes();
        let k = b.len().min(msg_len - 1);
        std::ptr::copy_nonoverlapping(b.as_ptr(), msg as *mut u8, k);
        *msg.add(k) = 0;
    }
    locked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        assert_eq!(expert_layer("blk.12.ffn_up_exps.weight"), Some(12));
        assert_eq!(expert_layer("blk.3.ffn_gate_up_exps.weight"), Some(3));
        assert_eq!(expert_layer("blk.3.ffn_up_shexp.weight"), None);
        assert_eq!(expert_layer("blk.3.ffn_gate_inp.weight"), None);
        assert_eq!(classify("blk.41.ffn_down_exps.weight", 42), Class::CpuExperts);
        assert_eq!(classify("blk.42.ffn_down_exps.weight", 42), Class::GpuExperts);
        assert_eq!(classify("per_layer_token_embd.weight", 42), Class::CpuLookup);
        assert_eq!(classify("blk.0.attn_qkv.weight", 42), Class::Dense);
        assert_eq!(classify("blk.0.ffn_up_exps.weight", 0), Class::GpuExperts);
        assert_eq!(Class::parse("cpu_experts"), Some(Class::CpuExperts));
    }

    fn tens(layer: u32, base: usize) -> ExpertTensor {
        ExpertTensor { layer, n_expert: 4, base: base as *const u8, stride: 100 }
    }

    #[test]
    fn plan_takes_ranked_prefix_within_budget() {
        // two layers x (up, gate, down), 4 experts of 100 bytes each: one pair = 300 bytes
        let ts = [tens(0, 0x1000), tens(0, 0x2000), tens(0, 0x3000), tens(1, 0x4000), tens(1, 0x5000), tens(1, 0x6000)];
        let rank = vec![(1, 2, 50), (0, 1, 30), (9, 0, 99), (0, 1, 7), (0, 7, 5), (1, 0, 20)];
        let p = plan_lock(&ts, &rank, 650);
        assert_eq!(p.experts, 2);
        assert_eq!(p.bytes, 600);
        assert_eq!(p.total_bytes, 2400);
        assert_eq!(p.ranked_cpu_entries, 3); // layer 9 absent, repeat and expert 7 >= n_expert skipped
        assert_eq!(p.slices[0], Slice { addr: 0x4000 + 200, len: 100 });
        assert_eq!(p.slices[3], Slice { addr: 0x1000 + 100, len: 100 });
        assert!((p.route_share - 80.0 / 100.0).abs() < 1e-9);
        // strict prefix: a later smaller pair is not taken once one does not fit
        let p0 = plan_lock(&ts, &rank, 299);
        assert_eq!(p0.experts, 0);
        assert_eq!(p0.route_share, 0.0);
    }

    #[test]
    fn budget_rule() {
        let b = BudgetInputs { mem_available: 46 * GB, floor: 18 * GB, margin: 4 * GB, cgroup_headroom: None, cap: None };
        assert_eq!(budget(&b), 24 * GB);
        assert_eq!(budget(&BudgetInputs { cgroup_headroom: Some(20 * GB), ..b }), 16 * GB);
        assert_eq!(budget(&BudgetInputs { cap: Some(5 * GB), ..b }), 5 * GB);
        assert_eq!(budget(&BudgetInputs { mem_available: 10 * GB, ..b }), 0);
    }

    #[test]
    fn lock_real_mapping_and_residency() {
        // a small file mapping: lock the plan, then the slices are resident (mincore) and the lock is counted
        let d = std::env::temp_dir().join(format!("cachectl-lock-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("w.bin");
        let page = sys::page_size();
        std::fs::write(&p, vec![3u8; page * 16]).unwrap();
        let m = sys::Map::open(&p).unwrap();
        let ts = [ExpertTensor { layer: 0, n_expert: 8, base: m.addr() as *const u8, stride: (page * 2) as u64 }];
        let plan = plan_lock(&ts, &[(0, 5, 9), (0, 1, 1)], (page * 4) as u64);
        assert_eq!(plan.experts, 2);
        let r = lock_slices(&plan.slices, 2);
        if let Some(e) = &r.error {
            // RLIMIT_MEMLOCK too small in this sandbox: the plan and the error path are still checked
            assert!(e.contains("mlock"), "{e}");
        } else {
            assert_eq!(r.locked_bytes, (page * 4) as u64);
            let res = m.resident_bytes(page as u64 * 10, page as u64 * 2).unwrap();
            assert_eq!(res, (page * 2) as u64);
            for s in &plan.slices {
                sys::munlock(s.addr, s.len).unwrap();
            }
        }
        drop(m);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Two shards, 6 layers x (gate, up, down) expert tensors with odd strides plus dense/lookup tensors in between;
    /// layers 0..ncm are CPU experts.
    fn fake_tensors(seed: u64) -> Vec<gguf::Tensor> {
        let mut rng = Lcg(seed);
        let (mut v, mut off) = (Vec::new(), [64u64, 32u64]);
        let mut add = |name: String, shape: Vec<u64>, nbytes: u64, shard: usize, v: &mut Vec<gguf::Tensor>| {
            v.push(gguf::Tensor { name, shape, ggml_type: 0, shard, offset: off[shard], nbytes });
            off[shard] += nbytes;
        };
        add("token_embd.weight".into(), vec![8, 16], 300, 0, &mut v);
        for l in 0..6u32 {
            let shard = (l as usize) / 3;
            add(format!("blk.{l}.attn_qkv.weight"), vec![8, 8], 64 + rng.next() % 9, shard, &mut v);
            let n_e = if l == 4 { 5 } else { 8 }; // one layer with fewer experts: rank ids 5..7 skipped there
            for k in ["gate", "up", "down"] {
                let stride = 7 + rng.next() % 31;
                // a few bytes of padding past the last expert (nbytes includes alignment)
                add(format!("blk.{l}.ffn_{k}_exps.weight"), vec![4, 4, n_e], stride * n_e + rng.next() % 3, shard, &mut v);
            }
        }
        v
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// The old `cachectl prewarm` loop, verbatim in logic, recording the bytes it reads into a bitmap per shard.
    fn old_loop_bitmap(ts: &[gguf::Tensor], ncm: u32, rank: &[(u32, u32, u64)], budget: u64) -> (Vec<Vec<bool>>, u64, u64) {
        let mut by_layer: BTreeMap<u32, Vec<&gguf::Tensor>> = BTreeMap::new();
        for t in ts {
            if classify(&t.name, ncm) == Class::CpuExperts {
                by_layer.entry(expert_layer(&t.name).unwrap_or(u32::MAX)).or_default().push(t);
            }
        }
        let mut bm = vec![vec![false; 4096]; 2];
        let (mut done, mut experts) = (0u64, 0u64);
        for &(l, e, _) in rank {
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
                for b in t.offset + e as u64 * stride..t.offset + (e as u64 + 1) * stride {
                    bm[t.shard][b as usize] = true;
                }
                done += stride;
            }
            experts += 1;
        }
        (bm, done, experts)
    }

    #[test]
    fn prewarm_plan_covers_exactly_the_old_byte_set() {
        for seed in 0..300u64 {
            let ts = fake_tensors(seed);
            let mut rng = Lcg(seed ^ 0x9e37);
            let ncm = (rng.next() % 7) as u32;
            let n = (rng.next() % 60) as usize;
            // rank lines may name GPU layers, missing layers, repeats and expert ids past n_expert
            let rank: Vec<(u32, u32, u64)> = (0..n).map(|_| ((rng.next() % 8) as u32, (rng.next() % 9) as u32, rng.next() % 100)).collect();
            let budget = match seed % 4 { 0 => u64::MAX, 1 => 0, _ => rng.next() % 2500 };
            let (bm, old_done, old_experts) = old_loop_bitmap(&ts, ncm, &rank, budget);
            let p = prewarm_plan(&ts, ncm, &rank, budget);
            assert_eq!((p.legacy_bytes, p.experts), (old_done, old_experts), "seed {seed}: old counters");
            let mut got = vec![vec![false; 4096]; 2];
            for w in p.ranges.windows(2) {
                // sorted, no overlap, merged (a gap between neighbours on the same shard)
                assert!((w[0].shard, w[0].off) < (w[1].shard, w[1].off), "seed {seed}: order");
                assert!(w[0].shard != w[1].shard || w[0].off + w[0].len < w[1].off, "seed {seed}: overlap/adjacent");
            }
            for r in &p.ranges {
                assert!(r.len > 0);
                for b in r.off..r.off + r.len {
                    assert!(!got[r.shard][b as usize], "seed {seed}: byte read twice");
                    got[r.shard][b as usize] = true;
                }
            }
            assert_eq!(got, bm, "seed {seed}: byte set differs from the old loop");
            assert_eq!(p.bytes, bm.iter().flatten().filter(|x| **x).count() as u64);
        }
    }

    #[test]
    fn full_budget_reads_whole_cpu_expert_tensors_in_file_order() {
        // every (layer, expert) ranked, no budget: each CPU expert tensor is one range up to stride * n_expert
        let ts = fake_tensors(7);
        let rank: Vec<(u32, u32, u64)> = (0..6).flat_map(|l| (0..8).map(move |e| (l, e, 1))).collect();
        let p = prewarm_plan(&ts, 6, &rank, u64::MAX);
        let mut want = Vec::new();
        for t in &ts {
            if classify(&t.name, 6) == Class::CpuExperts {
                let n_e = *t.shape.last().unwrap();
                want.push(Range { shard: t.shard, off: t.offset, len: t.nbytes / n_e * n_e });
            }
        }
        assert_eq!(p.ranges, merge_ranges(&want));
        assert_eq!(p.experts, 48);
    }

    /// Bitmap of the bytes `rs` cover per shard; panics if a byte is covered twice.
    fn cover_once(rs: &[Range], shard_len: &[u64]) -> Vec<Vec<bool>> {
        let mut bm: Vec<Vec<bool>> = shard_len.iter().map(|l| vec![false; *l as usize]).collect();
        for r in rs {
            for b in r.off..r.off + r.len {
                assert!(!bm[r.shard][b as usize], "byte {b} of shard {} covered twice", r.shard);
                bm[r.shard][b as usize] = true;
            }
        }
        bm
    }

    #[test]
    fn preload_plan_fake_model() {
        let mut ts = fake_tensors(3);
        let (o0, o1) = (ts.iter().filter(|t| t.shard == 0).map(|t| t.offset + t.nbytes).max().unwrap(),
                        ts.iter().filter(|t| t.shard == 1).map(|t| t.offset + t.nbytes).max().unwrap());
        ts.push(gguf::Tensor { name: "per_layer_token_embd.weight".into(), shape: vec![4, 9], ggml_type: 0, shard: 1, offset: o1, nbytes: 77 });
        let g = gguf::Gguf { paths: vec!["a".into(), "b".into()], tensors: ts.clone() };
        let p = preload_plan(&g, 4, true, &[500, 0]);
        let bm = cover_once(&p.ranges, &[o0, o1 + 77, 500]);
        for t in &ts {
            let want = !preload_skips(t, 4, true);
            assert!(bm[t.shard][t.offset as usize..(t.offset + t.nbytes) as usize].iter().all(|x| *x == want), "{}", t.name);
        }
        assert!(bm[2].iter().all(|x| *x), "the draft file is read whole");
        assert_eq!(p.extra_bytes, 500);
        assert_eq!(p.main_bytes + p.extra_bytes, p.ranges.iter().map(|r| r.len).sum::<u64>());
        // the draft comes after the main model, the main model in file order
        assert_eq!(p.ranges.last().unwrap().shard, 2);
        assert!(p.ranges.windows(2).all(|w| (w[0].shard, w[0].off) < (w[1].shard, w[1].off)));
        // no CPU experts at ncm 0: the main part is the whole data section minus the PLE table, in one range per shard
        let p0 = preload_plan(&g, 0, true, &[]);
        assert_eq!(p0.ranges.len(), 2);
        assert_eq!(p0.ranges[1], Range { shard: 1, off: 32, len: o1 - 32 });
    }

    /// The real headers (header-only read, no weights); skipped when the models are not on this host.
    const M: &str = "/srv/noevia-models/candidates/hf-downloads";

    #[test]
    fn preload_plan_flashnext_header() {
        let p = format!("{M}/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        let d = format!("{M}/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf");
        let (Ok(g), Ok(dm)) = (gguf::read(std::path::Path::new(&p)), std::fs::metadata(&d)) else {
            eprintln!("skip: no Flash-Next GGUF here");
            return;
        };
        let plan = preload_plan(&g, 42, true, &[dm.len()]);
        // every planned byte is a tensor byte of a preloaded tensor (or the draft), each once; nothing of the skipped
        let mut want: Vec<Range> = g.tensors.iter().filter(|t| !preload_skips(t, 42, true))
            .map(|t| Range { shard: t.shard, off: t.offset, len: t.nbytes }).collect();
        want.push(Range { shard: g.paths.len(), off: 0, len: dm.len() });
        assert_eq!(plan.ranges, merge_ranges(&want));
        let skipped: Vec<Range> = g.tensors.iter().filter(|t| preload_skips(t, 42, true))
            .map(|t| Range { shard: t.shard, off: t.offset, len: t.nbytes }).collect();
        for s in &skipped {
            for r in plan.ranges.iter().filter(|r| r.shard == s.shard) {
                assert!(r.off + r.len <= s.off || s.off + s.len <= r.off, "{s:?} overlaps {r:?}");
            }
        }
        let n_tensor: u64 = want.iter().map(|r| r.len).sum();
        assert_eq!(plan.main_bytes + plan.extra_bytes, n_tensor, "no byte twice (tensor ranges are disjoint)");
        let cpu: u64 = g.tensors.iter().filter(|t| classify(&t.name, 42) == Class::CpuExperts).map(|t| t.nbytes).sum();
        // the repacked CPU experts (13 IQ4_NL tensors, 5.71 GiB) are in; --no-repack takes them out again
        let rep: u64 = g.tensors.iter().filter(|t| classify(&t.name, 42) == Class::CpuExperts && !preload_skips(t, 42, true))
            .map(|t| t.nbytes).sum();
        assert!((rep as f64 / (1u64 << 30) as f64 - 5.71).abs() < 0.05, "repacked {rep}");
        assert_eq!(preload_plan(&g, 42, false, &[dm.len()]).main_bytes, plan.main_bytes - rep);
        let ple = g.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight").expect("PLE table").nbytes;
        assert!(cpu > 30 * GB && ple > 10 * GB, "cpu {cpu} ple {ple}");
        eprintln!("flash-next preload: main {:.2} GB + draft {:.2} GB in {} ranges; skipped cpu_experts {:.2} GB, PLE {:.2} GB",
                  plan.main_bytes as f64 / 1e9, plan.extra_bytes as f64 / 1e9, plan.ranges.len(), cpu as f64 / 1e9, ple as f64 / 1e9);
    }

    #[test]
    fn preload_plan_27b_header_is_the_whole_data_section() {
        let p = format!("{M}/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf");
        let Ok(g) = gguf::read(std::path::Path::new(&p)) else {
            eprintln!("skip: no 27B GGUF here");
            return;
        };
        let len = std::fs::metadata(&p).unwrap().len();
        let start = g.tensors.iter().map(|t| t.offset).min().unwrap();
        let plan = preload_plan(&g, 0, true, &[]);
        assert_eq!(plan.ranges, vec![Range { shard: 0, off: start, len: len - start }]);
        assert_eq!(plan.extra_bytes, 0);
    }

    #[test]
    fn merge_and_split() {
        let r = |shard, off, len| Range { shard, off, len };
        let m = merge_ranges(&[r(1, 10, 5), r(0, 20, 5), r(0, 0, 10), r(0, 10, 3), r(0, 25, 0), r(0, 5, 2), r(1, 15, 1)]);
        assert_eq!(m, vec![r(0, 0, 13), r(0, 20, 5), r(1, 10, 6)]);
        let s = split_ranges(&m, 4);
        assert_eq!(s.iter().map(|x| x.len).sum::<u64>(), 13 + 5 + 6);
        assert!(s.iter().all(|x| x.len <= 4 && x.len > 0));
        assert_eq!(s[0], r(0, 0, 4));
        assert_eq!(s[3], r(0, 12, 1));
        assert_eq!(merge_ranges(&s), m);
    }

    #[test]
    fn parallel_read_returns_every_planned_byte() {
        let d = std::env::temp_dir().join(format!("cachectl-prewarm-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (a, b) = (d.join("a.bin"), d.join("b.bin"));
        std::fs::write(&a, vec![1u8; 1 << 20]).unwrap();
        std::fs::write(&b, vec![2u8; 300_000]).unwrap();
        let files = vec![std::fs::File::open(&a).unwrap(), std::fs::File::open(&b).unwrap()];
        let rs = merge_ranges(&[Range { shard: 0, off: 4096, len: 700_000 }, Range { shard: 1, off: 0, len: 299_999 },
                                Range { shard: 0, off: 900_000, len: 100_000 }]);
        for th in [1, 3, 8] {
            assert_eq!(prewarm_read(&files, &rs, th, 65_536, &Pacer::new(None)).unwrap(), 700_000 + 299_999 + 100_000);
        }
        // a range past EOF reads what exists; a missing shard is an error
        assert_eq!(prewarm_read(&files, &[Range { shard: 1, off: 299_000, len: 5000 }], 2, 4096, &Pacer::new(None)).unwrap(), 1000);
        assert!(prewarm_read(&files, &[Range { shard: 5, off: 0, len: 10 }], 2, 4096, &Pacer::new(None)).is_err());
        // a 10 MB/s cap on ~1.1 MB takes >= ~0.1 s; the result is unchanged
        let t = std::time::Instant::now();
        assert_eq!(prewarm_read(&files, &rs, 4, 65_536, &Pacer::new(Some(10.0))).unwrap(), 700_000 + 299_999 + 100_000);
        assert!(t.elapsed().as_secs_f64() >= 0.09, "{:?}", t.elapsed());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn pacer_caps_and_off() {
        let p = Pacer::new(Some(50.0)); // 50 MB/s: 5 MB booked = 0.1 s
        let t = std::time::Instant::now();
        for _ in 0..5 {
            p.take(1_000_000);
        }
        let e = t.elapsed().as_secs_f64();
        assert!((0.09..0.5).contains(&e), "{e}");
        for off in [None, Some(0.0), Some(f64::INFINITY), Some(-1.0)] {
            let t = std::time::Instant::now();
            Pacer::new(off).take(u64::MAX / 2);
            assert!(t.elapsed().as_secs_f64() < 0.05);
        }
    }

    #[test]
    fn snapshot_fields() {
        let s = "{\"at\":1731580000.5,\"n_cpu_moe\":42,\"classes\":{\"cpu_experts\":{\"bytes\":100,\"resident\":40,\"frac\":0.4},\
                 \"cpu_lookup\":{\"bytes\":9,\"resident\":0,\"frac\":0}},\"total\":{}}";
        assert_eq!(snapshot_class(s, "cpu_experts"), Some((100, 40)));
        assert_eq!(snapshot_class(s, "cpu_lookup"), Some((9, 0)));
        assert_eq!(snapshot_class(s, "dense"), None);
        assert_eq!(snapshot_at(s), Some(1731580000.5));
    }

    #[test]
    fn c_abi_reports_missing_ranking() {
        let mut buf = vec![0 as libc::c_char; 256];
        let path = std::ffi::CString::new("/nonexistent/hot.tsv").unwrap();
        let n = unsafe { ae_cachectl_ram_cache(std::ptr::null(), 0, path.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        assert_eq!(n, 0);
        let s = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        assert!(s.contains("cannot read ranking"), "{s}");
    }
}
