//! Page-cache control for mmap'd GGUF weights (autoengine, MIT; INTEGRATION-PLAN.md S0.1, S0.3, S0.4).
//!
//! * `gguf`: the tensor table (byte ranges per tensor, per shard).
//! * [`classify`]: tensor class from the placement ([`CpuLayers`]: `--n-cpu-moe N` or an explicit CPU-expert layer
//!   set, `--cpu-expert-layers`): dense (uploaded to a GPU), GPU experts,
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

use std::collections::{BTreeMap, BTreeSet, HashSet};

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

/// The layers whose routed experts stay in host memory. `--n-cpu-moe N` keeps layers 0..N-1 there; an explicit set
/// is what an `-ot "blk\.(<set>)\.ffn_..._exps=CPU"` launch keeps (council r5 item 6: the small expert layers of GPU0's
/// range follow their layer onto GPU0, so prewarm, residency, drop and hygiene must count them as GPU experts).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CpuLayers(BTreeSet<u32>);

impl CpuLayers {
    /// `--n-cpu-moe n`
    pub fn first(n: u32) -> CpuLayers {
        CpuLayers((0..n).collect())
    }
    /// `"0,2,4-8"`: comma-separated layers and inclusive ranges; empty = no CPU experts.
    pub fn parse(s: &str) -> Result<CpuLayers, String> {
        let mut set = BTreeSet::new();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let num = |x: &str| x.trim().parse::<u32>().map_err(|_| format!("bad layer {x:?} in {s:?}"));
            match part.split_once('-') {
                Some((a, b)) => {
                    let (a, b) = (num(a)?, num(b)?);
                    if a > b {
                        return Err(format!("bad range {part:?} in {s:?}"));
                    }
                    set.extend(a..=b);
                }
                None => {
                    set.insert(num(part)?);
                }
            }
        }
        Ok(CpuLayers(set))
    }
    pub fn contains(&self, layer: u32) -> bool {
        self.0.contains(&layer)
    }
    pub fn layers(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().copied()
    }
    /// The same layers in `parse` form, runs written as ranges (`"0,2,4-8"`).
    pub fn spec(&self) -> String {
        let v: Vec<u32> = self.layers().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < v.len() {
            let mut j = i;
            while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
                j += 1;
            }
            out.push(if j > i { format!("{}-{}", v[i], v[j]) } else { v[i].to_string() });
            i = j + 1;
        }
        out.join(",")
    }
}

/// Class of a tensor for a placement (routed experts of the `cpu` layers stay in host memory; every other weight is
/// uploaded to a GPU with `-ngl 99`, except the embedding lookup tables, which stay on the host).
pub fn classify(name: &str, cpu: &CpuLayers) -> Class {
    if let Some(l) = expert_layer(name) {
        return if cpu.contains(l) { Class::CpuExperts } else { Class::GpuExperts };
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
pub fn class_ranges(g: &gguf::Gguf, cpu: &CpuLayers) -> BTreeMap<Class, Vec<Range>> {
    let mut m: BTreeMap<Class, Vec<Range>> = BTreeMap::new();
    for t in &g.tensors {
        m.entry(classify(&t.name, cpu)).or_default().push(Range { shard: t.shard, off: t.offset, len: t.nbytes });
    }
    m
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
        let c42 = CpuLayers::first(42);
        assert_eq!(classify("blk.41.ffn_down_exps.weight", &c42), Class::CpuExperts);
        assert_eq!(classify("blk.42.ffn_down_exps.weight", &c42), Class::GpuExperts);
        assert_eq!(classify("per_layer_token_embd.weight", &c42), Class::CpuLookup);
        assert_eq!(classify("blk.0.attn_qkv.weight", &c42), Class::Dense);
        assert_eq!(classify("blk.0.ffn_up_exps.weight", &CpuLayers::first(0)), Class::GpuExperts);
        let set = CpuLayers::parse("0,2,4-8").unwrap();
        assert_eq!(classify("blk.3.ffn_up_exps.weight", &set), Class::GpuExperts);
        assert_eq!(classify("blk.6.ffn_gate_up_exps.weight", &set), Class::CpuExperts);
        assert_eq!(Class::parse("cpu_experts"), Some(Class::CpuExperts));
    }

    #[test]
    fn cpu_layer_specs() {
        let s = CpuLayers::parse(" 26-41, 0,2,4,8,12,15,17,18,20-24 ").unwrap();
        assert_eq!(s.spec(), "0,2,4,8,12,15,17-18,20-24,26-41");
        assert_eq!(CpuLayers::parse(&s.spec()).unwrap(), s);
        assert_eq!(CpuLayers::first(42).spec(), "0-41");
        assert_eq!(CpuLayers::parse("").unwrap(), CpuLayers::first(0));
        assert!(CpuLayers::parse("5-3").is_err());
        assert!(CpuLayers::parse("a").is_err());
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

/// Golden on the real Flash-Next IQ3_XXS header (read-only; skipped when the file is absent). Council r5 item 6: the
/// 13 smallest expert layers of GPU0's range 0-25 follow their layer onto GPU0, which moves 8.39 GiB out of
/// `cpu_experts` into `gpu_experts` compared with `--n-cpu-moe 42`.
#[cfg(test)]
mod golden {
    use super::*;

    const FN: &str = "/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/\
                      Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    const GPU0_SET: [u32; 13] = [1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 16, 19, 25];

    fn bytes(m: &BTreeMap<Class, Vec<Range>>, c: Class) -> u64 {
        m.get(&c).map(|v| v.iter().map(|r| r.len).sum()).unwrap_or(0)
    }

    #[test]
    fn flashnext_gpu0_small_expert_layers() {
        let Ok(g) = gguf::read(std::path::Path::new(FN)) else {
            eprintln!("skipped: {FN} not readable");
            return;
        };
        let base = class_ranges(&g, &CpuLayers::first(42));
        let set = CpuLayers::parse(
            &(0..42).filter(|l| !GPU0_SET.contains(l)).map(|l| l.to_string()).collect::<Vec<_>>().join(",")).unwrap();
        assert_eq!(set.spec(), "0,2,4,8,12,15,17-18,20-24,26-41");
        let cell = class_ranges(&g, &set);
        let moved = bytes(&cell, Class::GpuExperts) - bytes(&base, Class::GpuExperts);
        assert_eq!(bytes(&base, Class::CpuExperts) - bytes(&cell, Class::CpuExperts), moved);
        // exactly the experts of the 13 layers moved, nothing else changed class
        let layer_bytes: u64 = g.tensors.iter()
            .filter(|t| expert_layer(&t.name).is_some_and(|l| GPU0_SET.contains(&l))).map(|t| t.nbytes).sum();
        assert_eq!(moved, layer_bytes);
        assert_eq!(bytes(&cell, Class::Dense), bytes(&base, Class::Dense));
        assert_eq!(bytes(&cell, Class::CpuLookup), bytes(&base, Class::CpuLookup));
        let gib = moved as f64 / (1u64 << 30) as f64;
        assert!((gib - 8.386).abs() < 0.001, "{gib} GiB");
        let share = moved as f64 / bytes(&base, Class::CpuExperts) as f64;
        assert!((share - 0.2461).abs() < 0.0005, "{share}");
        // the 13 are the smallest expert layers of 0-25 (no larger layer of the range is taken over a smaller one)
        let per_layer = |l: u32| -> u64 { g.tensors.iter().filter(|t| expert_layer(&t.name) == Some(l)).map(|t| t.nbytes).sum() };
        let max_in = GPU0_SET.iter().map(|&l| per_layer(l)).max().unwrap();
        let min_out = (0..26).filter(|l| !GPU0_SET.contains(l)).map(per_layer).min().unwrap();
        assert!(max_in < min_out, "{max_in} >= {min_out}");
    }
}
