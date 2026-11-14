//! Page-cache control for mmap'd GGUF weights (autoengine, MIT; INTEGRATION-PLAN.md S0.1, S0.3, S0.4).
//!
//! * `gguf`: the tensor table (byte ranges per tensor, per shard).
//! * [`classify`]: tensor class from the placement (`--n-cpu-moe N`): dense (uploaded to a GPU), GPU experts,
//!   CPU experts (read through the mmap on every decode token), CPU repacked experts (CPU experts that ggml-cpu
//!   repacks into anonymous memory at load, so their file pages are never read again), CPU lookups (token /
//!   per-layer embedding tables, sparse get_rows on the host).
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
    CpuRepacked,
}

impl Class {
    pub const ALL: [Class; 5] = [Class::Dense, Class::GpuExperts, Class::CpuExperts, Class::CpuLookup, Class::CpuRepacked];
    pub fn name(self) -> &'static str {
        match self {
            Class::Dense => "dense",
            Class::GpuExperts => "gpu_experts",
            Class::CpuExperts => "cpu_experts",
            Class::CpuLookup => "cpu_lookup",
            Class::CpuRepacked => "cpu_repacked",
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

// ggml type ids (ggml.h)
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_MXFP4: u32 = 39;

/// Whether ggml-cpu repacks this host tensor into its CPU_REPACK buffer (a copy in anonymous memory) on an AVX2 host
/// without AVX-512: mirrors `ggml_repack_get_optimal_repack_type` (ggml-cpu/repack.cpp) for x86, where Q4_0, Q4_K,
/// IQ4_NL and MXFP4 repack when `ne[1] % 8 == 0` (Q2_K also repacks with AVX-512, which this host lacks; the other
/// types repack on ARM/RISC-V only).
/// `shape` is GGUF order (`shape[1]` = `ne[1]`).
pub fn repacked_on_avx2(ggml_type: u32, shape: &[u64]) -> bool {
    matches!(ggml_type, GGML_TYPE_Q4_0 | GGML_TYPE_Q4_K | GGML_TYPE_IQ4_NL | GGML_TYPE_MXFP4)
        && shape.get(1).is_some_and(|n| n % 8 == 0)
}

/// Repack is in effect for CPU experts: the host has AVX2, and the launch has no `--no-repack`.
pub fn host_repacks() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// [`classify`] plus the repack split: a CPU expert that ggml-cpu repacks is [`Class::CpuRepacked`] when `repack`.
pub fn classify_tensor(t: &gguf::Tensor, n_cpu_moe: u32, repack: bool) -> Class {
    match classify(&t.name, n_cpu_moe) {
        Class::CpuExperts if repack && repacked_on_avx2(t.ggml_type, &t.shape) => Class::CpuRepacked,
        c => c,
    }
}

/// A byte range of one shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub shard: usize,
    pub off: u64,
    pub len: u64,
}

/// Byte ranges per class (`repack`: split off [`Class::CpuRepacked`], see [`classify_tensor`]).
pub fn class_ranges(g: &gguf::Gguf, n_cpu_moe: u32, repack: bool) -> BTreeMap<Class, Vec<Range>> {
    let mut m: BTreeMap<Class, Vec<Range>> = BTreeMap::new();
    for t in &g.tensors {
        m.entry(classify_tensor(t, n_cpu_moe, repack)).or_default().push(Range { shard: t.shard, off: t.offset, len: t.nbytes });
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
    fn repack_predicate_mirrors_avx2() {
        assert!(repacked_on_avx2(GGML_TYPE_IQ4_NL, &[2048, 512, 512]));
        assert!(!repacked_on_avx2(GGML_TYPE_IQ4_NL, &[2048, 516, 512])); // ne[1] % 8 != 0
        assert!(repacked_on_avx2(GGML_TYPE_Q4_0, &[4096, 4096]));
        assert!(repacked_on_avx2(GGML_TYPE_Q4_K, &[4096, 1024, 8]));
        assert!(repacked_on_avx2(GGML_TYPE_MXFP4, &[4096, 1024, 8]));
        assert!(!repacked_on_avx2(18, &[4096, 1024, 512])); // IQ3_XXS stays in the mapping
        assert!(!repacked_on_avx2(10, &[4096, 1024, 512])); // Q2_K: AVX-512 only
        assert!(!repacked_on_avx2(8, &[4096, 1024, 512])); // Q8_0: ARM only
        let t = |name: &str, ty: u32| gguf::Tensor { name: name.into(), shape: vec![2048, 512, 512], ggml_type: ty, shard: 0, offset: 0, nbytes: 1 };
        assert_eq!(classify_tensor(&t("blk.3.ffn_down_exps.weight", GGML_TYPE_IQ4_NL), 42, true), Class::CpuRepacked);
        assert_eq!(classify_tensor(&t("blk.3.ffn_down_exps.weight", GGML_TYPE_IQ4_NL), 42, false), Class::CpuExperts);
        assert_eq!(classify_tensor(&t("blk.3.ffn_up_exps.weight", 18), 42, true), Class::CpuExperts);
        assert_eq!(classify_tensor(&t("blk.45.ffn_down_exps.weight", GGML_TYPE_IQ4_NL), 42, true), Class::GpuExperts);
        assert_eq!(Class::parse("cpu_repacked"), Some(Class::CpuRepacked));
    }

    /// The real Flash-Next IQ3_XXS header (header read only; skipped when the file is not on this host).
    #[test]
    fn flashnext_header_repacked_class() {
        let p = std::path::Path::new("/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        if !p.exists() {
            eprintln!("skip: {p:?} not present");
            return;
        }
        let g = gguf::read(p).unwrap();
        let on = class_ranges(&g, 42, true);
        let off = class_ranges(&g, 42, false);
        let sum = |m: &BTreeMap<Class, Vec<Range>>, c: Class| m.get(&c).map(|v| v.iter().map(|r| r.len).sum::<u64>()).unwrap_or(0);
        let n_rep = on.get(&Class::CpuRepacked).map(Vec::len).unwrap_or(0);
        let rep = sum(&on, Class::CpuRepacked);
        eprintln!("flash-next ncm 42: {n_rep} repacked tensors, {:.2} GiB; cpu_experts {:.2} GiB", rep as f64 / (1u64 << 30) as f64,
                  sum(&on, Class::CpuExperts) as f64 / (1u64 << 30) as f64);
        // the split only moves bytes between cpu_experts and cpu_repacked
        assert_eq!(sum(&on, Class::CpuExperts) + rep, sum(&off, Class::CpuExperts));
        assert!(!off.contains_key(&Class::CpuRepacked));
        for c in [Class::Dense, Class::GpuExperts, Class::CpuLookup] {
            assert_eq!(sum(&on, c), sum(&off, c));
        }
        // every repacked tensor is an IQ4_NL (or other AVX2-repack type) expert below layer 42
        for t in &g.tensors {
            if classify_tensor(t, 42, true) == Class::CpuRepacked {
                assert!(expert_layer(&t.name).unwrap() < 42 && repacked_on_avx2(t.ggml_type, &t.shape), "{}", t.name);
            }
        }
        // 13 IQ4_NL ffn_down_exps below layer 42, 5.71 GiB (council r2 item 2; 18 IQ4_NL down layers in total)
        assert_eq!(n_rep, 13);
        assert!((5.6..5.8).contains(&(rep as f64 / (1u64 << 30) as f64)), "{rep}");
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
