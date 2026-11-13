//! Device-side tagged ring for the N=2 tensor-split allreduce (li57: the cards exchange partial sums with no
//! host waits). Ports the scheme of Strata's `s27_ring3.cuh` (MIT) and llama.cpp CUDA `allreduce.cu`'s per-call
//! arrival token (MIT): every 64-bit word a card writes is `fp32 payload | tag << 32`, stored in one go, so the
//! reader needs no fence or separate flag: it spins on each word until the tag is the current call's. Tags only
//! grow (no resets, so no host-timeline reset race like the step-2a relay's), slot = tag % n_slot.
//!
//! Slot reuse is safe for n_slot >= 2 with in-order queues: card A's put for call c runs after A's take of c-1,
//! which needed B's put of c-1, which ran after B's take of c-2 finished reading A's slot (c-2) % n = c % n.
//! We keep 4 for margin.
//!
//! This module is the host-side bookkeeping only (layout, tag/slot sequence, the size policy, the error-bit
//! fallback, counters) plus the bridge allocation: a Level Zero context holding both cards whose host memory
//! both cards' kernels can reach even when the engine runs them in separate SYCL contexts. The two kernels
//! (put, take+add) are SYCL in ggml-sycl (b50link.cpp); they get the pointers and tag from `b50l_devring_next`.
use crate::ze::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Header bytes before the boxes: error words (one 128-byte line per card) and a magic.
pub const HEADER: usize = 4096;
pub const ERR_OFF: [usize; 2] = [0, 128];
pub const MAGIC_OFF: usize = 256;
pub const MAGIC: u64 = 0x6235_306c_5f64_7631; // "b50l_dv1"

pub const MODE_LEGACY: u32 = 0;
pub const MODE_TWO_KERNEL: u32 = 1;
pub const MODE_FUSED: u32 = 2;

/// One exchange as the C++ wiring sees it. `put[d]` = where card d writes its words this call, `take[d]` =
/// where card d reads the peer's (= `put[1-d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DevringCall {
    pub put: [*mut u64; 2],
    pub take: [*const u64; 2],
    pub tag: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DevringStats {
    pub ring_calls: u64,
    pub fused_calls: u64,
    pub legacy_calls: u64,
    pub ring_words: u64,
    pub err_seen: u32,
    pub disabled: u32,
    pub last_tag: u32,
}

pub struct DevRing {
    mem: *mut u8,
    bytes: usize,
    max_words: u32,
    n_slot: u32,
    fused_max: u32,
    tag: AtomicU32,
    disabled: AtomicU32,
    err_seen: AtomicU32,
    ring_calls: AtomicU64,
    fused_calls: AtomicU64,
    legacy_calls: AtomicU64,
    ring_words: AtomicU64,
}

// SAFETY: `mem` is pinned host memory owned by the caller for the ring's lifetime; all host-side access goes
// through volatile reads of the error words and the atomics above.
unsafe impl Send for DevRing {}
unsafe impl Sync for DevRing {}

/// Bytes a ring with these limits needs: header + 2 cards x n_slot x max_words words.
pub fn bytes_for(max_words: u32, n_slot: u32) -> usize {
    HEADER + 2 * n_slot as usize * max_words as usize * 8
}

impl DevRing {
    /// `mem` must be zeroed (or the ring zeroes it), at least `bytes_for(max_words, n_slot)`, and reachable
    /// by both cards' kernels.
    ///
    /// # Safety
    /// `mem` must be valid for writes of `bytes` bytes for the ring's whole lifetime.
    pub unsafe fn new(mem: *mut u8, bytes: usize, max_words: u32, n_slot: u32, fused_max: u32) -> Result<Box<DevRing>, &'static str> {
        if mem.is_null() || (mem as usize) % 128 != 0 {
            return Err("b50link devring: memory null or not 128-byte aligned");
        }
        if n_slot < 2 || max_words == 0 {
            return Err("b50link devring: need n_slot >= 2 and max_words > 0");
        }
        if bytes < bytes_for(max_words, n_slot) {
            return Err("b50link devring: memory too small");
        }
        std::ptr::write_bytes(mem, 0, bytes_for(max_words, n_slot));
        std::ptr::write_volatile(mem.add(MAGIC_OFF) as *mut u64, MAGIC);
        Ok(Box::new(DevRing {
            mem,
            bytes,
            max_words,
            n_slot,
            fused_max,
            tag: AtomicU32::new(0),
            disabled: AtomicU32::new(0),
            err_seen: AtomicU32::new(0),
            ring_calls: AtomicU64::new(0),
            fused_calls: AtomicU64::new(0),
            legacy_calls: AtomicU64::new(0),
            ring_words: AtomicU64::new(0),
        }))
    }

    fn box_ptr(&self, card: usize, slot: u32) -> *mut u64 {
        let off = HEADER + ((card * self.n_slot as usize + slot as usize) * self.max_words as usize) * 8;
        debug_assert!(off + self.max_words as usize * 8 <= self.bytes);
        // SAFETY: in bounds by construction (bytes >= bytes_for).
        unsafe { self.mem.add(off) as *mut u64 }
    }

    /// The error word card `card`'s kernels set (plain store of a nonzero value) when a wait times out.
    pub fn err_ptr(&self, card: usize) -> *mut u32 {
        // SAFETY: within the header.
        unsafe { self.mem.add(ERR_OFF[card & 1]) as *mut u32 }
    }

    fn read_err(&self) -> u32 {
        // SAFETY: header words, written by the GPUs over PCIe; volatile so each call sees the latest value.
        unsafe { std::ptr::read_volatile(self.err_ptr(0)) | std::ptr::read_volatile(self.err_ptr(1)) }
    }

    /// Plan the next exchange of `n_words` words a card. Mode LEGACY means "use the host-staged exchange":
    /// too big for the ring, disabled, or a card reported a timeout (then the ring stays off for good).
    pub fn next(&self, n_words: u32) -> DevringCall {
        let legacy = DevringCall { put: [std::ptr::null_mut(); 2], take: [std::ptr::null(); 2], tag: 0, mode: MODE_LEGACY };
        if self.disabled.load(Ordering::Relaxed) != 0 {
            self.legacy_calls.fetch_add(1, Ordering::Relaxed);
            return legacy;
        }
        let e = self.read_err();
        if e != 0 {
            self.err_seen.store(e, Ordering::Relaxed);
            self.disabled.store(1, Ordering::Relaxed);
            eprintln!("b50link devring: a card reported a wait timeout (err=0x{e:x}) after tag {}; using the legacy exchange from now on",
                      self.tag.load(Ordering::Relaxed));
            self.legacy_calls.fetch_add(1, Ordering::Relaxed);
            return legacy;
        }
        if n_words == 0 || n_words > self.max_words {
            self.legacy_calls.fetch_add(1, Ordering::Relaxed);
            return legacy;
        }
        // tag 0 is what zeroed memory holds: never issue it (skip it on wrap, every 2^32 calls)
        let mut t = self.tag.load(Ordering::Relaxed).wrapping_add(1);
        if t == 0 {
            t = 1;
        }
        self.tag.store(t, Ordering::Relaxed);
        let slot = t % self.n_slot;
        let p0 = self.box_ptr(0, slot);
        let p1 = self.box_ptr(1, slot);
        let mode = if n_words <= self.fused_max { MODE_FUSED } else { MODE_TWO_KERNEL };
        self.ring_calls.fetch_add(1, Ordering::Relaxed);
        if mode == MODE_FUSED {
            self.fused_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.ring_words.fetch_add(n_words as u64, Ordering::Relaxed);
        DevringCall { put: [p0, p1], take: [p1, p0], tag: t, mode }
    }

    pub fn disable(&self) {
        self.disabled.store(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> DevringStats {
        DevringStats {
            ring_calls: self.ring_calls.load(Ordering::Relaxed),
            fused_calls: self.fused_calls.load(Ordering::Relaxed),
            legacy_calls: self.legacy_calls.load(Ordering::Relaxed),
            ring_words: self.ring_words.load(Ordering::Relaxed),
            err_seen: self.err_seen.load(Ordering::Relaxed) | self.read_err(),
            disabled: self.disabled.load(Ordering::Relaxed),
            last_tag: self.tag.load(Ordering::Relaxed),
        }
    }
}

// ---- C ABI ---------------------------------------------------------------------------------------------------

/// Create the ring over caller-provided memory (see `b50l_devring_bytes`). Null on bad arguments.
///
/// # Safety
/// `mem` valid for `bytes` bytes, reachable by both cards, for the ring's lifetime.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_new(mem: *mut c_void, bytes: usize, max_words: u32, n_slot: u32, fused_max: u32) -> *mut DevRing {
    match DevRing::new(mem as *mut u8, bytes, max_words, n_slot, fused_max) {
        Ok(r) => Box::into_raw(r),
        Err(e) => {
            eprintln!("{e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn b50l_devring_bytes(max_words: u32, n_slot: u32) -> usize {
    bytes_for(max_words, n_slot)
}

/// # Safety
/// `r` from `b50l_devring_new`, `out` writable.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_next(r: *const DevRing, n_words: u32, out: *mut DevringCall) -> u32 {
    if r.is_null() || out.is_null() {
        return MODE_LEGACY;
    }
    let c = (*r).next(n_words);
    *out = c;
    c.mode
}

/// # Safety
/// `r` from `b50l_devring_new`.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_err_word(r: *const DevRing, card: u32) -> *mut u32 {
    if r.is_null() { std::ptr::null_mut() } else { (*r).err_ptr(card as usize) }
}

/// # Safety
/// `r` from `b50l_devring_new`.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_disable(r: *const DevRing) {
    if !r.is_null() {
        (*r).disable();
    }
}

/// # Safety
/// `r` from `b50l_devring_new`, `out` writable.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_stats(r: *const DevRing, out: *mut DevringStats) {
    if !r.is_null() && !out.is_null() {
        *out = (*r).stats();
    }
}

/// Print one summary line to stderr (server log) and free the ring (not the memory).
///
/// # Safety
/// `r` from `b50l_devring_new`, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_free(r: *mut DevRing) {
    if r.is_null() {
        return;
    }
    let s = (*r).stats();
    eprintln!("b50link devring report: ring_calls={} fused={} legacy_calls={} words={} err=0x{:x} disabled={} last_tag={}",
              s.ring_calls, s.fused_calls, s.legacy_calls, s.ring_words, s.err_seen, s.disabled, s.last_tag);
    drop(Box::from_raw(r));
}

// ---- bridge allocation: host memory both cards reach although the engine keeps separate SYCL contexts ------

#[repr(C)]
struct ze_context_desc_t {
    stype: u32,
    pnext: *const c_void,
    flags: u32,
}
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;

type ContextCreateEx = unsafe extern "C" fn(Handle, *const ze_context_desc_t, u32, *mut Handle, *mut Handle) -> ze_result_t;
type ContextDestroy = unsafe extern "C" fn(Handle) -> ze_result_t;

fn bridge_syms() -> Result<(ContextCreateEx, ContextDestroy, crate::zeapi::Ze), &'static str> {
    let ze = crate::zeapi::real()?;
    let h = crate::zeapi::loader_handle()?;
    let cc = crate::zeapi::sym_raw(h, c"zeContextCreateEx")?;
    let cd = crate::zeapi::sym_raw(h, c"zeContextDestroy")?;
    // SAFETY: the loader's documented signatures.
    Ok(unsafe { (std::mem::transmute::<*mut c_void, ContextCreateEx>(cc), std::mem::transmute::<*mut c_void, ContextDestroy>(cd), ze) })
}

/// Create a Level Zero context over both devices and `bytes` of host memory in it (128-byte aligned,
/// zeroed). `flags` = ze_host_mem_alloc_flags (2 = BIAS_UNCACHED, 4 = BIAS_WRITE_COMBINED: the probe decides
/// which one makes a card's stores visible to the other card while the writing kernel still runs).
/// Returns the pointer and the context through `ctx_out`; null on failure.
///
/// # Safety
/// Handles must be live Level Zero driver/device handles; `ctx_out` writable.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_alloc_bridge(driver: Handle, dev0: Handle, dev1: Handle, bytes: usize, flags: u32,
                                                   ctx_out: *mut Handle) -> *mut c_void {
    let (create, destroy, ze) = match bridge_syms() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return std::ptr::null_mut();
        }
    };
    let desc = ze_context_desc_t { stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC, pnext: std::ptr::null(), flags: 0 };
    let mut devs = [dev0, dev1];
    let mut ctx: Handle = std::ptr::null_mut();
    let r = create(driver, &desc, 2, devs.as_mut_ptr(), &mut ctx);
    if r != ZE_RESULT_SUCCESS || ctx.is_null() {
        eprintln!("b50link devring: zeContextCreateEx rc=0x{r:x}");
        return std::ptr::null_mut();
    }
    let hd = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags };
    let mut p: *mut c_void = std::ptr::null_mut();
    let r = (ze.mem_alloc_host)(ctx, &hd, bytes, 4096, &mut p);
    if r != ZE_RESULT_SUCCESS || p.is_null() {
        eprintln!("b50link devring: zeMemAllocHost({bytes}, flags 0x{flags:x}) rc=0x{r:x}");
        destroy(ctx);
        return std::ptr::null_mut();
    }
    std::ptr::write_bytes(p as *mut u8, 0, bytes);
    *ctx_out = ctx;
    p
}

/// # Safety
/// The pair returned by `b50l_devring_alloc_bridge`, with no kernel still using the memory.
#[no_mangle]
pub unsafe extern "C" fn b50l_devring_free_bridge(ctx: Handle, mem: *mut c_void) {
    if let Ok((_, destroy, ze)) = bridge_syms() {
        if !mem.is_null() {
            (ze.mem_free)(ctx, mem);
        }
        if !ctx.is_null() {
            destroy(ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(Vec<u64>);
    impl Mem {
        fn new(bytes: usize) -> Mem { Mem(vec![0u64; bytes / 8 + 16]) }
        fn ptr(&mut self) -> *mut u8 {
            let p = self.0.as_mut_ptr() as usize;
            ((p + 127) & !127) as *mut u8
        }
    }

    fn ring(max_words: u32, n_slot: u32, fused_max: u32) -> (Mem, Box<DevRing>) {
        let b = bytes_for(max_words, n_slot);
        let mut m = Mem::new(b + 128);
        let r = unsafe { DevRing::new(m.ptr(), b, max_words, n_slot, fused_max) }.unwrap();
        (m, r)
    }

    #[test]
    fn tags_grow_and_slots_rotate() {
        let (_m, r) = ring(1024, 4, 256);
        let mut seen = vec![];
        for i in 1..=9u32 {
            let c = r.next(512);
            assert_eq!(c.tag, i);
            assert_eq!(c.mode, MODE_TWO_KERNEL);
            assert_eq!(c.take[0] as *mut u64, c.put[1]);
            assert_eq!(c.take[1] as *mut u64, c.put[0]);
            assert_ne!(c.put[0], c.put[1]);
            seen.push(c.put[0] as usize);
        }
        // slot = tag % 4: calls 1 and 5 and 9 share a slot, 1..4 are distinct
        assert_eq!(seen[0], seen[4]);
        assert_eq!(seen[0], seen[8]);
        let mut d = seen[0..4].to_vec();
        d.sort();
        d.dedup();
        assert_eq!(d.len(), 4);
    }

    #[test]
    fn boxes_disjoint_and_in_bounds() {
        let (mut m, r) = ring(100, 3, 0);
        let base = m.ptr() as usize;
        let end = base + bytes_for(100, 3);
        let mut ranges = vec![];
        for card in 0..2 {
            for s in 0..3 {
                let p = r.box_ptr(card, s) as usize;
                assert!(p >= base + HEADER && p + 800 <= end);
                ranges.push(p);
            }
        }
        ranges.sort();
        for w in ranges.windows(2) {
            assert!(w[1] - w[0] >= 800);
        }
    }

    #[test]
    fn fused_policy_and_oversize() {
        let (_m, r) = ring(1000, 4, 300);
        assert_eq!(r.next(300).mode, MODE_FUSED);
        assert_eq!(r.next(301).mode, MODE_TWO_KERNEL);
        assert_eq!(r.next(1001).mode, MODE_LEGACY);
        assert_eq!(r.next(0).mode, MODE_LEGACY);
        let s = r.stats();
        assert_eq!((s.ring_calls, s.fused_calls, s.legacy_calls, s.ring_words), (2, 1, 2, 601));
        // a legacy call does not consume a tag (both cards must see the same tag sequence)
        assert_eq!(r.next(10).tag, 3);
    }

    #[test]
    fn error_word_disables_for_good() {
        let (_m, r) = ring(64, 4, 0);
        assert_eq!(r.next(8).mode, MODE_TWO_KERNEL);
        unsafe { std::ptr::write_volatile(r.err_ptr(1), 1) };
        assert_eq!(r.next(8).mode, MODE_LEGACY);
        unsafe { std::ptr::write_volatile(r.err_ptr(1), 0) };
        assert_eq!(r.next(8).mode, MODE_LEGACY);
        let s = r.stats();
        assert_eq!((s.disabled, s.err_seen), (1, 1));
    }

    #[test]
    fn tag_wrap_skips_zero() {
        let (_m, r) = ring(64, 4, 0);
        r.tag.store(u32::MAX - 1, Ordering::Relaxed);
        assert_eq!(r.next(8).tag, u32::MAX);
        assert_eq!(r.next(8).tag, 1);
    }

    #[test]
    fn rejects_bad_memory() {
        let mut m = Mem::new(bytes_for(64, 4) + 256);
        let p = unsafe { m.ptr().add(8) };
        assert!(unsafe { DevRing::new(p, bytes_for(64, 4), 64, 4, 0) }.is_err());
        assert!(unsafe { DevRing::new(m.ptr(), bytes_for(64, 4) - 8, 64, 4, 0) }.is_err());
        assert!(unsafe { DevRing::new(m.ptr(), bytes_for(64, 4), 64, 1, 0) }.is_err());
    }

    #[test]
    fn new_zeroes_and_stamps_magic() {
        let b = bytes_for(16, 2);
        let mut m = Mem::new(b + 128);
        let p = m.ptr();
        unsafe { std::ptr::write_bytes(p, 0xab, b) };
        let _r = unsafe { DevRing::new(p, b, 16, 2, 0) }.unwrap();
        unsafe {
            assert_eq!(std::ptr::read(p.add(MAGIC_OFF) as *const u64), MAGIC);
            assert_eq!(std::ptr::read(p.add(HEADER) as *const u64), 0);
            assert_eq!(std::ptr::read(p.add(b - 8) as *const u64), 0);
        }
    }
}
