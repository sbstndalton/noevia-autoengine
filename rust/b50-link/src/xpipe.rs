//! council r1 item 5: the pipelined large-message exchange of the 27B tensor-split allreduce (separate SYCL contexts,
//! the legacy path `ggml_sycl_comm_exchange`). Switch GGML_SYCL_XCHG_CHUNKS=N (unset or 0 = off, today's path).
//!
//! Today a prefill allreduce (ubatch 1024: 10.5 MB of BF16 per card) runs its stages one after the other: both D2H
//! copies, a host wait, two serial host memcpys (each card's staging lives in its own context), both H2D copies. The
//! op profile puts it at 5.45 ms per call, 28 % of a prefill ubatch.
//!
//! Chunked mode, per message of at least GGML_SYCL_XCHG_MIN_BYTES (default 1 MiB; decode messages keep today's path):
//!   1. card i: all D2H chunks out_i[c] <- src_i[c] on its main queue (back to back, no host wait in between);
//!   2. per chunk c: host-wait D2H chunk c of both cards (the host waits stay: Level Zero event-leak note in
//!      ggml-sycl.cpp), copy in_0[c] <- out_1[c] and in_1[c] <- out_0[c] (the second direction on a helper thread),
//!      then card i: H2D dst_i[c] <- in_i[c] on its SECOND in-order queue.
//!
//! So D2H of chunk c+1, the host copies of chunk c and H2D of chunk c-1 run at the same time. The bytes are the same
//! bytes as today, so the output is bit-identical.
//!
//! Ordering (the C++ side's part of the contract): the caller's add kernels depend on the last H2D event of each
//! card (copy queues are in-order, so on all of its chunks). That also guards the staging reuse: the next exchange's
//! D2H runs on the main queue after those adds, so once the host has waited for it, the previous H2D reads of in_*
//! are done and the host may overwrite in_*. A run that fails part way returns an error; the caller then drains both
//! copy queues and does this exchange on today's path, and chunked mode stays off from then on.
//!
//! Only plain memcpy runs on the helper thread; every SYCL call stays on the compute thread (the callbacks).
#![allow(clippy::missing_safety_doc)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Chunk boundaries are multiples of this (the last chunk takes the remainder).
pub const ALIGN: usize = 4096;
pub const MAX_CHUNKS: u32 = 64;
const MIN_BYTES: usize = 1 << 20;
/// The helper spins this long for the next chunk before it parks (the chunks of one exchange come ~0.1-1 ms apart).
const HELPER_SPIN: Duration = Duration::from_micros(300);
/// A helper copy (a few MB of memcpy) not done after this fails the exchange (a stuck helper must not hang the engine).
const HELPER_DEADLINE: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub chunks: u32,
    pub min_bytes: usize,
    pub threads: u32, // 1 = both host copies on the compute thread, 2 = the second one on the helper
    pub fault_at: u64, // test hook: the N-th chunked exchange (1-based) fails after its first H2D chunk is enqueued
    pub fail_init: bool, // test hook: construction fails (the caller must stay on today's path)
}

impl Config {
    /// None = off. GGML_SYCL_XCHG_CHUNKS=N (1..=64), GGML_SYCL_XCHG_MIN_BYTES, GGML_SYCL_XCHG_COPY_THREADS (1|2,
    /// default 2), test hooks GGML_SYCL_XCHG_FAULT_AT=N and GGML_SYCL_XCHG_FAIL_INIT=1. (Check mode
    /// GGML_SYCL_XCHG_VERIFY=1 is read by the C++ side: it reads both cards back after each exchange, see `verify`.)
    pub fn from_env() -> Option<Config> {
        let get = |k: &str| std::env::var(k).ok();
        Self::parse(&get)
    }

    fn parse(get: &dyn Fn(&str) -> Option<String>) -> Option<Config> {
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u64>().ok());
        let chunks = num("GGML_SYCL_XCHG_CHUNKS").unwrap_or(0);
        if chunks == 0 {
            return None;
        }
        Some(Config {
            chunks: chunks.min(MAX_CHUNKS as u64) as u32,
            min_bytes: num("GGML_SYCL_XCHG_MIN_BYTES").map(|v| v as usize).unwrap_or(MIN_BYTES),
            threads: if num("GGML_SYCL_XCHG_COPY_THREADS") == Some(1) { 1 } else { 2 },
            fault_at: num("GGML_SYCL_XCHG_FAULT_AT").unwrap_or(0),
            fail_init: num("GGML_SYCL_XCHG_FAIL_INIT") == Some(1),
        })
    }
}

/// The byte ranges (offset, length) of a message: they cover [0, nbytes) exactly, in order, none empty, every
/// boundary a multiple of ALIGN. Fewer than `chunks` ranges when the message is small.
pub fn plan(nbytes: usize, chunks: u32) -> Vec<(usize, usize)> {
    if nbytes == 0 {
        return Vec::new();
    }
    let k = chunks.clamp(1, MAX_CHUNKS) as usize;
    let per = nbytes.div_ceil(k).div_ceil(ALIGN) * ALIGN;
    (0..nbytes).step_by(per).map(|off| (off, per.min(nbytes - off))).collect()
}

/// The engine side of one exchange (C++: ggml-sycl b50link.cpp; tests: simulated queues). Card i's D2H copies
/// src_i -> out_i, its H2D copies in_i -> dst_i; offsets are into all four buffers alike. false = a SYCL error.
pub trait Ops {
    /// enqueue on card's main queue: out_card[off..off+len] <- src_card[off..off+len]
    fn d2h(&mut self, card: usize, chunk: usize, off: usize, len: usize) -> bool;
    /// host-wait for that D2H chunk
    fn wait_d2h(&mut self, card: usize, chunk: usize) -> bool;
    /// enqueue on card's second (copy) queue: dst_card[off..off+len] <- in_card[off..off+len]
    fn h2d(&mut self, card: usize, chunk: usize, off: usize, len: usize) -> bool;
}

/// The pinned host staging (each card's buffers are in its own context; all at least `nbytes` long).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Bufs {
    pub out: [*mut u8; 2], // D2H destination of card i
    pub inp: [*mut u8; 2], // H2D source of card i
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunErr {
    /// something was enqueued: the caller drains both copy queues, then does this exchange on today's path
    Partial,
}

#[derive(Default)]
pub struct Stats {
    pub runs: AtomicU64,
    pub chunks: AtomicU64,
    pub bytes: AtomicU64,
    pub skipped: AtomicU64, // below min_bytes or disabled: today's path
    pub fails: AtomicU64,
    pub verified: AtomicU64,  // check mode GGML_SYCL_XCHG_VERIFY=1: exchanges compared byte for byte
    pub bad: AtomicU64,       // ... of which differed
    pub wait_ns: AtomicU64, // host waits for D2H chunks
    pub copy_ns: AtomicU64, // host copies (compute thread side, includes waiting for the helper)
    pub total_ns: AtomicU64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XpipeStatsC {
    pub runs: u64,
    pub chunks: u64,
    pub bytes: u64,
    pub skipped: u64,
    pub fails: u64,
    pub verified: u64,
    pub bad: u64,
    pub wait_us: u64,
    pub copy_us: u64,
    pub total_us: u64,
}

// ---- helper thread: one memcpy at a time ------------------------------------------------------------------------

struct HelperShared {
    seq: AtomicU64,  // job number posted by the compute thread
    done: AtomicU64, // job number the helper finished
    job: [AtomicUsize; 3], // dst, src, len of job `seq`
    stop: AtomicBool,
    parked: Mutex<bool>,
    cv: Condvar,
}

struct Helper {
    sh: Arc<HelperShared>,
    th: Option<std::thread::JoinHandle<()>>,
}

impl Helper {
    fn spawn() -> Option<Helper> {
        let sh = Arc::new(HelperShared {
            seq: AtomicU64::new(0),
            done: AtomicU64::new(0),
            job: [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)],
            stop: AtomicBool::new(false),
            parked: Mutex::new(false),
            cv: Condvar::new(),
        });
        let s2 = sh.clone();
        let th = std::thread::Builder::new().name("b50l-xpipe".into()).spawn(move || helper_loop(s2)).ok()?;
        Some(Helper { sh, th: Some(th) })
    }

    /// Start copying len bytes src -> dst on the helper. The caller must `join` before touching either buffer.
    fn start(&self, dst: *mut u8, src: *const u8, len: usize) {
        let s = &self.sh;
        s.job[0].store(dst as usize, Relaxed);
        s.job[1].store(src as usize, Relaxed);
        s.job[2].store(len, Relaxed);
        s.seq.fetch_add(1, Release);
        let parked = s.parked.lock().unwrap();
        if *parked {
            s.cv.notify_one();
        }
    }

    /// false: not done within `deadline` (the caller fails the exchange; the fallback rewrites the same bytes)
    fn join(&self, deadline: Duration) -> bool {
        let want = self.sh.seq.load(Relaxed);
        let mut spins = 0u32;
        let t0 = Instant::now();
        while self.sh.done.load(Acquire) != want {
            spins += 1;
            if spins < 4000 {
                std::hint::spin_loop();
            } else if t0.elapsed() >= deadline {
                return false;
            } else {
                std::thread::yield_now();
            }
        }
        true
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        {
            let _p = self.sh.parked.lock().unwrap();
            self.sh.cv.notify_one();
        }
        if let Some(h) = self.th.take() {
            let _ = h.join();
        }
    }
}

fn helper_loop(s: Arc<HelperShared>) {
    let mut seen = 0u64;
    loop {
        // spin a little for the next chunk, then park until the compute thread posts one
        let t0 = Instant::now();
        let mut cur = s.seq.load(Acquire);
        while cur == seen && t0.elapsed() < HELPER_SPIN {
            std::hint::spin_loop();
            cur = s.seq.load(Acquire);
        }
        if cur == seen {
            let mut parked = s.parked.lock().unwrap();
            *parked = true;
            loop {
                cur = s.seq.load(Acquire);
                if cur != seen || s.stop.load(Acquire) {
                    break;
                }
                parked = s.cv.wait_timeout(parked, Duration::from_millis(100)).unwrap().0;
            }
            *parked = false;
        }
        if cur == seen && s.stop.load(Acquire) {
            return;
        }
        let (dst, src, len) = (s.job[0].load(Relaxed), s.job[1].load(Relaxed), s.job[2].load(Relaxed));
        // SAFETY: the compute thread posted a valid, non-overlapping pair of host buffers of len bytes and does not
        // touch them until `done` reaches this job (Helper::join).
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        seen = cur;
        s.done.store(cur, Release);
    }
}

// ---- the pipe ----------------------------------------------------------------------------------------------------

pub struct Xpipe {
    pub cfg: Config,
    helper: Option<Helper>,
    disabled: AtomicBool,
    pub stats: Stats,
}

impl Xpipe {
    pub fn new(cfg: Config) -> Result<Box<Xpipe>, &'static str> {
        if cfg.fail_init {
            return Err("b50link xpipe: init failure forced by GGML_SYCL_XCHG_FAIL_INIT=1");
        }
        let helper = if cfg.threads >= 2 {
            Some(Helper::spawn().ok_or("b50link xpipe: helper thread spawn failed")?)
        } else {
            None
        };
        Ok(Box::new(Xpipe { cfg, helper, disabled: AtomicBool::new(false), stats: Stats::default() }))
    }

    pub fn disabled(&self) -> bool {
        self.disabled.load(Acquire)
    }

    /// One exchange. Ok(0) = not taken (nothing enqueued: the caller uses today's path), Ok(n) = n chunks
    /// enqueued (the caller's adds must depend on the last H2D of each card), Err = failed part way.
    pub fn run(&self, nbytes: usize, b: Bufs, ops: &mut dyn Ops) -> Result<usize, RunErr> {
        if nbytes < self.cfg.min_bytes.max(1) || self.disabled() {
            self.stats.skipped.fetch_add(1, Relaxed);
            return Ok(0);
        }
        let t0 = Instant::now();
        let nth = self.stats.runs.fetch_add(1, Relaxed) + 1;
        let chunks = plan(nbytes, self.cfg.chunks);
        let r = self.pipeline(&chunks, b, ops, nth == self.cfg.fault_at);
        if r.is_err() {
            self.disabled.store(true, Release);
            self.stats.fails.fetch_add(1, Relaxed);
            eprintln!("b50link xpipe ERROR: chunked exchange {nth} ({nbytes} bytes) failed part way{}: today's \
                       exchange for it and from now on",
                      if nth == self.cfg.fault_at { " (injected by GGML_SYCL_XCHG_FAULT_AT)" } else { "" });
        } else {
            self.stats.chunks.fetch_add(chunks.len() as u64, Relaxed);
            self.stats.bytes.fetch_add(nbytes as u64, Relaxed);
        }
        self.stats.total_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        r.map(|_| chunks.len())
    }

    fn pipeline(&self, chunks: &[(usize, usize)], b: Bufs, ops: &mut dyn Ops, fault: bool) -> Result<(), RunErr> {
        for (c, &(off, len)) in chunks.iter().enumerate() {
            for card in 0..2 {
                if !ops.d2h(card, c, off, len) {
                    return Err(RunErr::Partial);
                }
            }
        }
        for (c, &(off, len)) in chunks.iter().enumerate() {
            let tw = Instant::now();
            for card in 0..2 {
                if !ops.wait_d2h(card, c) {
                    return Err(RunErr::Partial);
                }
            }
            let tc = Instant::now();
            // SAFETY: the D2H writes of this range are complete (waited above); the previous H2D reads of in_* are
            // complete (module doc: the caller's adds depend on them and precede this exchange's D2H); every buffer
            // is at least nbytes long and off+len <= nbytes (plan).
            let joined = unsafe {
                match &self.helper {
                    Some(h) => {
                        h.start(b.inp[1].add(off), b.out[0].add(off), len);
                        std::ptr::copy_nonoverlapping(b.out[1].add(off), b.inp[0].add(off), len);
                        h.join(HELPER_DEADLINE)
                    }
                    None => {
                        std::ptr::copy_nonoverlapping(b.out[1].add(off), b.inp[0].add(off), len);
                        std::ptr::copy_nonoverlapping(b.out[0].add(off), b.inp[1].add(off), len);
                        true
                    }
                }
            };
            if !joined {
                return Err(RunErr::Partial);
            }
            self.stats.wait_ns.fetch_add((tc - tw).as_nanos() as u64, Relaxed);
            self.stats.copy_ns.fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
            for card in 0..2 {
                if !ops.h2d(card, c, off, len) {
                    return Err(RunErr::Partial);
                }
            }
            // test hook: fail with this chunk's uploads (and the later D2H chunks) still in flight
            if fault {
                return Err(RunErr::Partial);
            }
        }
        Ok(())
    }

    /// Check mode: `dst` and `src` are host copies of both cards' exchange destination and source, read back after
    /// the exchange completed. dst_0 must equal src_1 and dst_1 must equal src_0, byte for byte. Returns the number of
    /// differing bytes (0 = exact) and logs the first few bad exchanges.
    pub fn verify(&self, dst: [&[u8]; 2], src: [&[u8]; 2]) -> u64 {
        let mut bad = 0u64;
        let mut first = None;
        for card in 0..2 {
            for (i, (a, b)) in dst[card].iter().zip(src[1 - card]).enumerate() {
                if a != b {
                    bad += 1;
                    first.get_or_insert((card, i));
                }
            }
        }
        let n = self.stats.verified.fetch_add(1, Relaxed) + 1;
        if bad > 0 {
            let k = self.stats.bad.fetch_add(1, Relaxed) + 1;
            if k <= 5 {
                let (card, off) = first.unwrap();
                eprintln!("b50link xpipe ERROR: verify: exchange {n} ({} bytes): {bad} bytes differ, first on card {card} at \
                           byte {off}", dst[0].len());
            }
        }
        bad
    }

    pub fn stats_c(&self) -> XpipeStatsC {
        let s = &self.stats;
        XpipeStatsC {
            runs: s.runs.load(Relaxed),
            chunks: s.chunks.load(Relaxed),
            bytes: s.bytes.load(Relaxed),
            skipped: s.skipped.load(Relaxed),
            fails: s.fails.load(Relaxed),
            verified: s.verified.load(Relaxed),
            bad: s.bad.load(Relaxed),
            wait_us: s.wait_ns.load(Relaxed) / 1000,
            copy_us: s.copy_ns.load(Relaxed) / 1000,
            total_us: s.total_ns.load(Relaxed) / 1000,
        }
    }
}

// ---- C ABI ---------------------------------------------------------------------------------------------------

/// The C++ callbacks (b50link.cpp); each returns 0 on success.
#[repr(C)]
pub struct XpipeOps {
    pub ctx: *mut c_void,
    pub d2h: unsafe extern "C" fn(ctx: *mut c_void, card: u32, chunk: u32, off: usize, len: usize) -> i32,
    pub wait_d2h: unsafe extern "C" fn(ctx: *mut c_void, card: u32, chunk: u32) -> i32,
    pub h2d: unsafe extern "C" fn(ctx: *mut c_void, card: u32, chunk: u32, off: usize, len: usize) -> i32,
}

struct COps<'a>(&'a XpipeOps);

impl Ops for COps<'_> {
    fn d2h(&mut self, card: usize, chunk: usize, off: usize, len: usize) -> bool {
        // SAFETY: callbacks and ctx from the C++ caller, valid for this call.
        unsafe { (self.0.d2h)(self.0.ctx, card as u32, chunk as u32, off, len) == 0 }
    }
    fn wait_d2h(&mut self, card: usize, chunk: usize) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.wait_d2h)(self.0.ctx, card as u32, chunk as u32) == 0 }
    }
    fn h2d(&mut self, card: usize, chunk: usize, off: usize, len: usize) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.h2d)(self.0.ctx, card as u32, chunk as u32, off, len) == 0 }
    }
}

/// null = off (GGML_SYCL_XCHG_CHUNKS unset/0) or init failed (reason logged): the caller keeps today's path.
#[no_mangle]
pub extern "C" fn b50l_xpipe_new_from_env() -> *mut Xpipe {
    let Some(cfg) = Config::from_env() else { return std::ptr::null_mut() };
    match Xpipe::new(cfg) {
        Ok(p) => {
            eprintln!("b50link xpipe: active (chunked exchange: {} chunks for messages >= {} bytes, {} copy threads)",
                      cfg.chunks, cfg.min_bytes, cfg.threads);
            Box::into_raw(p)
        }
        Err(e) => {
            eprintln!("{e}: today's exchange");
            std::ptr::null_mut()
        }
    }
}

/// Returns the number of chunks enqueued (positive), 0 when not taken (nothing enqueued), or -1 when it failed part
/// way (drain both copy queues, then do this exchange on today's path; chunked mode is off from now on).
#[no_mangle]
pub unsafe extern "C" fn b50l_xpipe_run(p: *const Xpipe, nbytes: usize, bufs: *const Bufs, ops: *const XpipeOps) -> i32 {
    if p.is_null() || bufs.is_null() || ops.is_null() {
        return 0;
    }
    match (*p).run(nbytes, *bufs, &mut COps(&*ops)) {
        Ok(n) => n as i32,
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xpipe_free(p: *mut Xpipe) {
    if p.is_null() {
        return;
    }
    let s = (*p).stats_c();
    eprintln!("b50link xpipe report: runs={} chunks={} MB={} skipped={} fails={} verified={} bad={} wait_us={} copy_us={} \
               total_us={}", s.runs, s.chunks, s.bytes >> 20, s.skipped, s.fails, s.verified, s.bad, s.wait_us, s.copy_us,
              s.total_us);
    drop(Box::from_raw(p));
}

/// Check mode (GGML_SYCL_XCHG_VERIFY=1): see `Xpipe::verify`. Returns the number of differing bytes.
#[no_mangle]
pub unsafe extern "C" fn b50l_xpipe_verify(p: *const Xpipe, dst0: *const u8, dst1: *const u8, src0: *const u8,
                                           src1: *const u8, nbytes: usize) -> u64 {
    if p.is_null() || dst0.is_null() || dst1.is_null() || src0.is_null() || src1.is_null() {
        return 0;
    }
    let sl = |q: *const u8| std::slice::from_raw_parts(q, nbytes);
    (*p).verify([sl(dst0), sl(dst1)], [sl(src0), sl(src1)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn plan_covers_exactly_once() {
        for nbytes in [1usize, 4095, 4096, 4097, 65536, 2 << 20, 10_485_760, 10_485_774, 10_485_760 + 7] {
            for k in [1u32, 2, 3, 4, 7, 8, 64, 1000] {
                let p = plan(nbytes, k);
                assert!(!p.is_empty() && p.len() <= k.min(MAX_CHUNKS) as usize, "{nbytes} {k}: {} chunks", p.len());
                let mut next = 0;
                for &(off, len) in &p {
                    assert_eq!(off, next, "{nbytes} {k}: contiguous, in order");
                    assert!(len > 0 && off % ALIGN == 0);
                    next = off + len;
                }
                assert_eq!(next, nbytes);
            }
        }
        assert!(plan(0, 4).is_empty());
        assert_eq!(plan(10_485_760, 4).len(), 4);
    }

    #[test]
    fn env_switch_defaults_off() {
        let env = |m: &'static [(&'static str, &'static str)]| {
            let m: HashMap<_, _> = m.iter().cloned().collect();
            move |k: &str| m.get(k).map(|v| v.to_string())
        };
        assert_eq!(Config::parse(&env(&[])), None);
        assert_eq!(Config::parse(&env(&[("GGML_SYCL_XCHG_CHUNKS", "0")])), None);
        assert_eq!(Config::parse(&env(&[("GGML_SYCL_XCHG_CHUNKS", "x")])), None);
        let c = Config::parse(&env(&[("GGML_SYCL_XCHG_CHUNKS", "4")])).unwrap();
        assert_eq!((c.chunks, c.min_bytes, c.threads, c.fault_at, c.fail_init), (4, 1 << 20, 2, 0, false));
        let c = Config::parse(&env(&[("GGML_SYCL_XCHG_CHUNKS", "999"), ("GGML_SYCL_XCHG_COPY_THREADS", "1"),
                                     ("GGML_SYCL_XCHG_MIN_BYTES", "0"), ("GGML_SYCL_XCHG_FAULT_AT", "5"),
                                     ("GGML_SYCL_XCHG_FAIL_INIT", "1")])).unwrap();
        assert_eq!((c.chunks, c.min_bytes, c.threads, c.fault_at, c.fail_init), (64, 0, 1, 5, true));
        assert!(Xpipe::new(c).is_err(), "forced init failure");
    }

    #[test]
    fn helper_copies_many_jobs_and_stops() {
        let h = Helper::spawn().unwrap();
        let src: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        for round in 0..200usize {
            let mut dst = vec![0u8; src.len()];
            let len = 1 + round * 400;
            h.start(dst.as_mut_ptr(), src.as_ptr(), len);
            assert!(h.join(Duration::from_secs(10)));
            assert_eq!(&dst[..len], &src[..len]);
            assert!(dst[len..].iter().all(|&b| b == 0));
            if round % 50 == 0 {
                std::thread::sleep(Duration::from_millis(5)); // let the helper park, then wake it
            }
        }
        drop(h);
    }

    #[test]
    fn verify_counts_differing_bytes() {
        let p = Xpipe::new(Config { chunks: 4, min_bytes: 0, threads: 1, fault_at: 0, fail_init: false }).unwrap();
        let (s0, s1) = (vec![1u8; 4096], vec![2u8; 4096]);
        assert_eq!(p.verify([&s1, &s0], [&s0, &s1]), 0);
        let mut d0 = s1.clone();
        d0[17] = 9;
        d0[4095] = 9;
        assert_eq!(p.verify([&d0, &s0], [&s0, &s1]), 2);
        let st = p.stats_c();
        assert_eq!((st.verified, st.bad), (2, 1));
        assert_eq!(unsafe { b50l_xpipe_verify(&*p, s1.as_ptr(), s0.as_ptr(), s0.as_ptr(), s1.as_ptr(), 4096) }, 0);
    }

    #[test]
    fn c_abi_null_safe() {
        unsafe {
            assert_eq!(b50l_xpipe_run(std::ptr::null(), 1 << 22, std::ptr::null(), std::ptr::null()), 0);
            b50l_xpipe_free(std::ptr::null_mut());
        }
    }
}
