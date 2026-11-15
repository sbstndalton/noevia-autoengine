//! council r1 item 5: no-GPU harness of the chunked exchange (xpipe.rs).
//!
//! Two simulated cards, each with two in-order queues (a thread each): the main queue (compute kernels, D2H) and the
//! copy queue (the chunked H2D). Every queue op can be delayed by a random time before it runs, which stands for a
//! late completion on the B50s. Per allreduce the engine does what ggml-sycl does: card i writes its partial (here a
//! known byte pattern) into src_i on its main queue, exchanges dst_0 <- src_1 and dst_1 <- src_0 through the host
//! staging (chunked, or today's path: one D2H, host wait, two host copies, one H2D on the main queue), then an "add"
//! on the main queue that waits on the exchange's H2D events and checks dst_i against the ground truth of the peer.
//! Many allreduces run back to back, so the staging buffers are reused while earlier copies may still be in flight.
use crate::xpipe::{Bufs, Config, Ops, Xpipe};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type Job = Box<dyn FnOnce() + Send>;

struct Ev(Mutex<bool>, Condvar);

impl Ev {
    fn new() -> Arc<Ev> {
        Arc::new(Ev(Mutex::new(false), Condvar::new()))
    }
    fn set(&self) {
        *self.0.lock().unwrap() = true;
        self.1.notify_all();
    }
    fn wait(&self) {
        let end = Instant::now() + Duration::from_secs(60);
        let mut g = self.0.lock().unwrap();
        while !*g {
            let left = end.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "simulated GPU hang");
            g = self.1.wait_timeout(g, left).unwrap().0;
        }
    }
}

fn queue(name: String) -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::Builder::new().name(name).spawn(move || {
        for j in rx {
            j()
        }
    }).unwrap();
    tx
}

/// xorshift; deterministic per seed
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn pattern(nbytes: usize, seed: u64) -> Arc<Vec<u8>> {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut v = Vec::with_capacity(nbytes + 8);
    while v.len() < nbytes {
        v.extend_from_slice(&r.next().to_le_bytes());
    }
    v.truncate(nbytes);
    Arc::new(v)
}

#[derive(Clone, Copy)]
struct P(usize); // a leaked buffer, sendable to the queue threads
impl P {
    fn new(n: usize) -> P {
        P(Box::leak(vec![0u8; n.max(1)].into_boxed_slice()).as_mut_ptr() as usize)
    }
    fn ptr(self) -> *mut u8 {
        self.0 as *mut u8
    }
}

/// Random delays (us) per op kind; 0 = none.
#[derive(Clone, Copy)]
struct Delays {
    d2h: u64,
    h2d: u64,
    kernel: u64,
    cq_extra: u64, // fixed extra delay of every copy-queue (chunked) H2D, us
}

struct Card {
    main: mpsc::Sender<Job>,
    copy: mpsc::Sender<Job>,
    src: P,
    dst: P,
    out: P, // host staging, D2H destination
    inp: P, // host staging, H2D source
}

struct Sim {
    cards: [Card; 2],
    rng: Arc<Mutex<Rng>>,
    delays: Delays,
    // what the C++ side keeps between the callbacks of one exchange
    d2h_ev: [Vec<Arc<Ev>>; 2],
    last_h2d: [Option<Arc<Ev>>; 2],
    // engine policy under test
    depend_on_h2d: bool, // the add waits on the exchange's H2D events (ggml-sycl: x.fast -> depends_on)
    drain_on_fail: bool, // a part-way failure drains both copy queues before today's path (b50link.cpp)
    mismatches: Arc<AtomicU64>,
    checked: Arc<AtomicU64>,
    digest: Arc<Mutex<Vec<(usize, usize, u64)>>>, // (exchange, card, fnv of dst) in completion order
    legacy_calls: usize,
    chunked_calls: usize,
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

impl Sim {
    fn new(nbytes: usize, delays: Delays, seed: u64) -> Sim {
        let card = |i: usize| Card {
            main: queue(format!("sim{i}-main")),
            copy: queue(format!("sim{i}-copy")),
            src: P::new(nbytes),
            dst: P::new(nbytes),
            out: P::new(nbytes),
            inp: P::new(nbytes),
        };
        Sim {
            cards: [card(0), card(1)],
            rng: Arc::new(Mutex::new(Rng(seed | 1))),
            delays,
            d2h_ev: [Vec::new(), Vec::new()],
            last_h2d: [None, None],
            depend_on_h2d: true,
            drain_on_fail: true,
            mismatches: Arc::new(AtomicU64::new(0)),
            checked: Arc::new(AtomicU64::new(0)),
            digest: Arc::new(Mutex::new(Vec::new())),
            legacy_calls: 0,
            chunked_calls: 0,
        }
    }

    fn delay(&self, max_us: u64) -> Duration {
        if max_us == 0 {
            return Duration::ZERO;
        }
        Duration::from_micros(self.rng.lock().unwrap().next() % (max_us + 1))
    }

    fn submit(q: &mpsc::Sender<Job>, delay: Duration, f: impl FnOnce() + Send + 'static) -> Arc<Ev> {
        let ev = Ev::new();
        let e2 = ev.clone();
        q.send(Box::new(move || {
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            f();
            e2.set();
        })).unwrap();
        ev
    }

    fn copy_op(q: &mpsc::Sender<Job>, delay: Duration, dst: P, src: P, off: usize, len: usize) -> Arc<Ev> {
        // the copy reads its source when it RUNS (as a DMA does), so a source overwritten too early shows up
        Self::submit(q, delay, move || unsafe { std::ptr::copy_nonoverlapping(src.ptr().add(off), dst.ptr().add(off), len) })
    }

    fn drain(&self, copy_queues_only: bool) {
        for c in &self.cards {
            Self::submit(&c.copy, Duration::ZERO, || {}).wait();
            if !copy_queues_only {
                Self::submit(&c.main, Duration::ZERO, || {}).wait();
            }
        }
    }

    /// today's ggml_sycl_comm_exchange: D2H, host wait, two host copies, H2D on the main queue
    fn legacy(&mut self, nbytes: usize) {
        self.legacy_calls += 1;
        let d = [self.delay(self.delays.d2h), self.delay(self.delays.d2h)];
        let e: Vec<_> = (0..2).map(|i| { let c = &self.cards[i]; Self::copy_op(&c.main, d[i], c.out, c.src, 0, nbytes) }).collect();
        e[0].wait();
        e[1].wait();
        unsafe {
            std::ptr::copy_nonoverlapping(self.cards[1].out.ptr(), self.cards[0].inp.ptr(), nbytes);
            std::ptr::copy_nonoverlapping(self.cards[0].out.ptr(), self.cards[1].inp.ptr(), nbytes);
        }
        for i in 0..2 {
            let d = self.delay(self.delays.h2d);
            let c = &self.cards[i];
            self.last_h2d[i] = Some(Self::copy_op(&c.main, d, c.dst, c.inp, 0, nbytes));
        }
    }

    /// one allreduce `n` of `nbytes`; `px` = None: today's path only
    fn allreduce(&mut self, n: usize, nbytes: usize, px: Option<&Xpipe>, truth: &[Arc<Vec<u8>>; 2]) {
        // the "compress" kernel: card i's partial into src_i (main queue)
        for i in 0..2 {
            let t = truth[i].clone();
            let src = self.cards[i].src;
            let d = self.delay(self.delays.kernel);
            Self::submit(&self.cards[i].main, d, move || unsafe {
                std::ptr::copy_nonoverlapping(t.as_ptr(), src.ptr(), t.len())
            });
        }
        self.last_h2d = [None, None];
        let bufs = Bufs { out: [self.cards[0].out.ptr(), self.cards[1].out.ptr()], inp: [self.cards[0].inp.ptr(), self.cards[1].inp.ptr()] };
        match px.map(|p| p.run(nbytes, bufs, self)) {
            Some(Ok(k)) if k > 0 => self.chunked_calls += 1,
            Some(Err(_)) => {
                // the C++ fallback: drain both copy queues, then today's path for this exchange
                if self.drain_on_fail {
                    self.drain(true);
                }
                self.legacy(nbytes);
            }
            _ => self.legacy(nbytes),
        }
        // the add: waits on the H2D events (ggml-sycl depends_on), checks dst_i == the peer's partial
        for i in 0..2 {
            let dep = if self.depend_on_h2d { self.last_h2d[i].clone() } else { None };
            let (dst, want) = (self.cards[i].dst, truth[1 - i].clone());
            let (mm, ck, dg) = (self.mismatches.clone(), self.checked.clone(), self.digest.clone());
            let d = self.delay(self.delays.kernel);
            Self::submit(&self.cards[i].main, d, move || {
                if let Some(e) = dep {
                    e.wait();
                }
                let got = unsafe { std::slice::from_raw_parts(dst.ptr(), want.len()) };
                if got != &want[..] {
                    mm.fetch_add(1, Relaxed);
                }
                ck.fetch_add(1, Relaxed);
                dg.lock().unwrap().push((n, i, fnv(got)));
            });
        }
    }
}

impl Ops for Sim {
    fn d2h(&mut self, card: usize, chunk: usize, off: usize, len: usize) -> bool {
        if chunk == 0 {
            self.d2h_ev[card].clear();
        }
        let d = self.delay(self.delays.d2h);
        let c = &self.cards[card];
        let e = Self::copy_op(&c.main, d, c.out, c.src, off, len);
        self.d2h_ev[card].push(e);
        true
    }
    fn wait_d2h(&mut self, card: usize, chunk: usize) -> bool {
        self.d2h_ev[card][chunk].wait();
        true
    }
    fn h2d(&mut self, card: usize, _chunk: usize, off: usize, len: usize) -> bool {
        let d = self.delay(self.delays.h2d) + Duration::from_micros(self.delays.cq_extra);
        let c = &self.cards[card];
        self.last_h2d[card] = Some(Self::copy_op(&c.copy, d, c.dst, c.inp, off, len));
        true
    }
}

struct Outcome {
    mismatches: u64,
    checked: u64,
    digest: Vec<(usize, usize, u64)>,
    chunked: usize,
    legacy: usize,
}

fn cfg(chunks: u32) -> Config {
    Config { chunks, min_bytes: 0, threads: 2, fault_at: 0, fail_init: false }
}

/// `calls` allreduces of `nbytes`; cfg None = today's path only
fn run(nbytes: usize, calls: usize, c: Option<Config>, delays: Delays, seed: u64, depend: bool) -> Outcome {
    run_sizes(&vec![nbytes; calls], c, delays, seed, depend, true)
}

/// one allreduce per entry of `sizes` (bytes), on the same staging
fn run_sizes(sizes: &[usize], c: Option<Config>, delays: Delays, seed: u64, depend: bool, drain: bool) -> Outcome {
    let truth: Vec<[Arc<Vec<u8>>; 2]> = sizes.iter().enumerate()
        .map(|(n, &b)| [pattern(b, (n * 2 + 1) as u64), pattern(b, (n * 2 + 2) as u64)]).collect();
    let px = c.and_then(|c| Xpipe::new(c).ok()); // init failed: the C++ side keeps today's path
    let mut s = Sim::new(sizes.iter().copied().max().unwrap_or(1), delays, seed);
    s.depend_on_h2d = depend;
    s.drain_on_fail = drain;
    for (n, t) in truth.iter().enumerate() {
        s.allreduce(n, sizes[n], px.as_deref(), t);
    }
    s.drain(false);
    // nothing may land after its exchange is done: once every queue is idle, dst still holds the last exchange
    if let Some(last) = truth.last() {
        for i in 0..2 {
            let got = unsafe { std::slice::from_raw_parts(s.cards[i].dst.ptr(), last[1 - i].len()) };
            if got != &last[1 - i][..] {
                s.mismatches.fetch_add(1, Relaxed);
            }
        }
    }
    let mut digest = s.digest.lock().unwrap().clone();
    digest.sort();
    Outcome { mismatches: s.mismatches.load(Relaxed), checked: s.checked.load(Relaxed), digest,
              chunked: s.chunked_calls, legacy: s.legacy_calls }
}

const NONE: Delays = Delays { d2h: 0, h2d: 0, kernel: 0, cq_extra: 0 };
const LATE: Delays = Delays { d2h: 400, h2d: 600, kernel: 200, cq_extra: 0 };

// the brief's sizes, in BF16 elements: 32K, 1M, 5.2M (ubatch 1024 x 5120), 5.2M + 7
const ELEMS: [usize; 4] = [32 * 1024, 1 << 20, 1024 * 5120, 1024 * 5120 + 7];

#[test]
fn chunks_1_vs_4_byte_identical_all_sizes() {
    for e in ELEMS {
        let nbytes = e * 2;
        let calls = if nbytes > 4 << 20 { 3 } else { 8 };
        let base = run(nbytes, calls, None, NONE, 1, true);
        assert_eq!((base.mismatches, base.checked), (0, 2 * calls as u64), "today's path, {e} elements");
        for k in [1u32, 4] {
            let o = run(nbytes, calls, Some(cfg(k)), NONE, 1, true);
            assert_eq!(o.mismatches, 0, "{e} elements, {k} chunks");
            assert_eq!((o.chunked, o.legacy), (calls, 0), "{e} elements, {k} chunks: every call chunked");
            assert_eq!(o.digest, base.digest, "{e} elements, {k} chunks: byte-identical to today's path");
        }
    }
}

#[test]
fn delayed_completions_give_identical_output() {
    for (seed, e) in [(3u64, ELEMS[0]), (5, ELEMS[1]), (7, ELEMS[3])] {
        let nbytes = e * 2;
        let calls = if nbytes > 4 << 20 { 4 } else { 16 };
        let base = run(nbytes, calls, None, NONE, seed, true);
        for k in [1u32, 3, 4, 8] {
            let o = run(nbytes, calls, Some(cfg(k)), LATE, seed + k as u64, true);
            assert_eq!(o.mismatches, 0, "{e} elements, {k} chunks, random late completions");
            assert_eq!(o.digest, base.digest, "{e} elements, {k} chunks");
        }
        let one = Config { threads: 1, ..cfg(4) };
        assert_eq!(run(nbytes, calls, Some(one), LATE, seed, true).digest, base.digest, "one copy thread");
    }
}

// the harness must see the stale-data class of bug: if the add did not wait on the copy queue's H2D events, it
// would read dst before the chunked H2D wrote it
#[test]
fn harness_detects_a_missing_h2d_dependency() {
    let slow_h2d = Delays { d2h: 0, h2d: 3000, kernel: 0, cq_extra: 0 };
    let o = run(2 << 20, 6, Some(cfg(4)), slow_h2d, 11, false);
    assert!(o.mismatches > 0, "a missing dependency must show up as wrong data");
    assert_eq!(run(2 << 20, 6, Some(cfg(4)), slow_h2d, 11, true).mismatches, 0);
}

#[test]
fn small_messages_keep_todays_path() {
    let c = Config { min_bytes: 1 << 20, ..cfg(4) };
    let o = run(64 * 1024, 4, Some(c), LATE, 13, true);
    assert_eq!((o.mismatches, o.chunked, o.legacy), (0, 0, 4));
    let o = run(2 << 20, 4, Some(c), LATE, 13, true);
    assert_eq!((o.mismatches, o.chunked, o.legacy), (0, 4, 0));
}

#[test]
fn fault_part_way_falls_back_identically() {
    let nbytes = 2 << 20;
    let base = run(nbytes, 8, None, NONE, 17, true);
    let c = Config { fault_at: 3, ..cfg(4) };
    let o = run(nbytes, 8, Some(c), LATE, 17, true);
    assert_eq!(o.mismatches, 0);
    assert_eq!((o.chunked, o.legacy), (2, 6), "calls 1-2 chunked, 3 failed part way -> today's path, then off");
    assert_eq!(o.digest, base.digest);
}

// review finding: the fault leaves uploads of the failed exchange in flight (200 ms late on the copy queue); the
// fallback must still give exact data, and nothing may land after the sequence is done (final dst check in
// run_sizes). Note: without the drain the data here is still exact, because a late upload reads in_* when it runs
// and in_* then holds the current exchange's bytes whenever dst is consumed. The drain is what keeps the staging
// from being freed or reallocated under that upload (the realloc branch and comm_free), which the sim does not model.
#[test]
fn fault_with_uploads_in_flight_falls_back_identically() {
    let nbytes = 2 << 20;
    let base = run(nbytes, 6, None, NONE, 29, true);
    let slow_cq = Delays { d2h: 0, h2d: 0, kernel: 0, cq_extra: 200_000 };
    let c = Config { fault_at: 2, ..cfg(4) };
    let o = run_sizes(&[nbytes; 6], Some(c), slow_cq, 29, true, true);
    assert_eq!((o.mismatches, o.chunked, o.legacy), (0, 1, 5));
    assert_eq!(o.digest, base.digest);
}

// review finding: small (today's path) and large (chunked) messages alternate on the same staging, as in a prefill
// ubatch followed by decode passes and the next ubatch
#[test]
fn mixed_sizes_share_the_staging() {
    let sizes = [2 << 20, 64 << 10, 10 << 20, 4096, 8, (2 << 20) + 7, 64 << 10, 10 << 20, 10 << 20, 100];
    let base = run_sizes(&sizes, None, NONE, 31, true, true);
    assert_eq!(base.mismatches, 0);
    for k in [1u32, 4, 8] {
        let c = Config { min_bytes: 1 << 20, ..cfg(k) };
        let o = run_sizes(&sizes, Some(c), LATE, 31 + k as u64, true, true);
        assert_eq!((o.mismatches, o.chunked, o.legacy), (0, 5, 5), "{k} chunks");
        assert_eq!(o.digest, base.digest, "{k} chunks");
    }
}

#[test]
fn forced_init_failure_falls_back_to_todays_path() {
    let nbytes = 2 << 20;
    let base = run(nbytes, 4, None, NONE, 19, true);
    let c = Config { fail_init: true, ..cfg(4) };
    let o = run(nbytes, 4, Some(c), LATE, 19, true);
    assert_eq!((o.mismatches, o.chunked, o.legacy), (0, 0, 4));
    assert_eq!(o.digest, base.digest);
}

#[test]
fn stats_count_chunks_and_bytes() {
    let px = Xpipe::new(cfg(4)).unwrap();
    let nbytes = ELEMS[3] * 2;
    let truth = [pattern(nbytes, 1), pattern(nbytes, 2)];
    let mut s = Sim::new(nbytes, NONE, 23);
    s.allreduce(0, nbytes, Some(&px), &truth);
    s.allreduce(1, nbytes, Some(&px), &truth);
    s.drain(false);
    let st = px.stats_c();
    assert_eq!((st.runs, st.chunks, st.bytes, st.fails), (2, 8, 2 * nbytes as u64, 0));
    assert_eq!(s.mismatches.load(Relaxed), 0);
}
