//! S2.1: the 27B tensor-split exchange without host waits on the enqueue thread (separate SYCL contexts, the
//! slow path). Today `ggml_sycl_comm_exchange` host-waits both D2H copies on every allreduce (~134 a pass), so
//! the enqueue thread stops, the queues drain, and every kernel after it is launched late.
//!
//! Per exchange (C++ wiring in ggml-sycl b50link.cpp, behind GGML_SYCL_B50LINK=2):
//!   slot = next_slot(); the C++ side makes sure this slot's previous H2D copies have completed (normally long
//!   ago: SLOTS >> exchanges in flight), so the GPUs no longer use its go events or staging; then `arm`
//!   host-resets the go events (the 0417 hang was a reset racing a consumer: the guard removes it);
//!   card i: D2H out_i[slot] <- src_i; `post(slot, native D2H events)`; H2D dst_i <- in_i[slot] that waits
//!   device-side on go_i[slot] (an event of card i's OWN context: no cross-device GPU wait).
//! A relay thread polls the two D2H events, cross-copies out_1 -> in_0 and out_0 -> in_1 in pinned host memory,
//! and host-signals both go events. With GGML_SYCL_B50LINK=3, each destination's copy queue can start as
//! soon as its peer's D2H completes. Reading the destination scratch remains ordered on each compute queue.
//!
//! Stalls (b50-linkstall): a D2H that is merely LATE (a GPU stall, a busy shared card) is waited for: the relay
//! logs a WARN after `warn` (3 s) and keeps polling until the data is there, so the exchange stays exact. The
//! legacy exchange host-waits without any limit; the relay gives up only at the hang limit (default 30 s,
//! GGML_SYCL_B50LINK_HANG_MS), which guards against a lost event or a dead card. (Before b50-linkstall the
//! relay gave up after 3 s, so a >3 s stall uploaded zeros into a healthy pass: the "one bad token" defect.)
//!
//! A D2H that does not complete before the hang limit (or whose event is null or reports an error) still gets
//! its go events signalled (the GPUs must not wait forever), but its uploads carry ZEROS, not data: that
//! exchange is invalid. The relay logs an ERROR, counts it (`timeouts`) and sets the error flag BEFORE it
//! signals the go events. The pass that used the exchange cannot finish before that signal, so a status check
//! after the pass's synchronize sees it: `take_failure` (C++: ggml_backend_take_async_status ->
//! llama_synchronize_status) reports it exactly once, the server fails the request before it samples a token
//! from that pass, and the engine uses the legacy exchange from then on. The start of the next graph compute
//! takes it too (a backstop for passes without a status check, e.g. prompt chunks without outputs). After a
//! failure, jobs already queued are not given the full hang limit again: one query each, zeros if not ready.
//! Known limit: a hang inside a prompt chunk without outputs whose request is then cancelled before any later
//! compute leaves that idle slot's cached KV unflagged (the next compute fails, but the server clears only
//! processing slots). Needs a > hang-limit stall plus a cancel in that window.
#![allow(clippy::missing_safety_doc)]

use crate::ze::*;
use crate::zeapi::Ze;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// A D2H still running after this is a stall: WARN once, keep waiting (the data stays exact).
const STALL_WARN: Duration = Duration::from_secs(3);
/// A D2H still running after this is a hang (lost event, dead card): upload zeros, fail the pass.
const HANG_LIMIT: Duration = Duration::from_secs(30);
/// Polls back off to short sleeps once a wait is this long (a stalled card must not cost a busy core).
const BACKOFF_AFTER: Duration = Duration::from_millis(50);

/// The relay's time limits (env: GGML_SYCL_B50LINK_HANG_MS; tests set them directly).
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub warn: Duration,
    pub hang: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { warn: STALL_WARN, hang: HANG_LIMIT }
    }
}

impl Limits {
    pub fn from_env() -> Self {
        Self::parse(std::env::var("GGML_SYCL_B50LINK_HANG_MS").ok().as_deref())
    }

    fn parse(hang_ms: Option<&str>) -> Self {
        let mut l = Limits::default();
        if let Some(ms) = hang_ms.and_then(|v| v.trim().parse::<u64>().ok()) {
            // never below the stall warning (a hang limit of 3 s would bring the stall defect back), at most 1 h
            l.hang = Duration::from_millis(ms.min(3_600_000)).max(l.warn);
        }
        l
    }
}

/// Error codes of `err()`: a relay failure (an exchange delivered zeros), an arm that never got its slot back
/// (that exchange went legacy), a cancelled slot (no native D2H events: the exchange went legacy).
pub const ERR_RELAY: u32 = 1;
pub const ERR_ARM: u32 = 2;
pub const ERR_CANCEL: u32 = 3;

struct Job {
    slot: usize,
    nbytes: usize,
    d2h: [Handle; 2],
}
// SAFETY: the event handles are only queried (zeEventQueryStatus is thread-safe) by the relay thread.
unsafe impl Send for Job {}

#[derive(Default)]
pub struct XStats {
    pub posted: AtomicU64,
    pub relayed: AtomicU64,
    pub timeouts: AtomicU64,
    pub arm_waits: AtomicU64,
    pub relay_wait_ns: AtomicU64,
    pub copy_ns: AtomicU64,
    pub stalls: AtomicU64,      // exchanges whose D2H took longer than `warn` but delivered real data
    pub max_wait_ns: AtomicU64, // longest D2H wait of one exchange
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct XchgStatsC {
    pub posted: u64,
    pub relayed: u64,
    pub timeouts: u64,
    pub arm_waits: u64,
    pub relay_wait_us: u64,
    pub copy_us: u64,
    pub stalls: u64,
    pub max_wait_us: u64,
}

/// What the C++ side needs for one exchange.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XchgSlot {
    pub out: [*mut c_void; 2], // D2H destination of card i (card i's context)
    pub inp: [*mut c_void; 2], // H2D source of card i (card i's context), filled by the relay
    pub go: [Handle; 2],       // the event card i's H2D waits on (card i's context)
}

struct Shared {
    ze: Ze,
    q: Mutex<VecDeque<Job>>,
    cv: Condvar,
    done: Vec<AtomicBool>, // per slot: relay finished with it (true when idle)
    out: [Vec<usize>; 2],
    inp: [Vec<usize>; 2],
    go: [Vec<usize>; 2],
    err: AtomicU32,
    stop: AtomicBool,
    stats: XStats,
    limits: Limits,
    overlap: bool,
    // relay failures already reported by take_failure (each one fails exactly one graph compute / request)
    reported: AtomicU64,
    // test hook (GGML_SYCL_B50LINK_FAULT_AT=N): the relay treats its N-th job (1-based) as failed; jobs 1-3 are the
    // start-up self-test (N <= 3 makes the self-test fail), so a runtime fault needs N >= 4
    fault_at: AtomicU64,
    // test hook (GGML_SYCL_B50LINK_STALL_AT=N, GGML_SYCL_B50LINK_STALL_MS, default 4000): the relay sees job N's D2H
    // as still running for STALL_MS after it starts waiting, as in a GPU stall (both cards' uploads wait meanwhile)
    stall_at: AtomicU64,
    stall_ms: AtomicU64,
    // 1-based creation index of this relay in the process (the target context's is 1, an MTP draft context's 2)
    id: u32,
}

static RELAYS: AtomicU32 = AtomicU32::new(0);

/// GGML_SYCL_B50LINK_HOOK_RELAY: unset or 0 = the test hooks apply to every relay, k = only to relay k.
fn hooks_apply(hook_relay: Option<u64>, id: u32) -> bool {
    hook_relay.is_none_or(|k| k == 0 || k == id as u64)
}

pub struct Xchg {
    sh: Arc<Shared>,
    ctx: [Handle; 2],
    pool: [Handle; 2],
    slots: usize,
    bytes: usize,
    next: usize,
    relay: Option<std::thread::JoinHandle<()>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    Done,
    Failed, // null event or a query error: no data will come
    Hung,   // still running at the hang limit
}

/// Query an event kept alive by the C++ slot until both H2D copies complete.
fn poll_d2h(ze: &Ze, ev: Handle) -> Option<Wait> {
    if ev.is_null() {
        return Some(Wait::Failed);
    }
    match unsafe { (ze.event_query_status)(ev) } {
        ZE_RESULT_SUCCESS => Some(Wait::Done),
        ZE_RESULT_NOT_READY => None,
        _ => Some(Wait::Failed),
    }
}

/// Give polls the same bounded wait and backoff in both exchange modes.
fn wait_d2h_until(
    t0: Instant,
    lim: Limits,
    hold_until: Option<Instant>,
    mut poll: impl FnMut() -> Option<Wait>,
    on_stall: &mut dyn FnMut(),
) -> Wait {
    let mut spins = 0u32;
    let mut warned = false;
    loop {
        let now = Instant::now();
        if hold_until.is_none_or(|h| now >= h) {
            if let Some(done) = poll() {
                return done;
            }
        }
        let waited = now - t0;
        if waited >= lim.hang {
            return Wait::Hung;
        }
        if !warned && waited >= lim.warn {
            warned = true;
            on_stall();
        }
        spins += 1;
        if spins < 2000 {
            std::hint::spin_loop();
        } else if waited < BACKOFF_AFTER {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

fn wait_d2h(ze: &Ze, ev: Handle, t0: Instant, lim: Limits, hold_until: Option<Instant>, on_stall: &mut dyn FnMut()) -> Wait {
    if ev.is_null() {
        return Wait::Failed;
    }
    wait_d2h_until(t0, lim, hold_until, || poll_d2h(ze, ev), on_stall)
}

fn relay_copy(sh: &Shared, job: &Job, card: usize) {
    // The source D2H completed and the previous H2D reader of this slot has finished.
    unsafe {
        std::ptr::copy_nonoverlapping(
            sh.out[1 - card][job.slot] as *const u8,
            sh.inp[card][job.slot] as *mut u8,
            job.nbytes,
        );
    }
}

fn relay_signal(sh: &Shared, job: &Job, card: usize) {
    // Each go event belongs to the destination's own context.
    unsafe { (sh.ze.event_host_signal)(sh.go[card][job.slot] as Handle) };
}

fn relay_loop(sh: Arc<Shared>) {
    loop {
        let job = {
            let mut q = sh.q.lock().unwrap();
            loop {
                if let Some(j) = q.pop_front() {
                    break j;
                }
                if sh.stop.load(Acquire) {
                    return;
                }
                q = sh.cv.wait_timeout(q, Duration::from_millis(50)).unwrap().0;
            }
        };
        let t0 = Instant::now();
        let nth = sh.stats.relayed.load(Relaxed) + 1;
        let fault_at = sh.fault_at.load(Relaxed);
        let hold = (nth == sh.stall_at.load(Relaxed)).then(|| t0 + Duration::from_millis(sh.stall_ms.load(Relaxed)));
        let mut stalled = false;
        let mut wait = if nth == fault_at { Wait::Failed } else { Wait::Done };
        // after a relay failure the jobs still queued belong to the failed pass (or to work enqueued with it): do not
        // give each of them the full hang limit (a dead card would hold the pass for N x hang): one query, real data
        // if it is there, else zeros at once
        let lim = if sh.err.load(SeqCst) == ERR_RELAY { Limits { hang: Duration::ZERO, ..sh.limits } } else { sh.limits };
        let mut delivered = [false; 2];
        let mut early_copy_ns = 0;
        if sh.overlap && wait == Wait::Done && !lim.hang.is_zero() {
            wait = wait_d2h_until(t0, lim, hold, || {
                for (dest, done) in delivered.iter_mut().enumerate() {
                    if *done {
                        continue;
                    }
                    match poll_d2h(&sh.ze, job.d2h[1 - dest]) {
                        Some(Wait::Done) => {
                            let copy_start = Instant::now();
                            relay_copy(&sh, &job, dest);
                            relay_signal(&sh, &job, dest);
                            *done = true;
                            early_copy_ns += copy_start.elapsed().as_nanos() as u64;
                        }
                        Some(failure) => return Some(failure),
                        None => {}
                    }
                }
                delivered.iter().all(|done| *done).then_some(Wait::Done)
            }, &mut || {
                stalled = true;
                eprintln!("b50link xchg WARN: relay {} exchange {nth} (slot {}): D2H still pending after {} ms",
                          sh.id, job.slot, lim.warn.as_millis());
            });
        } else {
            for card in 0..2 {
                if wait != Wait::Done {
                    break;
                }
                wait = wait_d2h(&sh.ze, job.d2h[card], t0, lim, hold, &mut || {
                    stalled = true;
                    eprintln!("b50link xchg WARN: relay {} exchange {nth} (slot {}): card {card} D2H not complete after {} ms \
                               (GPU stall?): still waiting for the real data (hang limit {} ms)",
                              sh.id, job.slot, lim.warn.as_millis(), lim.hang.as_millis());
                });
            }
        }
        let t1 = Instant::now();
        let waited = (t1 - t0).as_nanos() as u64;
        sh.stats.max_wait_ns.fetch_max(waited, Relaxed);
        if wait == Wait::Done {
            if stalled {
                sh.stats.stalls.fetch_add(1, Relaxed);
                eprintln!("b50link xchg: relay {} exchange {nth} (slot {}) completed after {} ms: data exact",
                          sh.id, job.slot, waited / 1_000_000);
            }
            for (card, sent) in delivered.iter().enumerate() {
                if !sent {
                    relay_copy(&sh, &job, card);
                }
            }
        } else {
            // Unreleased destinations receive zeros only after the failure is recorded below.
            // A released destination already has the exact data, and its GPU's partner still observes the failure.
            for (card, sent) in delivered.iter().enumerate() {
                if !sent {
                    unsafe { std::ptr::write_bytes(sh.inp[card][job.slot] as *mut u8, 0, job.nbytes) };
                }
            }
            let n = sh.stats.timeouts.fetch_add(1, SeqCst) + 1;
            sh.err.store(ERR_RELAY, SeqCst);
            eprintln!("b50link xchg ERROR: relay {} exchange {nth} (slot {}) has missing data ({}), filling pending uploads with zeros: \
                       failing the graph compute that used it, legacy exchange from now on (relay failures: {n})",
                      sh.id, job.slot,
                      if nth == fault_at { "injected by GGML_SYCL_B50LINK_FAULT_AT".to_string() }
                      else if job.d2h[0].is_null() || job.d2h[1].is_null() { "null D2H event".to_string() }
                      else if wait == Wait::Hung && lim.hang.is_zero() { "D2H not complete, queued behind an earlier relay failure".to_string() }
                      else if wait == Wait::Hung { format!("D2H not complete within the {} ms hang limit", lim.hang.as_millis()) }
                      else { "event query error".to_string() });
        }
        for (card, sent) in delivered.iter().enumerate() {
            if !sent {
                relay_signal(&sh, &job, card);
            }
        }
        sh.done[job.slot].store(true, Release);
        sh.stats.relayed.fetch_add(1, Relaxed);
        sh.stats.relay_wait_ns.fetch_add(waited - early_copy_ns, Relaxed);
        sh.stats.copy_ns.fetch_add(early_copy_ns + t1.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl Xchg {
    pub fn new(ze: Ze, ctx: [Handle; 2], slots: usize, bytes: usize) -> Result<Box<Xchg>, &'static str> {
        let overlap = std::env::var("GGML_SYCL_B50LINK").as_deref() == Ok("3");
        let x = Self::with_options(ze, ctx, slots, bytes, Limits::from_env(), overlap)?;
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
        // test hooks apply to every relay, or only to relay GGML_SYCL_B50LINK_HOOK_RELAY=k (1 = the target context)
        if hooks_apply(env("GGML_SYCL_B50LINK_HOOK_RELAY"), x.sh.id) {
            x.sh.fault_at.store(env("GGML_SYCL_B50LINK_FAULT_AT").unwrap_or(0), Relaxed);
            x.sh.stall_at.store(env("GGML_SYCL_B50LINK_STALL_AT").unwrap_or(0), Relaxed);
            x.sh.stall_ms.store(env("GGML_SYCL_B50LINK_STALL_MS").unwrap_or(4000), Relaxed);
        }
        Ok(x)
    }

    #[cfg(test)]
    pub fn with_limits(ze: Ze, ctx: [Handle; 2], slots: usize, bytes: usize, limits: Limits) -> Result<Box<Xchg>, &'static str> {
        Self::with_options(ze, ctx, slots, bytes, limits, false)
    }

    fn with_options(
        ze: Ze,
        ctx: [Handle; 2],
        slots: usize,
        bytes: usize,
        limits: Limits,
        overlap: bool,
    ) -> Result<Box<Xchg>, &'static str> {
        if slots < 2 || bytes == 0 {
            return Err("b50link xchg: need slots >= 2 and bytes > 0");
        }
        let mut pool = [std::ptr::null_mut(); 2];
        let mut out = [vec![0usize; slots], vec![0usize; slots]];
        let mut inp = [vec![0usize; slots], vec![0usize; slots]];
        let mut go = [vec![0usize; slots], vec![0usize; slots]];
        for i in 0..2 {
            let pd = ze_event_pool_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, p_next: std::ptr::null(),
                                            flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE, count: slots as u32 };
            // SAFETY: valid context handle from the engine; no device list = all devices of the context.
            if unsafe { (ze.event_pool_create)(ctx[i], &pd, 0, std::ptr::null_mut(), &mut pool[i]) } != ZE_RESULT_SUCCESS {
                return Err("b50link xchg: zeEventPoolCreate failed");
            }
            for s in 0..slots {
                let ed = ze_event_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_DESC, p_next: std::ptr::null(), index: s as u32,
                                           signal: ZE_EVENT_SCOPE_FLAG_HOST, wait: ZE_EVENT_SCOPE_FLAG_HOST };
                let mut e: Handle = std::ptr::null_mut();
                // SAFETY: pool just created with `slots` entries.
                if unsafe { (ze.event_create)(pool[i], &ed, &mut e) } != ZE_RESULT_SUCCESS {
                    return Err("b50link xchg: zeEventCreate failed");
                }
                go[i][s] = e as usize;
                let hd = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
                for buf in [&mut out[i][s], &mut inp[i][s]] {
                    let mut p: *mut c_void = std::ptr::null_mut();
                    // SAFETY: host allocation in card i's own context.
                    if unsafe { (ze.mem_alloc_host)(ctx[i], &hd, bytes, 128, &mut p) } != ZE_RESULT_SUCCESS || p.is_null() {
                        return Err("b50link xchg: zeMemAllocHost failed");
                    }
                    *buf = p as usize;
                }
            }
        }
        let sh = Arc::new(Shared {
            ze,
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            done: (0..slots).map(|_| AtomicBool::new(true)).collect(),
            out,
            inp,
            go,
            err: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            stats: XStats::default(),
            limits,
            overlap,
            reported: AtomicU64::new(0),
            fault_at: AtomicU64::new(0),
            stall_at: AtomicU64::new(0),
            stall_ms: AtomicU64::new(0),
            id: RELAYS.fetch_add(1, Relaxed) + 1,
        });
        let s2 = sh.clone();
        let relay = std::thread::Builder::new().name("b50l-relay".into()).spawn(move || relay_loop(s2))
            .map_err(|_| "b50link xchg: relay thread spawn failed")?;
        Ok(Box::new(Xchg { sh, ctx, pool, slots, bytes, next: 0, relay: Some(relay) }))
    }

    /// The slot the next exchange will use (the C++ side then completes this slot's previous H2D, if any).
    pub fn next_slot(&self) -> usize {
        self.next
    }

    /// Claim the next slot for `nbytes`: wait (bounded) for the relay to be done with it, host-reset its go events.
    /// Returns None when nbytes is too big, the error flag is set, or the relay never released the slot.
    pub fn arm(&mut self, nbytes: usize) -> Option<(usize, XchgSlot)> {
        if nbytes > self.bytes || self.sh.err.load(Acquire) != 0 {
            return None;
        }
        let s = self.next;
        if !self.sh.done[s].load(Acquire) {
            self.sh.stats.arm_waits.fetch_add(1, Relaxed);
            let deadline = Instant::now() + self.sh.limits.hang + Duration::from_secs(1);
            while !self.sh.done[s].load(Acquire) {
                if Instant::now() >= deadline {
                    let _ = self.sh.err.compare_exchange(0, ERR_ARM, AcqRel, Acquire);
                    return None;
                }
                std::thread::yield_now();
            }
        }
        // SAFETY: this slot's previous consumers (H2D, relay) have finished: nobody waits on or signals these events.
        unsafe {
            (self.sh.ze.event_host_reset)(self.sh.go[0][s] as Handle);
            (self.sh.ze.event_host_reset)(self.sh.go[1][s] as Handle);
        }
        self.sh.done[s].store(false, Release);
        self.next = (s + 1) % self.slots;
        let sl = XchgSlot {
            out: [self.sh.out[0][s] as *mut c_void, self.sh.out[1][s] as *mut c_void],
            inp: [self.sh.inp[0][s] as *mut c_void, self.sh.inp[1][s] as *mut c_void],
            go: [self.sh.go[0][s] as Handle, self.sh.go[1][s] as Handle],
        };
        Some((s, sl))
    }

    /// Hand the slot's two D2H completion events to the relay.
    pub fn post(&self, slot: usize, nbytes: usize, d2h: [Handle; 2]) {
        self.sh.stats.posted.fetch_add(1, Relaxed);
        self.sh.q.lock().unwrap().push_back(Job { slot, nbytes, d2h });
        self.sh.cv.notify_one();
    }

    /// Give back a slot that `arm` handed out but that will not be posted (the C++ side got no native D2H
    /// events): the exchange goes legacy, and so does every later one.
    pub fn cancel(&self, slot: usize) {
        let _ = self.sh.err.compare_exchange(0, ERR_CANCEL, AcqRel, Acquire);
        // SAFETY: go events of this slot; nothing was enqueued on them.
        unsafe {
            (self.sh.ze.event_host_signal)(self.sh.go[0][slot] as Handle);
            (self.sh.ze.event_host_signal)(self.sh.go[1][slot] as Handle);
        }
        self.sh.done[slot].store(true, Release);
    }

    pub fn err(&self) -> u32 {
        self.sh.err.load(Acquire)
    }

    /// Exchanges that delivered zeros instead of data (relay failures).
    pub fn timeouts(&self) -> u64 {
        self.sh.stats.timeouts.load(SeqCst)
    }

    /// Relay failures not reported before (0 = none). Call it after the queues are synchronized: every exchange of
    /// the work that completed is then settled, so a failure inside it is visible here. Each failure is returned
    /// once, to whichever caller takes it first (the sync-path status or the next graph compute).
    pub fn take_failure(&self) -> u64 {
        let n = self.sh.stats.timeouts.load(SeqCst);
        let mut seen = self.sh.reported.load(SeqCst);
        while n > seen {
            match self.sh.reported.compare_exchange(seen, n, SeqCst, SeqCst) {
                Ok(_) => return n - seen,
                Err(cur) => seen = cur,
            }
        }
        0
    }

    pub fn stats(&self) -> XchgStatsC {
        let s = &self.sh.stats;
        XchgStatsC {
            posted: s.posted.load(Relaxed),
            relayed: s.relayed.load(Relaxed),
            timeouts: s.timeouts.load(Relaxed),
            arm_waits: s.arm_waits.load(Relaxed),
            relay_wait_us: s.relay_wait_ns.load(Relaxed) / 1000,
            copy_us: s.copy_ns.load(Relaxed) / 1000,
            stalls: s.stalls.load(Relaxed),
            max_wait_us: s.max_wait_ns.load(Relaxed) / 1000,
        }
    }
}

impl Drop for Xchg {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        self.sh.cv.notify_all();
        if let Some(h) = self.relay.take() {
            let _ = h.join();
        }
        let ze = &self.sh.ze;
        for i in 0..2 {
            for s in 0..self.slots {
                // SAFETY: created in new(); the caller drained both queues before freeing.
                unsafe {
                    (ze.event_destroy)(self.sh.go[i][s] as Handle);
                    (ze.mem_free)(self.ctx[i], self.sh.out[i][s] as *mut c_void);
                    (ze.mem_free)(self.ctx[i], self.sh.inp[i][s] as *mut c_void);
                }
            }
            // SAFETY: as above.
            unsafe { (ze.event_pool_destroy)(self.pool[i]) };
        }
    }
}

// ---- C ABI ---------------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_new(ctx0: Handle, ctx1: Handle, slots: u32, bytes: usize) -> *mut Xchg {
    let ze = match crate::zeapi::real() {
        Ok(z) => z,
        Err(e) => {
            eprintln!("{e}");
            return std::ptr::null_mut();
        }
    };
    match Xchg::new(ze, [ctx0, ctx1], slots as usize, bytes) {
        Ok(x) => Box::into_raw(x),
        Err(e) => {
            eprintln!("{e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_next_slot(x: *const Xchg) -> u32 {
    if x.is_null() { 0 } else { (*x).next_slot() as u32 }
}

/// 1 + slot index on success (fills `out`), 0 = use the legacy exchange.
#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_arm(x: *mut Xchg, nbytes: usize, out: *mut XchgSlot) -> u32 {
    if x.is_null() || out.is_null() {
        return 0;
    }
    match (*x).arm(nbytes) {
        Some((s, sl)) => {
            *out = sl;
            s as u32 + 1
        }
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_post(x: *const Xchg, slot: u32, nbytes: usize, d2h0: Handle, d2h1: Handle) {
    if !x.is_null() {
        (*x).post(slot as usize, nbytes, [d2h0, d2h1]);
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_err(x: *const Xchg) -> u32 {
    if x.is_null() { 1 } else { (*x).err() }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_cancel(x: *const Xchg, slot: u32) {
    if !x.is_null() {
        (*x).cancel(slot as usize);
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_timeouts(x: *const Xchg) -> u64 {
    if x.is_null() { 0 } else { (*x).timeouts() }
}

/// New relay failures since the last call (0 = none); see `Xchg::take_failure`.
#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_take_failure(x: *const Xchg) -> u64 {
    if x.is_null() { 0 } else { (*x).take_failure() }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_free(x: *mut Xchg) {
    if x.is_null() {
        return;
    }
    let s = (*x).stats();
    eprintln!("b50link xchg report: posted={} relayed={} timeouts={} stalls={} max_wait_us={} arm_waits={} relay_wait_us={} \
               copy_us={} err={}",
              s.posted, s.relayed, s.timeouts, s.stalls, s.max_wait_us, s.arm_waits, s.relay_wait_us, s.copy_us, (*x).err());
    drop(Box::from_raw(x));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::OnceLock;

    // Mock L0: events are u32 cells (1 = signalled); host buffers are leaked vectors.
    fn cells() -> &'static Mutex<HashMap<usize, Arc<AtomicU32>>> {
        static C: OnceLock<Mutex<HashMap<usize, Arc<AtomicU32>>>> = OnceLock::new();
        C.get_or_init(|| Mutex::new(HashMap::new()))
    }
    pub(crate) fn cell(h: Handle) -> Arc<AtomicU32> {
        cells().lock().unwrap().get(&(h as usize)).unwrap().clone()
    }
    pub(crate) fn new_cell(v: u32) -> Handle {
        static NEXT: AtomicU64 = AtomicU64::new(0x10_0000);
        let h = NEXT.fetch_add(8, Relaxed) as usize;
        cells().lock().unwrap().insert(h, Arc::new(AtomicU32::new(v)));
        h as Handle
    }
    unsafe extern "C" fn pool_create(_c: Handle, _d: *const ze_event_pool_desc_t, _n: u32, _dv: *mut Handle, out: *mut Handle) -> ze_result_t {
        *out = 0x10 as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ev_create(_p: Handle, _d: *const ze_event_desc_t, out: *mut Handle) -> ze_result_t {
        *out = new_cell(0);
        ZE_RESULT_SUCCESS
    }
    pub(crate) unsafe extern "C" fn signal(e: Handle) -> ze_result_t {
        cell(e).store(1, Release);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn reset(e: Handle) -> ze_result_t {
        cell(e).store(0, Release);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn query(e: Handle) -> ze_result_t {
        if cell(e).load(Acquire) == 1 { ZE_RESULT_SUCCESS } else { ZE_RESULT_NOT_READY }
    }
    unsafe extern "C" fn alloc(_c: Handle, _d: *const ze_host_mem_alloc_desc_t, n: usize, _a: usize, out: *mut *mut c_void) -> ze_result_t {
        *out = Box::leak(vec![0u8; n].into_boxed_slice()).as_mut_ptr() as *mut c_void;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ok1(_a: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ok2(_a: Handle, _b: *mut c_void) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn sync(_e: Handle, _t: u64) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl2(_a: Handle, _b: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn clw(_a: Handle, _n: u32, _e: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn clc(_a: Handle, _b: Handle, _d: *const ze_command_queue_desc_t, _o: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn clm(_a: Handle, _d: *mut c_void, _s: *const c_void, _n: usize, _e: Handle, _w: u32, _p: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    pub(crate) fn mock() -> Ze {
        Ze {
            event_pool_create: pool_create, event_pool_destroy: ok1, event_create: ev_create, event_destroy: ok1,
            event_host_synchronize: sync, event_query_status: query, event_host_signal: signal, event_host_reset: reset,
            mem_alloc_host: alloc, mem_free: ok2, cl_append_signal_event: cl2, cl_append_wait_on_events: clw,
            cl_append_event_reset: cl2, cl_create_immediate: clc, cl_append_memory_copy: clm, cl_destroy: ok1,
        }
    }
    pub(crate) fn wait_signalled(e: Handle) -> bool {
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end {
            if cell(e).load(Acquire) == 1 {
                return true;
            }
            std::thread::yield_now();
        }
        false
    }

    #[test]
    fn relay_crosses_data_and_signals_both() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 4, 64).unwrap();
        for round in 0..10u8 {
            let (s, sl) = x.arm(16).unwrap();
            assert_eq!(s, round as usize % 4);
            unsafe {
                std::ptr::write_bytes(sl.out[0] as *mut u8, 0x10 + round, 16);
                std::ptr::write_bytes(sl.out[1] as *mut u8, 0x80 + round, 16);
            }
            let d0 = new_cell(0);
            let d1 = new_cell(0);
            x.post(s, 16, [d0, d1]);
            // the relay must not release before both D2H events complete
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(cell(sl.go[0]).load(Acquire), 0);
            unsafe { signal(d0) };
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(cell(sl.go[1]).load(Acquire), 0);
            unsafe { signal(d1) };
            assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
            unsafe {
                assert_eq!(*(sl.inp[0] as *const u8).add(15), 0x80 + round);
                assert_eq!(*(sl.inp[1] as *const u8).add(15), 0x10 + round);
            }
        }
        let st = x.stats();
        assert_eq!((st.posted, st.relayed, st.timeouts), (10, 10, 0));
        assert_eq!(x.err(), 0);
    }

    #[test]
    fn overlap_releases_ready_copy_in_either_direction() {
        let mut x = Xchg::with_options(mock(), [0x1 as Handle, 0x2 as Handle], 2, 16, Limits::default(), true).unwrap();
        for ready in 0..2 {
            let (s, sl) = x.arm(16).unwrap();
            let d2h = [new_cell(0), new_cell(0)];
            unsafe {
                std::ptr::write_bytes(sl.out[0] as *mut u8, 0x12, 16);
                std::ptr::write_bytes(sl.out[1] as *mut u8, 0x34, 16);
                signal(d2h[ready]);
            }
            x.post(s, 16, d2h);
            assert!(wait_signalled(sl.go[1 - ready]));
            assert_eq!(cell(sl.go[ready]).load(Acquire), 0);
            unsafe {
                assert_eq!(*(sl.inp[1 - ready] as *const u8).add(15), [0x12, 0x34][ready]);
                signal(d2h[1 - ready]);
            }
            assert!(wait_signalled(sl.go[ready]));
            unsafe {
                assert_eq!(*(sl.inp[ready] as *const u8).add(15), [0x34, 0x12][ready]);
            }
        }
        assert_eq!(x.err(), 0);
    }

    #[test]
    fn overlap_reports_timeout_before_releasing_the_remaining_copy() {
        let mut x = Xchg::with_options(mock(), [0x1 as Handle, 0x2 as Handle], 2, 16, short(), true).unwrap();
        let (s, sl) = x.arm(16).unwrap();
        unsafe { std::ptr::write_bytes(sl.out[0] as *mut u8, 0x12, 16) };
        x.post(s, 16, [new_cell(1), new_cell(0)]);
        assert!(wait_signalled(sl.go[1]));
        assert!(wait_signalled(sl.go[0]));
        assert_eq!(x.err(), ERR_RELAY);
        unsafe {
            assert_eq!(*(sl.inp[0] as *const u8).add(15), 0);
            assert_eq!(*(sl.inp[1] as *const u8).add(15), 0x12);
        }
    }

    #[test]
    fn arm_resets_go_and_refuses_oversize() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 2, 32).unwrap();
        assert!(x.arm(33).is_none());
        let (s, sl) = x.arm(32).unwrap();
        unsafe { signal(sl.go[0]) };
        let (d0, d1) = (new_cell(1), new_cell(1));
        x.post(s, 32, [d0, d1]);
        let (_s2, _) = x.arm(8).unwrap();
        // slot 0 again: arm waits for the relay, then resets the go events
        let (s3, sl3) = x.arm(8).unwrap();
        assert_eq!(s3, s);
        assert_eq!(cell(sl3.go[0]).load(Acquire), 0);
        assert_eq!(cell(sl3.go[1]).load(Acquire), 0);
    }

    fn short() -> Limits {
        Limits { warn: Duration::from_millis(100), hang: Duration::from_millis(400) }
    }

    #[test]
    fn stuck_d2h_times_out_signals_and_sets_err() {
        let mut x = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8, short()).unwrap();
        let (s, sl) = x.arm(8).unwrap();
        let (d0, d1) = (new_cell(1), new_cell(0)); // card 1 never completes
        x.post(s, 8, [d0, d1]);
        let end = Instant::now() + short().hang + Duration::from_secs(2);
        while x.err() == 0 && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(x.err(), ERR_RELAY);
        assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]), "GPUs must never wait forever");
        assert!(x.arm(8).is_none(), "after an error the engine goes back to legacy");
        assert_eq!(x.stats().timeouts, 1);
        assert_eq!(x.timeouts(), 1);
    }

    // b50-linkstall: the defect. A D2H that completes after the old 3 s deadline (a GPU stall, real default limits)
    // must deliver its real data: no zeros, no error, the relay just waits. f205937 uploaded zeros here.
    #[test]
    fn stall_past_3s_delivers_real_data() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8).unwrap();
        assert!(x.sh.limits.hang > Duration::from_secs(4), "default hang limit must outlast a 4 s stall");
        let (s, sl) = x.arm(8).unwrap();
        unsafe {
            std::ptr::write_bytes(sl.out[0] as *mut u8, 0x21, 8);
            std::ptr::write_bytes(sl.out[1] as *mut u8, 0x43, 8);
        }
        let (d0, d1) = (new_cell(1), new_cell(0));
        x.post(s, 8, [d0, d1]);
        let t = Instant::now();
        let d1u = d1 as usize;
        let stall = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(4000)); // card 1 stalls 4 s, then its D2H completes
            unsafe { signal(d1u as Handle) };
        });
        std::thread::sleep(Duration::from_millis(3300));
        assert_eq!(cell(sl.go[0]).load(Acquire), 0, "past 3 s the relay still waits for the data");
        assert_eq!(x.err(), 0);
        stall.join().unwrap();
        let end = Instant::now() + Duration::from_secs(2);
        while !(cell(sl.go[0]).load(Acquire) == 1 && cell(sl.go[1]).load(Acquire) == 1) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(t.elapsed() >= Duration::from_millis(4000));
        unsafe {
            assert_eq!(*(sl.inp[0] as *const u8).add(7), 0x43);
            assert_eq!(*(sl.inp[1] as *const u8).add(7), 0x21);
        }
        let st = x.stats();
        assert_eq!((x.err(), st.timeouts, st.stalls, x.take_failure()), (0, 0, 1, 0));
        assert!(st.max_wait_us >= 3_900_000);
        assert!(x.arm(8).is_some(), "a stall is not a failure: the relay stays on");
    }

    // the GGML_SYCL_B50LINK_STALL_AT hook (the GPU check's injected stall) behaves like a real stall
    #[test]
    fn stall_hook_holds_then_delivers() {
        let mut x = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 4, 8, short()).unwrap();
        x.sh.stall_at.store(2, Relaxed);
        x.sh.stall_ms.store(250, Relaxed); // > warn, < hang
        for k in 1..=3u8 {
            let (s, sl) = x.arm(8).unwrap();
            unsafe { std::ptr::write_bytes(sl.out[1] as *mut u8, 0x50 + k, 8) };
            let t = Instant::now();
            x.post(s, 8, [new_cell(1), new_cell(1)]);
            assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
            if k == 2 {
                assert!(t.elapsed() >= Duration::from_millis(250), "exchange 2 is held");
            }
            assert_eq!(unsafe { *(sl.inp[0] as *const u8) }, 0x50 + k, "exchange {k}");
        }
        assert_eq!((x.err(), x.timeouts(), x.stats().stalls), (0, 0, 1));
    }

    // a held D2H longer than the hang limit fails like a dead card
    #[test]
    fn stall_hook_past_hang_limit_fails() {
        let mut x = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 4, 8, short()).unwrap();
        x.sh.stall_at.store(1, Relaxed);
        x.sh.stall_ms.store(5000, Relaxed);
        let (s, sl) = x.arm(8).unwrap();
        unsafe { std::ptr::write_bytes(sl.out[1] as *mut u8, 0x77, 8) };
        let t = Instant::now();
        x.post(s, 8, [new_cell(1), new_cell(1)]);
        assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
        assert!(t.elapsed() < Duration::from_secs(2), "gives up at the hang limit, not the hold");
        assert_eq!(unsafe { *(sl.inp[0] as *const u8) }, 0);
        assert_eq!((x.err(), x.timeouts()), (ERR_RELAY, 1));
    }

    #[test]
    fn hooks_target_one_relay() {
        assert!(hooks_apply(None, 2) && hooks_apply(Some(0), 2));
        assert!(hooks_apply(Some(1), 1) && !hooks_apply(Some(1), 2));
        let a = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8, short()).unwrap();
        let b = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8, short()).unwrap();
        assert!(b.sh.id > a.sh.id, "relays are numbered in creation order");
    }

    #[test]
    fn hang_limit_env_never_below_warn() {
        assert_eq!(Limits::parse(Some("1000")).hang, STALL_WARN);
        assert_eq!(Limits::parse(Some("90000")).hang, Duration::from_secs(90));
        assert_eq!(Limits::parse(Some("junk")).hang, HANG_LIMIT);
        assert_eq!(Limits::parse(Some("18446744073709551615")).hang, Duration::from_secs(3600));
        assert_eq!(Limits::parse(None).hang, HANG_LIMIT);
    }

    // review finding 1: a dead card (events never complete) must fail the pass in ~one hang limit, not one per
    // queued exchange (f205937 / ed8ec41 waited the full limit for each of the N queued jobs)
    #[test]
    fn dead_card_fails_queued_jobs_fast() {
        let mut x = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 8, 8, short()).unwrap();
        let t = Instant::now();
        let mut gos = Vec::new();
        for _ in 0..6 {
            let (s, sl) = x.arm(8).unwrap();
            unsafe { std::ptr::write_bytes(sl.inp[0] as *mut u8, 0xEE, 8) };
            x.post(s, 8, [new_cell(1), new_cell(0)]); // card 1 never completes
            gos.push(sl);
        }
        for sl in &gos {
            assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
            assert_eq!(unsafe { *(sl.inp[0] as *const u8) }, 0, "zeros, never stale data");
        }
        let took = t.elapsed();
        assert!(took < short().hang + Duration::from_millis(250), "6 queued jobs took {took:?}");
        assert_eq!((x.timeouts(), x.take_failure(), x.take_failure()), (6, 6, 0));
    }

    // each relay failure is taken exactly once, by whichever check comes first
    #[test]
    fn take_failure_reports_each_failure_once() {
        let mut x = Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], 4, 8, short()).unwrap();
        assert_eq!(x.take_failure(), 0);
        x.sh.fault_at.store(1, Relaxed);
        let (s, sl) = x.arm(8).unwrap();
        x.post(s, 8, [new_cell(1), new_cell(1)]);
        assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
        let takers: Vec<_> = (0..4).map(|_| {
            let p = &*x as *const Xchg as usize;
            std::thread::spawn(move || unsafe { (*(p as *const Xchg)).take_failure() })
        }).collect();
        let got: u64 = takers.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(got, 1);
        assert_eq!(x.take_failure(), 0);
        assert_eq!(unsafe { b50l_xchg_take_failure(&*x) }, 0);
        assert_eq!(unsafe { b50l_xchg_take_failure(std::ptr::null()) }, 0);
    }

    // li72 (1): a failed relay must never upload the slot's previous (stale) data
    #[test]
    fn failed_relay_uploads_zeros_not_stale_data() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8).unwrap();
        let (s, sl) = x.arm(8).unwrap();
        unsafe {
            std::ptr::write_bytes(sl.inp[0] as *mut u8, 0xAB, 8); // what an earlier exchange left behind
            std::ptr::write_bytes(sl.inp[1] as *mut u8, 0xCD, 8);
            std::ptr::write_bytes(sl.out[0] as *mut u8, 0x11, 8);
        }
        x.post(s, 8, [new_cell(1), std::ptr::null_mut()]); // card 1 handed over no event
        assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
        for d in 0..2 {
            for i in 0..8 {
                assert_eq!(unsafe { *(sl.inp[d] as *const u8).add(i) }, 0, "card {d} byte {i}");
            }
        }
        assert_eq!((x.err(), x.timeouts()), (ERR_RELAY, 1));
    }

    // li72 (2): a null event or a query error fails at once instead of at the 3 s deadline
    #[test]
    fn null_or_failing_event_fails_fast() {
        unsafe extern "C" fn query_lost(_e: Handle) -> ze_result_t {
            ZE_RESULT_ERROR_DEVICE_LOST
        }
        let ze = mock();
        let t = Instant::now();
        let lim = Limits::default();
        assert_eq!(wait_d2h(&ze, std::ptr::null_mut(), t, lim, None, &mut || {}), Wait::Failed);
        let lost = Ze { event_query_status: query_lost, ..mock() };
        assert_eq!(wait_d2h(&lost, new_cell(0), t, lim, None, &mut || {}), Wait::Failed);
        assert!(t.elapsed() < Duration::from_millis(500));
        assert_eq!(wait_d2h(&ze, new_cell(1), t, lim, None, &mut || {}), Wait::Done);
    }

    #[test]
    fn injected_fault_fails_only_that_exchange() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 4, 8).unwrap();
        x.sh.fault_at.store(2, Relaxed);
        for k in 1..=2u8 {
            let (s, sl) = x.arm(8).unwrap();
            unsafe { std::ptr::write_bytes(sl.out[1] as *mut u8, 0x40 + k, 8) };
            x.post(s, 8, [new_cell(1), new_cell(1)]);
            assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]));
            let want = if k == 2 { 0 } else { 0x40 + k };
            assert_eq!(unsafe { *(sl.inp[0] as *const u8) }, want, "exchange {k}");
        }
        assert_eq!((x.err(), x.timeouts()), (ERR_RELAY, 1));
        assert!(x.arm(8).is_none());
    }

    #[test]
    fn cancel_releases_slot_and_goes_legacy() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8).unwrap();
        let (s, sl) = x.arm(8).unwrap();
        x.cancel(s);
        assert_eq!(x.err(), ERR_CANCEL);
        assert_eq!(cell(sl.go[0]).load(Acquire), 1);
        assert!(x.sh.done[s].load(Acquire));
        assert!(x.arm(8).is_none(), "no more event-ordered exchanges after a cancel");
        assert_eq!(x.timeouts(), 0, "a cancel delivered no invalid data");
    }
}
