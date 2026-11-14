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
//! and host-signals both go events. A D2H that does not complete within the deadline (or whose event is null or
//! reports an error) still gets its go events signalled (the GPUs must not wait forever), but its uploads carry
//! ZEROS, not data: that exchange is invalid. The relay logs an ERROR, counts it (`timeouts`) and sets the error
//! flag; the engine then fails the NEXT graph compute of this context (the request fails, the server clears the
//! slot) and uses the legacy exchange for good. Known limit: the pass that hit the failure was enqueued before it
//! and still returns its output (one token from invalid numbers reaches the client); if that was a request's last
//! pass, the next request on this context fails instead, and the server's prompt cache may keep that slot's KV.
//! Failing the same pass needs a status on the backend sync path (ggml_backend synchronize returns void).
#![allow(clippy::missing_safety_doc)]

use crate::ze::*;
use crate::zeapi::Ze;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const RELAY_DEADLINE: Duration = Duration::from_secs(3);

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
    // test hook (GGML_SYCL_B50LINK_FAULT_AT=N): the relay treats its N-th job (1-based) as failed; jobs 1-3 are the
    // start-up self-test (N <= 3 makes the self-test fail), so a runtime fault needs N >= 4
    fault_at: AtomicU64,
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

/// true when `ev` completed before the deadline; false at once for a null event or a query error (only
/// NOT_READY keeps polling).
fn query_until(ze: &Ze, ev: Handle, deadline: Instant) -> bool {
    if ev.is_null() {
        return false;
    }
    let mut spins = 0u32;
    loop {
        // SAFETY: a live native event of the engine's D2H copy (kept alive by the C++ side until its H2D completes).
        match unsafe { (ze.event_query_status)(ev) } {
            ZE_RESULT_SUCCESS => return true,
            ZE_RESULT_NOT_READY => {}
            _ => return false,
        }
        if Instant::now() >= deadline {
            return false;
        }
        spins += 1;
        if spins < 2000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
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
        let deadline = t0 + RELAY_DEADLINE;
        let nth = sh.stats.relayed.load(Relaxed) + 1;
        let fault_at = sh.fault_at.load(Relaxed);
        let ok = nth != fault_at
            && query_until(&sh.ze, job.d2h[0], deadline)
            && query_until(&sh.ze, job.d2h[1], deadline);
        let t1 = Instant::now();
        if ok {
            // SAFETY: slot buffers are `bytes` long, nbytes <= bytes (checked in arm); the D2H writes are complete and
            // the previous H2D readers of in_* finished before arm (C++ guard).
            unsafe {
                std::ptr::copy_nonoverlapping(sh.out[1][job.slot] as *const u8, sh.inp[0][job.slot] as *mut u8, job.nbytes);
                std::ptr::copy_nonoverlapping(sh.out[0][job.slot] as *const u8, sh.inp[1][job.slot] as *mut u8, job.nbytes);
            }
        } else {
            // never upload stale staging data: zeros, and the engine fails this context's next graph compute.
            // SAFETY: as above; the uploads of this slot wait on the go events signalled below, and a late D2H
            // writes out_*, not in_*.
            unsafe {
                std::ptr::write_bytes(sh.inp[0][job.slot] as *mut u8, 0, job.nbytes);
                std::ptr::write_bytes(sh.inp[1][job.slot] as *mut u8, 0, job.nbytes);
            }
            sh.err.store(ERR_RELAY, Release);
            let n = sh.stats.timeouts.fetch_add(1, Relaxed) + 1;
            eprintln!("b50link xchg ERROR: exchange {nth} (slot {}) has no data ({}), its uploads carry zeros: \
                       failing the next graph compute, legacy exchange from now on (relay failures: {n})",
                      job.slot,
                      if nth == fault_at { "injected by GGML_SYCL_B50LINK_FAULT_AT" }
                      else if job.d2h[0].is_null() || job.d2h[1].is_null() { "null D2H event" }
                      else { "D2H not complete within the deadline, or an event query error" });
        }
        // SAFETY: go events of this slot, created in new().
        unsafe {
            (sh.ze.event_host_signal)(sh.go[0][job.slot] as Handle);
            (sh.ze.event_host_signal)(sh.go[1][job.slot] as Handle);
        }
        sh.done[job.slot].store(true, Release);
        sh.stats.relayed.fetch_add(1, Relaxed);
        sh.stats.relay_wait_ns.fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        sh.stats.copy_ns.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl Xchg {
    pub fn new(ze: Ze, ctx: [Handle; 2], slots: usize, bytes: usize) -> Result<Box<Xchg>, &'static str> {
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
            fault_at: AtomicU64::new(
                std::env::var("GGML_SYCL_B50LINK_FAULT_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)),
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
            let deadline = Instant::now() + RELAY_DEADLINE + Duration::from_secs(1);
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
        self.sh.stats.timeouts.load(Acquire)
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

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_free(x: *mut Xchg) {
    if x.is_null() {
        return;
    }
    let s = (*x).stats();
    eprintln!("b50link xchg report: posted={} relayed={} timeouts={} arm_waits={} relay_wait_us={} copy_us={} err={}",
              s.posted, s.relayed, s.timeouts, s.arm_waits, s.relay_wait_us, s.copy_us, (*x).err());
    drop(Box::from_raw(x));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::OnceLock;

    // Mock L0: events are u32 cells (1 = signalled); host buffers are leaked vectors.
    fn cells() -> &'static Mutex<HashMap<usize, Arc<AtomicU32>>> {
        static C: OnceLock<Mutex<HashMap<usize, Arc<AtomicU32>>>> = OnceLock::new();
        C.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn cell(h: Handle) -> Arc<AtomicU32> {
        cells().lock().unwrap().get(&(h as usize)).unwrap().clone()
    }
    fn new_cell(v: u32) -> Handle {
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
    unsafe extern "C" fn signal(e: Handle) -> ze_result_t {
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
    fn mock() -> Ze {
        Ze {
            event_pool_create: pool_create, event_pool_destroy: ok1, event_create: ev_create, event_destroy: ok1,
            event_host_synchronize: sync, event_query_status: query, event_host_signal: signal, event_host_reset: reset,
            mem_alloc_host: alloc, mem_free: ok2, cl_append_signal_event: cl2, cl_append_wait_on_events: clw,
            cl_append_event_reset: cl2, cl_create_immediate: clc, cl_append_memory_copy: clm, cl_destroy: ok1,
        }
    }
    fn wait_signalled(e: Handle) -> bool {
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

    #[test]
    fn stuck_d2h_times_out_signals_and_sets_err() {
        let mut x = Xchg::new(mock(), [0x1 as Handle, 0x2 as Handle], 2, 8).unwrap();
        let (s, sl) = x.arm(8).unwrap();
        let (d0, d1) = (new_cell(1), new_cell(0)); // card 1 never completes
        x.post(s, 8, [d0, d1]);
        let end = Instant::now() + RELAY_DEADLINE + Duration::from_secs(2);
        while x.err() == 0 && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(x.err(), ERR_RELAY);
        assert!(wait_signalled(sl.go[0]) && wait_signalled(sl.go[1]), "GPUs must never wait forever");
        assert!(x.arm(8).is_none(), "after an error the engine goes back to legacy");
        assert_eq!(x.stats().timeouts, 1);
        assert_eq!(x.timeouts(), 1);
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
        assert!(!query_until(&ze, std::ptr::null_mut(), t + RELAY_DEADLINE));
        let lost = Ze { event_query_status: query_lost, ..mock() };
        assert!(!query_until(&lost, new_cell(0), t + RELAY_DEADLINE));
        assert!(t.elapsed() < Duration::from_millis(500));
        assert!(query_until(&ze, new_cell(1), t + RELAY_DEADLINE));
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
