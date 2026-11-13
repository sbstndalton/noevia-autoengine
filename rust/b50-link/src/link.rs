//! Step 2a: the event-ordered card-to-card exchange, driven off the enqueue thread. The engine's
//! tensor-split allreduce blocks the enqueue thread on two D2H `.wait()`s per call (~134 per 27B forward
//! pass, ~91% of all host-wait time, measured in step 1). This moves that off the enqueue thread without a
//! cross-device GPU event wait (abort-safe) or any native-command interop (unusable on this toolchain).
//!
//! Per exchange, the ggml-sycl wiring (behind GGML_SYCL_B50LINK=1) does, on each card's in-order queue:
//!   arm(slot)                                  (enqueue thread: host-reset this slot's go events)
//!   D2H out[i] <- src_i                        (sycl memcpy)
//!   host_task depends_on(D2H) { d2h_done(i) }  (SYCL runs it off the enqueue thread when the D2H completes)
//!   H2D dst_i <- in[i], depends_on make_event(go[i])   (waits for the host-signalled go event)
//! and never host-waits. When both cards' host_tasks have fired, `d2h_done` cross-copies the pinned staging
//! (out[1]->in[0], out[0]->in[1]) and host-signals both go events, releasing the two H2Ds. Each card waits
//! only on an event in ITS OWN context; go events are reused (no zeEvent leak, #556).
//!
//! All L0 goes through a stored `Ze` vtable so the ring / both-done logic is unit-tested on the host.
#![allow(clippy::missing_safety_doc)]

use crate::ze::*;
use crate::zeapi::Ze;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

pub const SLOTS: usize = 32;
const RESERVE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Default)]
pub struct Stats {
    pub n_xchg: AtomicU64,
    pub memcpy_ns: AtomicU64,
    pub second_side_late: AtomicU64, // both-done handled by the second host_task (the overlap we want)
    pub watchdog_timeouts: AtomicU64,
}

struct Ctx {
    handle: Handle, // ze_context
    pool: Handle,   // event pool (host-visible) for the go events
    go: [Handle; SLOTS],
    out: [*mut c_void; SLOTS], // D2H destination (this ctx); peer reads it
    in_: [*mut c_void; SLOTS], // H2D source (this ctx); filled by the cross-copy
}
// SAFETY: staging is only touched by the owning queue (parked on go) and the host_task doing the cross-copy;
// never aliased for the same slot at once (the ring + event ordering guarantee it).
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

/// Per-slot exchange state shared with the host_tasks and the watchdog.
#[derive(Default)]
struct Slot {
    done: AtomicU32,       // bit i set when card i's D2H host_task has fired; 3 = both
    nbytes: AtomicUsize,
    armed_ms: AtomicU64,   // ms-since-start when armed, 0 = idle (watchdog deadline reference)
    completing: AtomicBool, // CAS guard so exactly one of {second host_task, watchdog} completes the slot
}

/// A host_task that never fires (or an event that never signals) must not wedge the GPU queue forever: the
/// watchdog force-completes a slot armed longer than this, signalling its go events (result is wrong, but the
/// relay is OFF by default and the self-test gates it on). Chosen >> any real exchange.
const WATCHDOG_DEADLINE_MS: u64 = 3000;

pub struct Link {
    ze: Ze,
    ctx: [Ctx; 2],
    slots: [Slot; SLOTS],
    inflight: AtomicU32,
    bytes: usize,
    next_slot: usize,
    stats: Stats,
    shutdown: std::sync::Arc<AtomicBool>,
    watchdog: Option<std::thread::JoinHandle<()>>,
}

fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn event_pool_desc(count: u32) -> ze_event_pool_desc_t {
    ze_event_pool_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, p_next: std::ptr::null(), flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE, count }
}
fn event_desc(index: u32) -> ze_event_desc_t {
    ze_event_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_DESC, p_next: std::ptr::null(), index, signal: ZE_EVENT_SCOPE_FLAG_HOST, wait: ZE_EVENT_SCOPE_FLAG_HOST }
}

impl Ctx {
    unsafe fn new(ze: &Ze, handle: Handle, device: Handle) -> Result<Ctx, &'static str> {
        let mut c = Ctx { handle, pool: std::ptr::null_mut(), go: [std::ptr::null_mut(); SLOTS], out: [std::ptr::null_mut(); SLOTS], in_: [std::ptr::null_mut(); SLOTS] };
        let pd = event_pool_desc(SLOTS as u32);
        let mut dev = device;
        if (ze.event_pool_create)(handle, &pd, 1, &mut dev, &mut c.pool) != ZE_RESULT_SUCCESS {
            return Err("b50link: zeEventPoolCreate failed");
        }
        for s in 0..SLOTS {
            let ed = event_desc(s as u32);
            if (ze.event_create)(c.pool, &ed, &mut c.go[s]) != ZE_RESULT_SUCCESS {
                return Err("b50link: zeEventCreate failed");
            }
        }
        Ok(c)
    }

    unsafe fn reserve(&mut self, ze: &Ze, nbytes: usize, had: bool) -> Result<(), &'static str> {
        let hd = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
        for s in 0..SLOTS {
            if had {
                if !self.out[s].is_null() {
                    (ze.mem_free)(self.handle, self.out[s]);
                }
                if !self.in_[s].is_null() {
                    (ze.mem_free)(self.handle, self.in_[s]);
                }
            }
            self.out[s] = std::ptr::null_mut();
            self.in_[s] = std::ptr::null_mut();
            if (ze.mem_alloc_host)(self.handle, &hd, nbytes, 64, &mut self.out[s]) != ZE_RESULT_SUCCESS
                || (ze.mem_alloc_host)(self.handle, &hd, nbytes, 64, &mut self.in_[s]) != ZE_RESULT_SUCCESS
            {
                return Err("b50link: zeMemAllocHost(staging) failed");
            }
        }
        Ok(())
    }

    unsafe fn destroy(&mut self, ze: &Ze) {
        for s in 0..SLOTS {
            if !self.go[s].is_null() {
                (ze.event_destroy)(self.go[s]);
            }
            if !self.out[s].is_null() {
                (ze.mem_free)(self.handle, self.out[s]);
            }
            if !self.in_[s].is_null() {
                (ze.mem_free)(self.handle, self.in_[s]);
            }
        }
        if !self.pool.is_null() {
            (ze.event_pool_destroy)(self.pool);
        }
    }
}

impl Link {
    pub fn new(ze: Ze, ctx0: Handle, dev0: Handle, ctx1: Handle, dev1: Handle) -> Result<Box<Link>, &'static str> {
        // SAFETY: handles come from the SYCL L0 interop of the two backend queues.
        let c0 = unsafe { Ctx::new(&ze, ctx0, dev0)? };
        let c1 = unsafe { Ctx::new(&ze, ctx1, dev1)? };
        let mut b = Box::new(Link {
            ze,
            ctx: [c0, c1],
            slots: std::array::from_fn(|_| Slot::default()),
            inflight: AtomicU32::new(0),
            bytes: 0,
            next_slot: 0,
            stats: Stats::default(),
            shutdown: std::sync::Arc::new(AtomicBool::new(false)),
            watchdog: None,
        });
        // The watchdog reads the boxed Link's atomics and signals its events; it is joined in Drop before the
        // handles are destroyed, so the raw pointer stays valid for its whole life.
        let ptr = SendPtr(&*b as *const Link);
        let sd = b.shutdown.clone();
        b.watchdog = Some(
            std::thread::Builder::new()
                .name("b50link-watchdog".into())
                .spawn(move || {
                    let link = ptr;
                    while !sd.load(Acquire) {
                        std::thread::sleep(std::time::Duration::from_millis(250));
                        // SAFETY: the link outlives the watchdog (Drop sets shutdown and joins first).
                        unsafe { (*link.0).watchdog_scan() };
                    }
                })
                .map_err(|_| "b50link: watchdog spawn failed")?,
        );
        Ok(b)
    }

    pub fn reserve(&mut self, nbytes: usize) -> Result<(), &'static str> {
        if nbytes <= self.bytes {
            return Ok(());
        }
        // No host_task may be mid-flight while we free the old staging.
        let end = std::time::Instant::now() + RESERVE_DEADLINE;
        while self.inflight.load(Acquire) != 0 {
            if std::time::Instant::now() > end {
                return Err("b50link: reserve timed out waiting for in-flight exchanges");
            }
            std::thread::yield_now();
        }
        let had = self.bytes != 0;
        // SAFETY: no exchange in flight; reallocating staging for both contexts.
        unsafe {
            self.ctx[0].reserve(&self.ze, nbytes, had)?;
            self.ctx[1].reserve(&self.ze, nbytes, had)?;
        }
        self.bytes = nbytes;
        Ok(())
    }

    /// Take the next ring slot; fill its go events and staging pointers for the C++ wiring. <0 on error.
    pub fn slot(&mut self, nbytes: usize, out: &mut CSlot) -> i32 {
        if nbytes > self.bytes && self.reserve(nbytes).is_err() {
            return -1;
        }
        let s = self.next_slot;
        self.next_slot = (self.next_slot + 1) % SLOTS;
        out.go0 = self.ctx[0].go[s];
        out.go1 = self.ctx[1].go[s];
        out.out0 = self.ctx[0].out[s];
        out.out1 = self.ctx[1].out[s];
        out.in0 = self.ctx[0].in_[s];
        out.in1 = self.ctx[1].in_[s];
        s as i32
    }

    /// Enqueue thread, at the start of an exchange: host-reset this slot's go events and re-arm its counter.
    /// The slot's previous use is drained (ring depth >> pipeline depth), so no host_task races this reset.
    pub fn arm(&self, slot: usize, nbytes: usize) {
        // SAFETY: go handles are live for the link's lifetime.
        unsafe {
            (self.ze.event_host_reset)(self.ctx[0].go[slot]);
            (self.ze.event_host_reset)(self.ctx[1].go[slot]);
        }
        self.slots[slot].nbytes.store(nbytes, Relaxed);
        self.slots[slot].completing.store(false, Relaxed);
        self.slots[slot].done.store(0, Relaxed);
        self.slots[slot].armed_ms.store(now_ms().max(1), Release);
        self.inflight.fetch_add(1, AcqRel);
    }

    /// Called from the host_task that depends on card `side`'s D2H. When both cards have reported, complete.
    pub fn d2h_done(&self, slot: usize, side: u32) {
        let prev = self.slots[slot].done.fetch_or(1 << side, AcqRel);
        if prev | (1 << side) == 3 {
            self.complete(slot, true);
        }
    }

    /// Finish an exchange exactly once (either the second host_task, or the watchdog on timeout): cross-copy
    /// the staging (real only) and host-signal both go events to release the two H2Ds.
    fn complete(&self, slot: usize, real: bool) {
        if self.slots[slot].completing.swap(true, AcqRel) {
            return; // already completed by the other path
        }
        if real {
            self.stats.second_side_late.fetch_add(1, Relaxed);
            let n = self.slots[slot].nbytes.load(Relaxed);
            let t = std::time::Instant::now();
            // SAFETY: both D2Hs are done and both H2Ds are parked on go[slot]; nothing else touches this
            // slot's staging now. Cross copy: card0 receives card1's bytes and vice versa.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ctx[1].out[slot] as *const u8, self.ctx[0].in_[slot] as *mut u8, n);
                std::ptr::copy_nonoverlapping(self.ctx[0].out[slot] as *const u8, self.ctx[1].in_[slot] as *mut u8, n);
            }
            self.stats.memcpy_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        } else {
            self.stats.watchdog_timeouts.fetch_add(1, Relaxed);
        }
        self.slots[slot].armed_ms.store(0, Release);
        // SAFETY: release the two H2Ds (real: with crossed data; watchdog: to unwedge the queue).
        unsafe {
            (self.ze.event_host_signal)(self.ctx[0].go[slot]);
            (self.ze.event_host_signal)(self.ctx[1].go[slot]);
        }
        self.stats.n_xchg.fetch_add(1, Relaxed);
        self.inflight.fetch_sub(1, AcqRel);
    }

    /// Force-complete any slot armed longer than the deadline (a host_task that never fired / an event that
    /// never signalled), so the GPU queue cannot hang forever on the experimental path.
    fn watchdog_scan(&self) {
        let now = now_ms();
        for s in 0..SLOTS {
            let armed = self.slots[s].armed_ms.load(Acquire);
            if armed != 0 && now.saturating_sub(armed) > WATCHDOG_DEADLINE_MS {
                self.complete(s, false);
            }
        }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }
}

/// Raw pointer to the boxed Link for the watchdog thread; valid because Drop joins the thread before the
/// Link is destroyed.
struct SendPtr(*const Link);
// SAFETY: see the field doc; the watchdog only touches atomics and L0 event signalling.
unsafe impl Send for SendPtr {}

impl Drop for Link {
    fn drop(&mut self) {
        // Stop and join the watchdog first, so it cannot touch freed staging/events.
        self.shutdown.store(true, Release);
        if let Some(h) = self.watchdog.take() {
            let _ = h.join();
        }
        // Wait out any in-flight host_task so it does not touch freed staging/events.
        let end = std::time::Instant::now() + RESERVE_DEADLINE;
        while self.inflight.load(Acquire) != 0 && std::time::Instant::now() < end {
            std::thread::yield_now();
        }
        // SAFETY: no exchange in flight (or the deadline passed on a hung device, in which case teardown is
        // happening at process exit anyway).
        unsafe {
            self.ctx[0].destroy(&self.ze);
            self.ctx[1].destroy(&self.ze);
        }
    }
}

// ---------------------------------------------------------------- C ABI

#[repr(C)]
#[derive(Default)]
pub struct CSlot {
    pub go0: Handle,
    pub go1: Handle,
    pub out0: *mut c_void,
    pub out1: *mut c_void,
    pub in0: *mut c_void,
    pub in1: *mut c_void,
}

#[repr(C)]
pub struct CStats {
    pub n_xchg: u64,
    pub memcpy_ns: u64,
    pub second_side_late: u64,
    pub watchdog_timeouts: u64,
}

#[no_mangle]
pub extern "C" fn b50l_link_new(ctx0: Handle, dev0: Handle, ctx1: Handle, dev1: Handle) -> *mut Link {
    let ze = match crate::zeapi::real() {
        Ok(z) => z,
        Err(e) => {
            eprintln!("{e}");
            return std::ptr::null_mut();
        }
    };
    match Link::new(ze, ctx0, dev0, ctx1, dev1) {
        Ok(b) => Box::into_raw(b),
        Err(e) => {
            eprintln!("{e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_link_reserve(link: *mut Link, nbytes: usize) -> i32 {
    link.as_mut().map(|l| l.reserve(nbytes).map(|_| 0).unwrap_or(-1)).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_slot(link: *mut Link, nbytes: usize, out: *mut CSlot) -> i32 {
    match (link.as_mut(), out.as_mut()) {
        (Some(l), Some(o)) => l.slot(nbytes, o),
        _ => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_arm(link: *mut Link, slot: i32, nbytes: usize) {
    if let Some(l) = link.as_ref() {
        if slot >= 0 {
            l.arm(slot as usize, nbytes);
        }
    }
}

/// Called from the host_task of card `side`'s D2H. Must be `extern "C"`: it is invoked through a function
/// pointer from the SYCL host task.
#[no_mangle]
pub unsafe extern "C" fn b50l_d2h_done(link: *mut Link, slot: i32, side: u32) {
    if let Some(l) = link.as_ref() {
        if slot >= 0 && side < 2 {
            l.d2h_done(slot as usize, side);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_link_stats(link: *mut Link, out: *mut CStats) {
    if let (Some(l), Some(o)) = (link.as_ref(), out.as_mut()) {
        let s = l.stats();
        o.n_xchg = s.n_xchg.load(Relaxed);
        o.memcpy_ns = s.memcpy_ns.load(Relaxed);
        o.second_side_late = s.second_side_late.load(Relaxed);
        o.watchdog_timeouts = s.watchdog_timeouts.load(Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_link_free(link: *mut Link) {
    if !link.is_null() {
        drop(Box::from_raw(link));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    // Mock L0: events are u32 cells; host buffers are leaked boxed slices.
    struct Mock {
        ev: Mutex<HashMap<usize, Arc<AtomicU32>>>,
    }
    static MOCK: OnceLock<Mock> = OnceLock::new();
    fn mock() -> &'static Mock {
        MOCK.get_or_init(|| Mock { ev: Mutex::new(HashMap::new()) })
    }
    fn cell(h: Handle) -> Arc<AtomicU32> {
        mock().ev.lock().unwrap().get(&(h as usize)).unwrap().clone()
    }
    static NEXT: AtomicU64 = AtomicU64::new(0x1000);
    unsafe extern "C" fn pool_create(_c: Handle, _d: *const ze_event_pool_desc_t, _n: u32, _dev: *mut Handle, out: *mut Handle) -> ze_result_t {
        *out = NEXT.fetch_add(0x100, Relaxed) as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ev_create(_p: Handle, _d: *const ze_event_desc_t, out: *mut Handle) -> ze_result_t {
        let h = NEXT.fetch_add(1, Relaxed) as Handle;
        mock().ev.lock().unwrap().insert(h as usize, Arc::new(AtomicU32::new(0)));
        *out = h;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn host_signal(e: Handle) -> ze_result_t {
        cell(e).store(1, Release);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn host_reset(e: Handle) -> ze_result_t {
        cell(e).store(0, Release);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn alloc_host(_c: Handle, _d: *const ze_host_mem_alloc_desc_t, n: usize, _a: usize, out: *mut *mut c_void) -> ze_result_t {
        *out = Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut c_void;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ok1(_a: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn free_host(_c: Handle, _p: *mut c_void) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn sync_stub(_e: Handle, _t: u64) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn query_stub(e: Handle) -> ze_result_t {
        (cell(e).load(Acquire) == 0) as ze_result_t
    }
    unsafe extern "C" fn cl2(_a: Handle, _b: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_wait(_a: Handle, _n: u32, _e: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    fn mock_ze() -> Ze {
        Ze {
            event_pool_create: pool_create,
            event_pool_destroy: ok1,
            event_create: ev_create,
            event_destroy: ok1,
            event_host_synchronize: sync_stub,
            event_query_status: query_stub,
            event_host_signal: host_signal,
            event_host_reset: host_reset,
            mem_alloc_host: alloc_host,
            mem_free: free_host,
            cl_append_signal_event: cl2,
            cl_append_wait_on_events: cl_wait,
            cl_append_event_reset: cl2,
            cl_create_immediate: cl_create_imm,
            cl_append_memory_copy: mem_copy_stub,
            cl_destroy: ok1,
        }
    }
    unsafe extern "C" fn cl_create_imm(_c: Handle, _d: Handle, _q: *const ze_command_queue_desc_t, out: *mut Handle) -> ze_result_t {
        *out = 0x9 as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mem_copy_stub(_cl: Handle, _d: *mut c_void, _s: *const c_void, _n: usize, _e: Handle, _nw: u32, _pw: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }

    // Drive many exchanges the way the queues + host_tasks would, from two threads per exchange, and check
    // each card received the other's bytes and both go events ended signalled.
    #[test]
    fn exchange_crosses_and_signals() {
        let mut link = Link::new(mock_ze(), 0x1 as Handle, 0x2 as Handle, 0x3 as Handle, 0x4 as Handle).unwrap();
        link.reserve(8).unwrap();
        let link: &'static mut Link = Box::leak(link);
        for round in 0..SLOTS * 3 {
            let mut cs = CSlot::default();
            let slot = link.slot(8, &mut cs);
            assert!(slot >= 0);
            link.arm(slot as usize, 8);
            let a = (round as u64).to_le_bytes();
            let b = (0xBBBB0000u64 + round as u64).to_le_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), cs.out0 as *mut u8, 8);
                std::ptr::copy_nonoverlapping(b.as_ptr(), cs.out1 as *mut u8, 8);
            }
            // two host_tasks fire d2h_done from different threads
            let lp = link as *const Link as usize;
            let s = slot;
            let h0 = std::thread::spawn(move || unsafe { (*(lp as *const Link)).d2h_done(s as usize, 0) });
            let h1 = std::thread::spawn(move || unsafe { (*(lp as *const Link)).d2h_done(s as usize, 1) });
            h0.join().unwrap();
            h1.join().unwrap();
            assert_eq!(cell(cs.go0).load(Acquire), 1);
            assert_eq!(cell(cs.go1).load(Acquire), 1);
            let (mut g0, mut g1) = ([0u8; 8], [0u8; 8]);
            unsafe {
                std::ptr::copy_nonoverlapping(cs.in0 as *const u8, g0.as_mut_ptr(), 8);
                std::ptr::copy_nonoverlapping(cs.in1 as *const u8, g1.as_mut_ptr(), 8);
            }
            assert_eq!(g0, b, "card0 gets card1's bytes (round {round})");
            assert_eq!(g1, a, "card1 gets card0's bytes (round {round})");
        }
        assert_eq!(link.stats().n_xchg.load(Relaxed), (SLOTS * 3) as u64);
        assert_eq!(link.inflight.load(Acquire), 0);
        unsafe { drop(Box::from_raw(link as *mut Link)) };
    }

    #[test]
    fn reserve_grows() {
        let mut link = Link::new(mock_ze(), 0x11 as Handle, 0x12 as Handle, 0x13 as Handle, 0x14 as Handle).unwrap();
        link.reserve(8).unwrap();
        link.reserve(4096).unwrap();
        let mut cs = CSlot::default();
        assert!(link.slot(4096, &mut cs) >= 0);
        assert!(!cs.out0.is_null() && !cs.in1.is_null());
    }
}
