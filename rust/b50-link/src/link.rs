//! Step 2a: the event-ordered card-to-card exchange relay. The engine's tensor-split allreduce blocks the
//! enqueue thread on two D2H `.wait()`s per call (~134 per 27B forward pass, ~91% of all host-wait time,
//! measured in step 1). This moves that wait off the enqueue thread.
//!
//! Per exchange, on each card's in-order queue, the C++ side (behind GGML_SYCL_B50LINK=1) enqueues:
//!   D2H out[i] <- src_i ; signal d2h[i] ; wait go[i] ; H2D dst_i <- in[i] ; reset d2h[i], go[i]
//! and never host-waits. A relay thread here waits (host-side, off the enqueue thread) on d2h[0],d2h[1],
//! does the cross host memcpy out[1]->in[0] and out[0]->in[1], then host-signals go[0],go[1]. The GPU bubble
//! shrinks from a host round trip (wake + re-enqueue) to the relay's memcpy, and successive layers' exchanges
//! pipeline through the slot ring. Each card waits only on an event in ITS OWN context (no cross-device GPU
//! event wait -> avoids the cmdlist_hw.inl:3310 abort); event handles are reused, so no zeEvent leak (#556).
//!
//! All L0 goes through a stored `Ze` vtable so the ring/relay logic is unit-tested on the host with a mock.
#![allow(clippy::missing_safety_doc)]

use crate::ze::*;
use crate::zeapi::Ze;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub const SLOTS: usize = 16;
const WAIT_DEADLINE_NS: u64 = 5_000_000_000; // a hung device must fail the exchange, not stall forever

#[derive(Default)]
pub struct Stats {
    pub n_xchg: AtomicU64,
    pub relay_wait_ns: AtomicU64,
    pub relay_memcpy_ns: AtomicU64,
    pub relay_timeouts: AtomicU64,
}

struct Ctx {
    handle: Handle,       // ze_context
    pool_d2h: Handle,     // event pool (host-visible) for d2h events
    pool_go: Handle,      // event pool for go events
    d2h: [Handle; SLOTS], // signalled by GPU after D2H, waited by relay
    go: [Handle; SLOTS],  // signalled by relay, waited by GPU before H2D
    out: [*mut c_void; SLOTS], // D2H destination (this ctx), relay reads
    in_: [*mut c_void; SLOTS], // H2D source (this ctx), relay writes
}

// The staging pointers are only touched by the owning queue (GPU) and the single relay thread; never aliased
// across threads for the same slot at the same time (the ring + event ordering guarantee it).
unsafe impl Send for Ctx {}

struct Job {
    slot: usize,
    nbytes: usize,
    // Current staging pointers for this exchange (captured at slot(), after any realloc). The relay must not
    // snapshot these in RawCtx: reserve() runs after the relay starts and realloc moves them.
    out0: *mut c_void,
    out1: *mut c_void,
    in0: *mut c_void,
    in1: *mut c_void,
}
// SAFETY: the pointers are host staging owned by the link; only the relay touches them per job, while the
// owning queue is parked on this slot's go event.
unsafe impl Send for Job {}

struct Shared {
    q: Mutex<Option<VecDeque<Job>>>, // None = shut down
    cv: Condvar,
}

pub struct Link {
    ze: Ze,
    ctx: [Ctx; 2],
    bytes: usize,          // current staging capacity per buffer
    next_slot: usize,
    shared: Arc<Shared>,
    relay: Option<std::thread::JoinHandle<()>>,
    stats: Arc<Stats>,
}

fn event_pool_desc(count: u32) -> ze_event_pool_desc_t {
    ze_event_pool_desc_t {
        stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        p_next: std::ptr::null(),
        flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
        count,
    }
}

fn event_desc(index: u32) -> ze_event_desc_t {
    ze_event_desc_t {
        stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
        p_next: std::ptr::null(),
        index,
        signal: ZE_EVENT_SCOPE_FLAG_HOST,
        wait: ZE_EVENT_SCOPE_FLAG_HOST,
    }
}

impl Ctx {
    unsafe fn new(ze: &Ze, handle: Handle, device: Handle) -> Result<Ctx, &'static str> {
        let mut c = Ctx {
            handle,
            pool_d2h: std::ptr::null_mut(),
            pool_go: std::ptr::null_mut(),
            d2h: [std::ptr::null_mut(); SLOTS],
            go: [std::ptr::null_mut(); SLOTS],
            out: [std::ptr::null_mut(); SLOTS],
            in_: [std::ptr::null_mut(); SLOTS],
        };
        let pd = event_pool_desc(SLOTS as u32);
        let mut dev = device;
        if (ze.event_pool_create)(handle, &pd, 1, &mut dev, &mut c.pool_d2h) != ZE_RESULT_SUCCESS {
            return Err("b50link: zeEventPoolCreate(d2h) failed");
        }
        if (ze.event_pool_create)(handle, &pd, 1, &mut dev, &mut c.pool_go) != ZE_RESULT_SUCCESS {
            return Err("b50link: zeEventPoolCreate(go) failed");
        }
        for s in 0..SLOTS {
            let ed = event_desc(s as u32);
            if (ze.event_create)(c.pool_d2h, &ed, &mut c.d2h[s]) != ZE_RESULT_SUCCESS
                || (ze.event_create)(c.pool_go, &ed, &mut c.go[s]) != ZE_RESULT_SUCCESS
            {
                return Err("b50link: zeEventCreate failed");
            }
        }
        Ok(c)
    }

    unsafe fn reserve(&mut self, ze: &Ze, nbytes: usize, old: usize) -> Result<(), &'static str> {
        let hd = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
        for s in 0..SLOTS {
            if old != 0 {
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
            if !self.d2h[s].is_null() {
                (ze.event_destroy)(self.d2h[s]);
            }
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
        if !self.pool_d2h.is_null() {
            (ze.event_pool_destroy)(self.pool_d2h);
        }
        if !self.pool_go.is_null() {
            (ze.event_pool_destroy)(self.pool_go);
        }
    }
}

/// Relay body: wait both D2H (host-side), cross-copy, signal both go. One job at a time, FIFO, so a slot's
/// next use (enqueued after this use's reset on the in-order queue) cannot overtake it.
fn relay_loop(ze: Ze, ctx0: RawCtx, ctx1: RawCtx, shared: Arc<Shared>, stats: Arc<Stats>) {
    loop {
        let job = {
            let mut g = shared.q.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match g.as_mut() {
                    None => return,
                    Some(dq) => {
                        if let Some(j) = dq.pop_front() {
                            break j;
                        }
                    }
                }
                g = shared.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };
        let s = job.slot;
        let tw = Instant::now();
        // SAFETY: handles belong to the live link; the relay is joined before the link drops.
        let ok = unsafe {
            (ze.event_host_synchronize)(ctx0.d2h[s], WAIT_DEADLINE_NS) == ZE_RESULT_SUCCESS
                && (ze.event_host_synchronize)(ctx1.d2h[s], WAIT_DEADLINE_NS) == ZE_RESULT_SUCCESS
        };
        stats.relay_wait_ns.fetch_add(tw.elapsed().as_nanos() as u64, Relaxed);
        if !ok {
            stats.relay_timeouts.fetch_add(1, Relaxed);
            // Signal go anyway so the GPU queue is not wedged forever; the result is wrong but the deadline
            // only trips on a hung device, which the gate catches.
            unsafe {
                (ze.event_host_signal)(ctx0.go[s]);
                (ze.event_host_signal)(ctx1.go[s]);
            }
            continue;
        }
        let tm = Instant::now();
        // SAFETY: out1/in0 and out0/in1 are this slot's host staging of `nbytes`; the owning queue is parked
        // on go[s], so no GPU DMA touches them now. Cross copy: card0 gets card1's bytes and vice versa.
        unsafe {
            std::ptr::copy_nonoverlapping(job.out1 as *const u8, job.in0 as *mut u8, job.nbytes);
            std::ptr::copy_nonoverlapping(job.out0 as *const u8, job.in1 as *mut u8, job.nbytes);
        }
        stats.relay_memcpy_ns.fetch_add(tm.elapsed().as_nanos() as u64, Relaxed);
        // SAFETY: host-signal the GPU's go events for this slot.
        unsafe {
            (ze.event_host_signal)(ctx0.go[s]);
            (ze.event_host_signal)(ctx1.go[s]);
        }
        stats.n_xchg.fetch_add(1, Relaxed);
    }
}

/// The per-context events the relay waits on / signals. Stable: created once in Ctx::new and never realloc'd
/// (unlike the staging buffers, which the relay gets per job).
#[derive(Clone, Copy)]
struct RawCtx {
    d2h: [Handle; SLOTS],
    go: [Handle; SLOTS],
}
// SAFETY: event handles are only touched by the relay (joined before the link is destroyed).
unsafe impl Send for RawCtx {}

impl Ctx {
    fn raw(&self) -> RawCtx {
        RawCtx { d2h: self.d2h, go: self.go }
    }
}

impl Link {
    pub fn new(ze: Ze, ctx0: Handle, dev0: Handle, ctx1: Handle, dev1: Handle) -> Result<Box<Link>, &'static str> {
        // SAFETY: handles come from the SYCL L0 interop of the two backend queues.
        let c0 = unsafe { Ctx::new(&ze, ctx0, dev0)? };
        let c1 = unsafe { Ctx::new(&ze, ctx1, dev1)? };
        let shared = Arc::new(Shared { q: Mutex::new(Some(VecDeque::new())), cv: Condvar::new() });
        let stats = Arc::new(Stats::default());
        let (r0, r1) = (c0.raw(), c1.raw());
        let (sh, st, zc) = (shared.clone(), stats.clone(), ze);
        let relay = std::thread::Builder::new()
            .name("b50link-relay".into())
            .spawn(move || relay_loop(zc, r0, r1, sh, st))
            .map_err(|_| "b50link: relay thread spawn failed")?;
        Ok(Box::new(Link {
            ze,
            ctx: [c0, c1],
            bytes: 0,
            next_slot: 0,
            shared,
            relay: Some(relay),
            stats,
        }))
    }

    pub fn reserve(&mut self, nbytes: usize) -> Result<(), &'static str> {
        if nbytes <= self.bytes {
            return Ok(());
        }
        // Drain the relay so no in-flight job references the old buffers, then realloc both contexts.
        self.drain();
        let old = self.bytes;
        // SAFETY: relay drained; reallocating staging for both contexts.
        unsafe {
            self.ctx[0].reserve(&self.ze, nbytes, old)?;
            self.ctx[1].reserve(&self.ze, nbytes, old)?;
        }
        self.bytes = nbytes;
        Ok(())
    }

    fn drain(&self) {
        loop {
            {
                let g = self.shared.q.lock().unwrap_or_else(|e| e.into_inner());
                if g.as_ref().map(|d| d.is_empty()).unwrap_or(true) {
                    break;
                }
            }
            std::thread::yield_now();
        }
    }

    /// Reserve the next ring slot and hand back its events and staging pointers for the C++ wiring.
    pub fn slot(&mut self, nbytes: usize, out: &mut CSlot) -> i32 {
        if nbytes > self.bytes && self.reserve(nbytes).is_err() {
            return -1;
        }
        let s = self.next_slot;
        self.next_slot = (self.next_slot + 1) % SLOTS;
        out.d2h0 = self.ctx[0].d2h[s];
        out.d2h1 = self.ctx[1].d2h[s];
        out.go0 = self.ctx[0].go[s];
        out.go1 = self.ctx[1].go[s];
        out.out0 = self.ctx[0].out[s];
        out.out1 = self.ctx[1].out[s];
        out.in0 = self.ctx[0].in_[s];
        out.in1 = self.ctx[1].in_[s];
        s as i32
    }

    pub fn commit(&self, slot: usize, nbytes: usize) {
        // Staging pointers are stable after reserve() (realloc only under drain, no realloc between a slot()
        // and its commit()), so read the current ones for this slot here.
        let job = Job {
            slot,
            nbytes,
            out0: self.ctx[0].out[slot],
            out1: self.ctx[1].out[slot],
            in0: self.ctx[0].in_[slot],
            in1: self.ctx[1].in_[slot],
        };
        let mut g = self.shared.q.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(dq) = g.as_mut() {
            dq.push_back(job);
            self.shared.cv.notify_one();
        }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        {
            let mut g = self.shared.q.lock().unwrap_or_else(|e| e.into_inner());
            *g = None; // signal shutdown
        }
        self.shared.cv.notify_all();
        if let Some(h) = self.relay.take() {
            let _ = h.join();
        }
        // SAFETY: relay joined; no other thread touches the handles now.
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
    pub d2h0: Handle,
    pub d2h1: Handle,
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
    pub relay_wait_ns: u64,
    pub relay_memcpy_ns: u64,
    pub relay_timeouts: u64,
}

/// Create a relay over the two backends' native L0 (context, device) handles. Returns null on any failure,
/// so the caller stays on the legacy exchange.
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
    match link.as_mut() {
        Some(l) => l.reserve(nbytes).map(|_| 0).unwrap_or(-1),
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_slot(link: *mut Link, nbytes: usize, out: *mut CSlot) -> i32 {
    match (link.as_mut(), out.as_mut()) {
        (Some(l), Some(o)) => l.slot(nbytes, o),
        _ => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_xchg_commit(link: *mut Link, slot: i32, nbytes: usize) {
    if let Some(l) = link.as_ref() {
        if slot >= 0 {
            l.commit(slot as usize, nbytes);
        }
    }
}

/// Append `zeCommandListAppendSignalEvent(cmdlist, event)` to a native L0 command list (from inside the
/// C++ `ext_codeplay_enqueue_native_command`). Uses the real loader directly (hot path, no link needed).
#[no_mangle]
pub unsafe extern "C" fn b50l_append_signal(cmdlist: Handle, event: Handle) -> i32 {
    append(cmdlist, event, 0)
}
#[no_mangle]
pub unsafe extern "C" fn b50l_append_wait(cmdlist: Handle, event: Handle) -> i32 {
    append(cmdlist, event, 1)
}
#[no_mangle]
pub unsafe extern "C" fn b50l_append_reset(cmdlist: Handle, event: Handle) -> i32 {
    append(cmdlist, event, 2)
}

unsafe fn append(cmdlist: Handle, event: Handle, kind: u8) -> i32 {
    use std::sync::OnceLock;
    static ZE: OnceLock<Result<Ze, &'static str>> = OnceLock::new();
    let Ok(ze) = ZE.get_or_init(crate::zeapi::real) else { return -1 };
    let r = match kind {
        0 => (ze.cl_append_signal_event)(cmdlist, event),
        1 => {
            let mut ev = event;
            (ze.cl_append_wait_on_events)(cmdlist, 1, &mut ev)
        }
        _ => (ze.cl_append_event_reset)(cmdlist, event),
    };
    (r == ZE_RESULT_SUCCESS) as i32 - 1 // 0 on success, -1 on failure
}

#[no_mangle]
pub unsafe extern "C" fn b50l_link_stats(link: *mut Link, out: *mut CStats) {
    if let (Some(l), Some(o)) = (link.as_ref(), out.as_mut()) {
        let s = l.stats();
        o.n_xchg = s.n_xchg.load(Relaxed);
        o.relay_wait_ns = s.relay_wait_ns.load(Relaxed);
        o.relay_memcpy_ns = s.relay_memcpy_ns.load(Relaxed);
        o.relay_timeouts = s.relay_timeouts.load(Relaxed);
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
    use std::sync::Mutex as SMutex;

    // Mock L0: events are u32 cells (0 unsignalled, 1 signalled); host buffers are leaked Vecs. The "GPU"
    // is driven by the test thread: it signals d2h after filling out[], then (once go is signalled) runs H2D.
    struct Mock {
        ev: SMutex<HashMap<usize, Arc<std::sync::atomic::AtomicU32>>>,
    }
    static MOCK: OnceLock<Mock> = OnceLock::new();
    use std::sync::OnceLock;
    fn mock() -> &'static Mock {
        MOCK.get_or_init(|| Mock { ev: SMutex::new(HashMap::new()) })
    }
    fn cell(h: Handle) -> Arc<std::sync::atomic::AtomicU32> {
        mock().ev.lock().unwrap().get(&(h as usize)).unwrap().clone()
    }

    static NEXT: AtomicU64 = AtomicU64::new(0x1000);
    unsafe extern "C" fn pool_create(_c: Handle, _d: *const ze_event_pool_desc_t, _n: u32, _dev: *mut Handle, out: *mut Handle) -> ze_result_t {
        *out = NEXT.fetch_add(0x100, Relaxed) as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn event_create(_p: Handle, _d: *const ze_event_desc_t, out: *mut Handle) -> ze_result_t {
        let h = NEXT.fetch_add(1, Relaxed) as Handle;
        mock().ev.lock().unwrap().insert(h as usize, Arc::new(std::sync::atomic::AtomicU32::new(0)));
        *out = h;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn host_sync(e: Handle, _t: u64) -> ze_result_t {
        let c = cell(e);
        let end = Instant::now() + std::time::Duration::from_secs(5);
        while c.load(Relaxed) == 0 {
            if Instant::now() > end {
                return 1;
            }
            std::thread::yield_now();
        }
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn query(e: Handle) -> ze_result_t {
        (cell(e).load(Relaxed) == 0) as ze_result_t // 0 ready, 1 not-ready
    }
    unsafe extern "C" fn signal(e: Handle) -> ze_result_t {
        cell(e).store(1, Relaxed);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn reset(e: Handle) -> ze_result_t {
        cell(e).store(0, Relaxed);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn alloc_host(_c: Handle, _d: *const ze_host_mem_alloc_desc_t, n: usize, _a: usize, out: *mut *mut c_void) -> ze_result_t {
        let v = vec![0u8; n].into_boxed_slice();
        *out = Box::into_raw(v) as *mut c_void;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn free_host(_c: Handle, _p: *mut c_void) -> ze_result_t {
        ZE_RESULT_SUCCESS // leak in the test; fine
    }
    unsafe extern "C" fn ok1(_a: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_sig(_cl: Handle, _e: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_wait(_cl: Handle, _n: u32, _e: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_reset(_cl: Handle, _e: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }

    fn mock_ze() -> Ze {
        Ze {
            event_pool_create: pool_create,
            event_pool_destroy: ok1,
            event_create,
            event_destroy: ok1,
            event_host_synchronize: host_sync,
            event_query_status: query,
            event_host_signal: signal,
            event_host_reset: reset,
            mem_alloc_host: alloc_host,
            mem_free: free_host,
            cl_append_signal_event: cl_sig,
            cl_append_wait_on_events: cl_wait,
            cl_append_event_reset: cl_reset,
        }
    }

    // Drive one exchange the way the GPU queues would, checking the relay crosses the data and signals go.
    #[test]
    fn relay_crosses_and_signals() {
        let mut link = Link::new(mock_ze(), 0x1 as Handle, 0x2 as Handle, 0x3 as Handle, 0x4 as Handle).unwrap();
        link.reserve(8).unwrap();
        for round in 0..SLOTS * 3 {
            let mut cs = CSlot::default();
            let slot = link.slot(8, &mut cs);
            assert!(slot >= 0);
            // GPU side D2H: fill out0/out1 with this card's source, then signal d2h.
            let a = (round as u64).to_le_bytes();
            let b = (0xAAAA0000u64 + round as u64).to_le_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), cs.out0 as *mut u8, 8);
                std::ptr::copy_nonoverlapping(b.as_ptr(), cs.out1 as *mut u8, 8);
            }
            // reset go from any previous use of this slot (device would do this after H2D)
            cell(cs.go0).store(0, Relaxed);
            cell(cs.go1).store(0, Relaxed);
            link.commit(slot as usize, 8);
            cell(cs.d2h0).store(1, Relaxed);
            cell(cs.d2h1).store(1, Relaxed);
            // GPU waits go, then H2D reads in0/in1. Wait for the relay to signal go.
            unsafe { host_sync(cs.go0, 0) };
            unsafe { host_sync(cs.go1, 0) };
            let mut got0 = [0u8; 8];
            let mut got1 = [0u8; 8];
            unsafe {
                std::ptr::copy_nonoverlapping(cs.in0 as *const u8, got0.as_mut_ptr(), 8);
                std::ptr::copy_nonoverlapping(cs.in1 as *const u8, got1.as_mut_ptr(), 8);
            }
            assert_eq!(got0, b, "card0 must receive card1's source (round {round})");
            assert_eq!(got1, a, "card1 must receive card0's source (round {round})");
            // device resets d2h after H2D
            cell(cs.d2h0).store(0, Relaxed);
            cell(cs.d2h1).store(0, Relaxed);
        }
        let s = link.stats();
        assert_eq!(s.n_xchg.load(Relaxed), (SLOTS * 3) as u64);
        assert_eq!(s.relay_timeouts.load(Relaxed), 0);
    }

    #[test]
    fn reserve_grows() {
        let mut link = Link::new(mock_ze(), 0x1 as Handle, 0x2 as Handle, 0x3 as Handle, 0x4 as Handle).unwrap();
        link.reserve(8).unwrap();
        link.reserve(4096).unwrap(); // realloc path
        let mut cs = CSlot::default();
        assert!(link.slot(4096, &mut cs) >= 0);
        assert!(!cs.out0.is_null() && !cs.in1.is_null());
    }
}
