//! Step 2e: an async pinned-staging upload ring for the SSD expert tier (same device). The tier's current
//! `staging_ring::upload` host-blocks `ev.wait()` on slot reuse; this replaces it so the caller thread never
//! waits and the consuming decode/batch kernel depends on the upload device-side.
//!
//! Per upload, on the ring's own in-order async immediate command list (one copy engine), the ring:
//!   [device-reset the slot's completion event]  (clears the previous use's signal; safe because the ring is
//!      sized >> the tier's upload->consume latency, so the previous use was long consumed)
//!   host or O_DIRECT fill of the pinned slot  (pageable src -> pinned, or pread an fd straight into pinned)
//!   [memcpy pinned -> dst, signalling the slot's completion event]
//! and returns that event. The tier wraps it with `sycl::make_event` and makes the consuming kernel depend on
//! it (same device, same context -> no cross-device wait). `poll`/`wait` cover slot-reuse bookkeeping only.
//!
//! L0 goes through the shared `Ze` vtable; the ring/reuse logic is unit-tested on the host with a mock DMA.
#![allow(clippy::missing_safety_doc)]

use crate::ze::*;
use crate::zeapi::Ze;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

extern "C" {
    fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
}

pub struct Ring {
    ze: Ze,
    ctx: Handle,
    cmdlist: Handle,
    pool: Handle,
    n_slots: u32,
    slot_bytes: usize,
    inner: Mutex<Inner>,
    uploads: AtomicU64,
    reuse_waits: AtomicU64,
    fd_reads: AtomicU64,
}
// SAFETY: all mutable ring state is behind the Mutex; the L0 handles are only used under it.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

struct Inner {
    pinned: Vec<*mut c_void>,
    events: Vec<Handle>, // per-slot completion event; signalled when that slot's DMA completes
    ticket: Vec<u64>,    // current ticket occupying each slot (0 = none)
    next: u32,
    ticket_ctr: u64,
}

fn queue_desc(ordinal: u32) -> ze_command_queue_desc_t {
    ze_command_queue_desc_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        p_next: std::ptr::null(),
        ordinal,
        index: 0,
        flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER, // ordered appends: reset(ev) must precede memcpy(signal ev)
        mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        priority: 0,
    }
}

impl Ring {
    pub fn new(ze: Ze, ctx: Handle, dev: Handle, n_slots: u32, slot_bytes: usize, copy_ordinal: u32) -> Result<Box<Ring>, &'static str> {
        if n_slots == 0 || slot_bytes == 0 {
            return Err("b50link: ring n_slots/slot_bytes must be > 0");
        }
        // SAFETY: handles from the tier's SYCL L0 interop; descriptors are correctly laid out.
        unsafe {
            let qd = queue_desc(copy_ordinal);
            let mut cmdlist = std::ptr::null_mut();
            if (ze.cl_create_immediate)(ctx, dev, &qd, &mut cmdlist) != ZE_RESULT_SUCCESS {
                return Err("b50link: zeCommandListCreateImmediate failed");
            }
            let pd = ze_event_pool_desc_t {
                stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
                p_next: std::ptr::null(),
                flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                count: n_slots,
            };
            let mut pool = std::ptr::null_mut();
            let mut d = dev;
            if (ze.event_pool_create)(ctx, &pd, 1, &mut d, &mut pool) != ZE_RESULT_SUCCESS {
                (ze.cl_destroy)(cmdlist);
                return Err("b50link: zeEventPoolCreate failed");
            }
            let hd = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
            let mut pinned = Vec::with_capacity(n_slots as usize);
            let mut events = Vec::with_capacity(n_slots as usize);
            for s in 0..n_slots {
                let mut p = std::ptr::null_mut();
                let ed = ze_event_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_DESC, p_next: std::ptr::null(), index: s, signal: ZE_EVENT_SCOPE_FLAG_HOST, wait: ZE_EVENT_SCOPE_FLAG_HOST };
                let mut ev = std::ptr::null_mut();
                if (ze.mem_alloc_host)(ctx, &hd, slot_bytes, 4096, &mut p) != ZE_RESULT_SUCCESS
                    || (ze.event_create)(pool, &ed, &mut ev) != ZE_RESULT_SUCCESS
                {
                    // best-effort cleanup
                    for q in &pinned {
                        (ze.mem_free)(ctx, *q);
                    }
                    for e in &events {
                        (ze.event_destroy)(*e);
                    }
                    (ze.event_pool_destroy)(pool);
                    (ze.cl_destroy)(cmdlist);
                    return Err("b50link: ring slot allocation failed");
                }
                pinned.push(p);
                events.push(ev);
            }
            Ok(Box::new(Ring {
                ze,
                ctx,
                cmdlist,
                pool,
                n_slots,
                slot_bytes,
                inner: Mutex::new(Inner { pinned, events, ticket: vec![0; n_slots as usize], next: 0, ticket_ctr: 0 }),
                uploads: AtomicU64::new(0),
                reuse_waits: AtomicU64::new(0),
                fd_reads: AtomicU64::new(0),
            }))
        }
    }

    /// Fill the pinned slot (via `fill`) and DMA it to `dst`, returning the slot's completion event and a
    /// ticket. `fill` copies up to `n` bytes into the slot (host memcpy or pread). <0 ticket on error.
    fn upload_with(&self, dst: *mut c_void, n: usize, out_event: *mut Handle, fill: impl FnOnce(*mut c_void) -> bool) -> i64 {
        if n > self.slot_bytes || dst.is_null() {
            return -1;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.next as usize;
        g.next = (g.next + 1) % self.n_slots;
        // Reuse bookkeeping: the pinned buffer may not be overwritten until its previous DMA has completed.
        if g.ticket[s] != 0 {
            let ev = g.events[s];
            let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
            // SAFETY: ev is this slot's live completion event.
            while unsafe { (self.ze.event_query_status)(ev) } != ZE_RESULT_SUCCESS {
                if std::time::Instant::now() > end {
                    return -2; // a stuck DMA: fail the upload rather than overwrite in-flight staging
                }
                self.reuse_waits.fetch_add(1, Relaxed);
                std::thread::yield_now();
            }
        }
        let pinned = g.pinned[s];
        let ev = g.events[s];
        if !fill(pinned) {
            return -3;
        }
        // SAFETY: own in-order immediate list. Device-reset the slot event (clears the previous use's signal,
        // ordered after the previous DMA), then DMA pinned->dst signalling it. The consuming kernel for the
        // previous use is long done (ring sized >> upload->consume latency), so the reset cannot un-signal a
        // dependency still in use.
        unsafe {
            (self.ze.cl_append_event_reset)(self.cmdlist, ev);
            if (self.ze.cl_append_memory_copy)(self.cmdlist, dst, pinned, n, ev, 0, std::ptr::null_mut()) != ZE_RESULT_SUCCESS {
                return -4;
            }
        }
        g.ticket_ctr += 1;
        let ticket = g.ticket_ctr;
        g.ticket[s] = ticket;
        if !out_event.is_null() {
            // SAFETY: caller's out-param.
            unsafe { *out_event = ev };
        }
        self.uploads.fetch_add(1, Relaxed);
        ticket as i64
    }

    pub fn upload(&self, dst: *mut c_void, src: *const c_void, n: usize, out_event: *mut Handle) -> i64 {
        self.upload_with(dst, n, out_event, |pinned| {
            if src.is_null() {
                return false;
            }
            // SAFETY: pinned has slot_bytes >= n; src is the caller's host buffer of >= n bytes.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, pinned as *mut u8, n) };
            true
        })
    }

    pub fn upload_fd(&self, dst: *mut c_void, fd: i32, off: i64, n: usize, out_event: *mut Handle) -> i64 {
        let r = self.upload_with(dst, n, out_event, |pinned| {
            let mut done = 0usize;
            while done < n {
                // SAFETY: pinned+done has room for n-done bytes.
                let got = unsafe { pread(fd, (pinned as *mut u8).add(done) as *mut c_void, n - done, off + done as i64) };
                if got <= 0 {
                    return false;
                }
                done += got as usize;
            }
            true
        });
        if r >= 0 {
            self.fd_reads.fetch_add(1, Relaxed);
        }
        r
    }

    fn slot_of(&self, ticket: u64) -> usize {
        ((ticket - 1) % self.n_slots as u64) as usize
    }

    /// 1 = the DMA for this ticket has completed (or the slot was already recycled), 0 = pending, -1 = bad.
    pub fn poll(&self, ticket: i64) -> i32 {
        if ticket <= 0 {
            return -1;
        }
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.slot_of(ticket as u64);
        if g.ticket[s] != ticket as u64 {
            return 1; // recycled: a later upload took the slot, so this one is long complete
        }
        let ev = g.events[s];
        drop(g);
        // SAFETY: ev is a live event.
        (unsafe { (self.ze.event_query_status)(ev) } == ZE_RESULT_SUCCESS) as i32
    }

    pub fn wait(&self, ticket: i64, deadline_ns: u64) -> i32 {
        let end = std::time::Instant::now() + std::time::Duration::from_nanos(deadline_ns.max(1));
        loop {
            let p = self.poll(ticket);
            if p != 0 {
                return p;
            }
            if std::time::Instant::now() > end {
                return 0;
            }
            std::thread::yield_now();
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: tear down in reverse; the caller guarantees no upload is in flight at free.
        unsafe {
            for p in &g.pinned {
                (self.ze.mem_free)(self.ctx, *p);
            }
            for e in &g.events {
                (self.ze.event_destroy)(*e);
            }
            (self.ze.event_pool_destroy)(self.pool);
            (self.ze.cl_destroy)(self.cmdlist);
        }
    }
}

// ---------------------------------------------------------------- C ABI

#[repr(C)]
pub struct RingStats {
    pub uploads: u64,
    pub reuse_wait_spins: u64,
    pub fd_reads: u64,
}

#[no_mangle]
pub extern "C" fn b50l_ring_new(ctx: Handle, dev: Handle, n_slots: u32, slot_bytes: usize, copy_ordinal: u32) -> *mut Ring {
    let ze = match crate::zeapi::real() {
        Ok(z) => z,
        Err(e) => {
            eprintln!("{e}");
            return std::ptr::null_mut();
        }
    };
    match Ring::new(ze, ctx, dev, n_slots, slot_bytes, copy_ordinal) {
        Ok(b) => Box::into_raw(b),
        Err(e) => {
            eprintln!("{e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_upload(ring: *mut Ring, dst: *mut c_void, src: *const c_void, n: usize, out_event: *mut Handle) -> i64 {
    match ring.as_ref() {
        Some(r) => r.upload(dst, src, n, out_event),
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_upload_fd(ring: *mut Ring, dst: *mut c_void, fd: i32, off: i64, n: usize, out_event: *mut Handle) -> i64 {
    match ring.as_ref() {
        Some(r) => r.upload_fd(dst, fd, off, n, out_event),
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_poll(ring: *mut Ring, ticket: i64) -> i32 {
    ring.as_ref().map(|r| r.poll(ticket)).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_wait(ring: *mut Ring, ticket: i64, deadline_ns: u64) -> i32 {
    ring.as_ref().map(|r| r.wait(ticket, deadline_ns)).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_stats(ring: *mut Ring, out: *mut RingStats) {
    if let (Some(r), Some(o)) = (ring.as_ref(), out.as_mut()) {
        o.uploads = r.uploads.load(Relaxed);
        o.reuse_wait_spins = r.reuse_waits.load(Relaxed);
        o.fd_reads = r.fd_reads.load(Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn b50l_ring_free(ring: *mut Ring) {
    if !ring.is_null() {
        drop(Box::from_raw(ring));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex as SMutex, OnceLock};

    // Mock L0: the immediate command list executes synchronously -- append_memory_copy does the copy and
    // signals the event at once, so a poll right after an upload reports complete (models a fast DMA). The
    // "device" dst is a host buffer we can read back.
    struct Mock {
        ev: SMutex<HashMap<usize, Arc<std::sync::atomic::AtomicU32>>>,
    }
    static MOCK: OnceLock<Mock> = OnceLock::new();
    fn mock() -> &'static Mock {
        MOCK.get_or_init(|| Mock { ev: SMutex::new(HashMap::new()) })
    }
    fn cell(h: Handle) -> Arc<std::sync::atomic::AtomicU32> {
        mock().ev.lock().unwrap().get(&(h as usize)).unwrap().clone()
    }
    static NEXT: AtomicU64 = AtomicU64::new(0x5000);
    static PENDING_DST: SMutex<Option<(usize, usize, usize)>> = SMutex::new(None); // (dst, src, n) for the next copy

    unsafe extern "C" fn pool_create(_c: Handle, _d: *const ze_event_pool_desc_t, _n: u32, _dev: *mut Handle, out: *mut Handle) -> ze_result_t {
        *out = NEXT.fetch_add(0x100, Relaxed) as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ev_create(_p: Handle, _d: *const ze_event_desc_t, out: *mut Handle) -> ze_result_t {
        let h = NEXT.fetch_add(1, Relaxed) as Handle;
        mock().ev.lock().unwrap().insert(h as usize, Arc::new(std::sync::atomic::AtomicU32::new(0)));
        *out = h;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_create(_c: Handle, _d: Handle, _q: *const ze_command_queue_desc_t, out: *mut Handle) -> ze_result_t {
        *out = NEXT.fetch_add(1, Relaxed) as Handle;
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ev_reset(e: Handle) -> ze_result_t {
        cell(e).store(0, Relaxed);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn ev_query(e: Handle) -> ze_result_t {
        (cell(e).load(Relaxed) == 0) as ze_result_t // 0 = ready(success), nonzero = not ready
    }
    unsafe extern "C" fn mem_copy(_cl: Handle, dst: *mut c_void, src: *const c_void, n: usize, sig: Handle, _nw: u32, _pw: *mut Handle) -> ze_result_t {
        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n); // synchronous "DMA"
        cell(sig).store(1, Relaxed); // signal complete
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
    unsafe extern "C" fn sig_stub(_e: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl2(_a: Handle, _b: Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_wait(_a: Handle, _n: u32, _e: *mut Handle) -> ze_result_t {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn cl_reset_ev(_cl: Handle, e: Handle) -> ze_result_t {
        ev_reset(e)
    }
    fn mock_ze() -> Ze {
        let _ = &PENDING_DST;
        Ze {
            event_pool_create: pool_create,
            event_pool_destroy: ok1,
            event_create: ev_create,
            event_destroy: ok1,
            event_host_synchronize: sync_stub,
            event_query_status: ev_query,
            event_host_signal: sig_stub,
            event_host_reset: ev_reset,
            mem_alloc_host: alloc_host,
            mem_free: free_host,
            cl_append_signal_event: cl2,
            cl_append_wait_on_events: cl_wait,
            cl_append_event_reset: cl_reset_ev,
            cl_create_immediate: cl_create,
            cl_append_memory_copy: mem_copy,
            cl_destroy: ok1,
        }
    }

    #[test]
    fn uploads_cross_and_recycle() {
        let ring = Ring::new(mock_ze(), 0x1 as Handle, 0x2 as Handle, 4, 64, 0).unwrap();
        let mut dsts: Vec<Box<[u8; 16]>> = (0..20).map(|_| Box::new([0u8; 16])).collect();
        for i in 0..20u8 {
            let src = [i; 16];
            let mut ev: Handle = std::ptr::null_mut();
            let dst = dsts[i as usize].as_mut_ptr() as *mut c_void;
            let ticket = ring.upload(dst, src.as_ptr() as *const c_void, 16, &mut ev);
            assert!(ticket > 0, "upload {i} failed: {ticket}");
            assert!(!ev.is_null());
            assert_eq!(ring.poll(ticket), 1, "DMA should be complete (mock is synchronous)");
            assert_eq!(*dsts[i as usize], [i; 16], "dst must get src bytes (upload {i})");
        }
        let mut st = RingStats { uploads: 0, reuse_wait_spins: 0, fd_reads: 0 };
        unsafe { b50l_ring_stats(Box::into_raw(ring) as *mut Ring, &mut st) }; // leaks in test; fine
        assert_eq!(st.uploads, 20);
    }

    #[test]
    fn rejects_oversize_and_null() {
        let ring = Ring::new(mock_ze(), 0x11 as Handle, 0x12 as Handle, 2, 32, 0).unwrap();
        let mut dst = [0u8; 8];
        let mut ev: Handle = std::ptr::null_mut();
        assert!(ring.upload(dst.as_mut_ptr() as *mut c_void, [0u8; 8].as_ptr() as *const c_void, 99, &mut ev) < 0); // > slot_bytes
        assert!(ring.upload(std::ptr::null_mut(), [0u8; 8].as_ptr() as *const c_void, 8, &mut ev) < 0); // null dst
        assert_eq!(ring.poll(0), -1);
    }
}
