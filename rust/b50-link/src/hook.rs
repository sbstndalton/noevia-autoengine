//! LD_PRELOAD interposers. Two paths reach Level Zero in the engine:
//! - libggml-sycl / libumf link `libze_loader.so.1` directly: our exported `ze*` symbols interpose them;
//! - the UR adapters `dlopen` the loader and `dlsym` every entry point: our `dlsym` returns the wrapper
//!   for the names below when the real symbol lives in libze_loader.
//! `dlsym(RTLD_NEXT, ..)` depends on the caller's return address, so the stub tail-jumps to glibc for
//! that case with the stack untouched. llama_process / llama_decode / the SYCL allreduce entry point mark
//! interval boundaries and time the allreduce.
#![allow(non_snake_case, clippy::missing_safety_doc)]

use crate::trace::{self, *};
use crate::ze::*;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

const RTLD_LAZY: c_int = 1;
const RTLD_NOLOAD: c_int = 4;
const RTLD_NEXT: *mut c_void = -1isize as *mut c_void;

type DlsymFn = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;

static REAL_DLSYM: AtomicUsize = AtomicUsize::new(0);

extern "C" {
    fn dlvsym(h: *mut c_void, name: *const c_char, ver: *const c_char) -> *mut c_void;
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn abort() -> !;
}

#[repr(C)]
struct DlInfo {
    fname: *const c_char,
    fbase: *mut c_void,
    sname: *const c_char,
    saddr: *mut c_void,
}
extern "C" {
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
}

extern "C" fn init_real_dlsym() {
    if REAL_DLSYM.load(Relaxed) != 0 {
        return;
    }
    for ver in [c"GLIBC_2.34", c"GLIBC_2.2.5"] {
        // SAFETY: dlvsym with RTLD_NEXT from this object finds libc's dlsym.
        let p = unsafe { dlvsym(RTLD_NEXT, c"dlsym".as_ptr(), ver.as_ptr()) };
        if !p.is_null() {
            REAL_DLSYM.store(p as usize, Relaxed);
            return;
        }
    }
}

fn real_dlsym() -> DlsymFn {
    if REAL_DLSYM.load(Relaxed) == 0 {
        init_real_dlsym();
    }
    let p = REAL_DLSYM.load(Relaxed);
    if p == 0 {
        // SAFETY: nothing sensible can continue without dlsym.
        unsafe { abort() }
    }
    // SAFETY: p is glibc's dlsym.
    unsafe { std::mem::transmute::<usize, DlsymFn>(p) }
}

/// `dlsym` interposer. RTLD_NEXT goes straight to glibc (return address intact); every other handle is
/// caller-independent and goes through `dlsym_impl`, which tail-returns to the original caller.
#[unsafe(naked)]
#[no_mangle]
pub unsafe extern "C" fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void {
    core::arch::naked_asm!(
        "cmp rdi, -1",
        "je 2f",
        "jmp {imp}",
        "2:",
        "mov rax, qword ptr [rip + {real}]",
        "test rax, rax",
        "jz 3f",
        "jmp rax",
        "3:",
        "push rdi",
        "push rsi",
        "sub rsp, 8",
        "call {init}",
        "add rsp, 8",
        "pop rsi",
        "pop rdi",
        "mov rax, qword ptr [rip + {real}]",
        "jmp rax",
        imp = sym dlsym_impl,
        real = sym REAL_DLSYM,
        init = sym init_real_dlsym,
    )
}

fn in_loader(p: *mut c_void) -> bool {
    let mut i = DlInfo { fname: std::ptr::null(), fbase: std::ptr::null_mut(), sname: std::ptr::null(), saddr: std::ptr::null_mut() };
    // SAFETY: dladdr only reads the loader's maps.
    if unsafe { dladdr(p, &mut i) } == 0 || i.fname.is_null() {
        return false;
    }
    // SAFETY: NUL-terminated path owned by the loader.
    unsafe { CStr::from_ptr(i.fname) }.to_bytes().windows(12).any(|w| w == b"libze_loader")
}

unsafe extern "C" fn dlsym_impl(handle: *mut c_void, name: *const c_char) -> *mut c_void {
    let p = real_dlsym()(handle, name);
    if p.is_null() || name.is_null() {
        return p;
    }
    let n = CStr::from_ptr(name).to_bytes();
    if n.len() < 3 || &n[..2] != b"ze" {
        return p;
    }
    if let Some(&(_, w, slot)) = table().iter().find(|e| e.0.as_bytes() == n) {
        if p as usize == w || !in_loader(p) {
            return p;
        }
        let _ = slot.compare_exchange(0, p as usize, Relaxed, Relaxed);
        if std::env::var_os("B50LINK_DEBUG").is_some() {
            eprintln!("b50link: dlsym {} -> wrapper", String::from_utf8_lossy(n));
        }
        return w as *mut c_void;
    }
    p
}

fn loader_handle() -> *mut c_void {
    // SAFETY: plain dlopen of a system library by soname.
    unsafe {
        let h = dlopen(c"libze_loader.so.1".as_ptr(), RTLD_LAZY | RTLD_NOLOAD);
        if !h.is_null() {
            return h;
        }
        dlopen(c"libze_loader.so.1".as_ptr(), RTLD_LAZY)
    }
}

/// Real loader entry point for `name` (NUL-terminated), cached in `slot`.
fn real_ze(slot: &AtomicUsize, name: &'static str) -> usize {
    let v = slot.load(Relaxed);
    if v != 0 {
        return v;
    }
    // SAFETY: name is NUL-terminated (macro adds it).
    let p = unsafe { real_dlsym()(loader_handle(), name.as_ptr() as *const c_char) };
    if p.is_null() {
        eprintln!("b50link: cannot resolve {}", name.trim_end_matches('\0'));
        // SAFETY: cannot forward the call.
        unsafe { abort() }
    }
    slot.store(p as usize, Relaxed);
    p as usize
}

/// Next definition after this object (libllama / libggml-sycl).
fn real_next(slot: &AtomicUsize, name: &'static str) -> usize {
    let v = slot.load(Relaxed);
    if v != 0 {
        return v;
    }
    // SAFETY: RTLD_NEXT from this object; name NUL-terminated.
    let p = unsafe { real_dlsym()(RTLD_NEXT, name.as_ptr() as *const c_char) };
    if p.is_null() {
        eprintln!("b50link: cannot resolve {}", name.trim_end_matches('\0'));
        // SAFETY: cannot forward the call.
        unsafe { abort() }
    }
    slot.store(p as usize, Relaxed);
    p as usize
}

macro_rules! ze_hooks {
    ($( fn $name:ident ( $($a:ident : $t:ty),* ) => $imp:ident ; )*) => {
        $(
            pub mod $name { pub static REAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0); }
            #[no_mangle]
            pub unsafe extern "C" fn $name($($a: $t),*) -> ze_result_t {
                let f: unsafe extern "C" fn($($t),*) -> ze_result_t =
                    std::mem::transmute(real_ze(&$name::REAL, concat!(stringify!($name), "\0")));
                $imp(f, $($a),*)
            }
        )*
        fn table() -> &'static [(&'static str, usize, &'static AtomicUsize)] {
            static T: OnceLock<Vec<(&'static str, usize, &'static AtomicUsize)>> = OnceLock::new();
            T.get_or_init(|| vec![ $( (stringify!($name), $name as *const () as usize, &$name::REAL) ),* ])
        }
    };
}

ze_hooks! {
    fn zeEventHostSynchronize(ev: Handle, timeout: u64) => h_evsync;
    fn zeCommandListHostSynchronize(cl: Handle, timeout: u64) => h_clsync;
    fn zeFenceHostSynchronize(fe: Handle, timeout: u64) => h_fencesync;
    fn zeCommandQueueSynchronize(q: Handle, timeout: u64) => h_qsync;
    fn zeDeviceSynchronize(d: Handle) => h_devsync;
    fn zeEventQueryStatus(ev: Handle) => h_query;
    fn zeCommandListAppendMemoryCopy(cl: Handle, dst: *mut c_void, src: *const c_void, size: usize, sig: Handle, nw: u32, pw: *mut Handle) => h_copy;
    fn zeCommandListAppendMemoryCopyWithParameters(cl: Handle, dst: *mut c_void, src: *const c_void, size: usize, pnext: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) => h_copy_wp;
    fn zeCommandListAppendMemoryCopyFromContext(cl: Handle, dst: *mut c_void, csrc: Handle, src: *const c_void, size: usize, sig: Handle, nw: u32, pw: *mut Handle) => h_copy_fc;
    fn zeCommandListAppendMemoryCopyRegion(cl: Handle, dst: *mut c_void, dr: *const c_void, dp: u32, dsp: u32, src: *const c_void, sr: *const c_void, sp: u32, ssp: u32, sig: Handle, nw: u32, pw: *mut Handle) => h_copy_region;
    fn zeCommandListAppendLaunchKernel(cl: Handle, k: Handle, gc: *const ze_group_count_t, sig: Handle, nw: u32, pw: *mut Handle) => h_launch;
    fn zeCommandListAppendLaunchKernelWithParameters(cl: Handle, k: Handle, gc: *const ze_group_count_t, pnext: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) => h_launch_wp;
    fn zeCommandListAppendLaunchKernelWithArguments(cl: Handle, k: Handle, gc: ze_group_count_t, gs: ze_group_count_t, args: *mut *mut c_void, pnext: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) => h_launch_wa;
    fn zeCommandListAppendBarrier(cl: Handle, sig: Handle, nw: u32, pw: *mut Handle) => h_barrier;
    fn zeCommandListAppendWaitOnEvents(cl: Handle, n: u32, pe: *mut Handle) => h_waitev;
    fn zeCommandListAppendSignalEvent(cl: Handle, ev: Handle) => h_signal;
    fn zeCommandQueueExecuteCommandLists(q: Handle, n: u32, pl: *mut Handle, fe: Handle) => h_exec;
    fn zeCommandListImmediateAppendCommandListsExp(cl: Handle, n: u32, pl: *mut Handle, sig: Handle, nw: u32, pw: *mut Handle) => h_immapp;
    fn zeCommandListCreate(ctx: Handle, dev: Handle, desc: *const ze_command_list_desc_t, out: *mut Handle) => h_cl_create;
    fn zeCommandListCreateImmediate(ctx: Handle, dev: Handle, desc: *const ze_command_queue_desc_t, out: *mut Handle) => h_cl_create_imm;
    fn zeCommandListDestroy(cl: Handle) => h_cl_destroy;
    fn zeMemAllocDevice(ctx: Handle, desc: *const c_void, size: usize, align: usize, dev: Handle, pp: *mut *mut c_void) => h_alloc_dev;
    fn zeMemAllocHost(ctx: Handle, desc: *const c_void, size: usize, align: usize, pp: *mut *mut c_void) => h_alloc_host;
    fn zeMemAllocShared(ctx: Handle, dd: *const c_void, hd: *const c_void, size: usize, align: usize, dev: Handle, pp: *mut *mut c_void) => h_alloc_shared;
    fn zeMemFree(ctx: Handle, p: *mut c_void) => h_free;
    fn zeMemFreeExt(ctx: Handle, desc: *const c_void, p: *mut c_void) => h_free_ext;
    fn zePhysicalMemCreate(ctx: Handle, dev: Handle, desc: *mut c_void, out: *mut Handle) => h_phys_create;
    fn zeVirtualMemMap(ctx: Handle, p: *const c_void, size: usize, phys: Handle, off: usize, access: u32) => h_vmap;
    fn zeVirtualMemUnmap(ctx: Handle, p: *const c_void, size: usize) => h_vunmap;
    fn zeDriverGetExtensionFunctionAddress(drv: Handle, name: *const c_char, pp: *mut *mut c_void) => h_ext;
}

// ---------------------------------------------------------------- helpers

fn ns_since(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

static PCI_REAL: AtomicUsize = AtomicUsize::new(0);
static QG_REAL: AtomicUsize = AtomicUsize::new(0);

/// (pci bdf, copy-only ordinal mask) of a device, through the real loader.
fn describe(dev: Handle) -> (String, u32) {
    let mut bdf = String::from("?");
    let mut mask = 0u32;
    // SAFETY: real loader entry points with correctly laid-out out-structs.
    unsafe {
        let pci: unsafe extern "C" fn(Handle, *mut ze_pci_ext_properties_t) -> ze_result_t =
            std::mem::transmute(real_ze(&PCI_REAL, "zeDevicePciGetPropertiesExt\0"));
        let mut p: ze_pci_ext_properties_t = std::mem::zeroed();
        p.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        if pci(dev, &mut p) == ZE_RESULT_SUCCESS {
            let a = p.address;
            bdf = format!("{:04x}:{:02x}:{:02x}.{}", a.domain, a.bus, a.device, a.function);
        }
        let qg: unsafe extern "C" fn(Handle, *mut u32, *mut ze_command_queue_group_properties_t) -> ze_result_t =
            std::mem::transmute(real_ze(&QG_REAL, "zeDeviceGetCommandQueueGroupProperties\0"));
        let mut n = 0u32;
        if qg(dev, &mut n, std::ptr::null_mut()) == ZE_RESULT_SUCCESS && n > 0 && n <= 32 {
            let mut v: Vec<ze_command_queue_group_properties_t> = (0..n)
                .map(|_| ze_command_queue_group_properties_t {
                    stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
                    p_next: std::ptr::null_mut(),
                    flags: 0,
                    max_memory_fill_pattern_size: 0,
                    num_queues: 0,
                })
                .collect();
            if qg(dev, &mut n, v.as_mut_ptr()) == ZE_RESULT_SUCCESS {
                for (i, g) in v.iter().enumerate().take(n as usize) {
                    if g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY != 0 && g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE == 0 {
                        mask |= 1 << i;
                    }
                }
            }
        }
    }
    (bdf, mask)
}

fn dev_idx(r: &mut Registry, dev: Handle) -> usize {
    if dev.is_null() {
        return DEVMAX - 1;
    }
    r.dev_index(dev as usize, || describe(dev))
}

fn list_info(cl: Handle) -> Option<ListInfo> {
    reg().list(cl as usize)
}

// ---------------------------------------------------------------- sync

unsafe fn timed_sync(kind: usize, f: impl FnOnce() -> ze_result_t) -> ze_result_t {
    let t = Instant::now();
    let r = f();
    let ns = ns_since(t);
    sync_done(kind, ns);
    if trace::sites_on() && kind != S_EVT_POLL && kind != S_CL_POLL && kind != S_QUERY {
        trace::site(kind, ns);
    }
    r
}

unsafe fn h_evsync(f: unsafe extern "C" fn(Handle, u64) -> ze_result_t, ev: Handle, t: u64) -> ze_result_t {
    if !on() {
        return f(ev, t);
    }
    timed_sync(if t == 0 { S_EVT_POLL } else { S_EVT }, || f(ev, t))
}
unsafe fn h_clsync(f: unsafe extern "C" fn(Handle, u64) -> ze_result_t, cl: Handle, t: u64) -> ze_result_t {
    if !on() {
        return f(cl, t);
    }
    timed_sync(if t == 0 { S_CL_POLL } else { S_CL }, || f(cl, t))
}
unsafe fn h_fencesync(f: unsafe extern "C" fn(Handle, u64) -> ze_result_t, fe: Handle, t: u64) -> ze_result_t {
    if !on() {
        return f(fe, t);
    }
    timed_sync(S_FENCE, || f(fe, t))
}
unsafe fn h_qsync(f: unsafe extern "C" fn(Handle, u64) -> ze_result_t, q: Handle, t: u64) -> ze_result_t {
    if !on() {
        return f(q, t);
    }
    timed_sync(S_QUEUE, || f(q, t))
}
unsafe fn h_devsync(f: unsafe extern "C" fn(Handle) -> ze_result_t, d: Handle) -> ze_result_t {
    if !on() {
        return f(d);
    }
    timed_sync(S_DEVICE, || f(d))
}
unsafe fn h_query(f: unsafe extern "C" fn(Handle) -> ze_result_t, ev: Handle) -> ze_result_t {
    if !on() {
        return f(ev);
    }
    let t = Instant::now();
    let r = f(ev);
    sync_done(S_QUERY, ns_since(t));
    r
}

// ---------------------------------------------------------------- copies and ops

fn after_append(li: Option<ListInfo>, ns: u64) {
    if let Some(l) = li {
        if l.sync {
            sync_done(S_SYNCLIST, ns);
            if trace::sites_on() {
                trace::site(S_SYNCLIST, ns);
            }
        }
    }
}

fn copy_account(cl: Handle, dst: usize, src: usize, size: usize, call: impl FnOnce() -> ze_result_t) -> ze_result_t {
    let (li, class) = {
        let r = reg();
        (r.list(cl as usize), classify(r.kind_of(dst), r.kind_of(src)))
    };
    let t = Instant::now();
    let res = call();
    let ns = ns_since(t);
    let dev = li.map(|l| l.dev).unwrap_or(DEVMAX - 1);
    copy_done(class, dev, size as u64, ns);
    if li.map(|l| l.copy_only).unwrap_or(false) {
        op(O_COPY_BCS, dev);
    }
    after_append(li, ns);
    res
}

type CopyFn = unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, Handle, u32, *mut Handle) -> ze_result_t;
unsafe fn h_copy(f: CopyFn, cl: Handle, dst: *mut c_void, src: *const c_void, size: usize, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, dst, src, size, sig, nw, pw);
    }
    copy_account(cl, dst as usize, src as usize, size, || f(cl, dst, src, size, sig, nw, pw))
}
type CopyWpFn = unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, *const c_void, Handle, u32, *mut Handle) -> ze_result_t;
unsafe fn h_copy_wp(f: CopyWpFn, cl: Handle, dst: *mut c_void, src: *const c_void, size: usize, pn: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, dst, src, size, pn, sig, nw, pw);
    }
    copy_account(cl, dst as usize, src as usize, size, || f(cl, dst, src, size, pn, sig, nw, pw))
}
type CopyFcFn = unsafe extern "C" fn(Handle, *mut c_void, Handle, *const c_void, usize, Handle, u32, *mut Handle) -> ze_result_t;
unsafe fn h_copy_fc(f: CopyFcFn, cl: Handle, dst: *mut c_void, cs: Handle, src: *const c_void, size: usize, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, dst, cs, src, size, sig, nw, pw);
    }
    copy_account(cl, dst as usize, src as usize, size, || f(cl, dst, cs, src, size, sig, nw, pw))
}
type CopyRegFn = unsafe extern "C" fn(Handle, *mut c_void, *const c_void, u32, u32, *const c_void, *const c_void, u32, u32, Handle, u32, *mut Handle) -> ze_result_t;
#[allow(clippy::too_many_arguments)]
unsafe fn h_copy_region(f: CopyRegFn, cl: Handle, dst: *mut c_void, dr: *const c_void, dp: u32, dsp: u32, src: *const c_void, sr: *const c_void, sp: u32, ssp: u32, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, dst, dr, dp, dsp, src, sr, sp, ssp, sig, nw, pw);
    }
    copy_account(cl, dst as usize, src as usize, 0, || f(cl, dst, dr, dp, dsp, src, sr, sp, ssp, sig, nw, pw))
}

fn op_account(cl: Handle, kind: usize, call: impl FnOnce() -> ze_result_t) -> ze_result_t {
    let li = list_info(cl);
    let t = Instant::now();
    let r = call();
    let ns = ns_since(t);
    op(kind, li.map(|l| l.dev).unwrap_or(DEVMAX - 1));
    after_append(li, ns);
    r
}

type LaunchFn = unsafe extern "C" fn(Handle, Handle, *const ze_group_count_t, Handle, u32, *mut Handle) -> ze_result_t;
unsafe fn h_launch(f: LaunchFn, cl: Handle, k: Handle, gc: *const ze_group_count_t, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, k, gc, sig, nw, pw);
    }
    op_account(cl, O_LAUNCH, || f(cl, k, gc, sig, nw, pw))
}
type LaunchWpFn = unsafe extern "C" fn(Handle, Handle, *const ze_group_count_t, *const c_void, Handle, u32, *mut Handle) -> ze_result_t;
unsafe fn h_launch_wp(f: LaunchWpFn, cl: Handle, k: Handle, gc: *const ze_group_count_t, pn: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, k, gc, pn, sig, nw, pw);
    }
    op_account(cl, O_LAUNCH, || f(cl, k, gc, pn, sig, nw, pw))
}
type LaunchWaFn = unsafe extern "C" fn(Handle, Handle, ze_group_count_t, ze_group_count_t, *mut *mut c_void, *const c_void, Handle, u32, *mut Handle) -> ze_result_t;
#[allow(clippy::too_many_arguments)]
unsafe fn h_launch_wa(f: LaunchWaFn, cl: Handle, k: Handle, gc: ze_group_count_t, gs: ze_group_count_t, a: *mut *mut c_void, pn: *const c_void, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, k, gc, gs, a, pn, sig, nw, pw);
    }
    op_account(cl, O_LAUNCH, || f(cl, k, gc, gs, a, pn, sig, nw, pw))
}
unsafe fn h_barrier(f: unsafe extern "C" fn(Handle, Handle, u32, *mut Handle) -> ze_result_t, cl: Handle, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, sig, nw, pw);
    }
    op_account(cl, O_BARRIER, || f(cl, sig, nw, pw))
}
unsafe fn h_waitev(f: unsafe extern "C" fn(Handle, u32, *mut Handle) -> ze_result_t, cl: Handle, n: u32, pe: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, n, pe);
    }
    op_account(cl, O_WAITEV, || f(cl, n, pe))
}
unsafe fn h_signal(f: unsafe extern "C" fn(Handle, Handle) -> ze_result_t, cl: Handle, ev: Handle) -> ze_result_t {
    if !on() {
        return f(cl, ev);
    }
    op_account(cl, O_SIGNAL, || f(cl, ev))
}
unsafe fn h_exec(f: unsafe extern "C" fn(Handle, u32, *mut Handle, Handle) -> ze_result_t, q: Handle, n: u32, pl: *mut Handle, fe: Handle) -> ze_result_t {
    if on() {
        misc(M_EXEC, 1);
    }
    f(q, n, pl, fe)
}
unsafe fn h_immapp(f: unsafe extern "C" fn(Handle, u32, *mut Handle, Handle, u32, *mut Handle) -> ze_result_t, cl: Handle, n: u32, pl: *mut Handle, sig: Handle, nw: u32, pw: *mut Handle) -> ze_result_t {
    if !on() {
        return f(cl, n, pl, sig, nw, pw);
    }
    misc(M_IMMAPP, 1);
    let li = list_info(cl);
    let t = Instant::now();
    let r = f(cl, n, pl, sig, nw, pw);
    after_append(li, ns_since(t));
    r
}

// ---------------------------------------------------------------- object registry
// Registration runs even with tracing off is unnecessary; it is gated on on() like the rest.

unsafe fn h_cl_create(f: unsafe extern "C" fn(Handle, Handle, *const ze_command_list_desc_t, *mut Handle) -> ze_result_t, ctx: Handle, dev: Handle, desc: *const ze_command_list_desc_t, out: *mut Handle) -> ze_result_t {
    let r = f(ctx, dev, desc, out);
    if on() && r == ZE_RESULT_SUCCESS && !out.is_null() {
        let ord = if desc.is_null() { 0 } else { (*desc).command_queue_group_ordinal };
        let mut g = reg();
        let d = dev_idx(&mut g, dev);
        let copy_only = ord < 32 && g.copy_mask(d) & (1 << ord) != 0;
        g.add_list(*out as usize, ListInfo { dev: d, ordinal: ord, immediate: false, sync: false, copy_only });
    }
    r
}
unsafe fn h_cl_create_imm(f: unsafe extern "C" fn(Handle, Handle, *const ze_command_queue_desc_t, *mut Handle) -> ze_result_t, ctx: Handle, dev: Handle, desc: *const ze_command_queue_desc_t, out: *mut Handle) -> ze_result_t {
    let r = f(ctx, dev, desc, out);
    if on() && r == ZE_RESULT_SUCCESS && !out.is_null() {
        let (ord, mode) = if desc.is_null() { (0, 0) } else { ((*desc).ordinal, (*desc).mode) };
        let mut g = reg();
        let d = dev_idx(&mut g, dev);
        let copy_only = ord < 32 && g.copy_mask(d) & (1 << ord) != 0;
        g.add_list(*out as usize, ListInfo { dev: d, ordinal: ord, immediate: true, sync: mode == ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, copy_only });
    }
    r
}
unsafe fn h_cl_destroy(f: unsafe extern "C" fn(Handle) -> ze_result_t, cl: Handle) -> ze_result_t {
    if on() {
        reg().del_list(cl as usize);
    }
    f(cl)
}
type AllocDevFn = unsafe extern "C" fn(Handle, *const c_void, usize, usize, Handle, *mut *mut c_void) -> ze_result_t;
unsafe fn h_alloc_dev(f: AllocDevFn, ctx: Handle, desc: *const c_void, size: usize, al: usize, dev: Handle, pp: *mut *mut c_void) -> ze_result_t {
    let r = f(ctx, desc, size, al, dev, pp);
    if on() && r == ZE_RESULT_SUCCESS && !pp.is_null() {
        misc(M_MEMALLOC, 1);
        let mut g = reg();
        let d = dev_idx(&mut g, dev);
        g.add_alloc(*pp as usize, size, K_DEV | d as u8);
    }
    r
}
unsafe fn h_alloc_host(f: unsafe extern "C" fn(Handle, *const c_void, usize, usize, *mut *mut c_void) -> ze_result_t, ctx: Handle, desc: *const c_void, size: usize, al: usize, pp: *mut *mut c_void) -> ze_result_t {
    let r = f(ctx, desc, size, al, pp);
    if on() && r == ZE_RESULT_SUCCESS && !pp.is_null() {
        misc(M_MEMALLOC, 1);
        reg().add_alloc(*pp as usize, size, K_PINNED);
    }
    r
}
type AllocSharedFn = unsafe extern "C" fn(Handle, *const c_void, *const c_void, usize, usize, Handle, *mut *mut c_void) -> ze_result_t;
#[allow(clippy::too_many_arguments)]
unsafe fn h_alloc_shared(f: AllocSharedFn, ctx: Handle, dd: *const c_void, hd: *const c_void, size: usize, al: usize, dev: Handle, pp: *mut *mut c_void) -> ze_result_t {
    let r = f(ctx, dd, hd, size, al, dev, pp);
    if on() && r == ZE_RESULT_SUCCESS && !pp.is_null() {
        misc(M_MEMALLOC, 1);
        let mut g = reg();
        let d = dev_idx(&mut g, dev);
        g.add_alloc(*pp as usize, size, K_SHARED | d as u8);
    }
    r
}
unsafe fn h_free(f: unsafe extern "C" fn(Handle, *mut c_void) -> ze_result_t, ctx: Handle, p: *mut c_void) -> ze_result_t {
    if on() {
        reg().free_alloc(p as usize);
    }
    f(ctx, p)
}
unsafe fn h_free_ext(f: unsafe extern "C" fn(Handle, *const c_void, *mut c_void) -> ze_result_t, ctx: Handle, d: *const c_void, p: *mut c_void) -> ze_result_t {
    if on() {
        reg().free_alloc(p as usize);
    }
    f(ctx, d, p)
}
unsafe fn h_phys_create(f: unsafe extern "C" fn(Handle, Handle, *mut c_void, *mut Handle) -> ze_result_t, ctx: Handle, dev: Handle, desc: *mut c_void, out: *mut Handle) -> ze_result_t {
    let r = f(ctx, dev, desc, out);
    if on() && r == ZE_RESULT_SUCCESS && !out.is_null() {
        let mut g = reg();
        let d = dev_idx(&mut g, dev);
        g.add_phys(*out as usize, d);
    }
    r
}
type VmapFn = unsafe extern "C" fn(Handle, *const c_void, usize, Handle, usize, u32) -> ze_result_t;
unsafe fn h_vmap(f: VmapFn, ctx: Handle, p: *const c_void, size: usize, phys: Handle, off: usize, acc: u32) -> ze_result_t {
    let r = f(ctx, p, size, phys, off, acc);
    if on() && r == ZE_RESULT_SUCCESS {
        let mut g = reg();
        let d = g.phys_dev(phys as usize).unwrap_or((DEVMAX - 1) as u8);
        g.add_alloc(p as usize, size, K_DEV | d);
    }
    r
}
unsafe fn h_vunmap(f: unsafe extern "C" fn(Handle, *const c_void, usize) -> ze_result_t, ctx: Handle, p: *const c_void, size: usize) -> ze_result_t {
    if on() {
        reg().free_range(p as usize, size);
    }
    f(ctx, p, size)
}
unsafe fn h_ext(f: unsafe extern "C" fn(Handle, *const c_char, *mut *mut c_void) -> ze_result_t, drv: Handle, name: *const c_char, pp: *mut *mut c_void) -> ze_result_t {
    if on() && !name.is_null() {
        reg().note_ext(&CStr::from_ptr(name).to_string_lossy());
    }
    f(drv, name, pp)
}

// ---------------------------------------------------------------- llama / ggml boundaries

#[repr(C)]
pub struct LlamaBatch {
    pub n_tokens: i32,
    pub token: *mut i32,
    pub embd: *mut f32,
    pub pos: *mut i32,
    pub n_seq_id: *mut i32,
    pub seq_id: *mut *mut i32,
    pub logits: *mut i8,
}

static LLAMA_PROCESS: AtomicUsize = AtomicUsize::new(0);
static LLAMA_DECODE: AtomicUsize = AtomicUsize::new(0);
static ALLREDUCE: AtomicUsize = AtomicUsize::new(0);

fn pass<R>(ctx: *mut c_void, call: impl FnOnce() -> R) -> R {
    if !on() {
        return call();
    }
    let id = reg().ctx_id(ctx as usize) as i64;
    boundary(id);
    let t = Instant::now();
    let r = call();
    misc(M_DEC_N, 1);
    misc(M_DEC_NS, ns_since(t));
    r
}

#[no_mangle]
pub unsafe extern "C" fn llama_process(ctx: *mut c_void, ty: c_int, batch: *mut c_void) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> i32 = std::mem::transmute(real_next(&LLAMA_PROCESS, "llama_process\0"));
    pass(ctx, || f(ctx, ty, batch))
}

#[no_mangle]
pub unsafe extern "C" fn llama_decode(ctx: *mut c_void, batch: LlamaBatch) -> i32 {
    let f: unsafe extern "C" fn(*mut c_void, LlamaBatch) -> i32 = std::mem::transmute(real_next(&LLAMA_DECODE, "llama_decode\0"));
    pass(ctx, || f(ctx, batch))
}

#[no_mangle]
pub unsafe extern "C" fn ggml_backend_sycl_comm_allreduce_tensor(comm: *mut c_void, tensors: *mut *mut c_void) -> bool {
    let f: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> bool =
        std::mem::transmute(real_next(&ALLREDUCE, "ggml_backend_sycl_comm_allreduce_tensor\0"));
    if !on() {
        return f(comm, tensors);
    }
    let t = Instant::now();
    let r = f(comm, tensors);
    misc(M_ALLRED_N, 1);
    misc(M_ALLRED_NS, ns_since(t));
    r
}
