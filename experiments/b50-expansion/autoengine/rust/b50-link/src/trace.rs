//! Stage 0 accounting: counters for host waits, copies (by direction and engine device), launches and
//! submissions, cut into intervals at every `llama_process` / `llama_decode` entry, written as JSON lines.
//!
//! Env (read once): `B50LINK_TRACE=1` turns accounting on (otherwise the hooks only forward),
//! `B50LINK_OUT=<dir>` (default `/tmp`), `B50LINK_SITES=1` adds call-site backtraces for blocking waits.
//! A file `<dir>/mark` (content = label) is consumed by the writer thread: it closes the current interval
//! and writes `{"mark": label, ...}`, so a harness can bracket requests.
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const DEVMAX: usize = 4;

// ---- sync kinds (n, ns each) ----
pub const S_EVT: usize = 0; // zeEventHostSynchronize, timeout != 0
pub const S_EVT_POLL: usize = 1; // zeEventHostSynchronize, timeout == 0
pub const S_CL: usize = 2; // zeCommandListHostSynchronize, timeout != 0
pub const S_CL_POLL: usize = 3;
pub const S_FENCE: usize = 4;
pub const S_QUEUE: usize = 5;
pub const S_DEVICE: usize = 6;
pub const S_QUERY: usize = 7; // zeEventQueryStatus (non-blocking)
pub const S_SYNCLIST: usize = 8; // any append on a SYNCHRONOUS immediate list (blocks until done)
pub const NSYNC: usize = 9;
const SYNC_NAMES: [&str; NSYNC] =
    ["evt", "evt_poll", "cl", "cl_poll", "fence", "queue", "device", "query", "synclist"];

// ---- copy classes ----
pub const C_H2D_PIN: usize = 0;
pub const C_H2D_PAGE: usize = 1;
pub const C_D2H_PIN: usize = 2;
pub const C_D2H_PAGE: usize = 3;
pub const C_D2D_SAME: usize = 4;
pub const C_D2D_PEER: usize = 5;
pub const C_H2H: usize = 6;
pub const C_OTHER: usize = 7;
pub const NCOPY: usize = 8;
const COPY_NAMES: [&str; NCOPY] = ["h2d_pin", "h2d_page", "d2h_pin", "d2h_page", "d2d_same", "d2d_peer", "h2h", "other"];

// ---- per-device op kinds ----
pub const O_LAUNCH: usize = 0;
pub const O_BARRIER: usize = 1;
pub const O_WAITEV: usize = 2;
pub const O_SIGNAL: usize = 3;
pub const O_COPY_BCS: usize = 4; // copies appended to a copy-only engine list
pub const NOP: usize = 5;
const OP_NAMES: [&str; NOP] = ["launch", "barrier", "waitev", "signal", "copy_bcs"];

// ---- misc ----
pub const M_EXEC: usize = 0; // zeCommandQueueExecuteCommandLists
pub const M_IMMAPP: usize = 1; // zeCommandListImmediateAppendCommandListsExp
pub const M_ALLRED_N: usize = 2;
pub const M_ALLRED_NS: usize = 3;
pub const M_DEC_N: usize = 4;
pub const M_DEC_NS: usize = 5;
pub const M_MEMALLOC: usize = 6;
pub const NMISC: usize = 7;
const MISC_NAMES: [&str; NMISC] = ["exec", "imm_append", "allreduce_n", "allreduce_ns", "dec_n", "dec_ns", "memalloc"];

const OFF_SYNC: usize = 0; // [NSYNC][2]
const OFF_COPY: usize = OFF_SYNC + NSYNC * 2; // [NCOPY][DEVMAX][3] n, bytes, ns
const OFF_OP: usize = OFF_COPY + NCOPY * DEVMAX * 3; // [NOP][DEVMAX]
const OFF_MISC: usize = OFF_OP + NOP * DEVMAX;
pub const NCTR: usize = OFF_MISC + NMISC;

static CTR: [AtomicU64; NCTR] = [const { AtomicU64::new(0) }; NCTR];
static ON: AtomicU8 = AtomicU8::new(2); // 2 = not read yet
static SITES_ON: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn on() -> bool {
    match ON.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let v = std::env::var("B50LINK_TRACE").map(|s| s != "0" && !s.is_empty()).unwrap_or(false);
            SITES_ON.store(std::env::var("B50LINK_SITES").map(|s| s == "1").unwrap_or(false), Relaxed);
            ON.store(v as u8, Relaxed);
            if v {
                init();
            }
            v
        }
    }
}

#[inline]
fn add(i: usize, v: u64) {
    CTR[i].fetch_add(v, Relaxed);
}

pub fn sync_done(kind: usize, ns: u64) {
    add(OFF_SYNC + kind * 2, 1);
    add(OFF_SYNC + kind * 2 + 1, ns);
}

pub fn copy_done(class: usize, dev: usize, bytes: u64, ns: u64) {
    let b = OFF_COPY + (class * DEVMAX + dev.min(DEVMAX - 1)) * 3;
    add(b, 1);
    add(b + 1, bytes);
    add(b + 2, ns);
}

pub fn op(kind: usize, dev: usize) {
    add(OFF_OP + kind * DEVMAX + dev.min(DEVMAX - 1), 1);
}

pub fn misc(kind: usize, v: u64) {
    add(OFF_MISC + kind, v);
}

pub fn snapshot() -> Vec<u64> {
    CTR.iter().map(|c| c.load(Relaxed)).collect()
}

/// Name of every counter, in index order (used by the writer and by tests).
pub fn counter_names() -> Vec<String> {
    let mut v = Vec::with_capacity(NCTR);
    for s in SYNC_NAMES {
        v.push(format!("s_{s}_n"));
        v.push(format!("s_{s}_ns"));
    }
    for c in COPY_NAMES {
        for d in 0..DEVMAX {
            v.push(format!("c_{c}_d{d}_n"));
            v.push(format!("c_{c}_d{d}_b"));
            v.push(format!("c_{c}_d{d}_ns"));
        }
    }
    for o in OP_NAMES {
        for d in 0..DEVMAX {
            v.push(format!("o_{o}_d{d}"));
        }
    }
    for m in MISC_NAMES {
        v.push(format!("m_{m}"));
    }
    debug_assert_eq!(v.len(), NCTR);
    v
}

// ---------------------------------------------------------------- registry

/// Memory kind byte: 0 = unknown/pageable host, 1 = pinned host (zeMemAllocHost), 0x10|d device d, 0x20|d shared d.
pub const K_PAGEABLE: u8 = 0;
pub const K_PINNED: u8 = 1;
pub const K_DEV: u8 = 0x10;
pub const K_SHARED: u8 = 0x20;

#[derive(Clone, Copy, Debug)]
pub struct ListInfo {
    pub dev: usize,
    pub ordinal: u32,
    pub immediate: bool,
    pub sync: bool,
    pub copy_only: bool,
}

#[derive(Default)]
pub struct Registry {
    allocs: BTreeMap<usize, (usize, u8)>,
    lists: HashMap<usize, ListInfo>,
    devs: Vec<(usize, String, u32)>, // handle, pci bdf, copy-only ordinal bitmask
    phys: HashMap<usize, u8>,
    ctxs: Vec<usize>, // llama contexts, first-seen order
    ext_names: Vec<String>,
}

pub fn reg() -> std::sync::MutexGuard<'static, Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Registry::default())).lock().unwrap_or_else(|e| e.into_inner())
}

impl Registry {
    /// Index of a device handle; `describe` is called once for a new device and returns (bdf, copy-only mask).
    pub fn dev_index(&mut self, h: usize, describe: impl FnOnce() -> (String, u32)) -> usize {
        if let Some(i) = self.devs.iter().position(|d| d.0 == h) {
            return i;
        }
        let (bdf, mask) = describe();
        self.devs.push((h, bdf, mask));
        self.devs.len() - 1
    }
    pub fn copy_mask(&self, dev: usize) -> u32 {
        self.devs.get(dev).map(|d| d.2).unwrap_or(0)
    }
    pub fn add_alloc(&mut self, base: usize, len: usize, kind: u8) {
        if base != 0 && len != 0 {
            self.allocs.insert(base, (len, kind));
        }
    }
    pub fn free_alloc(&mut self, base: usize) {
        self.allocs.remove(&base);
    }
    pub fn free_range(&mut self, base: usize, len: usize) {
        let keys: Vec<usize> = self.allocs.range(base..base.saturating_add(len)).map(|(k, _)| *k).collect();
        for k in keys {
            self.allocs.remove(&k);
        }
    }
    pub fn kind_of(&self, p: usize) -> u8 {
        match self.allocs.range(..=p).next_back() {
            Some((b, (l, k))) if p < b + l => *k,
            _ => K_PAGEABLE,
        }
    }
    pub fn add_phys(&mut self, h: usize, dev: usize) {
        self.phys.insert(h, dev as u8);
    }
    pub fn phys_dev(&self, h: usize) -> Option<u8> {
        self.phys.get(&h).copied()
    }
    pub fn add_list(&mut self, h: usize, info: ListInfo) {
        self.lists.insert(h, info);
    }
    pub fn del_list(&mut self, h: usize) {
        self.lists.remove(&h);
    }
    pub fn list(&self, h: usize) -> Option<ListInfo> {
        self.lists.get(&h).copied()
    }
    pub fn ctx_id(&mut self, c: usize) -> usize {
        if let Some(i) = self.ctxs.iter().position(|x| *x == c) {
            return i;
        }
        self.ctxs.push(c);
        self.ctxs.len() - 1
    }
    pub fn note_ext(&mut self, name: &str) {
        if !self.ext_names.iter().any(|n| n == name) {
            self.ext_names.push(name.to_string());
        }
    }
}

/// Copy class from (dst kind, src kind, engine device).
pub fn classify(dst: u8, src: u8) -> usize {
    let host = |k: u8| k == K_PAGEABLE || k == K_PINNED;
    let dev = |k: u8| k & 0xf0 == K_DEV;
    match (host(dst), host(src)) {
        (false, true) if dev(dst) => {
            if src == K_PINNED {
                C_H2D_PIN
            } else {
                C_H2D_PAGE
            }
        }
        (true, false) if dev(src) => {
            if dst == K_PINNED {
                C_D2H_PIN
            } else {
                C_D2H_PAGE
            }
        }
        (false, false) if dev(dst) && dev(src) => {
            if dst == src {
                C_D2D_SAME
            } else {
                C_D2D_PEER
            }
        }
        (true, true) => C_H2H,
        _ => C_OTHER,
    }
}

// ---------------------------------------------------------------- intervals and output

struct Iv {
    seq: u64,
    start: Instant,
    ctx: i64,
    snap: Vec<u64>,
}

struct Out {
    lines: Vec<String>,
    iv: Option<Iv>,
}

fn t0() -> Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    *T0.get_or_init(Instant::now)
}

fn out() -> std::sync::MutexGuard<'static, Out> {
    static O: OnceLock<Mutex<Out>> = OnceLock::new();
    O.get_or_init(|| Mutex::new(Out { lines: Vec::new(), iv: None })).lock().unwrap_or_else(|e| e.into_inner())
}

fn names() -> &'static [String] {
    static N: OnceLock<Vec<String>> = OnceLock::new();
    N.get_or_init(counter_names)
}

fn close_iv(o: &mut Out, now: Instant, now_snap: &[u64]) {
    if let Some(iv) = o.iv.take() {
        let mut s = format!(
            "{{\"i\":{},\"t_us\":{},\"ctx\":{},\"wall_us\":{}",
            iv.seq,
            iv.start.duration_since(t0()).as_micros(),
            iv.ctx,
            now.duration_since(iv.start).as_micros()
        );
        for (k, (a, b)) in now_snap.iter().zip(iv.snap.iter()).enumerate() {
            let d = a.wrapping_sub(*b);
            if d != 0 {
                s.push_str(&format!(",\"{}\":{}", names()[k], d));
            }
        }
        s.push('}');
        o.lines.push(s);
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// Close the running interval and open a new one owned by llama context `ctx` (-1 = idle after a mark).
pub fn boundary(ctx: i64) {
    let now = Instant::now();
    let snap = snapshot();
    let mut o = out();
    close_iv(&mut o, now, &snap);
    o.iv = Some(Iv { seq: SEQ.fetch_add(1, Relaxed), start: now, ctx, snap });
}

pub fn mark(label: &str) {
    boundary(-1);
    let mut o = out();
    let seq = SEQ.load(Relaxed);
    let label = label.trim().replace(['"', '\\', '\n'], "_");
    o.lines.push(format!("{{\"mark\":\"{label}\",\"seq\":{seq},\"t_us\":{}}}", t0().elapsed().as_micros()));
}

fn out_dir() -> String {
    std::env::var("B50LINK_OUT").unwrap_or_else(|_| "/tmp".into())
}

fn path(kind: &str) -> String {
    format!("{}/b50link-{}-{}.{}", out_dir(), std::process::id(), kind, if kind == "trace" { "jsonl" } else { "json" })
}

fn flush() {
    let lines = std::mem::take(&mut out().lines);
    if lines.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path("trace")) {
        let mut buf = String::with_capacity(lines.iter().map(|l| l.len() + 1).sum());
        for l in lines {
            buf.push_str(&l);
            buf.push('\n');
        }
        let _ = f.write_all(buf.as_bytes());
    }
}

fn poll_mark() {
    let p = format!("{}/mark", out_dir());
    if let Ok(label) = std::fs::read_to_string(&p) {
        if std::fs::remove_file(&p).is_ok() {
            mark(&label);
            // ack so the harness knows the mark is in (it waits for this file before sending a request)
            let _ = std::fs::write(format!("{}/mark.ack", out_dir()), label.trim());
        }
    }
}

extern "C" fn at_exit() {
    boundary(-1);
    out().iv = None;
    flush();
    write_summary();
}

extern "C" {
    fn atexit(cb: extern "C" fn()) -> std::ffi::c_int;
}

fn init() {
    let _ = t0();
    let _ = names();
    // SAFETY: registering a plain extern "C" fn with libc atexit.
    unsafe { atexit(at_exit) };
    let _ = std::thread::Builder::new().name("b50link-writer".into()).spawn(|| loop {
        std::thread::sleep(Duration::from_millis(100));
        poll_mark();
        flush();
    });
    let _ = std::fs::write(path("meta"), format!("{{\"pid\":{},\"sites\":{}}}\n", std::process::id(), SITES_ON.load(Relaxed)));
}

// ---------------------------------------------------------------- call sites (B50LINK_SITES=1)

pub const SITE_DEPTH: usize = 10;

fn sites() -> std::sync::MutexGuard<'static, HashMap<(usize, [usize; SITE_DEPTH]), (u64, u64)>> {
    static S: OnceLock<Mutex<HashMap<(usize, [usize; SITE_DEPTH]), (u64, u64)>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner())
}

extern "C" {
    fn backtrace(buf: *mut *mut c_void, size: std::ffi::c_int) -> std::ffi::c_int;
}

#[inline]
pub fn sites_on() -> bool {
    SITES_ON.load(Relaxed)
}

/// Record the caller stack of a blocking call of `kind` that took `ns`.
pub fn site(kind: usize, ns: u64) {
    let mut buf = [std::ptr::null_mut::<c_void>(); SITE_DEPTH + 2];
    // SAFETY: buf has SITE_DEPTH + 2 slots.
    let n = unsafe { backtrace(buf.as_mut_ptr(), buf.len() as i32) }.max(0) as usize;
    let mut key = [0usize; SITE_DEPTH];
    for (i, f) in buf.iter().take(n).skip(2).enumerate() {
        key[i] = *f as usize;
    }
    let mut s = sites();
    let e = s.entry((kind, key)).or_insert((0, 0));
    e.0 += 1;
    e.1 += ns;
}

#[repr(C)]
struct DlInfo {
    fname: *const std::ffi::c_char,
    fbase: *mut c_void,
    sname: *const std::ffi::c_char,
    saddr: *mut c_void,
}

extern "C" {
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> std::ffi::c_int;
}

fn frame_str(a: usize) -> String {
    let mut i = DlInfo { fname: std::ptr::null(), fbase: std::ptr::null_mut(), sname: std::ptr::null(), saddr: std::ptr::null_mut() };
    // SAFETY: dladdr fills i or returns 0.
    if a == 0 || unsafe { dladdr(a as *const c_void, &mut i) } == 0 || i.fname.is_null() {
        return format!("?:{a:#x}");
    }
    // SAFETY: dladdr returned NUL-terminated strings owned by the loader.
    let f = unsafe { std::ffi::CStr::from_ptr(i.fname) }.to_string_lossy();
    let base = f.rsplit('/').next().unwrap_or(&f).to_string();
    let off = a - i.fbase as usize;
    let sym = if i.sname.is_null() {
        String::new()
    } else {
        format!(" {}", unsafe { std::ffi::CStr::from_ptr(i.sname) }.to_string_lossy())
    };
    format!("{base}+{off:#x}{sym}")
}

fn write_summary() {
    let mut s = String::from("{\"devices\":[");
    {
        let r = reg();
        for (i, (_, bdf, mask)) in r.devs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{{\"idx\":{i},\"pci\":\"{bdf}\",\"copy_only_ordinals\":{mask}}}"));
        }
        s.push_str("],\"llama_ctxs\":");
        s.push_str(&r.ctxs.len().to_string());
        s.push_str(",\"ext_functions\":[");
        s.push_str(&r.ext_names.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(","));
        s.push_str("],\"lists\":[");
        let mut lists: Vec<_> = r.lists.values().copied().collect();
        lists.sort_by_key(|l| (l.dev, l.ordinal, l.immediate, l.sync));
        lists.dedup_by_key(|l| (l.dev, l.ordinal, l.immediate, l.sync));
        s.push_str(
            &lists
                .iter()
                .map(|l| format!("{{\"dev\":{},\"ordinal\":{},\"immediate\":{},\"sync\":{},\"copy_only\":{}}}", l.dev, l.ordinal, l.immediate, l.sync, l.copy_only))
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    s.push_str("],\"totals\":{");
    let snap = snapshot();
    let mut first = true;
    for (k, v) in snap.iter().enumerate() {
        if *v != 0 {
            if !first {
                s.push(',');
            }
            first = false;
            s.push_str(&format!("\"{}\":{}", names()[k], v));
        }
    }
    s.push_str("},\"sites\":[");
    let mut v: Vec<_> = sites().iter().map(|(k, v)| (*k, *v)).collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let mut first = true;
    for ((kind, frames), (n, ns)) in v.into_iter().take(60) {
        if !first {
            s.push(',');
        }
        first = false;
        let fr: Vec<String> = frames.iter().filter(|a| **a != 0).map(|a| format!("\"{}\"", frame_str(*a).replace('"', "'"))).collect();
        s.push_str(&format!("{{\"kind\":\"{}\",\"n\":{n},\"ns\":{ns},\"frames\":[{}]}}", SYNC_NAMES[kind.min(NSYNC - 1)], fr.join(",")));
    }
    s.push_str("]}\n");
    let _ = std::fs::write(path("summary"), s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_cover_all_counters() {
        let n = counter_names();
        assert_eq!(n.len(), NCTR);
        let mut u = n.clone();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), NCTR, "duplicate counter names");
    }

    #[test]
    fn classify_directions() {
        assert_eq!(classify(K_DEV, K_PINNED), C_H2D_PIN);
        assert_eq!(classify(K_DEV | 1, K_PAGEABLE), C_H2D_PAGE);
        assert_eq!(classify(K_PINNED, K_DEV), C_D2H_PIN);
        assert_eq!(classify(K_PAGEABLE, K_DEV | 1), C_D2H_PAGE);
        assert_eq!(classify(K_DEV, K_DEV), C_D2D_SAME);
        assert_eq!(classify(K_DEV, K_DEV | 1), C_D2D_PEER);
        assert_eq!(classify(K_PINNED, K_PAGEABLE), C_H2H);
        assert_eq!(classify(K_SHARED, K_DEV), C_OTHER);
    }

    #[test]
    fn alloc_ranges() {
        let mut r = Registry::default();
        r.add_alloc(0x1000, 0x100, K_DEV | 1);
        r.add_alloc(0x2000, 0x100, K_PINNED);
        assert_eq!(r.kind_of(0x1000), K_DEV | 1);
        assert_eq!(r.kind_of(0x10ff), K_DEV | 1);
        assert_eq!(r.kind_of(0x1100), K_PAGEABLE);
        assert_eq!(r.kind_of(0x2050), K_PINNED);
        r.free_alloc(0x1000);
        assert_eq!(r.kind_of(0x1000), K_PAGEABLE);
        r.free_range(0x2000, 0x10);
        assert_eq!(r.kind_of(0x2050), K_PAGEABLE);
    }
}
