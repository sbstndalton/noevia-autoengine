//! C ABI (include/prompt_spill.h). Every function accepts a NULL cache and returns the "nothing" value for it.

use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::time::Duration;

use crate::{Cache, GetError, PutOutcome, RawSection};

#[repr(C)]
pub struct SpillSection {
    pub data: *const c_void,
    pub len: u64,
    pub tag: [u64; 4],
}

#[repr(C)]
pub struct SpillSectionInfo {
    pub len: u64,
    pub tag: [u64; 4],
}

#[repr(C)]
pub struct SpillEntry {
    pub id: u64,
    pub n_tokens: u64,
    pub lcp: u64,
    pub bytes: u64,
    pub n_sections: u32,
}

pub type SpillDoneFn = Option<unsafe extern "C" fn(user: *mut c_void, ok: i32)>;

struct UserPtr(*mut c_void);
unsafe impl Send for UserPtr {}

unsafe fn slice<'a, T>(p: *const T, n: u64) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n as usize)
    }
}

/// Open or create the spill directory. NULL on error (bad args, directory locked by another process, I/O).
#[no_mangle]
pub unsafe extern "C" fn spill_open(dir: *const c_char, budget_bytes: u64, compat: *const c_char) -> *mut Cache {
    if dir.is_null() || compat.is_null() {
        return std::ptr::null_mut();
    }
    let (Ok(d), c) = (CStr::from_ptr(dir).to_str(), CStr::from_ptr(compat).to_bytes()) else {
        return std::ptr::null_mut();
    };
    match Cache::open(Path::new(d), budget_bytes, c) {
        Ok(cache) => Box::into_raw(Box::new(cache)),
        Err(e) => {
            eprintln!("prompt-spill: cannot open {d}: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Finish queued writes and free the cache.
#[no_mangle]
pub unsafe extern "C" fn spill_close(c: *mut Cache) {
    if !c.is_null() {
        drop(Box::from_raw(c));
    }
}

/// Queue a state for writing on the spill thread.
/// Returns 0 = queued: `done(user, ok)` runs exactly once (on the spill thread, possibly before spill_put returns);
/// until then the section memory must stay valid. 1 = covered by an existing entry, 2 = no room, -1 = bad args:
/// for these `done` is never called and the caller keeps its buffers. `*id_out` (if non-NULL) gets the entry id on 0.
#[no_mangle]
pub unsafe extern "C" fn spill_put(
    c: *const Cache,
    tokens: *const i32,
    n_tokens: u64,
    sections: *const SpillSection,
    n_sections: u32,
    done: SpillDoneFn,
    user: *mut c_void,
    id_out: *mut u64,
) -> i32 {
    let Some(c) = c.as_ref() else { return -1 };
    let secs = slice(sections, n_sections as u64);
    if secs.iter().any(|s| s.data.is_null() && s.len > 0) {
        return -1;
    }
    let raw = secs.iter().map(|s| RawSection { ptr: s.data as *const u8, len: s.len as usize, tag: s.tag }).collect();
    let user = UserPtr(user);
    let cb = Box::new(move |ok: bool| {
        let u = user;
        if let Some(f) = done {
            f(u.0, ok as i32);
        }
    });
    match c.put_raw(slice(tokens, n_tokens), raw, cb) {
        PutOutcome::Queued(id) => {
            if !id_out.is_null() {
                *id_out = id;
            }
            0
        }
        PutOutcome::Covered => 1,
        PutOutcome::NoRoom => 2,
    }
}

/// Fill `out` (capacity `cap`) with the compatible entries, most recent first, each with its common prefix against
/// `query`. Returns the total number of entries (may exceed cap).
#[no_mangle]
pub unsafe extern "C" fn spill_list(c: *const Cache, query: *const i32, n_query: u64, out: *mut SpillEntry, cap: u64) -> u64 {
    let Some(c) = c.as_ref() else { return 0 };
    let v = c.list(slice(query, n_query));
    if !out.is_null() {
        for (i, e) in v.iter().take(cap as usize).enumerate() {
            *out.add(i) = SpillEntry { id: e.id, n_tokens: e.n_tokens, lcp: e.lcp, bytes: e.bytes, n_sections: e.n_sections };
        }
    }
    v.len() as u64
}

/// Section sizes and tags of an entry. Returns the section count (may exceed cap), or -1 if the id is unknown.
#[no_mangle]
pub unsafe extern "C" fn spill_sections(c: *const Cache, id: u64, out: *mut SpillSectionInfo, cap: u32) -> i64 {
    let Some(c) = c.as_ref() else { return -1 };
    let Some(v) = c.sections(id) else { return -1 };
    if !out.is_null() {
        for (i, s) in v.iter().take(cap as usize).enumerate() {
            *out.add(i) = SpillSectionInfo { len: s.len, tag: s.tag };
        }
    }
    v.len() as i64
}

/// Copy an entry's tokens into `out` (capacity `cap`). Returns the token count (may exceed cap), or -1 if unknown.
#[no_mangle]
pub unsafe extern "C" fn spill_tokens(c: *const Cache, id: u64, out: *mut i32, cap: u64) -> i64 {
    let Some(c) = c.as_ref() else { return -1 };
    let Some(t) = c.tokens(id) else { return -1 };
    if !out.is_null() {
        let n = t.len().min(cap as usize);
        std::ptr::copy_nonoverlapping(t.as_ptr(), out, n);
    }
    t.len() as i64
}

/// Read every section of an entry into `dst[i]` (exactly `spill_sections` lengths), verifying crcs.
/// Returns 0 = ok, 1 = not found, 2 = corrupt (file deleted; treat as a miss), -1 = sizes do not match.
#[no_mangle]
pub unsafe extern "C" fn spill_get(c: *const Cache, id: u64, dst: *const *mut c_void, dst_len: *const u64, n: u32) -> i32 {
    let Some(c) = c.as_ref() else { return 1 };
    let ptrs = slice(dst, n as u64);
    let lens = slice(dst_len, n as u64);
    if ptrs.len() != n as usize || lens.len() != n as usize || ptrs.iter().zip(lens).any(|(p, &l)| p.is_null() && l > 0) {
        return -1;
    }
    let mut bufs: Vec<&mut [u8]> = ptrs
        .iter()
        .zip(lens)
        .map(|(&p, &l)| if l == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(p as *mut u8, l as usize) })
        .collect();
    match c.get(id, &mut bufs) {
        Ok(()) => 0,
        Err(GetError::NotFound) => 1,
        Err(GetError::Corrupt) => 2,
        Err(GetError::BadArgs) => -1,
    }
}

/// Delete an entry (deferred to the end of its write if in flight). Returns 1 if it existed.
#[no_mangle]
pub unsafe extern "C" fn spill_remove(c: *const Cache, id: u64) -> i32 {
    c.as_ref().map_or(0, |c| c.remove(id) as i32)
}

/// Bytes on disk plus bytes reserved by in-flight writes.
#[no_mangle]
pub unsafe extern "C" fn spill_bytes(c: *const Cache) -> u64 {
    c.as_ref().map_or(0, |c| c.bytes())
}

/// Wait up to `timeout_ms` for in-flight writes. Returns 1 when idle.
#[no_mangle]
pub unsafe extern "C" fn spill_flush(c: *const Cache, timeout_ms: u64) -> i32 {
    c.as_ref().map_or(1, |c| c.flush(Duration::from_millis(timeout_ms)) as i32)
}
