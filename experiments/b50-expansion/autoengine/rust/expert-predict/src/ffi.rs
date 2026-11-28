//! C ABI for the SSD sink hook (`cpu-runtime.h` prefetch_hint call sites). One handle per sequence; not thread-safe
//! (the sink calls it from its decode thread). Negative returns: -1 invalid argument, -2 load error.

use crate::{Mode, Predictor, Table};
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

pub struct Handle {
    // `pred` borrows `table`; the Box keeps the table's address fixed for the handle's lifetime
    pred: Predictor<'static>,
    table: *mut Table,
    out: Vec<u16>,
}

/// Load an `AEP00001` table. Returns null on error.
///
/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn aep_open(path: *const c_char) -> *mut Handle {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else { return std::ptr::null_mut() };
    let Ok(bytes) = std::fs::read(p) else { return std::ptr::null_mut() };
    let Ok(table) = Table::from_bytes(&bytes) else { return std::ptr::null_mut() };
    let table = Box::into_raw(Box::new(table));
    let pred = Predictor::new(&*table);
    Box::into_raw(Box::new(Handle { pred, table, out: Vec::new() }))
}

/// # Safety
/// `h` is null or a handle from `aep_open` not yet closed.
#[no_mangle]
pub unsafe extern "C" fn aep_close(h: *mut Handle) {
    if h.is_null() {
        return;
    }
    let h = Box::from_raw(h);
    let table = h.table;
    drop(h);
    drop(Box::from_raw(table));
}

/// New request: forget the previous token.
///
/// # Safety
/// `h` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn aep_reset(h: *mut Handle) {
    if let Some(h) = h.as_mut() {
        h.pred.reset();
    }
}

/// Record layer `layer`'s `n` routed expert ids and write up to `m` predicted experts of the next MoE layer into
/// `out`. Returns the count written (0 if `layer` is the last or an unknown MoE layer), or -1 on bad arguments.
/// `*next_layer` (may be null) receives the predicted layer id, or -1.
///
/// # Safety
/// `ids` holds `n` i32, `out` has room for `m` i32, `h` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn aep_predict(h: *mut Handle, layer: i32, ids: *const i32, n: i32, out: *mut i32, m: i32,
                                     next_layer: *mut i32) -> i32 {
    let Some(h) = h.as_mut() else { return -1 };
    if ids.is_null() || out.is_null() || n < 0 || m <= 0 || !(0..=u16::MAX as i32).contains(&layer) {
        return -1;
    }
    let ids = slice::from_raw_parts(ids, n as usize);
    let next = h.pred.observe_and_predict(layer as u16, ids, m as usize, Mode::Mix, &mut h.out);
    if !next_layer.is_null() {
        *next_layer = next.map_or(-1, i32::from);
    }
    let dst = slice::from_raw_parts_mut(out, m as usize);
    for (d, &e) in dst.iter_mut().zip(&h.out) {
        *d = e as i32;
    }
    h.out.len().min(m as usize) as i32
}

/// Gate-1 scorer: two `Score`s, 0 = the graph's router hint, 1 = `aep_predict`. Not thread-safe.
pub struct ScoreHandle {
    s: [crate::Score; 2],
}

#[no_mangle]
pub extern "C" fn aep_score_open() -> *mut ScoreHandle {
    Box::into_raw(Box::new(ScoreHandle { s: [crate::Score::default(), crate::Score::default()] }))
}

/// Add one layer call: `ranked` (`n_ranked` ids, best first) against the `n_actual` ids the layer routed.
/// Returns 0, or -1 on bad arguments.
///
/// # Safety
/// `h` is a live score handle; `ranked`/`actual` hold `n_ranked`/`n_actual` i32.
#[no_mangle]
pub unsafe extern "C" fn aep_score_add(h: *mut ScoreHandle, which: i32, ranked: *const i32, n_ranked: i32,
                                       actual: *const i32, n_actual: i32) -> i32 {
    let Some(h) = h.as_mut() else { return -1 };
    if !(0..=1).contains(&which) || ranked.is_null() || actual.is_null() || n_ranked < 0 || n_actual < 0 {
        return -1;
    }
    h.s[which as usize].add(slice::from_raw_parts(ranked, n_ranked as usize), slice::from_raw_parts(actual, n_actual as usize));
    0
}

/// Write a two-line NUL-terminated report into `buf` (`len` bytes, truncated to fit) and free the handle.
/// Returns the report length without the NUL, or -1 if `h` is null.
///
/// # Safety
/// `h` is a live score handle (freed here); `buf` is null or holds `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn aep_score_close(h: *mut ScoreHandle, buf: *mut c_char, len: i32) -> i32 {
    if h.is_null() {
        return -1;
    }
    let h = Box::from_raw(h);
    let text = format!("{}\n{}", h.s[0].report("router-hint"), h.s[1].report("aep-predict"));
    if !buf.is_null() && len > 0 {
        let n = text.len().min(len as usize - 1);
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
    text.len() as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::Token;
    use std::ffi::CString;

    #[test]
    fn open_predict_close() {
        let toks = vec![
            Token { segment: 0, layers: vec![(0, vec![1]), (1, vec![2])] },
            Token { segment: 0, layers: vec![(0, vec![1]), (1, vec![2])] },
        ];
        let refs: Vec<&Token> = toks.iter().collect();
        let t = Table::build(&refs, 4, 2).unwrap();
        let path = std::env::temp_dir().join(format!("aep-test-{}.aep", std::process::id()));
        std::fs::write(&path, t.to_bytes()).unwrap();
        let c = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let h = aep_open(c.as_ptr());
            assert!(!h.is_null());
            let mut out = [0i32; 4];
            let mut next = 0;
            assert_eq!(aep_predict(h, 0, [1].as_ptr(), 1, out.as_mut_ptr(), 4, &mut next), 1);
            assert_eq!((out[0], next), (2, 1));
            assert_eq!(aep_predict(h, 1, [2].as_ptr(), 1, out.as_mut_ptr(), 4, &mut next), 0);
            assert_eq!(next, -1);
            assert_eq!(aep_predict(h, 0, std::ptr::null(), 1, out.as_mut_ptr(), 4, &mut next), -1);
            assert_eq!(aep_predict(std::ptr::null_mut(), 0, [1].as_ptr(), 1, out.as_mut_ptr(), 4, &mut next), -1);
            aep_reset(h);
            aep_close(h);
            assert!(aep_open(std::ptr::null()).is_null());
            let bad = CString::new("/nonexistent/aep").unwrap();
            assert!(aep_open(bad.as_ptr()).is_null());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn score_ffi() {
        unsafe {
            let h = aep_score_open();
            assert_eq!(aep_score_add(h, 0, [1, 2].as_ptr(), 2, [2].as_ptr(), 1), 0);
            assert_eq!(aep_score_add(h, 1, [3].as_ptr(), 1, [2].as_ptr(), 1), 0);
            assert_eq!(aep_score_add(h, 2, [3].as_ptr(), 1, [2].as_ptr(), 1), -1);
            let mut buf = [0 as c_char; 256];
            let n = aep_score_close(h, buf.as_mut_ptr(), 256);
            let s = CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
            assert_eq!(n as usize, s.len());
            assert!(s.contains("router-hint: calls 1 routes 1 recall@10 1.000"));
            assert!(s.contains("aep-predict: calls 1 routes 1 recall@10 0.000"));
            assert_eq!(aep_score_close(std::ptr::null_mut(), buf.as_mut_ptr(), 256), -1);
        }
    }
}
