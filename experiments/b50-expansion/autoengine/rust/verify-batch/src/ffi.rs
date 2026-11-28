//! The C ABI (`include/verify_batch.h`). Thin wrappers: validate pointers and sizes, call the safe functions, copy
//! results out. Negative returns are `AEB_EINVAL` (-1), `AEB_ERANGE` (-2), `AEB_ESTATE` (-3).

use crate::commit::{self, Counters};
use crate::{mode, mtp, plan, prefetch, EINVAL, MAX_K, MAX_NTOK};
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

fn dims(ntok: i32, k: i32) -> Option<(usize, usize)> {
    if ntok <= 0 || k <= 0 || ntok as usize > MAX_NTOK || k as usize > MAX_K {
        None
    } else {
        Some((ntok as usize, k as usize))
    }
}

/// Plan one layer of a verify batch. Writes `uni[0..U]`, `mult[0..U]` and `route_idx[0..ntok*k]`; returns `U`
/// (capacity `ntok*k` suffices for `uni`/`mult`). `held` (may be null = nothing held) has `n_held` entries.
/// Records the routes into the open `aeb_begin` batch, if any.
///
/// # Safety
/// `ids`/`route_idx` hold `ntok*k` `i32`s, `uni`/`mult` `ntok*k` entries, `held` `n_held` bytes (or is null).
#[no_mangle]
pub unsafe extern "C" fn aeb_plan(
    layer: i32,
    ids: *const i32,
    ntok: i32,
    k: i32,
    held: *const u8,
    n_held: i32,
    uni: *mut i32,
    route_idx: *mut i32,
    mult: *mut u8,
) -> i32 {
    let Some((nt, kk)) = dims(ntok, k) else { return EINVAL };
    if ids.is_null() || uni.is_null() || route_idx.is_null() || mult.is_null() || (!held.is_null() && n_held < 0) {
        return EINVAL;
    }
    let ids = slice::from_raw_parts(ids, nt * kk);
    let held = if held.is_null() { None } else { Some(slice::from_raw_parts(held, n_held as usize)) };
    let p = match plan::plan(ids, nt, kk, held) {
        Ok(p) => p,
        Err(e) => return e,
    };
    slice::from_raw_parts_mut(uni, p.uni.len()).copy_from_slice(&p.uni);
    slice::from_raw_parts_mut(mult, p.mult.len()).copy_from_slice(&p.mult);
    slice::from_raw_parts_mut(route_idx, p.route_idx.len()).copy_from_slice(&p.route_idx);
    commit::with_state(|s| s.record(layer, ids, nt, kk));
    p.uni.len() as i32
}

/// Mark which non-VRAM union members take one of `free_slots` VRAM refill slots (`take_slot[u]` = 1/0); returns
/// the number taken. Highest multiplicity first, ties by union order.
///
/// # Safety
/// `uni`, `mult`, `take_slot` hold `n` entries; `held` `n_held` bytes (or null = nothing held).
#[no_mangle]
pub unsafe extern "C" fn aeb_reserve(
    uni: *const i32,
    n: i32,
    mult: *const u8,
    held: *const u8,
    n_held: i32,
    free_slots: i32,
    take_slot: *mut u8,
) -> i32 {
    if n < 0 || (n > 0 && (uni.is_null() || mult.is_null() || take_slot.is_null())) || (!held.is_null() && n_held < 0) {
        return EINVAL;
    }
    if n == 0 {
        return 0;
    }
    let uni = slice::from_raw_parts(uni, n as usize);
    let held = if held.is_null() { None } else { Some(slice::from_raw_parts(held, n_held as usize)) };
    if let Some(h) = held {
        if uni.iter().any(|&e| e < 0 || e as usize >= h.len()) {
            return crate::ERANGE;
        }
    }
    let (take, cnt) = plan::reserve(uni, slice::from_raw_parts(mult, n as usize), held, free_slots.max(0) as usize);
    slice::from_raw_parts_mut(take_slot, take.len()).copy_from_slice(&take);
    cnt as i32
}

/// Split the GPU (expert, row) pairs into engine passes of at most `max_pairs` (<= 0 or > 32 means 32).
/// `gpu[u] != 0` = union member computed on the GPU. Writes `order[0..*n_pairs]` (route indices `t*k+j` in pass
/// order, an expert's rows contiguous) and `pass_of[0..ntok*k]` (pass id or -1); returns the number of passes.
///
/// # Safety
/// `route_idx`/`pass_of`/`order` hold `ntok*k` entries, `gpu` `n_uni`; `n_pairs` is writable.
#[no_mangle]
pub unsafe extern "C" fn aeb_passes(
    route_idx: *const i32,
    ntok: i32,
    k: i32,
    gpu: *const u8,
    n_uni: i32,
    max_pairs: i32,
    order: *mut i32,
    pass_of: *mut i32,
    n_pairs: *mut i32,
) -> i32 {
    let Some((nt, kk)) = dims(ntok, k) else { return EINVAL };
    if route_idx.is_null() || order.is_null() || pass_of.is_null() || n_pairs.is_null() || n_uni < 0 || (n_uni > 0 && gpu.is_null()) {
        return EINVAL;
    }
    let route_idx = slice::from_raw_parts(route_idx, nt * kk);
    if route_idx.iter().any(|&u| u >= n_uni) {
        return crate::ERANGE;
    }
    let gpu: &[u8] = if n_uni == 0 { &[] } else { slice::from_raw_parts(gpu, n_uni as usize) };
    let max = if max_pairs <= 0 { plan::MAX_PASS_PAIRS } else { max_pairs as usize };
    let ps = plan::passes(route_idx, gpu, max);
    slice::from_raw_parts_mut(order, ps.order.len()).copy_from_slice(&ps.order);
    slice::from_raw_parts_mut(pass_of, ps.pass_of.len()).copy_from_slice(&ps.pass_of);
    *n_pairs = ps.order.len() as i32;
    ps.n_passes as i32
}

/// Ranked next-layer prefetch over all rows' hints: writes `out[0..n]`, `n <= min(64, ntok*k)`; returns `n`.
/// `next_layer < 0` (no next layer) returns 0.
///
/// # Safety
/// `hint` holds `ntok*k` `i32`s; `out` has room for `min(64, ntok*k)`.
#[no_mangle]
pub unsafe extern "C" fn aeb_prefetch(next_layer: i32, hint: *const i32, ntok: i32, k: i32, out: *mut i32) -> i32 {
    if next_layer < 0 {
        return 0;
    }
    let Some((nt, kk)) = dims(ntok, k) else { return EINVAL };
    if hint.is_null() || out.is_null() {
        return EINVAL;
    }
    let r = match prefetch::prefetch(slice::from_raw_parts(hint, nt * kk), nt, kk, prefetch::acceptance()) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let out = slice::from_raw_parts_mut(out, r.len());
    for (o, (e, _)) in out.iter_mut().zip(&r) {
        *o = *e;
    }
    r.len() as i32
}

#[no_mangle]
pub extern "C" fn aeb_set_acceptance(a: f32) {
    prefetch::set_acceptance(a)
}

#[no_mangle]
pub extern "C" fn aeb_get_acceptance() -> f32 {
    prefetch::acceptance()
}

/// Open verify batch `epoch` of `ntok` rows (abandons an uncommitted one). 0 or `AEB_EINVAL`.
#[no_mangle]
pub extern "C" fn aeb_begin(epoch: u64, ntok: i32) -> i32 {
    if ntok <= 0 {
        return EINVAL;
    }
    commit::with_state(|s| s.begin(epoch, ntok as usize)).map_or_else(|e| e, |_| 0)
}

/// Close batch `epoch`: rows `0..n_accepted` kept (clamped to [0, ntok]). Returns the number of rejected routes
/// added to the heat correction, or `AEB_ESTATE` if `epoch` is not the open batch (state unchanged).
#[no_mangle]
pub extern "C" fn aeb_commit(epoch: u64, n_accepted: i32) -> i32 {
    match commit::with_state(|s| s.commit(epoch, n_accepted as i64)) {
        Ok(n) => n.min(i32::MAX as u64) as i32,
        Err(e) => e,
    }
}

/// Drain up to `cap` pending heat corrections (ordered by layer, expert): subtract `count[i]` from the heat of
/// expert `expert[i]` in layer `layer[i]`. Returns the number written. `cap == 0` only queries: returns the number
/// pending, writes nothing (pointers may then be null).
///
/// # Safety
/// With `cap > 0`, `layer`, `expert`, `count` hold `cap` entries.
#[no_mangle]
pub unsafe extern "C" fn aeb_heat_correction(layer: *mut i32, expert: *mut i32, count: *mut u32, cap: i32) -> i32 {
    if cap < 0 {
        return EINVAL;
    }
    if cap == 0 {
        return commit::with_state(|s| s.pending_len()).min(i32::MAX as usize) as i32;
    }
    if layer.is_null() || expert.is_null() || count.is_null() {
        return EINVAL;
    }
    let d = commit::with_state(|s| s.drain(cap as usize));
    for (i, &(l, e, c)) in d.iter().enumerate() {
        *layer.add(i) = l;
        *expert.add(i) = e;
        *count.add(i) = c;
    }
    d.len() as i32
}

/// Copy the counters. 0, or `AEB_EINVAL` for a null pointer.
///
/// # Safety
/// `out` points at a writable `aeb_counters`.
#[no_mangle]
pub unsafe extern "C" fn aeb_get_counters(out: *mut Counters) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    *out = commit::with_state(|s| s.counters());
    0
}

/// Drop the open batch, pending corrections and counters (new session / tests). The acceptance prior is kept.
#[no_mangle]
pub extern "C" fn aeb_reset() {
    commit::with_state(|s| *s = commit::State::new());
}

/// MTP head placement with the default 18 GiB host RAM reserve: 0 VRAM, 1 RAM-resident, 2 through the sink.
#[no_mangle]
pub extern "C" fn aeb_mtp_policy(vram_free: u64, ram_free: u64, expert_bytes: u64, n_experts: i32) -> i32 {
    mtp::mtp_policy(vram_free, ram_free, expert_bytes, n_experts as i64, mtp::RAM_RESERVE)
}

/// As `aeb_mtp_policy` with an explicit host RAM reserve in bytes.
#[no_mangle]
pub extern "C" fn aeb_mtp_policy_ex(vram_free: u64, ram_free: u64, expert_bytes: u64, n_experts: i32, ram_reserve: u64) -> i32 {
    mtp::mtp_policy(vram_free, ram_free, expert_bytes, n_experts as i64, ram_reserve)
}

/// The verify path of an `AE_VERIFY_MODE` value: `AEB_MODE_ROWS` (0; also for null = unset, or empty),
/// `AEB_MODE_UNION` (1), or `AEB_EINVAL` for an unknown value (the caller reports it and keeps rows).
///
/// # Safety
/// `value` is null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn aeb_verify_mode(value: *const c_char) -> i32 {
    let v = if value.is_null() { None } else { Some(CStr::from_ptr(value).to_string_lossy().into_owned()) };
    mode::verify_mode(v.as_deref()).unwrap_or(EINVAL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn verify_mode_abi() {
        unsafe {
            assert_eq!(aeb_verify_mode(ptr::null()), mode::MODE_ROWS);
            assert_eq!(aeb_verify_mode(c"".as_ptr()), mode::MODE_ROWS);
            assert_eq!(aeb_verify_mode(c"rows".as_ptr()), mode::MODE_ROWS);
            assert_eq!(aeb_verify_mode(c"union".as_ptr()), mode::MODE_UNION);
            assert_eq!(aeb_verify_mode(c"batched".as_ptr()), EINVAL);
        }
    }

    /// The only test touching the global commit state and acceptance prior (tests run in parallel).
    #[test]
    fn abi_end_to_end() {
        aeb_reset();
        let mut held = [0u8; 16];
        held[3] = 2;
        held[8] = 1;
        let ids = [1, 3, 8, 3, 1, -1, 8, 9, 2]; // ntok 3, k 3
        let (mut uni, mut ri, mut mult) = ([0i32; 9], [0i32; 9], [0u8; 9]);
        unsafe {
            assert_eq!(aeb_begin(42, 3), 0);
            let n = aeb_plan(5, ids.as_ptr(), 3, 3, held.as_ptr(), 16, uni.as_mut_ptr(), ri.as_mut_ptr(), mult.as_mut_ptr());
            assert_eq!(n, 5);
            assert_eq!(&uni[..5], &[3, 8, 1, 9, 2]);
            assert_eq!(&mult[..5], &[2, 2, 2, 1, 1]);
            assert_eq!(ri, [2, 0, 1, 0, 2, -1, 1, 3, 4]);
            let mut take = [9u8; 5];
            assert_eq!(aeb_reserve(uni.as_ptr(), 5, mult.as_ptr(), held.as_ptr(), 16, 2, take.as_mut_ptr()), 2);
            assert_eq!(take, [0, 1, 1, 0, 0]);
            let gpu: Vec<u8> = (0..5).map(|u| (held[uni[u] as usize] == 2 || take[u] == 1) as u8).collect();
            let (mut order, mut pass_of, mut np) = ([0i32; 9], [0i32; 9], 0i32);
            assert_eq!(aeb_passes(ri.as_ptr(), 3, 3, gpu.as_ptr(), 5, 0, order.as_mut_ptr(), pass_of.as_mut_ptr(), &mut np), 1);
            assert_eq!(np, 6);
            assert_eq!(&order[..6], &[1, 3, 2, 6, 0, 4]);
            assert_eq!(pass_of, [0, 0, 0, 0, 0, -1, 0, -1, -1]);

            aeb_set_acceptance(0.5);
            assert_eq!(aeb_get_acceptance(), 0.5);
            let mut out = [0i32; 9];
            assert_eq!(aeb_prefetch(6, ids.as_ptr(), 3, 3, out.as_mut_ptr()), 5);
            assert_eq!(&out[..5], &[1, 3, 8, 9, 2]); // 1: 1.5, 3: 1.5, 8: 1.25, 9/2: 0.25
            assert_eq!(aeb_prefetch(-1, ids.as_ptr(), 3, 3, out.as_mut_ptr()), 0);
            aeb_set_acceptance(f32::NAN);
            assert_eq!(aeb_get_acceptance(), 0.5);
            aeb_set_acceptance(0.7);

            assert_eq!(aeb_commit(41, 1), crate::ESTATE);
            assert_eq!(aeb_commit(42, 1), 5); // rejected rows 1 and 2 route to 3, 1 (sentinel skipped) and 8, 9, 2
            assert_eq!(aeb_commit(42, 1), crate::ESTATE); // already closed
            assert_eq!(aeb_heat_correction(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0), 5);
            let (mut l, mut e, mut c) = ([0i32; 8], [0i32; 8], [0u32; 8]);
            assert_eq!(aeb_heat_correction(l.as_mut_ptr(), e.as_mut_ptr(), c.as_mut_ptr(), 3), 3);
            assert_eq!(&e[..3], &[1, 2, 3]);
            assert_eq!(aeb_heat_correction(l.as_mut_ptr(), e.as_mut_ptr(), c.as_mut_ptr(), 8), 2);
            assert_eq!(&e[..2], &[8, 9]);
            assert_eq!(&l[..2], &[5, 5]);
            assert_eq!(&c[..2], &[1, 1]);
            let mut ctr = Counters::default();
            assert_eq!(aeb_get_counters(&mut ctr), 0);
            assert_eq!((ctr.batches, ctr.rows_planned, ctr.rows_accepted, ctr.routes_rejected), (1, 3, 1, 5));
            aeb_reset();
            assert_eq!(aeb_get_counters(&mut ctr), 0);
            assert_eq!(ctr, Counters::default());
        }
    }

    #[test]
    fn abi_rejects_bad_input() {
        let ids = [1, 2];
        let (mut uni, mut ri, mut mult) = ([0i32; 2], [0i32; 2], [0u8; 2]);
        unsafe {
            assert_eq!(aeb_plan(0, ptr::null(), 1, 2, ptr::null(), 0, uni.as_mut_ptr(), ri.as_mut_ptr(), mult.as_mut_ptr()), EINVAL);
            assert_eq!(aeb_plan(0, ids.as_ptr(), 0, 2, ptr::null(), 0, uni.as_mut_ptr(), ri.as_mut_ptr(), mult.as_mut_ptr()), EINVAL);
            assert_eq!(aeb_plan(0, ids.as_ptr(), 1, 2, [0u8; 2].as_ptr(), 2, uni.as_mut_ptr(), ri.as_mut_ptr(), mult.as_mut_ptr()), crate::ERANGE);
            assert_eq!(aeb_reserve(ptr::null(), 0, ptr::null(), ptr::null(), 0, 4, ptr::null_mut()), 0);
            assert_eq!(aeb_reserve(ptr::null(), -1, ptr::null(), ptr::null(), 0, 4, ptr::null_mut()), EINVAL);
            let mut np = 0;
            assert_eq!(aeb_passes([5, 0].as_ptr(), 1, 2, [1u8].as_ptr(), 1, 32, uni.as_mut_ptr(), ri.as_mut_ptr(), &mut np), crate::ERANGE);
            assert_eq!(aeb_prefetch(1, ids.as_ptr(), 1, 0, uni.as_mut_ptr()), EINVAL);
            assert_eq!(aeb_heat_correction(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), -1), EINVAL);
            assert_eq!(aeb_heat_correction(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 3), EINVAL);
            assert_eq!(aeb_get_counters(ptr::null_mut()), EINVAL);
        }
        assert_eq!(aeb_begin(1, 0), EINVAL);
        assert_eq!(aeb_mtp_policy(8 << 30, 0, 3_250_000, 512), 0);
        assert_eq!(aeb_mtp_policy(1 << 30, 64 << 30, 3_250_000, 512), 1);
        assert_eq!(aeb_mtp_policy(1 << 30, 18 << 30, 3_250_000, 512), 2);
        assert_eq!(aeb_mtp_policy_ex(1 << 30, 18 << 30, 3_250_000, 512, 8 << 30), 1);
    }
}
