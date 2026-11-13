//! Next-layer prefetch for a verify batch: one ranked list over all rows' next-layer hints.
//!
//! Row `t` (0 = the last accepted token, 1.. = drafts) only matters if drafts `1..=t` are all accepted, so its
//! hints are weighted `prior^t` (row 0 weight 1). An expert's weight is the sum over the distinct rows hinting it
//! (multiplicity x acceptance prior). Ties keep first appearance (row-major). At most `MAX_PREFETCH` (the sink's
//! prefetch cap).

use crate::{EINVAL, MAX_K, MAX_NTOK};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

pub const MAX_PREFETCH: usize = 64;
pub const DEFAULT_ACCEPTANCE: f32 = 0.7;

static ACCEPTANCE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_ACCEPTANCE.to_bits());

/// Set the per-draft acceptance prior; clamped to [0, 1], NaN ignored.
pub fn set_acceptance(a: f32) {
    if !a.is_nan() {
        ACCEPTANCE_BITS.store(a.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
}

pub fn acceptance() -> f32 {
    f32::from_bits(ACCEPTANCE_BITS.load(Ordering::Relaxed))
}

/// Ranked `(expert, weight)` list, heaviest first, at most `MAX_PREFETCH`.
pub fn prefetch(hint: &[i32], ntok: usize, k: usize, prior: f32) -> Result<Vec<(i32, f32)>, i32> {
    if ntok == 0 || ntok > MAX_NTOK || k == 0 || k > MAX_K || hint.len() != ntok * k {
        return Err(EINVAL);
    }
    let mut list: Vec<(i32, f32, usize)> = Vec::new(); // expert, weight, last row counted
    let mut index: HashMap<i32, usize> = HashMap::new();
    let mut w = 1.0f32;
    for t in 0..ntok {
        for &e in &hint[t * k..(t + 1) * k] {
            if e < 0 {
                continue;
            }
            let i = *index.entry(e).or_insert_with(|| {
                list.push((e, 0.0, usize::MAX));
                list.len() - 1
            });
            if list[i].2 != t {
                list[i].2 = t;
                list[i].1 += w;
            }
        }
        w *= prior;
    }
    list.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable
    list.truncate(MAX_PREFETCH);
    Ok(list.into_iter().map(|(e, w, _)| (e, w)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prior_is_point_seven() {
        assert_eq!(acceptance(), 0.7f32);
    }

    #[test]
    fn ranking_by_multiplicity_and_prior() {
        // rows: [1,2] [3,1] [3,4]; prior 0.5 -> 1: 1+0.5, 3: 0.5+0.25, 2: 1, 4: 0.25
        let r = prefetch(&[1, 2, 3, 1, 3, 4], 3, 2, 0.5).unwrap();
        let ids: Vec<i32> = r.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);
        assert_eq!(r[0].1, 1.5);
        assert_eq!(r[2].1, 0.75);
        // prior 1: pure multiplicity, ties by first appearance
        let ids: Vec<i32> = prefetch(&[1, 2, 3, 1, 3, 4], 3, 2, 1.0).unwrap().iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![1, 3, 2, 4]);
        // prior 0: only row 0 matters, the rest keep order at weight 0
        let r = prefetch(&[1, 2, 3, 1, 3, 4], 3, 2, 0.0).unwrap();
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        assert_eq!(r[2].1, 0.0);
    }

    #[test]
    fn sentinel_and_duplicate_in_row() {
        let r = prefetch(&[-1, 5, 5, -1, 6, 5], 3, 2, 0.5).unwrap();
        assert_eq!(r, vec![(5, 1.75), (6, 0.25)]);
    }

    #[test]
    fn cap_64() {
        let hint: Vec<i32> = (0..4 * 20).collect();
        let r = prefetch(&hint, 4, 20, 0.7).unwrap();
        assert_eq!(r.len(), 64);
        assert_eq!(r[0].0, 0);
        assert_eq!(r[63].0, 63); // row 3 partly dropped
        assert!(prefetch(&hint, 4, 19, 0.7).is_err());
    }
}
