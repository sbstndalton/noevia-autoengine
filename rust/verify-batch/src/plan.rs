//! Union planning, VRAM refill slot reservation and engine pass splitting.

use crate::{EINVAL, ERANGE, MAX_K, MAX_NTOK};
use std::collections::HashMap;

/// `held[expert]` codes (one byte per expert of the layer).
pub const HELD_NONE: u8 = 0;
pub const HELD_RAM: u8 = 1;
pub const HELD_VRAM: u8 = 2;

/// Most (expert, row) pairs one `decode_engine` pass takes (the plan raises the engine's 16-hit cap to 32).
pub const MAX_PASS_PAIRS: usize = 32;

/// Union order rank: VRAM-held first, then RAM-held, then everything else (any unknown code counts as not held, so
/// it is read from SSD, which is always correct).
pub fn tier_rank(code: u8) -> u8 {
    match code {
        HELD_VRAM => 0,
        HELD_RAM => 1,
        _ => 2,
    }
}

fn held_of(held: Option<&[u8]>, e: i32) -> u8 {
    held.map_or(HELD_NONE, |h| h[e as usize])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The distinct experts, VRAM-held first, then RAM-held, then the rest; first appearance (row-major) within a tier.
    pub uni: Vec<i32>,
    /// Per route `t * k + j`: index into `uni`, or -1 for a sentinel (negative id) slot.
    pub route_idx: Vec<i32>,
    /// Per union member: how many distinct rows route to it (a row listing the same expert twice counts once).
    pub mult: Vec<u8>,
}

/// Plan one layer of a verify batch. `ids` is row-major `[ntok][k]`; negative ids are unused slots. With `held`,
/// every non-negative id must be `< held.len()` (else `ERANGE`); without it every expert is treated as not held.
pub fn plan(ids: &[i32], ntok: usize, k: usize, held: Option<&[u8]>) -> Result<Plan, i32> {
    if ntok == 0 || ntok > MAX_NTOK || k == 0 || k > MAX_K || ids.len() != ntok * k {
        return Err(EINVAL);
    }
    let mut first: Vec<i32> = Vec::new(); // union in first-appearance order
    let mut mult: Vec<u8> = Vec::new();
    let mut last_row: Vec<usize> = Vec::new();
    let mut index: HashMap<i32, usize> = HashMap::new();
    let mut route_first = vec![-1i32; ids.len()];
    for (r, &e) in ids.iter().enumerate() {
        if e < 0 {
            continue;
        }
        if let Some(h) = held {
            if e as usize >= h.len() {
                return Err(ERANGE);
            }
        }
        let t = r / k;
        let u = *index.entry(e).or_insert_with(|| {
            first.push(e);
            mult.push(0);
            last_row.push(usize::MAX);
            first.len() - 1
        });
        if last_row[u] != t {
            last_row[u] = t;
            mult[u] += 1;
        }
        route_first[r] = u as i32;
    }
    let mut order: Vec<usize> = (0..first.len()).collect();
    order.sort_by_key(|&u| tier_rank(held_of(held, first[u]))); // stable: first appearance within a tier
    let mut remap = vec![0i32; first.len()];
    for (new, &old) in order.iter().enumerate() {
        remap[old] = new as i32;
    }
    Ok(Plan {
        uni: order.iter().map(|&u| first[u]).collect(),
        route_idx: route_first.iter().map(|&u| if u < 0 { -1 } else { remap[u as usize] }).collect(),
        mult: order.iter().map(|&u| mult[u]).collect(),
    })
}

/// Choose which union members that are not VRAM-held take one of `free_slots` VRAM refill slots: highest
/// multiplicity first, ties by union order (so RAM-held before SSD, then first appearance). Returns `take[u]`
/// (1 = take a slot) and the number taken (`<= free_slots`).
pub fn reserve(uni: &[i32], mult: &[u8], held: Option<&[u8]>, free_slots: usize) -> (Vec<u8>, usize) {
    let mut cand: Vec<usize> = (0..uni.len()).filter(|&u| held_of(held, uni[u]) != HELD_VRAM && mult[u] > 0).collect();
    cand.sort_by(|&a, &b| mult[b].cmp(&mult[a])); // stable
    let mut take = vec![0u8; uni.len()];
    let n = cand.len().min(free_slots);
    for &u in &cand[..n] {
        take[u] = 1;
    }
    (take, n)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passes {
    /// The GPU routes (`t * k + j`) in pass order: grouped by union member (union order), rows ascending.
    pub order: Vec<i32>,
    /// Per route: its pass, or -1 if the route is not on the GPU (sentinel, or its member has `gpu[u] == 0`).
    pub pass_of: Vec<i32>,
    pub n_passes: usize,
}

/// Split the GPU (expert, row) pairs into engine passes of at most `max_pairs` (clamped to `1..=MAX_PASS_PAIRS`).
/// `gpu[u] != 0` marks union members computed on the GPU (VRAM-held, or granted a slot by `reserve`). An expert's
/// rows stay in one pass when they fit, so its weights are read once per pass.
pub fn passes(route_idx: &[i32], gpu: &[u8], max_pairs: usize) -> Passes {
    let max = max_pairs.clamp(1, MAX_PASS_PAIRS);
    let mut groups: Vec<Vec<i32>> = vec![Vec::new(); gpu.len()];
    for (r, &u) in route_idx.iter().enumerate() {
        if u >= 0 && (u as usize) < gpu.len() && gpu[u as usize] != 0 {
            groups[u as usize].push(r as i32);
        }
    }
    let mut order = Vec::new();
    let mut pass_of = vec![-1i32; route_idx.len()];
    let mut pass = 0usize;
    let mut fill = 0usize;
    for g in groups.iter().filter(|g| !g.is_empty()) {
        if fill > 0 && fill + g.len() > max {
            pass += 1;
            fill = 0;
        }
        for &r in g {
            if fill == max {
                pass += 1;
                fill = 0;
            }
            pass_of[r as usize] = pass as i32;
            order.push(r);
            fill += 1;
        }
    }
    let n_passes = if order.is_empty() { 0 } else { pass + 1 };
    Passes { order, pass_of, n_passes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_dedup_sentinel_and_mult() {
        // 3 rows, k = 4; expert 7 in all rows, 3 in two, -1 sentinels skipped.
        let ids = [7, 3, 9, -1, 3, 7, 11, -1, 7, 12, -1, -1];
        let p = plan(&ids, 3, 4, None).unwrap();
        assert_eq!(p.uni, vec![7, 3, 9, 11, 12]);
        assert_eq!(p.mult, vec![3, 2, 1, 1, 1]);
        assert_eq!(p.route_idx, vec![0, 1, 2, -1, 1, 0, 3, -1, 0, 4, -1, -1]);
    }

    #[test]
    fn duplicate_within_row_counts_once() {
        let ids = [5, 5, 6, 5];
        let p = plan(&ids, 2, 2, None).unwrap();
        assert_eq!(p.uni, vec![5, 6]);
        assert_eq!(p.mult, vec![2, 1]);
        assert_eq!(p.route_idx, vec![0, 0, 1, 0]);
    }

    #[test]
    fn all_sentinel_is_empty() {
        let p = plan(&[-1, -1, -5, -1], 2, 2, None).unwrap();
        assert!(p.uni.is_empty() && p.mult.is_empty());
        assert_eq!(p.route_idx, vec![-1; 4]);
    }

    #[test]
    fn ordering_vram_ram_then_rest() {
        let mut held = vec![HELD_NONE; 16];
        held[4] = HELD_RAM;
        held[9] = HELD_VRAM;
        held[2] = HELD_VRAM;
        held[13] = 77; // unknown code = not held
        let ids = [1, 4, 9, 13, 2, 4, 8, 1];
        let p = plan(&ids, 2, 4, Some(&held)).unwrap();
        assert_eq!(p.uni, vec![9, 2, 4, 1, 13, 8]);
        assert_eq!(p.mult, vec![1, 1, 2, 2, 1, 1]);
        // round trip: every route maps back to its own expert
        for (r, &e) in ids.iter().enumerate() {
            assert_eq!(p.uni[p.route_idx[r] as usize], e);
        }
    }

    #[test]
    fn route_indices_round_trip_pseudorandom() {
        let mut s = 0x2545F4914F6CDD1Du64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..200 {
            let ntok = 1 + (rnd() % 4) as usize;
            let k = 1 + (rnd() % 10) as usize;
            let held: Vec<u8> = (0..32).map(|_| (rnd() % 3) as u8).collect();
            let ids: Vec<i32> = (0..ntok * k).map(|_| (rnd() % 34) as i32 - 2).collect();
            let p = plan(&ids, ntok, k, Some(&held)).unwrap();
            let mut seen = std::collections::HashSet::new();
            for (r, &e) in ids.iter().enumerate() {
                if e < 0 {
                    assert_eq!(p.route_idx[r], -1);
                } else {
                    assert_eq!(p.uni[p.route_idx[r] as usize], e);
                    seen.insert(e);
                }
            }
            assert_eq!(seen.len(), p.uni.len());
            let ranks: Vec<u8> = p.uni.iter().map(|&e| tier_rank(held[e as usize])).collect();
            assert!(ranks.windows(2).all(|w| w[0] <= w[1]));
            for (u, &e) in p.uni.iter().enumerate() {
                let m = (0..ntok).filter(|t| ids[t * k..(t + 1) * k].contains(&e)).count();
                assert_eq!(p.mult[u] as usize, m);
            }
        }
    }

    #[test]
    fn plan_rejects_bad_args() {
        assert_eq!(plan(&[], 0, 4, None), Err(EINVAL));
        assert_eq!(plan(&[1, 2, 3], 1, 4, None), Err(EINVAL));
        assert_eq!(plan(&[1; 65], 65, 1, None), Err(EINVAL));
        assert_eq!(plan(&[1, 8], 1, 2, Some(&[0u8; 8])), Err(ERANGE));
    }

    #[test]
    fn reserve_by_multiplicity_with_cap() {
        let mut held = vec![HELD_NONE; 16];
        held[0] = HELD_VRAM;
        held[5] = HELD_RAM;
        // rows: [0,5,6] [0,6,7] [5,6,8]
        let p = plan(&[0, 5, 6, 0, 6, 7, 5, 6, 8], 3, 3, Some(&held)).unwrap();
        assert_eq!(p.uni, vec![0, 5, 6, 7, 8]);
        assert_eq!(p.mult, vec![2, 2, 3, 1, 1]);
        let (take, n) = reserve(&p.uni, &p.mult, Some(&held), 2);
        assert_eq!(n, 2);
        assert_eq!(take, vec![0, 1, 1, 0, 0]); // 6 (mult 3), then 5 (mult 2); VRAM-held 0 never takes a slot
        let (take, n) = reserve(&p.uni, &p.mult, Some(&held), 3);
        assert_eq!((n, take), (3, vec![0, 1, 1, 1, 0])); // tie 7 vs 8 by union order
        let (take, n) = reserve(&p.uni, &p.mult, Some(&held), 100);
        assert_eq!((n, take), (4, vec![0, 1, 1, 1, 1]));
        let (take, n) = reserve(&p.uni, &p.mult, Some(&held), 0);
        assert_eq!((n, take), (0, vec![0; 5]));
    }

    #[test]
    fn passes_split_at_32() {
        // 4 rows x k = 10, all distinct experts, all on GPU: 40 pairs -> 32 + 8.
        let ids: Vec<i32> = (0..40).collect();
        let p = plan(&ids, 4, 10, None).unwrap();
        let ps = passes(&p.route_idx, &vec![1u8; p.uni.len()], 32);
        assert_eq!(ps.n_passes, 2);
        assert_eq!(ps.order.len(), 40);
        assert_eq!(ps.pass_of.iter().filter(|&&x| x == 0).count(), 32);
        assert_eq!(ps.pass_of.iter().filter(|&&x| x == 1).count(), 8);
        // a cap above 32 is clamped
        assert_eq!(passes(&p.route_idx, &vec![1u8; p.uni.len()], 1000).n_passes, 2);
        // exactly 32 is one pass
        let p32 = plan(&(0..32).collect::<Vec<_>>(), 4, 8, None).unwrap();
        assert_eq!(passes(&p32.route_idx, &vec![1u8; 32], 32).n_passes, 1);
    }

    #[test]
    fn passes_keep_expert_rows_together_and_skip_cpu() {
        // expert 1 in 3 rows; cap 4: member groups [1 x3] [2] [3] -> pass0 = {1,1,1,2}, pass1 = {3}
        let ids = [1, 2, 1, 3, 1, -1];
        let p = plan(&ids, 3, 2, None).unwrap();
        assert_eq!(p.uni, vec![1, 2, 3]);
        let ps = passes(&p.route_idx, &[1, 1, 1], 4);
        assert_eq!(ps.order, vec![0, 2, 4, 1, 3]);
        assert_eq!(ps.pass_of, vec![0, 0, 0, 1, 0, -1]);
        assert_eq!(ps.n_passes, 2);
        // cap 2: a group larger than the cap splits (1,1 | 1), the next group fills the remainder (| 1,2 | 3)
        let ps = passes(&p.route_idx, &[1, 1, 1], 2);
        assert_eq!(ps.pass_of, vec![0, 1, 0, 2, 1, -1]);
        assert_eq!(ps.n_passes, 3);
        // CPU members excluded; nothing on GPU -> zero passes
        let ps = passes(&p.route_idx, &[0, 1, 0], 32);
        assert_eq!(ps.order, vec![1]);
        assert_eq!(passes(&p.route_idx, &[0, 0, 0], 32).n_passes, 0);
    }
}
