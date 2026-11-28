//! Accepted-token accounting for verify batches.
//!
//! During verify the sink routes all `ntok` rows and (today) updates expert heat and the tier's consecutive-token
//! counters as if every row were a real token. Only the accepted prefix is real, so after verify the caller must
//! undo the rejected rows' routes. Protocol:
//!
//! 1. `aeb_begin(epoch, ntok)` opens a batch (one per verify forward pass).
//! 2. Every `aeb_plan` call with the same `ntok` records its routes `(layer, row, expert)` into the open batch.
//! 3. `aeb_commit(epoch, n_accepted)`: rows `0..n_accepted` are kept (row 0 is the last accepted token, so normally
//!    `n_accepted >= 1`; it is clamped to `[0, ntok]`). Each route of a row `>= n_accepted` adds 1 to the pending
//!    heat correction of `(layer, expert)`. Counters advance by `n_accepted` tokens. The batch closes.
//! 4. `aeb_heat_correction` drains pending `(layer, expert, count)` entries: the caller subtracts `count` from that
//!    expert's heat. Corrections from several commits accumulate until drained.
//!
//! A batch opened while another is still open abandons the old one (counted in `abandoned`, no correction: the
//! caller never told which rows were real). `aeb_plan` calls whose `ntok` differs from the open batch are counted in
//! `mismatched` and not recorded. All state sits behind one mutex; poisoning is ignored (the state stays consistent
//! because every update is applied after validation).

use crate::{ESTATE, MAX_NTOK};
use std::collections::BTreeMap;
use std::sync::Mutex;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    /// Committed verify batches.
    pub batches: u64,
    /// Rows planned in committed batches (sum of ntok).
    pub rows_planned: u64,
    /// Rows accepted (sum of clamped n_accepted): the real decode tokens.
    pub rows_accepted: u64,
    /// Routes of rejected rows (sum of all correction counts ever produced).
    pub routes_rejected: u64,
    /// Batches replaced by `aeb_begin` before being committed.
    pub abandoned: u64,
    /// `aeb_plan` calls with a different ntok than the open batch.
    pub mismatched: u64,
}

#[derive(Debug)]
struct Batch {
    epoch: u64,
    ntok: usize,
    routes: Vec<(i32, u8, i32)>, // layer, row, expert
}

#[derive(Debug, Default)]
pub struct State {
    open: Option<Batch>,
    pending: BTreeMap<(i32, i32), u32>,
    counters: Counters,
}

impl State {
    pub const fn new() -> Self {
        State { open: None, pending: BTreeMap::new(), counters: Counters { batches: 0, rows_planned: 0, rows_accepted: 0, routes_rejected: 0, abandoned: 0, mismatched: 0 } }
    }

    pub fn begin(&mut self, epoch: u64, ntok: usize) -> Result<(), i32> {
        if ntok == 0 || ntok > MAX_NTOK {
            return Err(crate::EINVAL);
        }
        if self.open.is_some() {
            self.counters.abandoned += 1;
        }
        self.open = Some(Batch { epoch, ntok, routes: Vec::new() });
        Ok(())
    }

    /// Record one planned layer (`ids` row-major `[ntok][k]`, negative = unused). No-op without an open batch.
    pub fn record(&mut self, layer: i32, ids: &[i32], ntok: usize, k: usize) {
        let Some(b) = self.open.as_mut() else { return };
        if b.ntok != ntok {
            self.counters.mismatched += 1;
            return;
        }
        for t in 0..ntok {
            // a row listing an expert twice routes to it twice: both count, like the heat update does
            for &e in ids[t * k..(t + 1) * k].iter().filter(|&&e| e >= 0) {
                b.routes.push((layer, t as u8, e));
            }
        }
    }

    /// Close the open batch; returns the number of rejected routes added to the pending correction.
    pub fn commit(&mut self, epoch: u64, n_accepted: i64) -> Result<u64, i32> {
        match &self.open {
            Some(b) if b.epoch == epoch => {}
            _ => return Err(ESTATE),
        }
        let b = self.open.take().unwrap();
        let acc = n_accepted.clamp(0, b.ntok as i64) as usize;
        let mut rejected = 0u64;
        for &(layer, row, e) in &b.routes {
            if row as usize >= acc {
                *self.pending.entry((layer, e)).or_insert(0) += 1;
                rejected += 1;
            }
        }
        let c = &mut self.counters;
        c.batches += 1;
        c.rows_planned += b.ntok as u64;
        c.rows_accepted += acc as u64;
        c.routes_rejected += rejected;
        Ok(rejected)
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Remove and return up to `cap` pending corrections, ordered by (layer, expert).
    pub fn drain(&mut self, cap: usize) -> Vec<(i32, i32, u32)> {
        let keys: Vec<(i32, i32)> = self.pending.keys().take(cap).copied().collect();
        keys.into_iter().map(|key| (key.0, key.1, self.pending.remove(&key).unwrap())).collect()
    }

    pub fn counters(&self) -> Counters {
        self.counters
    }
}

pub static STATE: Mutex<State> = Mutex::new(State::new());

pub fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_counts_rejected_rows_only() {
        let mut s = State::new();
        s.begin(10, 3).unwrap();
        s.record(0, &[1, 2, 1, 3, 4, -1], 3, 2); // rows [1,2] [1,3] [4,-]
        s.record(1, &[5, 6, 5, 7, 5, 8], 3, 2);
        assert_eq!(s.commit(10, 2), Ok(3)); // row 2: (0,4), (1,5), (1,8)
        assert_eq!(s.counters(), Counters { batches: 1, rows_planned: 3, rows_accepted: 2, routes_rejected: 3, abandoned: 0, mismatched: 0 });
        assert_eq!(s.drain(16), vec![(0, 4, 1), (1, 5, 1), (1, 8, 1)]);
        assert_eq!(s.pending_len(), 0);
    }

    #[test]
    fn corrections_accumulate_and_drain_in_chunks() {
        let mut s = State::new();
        for epoch in 0..2 {
            s.begin(epoch, 2).unwrap();
            s.record(3, &[9, 10, 9, 11], 2, 2);
            assert_eq!(s.commit(epoch, 1), Ok(2));
        }
        assert_eq!(s.pending_len(), 2);
        assert_eq!(s.drain(1), vec![(3, 9, 2)]);
        assert_eq!(s.drain(5), vec![(3, 11, 2)]);
        assert_eq!(s.counters().rows_accepted, 2);
        assert_eq!(s.counters().rows_planned, 4);
    }

    #[test]
    fn clamp_wrong_epoch_abandon_mismatch() {
        let mut s = State::new();
        assert_eq!(s.commit(1, 1), Err(ESTATE)); // nothing open
        s.begin(1, 2).unwrap();
        s.record(0, &[1, 2, 3], 3, 1); // ntok mismatch: not recorded
        assert_eq!(s.commit(2, 1), Err(ESTATE)); // wrong epoch, batch stays open
        s.record(0, &[1, 2], 2, 1);
        assert_eq!(s.commit(1, 99), Ok(0)); // clamped to ntok: all accepted
        s.begin(2, 2).unwrap();
        s.record(0, &[1, 2], 2, 1);
        s.begin(3, 2).unwrap(); // abandons epoch 2
        s.record(0, &[1, 2], 2, 1);
        assert_eq!(s.commit(3, -4), Ok(2)); // clamped to 0: all rejected
        let c = s.counters();
        assert_eq!((c.batches, c.rows_planned, c.rows_accepted, c.abandoned, c.mismatched), (2, 4, 2, 1, 1));
        assert!(s.begin(4, 0).is_err());
        // record without an open batch is a no-op
        s.record(0, &[1], 1, 1);
        assert_eq!(s.pending_len(), 2);
    }
}
