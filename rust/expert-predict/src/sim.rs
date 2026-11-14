//! Does the next-layer predictor save SSD stall time, not just score recall? (b50-prefetch, offline gate 0.)
//!
//! A global LRU over (layer, expert) with a byte budget stands in for the RAM cache (page cache or the sink's pool).
//! The trace runs in order. The predictor is trained on the training split; only held-out test tokens after a
//! warm-up are counted. Before each MoE layer runs, the prefetch for it was issued when the previous layer's ids were
//! known, so it has one layer of compute (`window_bytes` of SSD time at bandwidth B) to land.
//!
//! Per layer: stall bytes = demand misses (not resident when the router asks) + any prefetch bytes beyond the window
//! when reads cannot be cancelled (madvise / page-cache readahead), because those reads hold the SSD queue in front
//! of the demand reads. With `cancel` (own read ring) the prefetch stops at the window.
//!
//! Resident candidates are never touched (MADV_WILLNEED on resident pages does nothing), unless `touch_resident`
//! (the b50-ssd route-stats model, which refreshed them in the LRU).

use crate::{Mode, Predictor, Table};
use std::collections::{BTreeMap, HashMap, HashSet};
use verify_batch::trace::Token;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// no prefetch: plain LRU
    None,
    /// `Predictor` (Mode::Mix) top-m
    Predict,
    /// the next layer's real ids (upper bound: a perfect router hint)
    Oracle,
    /// a hint that holds each real id with probability `recall_pct`/100 (fixed hash), ranked first, then `Predictor`
    /// fill to m: the router hint at its measured recall
    Recall(u32),
}

/// Fixed pseudo-random draw in [0, 100) per (token, layer, expert): the same experts are kept in every run.
fn draw(t: usize, l: u16, e: u16) -> u32 {
    let mut x = (t as u64) << 32 ^ (l as u64) << 16 ^ e as u64;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    (x % 100) as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insert {
    /// prefetched experts enter at the MRU end
    Hot,
    /// prefetched experts enter at the LRU end (evicted first unless used), as kernel readahead pages do
    Cold,
}

#[derive(Debug, Clone, Copy)]
pub struct Cfg {
    pub cap: u64,
    pub source: Source,
    pub m: usize,
    pub insert: Insert,
    pub touch_resident: bool,
    /// SSD bytes that fit in one layer's compute
    pub window_bytes: u64,
    pub cancel: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SimResult {
    pub tokens: u64,
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    /// prefetched experts the layer then routed (bytes)
    pub used_bytes: u64,
    /// prefetch bytes beyond the window that delayed demand reads (`cancel` = false only)
    pub overflow_bytes: u64,
}

impl SimResult {
    pub fn per_token(&self, v: u64) -> f64 {
        v as f64 / self.tokens.max(1) as f64
    }
    /// SSD time a decode token waits for, in ms, at `gbps` GB/s (1e9 bytes/s)
    pub fn stall_ms(&self, gbps: f64) -> f64 {
        self.per_token(self.demand_bytes + self.overflow_bytes) / (gbps * 1e6)
    }
    pub fn useful(&self) -> f64 {
        self.used_bytes as f64 / self.prefetch_bytes.max(1) as f64
    }
}

struct Lru {
    cap: u64,
    used: u64,
    hot: i64,
    cold: i64,
    stamp_of: HashMap<(u16, u16), i64>,
    by_stamp: BTreeMap<i64, (u16, u16)>,
}

impl Lru {
    fn new(cap: u64) -> Self {
        Lru { cap, used: 0, hot: 0, cold: 0, stamp_of: HashMap::new(), by_stamp: BTreeMap::new() }
    }
    fn contains(&self, k: (u16, u16)) -> bool {
        self.stamp_of.contains_key(&k)
    }
    /// Move a resident key to the MRU end.
    fn refresh(&mut self, k: (u16, u16)) {
        if let Some(s) = self.stamp_of.get_mut(&k) {
            self.by_stamp.remove(s);
            self.hot += 1;
            *s = self.hot;
            self.by_stamp.insert(self.hot, k);
        }
    }
    /// Insert a non-resident key of `b` bytes; evicts from the LRU end. `bytes` gives evicted keys' sizes.
    fn insert(&mut self, k: (u16, u16), b: u64, at: Insert, bytes: &dyn Fn(u16) -> u64) {
        if b > self.cap {
            return;
        }
        let s = match at {
            Insert::Hot => {
                self.hot += 1;
                self.hot
            }
            Insert::Cold => {
                self.cold -= 1;
                self.cold
            }
        };
        self.stamp_of.insert(k, s);
        self.by_stamp.insert(s, k);
        self.used += b;
        while self.used > self.cap {
            let (s, old) = self.by_stamp.pop_first().unwrap();
            let _ = s;
            self.stamp_of.remove(&old);
            self.used -= bytes(old.0);
        }
    }
}

/// Run `tokens` (whole trace, in order) through the cache; count tokens where `count[i]`.
pub fn simulate(table: &Table, tokens: &[Token], count: &[bool], bytes: &dyn Fn(u16) -> u64, cfg: Cfg) -> SimResult {
    let mut lru = Lru::new(cfg.cap);
    let mut pred = Predictor::new(table);
    let mut r = SimResult::default();
    let mut out: Vec<u16> = Vec::new();
    let mut want: Vec<u16> = Vec::new();
    let mut seg = None;
    // prefetched, not yet routed: (layer, expert)
    let mut pending: HashSet<(u16, u16)> = HashSet::new();
    for (ti, t) in tokens.iter().enumerate() {
        if seg != Some(t.segment) {
            pred.reset();
            seg = Some(t.segment);
        }
        let c = count[ti];
        if c {
            r.tokens += 1;
        }
        for (li, (layer, ids)) in t.layers.iter().enumerate() {
            let b = bytes(*layer);
            // demand: this layer's router output
            for &e in ids {
                if e < 0 {
                    continue;
                }
                let k = (*layer, e as u16);
                if lru.contains(k) {
                    if pending.remove(&k) && c {
                        r.used_bytes += b;
                    }
                    lru.refresh(k);
                } else {
                    if c {
                        r.demand_bytes += b;
                    }
                    lru.insert(k, b, Insert::Hot, bytes);
                }
            }
            pending.retain(|(l, _)| l != layer);
            // prefetch for the next MoE layer, issued now (this layer's ids are known)
            want.clear();
            let next = match cfg.source {
                Source::None => {
                    pred.observe_and_predict(*layer, ids, 1, Mode::Mix, &mut out);
                    None
                }
                Source::Predict => {
                    let n = pred.observe_and_predict(*layer, ids, cfg.m, Mode::Mix, &mut out);
                    want.extend_from_slice(&out);
                    n
                }
                Source::Oracle => {
                    pred.observe_and_predict(*layer, ids, 1, Mode::Mix, &mut out);
                    t.layers.get(li + 1).map(|(nl, nids)| {
                        want.extend(nids.iter().filter(|&&e| e >= 0).map(|&e| e as u16).take(cfg.m));
                        *nl
                    })
                }
                Source::Recall(pct) => {
                    let n = pred.observe_and_predict(*layer, ids, cfg.m, Mode::Mix, &mut out);
                    if let Some((nl, nids)) = t.layers.get(li + 1) {
                        want.extend(nids.iter().filter(|&&e| e >= 0 && draw(ti, *nl, e as u16) < pct).map(|&e| e as u16));
                        for &e in &out {
                            if want.len() >= cfg.m {
                                break;
                            }
                            if !want.contains(&e) && !nids.contains(&(e as i32)) {
                                want.push(e);
                            }
                        }
                        want.truncate(cfg.m);
                    }
                    n
                }
            };
            let Some(nl) = next else { continue };
            let nb = bytes(nl);
            let mut issued = 0u64;
            for &e in &want {
                let k = (nl, e);
                if lru.contains(k) {
                    if cfg.touch_resident {
                        lru.refresh(k);
                    }
                    continue;
                }
                if cfg.cancel && issued + nb > cfg.window_bytes {
                    break;
                }
                issued += nb;
                lru.insert(k, nb, cfg.insert, bytes);
                pending.insert(k);
            }
            // the counted token owns the prefetch only if the next layer belongs to it (always, within a token)
            if c {
                r.prefetch_bytes += issued;
                r.overflow_bytes += issued.saturating_sub(cfg.window_bytes);
            }
        }
    }
    r
}

/// Per-layer expert bytes from a `layer<TAB>bytes` file (lines starting with '#' skipped).
pub fn read_layer_bytes(text: &str) -> Result<HashMap<u16, u64>, String> {
    let mut m = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let mut f = line.split_whitespace();
        let (Some(l), Some(b)) = (f.next(), f.next()) else { return Err(format!("bad line: {line}")) };
        m.insert(l.parse().map_err(|_| format!("bad layer: {line}"))?, b.parse().map_err(|_| format!("bad bytes: {line}"))?);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(segment: u32, layers: &[(u16, &[i32])]) -> Token {
        Token { segment, layers: layers.iter().map(|(l, ids)| (*l, ids.to_vec())).collect() }
    }

    fn cfg(cap: u64, source: Source, m: usize) -> Cfg {
        Cfg { cap, source, m, insert: Insert::Hot, touch_resident: false, window_bytes: u64::MAX, cancel: false }
    }

    /// layer 0 picks a, layer 1 picks a+10: a perfect chain the table learns
    fn chain(n: usize) -> Vec<Token> {
        (0..n).map(|i| { let a = (i % 4) as i32; tok(0, &[(0, &[a]), (1, &[a + 10])]) }).collect()
    }

    #[test]
    fn prefetch_turns_demand_misses_into_prefetches() {
        let toks = chain(40);
        let refs: Vec<&Token> = toks.iter().collect();
        let table = Table::build(&refs, 32, 8).unwrap();
        let count = vec![true; toks.len()];
        let b = |_l: u16| 10u64;
        // cap of 2 experts: plain LRU misses every access (4-cycle), 20 bytes per token
        let none = simulate(&table, &toks, &count, &b, cfg(20, Source::None, 0));
        assert_eq!(none.demand_bytes, 40 * 20);
        // oracle prefetch of the next layer: layer 1 never misses
        let o = simulate(&table, &toks, &count, &b, cfg(20, Source::Oracle, 1));
        assert_eq!(o.demand_bytes, 40 * 10);
        assert_eq!((o.prefetch_bytes, o.used_bytes), (40 * 10, 40 * 10));
        // the predictor learns the chain exactly (m = 1)
        let p = simulate(&table, &toks, &count, &b, cfg(20, Source::Predict, 1));
        assert_eq!(p.demand_bytes, o.demand_bytes);
        assert!((p.useful() - 1.0).abs() < 1e-9);
        assert!((none.stall_ms(1.0) - 20.0 / 1e6).abs() < 1e-12);
        // recall 100 % = oracle, recall 0 % with m = 1 = only wrong (non-routed) fill
        let r100 = simulate(&table, &toks, &count, &b, cfg(20, Source::Recall(100), 1));
        assert_eq!(r100.demand_bytes, o.demand_bytes);
        let r0 = simulate(&table, &toks, &count, &b, cfg(20, Source::Recall(0), 1));
        assert_eq!(r0.used_bytes, 0);
    }

    #[test]
    fn window_cancel_and_overflow() {
        let toks = chain(40);
        let refs: Vec<&Token> = toks.iter().collect();
        let table = Table::build(&refs, 32, 8).unwrap();
        let count = vec![true; toks.len()];
        let b = |_l: u16| 10u64;
        // m = 4 candidates, window of 1 expert: without cancel, 3 extra reads per layer delay demand
        let mut c = cfg(1000, Source::Predict, 4);
        c.cap = 20;
        c.window_bytes = 10;
        let nc = simulate(&table, &toks, &count, &b, c);
        assert!(nc.overflow_bytes > 0);
        c.cancel = true;
        let ca = simulate(&table, &toks, &count, &b, c);
        assert_eq!(ca.overflow_bytes, 0);
        assert!(ca.prefetch_bytes <= 40 * 10);
    }

    #[test]
    fn cold_insert_is_evicted_first_and_resident_untouched() {
        let mut l = Lru::new(30);
        let b = |_l: u16| 10u64;
        l.insert((0, 1), 10, Insert::Hot, &b);
        l.insert((0, 2), 10, Insert::Hot, &b);
        l.insert((0, 3), 10, Insert::Cold, &b);
        l.insert((0, 4), 10, Insert::Hot, &b);
        assert!(!l.contains((0, 3)), "cold insert goes first");
        assert!(l.contains((0, 1)) && l.contains((0, 2)) && l.contains((0, 4)));
        l.refresh((0, 1));
        l.insert((0, 5), 10, Insert::Hot, &b);
        assert!(!l.contains((0, 2)) && l.contains((0, 1)));
        assert!(read_layer_bytes("# h\n0\t5\n1 7\n").unwrap()[&1] == 7);
        assert!(read_layer_bytes("x").is_err());
    }
}
