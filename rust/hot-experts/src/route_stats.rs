//! Routing-trace statistics for the SSD tier (b50-ssd, li78 Stage 0 item 3): how many expert bytes a decode token
//! must fetch under a RAM budget, and how predictable the next layer's experts are (prefetch value).
//!
//! All functions work on decode tokens: `tokens[t]` = the token's MoE calls in layer order, `(layer, expert ids)`.

use std::collections::{BTreeMap, HashMap};
use verify_batch::trace::Record;

pub type Token = Vec<(u16, Vec<u16>)>;

/// Groups decode route records into tokens. A token ends at a `begin` record or when a route's layer is not above
/// the previous route's layer. Non-decode spans and prefill records are skipped; 0xFFFF ids are dropped.
pub fn decode_tokens(records: &[Record]) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut cur: Token = Vec::new();
    let mut decode = true;
    for r in records {
        match r {
            Record::Begin { decode: d, .. } => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                decode = *d;
            }
            Record::Prefill { .. } => {}
            Record::Route { layer, ids } => {
                if !decode {
                    continue;
                }
                if cur.last().is_some_and(|(l, _)| *l >= *layer) {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push((*layer, ids.iter().copied().filter(|&e| e != u16::MAX).collect()));
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CacheResult {
    pub accesses: u64,
    pub misses: u64,
    pub miss_bytes: u64,
    /// tokens counted (after warm-up)
    pub tokens: u64,
}

impl CacheResult {
    pub fn hit_rate(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            1.0 - self.misses as f64 / self.accesses as f64
        }
    }
    pub fn miss_bytes_per_token(&self) -> f64 {
        self.miss_bytes as f64 / self.tokens.max(1) as f64
    }
}

/// Global LRU over (layer, expert) with a byte budget. Tokens before `warmup` fill the cache but are not counted.
pub fn lru(tokens: &[Token], bytes: &dyn Fn(u16) -> u64, cap: u64, warmup: usize) -> CacheResult {
    let mut stamp_of: HashMap<(u16, u16), u64> = HashMap::new();
    let mut by_stamp: BTreeMap<u64, (u16, u16)> = BTreeMap::new();
    let (mut used, mut clock) = (0u64, 0u64);
    let mut r = CacheResult::default();
    for (t, tok) in tokens.iter().enumerate() {
        let count = t >= warmup;
        if count {
            r.tokens += 1;
        }
        for (layer, ids) in tok {
            let b = bytes(*layer);
            for &e in ids {
                clock += 1;
                let k = (*layer, e);
                if let Some(s) = stamp_of.insert(k, clock) {
                    by_stamp.remove(&s);
                    by_stamp.insert(clock, k);
                    if count {
                        r.accesses += 1;
                    }
                    continue;
                }
                if count {
                    r.accesses += 1;
                    r.misses += 1;
                    r.miss_bytes += b;
                }
                if b > cap {
                    stamp_of.remove(&k);
                    continue;
                }
                used += b;
                by_stamp.insert(clock, k);
                while used > cap {
                    let (&s, &old) = by_stamp.iter().next().unwrap();
                    by_stamp.remove(&s);
                    stamp_of.remove(&old);
                    used -= bytes(old.0);
                }
            }
        }
    }
    r
}

/// Static pin: the most-routed pairs of `train` (by count, until the byte budget is full) stay resident; every
/// other access of `test` is a miss.
pub fn pinned(train: &[Token], test: &[Token], bytes: &dyn Fn(u16) -> u64, cap: u64) -> CacheResult {
    let mut cnt: HashMap<(u16, u16), u64> = HashMap::new();
    for tok in train {
        for (l, ids) in tok {
            for &e in ids {
                *cnt.entry((*l, e)).or_insert(0) += 1;
            }
        }
    }
    let mut v: Vec<_> = cnt.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut pin = std::collections::HashSet::new();
    let mut used = 0;
    for ((l, e), _) in v {
        let b = bytes(l);
        if used + b > cap {
            continue;
        }
        used += b;
        pin.insert((l, e));
    }
    let mut r = CacheResult { tokens: test.len() as u64, ..Default::default() };
    for tok in test {
        for (l, ids) in tok {
            for &e in ids {
                r.accesses += 1;
                if !pin.contains(&(*l, e)) {
                    r.misses += 1;
                    r.miss_bytes += bytes(*l);
                }
            }
        }
    }
    r
}

/// Fraction of a token's (layer, expert) routes that the previous token also routed in that layer.
pub fn reuse_prev_token(tokens: &[Token]) -> f64 {
    let (mut same, mut all) = (0u64, 0u64);
    for w in tokens.windows(2) {
        let prev: HashMap<u16, &Vec<u16>> = w[0].iter().map(|(l, ids)| (*l, ids)).collect();
        for (l, ids) in &w[1] {
            all += ids.len() as u64;
            if let Some(p) = prev.get(l) {
                same += ids.iter().filter(|e| p.contains(e)).count() as u64;
            }
        }
    }
    same as f64 / all.max(1) as f64
}

#[derive(Debug, Clone, PartialEq)]
pub struct Recall {
    pub k: usize,
    /// co-occurrence predictor: next layer's experts scored by how often they followed this layer's experts
    pub cooc: f64,
    /// frequency-only baseline: the next layer's k most-routed experts
    pub freq: f64,
    /// previous token's experts of the next layer, topped up by frequency
    pub prev_token: f64,
}

/// Next-layer predictability, trained on `train`, measured on `test`: for each consecutive layer pair of a test
/// token, predict k experts of the later layer from the earlier layer's routed set and report recall.
pub fn next_layer_recall(train: &[Token], test: &[Token], k: usize) -> Recall {
    let mut cooc: HashMap<(u16, u16), HashMap<u16, u32>> = HashMap::new(); // (layer, expert) -> next-layer counts
    let mut freq: HashMap<u16, HashMap<u16, u32>> = HashMap::new();
    for tok in train {
        for (l, ids) in tok {
            let f = freq.entry(*l).or_default();
            for &e in ids {
                *f.entry(e).or_insert(0) += 1;
            }
        }
        for w in tok.windows(2) {
            for &e in &w[0].1 {
                let m = cooc.entry((w[0].0, e)).or_default();
                for &n in &w[1].1 {
                    *m.entry(n).or_insert(0) += 1;
                }
            }
        }
    }
    let top = |scores: &HashMap<u16, u32>, k: usize| -> Vec<u16> {
        let mut v: Vec<_> = scores.iter().map(|(&e, &c)| (e, c)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter().take(k).map(|(e, _)| e).collect()
    };
    let freq_top: HashMap<u16, Vec<u16>> = freq.iter().map(|(l, m)| (*l, top(m, k))).collect();
    let (mut hit_c, mut hit_f, mut hit_p, mut all) = (0u64, 0u64, 0u64, 0u64);
    let empty = Vec::new();
    for (ti, tok) in test.iter().enumerate() {
        let prev: HashMap<u16, &Vec<u16>> =
            if ti > 0 { test[ti - 1].iter().map(|(l, ids)| (*l, ids)).collect() } else { HashMap::new() };
        for w in tok.windows(2) {
            let (l1, ref want) = w[1];
            let mut s: HashMap<u16, u32> = HashMap::new();
            for &e in &w[0].1 {
                if let Some(m) = cooc.get(&(w[0].0, e)) {
                    for (&n, &c) in m {
                        *s.entry(n).or_insert(0) += c;
                    }
                }
            }
            let pc = top(&s, k);
            let pf = freq_top.get(&l1).unwrap_or(&empty);
            let mut pp: Vec<u16> = prev.get(&l1).map(|v| v.iter().copied().take(k).collect()).unwrap_or_default();
            for &e in pf {
                if pp.len() >= k {
                    break;
                }
                if !pp.contains(&e) {
                    pp.push(e);
                }
            }
            all += want.len() as u64;
            hit_c += want.iter().filter(|e| pc.contains(e)).count() as u64;
            hit_f += want.iter().filter(|e| pf.contains(e)).count() as u64;
            hit_p += want.iter().filter(|e| pp.contains(e)).count() as u64;
        }
    }
    let d = all.max(1) as f64;
    Recall { k, cooc: hit_c as f64 / d, freq: hit_f as f64 / d, prev_token: hit_p as f64 / d }
}

/// Which experts a prefetch of layer L reads while layer L-1 computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Predictor {
    /// the previous token's experts of layer L
    PrevToken,
    /// layer L experts that most often followed this token's layer L-1 experts (trained on `train`)
    Cooc,
    /// half from each, previous token first
    Union,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PrefetchResult {
    pub tokens: u64,
    /// misses that a decode step waits for (not cached, not prefetched)
    pub demand_miss_bytes: u64,
    /// bytes the prefetch read (overlapped with the previous layer's compute)
    pub prefetch_bytes: u64,
    /// prefetched experts that the token then routed
    pub prefetch_used: u64,
    pub prefetch_reads: u64,
}

/// Global LRU (byte budget) over `test`, plus a k-expert prefetch per layer before the layer runs. Prefetched
/// experts enter the cache like reads. `train` trains the co-occurrence predictor.
pub fn lru_prefetch(train: &[Token], test: &[Token], bytes: &dyn Fn(u16) -> u64, cap: u64, k: usize, pred: Predictor) -> PrefetchResult {
    let mut cooc: HashMap<(u16, u16), HashMap<u16, u32>> = HashMap::new();
    if pred != Predictor::PrevToken {
        for tok in train {
            for w in tok.windows(2) {
                for &e in &w[0].1 {
                    let m = cooc.entry((w[0].0, e)).or_default();
                    for &n in &w[1].1 {
                        *m.entry(n).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    let mut stamp_of: HashMap<(u16, u16), u64> = HashMap::new();
    let mut by_stamp: BTreeMap<u64, (u16, u16)> = BTreeMap::new();
    let (mut used, mut clock) = (0u64, 0u64);
    let mut r = PrefetchResult { tokens: test.len() as u64, ..Default::default() };
    let mut prefetched: std::collections::HashSet<(u16, u16)> = std::collections::HashSet::new();
    // returns true if the key was already cached
    let mut touch = |k: (u16, u16), stamp_of: &mut HashMap<(u16, u16), u64>, by_stamp: &mut BTreeMap<u64, (u16, u16)>, used: &mut u64| -> bool {
        clock += 1;
        if let Some(s) = stamp_of.insert(k, clock) {
            by_stamp.remove(&s);
            by_stamp.insert(clock, k);
            return true;
        }
        let b = bytes(k.0);
        if b > cap {
            stamp_of.remove(&k);
            return false;
        }
        by_stamp.insert(clock, k);
        *used += b;
        while *used > cap {
            let (&s, &old) = by_stamp.iter().next().unwrap();
            by_stamp.remove(&s);
            stamp_of.remove(&old);
            *used -= bytes(old.0);
        }
        false
    };
    for (ti, tok) in test.iter().enumerate() {
        let prev: HashMap<u16, &Vec<u16>> = if ti > 0 { test[ti - 1].iter().map(|(l, ids)| (*l, ids)).collect() } else { HashMap::new() };
        for (li, (layer, ids)) in tok.iter().enumerate() {
            if k > 0 {
                let mut want: Vec<u16> = Vec::new();
                let from_prev = match pred {
                    Predictor::PrevToken => k,
                    Predictor::Cooc => 0,
                    Predictor::Union => k / 2,
                };
                if let Some(p) = prev.get(layer) {
                    want.extend(p.iter().copied().take(from_prev));
                }
                if pred != Predictor::PrevToken && li > 0 {
                    let (pl, pids) = &tok[li - 1];
                    let mut sc: HashMap<u16, u32> = HashMap::new();
                    for &e in pids {
                        if let Some(m) = cooc.get(&(*pl, e)) {
                            for (&n, &c) in m {
                                *sc.entry(n).or_insert(0) += c;
                            }
                        }
                    }
                    let mut v: Vec<_> = sc.into_iter().collect();
                    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    for (e, _) in v {
                        if want.len() >= k {
                            break;
                        }
                        if !want.contains(&e) {
                            want.push(e);
                        }
                    }
                }
                for e in want {
                    if !touch((*layer, e), &mut stamp_of, &mut by_stamp, &mut used) {
                        r.prefetch_bytes += bytes(*layer);
                        r.prefetch_reads += 1;
                        prefetched.insert((*layer, e));
                    }
                }
            }
            for &e in ids {
                let key = (*layer, e);
                if prefetched.remove(&key) {
                    r.prefetch_used += 1;
                }
                if !touch(key, &mut stamp_of, &mut by_stamp, &mut used) {
                    r.demand_miss_bytes += bytes(*layer);
                }
            }
            prefetched.retain(|(l, _)| l != layer);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(layers: &[(u16, &[u16])]) -> Token {
        layers.iter().map(|(l, ids)| (*l, ids.to_vec())).collect()
    }

    #[test]
    fn groups_tokens_by_layer_order_and_begin() {
        let r = vec![
            Record::Route { layer: 0, ids: vec![1, 2] },
            Record::Route { layer: 1, ids: vec![3, u16::MAX] },
            Record::Route { layer: 0, ids: vec![4] }, // layer goes back: new token
            Record::Begin { epoch: 0, token: 0, decode: false },
            Record::Route { layer: 1, ids: vec![9] }, // prompt: skipped
            Record::Begin { epoch: 0, token: 1, decode: true },
            Record::Route { layer: 1, ids: vec![5] },
        ];
        let t = decode_tokens(&r);
        assert_eq!(t, vec![tok(&[(0, &[1, 2]), (1, &[3])]), tok(&[(0, &[4])]), tok(&[(1, &[5])])]);
    }

    #[test]
    fn lru_counts_and_evicts() {
        let b = |_l: u16| 10u64;
        let ts = vec![tok(&[(0, &[1, 2])]), tok(&[(0, &[1, 3])]), tok(&[(0, &[2])])];
        // cap 20 = two experts: t0 miss 1,2; t1 hit 1, miss 3 (evicts 2); t2 miss 2
        let r = lru(&ts, &b, 20, 0);
        assert_eq!((r.accesses, r.misses, r.miss_bytes, r.tokens), (5, 4, 40, 3));
        // warm-up excludes the first token from the stats
        let r = lru(&ts, &b, 20, 1);
        assert_eq!((r.accesses, r.misses), (3, 2));
        // big cache: only compulsory misses
        assert_eq!(lru(&ts, &b, 1000, 0).misses, 3);
        assert_eq!(lru(&ts, &b, 0, 0).misses, 5);
    }

    #[test]
    fn pin_and_reuse() {
        let b = |_l: u16| 10u64;
        let train = vec![tok(&[(0, &[1, 2])]), tok(&[(0, &[1, 3])])];
        let test = vec![tok(&[(0, &[1, 2])]), tok(&[(0, &[1, 4])])];
        let r = pinned(&train, &test, &b, 10); // pins (0,1) only
        assert_eq!((r.accesses, r.misses), (4, 2));
        assert!((reuse_prev_token(&test) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn cooccurrence_beats_frequency_on_a_deterministic_chain() {
        // layer 1's expert = layer 0's expert + 100; frequency alone cannot know which one
        let mk = |e: u16| tok(&[(0, &[e]), (1, &[e + 100])]);
        let train: Vec<Token> = (0..50).map(|i| mk(i % 10)).collect();
        let test: Vec<Token> = (0..20).map(|i| mk((i * 3) % 10)).collect();
        let r = next_layer_recall(&train, &test, 1);
        assert!((r.cooc - 1.0).abs() < 1e-12);
        assert!(r.freq <= 0.2);
    }

    #[test]
    fn prefetch_hides_repeated_experts() {
        let b = |_l: u16| 10u64;
        // the same two experts every token: with prev-token prefetch, only the first token has demand misses
        let test: Vec<Token> = (0..5).map(|_| tok(&[(0, &[1, 2]), (1, &[3, 4])])).collect();
        let none = lru_prefetch(&[], &test, &b, 0, 0, Predictor::PrevToken);
        assert_eq!(none.demand_miss_bytes, 5 * 4 * 10);
        // cap 0: prefetched experts cannot stay until use, so the reads are wasted and demand misses stay
        let p0 = lru_prefetch(&[], &test, &b, 0, 2, Predictor::PrevToken);
        assert_eq!((p0.prefetch_bytes, p0.demand_miss_bytes), (4 * 4 * 10, none.demand_miss_bytes));
        // cap large enough: prefetch adds nothing over plain LRU here (already cached), demand misses = first token only
        let p = lru_prefetch(&[], &test, &b, 1000, 2, Predictor::PrevToken);
        assert_eq!(p.demand_miss_bytes, 4 * 10);
        assert_eq!(p.prefetch_bytes, 0);
    }

    #[test]
    fn cooc_prefetch_turns_misses_into_prefetches() {
        let b = |_l: u16| 10u64;
        // layer 1 expert = layer 0 expert + 100, ten different chains; cache holds 2 experts only
        let mk = |e: u16| tok(&[(0, &[e]), (1, &[e + 100])]);
        let train: Vec<Token> = (0..50).map(|i| mk(i % 10)).collect();
        let test: Vec<Token> = (0..20).map(|i| mk((i * 3) % 10)).collect();
        let plain = lru_prefetch(&train, &test, &b, 20, 0, Predictor::Cooc);
        let pf = lru_prefetch(&train, &test, &b, 20, 1, Predictor::Cooc);
        assert_eq!(pf.prefetch_used, 20, "every layer-1 expert was prefetched");
        assert!(pf.demand_miss_bytes < plain.demand_miss_bytes);
        assert_eq!(pf.demand_miss_bytes + pf.prefetch_bytes, plain.demand_miss_bytes);
    }
}
