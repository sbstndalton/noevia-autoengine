//! Tier simulator: replays decode routing through GPU1 (pinned), GPU0 (refill), RAM and NVMe under a policy.
//!
//! Every access (token, layer, expert) is served by the first tier that holds the expert: GPU1, GPU0, RAM, else
//! NVMe. Tiers are slot arenas of one stride each (the sink's RAM cache and the SYCL tier both use one stride for all
//! layers), so their capacity is a slot count; NVMe misses cost the expert's real bytes.
//!
//! Scores: a decayed selection count `c * 2^-(now - t)/h` (h = half-life in tokens) orders like `log2(c) + t/h`, which
//! does not change between accesses, so each tier keeps its residents in a static ordered set (lazy decay). h = inf is
//! plain LFU; LRU is `t`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::trace::Token;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Lru,
    /// decayed count with this half-life in tokens (f64::INFINITY = LFU)
    Decay(f64),
    /// ARC (Megiddo & Modha 2003): recency list T1 + frequency list T2 with ghost lists and an adaptive split
    /// (RAM tier only; `guarded` and `min_count` do not apply)
    Arc,
}

#[derive(Clone, Debug)]
pub struct TierCfg {
    pub slots: usize,
    pub score: Score,
    /// admit a miss only when its score beats the victim's (TinyLFU-style); false = always admit
    pub guarded: bool,
    /// slots split evenly per layer (the sink's "uniform" allocation); false = one global pool
    pub per_layer: bool,
    /// a miss is admitted only once its decayed count reaches this (the slot table's minimum_count before pricing)
    pub min_count: f64,
}

#[derive(Clone, Debug)]
pub enum PinnedCfg {
    None,
    /// a fixed set of keys (layer * n_experts + expert), loaded before the first token
    Static(Vec<u32>),
    /// the SYCL tier's promotion today: after `warmup` tokens, an expert whose decayed count (half-life 16) ranks in
    /// its layer's top `slots / layers` is pinned on access, until the layer quota fills; never evicted
    Promote { slots: usize, warmup: u64 },
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub name: String,
    pub pinned: PinnedCfg,
    pub gpu0: TierCfg,
    pub ram: TierCfg,
    /// a RAM copy is dropped when GPU0 admits the expert (exclusive); false keeps the backup (inclusive, today)
    pub exclusive: bool,
    /// the RAM cache's heat counts every access; false = only GPU misses (today: GPU hits never reach the RAM cache)
    pub ram_heat_all: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Result {
    pub name: String,
    pub tokens: u64,
    pub accesses: u64,
    pub gpu1: u64,
    pub gpu0: u64,
    pub ram: u64,
    pub nvme: u64,
    pub nvme_bytes: u64,
    pub ram_hit_bytes: u64,
    pub gpu_hit_bytes: u64,
    pub gpu0_uploads: u64,
    pub gpu0_upload_bytes: u64,
}

impl Result {
    pub fn rate(&self, n: u64) -> f64 {
        if self.accesses == 0 { 0.0 } else { n as f64 / self.accesses as f64 }
    }
    pub fn nvme_mb_per_token(&self) -> f64 {
        if self.tokens == 0 { 0.0 } else { self.nvme_bytes as f64 / self.tokens as f64 / 1e6 }
    }
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct F(f64);
impl Eq for F {}
impl Ord for F {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Selection statistics of every key under one score.
struct Heat {
    score: Score,
    count: Vec<f64>,
    last: Vec<f64>,
}

impl Heat {
    fn new(n: usize, score: Score) -> Self {
        Heat { score, count: vec![0.0; n], last: vec![f64::NEG_INFINITY; n] }
    }
    fn touch(&mut self, k: usize, now: f64) {
        match self.score {
            Score::Lru | Score::Arc => {}
            Score::Decay(h) => {
                let c = self.count[k];
                self.count[k] = if c == 0.0 || h.is_infinite() { c + 1.0 } else { c * (-(now - self.last[k]) / h).exp2() + 1.0 };
            }
        }
        self.last[k] = now;
    }
    /// static order key (see module doc)
    fn prio(&self, k: usize) -> f64 {
        match self.score {
            Score::Lru | Score::Arc => self.last[k],
            Score::Decay(h) if h.is_infinite() => self.count[k],
            Score::Decay(h) => {
                if self.count[k] <= 0.0 { f64::NEG_INFINITY } else { self.count[k].log2() + self.last[k] / h }
            }
        }
    }
}

struct Tier {
    cfg: TierCfg,
    heat: Heat,
    resident: Vec<bool>,
    order: Vec<BTreeSet<(F, u32)>>, // per pool
    prio: Vec<f64>,
    pool_cap: Vec<usize>,
    n_experts: usize,
}

impl Tier {
    fn new(cfg: &TierCfg, n_keys: usize, n_layers: usize, n_experts: usize) -> Self {
        let pools = if cfg.per_layer { n_layers.max(1) } else { 1 };
        let mut pool_cap = vec![cfg.slots / pools; pools];
        for c in pool_cap.iter_mut().take(cfg.slots % pools) {
            *c += 1;
        }
        Tier {
            cfg: cfg.clone(),
            heat: Heat::new(n_keys, cfg.score),
            resident: vec![false; n_keys],
            order: (0..pools).map(|_| BTreeSet::new()).collect(),
            prio: vec![0.0; n_keys],
            pool_cap,
            n_experts,
        }
    }
    fn pool(&self, k: usize) -> usize {
        if self.cfg.per_layer { k / self.n_experts } else { 0 }
    }
    fn touch(&mut self, k: usize, now: f64) {
        self.heat.touch(k, now);
        if self.resident[k] {
            let p = self.pool(k);
            self.order[p].remove(&(F(self.prio[k]), k as u32));
            self.prio[k] = self.heat.prio(k);
            self.order[p].insert((F(self.prio[k]), k as u32));
        }
    }
    fn remove(&mut self, k: usize) {
        if self.resident[k] {
            let p = self.pool(k);
            self.order[p].remove(&(F(self.prio[k]), k as u32));
            self.resident[k] = false;
        }
    }
    /// Admit k (already touched). Returns true if it became resident.
    fn admit(&mut self, k: usize) -> bool {
        if self.cfg.slots == 0 || self.resident[k] {
            return false;
        }
        let p = self.pool(k);
        if self.pool_cap[p] == 0 {
            return false;
        }
        let pr = self.heat.prio(k);
        if self.cfg.min_count > 0.0 && self.heat.count[k] < self.cfg.min_count {
            return false;
        }
        if self.order[p].len() >= self.pool_cap[p] {
            let &(F(vp), v) = self.order[p].iter().next().unwrap();
            if self.cfg.guarded && vp >= pr {
                return false;
            }
            self.order[p].remove(&(F(vp), v));
            self.resident[v as usize] = false;
        }
        self.prio[k] = pr;
        self.order[p].insert((F(pr), k as u32));
        self.resident[k] = true;
        true
    }
}

/// An LRU-ordered key list (stamp order).
#[derive(Default)]
struct Lru {
    by_stamp: BTreeMap<u64, u32>,
    stamp: HashMap<u32, u64>,
}

impl Lru {
    fn len(&self) -> usize {
        self.stamp.len()
    }
    fn contains(&self, k: u32) -> bool {
        self.stamp.contains_key(&k)
    }
    fn push(&mut self, k: u32, clock: &mut u64) {
        self.remove(k);
        *clock += 1;
        self.by_stamp.insert(*clock, k);
        self.stamp.insert(k, *clock);
    }
    fn remove(&mut self, k: u32) -> bool {
        match self.stamp.remove(&k) {
            Some(s) => {
                self.by_stamp.remove(&s);
                true
            }
            None => false,
        }
    }
    fn pop_lru(&mut self) -> Option<u32> {
        let (&s, &k) = self.by_stamp.iter().next()?;
        self.by_stamp.remove(&s);
        self.stamp.remove(&k);
        Some(k)
    }
}

/// One ARC pool of `c` slots.
struct ArcPool {
    c: usize,
    p: f64,
    t1: Lru,
    t2: Lru,
    b1: Lru,
    b2: Lru,
    clock: u64,
}

impl ArcPool {
    fn new(c: usize) -> Self {
        ArcPool { c, p: 0.0, t1: Lru::default(), t2: Lru::default(), b1: Lru::default(), b2: Lru::default(), clock: 0 }
    }
    fn resident(&self, k: u32) -> bool {
        self.t1.contains(k) || self.t2.contains(k)
    }
    fn hit(&mut self, k: u32) {
        if self.t1.remove(k) || self.t2.contains(k) {
            self.t2.push(k, &mut self.clock);
        }
    }
    fn replace(&mut self, in_b2: bool) {
        // only a full pool evicts (exclusive removals leave free slots that ghosts must not hide)
        if self.t1.len() + self.t2.len() < self.c {
            return;
        }
        let t1 = self.t1.len() as f64;
        if t1 > 0.0 && (t1 > self.p || (in_b2 && t1 == self.p)) {
            if let Some(v) = self.t1.pop_lru() {
                self.b1.push(v, &mut self.clock);
            }
        } else if let Some(v) = self.t2.pop_lru() {
            self.b2.push(v, &mut self.clock);
        } else if let Some(v) = self.t1.pop_lru() {
            self.b1.push(v, &mut self.clock);
        }
    }
    /// a miss: admitted (ARC always admits)
    fn miss(&mut self, k: u32) {
        if self.c == 0 {
            return;
        }
        let c = self.c as f64;
        if self.b1.contains(k) {
            let d = (self.b2.len() as f64 / self.b1.len().max(1) as f64).max(1.0);
            self.p = (self.p + d).min(c);
            self.replace(false);
            self.b1.remove(k);
            self.t2.push(k, &mut self.clock);
        } else if self.b2.contains(k) {
            let d = (self.b1.len() as f64 / self.b2.len().max(1) as f64).max(1.0);
            self.p = (self.p - d).max(0.0);
            self.replace(true);
            self.b2.remove(k);
            self.t2.push(k, &mut self.clock);
        } else {
            let l1 = self.t1.len() + self.b1.len();
            let total = l1 + self.t2.len() + self.b2.len();
            if l1 >= self.c {
                if self.t1.len() < self.c {
                    self.b1.pop_lru();
                    self.replace(false);
                } else if self.t1.len() + self.t2.len() >= self.c {
                    self.t1.pop_lru();
                }
            } else if total >= self.c {
                if total >= 2 * self.c {
                    self.b2.pop_lru();
                }
                self.replace(false);
            }
            self.t1.push(k, &mut self.clock);
        }
    }
    /// dropped without a ghost (exclusive: GPU0 took the expert)
    fn drop_key(&mut self, k: u32) {
        self.t1.remove(k);
        self.t2.remove(k);
    }
}

/// The RAM tier: a scored slot pool, or ARC.
enum Ram {
    Scored(Tier),
    Arc { pools: Vec<ArcPool>, per_layer: bool, n_experts: usize },
}

impl Ram {
    fn new(cfg: &TierCfg, n_keys: usize, n_layers: usize, n_experts: usize) -> Self {
        if cfg.score != Score::Arc {
            return Ram::Scored(Tier::new(cfg, n_keys, n_layers, n_experts));
        }
        let pools = if cfg.per_layer { n_layers.max(1) } else { 1 };
        let caps: Vec<usize> = (0..pools).map(|i| cfg.slots / pools + usize::from(i < cfg.slots % pools)).collect();
        Ram::Arc { pools: caps.into_iter().map(ArcPool::new).collect(), per_layer: cfg.per_layer, n_experts }
    }
    fn pool(per_layer: bool, n_experts: usize, k: usize) -> usize {
        if per_layer { k / n_experts } else { 0 }
    }
    fn touch(&mut self, k: usize, now: f64) {
        match self {
            Ram::Scored(t) => t.touch(k, now),
            Ram::Arc { pools, per_layer, n_experts } => pools[Self::pool(*per_layer, *n_experts, k)].hit(k as u32),
        }
    }
    fn resident(&self, k: usize) -> bool {
        match self {
            Ram::Scored(t) => t.resident[k],
            Ram::Arc { pools, per_layer, n_experts } => pools[Self::pool(*per_layer, *n_experts, k)].resident(k as u32),
        }
    }
    fn admit(&mut self, k: usize) {
        match self {
            Ram::Scored(t) => {
                t.admit(k);
            }
            Ram::Arc { pools, per_layer, n_experts } => pools[Self::pool(*per_layer, *n_experts, k)].miss(k as u32),
        }
    }
    fn remove(&mut self, k: usize) {
        match self {
            Ram::Scored(t) => t.remove(k),
            Ram::Arc { pools, per_layer, n_experts } => pools[Self::pool(*per_layer, *n_experts, k)].drop_key(k as u32),
        }
    }
}

/// Replays `tokens` (decode only) under `policy`. `bytes[key]` = expert bytes.
pub fn run(policy: &Policy, tokens: &[Token], bytes: &[u64], n_layers: usize, n_experts: usize) -> Result {
    let n_keys = n_layers * n_experts;
    let mut g0 = Tier::new(&policy.gpu0, n_keys, n_layers, n_experts);
    let mut ram = Ram::new(&policy.ram, n_keys, n_layers, n_experts);
    let mut pinned = vec![false; n_keys];
    let mut pin_layer = vec![0usize; n_layers];
    let mut pin_heat = Heat::new(n_keys, Score::Decay(16.0));
    let (promote_quota, warmup) = match &policy.pinned {
        PinnedCfg::Static(keys) => {
            for &k in keys {
                if (k as usize) < n_keys {
                    pinned[k as usize] = true;
                }
            }
            (0, 0)
        }
        PinnedCfg::Promote { slots, warmup } => ((*slots / n_layers.max(1)).max(1), *warmup),
        PinnedCfg::None => (0, 0),
    };
    let mut r = Result { name: policy.name.clone(), ..Default::default() };
    for (ti, tok) in tokens.iter().enumerate() {
        let now = ti as f64;
        r.tokens += 1;
        for (layer, ids) in &tok.layers {
            let l = *layer as usize;
            if l >= n_layers {
                continue;
            }
            let mut seen: HashSet<u16> = HashSet::new();
            for &e in ids {
                if !seen.insert(e) || (e as usize) >= n_experts {
                    continue;
                }
                let k = l * n_experts + e as usize;
                let b = bytes[k];
                r.accesses += 1;
                pin_heat.touch(k, now);
                g0.touch(k, now);
                if policy.ram_heat_all {
                    ram.touch(k, now);
                }
                if pinned[k] {
                    r.gpu1 += 1;
                    r.gpu_hit_bytes += b;
                    continue;
                }
                // promotion (today's SYCL tier): rank within the layer's top quota by its own decayed count
                if promote_quota > 0 && ti as u64 >= warmup && pin_layer[l] < promote_quota {
                    let mine = pin_heat.count[k] * (-(now - pin_heat.last[k]) / 16.0).exp2();
                    let base = l * n_experts;
                    let better = (0..n_experts)
                        .filter(|&j| {
                            let kj = base + j;
                            !pinned[kj] && kj != k && pin_heat.count[kj] * (-(now - pin_heat.last[kj]) / 16.0).exp2() > mine
                        })
                        .count();
                    if mine >= 1.0 && better < promote_quota - pin_layer[l] {
                        pinned[k] = true;
                        pin_layer[l] += 1;
                        g0.remove(k);
                    }
                }
                if g0.resident[k] {
                    r.gpu0 += 1;
                    r.gpu_hit_bytes += b;
                    continue;
                }
                if pinned[k] {
                    // just promoted from a miss: the payload the sink offers is copied once to GPU1
                    r.gpu1 += 1;
                    r.gpu_hit_bytes += b;
                    continue;
                }
                if !policy.ram_heat_all {
                    ram.touch(k, now);
                }
                let in_ram = ram.resident(k);
                if in_ram {
                    r.ram += 1;
                    r.ram_hit_bytes += b;
                } else {
                    r.nvme += 1;
                    r.nvme_bytes += b;
                }
                if g0.admit(k) {
                    r.gpu0_uploads += 1;
                    r.gpu0_upload_bytes += b;
                    if policy.exclusive {
                        ram.remove(k);
                    }
                } else if !in_ram {
                    ram.admit(k);
                }
            }
        }
    }
    r
}

/// Keys ranked by selection count over `tokens` (descending), ties by lower key.
pub fn rank_by_frequency(tokens: &[Token], n_layers: usize, n_experts: usize) -> Vec<(u32, u64)> {
    let mut c = vec![0u64; n_layers * n_experts];
    for t in tokens {
        for (l, ids) in &t.layers {
            let mut seen: HashSet<u16> = HashSet::new();
            for &e in ids {
                if (*l as usize) < n_layers && (e as usize) < n_experts && seen.insert(e) {
                    c[*l as usize * n_experts + e as usize] += 1;
                }
            }
        }
    }
    let mut v: Vec<(u32, u64)> = c.into_iter().enumerate().map(|(k, n)| (k as u32, n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(seq: &[&[u16]]) -> Vec<Token> {
        seq.iter().map(|ids| Token { segment: 0, offset: 0, layers: vec![(0, ids.to_vec())], id: None }).collect()
    }

    fn tier(slots: usize, score: Score) -> TierCfg {
        TierCfg { slots, score, guarded: false, per_layer: false, min_count: 0.0 }
    }

    #[test]
    fn lru_vs_lfu() {
        // 0 is hot, 1..4 stream through: LFU with 1 RAM slot keeps 0; LRU keeps the last one
        let t = toks(&[&[0], &[1], &[0], &[2], &[0], &[3], &[0], &[4], &[0]]);
        let bytes = vec![10u64; 8];
        let mk = |score| Policy {
            name: "x".into(),
            pinned: PinnedCfg::None,
            gpu0: tier(0, Score::Lru),
            ram: tier(1, score),
            exclusive: false,
            ram_heat_all: true,
        };
        let lfu = run(&mk(Score::Decay(f64::INFINITY)), &t, &bytes, 1, 8);
        let lru = run(&mk(Score::Lru), &t, &bytes, 1, 8);
        assert_eq!(lfu.accesses, 9);
        // LFU, always admit: a newcomer (count 1) evicts the only resident; but 0's count is higher only when guarded
        let guarded = Policy { ram: TierCfg { guarded: true, ..tier(1, Score::Decay(f64::INFINITY)) }, ..mk(Score::Lru) };
        let g = run(&guarded, &t, &bytes, 1, 8);
        assert_eq!(g.ram, 4); // 0 stays after its first admission
        assert_eq!(lru.ram, 0);
        assert_eq!(lfu.nvme_bytes + lfu.ram_hit_bytes, 90);
    }

    #[test]
    fn static_pinned_and_tiers() {
        let t = toks(&[&[0, 1], &[0, 2], &[0, 1]]);
        let bytes = vec![5u64; 4];
        let p = Policy {
            name: "s".into(),
            pinned: PinnedCfg::Static(vec![0]),
            gpu0: tier(1, Score::Lru),
            ram: tier(0, Score::Lru),
            exclusive: true,
            ram_heat_all: true,
        };
        let r = run(&p, &t, &bytes, 1, 4);
        assert_eq!(r.gpu1, 3);
        assert_eq!(r.nvme, 3); // 1, 2, 1 (2 evicted 1 from the one GPU0 slot)
        assert_eq!(r.gpu0, 0);
        assert_eq!(rank_by_frequency(&t, 1, 4)[0], (0, 3));
    }

    #[test]
    fn arc_keeps_frequent_under_a_scan() {
        // 0 and 1 are used twice (ARC's T2), then a scan of 6 experts passes a 3-slot cache: ARC keeps 0 and 1, LRU not
        let mut seq: Vec<Vec<u16>> = Vec::new();
        for round in 0..4u16 {
            seq.extend([vec![0], vec![1], vec![0], vec![1]]);
            seq.extend((0..6u16).map(|i| vec![2 + round * 6 + i]));
        }
        let refs: Vec<&[u16]> = seq.iter().map(|v| v.as_slice()).collect();
        let t = toks(&refs);
        let bytes = vec![1u64; 32];
        let mk = |score| Policy {
            name: "x".into(),
            pinned: PinnedCfg::None,
            gpu0: tier(0, Score::Lru),
            ram: tier(3, score),
            exclusive: false,
            ram_heat_all: true,
        };
        let arc = run(&mk(Score::Arc), &t, &bytes, 1, 32);
        let lru = run(&mk(Score::Lru), &t, &bytes, 1, 32);
        assert_eq!(lru.ram, 8); // only the second use within each round
        assert!(arc.ram >= 14, "arc {}", arc.ram); // and the first use of rounds 2..4
    }

    #[test]
    fn per_layer_pools() {
        let t = vec![Token { segment: 0, offset: 0, layers: vec![(0, vec![0]), (1, vec![0])], id: None }; 3];
        let bytes = vec![1u64; 4];
        let p = Policy {
            name: "p".into(),
            pinned: PinnedCfg::None,
            gpu0: TierCfg { slots: 2, score: Score::Lru, guarded: false, per_layer: true, min_count: 0.0 },
            ram: tier(0, Score::Lru),
            exclusive: false,
            ram_heat_all: true,
        };
        let r = run(&p, &t, &bytes, 2, 2);
        assert_eq!(r.gpu0, 4);
        assert_eq!(r.nvme, 2);
    }
}
