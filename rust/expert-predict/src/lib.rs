//! Host-side next-layer expert predictor (research/EXPERT-PREDICTOR.md, Stage A).
//!
//! Before layer l+1's router runs, score every expert e' of layer l+1 as
//!   sum over this token's layer-l experts e of P(e' at l+1 | e at l)    (training co-occurrence, rows cut to `row_k`)
//!   + w_prev   if e' was routed at layer l+1 on the previous token
//!   + w_static * P(e' at l+1)                                          (training frequency per decode token)
//! and return the best `m`, padded with the static rank. No model weights and no GPU work: the inputs are the expert
//! ids the CPU sink already holds.
//!
//! Table file `AEP00001` (little endian): n_layers u16, n_expert u16, row_k u16, w_prev f32, w_static f32,
//! layer ids u16 x n_layers, then per layer: prior u16 x n_expert (P * 65535), then per (layer except the last,
//! expert) row_k x (id u16, P(e'|e) * 65535 u16), id 0xFFFF = unused.

pub mod ffi;
pub mod sim;

pub use verify_batch::trace;

use std::collections::HashMap;
use trace::Token;

pub const MAGIC: &[u8; 8] = b"AEP00001";
pub const DEFAULT_ROW_K: usize = 128;
pub const DEFAULT_W_PREV: f32 = 0.5;
pub const DEFAULT_W_STATIC: f32 = 2.0;
const UNUSED: u16 = u16::MAX;

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub n_expert: usize,
    pub row_k: usize,
    pub w_prev: f32,
    pub w_static: f32,
    /// MoE layer ids in order; prediction goes from `layers[i]` to `layers[i + 1]`.
    pub layers: Vec<u16>,
    /// `prior[i][e]` = P(e routed at layers[i]) per decode token.
    pub prior: Vec<Vec<f32>>,
    /// `static_rank[i]` = experts of layers[i] by training frequency, best first (only experts seen at least once).
    pub static_rank: Vec<Vec<u16>>,
    /// `rows[i][e]` = successors at layers[i + 1] of expert e at layers[i], best first, at most `row_k`.
    pub rows: Vec<Vec<Vec<(u16, f32)>>>,
}

fn q16(p: f32) -> u16 {
    (p.clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn dq16(v: u16) -> f32 {
    v as f32 / 65535.0
}

/// Sort `(id, value)` heaviest first, ties by lower id, so the ranking does not depend on hash order.
fn sort_desc<T: Copy + PartialOrd>(v: &mut [(u16, T)]) {
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
}

impl Table {
    /// Build from decode tokens. `n_expert` bounds the ids (larger ids are an error).
    pub fn build(tokens: &[&Token], n_expert: usize, row_k: usize) -> Result<Table, String> {
        let mut layers: Vec<u16> = tokens.iter().flat_map(|t| t.layers.iter().map(|(l, _)| *l)).collect();
        layers.sort_unstable();
        layers.dedup();
        if layers.is_empty() {
            return Err("no decode routes".into());
        }
        let index: HashMap<u16, usize> = layers.iter().enumerate().map(|(i, &l)| (l, i)).collect();
        let nl = layers.len();
        let mut freq = vec![vec![0u64; n_expert]; nl];
        let mut src = vec![vec![0u64; n_expert]; nl];
        let mut co: Vec<HashMap<(u16, u16), u64>> = vec![HashMap::new(); nl.saturating_sub(1)];
        for t in tokens {
            let mut by_layer: Vec<Option<&Vec<i32>>> = vec![None; nl];
            for (l, ids) in &t.layers {
                for &e in ids {
                    if e < 0 || e as usize >= n_expert {
                        return Err(format!("expert id {e} out of range (n_expert {n_expert})"));
                    }
                    freq[index[l]][e as usize] += 1;
                }
                by_layer[index[l]] = Some(ids);
            }
            for i in 0..nl.saturating_sub(1) {
                let (Some(a), Some(b)) = (by_layer[i], by_layer[i + 1]) else { continue };
                for &e in a {
                    src[i][e as usize] += 1;
                    for &d in b {
                        *co[i].entry((e as u16, d as u16)).or_insert(0) += 1;
                    }
                }
            }
        }
        let ntok = tokens.len().max(1) as f32;
        let prior = freq.iter().map(|f| f.iter().map(|&c| c as f32 / ntok).collect()).collect();
        let static_rank = freq
            .iter()
            .map(|f| {
                let mut v: Vec<(u16, u64)> = f.iter().enumerate().filter(|(_, &c)| c > 0).map(|(e, &c)| (e as u16, c)).collect();
                sort_desc(&mut v);
                v.into_iter().map(|(e, _)| e).collect()
            })
            .collect();
        let mut rows = vec![vec![Vec::new(); n_expert]; nl.saturating_sub(1)];
        for (i, m) in co.iter().enumerate() {
            let mut grouped: Vec<Vec<(u16, u64)>> = vec![Vec::new(); n_expert];
            for (&(e, d), &c) in m {
                grouped[e as usize].push((d, c));
            }
            for (e, mut g) in grouped.into_iter().enumerate() {
                sort_desc(&mut g);
                g.truncate(row_k);
                rows[i][e] = g.into_iter().map(|(d, c)| (d, c as f32 / src[i][e] as f32)).collect();
            }
        }
        Ok(Table { n_expert, row_k, w_prev: DEFAULT_W_PREV, w_static: DEFAULT_W_STATIC, layers, prior, static_rank, rows })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        for v in [self.layers.len() as u16, self.n_expert as u16, self.row_k as u16] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.w_prev.to_le_bytes());
        b.extend_from_slice(&self.w_static.to_le_bytes());
        for l in &self.layers {
            b.extend_from_slice(&l.to_le_bytes());
        }
        for p in &self.prior {
            for &x in p {
                b.extend_from_slice(&q16(x).to_le_bytes());
            }
        }
        for layer in &self.rows {
            for row in layer {
                for j in 0..self.row_k {
                    let (d, p) = row.get(j).map(|&(d, p)| (d, q16(p))).unwrap_or((UNUSED, 0));
                    b.extend_from_slice(&d.to_le_bytes());
                    b.extend_from_slice(&p.to_le_bytes());
                }
            }
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Table, String> {
        if b.len() < 22 || &b[..8] != MAGIC {
            return Err("not an AEP00001 table".into());
        }
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let f32_at = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let (nl, ne, rk) = (u16_at(8) as usize, u16_at(10) as usize, u16_at(12) as usize);
        let (w_prev, w_static) = (f32_at(14), f32_at(18));
        let need = 22 + 2 * nl + 2 * nl * ne + 4 * nl.saturating_sub(1) * ne * rk;
        if nl == 0 || ne == 0 || b.len() != need {
            return Err(format!("table size {} != expected {need}", b.len()));
        }
        let mut at = 22;
        let layers: Vec<u16> = (0..nl).map(|i| u16_at(at + 2 * i)).collect();
        at += 2 * nl;
        let mut prior = Vec::with_capacity(nl);
        for _ in 0..nl {
            prior.push((0..ne).map(|e| dq16(u16_at(at + 2 * e))).collect::<Vec<f32>>());
            at += 2 * ne;
        }
        let mut rows = Vec::with_capacity(nl.saturating_sub(1));
        for _ in 0..nl.saturating_sub(1) {
            let mut layer = Vec::with_capacity(ne);
            for _ in 0..ne {
                let mut row = Vec::new();
                for j in 0..rk {
                    let d = u16_at(at + 4 * j);
                    if d != UNUSED {
                        if d as usize >= ne {
                            return Err(format!("successor id {d} out of range"));
                        }
                        row.push((d, dq16(u16_at(at + 4 * j + 2))));
                    }
                }
                at += 4 * rk;
                layer.push(row);
            }
            rows.push(layer);
        }
        let static_rank = prior
            .iter()
            .map(|p: &Vec<f32>| {
                let mut v: Vec<(u16, f32)> = p.iter().enumerate().filter(|(_, &x)| x > 0.0).map(|(e, &x)| (e as u16, x)).collect();
                sort_desc(&mut v);
                v.into_iter().map(|(e, _)| e).collect()
            })
            .collect();
        Ok(Table { n_expert: ne, row_k: rk, w_prev, w_static, layers, prior, static_rank, rows })
    }

    pub fn layer_index(&self, layer: u16) -> Option<usize> {
        self.layers.binary_search(&layer).ok()
    }
}

/// Which score terms to use (the `eval` ablation); `Mix` is what the engine runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Static,
    Prev,
    Markov,
    Mix,
}

/// One sequence's predictor state: the experts each layer routed on the previous token.
pub struct Predictor<'a> {
    pub table: &'a Table,
    prev: Vec<Vec<u16>>,
    scores: Vec<f32>,
}

impl<'a> Predictor<'a> {
    pub fn new(table: &'a Table) -> Self {
        Predictor { table, prev: vec![Vec::new(); table.layers.len()], scores: vec![0.0; table.n_expert] }
    }

    /// Forget the previous token (new request).
    pub fn reset(&mut self) {
        self.prev.iter_mut().for_each(Vec::clear);
    }

    /// Record layer `layer`'s routed experts for this token and predict the next MoE layer's best `m` into `out`
    /// (cleared first). Returns the next layer id, or None if `layer` is unknown or the last MoE layer.
    /// Ids outside the table are ignored.
    pub fn observe_and_predict(&mut self, layer: u16, ids: &[i32], m: usize, mode: Mode, out: &mut Vec<u16>) -> Option<u16> {
        out.clear();
        let i = self.table.layer_index(layer)?;
        let ne = self.table.n_expert;
        let cur: Vec<u16> = ids.iter().filter(|&&e| e >= 0 && (e as usize) < ne).map(|&e| e as u16).collect();
        if i + 1 >= self.table.layers.len() {
            self.prev[i] = cur;
            return None;
        }
        let t = self.table;
        self.scores.iter_mut().for_each(|s| *s = 0.0);
        if matches!(mode, Mode::Markov | Mode::Mix) {
            for &e in &cur {
                for &(d, p) in &t.rows[i][e as usize] {
                    self.scores[d as usize] += p;
                }
            }
        }
        if matches!(mode, Mode::Prev | Mode::Mix) {
            let w = if mode == Mode::Prev { 1.0 } else { t.w_prev };
            for &e in &self.prev[i + 1] {
                self.scores[e as usize] += w;
            }
        }
        if mode == Mode::Mix {
            for (s, &p) in self.scores.iter_mut().zip(&t.prior[i + 1]) {
                *s += t.w_static * p;
            }
        }
        let mut cand: Vec<(u16, f32)> = self.scores.iter().enumerate().filter(|(_, &s)| s > 0.0).map(|(e, &s)| (e as u16, s)).collect();
        if cand.len() > m {
            cand.select_nth_unstable_by(m, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            cand.truncate(m);
        }
        sort_desc(&mut cand);
        out.extend(cand.iter().map(|&(e, _)| e));
        for &e in &t.static_rank[i + 1] {
            if out.len() >= m {
                break;
            }
            if !out.contains(&e) {
                out.push(e);
            }
        }
        self.prev[i] = cur;
        Some(t.layers[i + 1])
    }
}

/// Recall of a ranked prediction list at the cutoffs `SCORE_CUTS` (prefixes of the list), summed over calls. Used to
/// compare the graph's router hint with `Predictor` on the same tokens (research/EXPERT-PREDICTOR.md gate 1).
pub const SCORE_CUTS: [usize; 4] = [10, 16, 32, 64];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Score {
    pub calls: u64,
    pub actual: u64,
    pub hits: [u64; 4],
}

impl Score {
    /// `ranked` best first (may repeat ids or hold negatives: both ignored); `actual` the experts the layer routed.
    pub fn add(&mut self, ranked: &[i32], actual: &[i32]) {
        let act: Vec<i32> = actual.iter().copied().filter(|&e| e >= 0).collect();
        if act.is_empty() {
            return;
        }
        self.calls += 1;
        self.actual += act.len() as u64;
        let mut seen: Vec<i32> = Vec::new();
        for (ci, &cut) in SCORE_CUTS.iter().enumerate() {
            seen.clear();
            for &e in ranked.iter().take(cut) {
                if e >= 0 && !seen.contains(&e) {
                    seen.push(e);
                }
            }
            self.hits[ci] += act.iter().filter(|e| seen.contains(e)).count() as u64;
        }
    }

    pub fn recall(&self) -> [f64; 4] {
        let d = self.actual.max(1) as f64;
        [self.hits[0] as f64 / d, self.hits[1] as f64 / d, self.hits[2] as f64 / d, self.hits[3] as f64 / d]
    }

    pub fn report(&self, name: &str) -> String {
        let r = self.recall();
        format!("{name}: calls {} routes {} recall@10 {:.3} @16 {:.3} @32 {:.3} @64 {:.3}", self.calls, self.actual, r[0], r[1], r[2], r[3])
    }
}

/// Held-out split: every third request segment (1, 4, 7, ...) is test, as tools/route_predict.py.
pub fn split(tokens: &[Token]) -> (Vec<&Token>, Vec<&Token>) {
    let mut segs: Vec<u32> = tokens.iter().map(|t| t.segment).collect();
    segs.sort_unstable();
    segs.dedup();
    let test: Vec<u32> = if segs.len() >= 3 { segs.iter().skip(1).step_by(3).copied().collect() } else { segs.last().copied().into_iter().collect() };
    tokens.iter().partition(|t| !test.contains(&t.segment))
}

/// recall@m of the next layer's experts over `test` (tokens in order; state resets at a segment change).
pub fn recall(table: &Table, test: &[&Token], m: usize, mode: Mode) -> f64 {
    let mut p = Predictor::new(table);
    let (mut hit, mut total) = (0u64, 0u64);
    let mut out = Vec::new();
    let mut seg = None;
    for t in test {
        if seg != Some(t.segment) {
            p.reset();
            seg = Some(t.segment);
        }
        let by_layer: HashMap<u16, &Vec<i32>> = t.layers.iter().map(|(l, ids)| (*l, ids)).collect();
        for (l, ids) in &t.layers {
            let Some(next) = p.observe_and_predict(*l, ids, m, mode, &mut out) else { continue };
            let Some(actual) = by_layer.get(&next) else { continue };
            total += actual.len() as u64;
            hit += actual.iter().filter(|&&e| e >= 0 && out.contains(&(e as u16))).count() as u64;
        }
    }
    if total == 0 { 0.0 } else { hit as f64 / total as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(segment: u32, layers: &[(u16, &[i32])]) -> Token {
        Token { segment, layers: layers.iter().map(|(l, ids)| (*l, ids.to_vec())).collect() }
    }

    fn sample() -> Vec<Token> {
        // layer 3 -> layer 5: expert 1 is always followed by 7, expert 2 by 6
        vec![
            tok(0, &[(3, &[1, 2]), (5, &[7, 6])]),
            tok(0, &[(3, &[1]), (5, &[7])]),
            tok(0, &[(3, &[2]), (5, &[6, 0])]),
        ]
    }

    #[test]
    fn build_counts_and_predicts() {
        let toks = sample();
        let refs: Vec<&Token> = toks.iter().collect();
        let t = Table::build(&refs, 8, 4).unwrap();
        assert_eq!(t.layers, vec![3, 5]);
        assert_eq!(t.rows[0][1][0].0, 7);
        assert!((t.rows[0][1][0].1 - 1.0).abs() < 1e-6);
        assert_eq!(t.static_rank[1][..2], [6, 7]);
        let mut p = Predictor::new(&t);
        let mut out = Vec::new();
        assert_eq!(p.observe_and_predict(3, &[1], 1, Mode::Markov, &mut out), Some(5));
        assert_eq!(out, vec![7]);
        // last layer: no prediction, but recorded as prev
        assert_eq!(p.observe_and_predict(5, &[0], 2, Mode::Mix, &mut out), None);
        assert!(out.is_empty());
        // next token: Prev mode returns last token's layer-5 set, padded with the static rank
        p.observe_and_predict(3, &[1], 3, Mode::Prev, &mut out);
        assert_eq!(out, vec![0, 6, 7]);
        // unknown layer and out-of-range ids
        assert_eq!(p.observe_and_predict(4, &[1], 2, Mode::Mix, &mut out), None);
        assert!(p.observe_and_predict(3, &[99, -1], 2, Mode::Mix, &mut out).is_some());
        assert_eq!(out.len(), 2);
        assert!(Table::build(&[&tok(0, &[(1, &[9])])], 8, 4).is_err());
    }

    #[test]
    fn bytes_roundtrip() {
        let toks = sample();
        let refs: Vec<&Token> = toks.iter().collect();
        let t = Table::build(&refs, 8, 4).unwrap();
        let b = t.to_bytes();
        assert_eq!(b.len(), 22 + 2 * 2 + 2 * 2 * 8 + 4 * 8 * 4);
        let r = Table::from_bytes(&b).unwrap();
        assert_eq!((r.layers.clone(), r.n_expert, r.row_k), (t.layers.clone(), 8, 4));
        assert_eq!(r.static_rank, t.static_rank);
        assert_eq!(r.rows[0][2].iter().map(|x| x.0).collect::<Vec<_>>(), t.rows[0][2].iter().map(|x| x.0).collect::<Vec<_>>());
        assert!(Table::from_bytes(&b[..b.len() - 1]).is_err());
        assert!(Table::from_bytes(b"AEP00002").is_err());
    }

    #[test]
    fn score_prefix_recall() {
        let mut s = Score::default();
        let ranked: Vec<i32> = (0..40).collect();
        s.add(&ranked, &[0, 5, 12, 33, 99]);
        s.add(&[3, 3, -1], &[3]);
        s.add(&ranked, &[]);
        assert_eq!((s.calls, s.actual), (2, 6));
        assert_eq!(s.hits, [3, 4, 4, 5]);
        assert!(s.report("hint").starts_with("hint: calls 2 routes 6 recall@10 0.500"));
    }

    #[test]
    fn split_every_third_segment() {
        let toks: Vec<Token> = (0..6).map(|s| tok(s, &[(0, &[1])])).collect();
        let (train, test) = split(&toks);
        assert_eq!(test.iter().map(|t| t.segment).collect::<Vec<_>>(), vec![1, 4]);
        assert_eq!(train.len(), 4);
    }
}
