//! Hot-expert ranking (PowerInfer-style placement, ideas only; MIT code here): a profile's (layer, expert) selection
//! counts, ordered by value = count x expert bytes. Every tier slot has one stride, so the knapsack of a tier with N
//! slots is the first N entries of this order.
//!
//! The runtime reads it from `AE_EXPERT_RANKING=<tsv>` (columns: layer, expert, count[, bytes]) through the C ABI
//! `aec_rank_*`; `aec-analyze --rank-out` writes it.

use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Default)]
pub struct Ranking {
    /// (layer, expert) in rank order
    pub order: Vec<(u16, u16)>,
    /// (layer, expert) -> rank
    pub index: HashMap<(u16, u16), u32>,
}

impl Ranking {
    pub fn parse(tsv: &str) -> Result<Self, String> {
        let mut rows: Vec<(u16, u16, f64)> = Vec::new();
        for (i, line) in tsv.lines().enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 || f[0] == "layer" {
                continue;
            }
            let p = |s: &str| s.trim().parse::<f64>().map_err(|_| format!("ranking line {}: {line}", i + 1));
            let (l, e, c) = (p(f[0])?, p(f[1])?, p(f[2])?);
            let b = if f.len() > 3 { p(f[3])? } else { 1.0 };
            if l < 0.0 || e < 0.0 || l > u16::MAX as f64 || e > u16::MAX as f64 {
                return Err(format!("ranking line {}: layer/expert out of range", i + 1));
            }
            rows.push((l as u16, e as u16, c * b));
        }
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal).then((a.0, a.1).cmp(&(b.0, b.1))));
        let mut r = Ranking::default();
        for (l, e, v) in rows {
            if v <= 0.0 || r.index.contains_key(&(l, e)) {
                continue;
            }
            r.index.insert((l, e), r.order.len() as u32);
            r.order.push((l, e));
        }
        Ok(r)
    }

    pub fn rank(&self, layer: u16, expert: u16) -> Option<u32> {
        self.index.get(&(layer, expert)).copied()
    }
}

static RANKING: OnceLock<Option<Ranking>> = OnceLock::new();

fn global() -> Option<&'static Ranking> {
    RANKING
        .get_or_init(|| {
            let path = std::env::var_os("AE_EXPERT_RANKING").filter(|p| !p.is_empty())?;
            match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| Ranking::parse(&s)) {
                Ok(r) => {
                    eprintln!("[ae_expert_rank] loaded path={} experts={}", path.to_string_lossy(), r.order.len());
                    Some(r)
                }
                Err(e) => {
                    eprintln!("[ae_expert_rank] disabled: {}: {e}", path.to_string_lossy());
                    None
                }
            }
        })
        .as_ref()
}

/// Number of ranked experts (0 = no ranking loaded).
#[no_mangle]
pub extern "C" fn aec_rank_size() -> u32 {
    global().map_or(0, |r| r.order.len() as u32)
}

/// Rank of (layer, expert), or -1 when it is not ranked (or no ranking is loaded).
#[no_mangle]
pub extern "C" fn aec_rank_of(layer: i32, expert: i32) -> i64 {
    if !(0..=u16::MAX as i32).contains(&layer) || !(0..=u16::MAX as i32).contains(&expert) {
        return -1;
    }
    global().and_then(|r| r.rank(layer as u16, expert as u16)).map_or(-1, i64::from)
}

/// The i-th ranked expert. Returns false past the end.
///
/// # Safety
/// `layer` and `expert` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn aec_rank_at(i: u32, layer: *mut i32, expert: *mut i32) -> bool {
    let Some(&(l, e)) = global().and_then(|r| r.order.get(i as usize)) else { return false };
    if layer.is_null() || expert.is_null() {
        return false;
    }
    *layer = l as i32;
    *expert = e as i32;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_order_and_lookup() {
        let r = Ranking::parse("layer\texpert\tcount\tbytes\n0\t5\t10\t3\n1\t2\t20\t1\n0\t7\t9\t4\n2\t1\t0\t9\n").unwrap();
        assert_eq!(r.order, vec![(0, 7), (0, 5), (1, 2)]); // 36, 30, 20; zero count dropped
        assert_eq!(r.rank(0, 5), Some(1));
        assert_eq!(r.rank(2, 1), None);
        assert!(Ranking::parse("0\tx\t1\n").is_err());
    }
}
