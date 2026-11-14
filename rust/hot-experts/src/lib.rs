//! hot-experts: the policy of the static hot-expert GPU pin (engine/llama/HOTX.md).
//!
//! Reads an `AECT0001` decode routing trace (format: `verify_batch::trace`), counts per MoE layer how often each
//! expert is routed by **decode** tokens, and ranks every (layer, expert) pair by its per-token hit probability
//! `p = count / decode tokens of the layer`, i.e. the expected CPU expert reads one pinned expert saves per token.
//! The ranking is global over layers, best first: the engine (`AE_HOT_EXPERTS=hot.tsv`) takes the lines in file
//! order while the device budget lasts, so the budget goes to the most-routed experts of whichever layers they are in.
//!
//! Output (`write_tsv`): `#` comment lines, then one line per pair: `layer \t expert \t count \t p`.
//!
//! Decode only: prefill records (`0x03`) are ignored, and so are route records after a `begin` with decode = 0
//! (a trace writer that marks prompt tokens). Routes before any `begin` count as decode (a bare route trace).

pub mod route_stats;

use std::collections::BTreeMap;
use std::fmt::Write as _;

pub use verify_batch::trace;
use verify_batch::trace::Record;

/// Decode routing counts per layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counts {
    /// layer -> routes per expert id (indexed by expert, grown to the largest id seen or `n_expert`)
    pub routes: BTreeMap<u16, Vec<u64>>,
    /// layer -> decode MoE calls of the layer (one per token)
    pub calls: BTreeMap<u16, u64>,
    /// route records skipped because they followed a non-decode begin
    pub skipped_non_decode: u64,
    /// prefill records ignored
    pub skipped_prefill: u64,
    /// expert ids at or above `n_expert` (dropped)
    pub out_of_range: u64,
}

impl Counts {
    /// Decode tokens: the largest per-layer call count (every layer is called once per token).
    pub fn tokens(&self) -> u64 {
        self.calls.values().copied().max().unwrap_or(0)
    }
}

/// Counts the decode routes of the records. `n_expert`: if set, ids at or above it are dropped and every layer's
/// vector has exactly that length.
pub fn count_decode_routes(records: &[Record], n_expert: Option<usize>) -> Counts {
    let mut c = Counts::default();
    let mut decode = true; // until a begin says otherwise
    for r in records {
        match r {
            Record::Begin { decode: d, .. } => decode = *d,
            Record::Prefill { .. } => c.skipped_prefill += 1,
            Record::Route { layer, ids } => {
                if !decode {
                    c.skipped_non_decode += 1;
                    continue;
                }
                *c.calls.entry(*layer).or_insert(0) += 1;
                let v = c.routes.entry(*layer).or_insert_with(|| vec![0; n_expert.unwrap_or(0)]);
                for &e in ids {
                    if e == u16::MAX {
                        continue; // unused slot
                    }
                    let e = e as usize;
                    if let Some(n) = n_expert {
                        if e >= n {
                            c.out_of_range += 1;
                            continue;
                        }
                    }
                    if e >= v.len() {
                        v.resize(e + 1, 0);
                    }
                    v[e] += 1;
                }
            }
        }
    }
    c
}

/// One ranked (layer, expert) pair.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub layer: u16,
    pub expert: u32,
    pub count: u64,
    /// per-token hit probability: count / decode calls of the layer
    pub p: f64,
}

#[derive(Debug, Clone)]
pub struct RankOpts {
    /// drop pairs routed fewer times (at least 1: a never-routed expert saves nothing)
    pub min_count: u64,
    /// at most this many experts per layer (0 = all)
    pub k_max: usize,
    /// only these layers (inclusive ranges), all if empty
    pub layers: Vec<(u16, u16)>,
}

impl Default for RankOpts {
    fn default() -> Self {
        RankOpts { min_count: 1, k_max: 0, layers: Vec::new() }
    }
}

/// The global ranking: p descending, then layer and expert ascending (deterministic).
pub fn rank(c: &Counts, opts: &RankOpts) -> Vec<Entry> {
    let in_layers = |l: u16| opts.layers.is_empty() || opts.layers.iter().any(|&(a, b)| a <= l && l <= b);
    let mut out = Vec::new();
    for (&layer, v) in &c.routes {
        if !in_layers(layer) {
            continue;
        }
        let calls = c.calls.get(&layer).copied().unwrap_or(0);
        if calls == 0 {
            continue;
        }
        let mut layer_entries: Vec<Entry> = v
            .iter()
            .enumerate()
            .filter(|(_, &n)| n >= opts.min_count.max(1))
            .map(|(e, &n)| Entry { layer, expert: e as u32, count: n, p: n as f64 / calls as f64 })
            .collect();
        layer_entries.sort_by(|a, b| b.count.cmp(&a.count).then(a.expert.cmp(&b.expert)));
        if opts.k_max > 0 {
            layer_entries.truncate(opts.k_max);
        }
        out.extend(layer_entries);
    }
    out.sort_by(|a, b| b.p.total_cmp(&a.p).then(a.layer.cmp(&b.layer)).then(a.expert.cmp(&b.expert)));
    out
}

/// Share of the layer's decode routes taken by its top-k experts.
pub fn top_k_share(v: &[u64], k: usize) -> f64 {
    let total: u64 = v.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_unstable_by(|a, b| b.cmp(a));
    s.iter().take(k).sum::<u64>() as f64 / total as f64
}

/// Mean over layers of `top_k_share`.
pub fn mean_top_k_share(c: &Counts, k: usize) -> f64 {
    if c.routes.is_empty() {
        return 0.0;
    }
    c.routes.values().map(|v| top_k_share(v, k)).sum::<f64>() / c.routes.len() as f64
}

/// Share of all decode routes (over the ranked layers) that the first `n` entries of the ranking cover.
pub fn ranking_share(c: &Counts, ranking: &[Entry], n: usize) -> f64 {
    let layers: std::collections::BTreeSet<u16> = ranking.iter().map(|e| e.layer).collect();
    let total: u64 = layers.iter().map(|l| c.routes.get(l).map(|v| v.iter().sum::<u64>()).unwrap_or(0)).sum();
    if total == 0 {
        return 0.0;
    }
    ranking.iter().take(n).map(|e| e.count).sum::<u64>() as f64 / total as f64
}

/// The hot.tsv text: a comment header, then `layer \t expert \t count \t p` per entry.
pub fn write_tsv(ranking: &[Entry], header: &[String]) -> String {
    let mut s = String::new();
    for h in header {
        let _ = writeln!(s, "# {h}");
    }
    let _ = writeln!(s, "# layer\texpert\tcount\tp_per_token");
    for e in ranking {
        let _ = writeln!(s, "{}\t{}\t{}\t{:.6}", e.layer, e.expert, e.count, e.p);
    }
    s
}

/// Reads hot.tsv back (same rules as the engine's parser, src/llama-hot-experts-plan.cpp): `#` and blank lines
/// skipped, `layer expert [count ...]` otherwise.
pub fn read_tsv(text: &str) -> Result<Vec<(u32, u32, u64)>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = t.split_whitespace().collect();
        let bad = || format!("line {}: expected \"layer expert [count ...]\", got {line:?}", i + 1);
        if f.len() < 2 {
            return Err(bad());
        }
        let layer = f[0].parse::<u32>().map_err(|_| bad())?;
        let expert = f[1].parse::<u32>().map_err(|_| bad())?;
        let count = if f.len() > 2 { f[2].parse::<u64>().map_err(|_| bad())? } else { 0 };
        out.push((layer, expert, count));
    }
    Ok(out)
}

/// Parses "a-b,c" into inclusive layer ranges.
pub fn parse_layers(spec: &str) -> Result<Vec<(u16, u16)>, String> {
    let mut out = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let bad = || format!("bad layer range {item:?}");
        let (a, b) = match item.split_once('-') {
            Some((a, b)) => (a.trim().parse::<u16>().map_err(|_| bad())?, b.trim().parse::<u16>().map_err(|_| bad())?),
            None => {
                let a = item.parse::<u16>().map_err(|_| bad())?;
                (a, a)
            }
        };
        if b < a {
            return Err(bad());
        }
        out.push((a, b));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use verify_batch::trace::{parse, MAGIC};

    fn begin(b: &mut Vec<u8>, decode: u8) {
        b.push(0x01);
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.push(decode);
    }

    fn route(b: &mut Vec<u8>, layer: u16, ids: &[u16]) {
        b.push(0x02);
        b.extend_from_slice(&layer.to_le_bytes());
        b.push(ids.len() as u8);
        for e in ids {
            b.extend_from_slice(&e.to_le_bytes());
        }
    }

    fn prefill(b: &mut Vec<u8>, layer: u16, ids: &[u16]) {
        b.push(0x03);
        b.extend_from_slice(&layer.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(ids.len() as u8);
        for e in ids {
            b.extend_from_slice(&e.to_le_bytes());
        }
    }

    /// two layers, 4 decode tokens; a prompt (prefill + a non-decode-begin route) that must not count
    fn sample() -> Vec<Record> {
        let mut b = MAGIC.to_vec();
        begin(&mut b, 0);
        prefill(&mut b, 0, &[9, 9]);
        route(&mut b, 0, &[9, 8]); // under a non-decode begin: skipped
        for t in 0..4u16 {
            begin(&mut b, 1);
            route(&mut b, 0, &[1, 2 + (t % 2), u16::MAX]);
            route(&mut b, 1, &[5, 1]);
        }
        parse(&b).unwrap()
    }

    #[test]
    fn counts_decode_only() {
        let c = count_decode_routes(&sample(), None);
        assert_eq!(c.tokens(), 4);
        assert_eq!(c.calls[&0], 4);
        assert_eq!(c.skipped_prefill, 1);
        assert_eq!(c.skipped_non_decode, 1);
        assert_eq!(c.routes[&0], vec![0, 4, 2, 2]);
        assert_eq!(c.routes[&1], vec![0, 4, 0, 0, 0, 4]);
        // with n_expert: fixed length, ids above dropped
        let c = count_decode_routes(&sample(), Some(4));
        assert_eq!(c.routes[&1], vec![0, 4, 0, 0]);
        assert_eq!(c.out_of_range, 4);
    }

    #[test]
    fn bare_routes_count_as_decode() {
        let mut b = MAGIC.to_vec();
        route(&mut b, 3, &[7]);
        route(&mut b, 3, &[7]);
        let c = count_decode_routes(&parse(&b).unwrap(), None);
        assert_eq!(c.calls[&3], 2);
        assert_eq!(c.routes[&3][7], 2);
    }

    #[test]
    fn ranking_order_and_filters() {
        let c = count_decode_routes(&sample(), None);
        let r = rank(&c, &RankOpts::default());
        let pairs: Vec<(u16, u32, u64)> = r.iter().map(|e| (e.layer, e.expert, e.count)).collect();
        // p: (0,1)=1, (1,1)=1, (1,5)=1, (0,2)=0.5, (0,3)=0.5; ties by layer then expert
        assert_eq!(pairs, vec![(0, 1, 4), (1, 1, 4), (1, 5, 4), (0, 2, 2), (0, 3, 2)]);
        assert!((r[3].p - 0.5).abs() < 1e-12);

        let r = rank(&c, &RankOpts { min_count: 3, ..Default::default() });
        assert_eq!(r.len(), 3);
        let r = rank(&c, &RankOpts { k_max: 1, ..Default::default() });
        let pairs: Vec<(u16, u32)> = r.iter().map(|e| (e.layer, e.expert)).collect();
        assert_eq!(pairs, vec![(0, 1), (1, 1)]);
        let r = rank(&c, &RankOpts { layers: vec![(1, 1)], ..Default::default() });
        assert!(r.iter().all(|e| e.layer == 1) && r.len() == 2);
    }

    #[test]
    fn shares() {
        assert!((top_k_share(&[0, 4, 2, 2], 1) - 0.5).abs() < 1e-12);
        assert!((top_k_share(&[0, 4, 2, 2], 3) - 1.0).abs() < 1e-12);
        assert_eq!(top_k_share(&[0, 0], 1), 0.0);
        let c = count_decode_routes(&sample(), None);
        assert!((mean_top_k_share(&c, 1) - 0.5).abs() < 1e-12); // layer 0: 4/8, layer 1: 4/8
        let r = rank(&c, &RankOpts::default());
        assert!((ranking_share(&c, &r, 3) - 12.0 / 16.0).abs() < 1e-12);
    }

    #[test]
    fn tsv_round_trip() {
        let c = count_decode_routes(&sample(), None);
        let r = rank(&c, &RankOpts::default());
        let text = write_tsv(&r, &["from a test".to_string()]);
        assert!(text.starts_with("# from a test\n# layer\texpert"));
        assert!(text.contains("\n0\t1\t4\t1.000000\n"));
        let back = read_tsv(&text).unwrap();
        let want: Vec<(u32, u32, u64)> = r.iter().map(|e| (e.layer as u32, e.expert, e.count)).collect();
        assert_eq!(back, want);
        assert!(read_tsv("1\n").is_err());
        assert!(read_tsv("1 x\n").is_err());
    }

    #[test]
    fn layer_ranges() {
        assert_eq!(parse_layers("0-41, 45").unwrap(), vec![(0, 41), (45, 45)]);
        assert!(parse_layers("5-2").is_err());
        assert!(parse_layers("a").is_err());
        assert_eq!(parse_layers("").unwrap(), vec![]);
    }
}
