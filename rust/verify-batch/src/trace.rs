//! Reader for the `AECT0001` decode routing trace written by `expert-cache`'s `aec_trace_route` /
//! `aec_trace_begin` / `aec_trace_prefill` (`rust/expert-cache/src/trace.rs` on the autoengine-cache branch). This is
//! a read-only copy of that format so this crate has no cross-branch dependency; keep it in sync.
//!
//! File = magic `AECT0001`, then little-endian records:
//! * `0x01` begin:   epoch u64, token u64, decode u8
//! * `0x02` route:   layer u16, n u8, ids u16 x n (one decode MoE call: one token, one layer; 0xFFFF = unused)
//! * `0x03` prefill: layer u16, ntokens u32, k u8, ids u16 x (ntokens * k)
//!
//! A truncated last record is dropped.

pub const MAGIC: &[u8; 8] = b"AECT0001";

#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Begin { epoch: u64, token: u64, decode: bool },
    Route { layer: u16, ids: Vec<u16> },
    Prefill { layer: u16, ntokens: u32, k: u8, ids: Vec<u16> },
}

pub fn parse(bytes: &[u8]) -> Result<Vec<Record>, String> {
    if bytes.len() < 8 || &bytes[..8] != MAGIC {
        return Err("not an AECT0001 trace".into());
    }
    let mut out = Vec::new();
    let mut at = 8;
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    while at < bytes.len() {
        let rest = bytes.len() - at - 1;
        let p = at + 1;
        match bytes[at] {
            0x01 => {
                if rest < 17 {
                    break;
                }
                let epoch = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
                let token = u64::from_le_bytes(bytes[p + 8..p + 16].try_into().unwrap());
                out.push(Record::Begin { epoch, token, decode: bytes[p + 16] != 0 });
                at = p + 17;
            }
            0x02 => {
                if rest < 3 {
                    break;
                }
                let layer = u16_at(bytes, p);
                let n = bytes[p + 2] as usize;
                if rest < 3 + 2 * n {
                    break;
                }
                out.push(Record::Route { layer, ids: (0..n).map(|i| u16_at(bytes, p + 3 + 2 * i)).collect() });
                at = p + 3 + 2 * n;
            }
            0x03 => {
                if rest < 7 {
                    break;
                }
                let layer = u16_at(bytes, p);
                let ntokens = u32::from_le_bytes(bytes[p + 2..p + 6].try_into().unwrap());
                let k = bytes[p + 6];
                let total = ntokens as usize * k as usize;
                if rest < 7 + 2 * total {
                    break;
                }
                out.push(Record::Prefill { layer, ntokens, k, ids: (0..total).map(|i| u16_at(bytes, p + 7 + 2 * i)).collect() });
                at = p + 7 + 2 * total;
            }
            t => return Err(format!("bad record tag {t:#x} at byte {at}")),
        }
    }
    Ok(out)
}

/// One decode token: per layer (in trace order) the experts it selected (unused slots removed).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Token {
    /// Decode run: advances at a non-decode (prefill) begin that follows decode tokens, so one request is one segment.
    pub segment: u32,
    pub layers: Vec<(u16, Vec<i32>)>,
}

/// Same token segmentation as `expert-cache::trace::decode_tokens`: a token ends when a route's layer is not above
/// the previous route's layer, or at a begin record.
pub fn decode_tokens(records: &[Record]) -> Vec<Token> {
    let mut out = Vec::new();
    let mut cur: Option<Token> = None;
    let mut segment = 0u32;
    let mut decoded = false;
    let mut last_layer: i32 = -1;
    for r in records {
        match r {
            Record::Begin { decode, .. } => {
                if let Some(t) = cur.take() {
                    out.push(t);
                }
                last_layer = -1;
                if !decode && decoded {
                    segment += 1;
                    decoded = false;
                }
            }
            Record::Route { layer, ids } => {
                if (*layer as i32) <= last_layer {
                    if let Some(t) = cur.take() {
                        out.push(t);
                    }
                }
                last_layer = *layer as i32;
                decoded = true;
                let ids = ids.iter().filter(|&&e| e != u16::MAX).map(|&e| e as i32).collect();
                cur.get_or_insert_with(|| Token { segment, layers: Vec::new() }).layers.push((*layer, ids));
            }
            Record::Prefill { .. } => {}
        }
    }
    out.extend(cur);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_segment() {
        let mut b = MAGIC.to_vec();
        let begin = |b: &mut Vec<u8>, decode: u8| {
            b.push(0x01);
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.push(decode);
        };
        let route = |b: &mut Vec<u8>, layer: u16, ids: &[u16]| {
            b.push(0x02);
            b.extend_from_slice(&layer.to_le_bytes());
            b.push(ids.len() as u8);
            for e in ids {
                b.extend_from_slice(&e.to_le_bytes());
            }
        };
        begin(&mut b, 0);
        b.push(0x03);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(1);
        b.extend_from_slice(&4u16.to_le_bytes());
        begin(&mut b, 1);
        route(&mut b, 0, &[1, 2]);
        route(&mut b, 1, &[3, u16::MAX]);
        route(&mut b, 0, &[1, 5]);
        begin(&mut b, 0); // next request
        route(&mut b, 0, &[7, 8]);
        b.extend_from_slice(&[0x02, 0x01]); // truncated
        let recs = parse(&b).unwrap();
        assert_eq!(recs.len(), 8);
        let t = decode_tokens(&recs);
        assert_eq!(t.len(), 3);
        assert_eq!(t[0], Token { segment: 0, layers: vec![(0, vec![1, 2]), (1, vec![3])] });
        assert_eq!(t[1].segment, 0);
        assert_eq!(t[2].segment, 1);
        assert!(parse(b"AECT0002").is_err());
        let mut bad = MAGIC.to_vec();
        bad.push(0x09);
        assert!(parse(&bad).is_err());
    }
}
