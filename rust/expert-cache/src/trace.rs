//! Decode routing trace: format, writer (C ABI) and reader.
//!
//! File = magic `AECT0001`, then records, all little-endian:
//! * `0x01` begin:   epoch u64, token u64, decode u8 (the sink's request/phase boundary)
//! * `0x02` route:   layer u16, n u8, ids u16 x n (one decode MoE call: the experts one token selected in one layer)
//! * `0x03` prefill: layer u16, ntokens u32, k u8, ids u16 x (ntokens * k) (one grouped-prefill call, row-major)
//! * `0x04` tokens:  n u32, token ids i32 x n (one ubatch, written by the context before its graph runs)
//!
//! The writer is process-global (one sink per server), buffered, and flushed every `FLUSH_EVERY` records and at every
//! begin record, so a container stop loses at most a few tokens.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

pub const MAGIC: &[u8; 8] = b"AECT0001";
const FLUSH_EVERY: u32 = 256;

const UNINIT: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNINIT);
static WRITER: Mutex<Option<(BufWriter<File>, u32)>> = Mutex::new(None);

fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    match STATE.load(Ordering::Relaxed) {
        ON => return true,
        OFF => return false,
        _ => {}
    }
    let on = match std::env::var_os("AE_EXPERT_TRACE") {
        Some(path) if !path.is_empty() => match File::create(&path) {
            Ok(f) => {
                let mut w = BufWriter::with_capacity(1 << 20, f);
                if w.write_all(MAGIC).is_ok() {
                    eprintln!("[ae_expert_trace] enabled path={}", path.to_string_lossy());
                    *guard = Some((w, 0));
                    true
                } else {
                    false
                }
            }
            Err(e) => {
                eprintln!("[ae_expert_trace] disabled: cannot create {}: {e}", path.to_string_lossy());
                false
            }
        },
        _ => false,
    };
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
    on
}

fn with_writer(force_flush: bool, f: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<()>) {
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let Some((w, n)) = guard.as_mut() else { return };
    let mut ok = f(w).is_ok();
    *n += 1;
    if ok && (force_flush || *n >= FLUSH_EVERY) {
        ok = w.flush().is_ok();
        *n = 0;
    }
    if !ok {
        eprintln!("[ae_expert_trace] write failed; trace disabled");
        *guard = None;
        STATE.store(OFF, Ordering::Relaxed);
    }
}

fn ids_u16(ids: &[i32], out: &mut Vec<u8>) {
    for &e in ids {
        let v: u16 = if (0..=u16::MAX as i32 - 1).contains(&e) { e as u16 } else { u16::MAX };
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Request/phase boundary (the sink's `sink_phase_begin`).
#[no_mangle]
pub extern "C" fn aec_trace_begin(epoch: u64, token: u64, decode: bool) {
    if !enabled() {
        return;
    }
    let mut rec = Vec::with_capacity(18);
    rec.push(0x01);
    rec.extend_from_slice(&epoch.to_le_bytes());
    rec.extend_from_slice(&token.to_le_bytes());
    rec.push(decode as u8);
    with_writer(true, |w| w.write_all(&rec));
}

/// One decode MoE call: the `n` experts (`ids`, -1 = unused slot) one token routed to in `layer`.
///
/// # Safety
/// `ids` must point at `n` readable `i32`s (or be null with `n <= 0`).
#[no_mangle]
pub unsafe extern "C" fn aec_trace_route(layer: i32, ids: *const i32, n: i32) {
    if !enabled() || layer < 0 || ids.is_null() || n <= 0 || n > 255 {
        return;
    }
    let ids = std::slice::from_raw_parts(ids, n as usize);
    let mut rec = Vec::with_capacity(4 + 2 * ids.len());
    rec.push(0x02);
    rec.extend_from_slice(&(layer as u16).to_le_bytes());
    rec.push(n as u8);
    ids_u16(ids, &mut rec);
    with_writer(false, |w| w.write_all(&rec));
}

/// One grouped-prefill MoE call: `ntokens` rows of `k` expert ids each.
///
/// # Safety
/// `ids` must point at `ntokens * k` readable `i32`s.
#[no_mangle]
pub unsafe extern "C" fn aec_trace_prefill(layer: i32, ids: *const i32, ntokens: i32, k: i32) {
    if !enabled() || layer < 0 || ids.is_null() || ntokens <= 0 || k <= 0 || k > 255 {
        return;
    }
    let total = ntokens as usize * k as usize;
    let ids = std::slice::from_raw_parts(ids, total);
    let mut rec = Vec::with_capacity(8 + 2 * total);
    rec.push(0x03);
    rec.extend_from_slice(&(layer as u16).to_le_bytes());
    rec.extend_from_slice(&(ntokens as u32).to_le_bytes());
    rec.push(k as u8);
    ids_u16(ids, &mut rec);
    with_writer(false, |w| w.write_all(&rec));
}

/// One ubatch's token ids (llama-context, before the ubatch's graph runs).
///
/// # Safety
/// `ids` must point at `n` readable `i32`s.
#[no_mangle]
pub unsafe extern "C" fn aec_trace_tokens(ids: *const i32, n: i32) {
    if !enabled() || ids.is_null() || n <= 0 {
        return;
    }
    let ids = std::slice::from_raw_parts(ids, n as usize);
    let mut rec = Vec::with_capacity(5 + 4 * ids.len());
    rec.push(0x04);
    rec.extend_from_slice(&(n as u32).to_le_bytes());
    for &t in ids {
        rec.extend_from_slice(&t.to_le_bytes());
    }
    with_writer(false, |w| w.write_all(&rec));
}

/// Flush the trace (the sink's destroy).
#[no_mangle]
pub extern "C" fn aec_trace_flush() {
    if STATE.load(Ordering::Relaxed) != ON {
        return;
    }
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((w, n)) = guard.as_mut() {
        let _ = w.flush();
        *n = 0;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Begin { epoch: u64, token: u64, decode: bool },
    Route { layer: u16, ids: Vec<u16> },
    Prefill { layer: u16, ntokens: u32, k: u8, ids: Vec<u16> },
    Tokens { ids: Vec<i32> },
}

/// Parse a whole trace. A truncated last record (a container stopped mid-write) is dropped.
pub fn parse(bytes: &[u8]) -> Result<Vec<Record>, String> {
    parse_with_offsets(bytes).map(|v| v.into_iter().map(|(_, r)| r).collect())
}

/// As `parse`, with each record's byte offset in the file.
pub fn parse_with_offsets(bytes: &[u8]) -> Result<Vec<(u64, Record)>, String> {
    if bytes.len() < 8 || &bytes[..8] != MAGIC {
        return Err("not an AECT0001 trace".into());
    }
    let mut out = Vec::new();
    let mut at = 8;
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    while at < bytes.len() {
        let tag = bytes[at];
        let rest = bytes.len() - at - 1;
        let p = at + 1;
        match tag {
            0x01 => {
                if rest < 17 {
                    break;
                }
                let epoch = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
                let token = u64::from_le_bytes(bytes[p + 8..p + 16].try_into().unwrap());
                out.push((at as u64, Record::Begin { epoch, token, decode: bytes[p + 16] != 0 }));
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
                let ids = (0..n).map(|i| u16_at(bytes, p + 3 + 2 * i)).collect();
                out.push((at as u64, Record::Route { layer, ids }));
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
                let ids = (0..total).map(|i| u16_at(bytes, p + 7 + 2 * i)).collect();
                out.push((at as u64, Record::Prefill { layer, ntokens, k, ids }));
                at = p + 7 + 2 * total;
            }
            0x04 => {
                if rest < 4 {
                    break;
                }
                let n = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
                if rest < 4 + 4 * n {
                    break;
                }
                let ids = (0..n).map(|i| i32::from_le_bytes(bytes[p + 4 + 4 * i..p + 8 + 4 * i].try_into().unwrap())).collect();
                out.push((at as u64, Record::Tokens { ids }));
                at = p + 4 + 4 * n;
            }
            t => return Err(format!("bad record tag {t:#x} at byte {at}")),
        }
    }
    Ok(out)
}

pub fn read(path: &str) -> Result<Vec<(u64, Record)>, String> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut b = Vec::new();
    f.read_to_end(&mut b).map_err(|e| format!("{path}: {e}"))?;
    parse_with_offsets(&b)
}

/// The decode tokens of a trace: per token, per layer (index = layer id), the selected experts.
/// A token starts when a route's layer is not above the previous route's layer; a begin record also ends a token.
/// `segment` counts decode runs: it advances at a prefill begin that follows decode tokens, so one request (prompt +
/// decode) is one segment. `offset` is the byte offset of the token's first route record.
#[derive(Debug, Clone, Default)]
pub struct Token {
    pub segment: u32,
    pub offset: u64,
    pub layers: Vec<(u16, Vec<u16>)>,
    /// the decoded token's id (from the one-token ubatch record before its routes), when the trace has token records
    pub id: Option<i32>,
}

pub fn decode_tokens(records: &[(u64, Record)]) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut cur: Option<Token> = None;
    let mut segment = 0u32;
    let mut decoded = false;
    let mut last_layer: i32 = -1;
    let mut pending_id: Option<i32> = None;
    for (off, r) in records {
        match r {
            Record::Tokens { ids } => {
                pending_id = if ids.len() == 1 { Some(ids[0]) } else { None };
            }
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
                let ids: Vec<u16> = ids.iter().copied().filter(|&e| e != u16::MAX).collect();
                cur.get_or_insert_with(|| Token { segment, offset: *off, layers: Vec::new(), id: pending_id.take() })
                    .layers
                    .push((*layer, ids));
            }
            Record::Prefill { .. } => {}
        }
    }
    if let Some(t) = cur.take() {
        out.push(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip_and_truncation() {
        let mut b = MAGIC.to_vec();
        b.push(0x01);
        b.extend_from_slice(&7u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.push(0);
        for layer in [0u16, 1, 0] {
            b.push(0x02);
            b.extend_from_slice(&layer.to_le_bytes());
            b.push(2);
            b.extend_from_slice(&5u16.to_le_bytes());
            b.extend_from_slice(&u16::MAX.to_le_bytes());
        }
        b.push(0x03);
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.push(1);
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.push(0x04);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&42i32.to_le_bytes());
        b.push(0x02);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.push(1);
        b.extend_from_slice(&9u16.to_le_bytes());
        b.extend_from_slice(&[0x02, 0x00]); // truncated route
        let r = parse(&b).unwrap();
        assert_eq!(r.len(), 7);
        assert_eq!(r[5], Record::Tokens { ids: vec![42] });
        assert_eq!(r[0], Record::Begin { epoch: 7, token: 0, decode: false });
        assert_eq!(r[4], Record::Prefill { layer: 3, ntokens: 2, k: 1, ids: vec![1, 2] });
        let t = decode_tokens(&parse_with_offsets(&b).unwrap());
        assert_eq!(t.len(), 3);
        assert_eq!(t[2].id, Some(42));
        assert_eq!(t[0].id, None);
        assert_eq!(t[0].layers, vec![(0, vec![5]), (1, vec![5])]);
        assert_eq!(t[0].offset, 26);
        assert_eq!(t[1].segment, 0); // no prefill begin between them
    }

    #[test]
    fn rejects_bad_magic() {
        assert!(parse(b"nope").is_err());
    }
}
