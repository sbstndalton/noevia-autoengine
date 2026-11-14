//! Stripe layout: which disk holds each logical unit of the source file, and where.
//!
//! The logical file is the source (e.g. a GGUF on the models NVMe), cut into `unit`-byte units. A repeating
//! `pattern` assigns each unit to disk 0 or 1:
//! - disk 0 is the source file itself (identity mapping: physical offset = logical offset). Nothing on the models
//!   disk is copied or changed; disk-1 units are simply skipped there.
//! - disk 1 is a dense side file holding only the disk-1 units, in logical order, back to back. Its last unit is
//!   zero-padded to `unit`, so every disk-1 read stays inside the file.
//!
//! A logical range splits into pieces; neighbouring units on the same disk merge into one piece when they are
//! contiguous both on disk and in the caller's buffer.

/// One physical read serving part of a logical read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// 0 = source file, 1 = side file
    pub disk: u8,
    /// byte offset in that disk's file
    pub phys: u64,
    /// byte offset into the logical read's buffer
    pub buf: u64,
    pub len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub unit: u64,
    pub pattern: Vec<u8>,
    /// disk-1 units per cycle
    side_per_cycle: u64,
    /// for each pattern slot: how many disk-1 slots precede it in the cycle
    side_rank: Vec<u64>,
}

impl Layout {
    pub fn new(unit: u64, pattern: Vec<u8>) -> Result<Layout, String> {
        if unit == 0 || unit % 4096 != 0 {
            return Err(format!("unit {unit} must be a non-zero multiple of 4096 (O_DIRECT)"));
        }
        if pattern.is_empty() || pattern.iter().any(|&d| d > 1) {
            return Err("pattern must be a non-empty string of 0/1".into());
        }
        let mut side_rank = Vec::with_capacity(pattern.len());
        let mut n = 0u64;
        for &d in &pattern {
            side_rank.push(n);
            n += d as u64;
        }
        Ok(Layout { unit, pattern, side_per_cycle: n, side_rank })
    }

    /// `a` units on disk 0 and `b` on disk 1 per cycle, the disk-1 units spread evenly (so a read of a few units
    /// always touches both disks). `ratio(u, 1, 0)` is the plain single-disk layout.
    pub fn ratio(unit: u64, a: u32, b: u32) -> Result<Layout, String> {
        let p = (a + b) as u64;
        if p == 0 {
            return Err("ratio needs a + b > 0".into());
        }
        let b = b as u64;
        let pattern = (0..p).map(|i| (((i + 1) * b) / p > (i * b) / p) as u8).collect();
        Layout::new(unit, pattern)
    }

    pub fn pattern_string(&self) -> String {
        self.pattern.iter().map(|d| (b'0' + d) as char).collect()
    }

    pub fn parse_pattern(s: &str) -> Result<Vec<u8>, String> {
        s.bytes()
            .map(|c| match c {
                b'0' => Ok(0),
                b'1' => Ok(1),
                _ => Err(format!("bad pattern char {:?}", c as char)),
            })
            .collect()
    }

    /// Fraction of units on disk 1.
    pub fn side_share(&self) -> f64 {
        self.side_per_cycle as f64 / self.pattern.len() as f64
    }

    /// (disk, physical offset) of logical byte `l`.
    pub fn locate(&self, l: u64) -> (u8, u64) {
        let u = l / self.unit;
        let p = self.pattern.len() as u64;
        let slot = (u % p) as usize;
        let disk = self.pattern[slot];
        if disk == 0 {
            (0, l)
        } else {
            let side_unit = (u / p) * self.side_per_cycle + self.side_rank[slot];
            (1, side_unit * self.unit + l % self.unit)
        }
    }

    /// Bytes of the side file for a source of `src_size` bytes (whole units, last one padded).
    pub fn side_len(&self, src_size: u64) -> u64 {
        let units = src_size.div_ceil(self.unit);
        let p = self.pattern.len() as u64;
        let tail = self.pattern[..(units % p) as usize].iter().filter(|&&d| d == 1).count() as u64;
        ((units / p) * self.side_per_cycle + tail) * self.unit
    }

    /// Splits logical `[off, off + len)` into physical pieces, in logical order, merged where contiguous.
    pub fn split(&self, off: u64, len: u64) -> Vec<Piece> {
        let mut out: Vec<Piece> = Vec::new();
        let (mut l, end) = (off, off + len);
        while l < end {
            let unit_end = (l / self.unit + 1) * self.unit;
            let n = unit_end.min(end) - l;
            let (disk, phys) = self.locate(l);
            let buf = l - off;
            match out.last_mut() {
                Some(p) if p.disk == disk && p.phys + p.len == phys && p.buf + p.len == buf => p.len += n,
                _ => out.push(Piece { disk, phys, buf, len: n }),
            }
            l += n;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 1024;

    #[test]
    fn ratio_patterns_spread_evenly() {
        assert_eq!(Layout::ratio(128 * K, 4, 3).unwrap().pattern_string(), "0010101");
        assert_eq!(Layout::ratio(128 * K, 1, 1).unwrap().pattern_string(), "01");
        assert_eq!(Layout::ratio(128 * K, 1, 0).unwrap().pattern_string(), "0");
        let l = Layout::ratio(128 * K, 4, 3).unwrap();
        assert!((l.side_share() - 3.0 / 7.0).abs() < 1e-12);
        assert!(Layout::ratio(128 * K, 0, 0).is_err());
        assert!(Layout::new(1000, vec![0, 1]).is_err());
        assert!(Layout::new(4096, vec![0, 2]).is_err());
    }

    #[test]
    fn locate_identity_and_dense() {
        let l = Layout::new(4096, vec![0, 1, 1]).unwrap();
        assert_eq!(l.locate(0), (0, 0));
        assert_eq!(l.locate(4096 + 5), (1, 5));
        assert_eq!(l.locate(2 * 4096 + 7), (1, 4096 + 7));
        assert_eq!(l.locate(3 * 4096), (0, 3 * 4096));
        assert_eq!(l.locate(4 * 4096), (1, 2 * 4096));
    }

    #[test]
    fn side_len_counts_partial_tail() {
        let l = Layout::new(4096, vec![0, 1, 1]).unwrap();
        assert_eq!(l.side_len(0), 0);
        assert_eq!(l.side_len(4096), 0); // unit 0 only, on disk 0
        assert_eq!(l.side_len(4097), 4096); // unit 1 starts: one padded side unit
        assert_eq!(l.side_len(3 * 4096), 2 * 4096);
        assert_eq!(l.side_len(3 * 4096 + 1), 2 * 4096);
        assert_eq!(l.side_len(5 * 4096), 3 * 4096);
    }

    #[test]
    fn split_covers_every_byte_once_and_matches_locate() {
        let l = Layout::ratio(16 * K, 4, 3).unwrap();
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..2000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let off = rng % (10 << 20);
            let len = 1 + (rng >> 20) % (300 * K);
            let ps = l.split(off, len);
            let mut covered = 0;
            for p in &ps {
                assert_eq!(p.buf, covered, "pieces are in buffer order without gaps");
                // every byte of the piece maps where locate says
                for probe in [0, p.len / 2, p.len - 1] {
                    assert_eq!(l.locate(off + p.buf + probe), (p.disk, p.phys + probe));
                }
                covered += p.len;
            }
            assert_eq!(covered, len);
        }
    }

    #[test]
    fn split_merges_contiguous_units() {
        let l = Layout::new(4096, vec![0, 0, 1, 1]).unwrap();
        let ps = l.split(0, 8 * 4096);
        assert_eq!(
            ps,
            vec![
                Piece { disk: 0, phys: 0, buf: 0, len: 8192 },
                Piece { disk: 1, phys: 0, buf: 8192, len: 8192 },
                Piece { disk: 0, phys: 4 * 4096, buf: 4 * 4096, len: 8192 },
                Piece { disk: 1, phys: 8192, buf: 6 * 4096, len: 8192 },
            ]
        );
        // single-disk layout: one piece, identity
        let one = Layout::ratio(4096, 1, 0).unwrap();
        assert_eq!(one.split(100, 50_000), vec![Piece { disk: 0, phys: 100, buf: 0, len: 50_000 }]);
    }

    #[test]
    fn aligned_reads_give_aligned_pieces() {
        let l = Layout::ratio(128 * K, 4, 3).unwrap();
        for k in 0..500u64 {
            let off = k * 4096 * 37;
            for p in l.split(off, 512 * K) {
                assert_eq!(p.phys % 4096, 0);
                assert_eq!(p.len % 4096, 0);
                assert_eq!(p.buf % 4096, 0);
            }
        }
    }
}
