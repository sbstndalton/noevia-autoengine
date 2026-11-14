//! The stripe manifest: a small `key=value` text file (easy to parse from the C++ ring too).
//!
//! ```text
//! AESTRIPE1
//! src=/srv/noevia-models/.../model-00001-of-00002.gguf
//! src_size=47244640256
//! src_dev=66306
//! src_ino=1234
//! src_mtime_ns=1794000000000000000
//! side=/home/sebastian/noevia-work/ssd-lab/model-00001-of-00002.side
//! side_size=20248002560
//! unit=131072
//! pattern=0010101
//! ```
//! A reader only uses the stripe when the source file's size, device, inode and mtime still match and the side
//! file has the recorded size; otherwise it falls back to plain reads of the source (a changed model can never be
//! served from a stale side file).

use crate::layout::Layout;
use std::os::unix::fs::MetadataExt;

pub const MAGIC: &str = "AESTRIPE1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub src: String,
    pub src_size: u64,
    pub src_dev: u64,
    pub src_ino: u64,
    pub src_mtime_ns: i64,
    pub side: String,
    pub side_size: u64,
    pub unit: u64,
    pub pattern: String,
}

/// Size and identity of a file as the manifest records it.
pub fn identity(path: &str) -> std::io::Result<(u64, u64, u64, i64)> {
    let m = std::fs::metadata(path)?;
    Ok((m.len(), m.dev(), m.ino(), m.mtime() * 1_000_000_000 + m.mtime_nsec()))
}

impl Manifest {
    pub fn layout(&self) -> Result<Layout, String> {
        Layout::new(self.unit, Layout::parse_pattern(&self.pattern)?)
    }

    pub fn to_text(&self) -> String {
        format!(
            "{MAGIC}\nsrc={}\nsrc_size={}\nsrc_dev={}\nsrc_ino={}\nsrc_mtime_ns={}\nside={}\nside_size={}\nunit={}\npattern={}\n",
            self.src, self.src_size, self.src_dev, self.src_ino, self.src_mtime_ns, self.side, self.side_size, self.unit,
            self.pattern
        )
    }

    pub fn parse(text: &str) -> Result<Manifest, String> {
        let mut lines = text.lines();
        if lines.next().map(str::trim) != Some(MAGIC) {
            return Err(format!("not a {MAGIC} manifest"));
        }
        let mut kv = std::collections::BTreeMap::new();
        for line in lines {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| format!("bad manifest line {line:?}"))?;
            kv.insert(k.to_string(), v.to_string());
        }
        let s = |k: &str| kv.get(k).cloned().ok_or_else(|| format!("manifest lacks {k}"));
        let n = |k: &str| s(k)?.parse::<u64>().map_err(|e| format!("{k}: {e}"));
        let m = Manifest {
            src: s("src")?,
            src_size: n("src_size")?,
            src_dev: n("src_dev")?,
            src_ino: n("src_ino")?,
            src_mtime_ns: s("src_mtime_ns")?.parse().map_err(|e| format!("src_mtime_ns: {e}"))?,
            side: s("side")?,
            side_size: n("side_size")?,
            unit: n("unit")?,
            pattern: s("pattern")?,
        };
        let layout = m.layout()?;
        if layout.side_len(m.src_size) != m.side_size {
            return Err(format!("side_size {} != layout side_len {}", m.side_size, layout.side_len(m.src_size)));
        }
        Ok(m)
    }

    pub fn load(path: &str) -> Result<Manifest, String> {
        Manifest::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
    }

    /// Why the files on disk no longer match this manifest, or None when they do.
    pub fn stale_reason(&self) -> Option<String> {
        match identity(&self.src) {
            Err(e) => return Some(format!("src {}: {e}", self.src)),
            Ok(id) if id != (self.src_size, self.src_dev, self.src_ino, self.src_mtime_ns) => {
                return Some(format!("src {} changed (size/dev/ino/mtime)", self.src))
            }
            _ => {}
        }
        match std::fs::metadata(&self.side) {
            Err(e) => Some(format!("side {}: {e}", self.side)),
            Ok(m) if m.len() != self.side_size => Some(format!("side {} is {} bytes, want {}", self.side, m.len(), self.side_size)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Manifest {
        Manifest {
            src: "/a/b.gguf".into(),
            src_size: 10 * 4096 + 5,
            src_dev: 1,
            src_ino: 2,
            src_mtime_ns: 3,
            side: "/c/b.side".into(),
            side_size: Layout::new(4096, vec![0, 1]).unwrap().side_len(10 * 4096 + 5),
            unit: 4096,
            pattern: "01".into(),
        }
    }

    #[test]
    fn round_trip() {
        let m = sample();
        assert_eq!(Manifest::parse(&m.to_text()).unwrap(), m);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Manifest::parse("NOPE\n").is_err());
        let mut m = sample();
        m.side_size += 4096;
        assert!(Manifest::parse(&m.to_text()).unwrap_err().contains("side_size"));
        let t = sample().to_text().replace("pattern=01", "pattern=0x");
        assert!(Manifest::parse(&t).is_err());
        let t = sample().to_text().replace("unit=4096\n", "");
        assert!(Manifest::parse(&t).unwrap_err().contains("unit"));
    }

    #[test]
    fn stale_when_files_missing() {
        assert!(sample().stale_reason().unwrap().contains("src"));
    }
}
