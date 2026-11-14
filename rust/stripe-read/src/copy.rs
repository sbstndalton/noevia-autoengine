//! Building a side file: one sequential O_DIRECT pass over the source, writing only the disk-1 units.
//!
//! Both sides bypass the page cache, so a 30 GiB copy never evicts the production model's cached pages. The pass is
//! rate-limited (`max_mbps`, source bytes read per second) to keep the root disk responsive. The manifest is written
//! last (temp file + rename), so a side file without a manifest is never used.

use crate::layout::Layout;
use crate::manifest::{identity, Manifest};
use crate::{open_direct, pread_full, AlignedBuf};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

pub struct CopyOpts {
    pub max_mbps: f64,
    /// source bytes per read (rounded to whole cycles)
    pub chunk: usize,
    pub progress: bool,
}

impl Default for CopyOpts {
    fn default() -> Self {
        CopyOpts { max_mbps: 1500.0, chunk: 16 << 20, progress: false }
    }
}

/// Writes `side` for `src` under `layout` and its manifest at `manifest_path`. Returns the manifest.
pub fn make_side(src: &str, side: &str, manifest_path: &str, layout: &Layout, opts: &CopyOpts) -> Result<Manifest, String> {
    let (src_size, src_dev, src_ino, src_mtime_ns) = identity(src).map_err(|e| format!("{src}: {e}"))?;
    let side_size = layout.side_len(src_size);
    let cycle = layout.unit as usize * layout.pattern.len();
    let chunk = (opts.chunk.max(cycle) / cycle) * cycle;
    let fin = open_direct(src).map_err(|e| format!("{src}: {e}"))?;
    let fout = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_DIRECT)
        .open(side)
        .map_err(|e| format!("{side}: {e}"))?;
    let mut buf = AlignedBuf::new(chunk);
    let mut out = AlignedBuf::new(chunk);
    let t0 = Instant::now();
    let (mut off, mut written, mut last_report) = (0u64, 0u64, 0u64);
    let unit = layout.unit as usize;
    while off < src_size {
        // SAFETY: buf holds chunk bytes
        let got = unsafe { pread_full(fin.as_raw_fd(), buf.as_ptr(), chunk, off) }.map_err(|e| format!("read {src}@{off}: {e}"))?;
        if got < chunk {
            buf.as_mut_slice()[got..].fill(0); // zero-pad the tail unit
        }
        let valid_units = got.div_ceil(unit);
        let mut n_out = 0usize;
        for u in 0..valid_units {
            let lu = off / unit as u64 + u as u64;
            if layout.pattern[(lu % layout.pattern.len() as u64) as usize] == 1 {
                out.as_mut_slice()[n_out..n_out + unit].copy_from_slice(&buf.as_slice()[u * unit..(u + 1) * unit]);
                n_out += unit;
            }
        }
        let mut done = 0usize;
        while done < n_out {
            // SAFETY: out holds n_out bytes; pwrite with O_DIRECT on aligned offsets/lengths
            let n = unsafe {
                libc::pwrite(fout.as_raw_fd(), out.as_ptr().add(done) as *const libc::c_void, n_out - done, (written + done as u64) as libc::off_t)
            };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("write {side}@{}: {e}", written + done as u64));
            }
            done += n as usize;
        }
        written += n_out as u64;
        off += got as u64;
        if got == 0 {
            break;
        }
        // rate limit on source bytes
        let due = Duration::from_secs_f64(off as f64 / (opts.max_mbps * 1e6));
        let el = t0.elapsed();
        if due > el {
            std::thread::sleep(due - el);
        }
        if opts.progress && off - last_report >= 4 << 30 {
            last_report = off;
            eprintln!("stripe-copy: {:.1}/{:.1} GiB src, {:.1} GiB side, {:.0} MB/s", off as f64 / 1073741824.0,
                src_size as f64 / 1073741824.0, written as f64 / 1073741824.0, off as f64 / 1e6 / t0.elapsed().as_secs_f64());
        }
    }
    fout.sync_all().map_err(|e| format!("fsync {side}: {e}"))?;
    if written != side_size {
        return Err(format!("wrote {written} side bytes, layout wants {side_size}"));
    }
    if identity(src).map_err(|e| e.to_string())? != (src_size, src_dev, src_ino, src_mtime_ns) {
        return Err(format!("{src} changed during the copy"));
    }
    let m = Manifest {
        src: std::fs::canonicalize(src).map_err(|e| e.to_string())?.to_string_lossy().into_owned(),
        src_size,
        src_dev,
        src_ino,
        src_mtime_ns,
        side: std::fs::canonicalize(side).map_err(|e| e.to_string())?.to_string_lossy().into_owned(),
        side_size,
        unit: layout.unit,
        pattern: layout.pattern_string(),
    };
    let tmp = format!("{manifest_path}.tmp");
    let mut f = std::fs::File::create(&tmp).map_err(|e| format!("{tmp}: {e}"))?;
    f.write_all(m.to_text().as_bytes()).and_then(|_| f.sync_all()).map_err(|e| format!("{tmp}: {e}"))?;
    std::fs::rename(&tmp, manifest_path).map_err(|e| format!("{manifest_path}: {e}"))?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{pattern_bytes, scratch};
    use crate::Source;

    fn check(name: &str, size: usize, unit: u64, a: u32, b: u32, chunk: usize) {
        let d = scratch(name);
        let src = d.join("src.bin");
        let data = pattern_bytes(size, size as u64 ^ unit);
        std::fs::write(&src, &data).unwrap();
        let (s, side, man) = (src.to_str().unwrap(), d.join("src.side"), d.join("src.stripe"));
        let layout = Layout::ratio(unit, a, b).unwrap();
        let m = make_side(s, side.to_str().unwrap(), man.to_str().unwrap(), &layout, &CopyOpts { max_mbps: 1e6, chunk, progress: false })
            .unwrap();
        assert_eq!(m.stale_reason(), None);
        assert_eq!(Manifest::load(man.to_str().unwrap()).unwrap(), m);
        let st = Source::open_striped(m).unwrap();
        // whole file in one read, then aligned random windows
        let padded = size.div_ceil(4096) * 4096;
        let mut buf = AlignedBuf::new(padded);
        assert_eq!(st.read_at(&mut buf.as_mut_slice()[..padded], 0).unwrap(), size);
        assert!(buf.as_slice()[..size] == data[..], "whole-file striped read == source");
        let mut x = 0x9E37_79B9u64;
        for _ in 0..200 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let off = (x % padded as u64) / 4096 * 4096;
            let len = (((x >> 32) % (256 * 1024)) / 4096 + 1) * 4096;
            let len = len.min(padded as u64 - off) as usize;
            let mut w = AlignedBuf::new(len);
            let n = st.read_at(&mut w.as_mut_slice()[..len], off).unwrap();
            assert_eq!(&w.as_slice()[..n], &data[off as usize..off as usize + n]);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn side_copy_round_trips_bytes() {
        check("a", 3 << 20, 4096, 4, 3, 1 << 20);
        check("b", (3 << 20) + 12345, 16384, 1, 1, 64 << 10); // ragged tail, chunk smaller than default
        check("c", 777_777, 128 << 10, 4, 3, 16 << 20); // file shorter than one chunk
        check("d", 5 << 20, 8192, 1, 0, 1 << 20); // all on disk 0: empty side file
    }

    #[test]
    fn manifest_goes_stale_when_source_changes() {
        let d = scratch("stale");
        let src = d.join("s.bin");
        std::fs::write(&src, pattern_bytes(1 << 20, 7)).unwrap();
        let (side, man) = (d.join("s.side"), d.join("s.stripe"));
        let layout = Layout::ratio(4096, 1, 1).unwrap();
        let m = make_side(src.to_str().unwrap(), side.to_str().unwrap(), man.to_str().unwrap(), &layout, &CopyOpts::default()).unwrap();
        assert_eq!(m.stale_reason(), None);
        std::fs::write(&src, pattern_bytes(1 << 20, 8)).unwrap(); // rewrite: new mtime (and maybe inode)
        let f = std::fs::File::options().write(true).open(&src).unwrap();
        f.set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1)).unwrap();
        assert!(m.stale_reason().unwrap().contains("changed"));
        // env flag falls back to plain reads, with a reason
        let _g = crate::testutil::ENV_LOCK.lock().unwrap();
        std::env::set_var(crate::ENV, man.to_str().unwrap());
        let (s, why) = Source::open(src.to_str().unwrap()).unwrap();
        std::env::remove_var(crate::ENV);
        assert!(!s.is_striped());
        assert!(why.unwrap().contains("changed"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn env_flag_selects_matching_manifest() {
        let d = scratch("env");
        let src = d.join("m.bin");
        let data = pattern_bytes(2 << 20, 9);
        std::fs::write(&src, &data).unwrap();
        let (side, man) = (d.join("m.side"), d.join("m.stripe"));
        let layout = Layout::ratio(8192, 4, 3).unwrap();
        make_side(src.to_str().unwrap(), side.to_str().unwrap(), man.to_str().unwrap(), &layout, &CopyOpts::default()).unwrap();
        let other = d.join("other.bin");
        std::fs::write(&other, &data).unwrap();
        let _g = crate::testutil::ENV_LOCK.lock().unwrap();
        std::env::set_var(crate::ENV, format!("/nonexistent.stripe:{}", man.to_str().unwrap()));
        let (s, why) = Source::open(src.to_str().unwrap()).unwrap();
        let (o, owhy) = Source::open(other.to_str().unwrap()).unwrap();
        std::env::remove_var(crate::ENV);
        assert!(s.is_striped(), "{why:?}");
        assert!(!o.is_striped());
        assert!(owhy.is_some());
        let (p, pwhy) = Source::open(src.to_str().unwrap()).unwrap();
        assert!(!p.is_striped() && pwhy.is_none(), "flag unset: plain, silently");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
