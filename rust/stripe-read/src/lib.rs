//! stripe-read (b50-ssd, li78 route 1): two-NVMe striped expert reads.
//!
//! The models NVMe (P310, ~4.45 GB/s) alone caps cold expert reads. The root NVMe (P3, Gen3 x4) is idle during
//! decode. A [`Layout`] assigns every `unit` of a source GGUF to one of the two disks; the source stays whole and
//! untouched on the models disk (disk 0, identity offsets), and a dense side file on the root disk holds the
//! disk-1 units. A logical read splits into pieces that run on both disks at once.
//!
//! Opt-in only: [`Source::open`] uses a stripe when `AE_SSD_STRIPE` names a manifest (or a `:`-separated list)
//! whose `src` is the opened path and whose identity still matches; any mismatch falls back to plain reads.
//!
//! All reads are O_DIRECT: offsets, lengths and buffer addresses must be multiples of [`ALIGN`].

pub mod layout;
pub mod copy;
pub mod manifest;
pub mod uring;

pub use layout::{Layout, Piece};
pub use manifest::Manifest;

use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;

pub const ALIGN: usize = 4096;
pub const ENV: &str = "AE_SSD_STRIPE";

/// A heap buffer aligned for O_DIRECT.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> AlignedBuf {
        let len = len.max(ALIGN).div_ceil(ALIGN) * ALIGN;
        let layout = std::alloc::Layout::from_size_align(len, ALIGN).unwrap();
        // SAFETY: non-zero size, valid alignment; zeroed so the buffer is always initialised memory
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc {len}");
        AlignedBuf { ptr, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is a live allocation of len initialised bytes
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and &mut self is unique
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in new() with this exact layout
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

pub fn open_direct(path: &str) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path)
}

/// Reads exactly `len` bytes at `off` with pread, retrying short reads. Stops early only at end of file;
/// returns the bytes read.
///
/// # Safety
/// `dst` must be valid for `len` writable bytes.
pub unsafe fn pread_full(fd: i32, dst: *mut u8, len: usize, off: u64) -> std::io::Result<usize> {
    let mut got = 0usize;
    while got < len {
        let n = libc::pread(fd, dst.add(got) as *mut libc::c_void, len - got, (off + got as u64) as libc::off_t);
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            break;
        }
        got += n as usize;
        if (off + got as u64) % ALIGN as u64 != 0 {
            break; // O_DIRECT reads only stop off-alignment at end of file (a retry there would be EINVAL)
        }
    }
    Ok(got)
}

/// A readable model file: the plain source, or the source plus its side file.
pub enum Source {
    Plain { file: std::fs::File, size: u64 },
    Striped { files: [std::fs::File; 2], layout: Layout, size: u64, manifest: Manifest },
}

impl Source {
    /// Opens `path` with O_DIRECT, striped when `AE_SSD_STRIPE` has a valid manifest for it.
    /// The second value says why no stripe was used (None when striped or the flag is unset).
    pub fn open(path: &str) -> std::io::Result<(Source, Option<String>)> {
        match std::env::var(ENV) {
            Ok(list) if !list.is_empty() => {
                let want = std::fs::canonicalize(path)?;
                let mut why = format!("{ENV}: no manifest for {path}");
                for m in list.split(':').filter(|s| !s.is_empty()) {
                    match Manifest::load(m) {
                        Ok(man) if std::fs::canonicalize(&man.src).ok().as_ref() == Some(&want) => match man.stale_reason() {
                            None => return Ok((Source::open_striped(man)?, None)),
                            Some(r) => why = format!("{ENV}: {m}: {r}"),
                        },
                        Ok(_) => {}
                        Err(e) => why = format!("{ENV}: {m}: {e}"),
                    }
                }
                Ok((Source::open_plain(path)?, Some(why)))
            }
            _ => Ok((Source::open_plain(path)?, None)),
        }
    }

    pub fn open_plain(path: &str) -> std::io::Result<Source> {
        let file = open_direct(path)?;
        let size = file.metadata()?.len();
        Ok(Source::Plain { file, size })
    }

    /// Opens a manifest's two files without the identity check (callers that already checked, and tests).
    pub fn open_striped(manifest: Manifest) -> std::io::Result<Source> {
        let layout = manifest.layout().map_err(std::io::Error::other)?;
        let files = [open_direct(&manifest.src)?, open_direct(&manifest.side)?];
        Ok(Source::Striped { files, layout, size: manifest.src_size, manifest })
    }

    pub fn size(&self) -> u64 {
        match self {
            Source::Plain { size, .. } | Source::Striped { size, .. } => *size,
        }
    }

    pub fn is_striped(&self) -> bool {
        matches!(self, Source::Striped { .. })
    }

    /// The physical reads behind logical `[off, off + len)`: (fd, piece).
    pub fn pieces(&self, off: u64, len: u64) -> Vec<(i32, Piece)> {
        match self {
            Source::Plain { file, .. } => vec![(file.as_raw_fd(), Piece { disk: 0, phys: off, buf: 0, len })],
            Source::Striped { files, layout, .. } => {
                layout.split(off, len).into_iter().map(|p| (files[p.disk as usize].as_raw_fd(), p)).collect()
            }
        }
    }

    /// Reads logical `[off, off + dst.len())` with pread, one piece after the other. Bytes past the end of the
    /// source are left unspecified; returns the logical bytes that exist (`min(len, size - off)`).
    /// `off`, `dst.len()` and the address of `dst` must be ALIGN multiples.
    pub fn read_at(&self, dst: &mut [u8], off: u64) -> std::io::Result<usize> {
        let want = (dst.len() as u64).min(self.size().saturating_sub(off)) as usize;
        for (fd, p) in self.pieces(off, dst.len() as u64) {
            if off + p.buf >= self.size() {
                break;
            }
            // SAFETY: piece lies inside dst by construction of split
            let got = unsafe { pread_full(fd, dst.as_mut_ptr().add(p.buf as usize), p.len as usize, p.phys)? };
            let need = (p.len).min(self.size() - (off + p.buf)) as usize;
            if got < need {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("short read disk {} at {}: {got} < {need}", p.disk, p.phys),
                ));
            }
        }
        Ok(want)
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    /// Tests that set AE_SSD_STRIPE hold this (the environment is process-wide).
    pub static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A scratch directory on a real disk filesystem (O_DIRECT), STRIPE_TEST_DIR or ~/noevia-work/ssd-lab/tmp.
    /// The test files are a few MiB and removed by the tests that create them.
    pub fn scratch(name: &str) -> std::path::PathBuf {
        let base = std::env::var("STRIPE_TEST_DIR")
            .unwrap_or_else(|_| format!("{}/noevia-work/ssd-lab/tmp", std::env::var("HOME").unwrap()));
        let d = std::path::Path::new(&base).join(format!("t{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    pub fn pattern_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }
}
