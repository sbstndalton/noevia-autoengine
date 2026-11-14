//! Spill-file I/O that leaves the page cache alone: O_DIRECT through an aligned bounce buffer, or (where the filesystem
//! refuses O_DIRECT) buffered I/O followed by fdatasync + POSIX_FADV_DONTNEED. Flash-Next's CPU experts live in the page
//! cache, so a multi-GiB spill must not push them out.

use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// File offsets and I/O lengths are multiples of this (the logical block size of every NVMe we use is <= 4 KiB).
pub const ALIGN: usize = 4096;
/// Bounce-buffer size per read/write call.
pub const CHUNK: usize = 8 << 20;

pub fn round_up(n: u64) -> u64 {
    n.div_ceil(ALIGN as u64) * ALIGN as u64
}

/// A zeroed, ALIGN-aligned heap buffer.
pub struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    pub fn new(cap: usize) -> io::Result<AlignedBuf> {
        let cap = round_up(cap.max(ALIGN) as u64) as usize;
        let layout = std::alloc::Layout::from_size_align(cap, ALIGN).map_err(|_| io::ErrorKind::InvalidInput)?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        Ok(AlignedBuf { ptr, cap })
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.cap) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align_unchecked(self.cap, ALIGN)) }
    }
}

fn is_einval(e: &io::Error) -> bool {
    e.raw_os_error() == Some(libc::EINVAL)
}

/// Open with O_DIRECT, falling back to buffered I/O when the filesystem refuses it. Returns (file, direct).
fn open(path: &Path, write: bool) -> io::Result<(File, bool)> {
    let mk = |direct: bool| {
        let mut o = std::fs::OpenOptions::new();
        if write {
            o.write(true).create_new(true);
        } else {
            o.read(true);
        }
        o.custom_flags(if direct { libc::O_DIRECT } else { 0 } | libc::O_CLOEXEC);
        o.open(path)
    };
    match mk(true) {
        Ok(f) => Ok((f, true)),
        Err(e) if is_einval(&e) => Ok((mk(false)?, false)),
        Err(e) => Err(e),
    }
}

pub fn drop_cache(f: &File) {
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// Bounce buffers per writer/reader: one is filled or drained by the caller while the I/O thread works on the other.
const DEPTH: usize = 2;

/// Sequential writer: every `pad()` ends at an ALIGN boundary, so each section starts aligned in the file. Full chunks
/// go to an I/O thread, so copying and crc of the next chunk overlap the write of the previous one.
pub struct Writer {
    f: File,
    direct: bool,
    buf: Option<AlignedBuf>,
    fill: usize,
    off: u64,
    in_flight: usize,
    to_io: Option<std::sync::mpsc::SyncSender<(AlignedBuf, usize, u64)>>,
    from_io: std::sync::mpsc::Receiver<(AlignedBuf, io::Result<()>)>,
    io: Option<std::thread::JoinHandle<()>>,
    spare: Vec<AlignedBuf>,
    err: Option<io::Error>,
}

impl Writer {
    /// Data starts at `start` (ALIGN multiple); the header goes in [0, start) via `finish`.
    pub fn create(path: &Path, start: u64) -> io::Result<Writer> {
        let (f, direct) = open(path, true)?;
        let fio = f.try_clone()?;
        let (to_io, rx) = std::sync::mpsc::sync_channel::<(AlignedBuf, usize, u64)>(DEPTH);
        let (tx, from_io) = std::sync::mpsc::sync_channel(DEPTH);
        let io = std::thread::Builder::new().name("prompt-spill-w".into()).spawn(move || {
            for (buf, len, off) in rx {
                let r = fio.write_all_at(&buf.bytes()[..len], off);
                if tx.send((buf, r)).is_err() {
                    break;
                }
            }
        })?;
        let mut spare = Vec::with_capacity(DEPTH);
        for _ in 1..DEPTH {
            spare.push(AlignedBuf::new(CHUNK)?);
        }
        Ok(Writer {
            f,
            direct,
            buf: Some(AlignedBuf::new(CHUNK)?),
            fill: 0,
            off: start,
            in_flight: 0,
            to_io: Some(to_io),
            from_io,
            io: Some(io),
            spare,
            err: None,
        })
    }

    pub fn direct(&self) -> bool {
        self.direct
    }

    fn reap(&mut self) -> io::Result<()> {
        let (b, r) = self.from_io.recv().map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
        self.in_flight -= 1;
        self.spare.push(b);
        if let Err(e) = r {
            self.err.get_or_insert(e);
        }
        Ok(())
    }

    /// Hand the buffered (ALIGN-multiple) bytes to the I/O thread and continue in a free buffer.
    fn flush(&mut self) -> io::Result<()> {
        debug_assert!(self.fill.is_multiple_of(ALIGN));
        if self.fill == 0 {
            return Ok(());
        }
        if self.spare.is_empty() {
            self.reap()?;
        }
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        let next = self.spare.pop().ok_or(io::ErrorKind::BrokenPipe)?;
        let full = self.buf.replace(next).ok_or(io::ErrorKind::BrokenPipe)?;
        let tx = self.to_io.as_ref().ok_or(io::ErrorKind::BrokenPipe)?;
        tx.send((full, self.fill, self.off)).map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
        self.in_flight += 1;
        self.off += self.fill as u64;
        self.fill = 0;
        Ok(())
    }

    pub fn write(&mut self, mut data: &[u8], crc: &mut crc32fast::Hasher) -> io::Result<()> {
        while !data.is_empty() {
            let n = (CHUNK - self.fill).min(data.len());
            let buf = self.buf.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
            buf.bytes_mut()[self.fill..self.fill + n].copy_from_slice(&data[..n]);
            crc.update(&data[..n]);
            self.fill += n;
            data = &data[n..];
            if self.fill == CHUNK {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Zero-fill to the next ALIGN boundary and hand off what is buffered.
    pub fn pad(&mut self) -> io::Result<()> {
        let end = round_up(self.fill as u64) as usize;
        let buf = self.buf.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
        buf.bytes_mut()[self.fill..end].fill(0);
        self.fill = end;
        self.flush()
    }

    /// Wait for the I/O thread, write the aligned header block at offset 0, then make the file durable and uncached.
    /// Returns the file length.
    pub fn finish(mut self, header: &AlignedBuf, header_len: usize) -> io::Result<u64> {
        self.pad()?;
        while self.in_flight > 0 {
            self.reap()?;
        }
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        self.f.write_all_at(&header.bytes()[..header_len], 0)?;
        self.f.sync_data()?;
        if !self.direct {
            drop_cache(&self.f);
        }
        Ok(self.off)
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.to_io.take();
        while self.in_flight > 0 && self.from_io.recv().is_ok() {
            self.in_flight -= 1;
        }
        if let Some(t) = self.io.take() {
            let _ = t.join();
        }
    }
}

fn pread_full(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    let mut got = 0;
    while got < buf.len() {
        let n = f.read_at(&mut buf[got..], off + got as u64)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        got += n;
    }
    Ok(())
}

/// Reader of aligned ranges; copies into unaligned caller memory through bounce buffers. Ranges above one chunk are
/// read ahead on a helper thread, so the copy and crc of chunk i overlap the read of chunk i+1.
pub struct Reader {
    f: File,
    direct: bool,
    bufs: Vec<AlignedBuf>,
}

impl Reader {
    pub fn open(path: &Path) -> io::Result<Reader> {
        let (f, direct) = open(path, false)?;
        Ok(Reader { f, direct, bufs: vec![AlignedBuf::new(CHUNK)?] })
    }

    pub fn file_len(&self) -> io::Result<u64> {
        Ok(self.f.metadata()?.len())
    }

    /// Read `dst.len()` bytes from aligned offset `off` (the file is padded, so the rounded-up read stays in bounds).
    pub fn read(&mut self, off: u64, dst: &mut [u8], crc: &mut crc32fast::Hasher) -> io::Result<()> {
        debug_assert!(off.is_multiple_of(ALIGN as u64));
        if self.bufs.is_empty() {
            // a failed read-ahead lost its buffers
            self.bufs.push(AlignedBuf::new(CHUNK)?);
        }
        if dst.len() <= CHUNK {
            let len = round_up(dst.len() as u64) as usize;
            let b = &mut self.bufs[0];
            pread_full(&self.f, &mut b.bytes_mut()[..len], off)?;
            dst.copy_from_slice(&b.bytes()[..dst.len()]);
            crc.update(dst);
            return Ok(());
        }
        while self.bufs.len() < DEPTH {
            self.bufs.push(AlignedBuf::new(CHUNK)?);
        }
        let f = &self.f;
        let total = dst.len();
        let chunks = total.div_ceil(CHUNK);
        let pool = std::mem::take(&mut self.bufs);
        let res = std::thread::scope(|s| -> io::Result<Vec<AlignedBuf>> {
            let (to_io, rx) = std::sync::mpsc::sync_channel::<(AlignedBuf, usize)>(DEPTH);
            let (tx, from_io) = std::sync::mpsc::sync_channel::<(AlignedBuf, io::Result<()>)>(DEPTH);
            s.spawn(move || {
                for (mut b, i) in rx {
                    let want = (total - i * CHUNK).min(CHUNK);
                    let len = round_up(want as u64) as usize;
                    let r = pread_full(f, &mut b.bytes_mut()[..len], off + (i * CHUNK) as u64);
                    if tx.send((b, r)).is_err() {
                        break;
                    }
                }
            });
            let mut queued = 0;
            for b in pool {
                if queued < chunks {
                    to_io.send((b, queued)).map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
                    queued += 1;
                }
            }
            let mut back = Vec::with_capacity(DEPTH);
            for d in dst.chunks_mut(CHUNK) {
                let (b, r) = from_io.recv().map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
                r?;
                d.copy_from_slice(&b.bytes()[..d.len()]);
                crc.update(d);
                if queued < chunks {
                    to_io.send((b, queued)).map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
                    queued += 1;
                } else {
                    back.push(b);
                }
            }
            Ok(back)
        });
        self.bufs = res?;
        Ok(())
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if !self.direct {
            drop_cache(&self.f);
        }
    }
}

pub fn fsync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Exclusive advisory lock on `dir/.lock`, held for the life of the returned File (one server per spill dir).
pub fn lock_dir(dir: &Path) -> io::Result<File> {
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join(".lock"))?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(f)
}
