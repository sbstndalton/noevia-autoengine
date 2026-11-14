//! io_uring batch reader over a [`Source`]: every piece of every logical read in flight at once, so both disks
//! fill their queues. One ring per thread. Containers need a seccomp profile that allows io_uring_setup/enter/
//! register (Docker's default blocks them); [`UringReader::new`] fails cleanly there and callers fall back to
//! [`Source::read_at`].

use crate::Source;
use io_uring::{opcode, types, IoUring};

pub const RING_ENTRIES: u32 = 1024;

struct Sqe {
    read: usize,
    /// bytes this piece must deliver (less than its length only in the source's tail unit)
    need: u32,
    disk: u8,
    phys: u64,
}

struct Read {
    tag: u64,
    remaining: u32,
    err: Option<String>,
}

/// A finished logical read.
#[derive(Debug)]
pub struct Done {
    pub tag: u64,
    pub result: Result<(), String>,
}

pub struct UringReader<'a> {
    src: &'a Source,
    ring: IoUring,
    sqes: Vec<Option<Sqe>>,
    free_sqes: Vec<usize>,
    reads: Vec<Option<Read>>,
    free_reads: Vec<usize>,
    in_flight: usize,
}

impl<'a> UringReader<'a> {
    pub fn new(src: &'a Source) -> std::io::Result<UringReader<'a>> {
        Ok(UringReader {
            src,
            ring: IoUring::new(RING_ENTRIES)?,
            sqes: Vec::new(),
            free_sqes: Vec::new(),
            reads: Vec::new(),
            free_reads: Vec::new(),
            in_flight: 0,
        })
    }

    /// Pieces (SQEs) in flight.
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Queues logical `[off, off + len)` into `dst`. Returns false (nothing queued) when the ring lacks room for
    /// all its pieces; reap and retry. Reads past the end of the source deliver only the bytes that exist.
    ///
    /// # Safety
    /// `dst` must stay valid for `len` writable bytes until this read's [`Done`] is reaped; `off`, `len` and `dst`
    /// must be ALIGN multiples.
    pub unsafe fn submit(&mut self, off: u64, len: u64, dst: *mut u8, tag: u64) -> bool {
        let size = self.src.size();
        let pieces: Vec<_> = self.src.pieces(off, len).into_iter().filter(|(_, p)| off + p.buf < size).collect();
        if self.in_flight + pieces.len() > RING_ENTRIES as usize {
            return false;
        }
        let r = Read { tag, remaining: pieces.len() as u32, err: None };
        let ri = match self.free_reads.pop() {
            Some(i) => {
                self.reads[i] = Some(r);
                i
            }
            None => {
                self.reads.push(Some(r));
                self.reads.len() - 1
            }
        };
        if pieces.is_empty() {
            // wholly past the end: completes on the next reap with no I/O
            self.reads[ri].as_mut().unwrap().remaining = 0;
        }
        for (fd, p) in pieces {
            let need = p.len.min(size - (off + p.buf)) as u32;
            let s = Sqe { read: ri, need, disk: p.disk, phys: p.phys };
            let si = match self.free_sqes.pop() {
                Some(i) => {
                    self.sqes[i] = Some(s);
                    i
                }
                None => {
                    self.sqes.push(Some(s));
                    self.sqes.len() - 1
                }
            };
            let e = opcode::Read::new(types::Fd(fd), dst.add(p.buf as usize), p.len as u32).offset(p.phys).build().user_data(si as u64);
            while self.ring.submission().push(&e).is_err() {
                self.ring.submit().expect("io_uring submit");
            }
            self.in_flight += 1;
        }
        true
    }

    /// Submits queued pieces and waits until at least `min` logical reads finished (or nothing is in flight).
    pub fn reap(&mut self, min: usize) -> Vec<Done> {
        let mut out = self.take_finished();
        while out.len() < min && self.in_flight > 0 {
            self.ring.submit_and_wait(1).expect("io_uring submit_and_wait");
            let cqes: Vec<(u64, i32)> = self.ring.completion().map(|c| (c.user_data(), c.result())).collect();
            for (ud, res) in cqes {
                let s = self.sqes[ud as usize].take().expect("cqe for a live sqe");
                self.free_sqes.push(ud as usize);
                self.in_flight -= 1;
                let r = self.reads[s.read].as_mut().expect("live read");
                if res < 0 {
                    r.err.get_or_insert(format!("disk {} @{}: {}", s.disk, s.phys, std::io::Error::from_raw_os_error(-res)));
                } else if (res as u32) < s.need {
                    // a short O_DIRECT read before the tail; the prototype reports it instead of resubmitting
                    r.err.get_or_insert(format!("disk {} @{}: short read {} < {}", s.disk, s.phys, res, s.need));
                }
                r.remaining -= 1;
            }
            out.extend(self.take_finished());
        }
        out
    }

    fn take_finished(&mut self) -> Vec<Done> {
        let mut out = Vec::new();
        for i in 0..self.reads.len() {
            if matches!(&self.reads[i], Some(r) if r.remaining == 0) {
                let r = self.reads[i].take().unwrap();
                self.free_reads.push(i);
                out.push(Done { tag: r.tag, result: r.err.map_or(Ok(()), Err) });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copy::{make_side, CopyOpts};
    use crate::testutil::{pattern_bytes, scratch};
    use crate::{AlignedBuf, Layout};

    #[test]
    fn uring_striped_reads_match_source() {
        let d = scratch("uring");
        let src = d.join("u.bin");
        let size = (4 << 20) + 3000;
        let data = pattern_bytes(size, 11);
        std::fs::write(&src, &data).unwrap();
        let (side, man) = (d.join("u.side"), d.join("u.stripe"));
        let m = make_side(src.to_str().unwrap(), side.to_str().unwrap(), man.to_str().unwrap(), &Layout::ratio(16384, 4, 3).unwrap(),
            &CopyOpts::default()).unwrap();
        for st in [Source::open_striped(m).unwrap(), Source::open_plain(src.to_str().unwrap()).unwrap()] {
            let mut ur = match UringReader::new(&st) {
                Ok(u) => u,
                Err(e) => {
                    eprintln!("io_uring unavailable here ({e}); skipping");
                    return;
                }
            };
            let len = 192 * 1024usize;
            let offs: Vec<u64> = (0..64u64).map(|k| (k * 69_632) % (size as u64 + 8192) / 4096 * 4096).collect();
            let mut bufs: Vec<AlignedBuf> = offs.iter().map(|_| AlignedBuf::new(len)).collect();
            let mut done = 0;
            let mut next = 0;
            while done < offs.len() {
                while next < offs.len() && ur.in_flight() < 48 {
                    // SAFETY: bufs[next] outlives the reap loop and holds len bytes
                    assert!(unsafe { ur.submit(offs[next], len as u64, bufs[next].as_ptr(), next as u64) });
                    next += 1;
                }
                for f in ur.reap(1) {
                    f.result.unwrap();
                    let o = offs[f.tag as usize] as usize;
                    let n = len.min(size.saturating_sub(o));
                    assert!(bufs[f.tag as usize].as_slice()[..n] == data[o..o + n], "tag {}", f.tag);
                    done += 1;
                }
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }
}
