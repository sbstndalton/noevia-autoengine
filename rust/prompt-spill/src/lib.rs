//! prompt-spill: a disk tier under llama-server's prompt cache (council r3 item 6).
//!
//! The server keeps prompt states (`server_prompt_cache_state`: tokens, target/draft state blobs, checkpoints) in RAM up
//! to `--cache-ram`; states above the limit are skipped and evicted ones are freed. This crate stores such states as one
//! file each in a spill directory, under an LRU byte budget, and finds them again by longest common token prefix (the
//! same search the RAM cache does), so "A (31K) -> B -> A + 50 tokens" restores A from NVMe instead of re-prefilling it.
//!
//! - An entry is a token list plus opaque sections (byte blob + 4 x u64 tag; the server maps state/checkpoint blobs and
//!   their positions onto these).
//! - `compat` is a string the server builds from everything that makes a state blob loadable (model, n_ctx, cache types,
//!   image tag ...). Files with a different compat string are never returned, are evicted first, and count against the
//!   budget until then.
//! - Writes run on one background thread (`put` returns at once and calls `done` when the caller's buffers may be
//!   freed): temp file, crc32 per section and header, fdatasync, atomic rename, directory fsync. A torn or corrupt file
//!   is a miss and is deleted.
//! - All file I/O is O_DIRECT (or fadvise DONTNEED where O_DIRECT is refused), so spill files take no page cache.
//!
//! File layout (little endian): header padded to 4 KiB, then the token section and every data section, each padded to
//! 4 KiB. Header: magic, version, header_len, compat, n_tokens, tokens_crc, sections (len, tag, crc), file_len,
//! header_crc.

pub mod ffi;
pub mod io;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime};

use io::{round_up, AlignedBuf, ALIGN};

const MAGIC: &[u8; 8] = b"AESPILL1";
const VERSION: u32 = 1;
const EXT: &str = "spill";
const TMP_EXT: &str = "tmp";
/// Upper bounds that reject garbage headers before any allocation.
const MAX_COMPAT: usize = 4096;
const MAX_SECTIONS: usize = 4096;
const MAX_HEADER: usize = 1 << 20;
/// How long `get` waits for an entry that is still being written.
const PENDING_WAIT: Duration = Duration::from_secs(60);
/// Default bytes of queued writes beyond which a put is refused (the caller frees the state, as without a disk tier):
/// each queued state is held in RAM until written. One state is always accepted.
pub const MAX_PENDING: u64 = 4 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionInfo {
    pub len: u64,
    pub tag: [u64; 4],
}

/// One caller-owned section for `put_raw`. The memory must stay valid until `done` runs.
#[derive(Clone, Copy)]
pub struct RawSection {
    pub ptr: *const u8,
    pub len: usize,
    pub tag: [u64; 4],
}

unsafe impl Send for RawSection {}

#[derive(Debug, PartialEq, Eq)]
pub enum PutOutcome {
    /// Accepted; `done` will run exactly once on the writer thread.
    Queued(u64),
    /// An entry (stored or in flight) already starts with these tokens. `done` is not called.
    Covered,
    /// Larger than the whole budget, the budget cannot be freed (in-flight writes), or MAX_PENDING bytes are already
    /// queued. `done` is not called.
    NoRoom,
}

#[derive(Debug, PartialEq, Eq)]
pub enum GetError {
    /// Unknown id, or the entry was dropped (failed write, eviction).
    NotFound,
    /// The caller's buffers do not match the entry's sizes.
    BadArgs,
    /// Short file, header/crc mismatch, I/O error. The file has been deleted.
    Corrupt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryInfo {
    pub id: u64,
    pub n_tokens: u64,
    /// Common prefix length with the query tokens.
    pub lcp: u64,
    /// Bytes on disk (including padding and header).
    pub bytes: u64,
    pub n_sections: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Pending,
    Ready,
}

struct Entry {
    path: PathBuf,
    /// None: another compat string (never served, evicted first).
    tokens: Option<Arc<Vec<i32>>>,
    sections: Vec<SectionInfo>,
    file_len: u64,
    last_used: u64,
    state: State,
    /// Removed or superseded while in flight: delete as soon as the write ends.
    doomed: bool,
}

struct Index {
    entries: HashMap<u64, Entry>,
    bytes: u64,
    clock: u64,
}

struct Inner {
    dir: PathBuf,
    budget: u64,
    max_pending: std::sync::atomic::AtomicU64,
    compat: Vec<u8>,
    index: Mutex<Index>,
    written: Condvar,
}

struct Job {
    id: u64,
    tokens: Arc<Vec<i32>>,
    sections: Vec<RawSection>,
    done: Box<dyn FnOnce(bool) + Send>,
}

pub struct Cache {
    inner: Arc<Inner>,
    tx: Option<mpsc::Sender<Job>>,
    writer: Option<std::thread::JoinHandle<()>>,
    _lock: std::fs::File,
}

fn lcp(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// FNV-1a 64 over compat bytes, then tokens (entry id and file name).
fn entry_id(compat: &[u8], tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    };
    compat.iter().for_each(|&b| eat(b));
    eat(0xff);
    tokens.iter().for_each(|t| t.to_le_bytes().iter().for_each(|&b| eat(b)));
    h
}

fn tokens_bytes(t: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(t.as_ptr() as *const u8, t.len() * 4) }
}

fn header_len(compat: usize, n_sections: usize) -> usize {
    8 + 4 + 4 + 4 + compat + 8 + 4 + 4 + n_sections * (8 + 32 + 4) + 8 + 4
}

fn file_len(compat: usize, n_tokens: usize, sections: &[SectionInfo]) -> u64 {
    round_up(header_len(compat, sections.len()) as u64)
        + round_up(n_tokens as u64 * 4)
        + sections.iter().map(|s| round_up(s.len)).sum::<u64>()
}

struct Header {
    compat: Vec<u8>,
    n_tokens: u64,
    tokens_crc: u32,
    sections: Vec<(SectionInfo, u32)>,
    file_len: u64,
    header_pad: u64,
}

fn encode_header(h: &Header) -> Vec<u8> {
    let mut v = Vec::with_capacity(header_len(h.compat.len(), h.sections.len()));
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&(header_len(h.compat.len(), h.sections.len()) as u32).to_le_bytes());
    v.extend_from_slice(&(h.compat.len() as u32).to_le_bytes());
    v.extend_from_slice(&h.compat);
    v.extend_from_slice(&h.n_tokens.to_le_bytes());
    v.extend_from_slice(&h.tokens_crc.to_le_bytes());
    v.extend_from_slice(&(h.sections.len() as u32).to_le_bytes());
    for (s, crc) in &h.sections {
        v.extend_from_slice(&s.len.to_le_bytes());
        s.tag.iter().for_each(|t| v.extend_from_slice(&t.to_le_bytes()));
        v.extend_from_slice(&crc.to_le_bytes());
    }
    v.extend_from_slice(&h.file_len.to_le_bytes());
    let crc = crc32fast::hash(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

/// Read and verify the header. None = not a valid spill file.
fn read_header(r: &mut io::Reader) -> Option<Header> {
    let mut first = vec![0u8; ALIGN];
    let mut sink = crc32fast::Hasher::new();
    r.read(0, &mut first, &mut sink).ok()?;
    let mut c = Cur(&first);
    if c.take(8)? != MAGIC || c.u32()? != VERSION {
        return None;
    }
    let len = c.u32()? as usize;
    if len < header_len(0, 0) || len > MAX_HEADER {
        return None;
    }
    let mut buf = first;
    if len > ALIGN {
        buf = vec![0u8; len];
        r.read(0, &mut buf, &mut sink).ok()?;
    }
    let buf = &buf[..len];
    let (body, crc) = buf.split_at(len - 4);
    if crc32fast::hash(body) != u32::from_le_bytes(crc.try_into().ok()?) {
        return None;
    }
    let mut c = Cur(&body[16..]);
    let compat_len = c.u32()? as usize;
    if compat_len > MAX_COMPAT {
        return None;
    }
    let compat = c.take(compat_len)?.to_vec();
    let n_tokens = c.u64()?;
    let tokens_crc = c.u32()?;
    let n_sections = c.u32()? as usize;
    if n_sections > MAX_SECTIONS || header_len(compat_len, n_sections) != len {
        return None;
    }
    let mut sections = Vec::with_capacity(n_sections);
    for _ in 0..n_sections {
        let len = c.u64()?;
        let mut tag = [0u64; 4];
        for t in &mut tag {
            *t = c.u64()?;
        }
        sections.push((SectionInfo { len, tag }, c.u32()?));
    }
    let file_len = c.u64()?;
    let infos: Vec<SectionInfo> = sections.iter().map(|s| s.0).collect();
    if file_len != self::file_len(compat_len, n_tokens as usize, &infos) || r.file_len().ok()? < file_len {
        return None;
    }
    Some(Header { compat, n_tokens, tokens_crc, sections, file_len, header_pad: round_up(len as u64) })
}

fn read_tokens(r: &mut io::Reader, h: &Header) -> Option<Vec<i32>> {
    let n = usize::try_from(h.n_tokens).ok()?;
    let mut t = vec![0i32; n];
    let dst = unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr() as *mut u8, n * 4) };
    let mut crc = crc32fast::Hasher::new();
    r.read(h.header_pad, dst, &mut crc).ok()?;
    (crc.finalize() == h.tokens_crc).then_some(t)
}

fn mtime(p: &Path) -> SystemTime {
    std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH)
}

fn touch(p: &Path) {
    if let Ok(f) = std::fs::File::options().write(true).open(p) {
        let _ = f.set_modified(SystemTime::now());
    }
}

impl Index {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn drop_entry(&mut self, id: u64) {
        if let Some(e) = self.entries.remove(&id) {
            self.bytes -= e.file_len;
            let _ = std::fs::remove_file(&e.path);
        }
    }

    /// Evict foreign-compat files first, then the least recently used entries, until `need` more bytes fit.
    /// In-flight entries are never evicted. Returns false (and evicts nothing) if that cannot reach the target.
    fn make_room(&mut self, budget: u64, need: u64) -> bool {
        if need > budget {
            return false;
        }
        let mut victims: Vec<(bool, u64, u64, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.state == State::Ready)
            .map(|(&id, e)| (e.tokens.is_some(), e.last_used, id, e.file_len))
            .collect();
        let freeable: u64 = victims.iter().map(|v| v.3).sum();
        if self.bytes - freeable + need > budget {
            return false;
        }
        victims.sort();
        for (_, _, id, _) in victims {
            if self.bytes + need <= budget {
                break;
            }
            self.drop_entry(id);
        }
        true
    }
}

impl Cache {
    /// Open (creating) `dir`, index the spill files already there, delete torn temp files and invalid files.
    pub fn open(dir: &Path, budget: u64, compat: &[u8]) -> std::io::Result<Cache> {
        if compat.len() > MAX_COMPAT {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        std::fs::create_dir_all(dir)?;
        let lock = io::lock_dir(dir)?;
        let mut found: Vec<(SystemTime, u64, Entry)> = Vec::new();
        let mut next_foreign = 1u64 << 63;
        for de in std::fs::read_dir(dir)? {
            let path = de?.path();
            match path.extension().and_then(|e| e.to_str()) {
                Some(TMP_EXT) => {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                Some(EXT) => {}
                _ => continue,
            }
            let parsed = io::Reader::open(&path).ok().and_then(|mut r| {
                let h = read_header(&mut r)?;
                if h.compat != compat {
                    return Some((h, None));
                }
                let t = read_tokens(&mut r, &h)?;
                Some((h, Some(t)))
            });
            let Some((h, tokens)) = parsed else {
                let _ = std::fs::remove_file(&path);
                continue;
            };
            let id = match &tokens {
                Some(t) => entry_id(compat, t),
                None => {
                    next_foreign += 1;
                    next_foreign
                }
            };
            let e = Entry {
                path: path.clone(),
                tokens: tokens.map(Arc::new),
                sections: h.sections.iter().map(|s| s.0).collect(),
                file_len: h.file_len,
                last_used: 0,
                state: State::Ready,
                doomed: false,
            };
            found.push((mtime(&path), id, e));
        }
        found.sort_by_key(|f| f.0);
        let mut index = Index { entries: HashMap::new(), bytes: 0, clock: 0 };
        for (_, id, mut e) in found {
            e.last_used = index.tick();
            index.bytes += e.file_len;
            if let Some(old) = index.entries.insert(id, e) {
                // two files with one id (renamed by hand): keep the newer
                index.bytes -= old.file_len;
                let _ = std::fs::remove_file(&old.path);
            }
        }
        let inner = Arc::new(Inner {
            dir: dir.to_path_buf(),
            budget,
            max_pending: std::sync::atomic::AtomicU64::new(MAX_PENDING),
            compat: compat.to_vec(),
            index: Mutex::new(index),
            written: Condvar::new(),
        });
        // a budget below what is already on disk is enforced now
        {
            let mut ix = inner.index.lock().unwrap();
            let _ = ix.make_room(budget, 0);
        }
        let (tx, rx) = mpsc::channel::<Job>();
        let w = inner.clone();
        let writer = std::thread::Builder::new().name("prompt-spill".into()).spawn(move || {
            for job in rx {
                w.write_job(job);
            }
        })?;
        Ok(Cache { inner, tx: Some(tx), writer: Some(writer), _lock: lock })
    }

    /// Queue a state for writing. The section memory must stay valid until `done(ok)` runs (writer thread).
    ///
    /// Mirrors the RAM cache's `alloc`: skipped when an entry already starts with `tokens`; compatible entries whose
    /// tokens are a prefix of `tokens` are removed (superseded).
    ///
    /// # Safety
    /// Every `RawSection` must point at `len` readable bytes that stay valid and unmodified until `done` is called.
    pub unsafe fn put_raw(&self, tokens: &[i32], sections: Vec<RawSection>, done: Box<dyn FnOnce(bool) + Send>) -> PutOutcome {
        let infos: Vec<SectionInfo> = sections.iter().map(|s| SectionInfo { len: s.len as u64, tag: s.tag }).collect();
        if sections.len() > MAX_SECTIONS {
            return PutOutcome::NoRoom;
        }
        let need = file_len(self.inner.compat.len(), tokens.len(), &infos);
        let id = entry_id(&self.inner.compat, tokens);
        let mut ix = self.inner.index.lock().unwrap();

        let mut superseded = Vec::new();
        for (&eid, e) in ix.entries.iter() {
            let Some(t) = &e.tokens else { continue };
            if e.doomed {
                continue;
            }
            let l = lcp(t, tokens);
            if l == tokens.len() {
                return PutOutcome::Covered;
            }
            if l == t.len() {
                superseded.push(eid);
            }
        }
        if ix.entries.contains_key(&id) {
            // the same tokens are still in flight after a remove(): let that write end first
            return PutOutcome::NoRoom;
        }
        let in_flight: u64 = ix.entries.values().filter(|e| e.state == State::Pending).map(|e| e.file_len).sum();
        if in_flight > 0 && in_flight + need > self.inner.max_pending.load(std::sync::atomic::Ordering::Relaxed) {
            return PutOutcome::NoRoom;
        }
        let pending: Vec<u64> = superseded.iter().copied().filter(|id| ix.entries[id].state == State::Pending).collect();
        let freed: u64 = superseded.iter().filter(|id| !pending.contains(id)).map(|id| ix.entries[id].file_len).sum();
        // check the budget as if the superseded entries were gone, so a failed put changes nothing
        let ready_other: u64 = ix
            .entries
            .iter()
            .filter(|(id, e)| e.state == State::Ready && !superseded.contains(id))
            .map(|(_, e)| e.file_len)
            .sum();
        if need > self.inner.budget || ix.bytes - freed - ready_other + need > self.inner.budget {
            return PutOutcome::NoRoom;
        }
        for sid in superseded {
            if pending.contains(&sid) {
                ix.entries.get_mut(&sid).unwrap().doomed = true;
            } else {
                ix.drop_entry(sid);
            }
        }
        let budget = self.inner.budget;
        if !ix.make_room(budget, need) {
            return PutOutcome::NoRoom;
        }
        let tokens = Arc::new(tokens.to_vec());
        let tick = ix.tick();
        ix.bytes += need;
        ix.entries.insert(
            id,
            Entry {
                path: self.inner.dir.join(format!("{id:016x}.{EXT}")),
                tokens: Some(tokens.clone()),
                sections: infos,
                file_len: need,
                last_used: tick,
                state: State::Pending,
                doomed: false,
            },
        );
        drop(ix);
        let job = Job { id, tokens, sections, done };
        // tx is only taken in drop, so a send can fail only if the writer thread died
        if let Some(Err(mpsc::SendError(job))) = self.tx.as_ref().map(|tx| tx.send(job)) {
            self.inner.finish_job(job.id, false);
            (job.done)(false);
        }
        PutOutcome::Queued(id)
    }

    /// Owned-buffer `put` (tests, tools): the buffers are freed after the write.
    pub fn put(&self, tokens: &[i32], sections: Vec<(Vec<u8>, [u64; 4])>) -> PutOutcome {
        let owned = Box::new(sections);
        let raw = owned.iter().map(|(d, tag)| RawSection { ptr: d.as_ptr(), len: d.len(), tag: *tag }).collect();
        unsafe { self.put_raw(tokens, raw, Box::new(move |_| drop(owned))) }
    }

    /// Every compatible entry (stored or in flight) with its common prefix against `query`, most recent first.
    pub fn list(&self, query: &[i32]) -> Vec<EntryInfo> {
        let ix = self.inner.index.lock().unwrap();
        let mut v: Vec<(u64, EntryInfo)> = ix
            .entries
            .iter()
            .filter(|(_, e)| !e.doomed)
            .filter_map(|(&id, e)| {
                let t = e.tokens.as_ref()?;
                Some((
                    e.last_used,
                    EntryInfo {
                        id,
                        n_tokens: t.len() as u64,
                        lcp: lcp(t, query) as u64,
                        bytes: e.file_len,
                        n_sections: e.sections.len() as u32,
                    },
                ))
            })
            .collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }

    pub fn sections(&self, id: u64) -> Option<Vec<SectionInfo>> {
        let ix = self.inner.index.lock().unwrap();
        ix.entries.get(&id).filter(|e| e.tokens.is_some() && !e.doomed).map(|e| e.sections.clone())
    }

    pub fn tokens(&self, id: u64) -> Option<Arc<Vec<i32>>> {
        let ix = self.inner.index.lock().unwrap();
        ix.entries.get(&id).filter(|e| !e.doomed).and_then(|e| e.tokens.clone())
    }

    /// Read an entry's sections into `dst` (one buffer per section, exact sizes), verifying every crc. Waits for an
    /// in-flight write. A corrupt file is deleted and reported as `Corrupt` (a miss for the caller).
    pub fn get(&self, id: u64, dst: &mut [&mut [u8]]) -> Result<(), GetError> {
        let (path, tokens) = {
            let mut ix = self.inner.index.lock().unwrap();
            let deadline = std::time::Instant::now() + PENDING_WAIT;
            loop {
                match ix.entries.get(&id) {
                    None => return Err(GetError::NotFound),
                    Some(e) if e.doomed || e.tokens.is_none() => return Err(GetError::NotFound),
                    Some(e) if e.state == State::Ready => break,
                    Some(_) => {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            return Err(GetError::NotFound);
                        }
                        ix = self.inner.written.wait_timeout(ix, deadline - now).unwrap().0;
                    }
                }
            }
            let tick = ix.tick();
            let e = ix.entries.get_mut(&id).unwrap();
            if dst.len() != e.sections.len() || dst.iter().zip(&e.sections).any(|(d, s)| d.len() as u64 != s.len) {
                return Err(GetError::BadArgs);
            }
            e.last_used = tick;
            (e.path.clone(), e.tokens.clone().unwrap())
        };
        let ok = (|| {
            let mut r = io::Reader::open(&path).ok()?;
            let h = read_header(&mut r)?;
            if h.compat != self.inner.compat || h.sections.len() != dst.len() {
                return None;
            }
            if read_tokens(&mut r, &h)? != *tokens {
                return None;
            }
            let mut off = h.header_pad + round_up(h.n_tokens * 4);
            for ((s, crc), d) in h.sections.iter().zip(dst.iter_mut()) {
                if s.len != d.len() as u64 {
                    return None;
                }
                let mut c = crc32fast::Hasher::new();
                r.read(off, d, &mut c).ok()?;
                if c.finalize() != *crc {
                    return None;
                }
                off += round_up(s.len);
            }
            Some(())
        })();
        match ok {
            Some(()) => {
                touch(&path);
                Ok(())
            }
            None => {
                self.inner.index.lock().unwrap().drop_entry(id);
                Err(GetError::Corrupt)
            }
        }
    }

    pub fn remove(&self, id: u64) -> bool {
        let mut ix = self.inner.index.lock().unwrap();
        match ix.entries.get_mut(&id) {
            None => false,
            Some(e) if e.state == State::Pending => {
                e.doomed = true;
                true
            }
            Some(_) => {
                ix.drop_entry(id);
                true
            }
        }
    }

    /// Change the queued-bytes cap (default MAX_PENDING).
    pub fn set_max_pending(&self, bytes: u64) {
        self.inner.max_pending.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Bytes on disk or reserved for in-flight writes (all compat strings).
    pub fn bytes(&self) -> u64 {
        self.inner.index.lock().unwrap().bytes
    }

    pub fn len(&self) -> usize {
        self.inner.index.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Block until no write is in flight (or the timeout passes). Returns true when idle.
    pub fn flush(&self, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut ix = self.inner.index.lock().unwrap();
        loop {
            if !ix.entries.values().any(|e| e.state == State::Pending) {
                return true;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            ix = self.inner.written.wait_timeout(ix, deadline - now).unwrap().0;
        }
    }
}

impl Drop for Cache {
    /// Finishes the queued writes, then stops the writer thread.
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

impl Inner {
    fn write_job(&self, job: Job) {
        let doomed = self.index.lock().unwrap().entries.get(&job.id).is_none_or(|e| e.doomed);
        let ok = !doomed && self.write_file(&job).is_ok();
        // the caller's buffers are no longer read: release them before taking the index lock
        (job.done)(ok);
        self.finish_job(job.id, ok);
    }

    fn finish_job(&self, id: u64, ok: bool) {
        let mut ix = self.index.lock().unwrap();
        let keep = ok && ix.entries.get(&id).is_some_and(|e| !e.doomed);
        if keep {
            ix.entries.get_mut(&id).unwrap().state = State::Ready;
        } else {
            ix.drop_entry(id);
        }
        drop(ix);
        self.written.notify_all();
    }

    fn write_file(&self, job: &Job) -> std::io::Result<()> {
        let final_path = self.dir.join(format!("{:016x}.{EXT}", job.id));
        let tmp = self.dir.join(format!("{:016x}.{TMP_EXT}", job.id));
        let _ = std::fs::remove_file(&tmp);
        let res = (|| {
            let infos: Vec<SectionInfo> = job.sections.iter().map(|s| SectionInfo { len: s.len as u64, tag: s.tag }).collect();
            let hlen = header_len(self.compat.len(), infos.len());
            let header_pad = round_up(hlen as u64);
            let mut w = io::Writer::create(&tmp, header_pad)?;
            let mut c = crc32fast::Hasher::new();
            w.write(tokens_bytes(&job.tokens), &mut c)?;
            w.pad()?;
            let tokens_crc = c.finalize();
            let mut sections = Vec::with_capacity(infos.len());
            for (s, info) in job.sections.iter().zip(&infos) {
                let data = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
                let mut c = crc32fast::Hasher::new();
                w.write(data, &mut c)?;
                w.pad()?;
                sections.push((*info, c.finalize()));
            }
            let flen = file_len(self.compat.len(), job.tokens.len(), &infos);
            let hdr = encode_header(&Header {
                compat: self.compat.clone(),
                n_tokens: job.tokens.len() as u64,
                tokens_crc,
                sections,
                file_len: flen,
                header_pad,
            });
            let mut hbuf = AlignedBuf::new(header_pad as usize)?;
            hbuf.bytes_mut()[..hdr.len()].copy_from_slice(&hdr);
            let end = w.finish(&hbuf, header_pad as usize)?;
            if end != flen {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            std::fs::rename(&tmp, &final_path)?;
            io::fsync_dir(&self.dir)
        })();
        if res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        res
    }
}
