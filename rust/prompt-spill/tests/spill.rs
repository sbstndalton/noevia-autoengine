// Integration tests for prompt-spill. They run in CARGO_TARGET_TMPDIR (a real disk, so the page-cache checks mean
// something; on tmpfs the residency assertions are skipped).

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use prompt_spill::{Cache, GetError, PutOutcome, RawSection};

const T: Duration = Duration::from_secs(30);
const C: &[u8] = b"model=qa-test;n_ctx=32768;ctk=q8_0;ctv=q8_0;tag=test";

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("prompt-spill").join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn toks(start: i32, n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| start + i).collect()
}

fn blob(seed: u8, n: usize) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

fn put(c: &Cache, t: &[i32], secs: &[&[u8]]) -> u64 {
    let s = secs.iter().enumerate().map(|(i, d)| (d.to_vec(), [i as u64, 7, 8, 9])).collect();
    match c.put(t, s) {
        PutOutcome::Queued(id) => id,
        o => panic!("put: {o:?}"),
    }
}

fn get(c: &Cache, id: u64) -> Result<Vec<Vec<u8>>, GetError> {
    let info = c.sections(id).ok_or(GetError::NotFound)?;
    let mut bufs: Vec<Vec<u8>> = info.iter().map(|s| vec![0u8; s.len as usize]).collect();
    let mut refs: Vec<&mut [u8]> = bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
    c.get(id, &mut refs)?;
    Ok(bufs)
}

fn spill_files(d: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(d)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "spill" || e == "tmp"))
        .collect();
    v.sort();
    v
}

fn file_of(d: &Path, id: u64) -> PathBuf {
    d.join(format!("{id:016x}.spill"))
}

fn is_tmpfs(p: &Path) -> bool {
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).unwrap();
    let mut s: libc::statfs = unsafe { std::mem::zeroed() };
    unsafe { libc::statfs(c.as_ptr(), &mut s) == 0 && s.f_type as i64 == 0x01021994 }
}

/// Resident pages of a file in the page cache (mincore over a read-only mapping that is never touched).
fn resident_pages(p: &Path) -> usize {
    let f = std::fs::File::open(p).unwrap();
    let len = f.metadata().unwrap().len() as usize;
    unsafe {
        use std::os::unix::io::AsRawFd;
        let m = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0);
        assert_ne!(m, libc::MAP_FAILED);
        let pages = len.div_ceil(4096);
        let mut v = vec![0u8; pages];
        assert_eq!(libc::mincore(m, len, v.as_mut_ptr()), 0);
        libc::munmap(m, len);
        v.iter().filter(|&&b| b & 1 != 0).count()
    }
}

#[test]
fn roundtrip_and_lcp() {
    let d = dir("roundtrip");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let a = toks(100, 31_000);
    // main state > CHUNK and unaligned, an empty draft section, a small checkpoint
    let main = blob(1, (20 << 20) + 7);
    let ckpt = blob(3, 4097);
    let id = put(&c, &a, &[&main, &[], &ckpt]);
    // list sees the in-flight entry; get waits for its write
    let mut q = a.clone();
    q.extend(toks(-50, 50));
    let l = c.list(&q);
    assert_eq!(l.len(), 1);
    assert_eq!((l[0].id, l[0].n_tokens, l[0].lcp, l[0].n_sections), (id, 31_000, 31_000, 3));
    let got = get(&c, id).unwrap();
    assert_eq!(got[0], main);
    assert!(got[1].is_empty());
    assert_eq!(got[2], ckpt);
    let info = c.sections(id).unwrap();
    assert_eq!(info[2].tag, [2, 7, 8, 9]);
    assert_eq!(*c.tokens(id).unwrap(), a);
    // a diverging query gets the shorter prefix
    let mut b = toks(100, 1000);
    b.push(-1);
    assert_eq!(c.list(&b)[0].lcp, 1000);
    assert!(c.flush(T));
    assert_eq!(c.bytes(), std::fs::metadata(file_of(&d, id)).unwrap().len());
}

#[test]
fn persists_across_reopen() {
    let d = dir("reopen");
    let (a, b) = (toks(0, 500), toks(10_000, 700));
    let (ia, ib);
    {
        let c = Cache::open(&d, 1 << 30, C).unwrap();
        ia = put(&c, &a, &[&blob(1, 9000)]);
        ib = put(&c, &b, &[&blob(2, 100)]);
        assert!(c.flush(T));
        // a second process on the same directory is refused
        assert!(Cache::open(&d, 1 << 30, C).is_err());
    }
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    assert_eq!(c.len(), 2);
    assert_eq!(get(&c, ia).unwrap()[0], blob(1, 9000));
    assert_eq!(get(&c, ib).unwrap()[0], blob(2, 100));
}

#[test]
fn budget_evicts_lru() {
    let d = dir("budget");
    let sz = 1 << 20;
    // three entries do not fit, two do (each entry is 4 KiB header + tokens page + 1 MiB)
    let budget = 2 * (sz as u64 + 3 * 4096);
    let c = Cache::open(&d, budget, C).unwrap();
    let ia = put(&c, &toks(0, 10), &[&blob(1, sz)]);
    let ib = put(&c, &toks(100, 10), &[&blob(2, sz)]);
    assert!(c.flush(T));
    get(&c, ia).unwrap(); // A is now more recent than B
    let ic = put(&c, &toks(200, 10), &[&blob(3, sz)]);
    assert!(c.flush(T));
    assert!(c.bytes() <= budget);
    assert!(c.sections(ib).is_none(), "B (least recent) evicted");
    assert!(!file_of(&d, ib).exists());
    assert_eq!(get(&c, ia).unwrap()[0], blob(1, sz));
    assert_eq!(get(&c, ic).unwrap()[0], blob(3, sz));
    // larger than the whole budget: refused, nothing evicted
    assert_eq!(c.put(&toks(300, 10), vec![(blob(4, 3 * sz), [0; 4])]), PutOutcome::NoRoom);
    assert_eq!(c.len(), 2);
    // the budget is enforced on reopen too (LRU order from file mtimes)
    drop(c);
    let c = Cache::open(&d, sz as u64 + 3 * 4096, C).unwrap();
    assert_eq!(c.len(), 1);
}

#[test]
fn prefix_rules_mirror_ram_cache() {
    let d = dir("prefix");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let a = toks(0, 1000);
    let ia = put(&c, &a, &[&blob(1, 100)]);
    // a prefix of A is already covered
    assert_eq!(c.put(&a[..600], vec![(blob(2, 10), [0; 4])]), PutOutcome::Covered);
    assert_eq!(c.put(&a, vec![(blob(2, 10), [0; 4])]), PutOutcome::Covered);
    // A + more supersedes A (also while A is in flight)
    let mut a2 = a.clone();
    a2.extend(toks(5000, 100));
    let ia2 = put(&c, &a2, &[&blob(3, 100)]);
    assert!(c.flush(T));
    assert!(c.sections(ia).is_none());
    assert_eq!(c.len(), 1);
    assert_eq!(get(&c, ia2).unwrap()[0], blob(3, 100));
    assert_eq!(spill_files(&d).len(), 1);
}

#[test]
fn torn_write_is_a_miss() {
    let d = dir("torn");
    let (id, full);
    {
        let c = Cache::open(&d, 1 << 30, C).unwrap();
        id = put(&c, &toks(0, 3000), &[&blob(1, 1 << 20)]);
        assert!(c.flush(T));
        full = std::fs::read(file_of(&d, id)).unwrap();
    }
    // a crash mid-write leaves a temp file; a crash after a lost data flush leaves a short file
    std::fs::write(d.join("0123456789abcdef.tmp"), &full[..8192]).unwrap();
    std::fs::OpenOptions::new().write(true).open(file_of(&d, id)).unwrap().set_len(full.len() as u64 - 4096).unwrap();
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    assert_eq!(c.len(), 0);
    assert_eq!(c.bytes(), 0);
    assert!(spill_files(&d).is_empty(), "temp and short files deleted");
    // truncated after indexing: get reports Corrupt and deletes it
    let id = put(&c, &toks(0, 3000), &[&blob(1, 1 << 20)]);
    assert!(c.flush(T));
    std::fs::OpenOptions::new().write(true).open(file_of(&d, id)).unwrap().set_len(8192).unwrap();
    assert_eq!(get(&c, id), Err(GetError::Corrupt));
    assert!(!file_of(&d, id).exists());
    assert!(c.list(&toks(0, 3000)).is_empty());
    // short inside a section larger than one bounce chunk (the read-ahead path); a good entry still reads after it
    let good = put(&c, &toks(9000, 10), &[&blob(5, 20 << 20)]);
    let bad = put(&c, &toks(0, 3000), &[&blob(1, 20 << 20)]);
    assert!(c.flush(T));
    std::fs::OpenOptions::new().write(true).open(file_of(&d, bad)).unwrap().set_len(12 << 20).unwrap();
    assert_eq!(get(&c, bad), Err(GetError::Corrupt));
    assert_eq!(get(&c, good).unwrap()[0], blob(5, 20 << 20));
}

#[test]
fn crc_mismatch_is_a_miss() {
    let d = dir("crc");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let t = toks(0, 3000);
    let sec = blob(1, 50_000);
    // data section, token section, header
    for off in [3 * 4096 + 4096 + 777u64, 4096 + 5, 40] {
        let id = put(&c, &t, &[&sec]);
        assert!(c.flush(T));
        let f = std::fs::OpenOptions::new().read(true).write(true).open(file_of(&d, id)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, off).unwrap();
        f.write_all_at(&[b[0] ^ 0x10], off).unwrap();
        drop(f);
        assert_eq!(get(&c, id), Err(GetError::Corrupt), "flip at {off}");
        assert!(!file_of(&d, id).exists());
        assert_eq!(c.bytes(), 0);
    }
}

#[test]
fn compat_mismatch_is_a_miss_and_evicted_first() {
    let d = dir("compat");
    let sz = 1 << 20;
    let one = sz as u64 + 3 * 4096;
    let t = toks(0, 10);
    {
        let c = Cache::open(&d, 2 * one, C).unwrap();
        put(&c, &t, &[&blob(1, sz)]);
        assert!(c.flush(T));
    }
    let other = b"model=qa-test;n_ctx=32768;ctk=f16;ctv=f16;tag=test";
    let c = Cache::open(&d, 2 * one + 64, other).unwrap();
    assert!(c.list(&t).is_empty(), "other cache types: never served");
    assert_eq!(c.bytes(), sz as u64 + 2 * 4096, "but counted against the budget");
    // same tokens under the new compat are a fresh entry; the next put needs room and evicts the foreign file first
    let i1 = put(&c, &t, &[&blob(2, sz)]);
    assert!(c.flush(T));
    let i2 = put(&c, &toks(500, 10), &[&blob(3, sz)]);
    assert!(c.flush(T));
    assert_eq!(c.len(), 2);
    assert_eq!(get(&c, i1).unwrap()[0], blob(2, sz));
    assert_eq!(get(&c, i2).unwrap()[0], blob(3, sz));
}

#[test]
fn spill_files_stay_out_of_page_cache() {
    let d = dir("pagecache");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let id = put(&c, &toks(0, 31_000), &[&blob(1, 64 << 20), &blob(2, 3 << 20)]);
    assert!(c.flush(T));
    let p = file_of(&d, id);
    if is_tmpfs(&d) {
        eprintln!("tmpfs: residency check skipped");
        return;
    }
    assert_eq!(resident_pages(&p), 0, "after the write");
    get(&c, id).unwrap();
    assert_eq!(resident_pages(&p), 0, "after a read");
}

#[test]
fn done_runs_once_after_write() {
    let d = dir("done");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let n = Arc::new(AtomicUsize::new(0));
    let data = blob(1, 5 << 20);
    for i in 0..4 {
        let n2 = n.clone();
        let r = unsafe {
            c.put_raw(
                &toks(i * 1000, 100),
                vec![RawSection { ptr: data.as_ptr(), len: data.len(), tag: [0; 4] }],
                Box::new(move |ok| {
                    assert!(ok);
                    n2.fetch_add(1, Ordering::SeqCst);
                }),
            )
        };
        assert!(matches!(r, PutOutcome::Queued(_)));
    }
    // a covered put never calls done
    let r = unsafe { c.put_raw(&toks(0, 50), vec![], Box::new(|_| panic!("done on a covered put"))) };
    assert_eq!(r, PutOutcome::Covered);
    drop(c); // close finishes the queue
    assert_eq!(n.load(Ordering::SeqCst), 4);
    assert_eq!(spill_files(&d).len(), 4);
}

#[test]
fn queued_bytes_are_capped() {
    let d = dir("pending");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    // 2 x 24 MiB queued back to back: the second put is decided long before the first write ends
    c.set_max_pending(40 << 20);
    let big = blob(1, 24 << 20);
    put(&c, &toks(0, 10), &[&big]);
    assert_eq!(c.put(&toks(100, 10), vec![(big.clone(), [0; 4])]), PutOutcome::NoRoom, "24 + 24 MiB > cap");
    // one state is always accepted, even above the cap
    assert!(c.flush(T));
    c.set_max_pending(1 << 20);
    put(&c, &toks(100, 10), &[&big]);
    assert!(c.flush(T));
    assert_eq!(c.len(), 2);
}

#[test]
fn remove_in_flight() {
    let d = dir("remove");
    let c = Cache::open(&d, 1 << 30, C).unwrap();
    let id = put(&c, &toks(0, 10), &[&blob(1, 32 << 20)]);
    assert!(c.remove(id));
    assert!(c.list(&toks(0, 10)).is_empty());
    assert!(c.flush(T));
    assert_eq!(c.len(), 0);
    assert_eq!(c.bytes(), 0);
    assert!(spill_files(&d).is_empty());
}

#[test]
fn c_abi_roundtrip() {
    use prompt_spill::ffi::*;
    use std::ffi::{c_void, CString};
    let d = dir("ffi");
    let dc = CString::new(d.to_str().unwrap()).unwrap();
    let cc = CString::new(C).unwrap();
    static DONE: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn done(user: *mut c_void, ok: i32) {
        assert_eq!(user as usize, 42);
        assert_eq!(ok, 1);
        DONE.fetch_add(1, Ordering::SeqCst);
    }
    unsafe {
        let c = spill_open(dc.as_ptr(), 1 << 30, cc.as_ptr());
        assert!(!c.is_null());
        let t = toks(0, 2000);
        let (s0, s1) = (blob(1, 100_001), blob(2, 17));
        let secs = [
            SpillSection { data: s0.as_ptr() as *const c_void, len: s0.len() as u64, tag: [1, 2, 3, 4] },
            SpillSection { data: s1.as_ptr() as *const c_void, len: s1.len() as u64, tag: [5, 6, 7, 8] },
        ];
        let mut id = 0u64;
        assert_eq!(spill_put(c, t.as_ptr(), t.len() as u64, secs.as_ptr(), 2, Some(done), 42 as *mut c_void, &mut id), 0);
        assert_eq!(spill_put(c, t.as_ptr(), 100, secs.as_ptr(), 2, Some(done), std::ptr::null_mut(), &mut id), 1);
        assert_eq!(spill_flush(c, 30_000), 1);
        assert_eq!(DONE.load(Ordering::SeqCst), 1);
        let mut e: [SpillEntry; 2] = std::mem::zeroed();
        assert_eq!(spill_list(c, t.as_ptr(), 1500, e.as_mut_ptr(), 2), 1);
        assert_eq!((e[0].id, e[0].lcp, e[0].n_tokens), (id, 1500, 2000));
        let mut info: [SpillSectionInfo; 2] = std::mem::zeroed();
        assert_eq!(spill_sections(c, id, info.as_mut_ptr(), 2), 2);
        assert_eq!((info[1].len, info[1].tag), (17, [5, 6, 7, 8]));
        let mut tt = vec![0i32; 2000];
        assert_eq!(spill_tokens(c, id, tt.as_mut_ptr(), 2000), 2000);
        assert_eq!(tt, t);
        let (mut o0, mut o1) = (vec![0u8; 100_001], vec![0u8; 17]);
        let ptrs = [o0.as_mut_ptr() as *mut c_void, o1.as_mut_ptr() as *mut c_void];
        assert_eq!(spill_get(c, id, ptrs.as_ptr(), [100_001u64, 16].as_ptr(), 2), -1);
        assert_eq!(spill_get(c, id, ptrs.as_ptr(), [100_001u64, 17].as_ptr(), 2), 0);
        assert_eq!((o0, o1), (s0, s1));
        assert_eq!(spill_remove(c, id), 1);
        assert_eq!(spill_get(c, id, ptrs.as_ptr(), [100_001u64, 17].as_ptr(), 2), 1);
        assert_eq!(spill_bytes(c), 0);
        spill_close(c);
        assert_eq!(spill_bytes(std::ptr::null()), 0);
    }
}

/// `cargo test --release -- --ignored throughput --nocapture`: put + get of a 1 GiB state on the test disk.
#[test]
#[ignore]
fn throughput() {
    let d = dir("throughput");
    let c = Cache::open(&d, 4 << 30, C).unwrap();
    let data = blob(9, 1 << 30);
    let t0 = std::time::Instant::now();
    let id = put(&c, &toks(0, 31_000), &[&data]);
    assert!(c.flush(Duration::from_secs(300)));
    let w = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let got = get(&c, id).unwrap();
    let r = t1.elapsed().as_secs_f64();
    assert!(got[0] == data);
    eprintln!("1 GiB: write {w:.2} s ({:.2} GB/s), read+crc {r:.2} s ({:.2} GB/s)", 1.074 / w, 1.074 / r);
    drop(c);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
#[ignore]
fn cpu_costs() {
    let data = blob(9, 1 << 30);
    let t = std::time::Instant::now();
    let h = crc32fast::hash(&data);
    eprintln!("crc32 1 GiB: {:.3} s ({h:x})", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let mut v = vec![0u8; 1 << 30];
    v.copy_from_slice(&data);
    eprintln!("fresh vec + copy: {:.3} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    v.copy_from_slice(&data);
    eprintln!("warm copy: {:.3} s", t.elapsed().as_secs_f64());
}
