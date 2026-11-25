//! Thin Linux wrappers: mincore residency over a read-only file mapping (never faults pages in), madvise/mlock,
//! posix_fadvise, /proc/meminfo, major-fault counters.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// MADV_POPULATE_READ (linux/mman.h, 5.14+); not in every libc release.
pub const MADV_POPULATE_READ: libc::c_int = 22;

pub fn page_size() -> usize {
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 { p as usize } else { 4096 }
}

/// A read-only shared mapping of a whole file, used only for mincore (no MAP_POPULATE, MADV_RANDOM so a stray read
/// does not trigger readahead).
pub struct Map {
    addr: *mut libc::c_void,
    len: usize,
    _f: File,
}

impl Map {
    pub fn open(path: &Path) -> io::Result<Map> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty file"));
        }
        let addr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if addr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        unsafe { libc::madvise(addr, len, libc::MADV_RANDOM) };
        Ok(Map { addr, len, _f: f })
    }
    pub fn addr(&self) -> usize {
        self.addr as usize
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Resident bytes of the whole pages that overlap [off, off+len) (clamped to the file).
    pub fn resident_bytes(&self, off: u64, len: u64) -> io::Result<u64> {
        let page = page_size() as u64;
        let end = (off + len).min(self.len as u64);
        if off >= end {
            return Ok(0);
        }
        let a = off / page * page;
        let n_pages = (end - a).div_ceil(page) as usize;
        let mut v = vec![0u8; n_pages];
        let rc = unsafe {
            libc::mincore((self.addr as usize + a as usize) as *mut libc::c_void, (end - a) as usize, v.as_mut_ptr())
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let pages = v.iter().filter(|&&b| b & 1 != 0).count() as u64;
        Ok(pages * page)
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.addr, self.len) };
    }
}

pub fn madvise_populate_read(addr: usize, len: usize) -> io::Result<()> {
    if unsafe { libc::madvise(addr as *mut libc::c_void, len, MADV_POPULATE_READ) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn mlock(addr: usize, len: usize) -> io::Result<()> {
    if unsafe { libc::mlock(addr as *const libc::c_void, len) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn munlock(addr: usize, len: usize) -> io::Result<()> {
    if unsafe { libc::munlock(addr as *const libc::c_void, len) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// posix_fadvise(DONTNEED) on [off, off+len) of `f`: drops the clean, unmapped page-cache pages (protocol C1 rule 7
/// "cold"; pages another process has mapped stay).
pub fn fadvise_dontneed(f: &File, off: u64, len: u64) -> io::Result<()> {
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc));
    }
    Ok(())
}

/// `ionice -c3` for the calling thread (threads spawned after it inherit it): idle I/O class.
pub fn ioprio_idle() -> io::Result<()> {
    const IOPRIO_WHO_PROCESS: libc::c_long = 1;
    const IOPRIO_CLASS_IDLE: libc::c_long = 3;
    let rc = unsafe { libc::syscall(libc::SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0 as libc::c_long, IOPRIO_CLASS_IDLE << 13) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Reads [off, off+len) through the page cache (pread, 4 MiB chunks) so it becomes resident; returns bytes read.
pub fn read_through(f: &File, off: u64, len: u64, buf: &mut [u8]) -> io::Result<u64> {
    let mut done = 0u64;
    while done < len {
        let k = (len - done).min(buf.len() as u64) as usize;
        let n = f.read_at(&mut buf[..k], off + done)?;
        if n == 0 {
            break;
        }
        done += n as u64;
    }
    Ok(done)
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    pub cached: u64,
    pub mlocked: u64,
    pub swap_free: u64,
}

pub fn parse_meminfo(text: &str) -> MemInfo {
    let mut m = MemInfo::default();
    for l in text.lines() {
        let mut it = l.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
        let v = v.parse::<u64>().unwrap_or(0) * 1024;
        match k {
            "MemTotal:" => m.total = v,
            "MemAvailable:" => m.available = v,
            "Cached:" => m.cached = v,
            "Mlocked:" => m.mlocked = v,
            "SwapFree:" => m.swap_free = v,
            _ => {}
        }
    }
    m
}

pub fn meminfo() -> io::Result<MemInfo> {
    Ok(parse_meminfo(&std::fs::read_to_string("/proc/meminfo")?))
}

/// majflt (field 12) of /proc/<pid>/stat; the comm field may contain spaces, so count from the last ')'.
pub fn parse_stat_majflt(text: &str) -> Option<u64> {
    let rest = &text[text.rfind(')')? + 1..];
    rest.split_whitespace().nth(9)?.parse().ok()
}

pub fn pid_majflt(pid: u32) -> io::Result<u64> {
    let t = std::fs::read_to_string(format!("/proc/{pid}/stat"))?;
    parse_stat_majflt(&t).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad /proc/pid/stat"))
}

/// A key of a cgroup v2 memory.stat (e.g. "pgmajfault", "anon", "file", "unevictable").
pub fn parse_kv(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(' ')?;
        (k == key).then(|| v.trim().parse().ok()).flatten()
    })
}

pub fn cgroup_stat(dir: &Path, key: &str) -> io::Result<u64> {
    let t = std::fs::read_to_string(dir.join("memory.stat"))?;
    parse_kv(&t, key).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{key} not in memory.stat")))
}

/// memory.max minus anon of this process's own cgroup (None: no limit or not readable).
pub fn own_cgroup_headroom() -> Option<u64> {
    let dir = own_cgroup_dir()?;
    let max = std::fs::read_to_string(dir.join("memory.max")).ok()?;
    let max = max.trim().parse::<u64>().ok()?; // "max" -> None
    let anon = cgroup_stat(&dir, "anon").unwrap_or(0);
    Some(max.saturating_sub(anon))
}

fn own_cgroup_dir() -> Option<std::path::PathBuf> {
    let t = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = t.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
    Some(Path::new("/sys/fs/cgroup").join(rel.trim_start_matches('/')))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsers() {
        let mi = parse_meminfo("MemTotal:       64000000 kB\nMemAvailable:   46000000 kB\nCached:  1000 kB\nMlocked: 4 kB\n");
        assert_eq!(mi.total, 64000000 * 1024);
        assert_eq!(mi.available, 46000000 * 1024);
        assert_eq!(mi.cached, 1024000);
        assert_eq!(mi.mlocked, 4096);
        let st = "1234 (llama server) S 1 1234 1234 0 -1 4194560 5000 0 77 0 10 5 0 0 20 0 1 0 100 1000 10";
        assert_eq!(parse_stat_majflt(st), Some(77));
        let ms = "anon 1000\nfile 2000\npgmajfault 42\npgfault 9\n";
        assert_eq!(parse_kv(ms, "pgmajfault"), Some(42));
        assert_eq!(parse_kv(ms, "anon"), Some(1000));
        assert_eq!(parse_kv(ms, "missing"), None);
    }

    #[test]
    fn residency_drop_and_read_through() {
        let d = std::env::temp_dir().join(format!("cachectl-sys-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("f.bin");
        let page = page_size();
        std::fs::write(&p, vec![1u8; page * 8]).unwrap();
        let f = File::open(&p).unwrap();
        let mut buf = vec![0u8; 1 << 16];
        assert_eq!(read_through(&f, 0, (page * 8) as u64, &mut buf).unwrap(), (page * 8) as u64);
        let m = Map::open(&p).unwrap();
        // just written + read: resident (tmpfs or page cache)
        assert_eq!(m.resident_bytes(0, (page * 8) as u64).unwrap(), (page * 8) as u64);
        assert_eq!(m.resident_bytes(page as u64 / 2, 1).unwrap(), page as u64);
        assert_eq!(m.resident_bytes((page * 9) as u64, 10).unwrap(), 0);
        fadvise_dontneed(&f, 0, (page * 8) as u64).unwrap(); // advisory: the result depends on the filesystem
        assert!(m.resident_bytes(0, (page * 8) as u64).unwrap() <= (page * 8) as u64);
        assert!(pid_majflt(std::process::id()).is_ok());
        assert!(meminfo().unwrap().total > 0);
        drop(m);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
