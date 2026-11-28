//! nvme-bench FILE... --size BYTES --total GIB --mode pool|uring --depth N
//! Random, 4 KiB-aligned reads of expert-sized ranges over the given (read-only) files with O_DIRECT; reports GB/s.
//! `pool`: N threads doing pread (InferSSD's portable fallback). `uring`: one ring, N in flight, registered buffers.
use io_uring::{opcode, types, IoUring};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::time::Instant;

const ALIGN: usize = 4096;

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

fn aligned(n: usize) -> *mut u8 {
    let layout = std::alloc::Layout::from_size_align(n, ALIGN).unwrap();
    unsafe { std::alloc::alloc(layout) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut files = vec![]; let (mut size, mut total_gib, mut mode, mut depth) = (2usize << 20, 8.0f64, "pool".to_string(), 16usize);
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--size" => { size = a[i + 1].parse().unwrap(); i += 1; }
            "--total" => { total_gib = a[i + 1].parse().unwrap(); i += 1; }
            "--mode" => { mode = a[i + 1].clone(); i += 1; }
            "--depth" => { depth = a[i + 1].parse().unwrap(); i += 1; }
            f => files.push(f.to_string()),
        }
        i += 1;
    }
    size = (size + ALIGN - 1) / ALIGN * ALIGN;
    let fds: Vec<std::fs::File> = files.iter().map(|f| std::fs::OpenOptions::new().read(true)
        .custom_flags(libc::O_DIRECT).open(f).expect("open O_DIRECT")).collect();
    let lens: Vec<u64> = fds.iter().map(|f| f.metadata().unwrap().len()).collect();
    let n_reads = ((total_gib * (1u64 << 30) as f64) / size as f64) as usize;
    let t0 = Instant::now();
    let mut fixed_flag = false;
    if mode == "pool" {
        let per = n_reads / depth;
        std::thread::scope(|s| {
            for t in 0..depth {
                let fds = &fds; let lens = &lens;
                s.spawn(move || {
                    let buf = aligned(size); let mut r = Rng(0x9E3779B97F4A7C15 ^ (t as u64 + 1));
                    for _ in 0..per {
                        let fi = (r.next() as usize) % fds.len();
                        let off = (r.next() % (lens[fi] - size as u64)) / ALIGN as u64 * ALIGN as u64;
                        let n = unsafe { libc::pread(fds[fi].as_raw_fd(), buf as *mut libc::c_void, size, off as i64) };
                        assert!(n > 0, "pread failed");
                    }
                });
            }
        });
    } else {
        let mut ring = IoUring::new((depth as u32).next_power_of_two()).expect("io_uring_setup");
        let bufs: Vec<*mut u8> = (0..depth).map(|_| aligned(size)).collect();
        let iov: Vec<libc::iovec> = bufs.iter().map(|b| libc::iovec { iov_base: *b as *mut libc::c_void, iov_len: size }).collect();
        // registered buffers need RLIMIT_MEMLOCK >= depth*size (8 MiB default here): fall back to plain O_DIRECT reads
        let fixed = unsafe { ring.submitter().register_buffers(&iov) }.is_ok();
        fixed_flag = fixed;
        let mut r = Rng(0x2545F4914F6CDD1D); let (mut issued, mut done) = (0usize, 0usize);
        let mut free: Vec<usize> = (0..depth).collect();
        while done < n_reads {
            while issued < n_reads && !free.is_empty() {
                let b = free.pop().unwrap(); let fi = (r.next() as usize) % fds.len();
                let off = (r.next() % (lens[fi] - size as u64)) / ALIGN as u64 * ALIGN as u64;
                let e = if fixed {
                    opcode::ReadFixed::new(types::Fd(fds[fi].as_raw_fd()), bufs[b], size as u32, b as u16).offset(off).build()
                } else {
                    opcode::Read::new(types::Fd(fds[fi].as_raw_fd()), bufs[b], size as u32).offset(off).build()
                }.user_data(b as u64);
                unsafe { ring.submission().push(&e).expect("sq full") };
                issued += 1;
            }
            ring.submit_and_wait(1).expect("submit");
            for c in ring.completion() { assert!(c.result() > 0, "read failed {}", c.result()); free.push(c.user_data() as usize); done += 1; }
        }
    }
    let s = t0.elapsed().as_secs_f64();
    let mode = if mode == "uring" && !fixed_flag { "uring-unregistered".to_string() } else { mode };
    println!("{{\"mode\":\"{}\",\"depth\":{},\"size\":{},\"reads\":{},\"gbs\":{:.3}}}", mode, depth, size, n_reads,
             n_reads as f64 * size as f64 / s / 1e9);
}
