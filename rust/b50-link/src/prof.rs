//! Per-op GPU time profile for ggml-sycl (li67 step 0: where do the 1 -> 3 row costs go on the 27B?).
//! Opt-in (GGML_SYCL_OP_PROFILE=1): the engine syncs its queue after every op, times it on the host and calls
//! `b50l_prof_add(key, ns, overhead_ns)` with key = "<op>|dev<d>|rows<r>|<detail>". Here: the accumulation and a
//! table sorted by total time, written to `$B50LINK_OUT/prof-<pid>.tsv` every 20 s and at exit (overwritten),
//! so a killed server still leaves its last snapshot. `overhead_ns` = the cost of one extra wait on the then
//! empty queue (sync + host round trip), summed per key so the report can subtract it.
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::io::Write;
use std::sync::{Mutex, Once, OnceLock};

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Bucket {
    pub calls: u64,
    pub ns: u64,
    pub overhead_ns: u64,
}

#[derive(Default)]
pub struct Prof {
    map: HashMap<String, Bucket>,
}

impl Prof {
    pub fn add(&mut self, key: &str, ns: u64, overhead_ns: u64) {
        let b = self.map.entry(key.to_string()).or_default();
        b.calls += 1;
        b.ns += ns;
        b.overhead_ns += overhead_ns;
    }

    /// TSV, biggest net time first: key, calls, total_ms, overhead_ms, net_ms, net_us_per_call
    pub fn table(&self) -> String {
        let mut v: Vec<(&String, &Bucket)> = self.map.iter().collect();
        let net = |b: &Bucket| b.ns.saturating_sub(b.overhead_ns);
        v.sort_by(|a, b| net(b.1).cmp(&net(a.1)).then(a.0.cmp(b.0)));
        let mut s = String::from("key\tcalls\ttotal_ms\toverhead_ms\tnet_ms\tnet_us_per_call\n");
        for (k, b) in v {
            let n = net(b);
            s += &format!("{k}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.2}\n", b.calls, b.ns as f64 / 1e6, b.overhead_ns as f64 / 1e6,
                          n as f64 / 1e6, if b.calls > 0 { n as f64 / 1e3 / b.calls as f64 } else { 0.0 });
        }
        s
    }
}

fn global() -> &'static Mutex<Prof> {
    static P: OnceLock<Mutex<Prof>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(Prof::default()))
}

fn dump() {
    let dir = std::env::var("B50LINK_OUT").unwrap_or_else(|_| "/tmp".into());
    let path = format!("{dir}/prof-{}.tsv", std::process::id());
    let t = match global().lock() {
        Ok(p) => p.table(),
        Err(_) => return,
    };
    let tmp = format!("{path}.tmp");
    if let Ok(mut f) = std::fs::File::create(&tmp) {
        if f.write_all(t.as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

extern "C" fn dump_at_exit() {
    dump();
}

extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

fn start() {
    static S: Once = Once::new();
    S.call_once(|| {
        // SAFETY: registering a plain extern "C" fn.
        unsafe { atexit(dump_at_exit) };
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(20));
            dump();
        });
    });
}

/// # Safety
/// `key` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn b50l_prof_add(key: *const c_char, ns: u64, overhead_ns: u64) {
    if key.is_null() {
        return;
    }
    start();
    let k = CStr::from_ptr(key).to_string_lossy();
    if let Ok(mut p) = global().lock() {
        p.add(&k, ns, overhead_ns);
    }
}

#[no_mangle]
pub extern "C" fn b50l_prof_dump() {
    dump();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_and_sorts_by_net() {
        let mut p = Prof::default();
        p.add("MUL_MAT|dev0|rows1|q4_K", 1000_000, 100_000);
        p.add("MUL_MAT|dev0|rows1|q4_K", 3000_000, 100_000);
        p.add("ADD|dev0|rows1|", 500_000, 400_000);
        p.add("FLASH_ATTN_EXT|dev1|rows3|", 9000_000, 0);
        let t = p.table();
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[1].starts_with("FLASH_ATTN_EXT|dev1|rows3|\t1\t9.000\t0.000\t9.000\t9000.00"));
        assert!(lines[2].starts_with("MUL_MAT|dev0|rows1|q4_K\t2\t4.000\t0.200\t3.800\t1900.00"));
        assert!(lines[3].starts_with("ADD|dev0|rows1|\t1\t0.500\t0.400\t0.100\t100.00"));
    }

    #[test]
    fn overhead_larger_than_time_saturates() {
        let mut p = Prof::default();
        p.add("X", 10, 50);
        assert!(p.table().contains("X\t1\t0.000\t0.000\t0.000\t0.00"));
    }
}
