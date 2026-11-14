//! stripe-copy SRC SIDE MANIFEST [--unit 131072] [--ratio 4:3 | --pattern 0010101] [--max-mbps 1500] [--budget-gb 38]
//!   [--min-free-gb 60]
//! Writes the side file (disk-1 units of SRC) and its manifest. Refuses when the side file would exceed the budget or
//! leave its filesystem below --min-free-gb (li78: root disk never below 60 GB free, striped copy <= 38 GB).
use stripe_read::copy::{make_side, CopyOpts};
use stripe_read::Layout;

fn free_bytes(dir: &str) -> u64 {
    let c = std::ffi::CString::new(dir).unwrap();
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid C string and out pointer
    assert_eq!(unsafe { libc::statvfs(c.as_ptr(), &mut s) }, 0, "statvfs {dir}");
    s.f_bavail as u64 * s.f_frsize as u64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: stripe-copy SRC SIDE MANIFEST [--unit N] [--ratio A:B | --pattern 01..] [--max-mbps M] [--budget-gb G] [--min-free-gb F]");
        std::process::exit(2);
    }
    let (src, side, man) = (&a[1], &a[2], &a[3]);
    let (mut unit, mut ratio, mut pattern, mut mbps, mut budget, mut min_free) = (131072u64, (4u32, 3u32), None, 1500.0, 38.0, 60.0);
    let mut i = 4;
    while i + 1 < a.len() {
        let v = &a[i + 1];
        match a[i].as_str() {
            "--unit" => unit = v.parse().unwrap(),
            "--ratio" => {
                let (x, y) = v.split_once(':').expect("A:B");
                ratio = (x.parse().unwrap(), y.parse().unwrap());
            }
            "--pattern" => pattern = Some(Layout::parse_pattern(v).unwrap()),
            "--max-mbps" => mbps = v.parse().unwrap(),
            "--budget-gb" => budget = v.parse().unwrap(),
            "--min-free-gb" => min_free = v.parse().unwrap(),
            x => panic!("unknown arg {x}"),
        }
        i += 2;
    }
    let layout = match pattern {
        Some(p) => Layout::new(unit, p),
        None => Layout::ratio(unit, ratio.0, ratio.1),
    }
    .unwrap();
    let size = std::fs::metadata(src).expect(src).len();
    let need = layout.side_len(size);
    let dir = std::path::Path::new(side).parent().map(|p| p.to_str().unwrap().to_string()).unwrap_or(".".into());
    let dir = if dir.is_empty() { ".".to_string() } else { dir };
    let old = std::fs::metadata(side).map(|m| m.len()).unwrap_or(0);
    let free_after = (free_bytes(&dir) + old) as f64 - need as f64;
    eprintln!(
        "stripe-copy: {src} ({:.2} GB) -> {side}: {:.2} GB side ({:.1} % of units, pattern {}, unit {unit}); free after {:.1} GB",
        size as f64 / 1e9, need as f64 / 1e9, layout.side_share() * 100.0, layout.pattern_string(), free_after / 1e9
    );
    if need as f64 > budget * 1e9 {
        eprintln!("refused: side file {:.2} GB > budget {budget} GB", need as f64 / 1e9);
        std::process::exit(3);
    }
    if free_after < min_free * 1e9 {
        eprintln!("refused: would leave {:.1} GB free < {min_free} GB", free_after / 1e9);
        std::process::exit(3);
    }
    let t = std::time::Instant::now();
    match make_side(src, side, man, &layout, &CopyOpts { max_mbps: mbps, chunk: 16 << 20, progress: true }) {
        Ok(m) => eprintln!("stripe-copy: done in {:.0} s; manifest {man} (side {} bytes)", t.elapsed().as_secs_f64(), m.side_size),
        Err(e) => {
            eprintln!("stripe-copy: FAILED: {e}");
            std::process::exit(1);
        }
    }
}
