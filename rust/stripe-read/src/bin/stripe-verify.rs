//! stripe-verify MANIFEST [--full | --samples N] [--len BYTES]
//! The quality gate: striped reads must return the exact bytes of plain source reads. --full compares the whole
//! file in --len windows (default 16 MiB); otherwise N random aligned windows. Exit 0 only when every byte matches.
use stripe_read::{AlignedBuf, Manifest, Source};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let man = Manifest::load(a.get(1).expect("usage: stripe-verify MANIFEST [--full|--samples N] [--len B]")).unwrap();
    if let Some(r) = man.stale_reason() {
        eprintln!("stale: {r}");
        std::process::exit(1);
    }
    let (mut full, mut samples, mut len) = (false, 2000u64, 16usize << 20);
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--full" => full = true,
            "--samples" => {
                samples = a[i + 1].parse().unwrap();
                i += 1;
            }
            "--len" => {
                len = a[i + 1].parse().unwrap();
                i += 1;
            }
            x => panic!("unknown arg {x}"),
        }
        i += 1;
    }
    let plain = Source::open_plain(&man.src).unwrap();
    let striped = Source::open_striped(man.clone()).unwrap();
    let size = plain.size();
    let (mut pa, mut pb) = (AlignedBuf::new(len), AlignedBuf::new(len));
    let mut x = 0x0123_4567_89ab_cdefu64;
    let (mut checked, mut windows) = (0u64, 0u64);
    let t = std::time::Instant::now();
    let mut off = 0u64;
    loop {
        let (o, l) = if full {
            if off >= size {
                break;
            }
            let o = off;
            off += len as u64;
            (o, len)
        } else {
            if windows >= samples {
                break;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let l = (((x >> 40) as usize % len) / 4096 + 1) * 4096;
            ((x % size) / 4096 * 4096, l)
        };
        let n1 = plain.read_at(&mut pa.as_mut_slice()[..l], o).unwrap();
        let n2 = striped.read_at(&mut pb.as_mut_slice()[..l], o).unwrap();
        if n1 != n2 || pa.as_slice()[..n1] != pb.as_slice()[..n2] {
            let first = pa.as_slice()[..n1].iter().zip(&pb.as_slice()[..n2]).position(|(p, q)| p != q);
            eprintln!("MISMATCH at window {o} len {l}: n {n1} vs {n2}, first differing byte {:?}", first.map(|f| o + f as u64));
            std::process::exit(1);
        }
        checked += n1 as u64;
        windows += 1;
    }
    println!(
        "{{\"verify\":\"{}\",\"manifest_src\":\"{}\",\"windows\":{windows},\"bytes\":{checked},\"secs\":{:.1},\"ok\":true}}",
        if full { "full" } else { "sampled" }, man.src, t.elapsed().as_secs_f64()
    );
}
