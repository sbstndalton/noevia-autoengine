#![cfg(feature = "trace")]
//! End to end on the host (no GPU): a fake libze_loader.so.1 reached both ways the engine reaches the real
//! one (PLT and dlopen+dlsym), a fake libllama whose llama_process makes one "pass", and the shim preloaded.
use std::path::{Path, PathBuf};
use std::process::Command;

fn target_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    exe.parent().unwrap().parent().unwrap().to_path_buf() // .../release/deps/preload-x -> .../release
}

fn cc(args: &[&str]) {
    let st = Command::new("cc").args(args).status().expect("cc");
    assert!(st.success(), "cc {args:?}");
}

fn build_fixtures(dir: &Path) {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let d = dir.to_str().unwrap();
    let f = |n: &str| fx.join(n).to_str().unwrap().to_string();
    cc(&["-shared", "-fPIC", "-O1", "-Wl,-soname,libze_loader.so.1", "-o", &format!("{d}/libze_loader.so.1"), &f("fake_ze.c")]);
    cc(&["-shared", "-fPIC", "-O1", "-o", &format!("{d}/libfakellama.so"), &f("fake_llama.c"), "-ldl"]);
    cc(&["-O1", "-o", &format!("{d}/driver"), &f("driver.c"), &format!("-L{d}"), "-l:libze_loader.so.1", "-lfakellama",
         &format!("-Wl,-rpath,{d}")]);
}

#[test]
fn preload_counts_passes_waits_copies() {
    let dir = std::env::temp_dir().join(format!("b50link-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    build_fixtures(&dir);
    let shim = target_dir().join("libb50link.so");
    assert!(shim.exists(), "{shim:?} missing (cargo builds the cdylib with the lib)");
    let out = Command::new("timeout")
        .arg("30")
        .arg(dir.join("driver"))
        .arg(&dir)
        .env("LD_PRELOAD", &shim)
        .env("LD_LIBRARY_PATH", &dir)
        .env("B50LINK_TRACE", "1")
        .env("B50LINK_OUT", &dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "driver failed: {}", String::from_utf8_lossy(&out.stderr));

    let trace = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with("-trace.jsonl")).expect("trace file");
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace).unwrap().lines()
        .map(|l| serde_json::from_str(l).unwrap()).collect();
    let s = lines.iter().position(|v| v["mark"] == "win:start").expect("start mark");
    let e = lines.iter().position(|v| v["mark"] == "win:end").expect("end mark");
    let ivs: Vec<&serde_json::Value> = lines[s + 1..e].iter().filter(|v| v["ctx"].as_i64().unwrap_or(-1) >= 0).collect();
    assert_eq!(ivs.len(), 8, "{ivs:?}");
    for (k, v) in ivs.iter().enumerate() {
        assert_eq!(v["ctx"].as_i64().unwrap(), (k % 2) as i64);
        assert_eq!(v["o_launch_d0"], 3, "{v}");
        assert_eq!(v["c_d2h_pin_d1_n"], 1, "{v}");
        assert_eq!(v["c_d2h_pin_d1_b"], 4096, "{v}");
        assert_eq!(v["o_copy_bcs_d1"], 1, "{v}");
        assert_eq!(v["s_evt_n"], 2, "{v}");
        assert_eq!(v["s_evt_poll_n"], 1, "{v}");
        assert_eq!(v["m_dec_n"], 1, "{v}");
        assert!(v["s_evt_ns"].as_u64().unwrap() >= 2_000_000, "{v}");
    }
    // the trailing cmdlist sync (PLT path) lands in the last interval before the end mark
    let tail: u64 = lines[s + 1..e].iter().map(|v| v["s_cl_n"].as_u64().unwrap_or(0)).sum();
    assert_eq!(tail, 1);

    let summ = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with("-summary.json")).expect("summary file");
    let sv: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(summ).unwrap()).unwrap();
    let pci: Vec<&str> = sv["devices"].as_array().unwrap().iter().map(|d| d["pci"].as_str().unwrap()).collect();
    assert_eq!(pci, ["0000:04:00.0", "0000:08:00.0"]);
    assert_eq!(sv["devices"][1]["copy_only_ordinals"], 2);
    assert!(dir.join("mark.ack").exists());

    // b50-report over the same trace: one window, 4 target + 4 draft passes, 2 blocking waits per pass
    // (+1 trailing cmdlist sync), 1 D2H copy of 4 KiB per pass
    let rep = Command::new(env!("CARGO_BIN_EXE_b50-report")).arg(&trace).arg("--json").output().unwrap();
    assert!(rep.status.success());
    let r: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&rep.stdout).lines().next().unwrap()).unwrap();
    assert_eq!(r["window"], "win");
    assert_eq!(r["target_passes"], 4);
    assert_eq!(r["draft_passes"], 4);
    assert_eq!(r["host_waits"], 17.0);
    assert_eq!(r["d2h"], 8.0);
    assert_eq!(r["d2h_kb"], 32.0);
    assert_eq!(r["launches"], 24.0);
    assert_eq!(r["host_waits_per_target_pass"], 17.0 / 4.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shim_is_inert_without_trace_env() {
    let dir = std::env::temp_dir().join(format!("b50link-test-off-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    build_fixtures(&dir);
    let out = Command::new("timeout").arg("30").arg(dir.join("driver")).arg(&dir)
        .env("LD_PRELOAD", target_dir().join("libb50link.so"))
        .env("LD_LIBRARY_PATH", &dir).env("B50LINK_OUT", &dir).env_remove("B50LINK_TRACE")
        .output().unwrap();
    // with tracing off nobody consumes the mark files, so the driver's 1 s mark waits just expire
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let n = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("b50link-")).count();
    assert_eq!(n, 0, "no output files when B50LINK_TRACE is unset");
    let _ = std::fs::remove_dir_all(&dir);
}
