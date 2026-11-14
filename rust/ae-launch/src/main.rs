//! ae-launch CONFIG.json [--port P] [--name NAME] [--alias A] [--print]
//! ae-launch --kcache-gc DIR [IMAGE_REF]   (driver-cache upkeep only; prints {"dir","bytes","max","cleared"})
//! Rust port of ae/launch.py (owner 19:50Z: no Python in the runtime path). Builds the same argv byte for byte
//! (tests/test_rust_launch.py compares them) and execs docker in the foreground, so the router owns the process.
use serde_json::Value;
use std::os::unix::process::CommandExt;
use std::process::Command;

const MODELS_ROOT: &str = "/srv/noevia-models";

fn s(v: &Value) -> String {
    match v {
        Value::String(x) => x.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

fn render_gid() -> String {
    std::fs::read_to_string("/etc/group").ok()
        .and_then(|g| g.lines().find(|l| l.starts_with("render:"))
            .and_then(|l| l.split(':').nth(2).map(|x| x.to_string())))
        .unwrap_or_else(|| "render".to_string())
}

fn model_args(c: &Value) -> Vec<String> {
    let mut a = vec!["-m".into(), format!("/m/{}", s(&c["gguf"])), "-ngl".into(), "99".into(),
                     "-ub".into(), s(&c["ubatch"]), "-b".into(), s(&c["batch"]), "-fa".into(),
                     if c["fa"].as_bool().unwrap_or(true) { "on".into() } else { "off".into() }];
    let devs = c["devices"].as_array().map(|d| d.len()).unwrap_or(1);
    if devs > 1 {
        a.push("-sm".into()); a.push(s(&c["split_mode"]));
        if let Some(ts) = c["tensor_split"].as_array() {
            if !ts.is_empty() {
                a.push("-ts".into());
                a.push(ts.iter().map(s).collect::<Vec<_>>().join(","));
            }
        }
    }
    if let Some(n) = c["n_cpu_moe"].as_i64() { if n > 0 { a.push("--n-cpu-moe".into()); a.push(n.to_string()); } }
    if let Some(ots) = c["override_tensor"].as_array() { for o in ots { a.push("-ot".into()); a.push(s(o)); } }
    let kv = c["kv_type"].as_str().unwrap_or("f16").to_string();
    a.extend(["-ctk".into(), kv.clone(), "-ctv".into(), kv]);
    if c["kv_offload"].as_bool() == Some(false) { a.push("--no-kv-offload".into()); }
    if let Some(t) = c["threads"].as_i64() { if t > 0 { a.push("-t".into()); a.push(t.to_string()); } }
    if c["no_warmup"].as_bool().unwrap_or(false) { a.push("--no-warmup".into()); }
    a
}

fn server_args(c: &Value, alias: Option<&str>) -> Vec<String> {
    let mut a = model_args(c);
    a.extend(["-c".into(), s(&c["ctx"]), "-np".into(), "1".into(), "--jinja".into(), "--metrics".into(),
              "--no-webui".into(), "--host".into(), "0.0.0.0".into(), "--port".into(), "8080".into()]);
    if let Some(sp) = c["spec"].as_object() {
        let ty = sp.get("type").map(s).unwrap_or_default();
        a.push("--spec-type".into()); a.push(ty.clone());
        if let Some(m) = sp.get("model") { a.extend(["--model-draft".into(), format!("/m/{}", s(m)), "--spec-draft-ngl".into(), "99".into()]); }
        if ty.starts_with("draft-") {
            a.push("--spec-draft-n-max".into());
            a.push(sp.get("n_max").map(s).unwrap_or_else(|| "3".into()));
        }
        if ty == "ngram-simple" {
            if let Some(m) = sp.get("size_m") { a.push("--spec-ngram-simple-size-m".into()); a.push(s(m)); }
        }
    }
    if let Some(x) = c["extra_args"].as_array() { for e in x { a.push(s(e)); } }
    if let Some(al) = alias { a.push("--alias".into()); a.push(al.into()); }
    a
}

fn docker_argv(c: &Value, images: &Value, name: &str, port: u16, alias: Option<&str>) -> Vec<String> {
    let img = &images[c["image"].as_str().unwrap_or("prod")];
    let mut a: Vec<String> = vec!["docker".into(), "run".into(), "--rm".into(), "--name".into(), name.into()];
    if let Some(env) = c["env"].as_object() {
        let mut keys: Vec<_> = env.keys().collect(); keys.sort();
        for k in keys { a.push("-e".into()); a.push(format!("{}={}", k, s(&env[k]))); }
    }
    if let Some(ds) = c["devices"].as_array() {
        for d in ds { a.push("--device".into()); a.push(format!("/dev/dri/renderD{}", 128 + d.as_i64().unwrap_or(0))); }
    }
    a.extend(["--group-add".into(), render_gid(), "-p".into(), format!("127.0.0.1:{}:8080", port),
              "-v".into(), format!("{}:/m:ro", MODELS_ROOT)]);
    if let Some(ms) = c["mounts"].as_array() { for m in ms { a.push("-v".into()); a.push(s(m)); } }
    if let Some(g) = c["mem_limit_gb"].as_i64() { if g > 0 { a.push(format!("--memory={}g", g)); a.push(format!("--memory-swap={}g", g)); } }
    a.extend(["--entrypoint".into(), img["tool"].as_str().unwrap_or("/app/llama-server").into(), s(&img["ref"])]);
    a.extend(server_args(c, alias));
    a
}

const KCACHE_MOUNT: &str = "/kcache";
const KCACHE_MAX_MB: u64 = 2048;

fn dir_bytes(p: &std::path::Path) -> u64 {
    let mut n = 0;
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            match e.metadata() {
                Ok(m) if m.is_dir() => n += dir_bytes(&e.path()),
                Ok(m) => n += m.len(),
                Err(_) => {}
            }
        }
    }
    n
}

/// Host directory of a config's driver-cache mount ("DIR:/kcache"), if it has one (council r4 item 1).
fn kcache_dir(c: &Value) -> Option<String> {
    c["mounts"].as_array()?.iter().filter_map(|m| m.as_str())
        .find_map(|m| m.strip_suffix(&format!(":{}", KCACHE_MOUNT)).map(|d| d.to_string()))
}

/// Keep the persistent NEO/SYCL cache bounded: create DIR as our user (docker would create it as root), and empty it
/// when it holds more than AE_KCACHE_MAX_MB (default 2048). Files the container wrote are root-owned, so a failed
/// host-side delete falls back to `rm -rf` inside IMAGE_REF with the directory mounted.
fn kcache_gc(dir: &str, image: Option<&str>) -> String {
    let max = std::env::var("AE_KCACHE_MAX_MB").ok().and_then(|x| x.parse::<u64>().ok()).unwrap_or(KCACHE_MAX_MB) << 20;
    let p = std::path::Path::new(dir);
    let _ = std::fs::create_dir_all(p);
    let bytes = dir_bytes(p);
    let mut cleared = false;
    if bytes > max {
        let mut ok = true;
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let r = if e.path().is_dir() { std::fs::remove_dir_all(e.path()) } else { std::fs::remove_file(e.path()) };
                ok &= r.is_ok();
            }
        }
        if !ok {
            if let Some(img) = image {
                let _ = Command::new("docker").args(["run", "--rm", "-v", &format!("{}:{}", dir, KCACHE_MOUNT), "--entrypoint", "/bin/sh", img,
                    "-c", &format!("rm -rf {}/* {}/.[!.]*", KCACHE_MOUNT, KCACHE_MOUNT)]).status();
            }
        }
        cleared = dir_bytes(p) <= max;
    }
    format!("{{\"dir\":{:?},\"bytes\":{},\"max\":{},\"cleared\":{}}}", dir, bytes, max, cleared)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 { eprintln!("usage: ae-launch CONFIG.json [--port P] [--name NAME] [--alias A] [--print]"); std::process::exit(2); }
    if args[1] == "--kcache-gc" {
        if args.len() < 3 { eprintln!("usage: ae-launch --kcache-gc DIR [IMAGE_REF]"); std::process::exit(2); }
        println!("{}", kcache_gc(&args[2], args.get(3).map(|x| x.as_str())));
        return;
    }
    let (mut port, mut name, mut alias, mut print) = (18190u16, "nrouter-llama".to_string(), None::<String>, false);
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--port" => { port = args[i + 1].parse().expect("--port"); i += 1; }
            "--name" => { name = args[i + 1].clone(); i += 1; }
            "--alias" => { alias = Some(args[i + 1].clone()); i += 1; }
            "--print" => print = true,
            x => { eprintln!("ae-launch: unknown argument {x}"); std::process::exit(2); }
        }
        i += 1;
    }
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("read config")).expect("config JSON");
    let c = &doc["config"];
    if c["engine"].as_str() != Some("llamacpp") { eprintln!("ae-launch: engine {} is not launchable here", c["engine"]); std::process::exit(2); }
    let al = alias.or_else(|| doc["alias"].as_str().map(|x| x.to_string()));
    let argv = docker_argv(c, &doc["images"], &name, port, al.as_deref());
    if print { println!("{}", argv.join(" ")); return; }
    if let Some(d) = kcache_dir(c) {
        eprintln!("ae-launch: kcache {}", kcache_gc(&d, doc["images"][c["image"].as_str().unwrap_or("prod")]["ref"].as_str()));
    }
    let err = Command::new(&argv[0]).args(&argv[1..]).exec();
    eprintln!("ae-launch: exec docker failed: {err}"); std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn kcache_mount_found() {
        assert_eq!(kcache_dir(&json!({"mounts": ["/a:/work", "/srv/c/ae-kcache:/kcache"]})).as_deref(), Some("/srv/c/ae-kcache"));
        assert_eq!(kcache_dir(&json!({"mounts": ["/a:/work"]})), None);
        assert_eq!(kcache_dir(&json!({})), None);
    }

    #[test]
    fn kcache_gc_bounds_the_dir() {
        let d = std::env::temp_dir().join(format!("ae-kcache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let ds = d.to_str().unwrap().to_string();
        let out = kcache_gc(&ds, None);
        assert!(d.is_dir() && out.contains("\"bytes\":0") && out.contains("\"cleared\":false"), "{out}");
        std::fs::create_dir_all(d.join("sycl/x")).unwrap();
        std::fs::write(d.join("sycl/x/blob"), vec![0u8; 3 << 20]).unwrap();
        std::fs::write(d.join("neo.bin"), vec![0u8; 1 << 20]).unwrap();
        std::env::set_var("AE_KCACHE_MAX_MB", "8");
        assert!(kcache_gc(&ds, None).contains("\"cleared\":false"));
        assert_eq!(dir_bytes(&d), 4 << 20);
        std::env::set_var("AE_KCACHE_MAX_MB", "2");
        let out = kcache_gc(&ds, None);
        std::env::remove_var("AE_KCACHE_MAX_MB");
        assert!(out.contains("\"cleared\":true"), "{out}");
        assert!(d.is_dir() && dir_bytes(&d) == 0);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
