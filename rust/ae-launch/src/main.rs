//! ae-launch CONFIG.json [--port P] [--name NAME] [--alias A] [--print]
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
    if fit_off(c) { a.push("-fit".into()); a.push("off".into()); }
    a
}

/// -fit off for a pinned plan (council r3 item 2; mirrors ae/launch.py fit_off): -ngl 99 + a placement flag + a set
/// -c, split mode not tensor. llama_params_fit can change nothing then but still measures the models (0.44 s on
/// Flash-Next). extra_args that already set -fit win.
fn fit_off(c: &Value) -> bool {
    let devs = c["devices"].as_array().map(|d| d.len()).unwrap_or(1);
    let tensor = devs > 1 && c["split_mode"].as_str() == Some("tensor");
    let ts = devs > 1 && c["tensor_split"].as_array().map(|t| !t.is_empty()).unwrap_or(false);
    let ncm = c["n_cpu_moe"].as_i64().map(|n| n > 0).unwrap_or(false);
    let ot = c["override_tensor"].as_array().map(|o| !o.is_empty()).unwrap_or(false);
    let ctx = c["ctx"].as_i64().map(|n| n != 0).unwrap_or(false);
    let own = c["extra_args"].as_array().map(|x| x.iter().any(|e| { let e = s(e); e == "-fit" || e == "--fit" }))
        .unwrap_or(false);
    (ts || ncm || ot) && ctx && !tensor && !own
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 { eprintln!("usage: ae-launch CONFIG.json [--port P] [--name NAME] [--alias A] [--print]"); std::process::exit(2); }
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
    let err = Command::new(&argv[0]).args(&argv[1..]).exec();
    eprintln!("ae-launch: exec docker failed: {err}"); std::process::exit(1);
}
