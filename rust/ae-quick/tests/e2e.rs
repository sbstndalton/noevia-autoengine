//! End-to-end tests: the real binary against a fake llama-server on an ephemeral port (never 18295-18299)
//! and a fake `docker` script (AE_QUICK_DOCKER) that prints a canned `docker inspect` document.
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Default)]
struct Fake {
    garbage: std::sync::atomic::AtomicBool,
    short_decode: std::sync::atomic::AtomicBool,
    completions: AtomicUsize,
}

fn answer(q: &str) -> &'static str {
    if q.contains("17*23") { "391" }
    else if q.contains("(48/6)") { "29" }
    else if q.contains("prime") { "2, 3, 5, 7, 11" }
    else if q.contains("autoengine") { "enigneotua" }
    else if q.contains("JSON") { "{\"name\": \"QA-Tester\", \"count\": 3}" }
    else if q.contains("Python") { "30" }
    else if q.contains("three words") { "ONE TWO THREE" }
    else { "Au" }
}

fn serve(fake: Arc<Fake>, model_path: &'static str) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let mut buf = Vec::new();
            let mut tmp = [0u8; 8192];
            let (head_end, clen) = loop {
                let n = s.read(&mut tmp).unwrap_or(0);
                if n == 0 { break (0, 0); }
                buf.extend_from_slice(&tmp[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                    let cl = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse().ok()).unwrap_or(0usize);
                    if buf.len() >= p + 4 + cl { break (p + 4, cl); }
                }
            };
            if head_end == 0 { continue; }
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
            let body: Value = serde_json::from_slice(&buf[head_end..head_end + clen]).unwrap_or(Value::Null);
            let garbage = fake.garbage.load(Ordering::SeqCst);
            let resp = match path.as_str() {
                "/health" => json!({"status": "ok"}),
                "/props" => json!({"model_path": model_path}),
                "/completion" => {
                    fake.completions.fetch_add(1, Ordering::SeqCst);
                    let n = body["n_predict"].as_u64().unwrap_or(0);
                    let big = body["prompt"].as_str().map_or(0, |p| p.len()) > 10_000;
                    if big {
                        json!({"timings": {"prompt_n": 4100, "prompt_per_second": 61.8, "predicted_n": n, "predicted_per_second": 5.0}})
                    } else {
                        let pn = if fake.short_decode.load(Ordering::SeqCst) { n / 2 } else { n };
                        json!({"timings": {"prompt_n": 12, "prompt_per_second": 30.0, "predicted_n": pn, "predicted_per_second": 8.3, "draft_n": 100, "draft_n_accepted": 71}})
                    }
                }
                "/v1/chat/completions" => {
                    let q = body["messages"][0]["content"].as_str().unwrap_or("");
                    let a = if garbage { "zzz qqq banana".to_string() } else { answer(q).to_string() };
                    json!({"choices": [{"message": {"content": a}}]})
                }
                _ => json!({}),
            };
            let out = resp.to_string();
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len()).as_bytes());
        }
    });
    port
}

static N: AtomicU64 = AtomicU64::new(0);

struct Env {
    dir: PathBuf,
    port: u16,
    fake: Arc<Fake>,
}

impl Env {
    fn new(host_port_override: Option<&str>, props_model: &'static str) -> Env {
        let dir = std::env::temp_dir().join(format!("ae-quick-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(dir.join("models")).unwrap();
        std::fs::write(dir.join("models/m.gguf"), b"weights").unwrap();
        let fake = Arc::new(Fake::default());
        let port = serve(fake.clone(), props_model);
        let hp = host_port_override.map(String::from).unwrap_or_else(|| port.to_string());
        let insp = json!([{"State": {"Running": true, "StartedAt": "2026-11-13T00:00:00Z"}, "Config": {"Image": "autoengine-test:1"},
            "HostConfig": {"PortBindings": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": hp}]}},
            "Args": ["-m", "/m/m.gguf", "-c", "4096", "--port", "8080"]}]);
        std::fs::write(dir.join("inspect.json"), insp.to_string()).unwrap();
        let script = dir.join("docker");
        std::fs::write(&script, format!("#!/bin/sh\n[ \"$1\" = inspect ] || exit 1\n[ \"$2\" = ae-run ] || {{ echo 'No such object' >&2; exit 1; }}\ncat {}/inspect.json\n", dir.display())).unwrap();
        Command::new("chmod").arg("+x").arg(&script).status().unwrap();
        Env { dir, port, fake }
    }

    fn run(&self, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ae-quick"))
            .args(["--url", &format!("http://127.0.0.1:{}", self.port), "--tag", "test-model", "--state"]).arg(self.dir.join("state"))
            .args(extra)
            .env("AE_QUICK_DOCKER", self.dir.join("docker")).env("AE_MODELS_ROOT", self.dir.join("models"))
            .output().unwrap()
    }
}

impl Drop for Env {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.dir); }
}

fn json_line(o: &Output) -> Value { serde_json::from_str(String::from_utf8_lossy(&o.stdout).lines().next().unwrap()).unwrap() }
fn stderr(o: &Output) -> String { String::from_utf8_lossy(&o.stderr).to_string() }

#[test]
fn passes_caches_and_forces() {
    let e = Env::new(None, "/m/m.gguf");
    let o = e.run(&[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let r = json_line(&o);
    assert_eq!(r["pass"], true);
    assert_eq!(r["smoke"]["score"], 8);
    assert_eq!(r["speed"]["tg"], 8.3);
    assert_eq!(r["speed"]["pp"], 61.8);
    assert_eq!(r["speed"]["draft_acceptance"], 0.71);
    assert_eq!(r["cached"], false);
    let human = String::from_utf8_lossy(&o.stdout).lines().nth(1).unwrap().to_string();
    assert!(human.contains("decode 8.3 t/s") && human.contains("draft acc 71%") && human.contains("smoke 8/8") && human.contains("PASS"), "{human}");
    let key = r["key"].as_str().unwrap();
    assert!(e.dir.join(format!("state/quick/{key}.json")).exists());
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 3);   // warm-up, decode, prefill

    // Same inputs: served from the cache, the server is not touched again.
    let o2 = e.run(&[]);
    assert_eq!(json_line(&o2)["cached"], true);
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 3);
    // --force reruns.
    assert_eq!(json_line(&e.run(&["--force"]))["cached"], false);
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 6);
    // A different model file is a different key.
    std::fs::write(e.dir.join("models/m.gguf"), b"different weights").unwrap();
    assert_ne!(json_line(&e.run(&[]))["key"].as_str().unwrap(), key);
}

#[test]
fn identity_check_fails_a_broken_change() {
    let e = Env::new(None, "/m/m.gguf");
    let o = e.run(&["--set-reference"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(json_line(&o)["identity"]["status"], "no-reference");
    assert!(e.dir.join("state/quick/ref-test-model.json").exists());
    // Same answers under another key (n-predict changes the key): identity ok.
    let ok = e.run(&["--n-predict", "64"]);
    assert_eq!(json_line(&ok)["identity"]["status"], "ok");
    assert_eq!(json_line(&ok)["identity"]["exact"], 8);
    // A broken engine change: garbage answers.
    e.fake.garbage.store(true, Ordering::SeqCst);
    let bad = e.run(&["--n-predict", "32"]);
    assert_eq!(bad.status.code(), Some(1));
    let r = json_line(&bad);
    assert_eq!(r["pass"], false);
    assert_eq!(r["identity"]["status"], "fail");
    assert_eq!(r["smoke"]["score"], 0);
    assert!(String::from_utf8_lossy(&bad.stdout).contains("FAIL"));
}

#[test]
fn invalid_speed_probe_fails() {
    let e = Env::new(None, "/m/m.gguf");
    e.fake.short_decode.store(true, Ordering::SeqCst);
    let o = e.run(&[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(json_line(&o)["reasons"].to_string().contains("decode probe invalid"));
}

#[test]
fn guard_refuses_foreign_servers_before_any_probe() {
    // The container publishes another host port than the one answering.
    let e = Env::new(Some("18296"), "/m/m.gguf");
    let o = e.run(&[]);
    assert_eq!(o.status.code(), Some(3));
    assert!(stderr(&o).contains("REFUSED") && stderr(&o).contains("foreign server"), "{}", stderr(&o));
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 0);
    assert!(!e.dir.join("state/quick").exists());
    // The answering server reports a different model than the container's.
    let e = Env::new(None, "/m/other.gguf");
    let o = e.run(&[]);
    assert_eq!(o.status.code(), Some(3));
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 0);
    // Wrong container name or expected image/model.
    let e = Env::new(None, "/m/m.gguf");
    assert_eq!(e.run(&["--container", "nope"]).status.code(), Some(3));
    assert_eq!(e.run(&["--image", "other:2"]).status.code(), Some(3));
    assert_eq!(e.run(&["--gguf", "wanted.gguf"]).status.code(), Some(3));
    assert_eq!(e.fake.completions.load(Ordering::SeqCst), 0);
}

#[test]
fn appends_an_iterations_row() {
    let e = Env::new(None, "/m/m.gguf");
    let it = e.dir.join("ITERATIONS.md");
    std::fs::write(&it, "# Engine iterations\n\n| when | step |\n|---|---|\n").unwrap();
    let it_s = it.to_str().unwrap();
    let o = e.run(&["--append-iterations", "014b-n3 MTP head n=3", "--iterations", it_s, "--model-label", "Flash-Next"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let text = std::fs::read_to_string(&it).unwrap();
    let row = text.lines().last().unwrap();
    assert!(row.contains("| 014b-n3 | MTP head n=3 (ae-quick) | Flash-Next | - -> 8.3 | - -> 61.8 | - | - | identity - smoke 8/8 | quick pass |"), "{row}");
    // The next run (other key) takes the first one as its "before".
    let o = e.run(&["--n-predict", "64", "--append-iterations", "014c head n=4", "--iterations", it_s, "--model-label", "Flash-Next"]);
    assert_eq!(o.status.code(), Some(0));
    assert!(std::fs::read_to_string(&it).unwrap().lines().last().unwrap().contains("| 8.3 -> 8.3 | 61.8 -> 61.8 |"));
}

#[test]
fn usage_errors_exit_2() {
    let o = Command::new(env!("CARGO_BIN_EXE_ae-quick")).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("usage"));
}
