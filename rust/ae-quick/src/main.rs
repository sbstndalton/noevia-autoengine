//! ae-quick: a 1-5 minute targeted check of a running llama-server (owner li37: every engine change gets one).
//!
//!   ae-quick --url http://127.0.0.1:18295 --tag <model-tag> [--container ae-run] [--gguf FILE] [--image TAG]
//!            [--model-file PATH] [--state DIR] [--iterations FILE] [--n-predict 128] [--smoke-tokens 128]
//!            [--min-smoke 6] [--identity-threshold 0.9] [--set-reference] [--force] [--baseline KEY]
//!            [--model-label L] [--append-iterations "<step> <change>"]
//!
//! Speed probe (short + ~4K-token prompt, greedy, draft acceptance if the server reports it), 8-prompt smoke,
//! identity check against `<state>/quick/ref-<tag>.json`, result cache keyed on model file + image + server args +
//! prompt set. No Python in the runtime path (owner rule); stdlib + serde_json only.
mod guard;
mod http;
mod prompts;
mod pyrand;
mod sha256;
mod store;

use http::Client;
use serde_json::{json, Value};
use sha256::sha256_hex;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PROMPT_VERSION: &str = "ae-quick-v1";
const USAGE: &str = "usage: ae-quick --url http://HOST:PORT --tag MODEL_TAG [--container ae-run] [--gguf FILE] [--image TAG] \
[--model-file PATH] [--state DIR] [--iterations FILE] [--n-predict N] [--smoke-tokens N] [--min-smoke N] \
[--identity-threshold X] [--set-reference] [--force] [--baseline KEY] [--model-label L] [--append-iterations \"<step> <change>\"]";

struct Opts {
    url: String,
    tag: String,
    container: String,
    gguf: Option<String>,
    image: Option<String>,
    model_file: Option<String>,
    state: PathBuf,
    iterations: Option<PathBuf>,
    n_predict: u64,
    smoke_tokens: u64,
    min_smoke: u64,
    identity_threshold: f64,
    set_reference: bool,
    force: bool,
    baseline: Option<String>,
    model_label: Option<String>,
    append: Option<String>,
    timeout: u64,
}

fn parse_args() -> Result<Opts, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Opts {
        url: String::new(), tag: String::new(), container: "ae-run".into(), gguf: None, image: None, model_file: None,
        state: std::env::var("AE_STATE").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("state")), iterations: None,
        n_predict: 128, smoke_tokens: 128, min_smoke: 6, identity_threshold: 0.9, set_reference: false, force: false,
        baseline: None, model_label: None, append: None, timeout: 900,
    };
    let mut i = 0;
    let val = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let f = args[i].clone();
        let num = |s: String| s.parse::<u64>().map_err(|_| format!("{f}: not a number"));
        match f.as_str() {
            "--url" => o.url = val(&mut i, &f)?,
            "--tag" | "--model-tag" => o.tag = val(&mut i, &f)?,
            "--container" => o.container = val(&mut i, &f)?,
            "--gguf" => o.gguf = Some(val(&mut i, &f)?),
            "--image" | "--image-tag" => o.image = Some(val(&mut i, &f)?),
            "--model-file" => o.model_file = Some(val(&mut i, &f)?),
            "--state" => o.state = PathBuf::from(val(&mut i, &f)?),
            "--iterations" => o.iterations = Some(PathBuf::from(val(&mut i, &f)?)),
            "--n-predict" => o.n_predict = num(val(&mut i, &f)?)?,
            "--smoke-tokens" => o.smoke_tokens = num(val(&mut i, &f)?)?,
            "--min-smoke" => o.min_smoke = num(val(&mut i, &f)?)?,
            "--timeout" => o.timeout = num(val(&mut i, &f)?)?,
            "--identity-threshold" => o.identity_threshold = val(&mut i, &f)?.parse().map_err(|_| format!("{f}: not a number"))?,
            "--set-reference" => o.set_reference = true,
            "--force" => o.force = true,
            "--baseline" => o.baseline = Some(val(&mut i, &f)?),
            "--model-label" => o.model_label = Some(val(&mut i, &f)?),
            "--append-iterations" => o.append = Some(val(&mut i, &f)?),
            "-h" | "--help" => return Err(String::new()),
            x => return Err(format!("unknown argument {x}")),
        }
        i += 1;
    }
    if o.url.is_empty() || o.tag.is_empty() { return Err("--url and --tag are required".into()); }
    if o.n_predict == 0 || o.smoke_tokens == 0 { return Err("--n-predict and --smoke-tokens must be positive".into()); }
    Ok(o)
}

fn fail(code: i32, msg: &str) -> ! {
    eprintln!("ae-quick: {msg}");
    std::process::exit(code);
}

/// path:size:mtime of the host copy of the model (hashing multi-GB weights would defeat a 1-5 min check).
fn model_ident(o: &Opts, model_arg: &str) -> (String, bool) {
    let root = std::env::var("AE_MODELS_ROOT").unwrap_or_else(|_| "/srv/noevia-models".into());
    let path = match &o.model_file {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(&root).join(model_arg.strip_prefix("/m/").unwrap_or(model_arg)),
    };
    match std::fs::metadata(&path) {
        Ok(m) => {
            let mt = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            (format!("{}:{}:{mt}", path.display(), m.len()), true)
        }
        Err(_) => (format!("unresolved:{model_arg}"), false),
    }
}

fn cache_key(tag: &str, model: &str, image: &str, args: &[String], o: &Opts) -> String {
    let mut set = vec![PROMPT_VERSION.to_string(), prompts::short_prompt(), prompts::long_prompt(), prompts::warmup_prompt()];
    set.extend(prompts::SMOKE.iter().map(|(q, _)| q.to_string()));
    let prompt_set = sha256_hex(set.join("\u{0}").as_bytes());
    let all = [tag, model, image, &args.join("\u{1f}"), &prompt_set, &o.n_predict.to_string(), &o.smoke_tokens.to_string()].join("\n");
    sha256_hex(all.as_bytes())[..16].to_string()
}

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

fn completion(c: &Client, prompt: &str, n_predict: u64, ignore_eos: bool, t: Duration) -> Result<Value, String> {
    c.post("/completion", &json!({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": false, "ignore_eos": ignore_eos, "stream": false}), t)
}

fn chat(c: &Client, q: &str, max_tokens: u64, t: Duration) -> Result<String, String> {
    let r = c.post("/v1/chat/completions", &json!({"messages": [{"role": "user", "content": q}], "max_tokens": max_tokens,
        "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": false, "top_p": 1.0, "min_p": 0.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": false}}), t)?;
    Ok(r["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string())
}

fn speed_probe(c: &Client, o: &Opts, t: Duration) -> Result<(Value, Vec<String>), String> {
    let mut problems = Vec::new();
    completion(c, &prompts::warmup_prompt(), 16, true, t)?;
    let d = completion(c, &prompts::short_prompt(), o.n_predict, true, t)?;
    let dt = &d["timings"];
    let (tg, tg_n) = (dt["predicted_per_second"].as_f64().unwrap_or(0.0), dt["predicted_n"].as_u64().unwrap_or(0));
    if tg <= 0.0 || tg_n != o.n_predict {
        problems.push(format!("decode probe invalid: {tg_n} of {} tokens predicted, {tg:.1} t/s", o.n_predict));
    }
    let (dn, da) = (dt["draft_n"].as_u64().unwrap_or(0), dt["draft_n_accepted"].as_u64().unwrap_or(0));
    let p = completion(c, &prompts::long_prompt(), 8, false, t)?;
    let pt = &p["timings"];
    let (pp, pp_n) = (pt["prompt_per_second"].as_f64().unwrap_or(0.0), pt["prompt_n"].as_u64().unwrap_or(0));
    if pp <= 0.0 || pp_n < 2000 {
        problems.push(format!("prefill probe invalid: {pp_n} prompt tokens evaluated (expected ~4K), {pp:.1} t/s"));
    }
    let speed = json!({"tg": tg, "tg_tokens": tg_n, "n_predict": o.n_predict, "pp": pp, "pp_tokens": pp_n,
        "draft_n": dn, "draft_accepted": da, "draft_acceptance": if dn > 0 { json!(da as f64 / dn as f64) } else { Value::Null }});
    Ok((speed, problems))
}

fn smoke(c: &Client, o: &Opts, t: Duration) -> Value {
    let mut score = 0;
    let answers: Vec<Value> = prompts::SMOKE.iter().enumerate().map(|(i, (q, _))| {
        let a = chat(c, q, o.smoke_tokens, t).unwrap_or_else(|e| format!("<error {e}>"));
        let ok = prompts::check_smoke(i, &a);
        score += u64::from(ok);
        json!({"q": i, "ok": ok, "a": prompts::strip_think(&a)})
    }).collect();
    json!({"score": score, "total": prompts::SMOKE.len(), "answers": answers})
}

fn answers_of(smoke: &Value) -> Vec<String> {
    smoke["answers"].as_array().map(|a| a.iter().map(|x| x["a"].as_str().unwrap_or("").to_string()).collect()).unwrap_or_default()
}

/// Identity against the saved reference: mean token similarity (greedy decoding should match exactly).
fn identity(reference: Option<&Value>, answers: &[String], threshold: f64) -> Value {
    let Some(r) = reference else { return json!({"status": "no-reference"}) };
    let ref_answers: Vec<String> = r["answers"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
    if ref_answers.len() != answers.len() { return json!({"status": "no-reference", "note": "reference has a different prompt set"}); }
    let sims: Vec<f64> = ref_answers.iter().zip(answers).map(|(a, b)| prompts::similarity(a, b)).collect();
    let exact = ref_answers.iter().zip(answers).filter(|(a, b)| a.trim() == b.trim()).count();
    let mean = sims.iter().sum::<f64>() / sims.len().max(1) as f64;
    json!({"status": if mean >= threshold { "ok" } else { "fail" }, "similarity": mean, "exact": exact, "of": sims.len(),
           "threshold": threshold, "reference_key": r["key"].clone()})
}

fn human(r: &Value) -> String {
    let s = &r["speed"];
    let acc = s["draft_acceptance"].as_f64().map_or("no draft stats".to_string(), |a| format!("draft acc {:.0}%", a * 100.0));
    let id = match r["identity"]["status"].as_str() {
        Some("no-reference") => "identity no reference".to_string(),
        Some(st) => format!("identity {st} {:.2}", r["identity"]["similarity"].as_f64().unwrap_or(0.0)),
        None => "identity -".into(),
    };
    format!("ae-quick {}: decode {:.1} t/s ({acc}), prefill {:.1} t/s ({} tok), smoke {}/{}, {id} -> {}{} [key {}{}]",
            r["tag"].as_str().unwrap_or("?"), s["tg"].as_f64().unwrap_or(0.0), s["pp"].as_f64().unwrap_or(0.0), s["pp_tokens"],
            r["smoke"]["score"], r["smoke"]["total"], if r["pass"] == true { "PASS" } else { "FAIL" },
            if r["pass"] == true { String::new() } else { format!(" ({})", r["reasons"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")).unwrap_or_default()) },
            r["key"].as_str().unwrap_or("?"), if r["cached"] == true { ", cached" } else { "" })
}

fn main() {
    let o = match parse_args() {
        Ok(o) => o,
        Err(m) => { if !m.is_empty() { eprintln!("ae-quick: {m}"); } eprintln!("{USAGE}"); std::process::exit(2); }
    };
    let t0 = Instant::now();
    let client = Client::new(&o.url).unwrap_or_else(|e| fail(2, &e));
    let quick_dir = o.state.join("quick");
    let docker = std::env::var("AE_QUICK_DOCKER").unwrap_or_else(|_| "docker".into());

    // Guard: the answering server must be the expected container serving the expected model.
    let insp = guard::docker_inspect(&docker, &o.container).unwrap_or_else(|e| fail(3, &format!("REFUSED: {e}")));
    let probe = Duration::from_secs(10);
    let health = client.get("/health", probe).unwrap_or_else(|e| fail(3, &format!("REFUSED: server not answering: {e}")));
    if health["status"].as_str() != Some("ok") { fail(3, &format!("REFUSED: /health is {health}, not ok")); }
    let props = client.get("/props", probe).ok();
    let g = guard::check(&o.container, &insp, client.port, o.gguf.as_deref(), o.image.as_deref(), props.as_ref())
        .unwrap_or_else(|e| fail(3, &format!("REFUSED: {e}")));

    let (model_id, resolved) = model_ident(&o, &g.model_arg);
    if !resolved { eprintln!("ae-quick: warning: model file for {} not found on the host; the cache key cannot see weight changes (use --model-file)", g.model_arg); }
    let key = cache_key(&o.tag, &model_id, &g.image, &g.args, &o);
    let rpath = store::result_path(&quick_dir, &key);

    let cached = if o.force { None } else { store::read_json(&rpath) };
    let result = match cached {
        Some(mut r) => { r["cached"] = json!(true); r }
        None => {
            let t = Duration::from_secs(o.timeout);
            let (speed, mut problems) = speed_probe(&client, &o, t).unwrap_or_else(|e| fail(4, &format!("speed probe: {e}")));
            let sm = smoke(&client, &o, t);
            // The container must still be the same run (a restart mid-probe invalidates the numbers).
            let after = guard::docker_inspect(&docker, &o.container).and_then(|i| guard::check(&o.container, &i, client.port, o.gguf.as_deref(), o.image.as_deref(), None));
            match after {
                Ok(a) if a.started_at == g.started_at => {}
                Ok(_) => fail(3, "REFUSED: the container restarted during the probe; result discarded"),
                Err(e) => fail(3, &format!("REFUSED: {e}; result discarded")),
            }
            let answers = answers_of(&sm);
            let reference = store::read_json(&store::reference_path(&quick_dir, &o.tag));
            let id = identity(reference.as_ref(), &answers, o.identity_threshold);
            let score = sm["score"].as_u64().unwrap_or(0);
            if score < o.min_smoke { problems.push(format!("smoke {score}/{} below {}", prompts::SMOKE.len(), o.min_smoke)); }
            if id["status"] == "fail" {
                problems.push(format!("identity {:.2} below {:.2} vs reference {}", id["similarity"].as_f64().unwrap_or(0.0), o.identity_threshold, id["reference_key"].as_str().unwrap_or("?")));
            }
            let at = now();
            let r = json!({"ver": 1, "key": key, "tag": o.tag, "at_epoch": at, "at": store::iso_minute(at), "container": g.container,
                "image": g.image, "model": g.model_arg, "model_file": model_id, "model_file_resolved": resolved, "server_args": g.args,
                "speed": speed, "smoke": sm, "identity": id, "pass": problems.is_empty(), "reasons": problems,
                "wall_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0, "cached": false});
            if let Err(e) = store::write_json(&rpath, &r) { fail(4, &e); }
            r
        }
    };

    if o.set_reference {
        let score = result["smoke"]["score"].as_u64().unwrap_or(0);
        if score < o.min_smoke {
            eprintln!("ae-quick: not saving a reference: smoke {score} is below {}", o.min_smoke);
        } else {
            let doc = store::reference_doc(&o.tag, &key, result["at_epoch"].as_u64().unwrap_or(0), &answers_of(&result["smoke"]));
            if let Err(e) = store::write_json(&store::reference_path(&quick_dir, &o.tag), &doc) { fail(4, &e); }
            eprintln!("ae-quick: reference for {} saved from run {key}", o.tag);
        }
    }
    if let Some(a) = &o.append {
        let (step, change) = a.trim().split_once(char::is_whitespace).unwrap_or((a.trim(), ""));
        if step.is_empty() { fail(2, "--append-iterations needs \"<step> <change>\""); }
        let before = match &o.baseline {
            Some(b) => store::read_json(&store::result_path(&quick_dir, b)),
            None => store::latest_other(&quick_dir, &o.tag, &key),
        };
        let path = o.iterations.clone().unwrap_or_else(|| o.state.join("..").join("ITERATIONS.md"));
        let row = store::iterations_row(&result, before.as_ref(), step, change.trim(), o.model_label.as_deref().unwrap_or(&o.tag));
        if let Err(e) = store::append_iterations(&path, &row) { fail(4, &e); }
        eprintln!("ae-quick: appended to {}", path.display());
    }
    println!("{result}");
    println!("{}", human(&result));
    std::process::exit(if result["pass"] == true { 0 } else { 1 });
}
