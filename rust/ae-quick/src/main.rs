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

const PROMPT_VERSION: &str = "ae-quick-v2";
const USAGE: &str = "usage: ae-quick --url http://HOST:PORT --tag MODEL_TAG [--container ae-run] [--gguf FILE] [--image TAG] \
[--model-file PATH] [--state DIR] [--iterations FILE] [--n-predict N] [--smoke-tokens N] [--min-smoke N] \
[--identity-threshold X] [--deadline SECS] [--allow-host-network] [--no-props-check] [--set-reference] [--force] [--baseline KEY] [--model-label L] [--append-iterations \"<step> <change>\"]";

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
    deadline: u64,
    allow_host_network: bool,
    no_props_check: bool,
}

fn parse_args() -> Result<Opts, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Opts {
        url: String::new(), tag: String::new(), container: "ae-run".into(), gguf: None, image: None, model_file: None,
        state: std::env::var("AE_STATE").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("state")), iterations: None,
        n_predict: 128, smoke_tokens: 128, min_smoke: 6, identity_threshold: 0.9, set_reference: false, force: false,
        baseline: None, model_label: None, append: None, timeout: 900, deadline: 600, allow_host_network: false, no_props_check: false,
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
            "--deadline" => o.deadline = num(val(&mut i, &f)?)?,
            "--allow-host-network" => o.allow_host_network = true,
            "--no-props-check" => o.no_props_check = true,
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
    if o.deadline == 0 { return Err("--deadline must be positive".into()); }
    Ok(o)
}

/// Whole-run deadline: every request gets min(per-request timeout, time left); none left is an error.
struct Budget { start: Instant, total: Duration, per_req: Duration }

impl Budget {
    fn next(&self) -> Result<Duration, String> {
        let left = self.total.checked_sub(self.start.elapsed()).filter(|d| !d.is_zero())
            .ok_or_else(|| format!("overall deadline of {} s exceeded", self.total.as_secs()))?;
        Ok(left.min(self.per_req))
    }
}

fn fail(code: i32, msg: &str) -> ! {
    eprintln!("ae-quick: {msg}");
    std::process::exit(code);
}

fn models_root() -> String { std::env::var("AE_MODELS_ROOT").unwrap_or_else(|_| "/srv/noevia-models".into()) }

/// path:size:mtime of a host file (hashing multi-GB weights would defeat a 1-5 min check).
fn file_ident(path: &std::path::Path, arg: &str) -> (String, bool) {
    match std::fs::metadata(path) {
        Ok(m) => {
            let mt = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            (format!("{}:{}:{mt}", path.display(), m.len()), true)
        }
        Err(_) => (format!("unresolved:{arg}"), false),
    }
}

fn model_ident(o: &Opts, model_arg: &str) -> (String, bool) {
    let path = match &o.model_file {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(models_root()).join(model_arg.strip_prefix("/m/").unwrap_or(model_arg)),
    };
    file_ident(&path, model_arg)
}

/// `--model-draft` / `-md` file in the server args, identified like the main model (None when there is no draft).
fn draft_ident(args: &[String]) -> Option<(String, bool)> {
    let arg = args.iter().enumerate().find_map(|(i, a)| {
        if a == "--model-draft" || a == "-md" { args.get(i + 1).cloned() } else { a.strip_prefix("--model-draft=").map(String::from) }
    })?;
    let path = PathBuf::from(models_root()).join(arg.strip_prefix("/m/").unwrap_or(&arg));
    Some(file_ident(&path, &arg))
}

#[allow(clippy::too_many_arguments)]
fn cache_key(tag: &str, model: &str, draft: &str, image: &str, fingerprint: &str, args: &[String], o: &Opts) -> String {
    let mut set = vec![PROMPT_VERSION.to_string(), prompts::short_prompt(), prompts::long_prompt(), prompts::warmup_prompt()];
    set.extend(prompts::SMOKE.iter().map(|(q, _)| q.to_string()));
    let prompt_set = sha256_hex(set.join("\u{0}").as_bytes());
    let all = [tag, model, draft, image, fingerprint, &args.join("\u{1f}"), &prompt_set, &o.n_predict.to_string(), &o.smoke_tokens.to_string()].join("\n");
    sha256_hex(all.as_bytes())[..16].to_string()
}

fn now_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64) }

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// Neutral greedy sampling, identical on /completion and /v1/chat/completions.
fn neutral(mut body: Value) -> Value {
    let m = body.as_object_mut().expect("object");
    for (k, v) in [("temperature", json!(0.0)), ("top_k", json!(1)), ("top_p", json!(1.0)), ("min_p", json!(0.0)),
                   ("repeat_penalty", json!(1.0)), ("presence_penalty", json!(0.0)), ("frequency_penalty", json!(0.0)),
                   ("seed", json!(42)), ("cache_prompt", json!(false))] {
        m.insert(k.to_string(), v);
    }
    body
}

fn completion(c: &Client, prompt: &str, n_predict: u64, ignore_eos: bool, b: &Budget) -> Result<Value, String> {
    c.post("/completion", &neutral(json!({"prompt": prompt, "n_predict": n_predict, "ignore_eos": ignore_eos, "stream": false})), b.next()?)
}

fn chat(c: &Client, q: &str, max_tokens: u64, b: &Budget) -> Result<String, String> {
    let r = c.post("/v1/chat/completions", &neutral(json!({"messages": [{"role": "user", "content": q}], "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false}})), b.next()?)?;
    Ok(r["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string())
}

/// Probe problems derived from the stored speed numbers (so a cache hit is judged the same way as a fresh run).
fn speed_problems(speed: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let (tg, tg_n, want) = (speed["tg"].as_f64().unwrap_or(0.0), speed["tg_tokens"].as_u64().unwrap_or(0), speed["n_predict"].as_u64().unwrap_or(0));
    if tg <= 0.0 || tg_n != want {
        problems.push(format!("decode probe invalid: {tg_n} of {want} tokens predicted, {tg:.1} t/s"));
    }
    let (pp, pp_n) = (speed["pp"].as_f64().unwrap_or(0.0), speed["pp_tokens"].as_u64().unwrap_or(0));
    if pp <= 0.0 || pp_n < 2000 {
        problems.push(format!("prefill probe invalid: {pp_n} prompt tokens evaluated (expected ~4K), {pp:.1} t/s"));
    }
    problems
}

/// Speed numbers come from the server's own `timings` (`tg_server`): the decode time the server measured, not a
/// client-side wall clock (this tool does not stream), so they are not comparable 1:1 with wall-clock harness numbers.
fn speed_probe(c: &Client, o: &Opts, b: &Budget) -> Result<Value, String> {
    completion(c, &prompts::warmup_prompt(), 16, true, b)?;
    let d = completion(c, &prompts::short_prompt(), o.n_predict, true, b)?;
    let dt = &d["timings"];
    let (tg, tg_n) = (dt["predicted_per_second"].as_f64().unwrap_or(0.0), dt["predicted_n"].as_u64().unwrap_or(0));
    let (dn, da) = (dt["draft_n"].as_u64().unwrap_or(0), dt["draft_n_accepted"].as_u64().unwrap_or(0));
    let p = completion(c, &prompts::long_prompt(), 8, false, b)?;
    let pt = &p["timings"];
    let (pp, pp_n) = (pt["prompt_per_second"].as_f64().unwrap_or(0.0), pt["prompt_n"].as_u64().unwrap_or(0));
    Ok(json!({"tg": tg, "tg_method": "tg_server", "tg_tokens": tg_n, "n_predict": o.n_predict, "pp": pp, "pp_tokens": pp_n,
        "draft_n": dn, "draft_accepted": da, "draft_acceptance": if dn > 0 { json!(da as f64 / dn as f64) } else { Value::Null }}))
}

/// Aborts on the first transport error: a half-answered smoke is never a result.
fn smoke(c: &Client, o: &Opts, b: &Budget) -> Result<Value, String> {
    let mut score = 0;
    let mut answers = Vec::new();
    for (i, (q, _)) in prompts::SMOKE.iter().enumerate() {
        let a = chat(c, q, o.smoke_tokens, b).map_err(|e| format!("smoke prompt {i}: {e}"))?;
        let ok = prompts::check_smoke(i, &a);
        score += u64::from(ok);
        answers.push(json!({"q": i, "ok": ok, "a": prompts::strip_think(&a)}));
    }
    Ok(json!({"score": score, "total": prompts::SMOKE.len(), "answers": answers}))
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
    // Greedy decoding with a lossless draft head must match exactly; similarity is information only.
    let ok = exact == sims.len() && mean >= threshold;
    json!({"status": if ok { "ok" } else { "fail" }, "similarity": mean, "exact": exact, "of": sims.len(),
           "threshold": threshold, "reference_key": r["key"].clone()})
}

fn has_transport_error(smoke: &Value) -> bool {
    answers_of(smoke).iter().any(|a| a.starts_with("<error"))
}

/// identity + problems for stored raw results under the CURRENT options and reference.
fn judge(speed: &Value, smoke: &Value, reference: Option<&Value>, o: &Opts) -> (Value, Vec<String>) {
    let mut problems = speed_problems(speed);
    let id = identity(reference, &answers_of(smoke), o.identity_threshold);
    let score = smoke["score"].as_u64().unwrap_or(0);
    if score < o.min_smoke { problems.push(format!("smoke {score}/{} below {}", prompts::SMOKE.len(), o.min_smoke)); }
    if id["status"] == "fail" {
        problems.push(format!("identity exact {}/{} (similarity {:.2}) vs reference {}", id["exact"], id["of"], id["similarity"].as_f64().unwrap_or(0.0), id["reference_key"].as_str().unwrap_or("?")));
    }
    (id, problems)
}

fn human(r: &Value) -> String {
    let s = &r["speed"];
    let acc = s["draft_acceptance"].as_f64().map_or("no draft stats".to_string(), |a| format!("draft acc {:.0}%", a * 100.0));
    let id = match r["identity"]["status"].as_str() {
        Some("no-reference") => "identity no reference".to_string(),
        Some(st) => format!("identity {st} {:.2}", r["identity"]["similarity"].as_f64().unwrap_or(0.0)),
        None => "identity -".into(),
    };
    format!("ae-quick {}: decode {:.1} t/s {} ({acc}), prefill {:.1} t/s ({} tok), smoke {}/{}, {id} -> {}{} [key {}{}]",
            r["tag"].as_str().unwrap_or("?"), s["tg"].as_f64().unwrap_or(0.0), s["tg_method"].as_str().unwrap_or("tg_server"), s["pp"].as_f64().unwrap_or(0.0), s["pp_tokens"],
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
    let budget = Budget { start: t0, total: Duration::from_secs(o.deadline), per_req: Duration::from_secs(o.timeout) };
    let client = Client::new(&o.url).unwrap_or_else(|e| fail(2, &e));
    let quick_dir = o.state.join("quick");
    let docker = std::env::var("AE_QUICK_DOCKER").unwrap_or_else(|_| "docker".into());

    // Guard: the answering server must be the expected container serving the expected model.
    let gopts = guard::GuardOpts { want_gguf: o.gguf.clone(), want_image: o.image.clone(), allow_host_network: o.allow_host_network,
                                   require_props: !o.no_props_check };
    let insp = guard::docker_inspect(&docker, &o.container).unwrap_or_else(|e| fail(3, &format!("REFUSED: {e}")));
    let probe = Duration::from_secs(10).min(budget.per_req);
    let health = client.get("/health", probe).unwrap_or_else(|e| fail(3, &format!("REFUSED: server not answering: {e}")));
    if health["status"].as_str() != Some("ok") { fail(3, &format!("REFUSED: /health is {health}, not ok")); }
    let props = match client.get("/props", probe) {
        Ok(p) => Some(p),
        Err(e) => { if gopts.require_props { fail(3, &format!("REFUSED: /props failed: {e} (use --no-props-check to accept)")); } None }
    };
    let g = guard::check(&o.container, &insp, &client.host, client.port, props.as_ref(), &gopts)
        .unwrap_or_else(|e| fail(3, &format!("REFUSED: {e}")));

    let (model_id, resolved) = model_ident(&o, &g.model_arg);
    if !resolved { eprintln!("ae-quick: warning: model file for {} not found on the host; the cache key cannot see weight changes (use --model-file)", g.model_arg); }
    let draft = draft_ident(&g.args);
    if let Some((d, false)) = &draft { eprintln!("ae-quick: warning: draft model file ({d}) not found on the host; the cache key cannot see draft changes"); }
    let draft_id = draft.map_or("no-draft".to_string(), |d| d.0);
    let key = cache_key(&o.tag, &model_id, &draft_id, &g.image, &g.fingerprint, &g.args, &o);
    let rpath = store::result_path(&quick_dir, &key);
    let reference = store::read_json(&store::reference_path(&quick_dir, &o.tag));

    // A cache hit keeps only the raw measurements; pass/identity are recomputed with the current options and
    // reference. A stored run that holds transport errors is never trusted.
    let cached = if o.force { None } else { store::read_json(&rpath).filter(|r| !has_transport_error(&r["smoke"])) };
    let result = match cached {
        Some(mut r) => {
            let (id, problems) = judge(&r["speed"], &r["smoke"], reference.as_ref(), &o);
            r["identity"] = id;
            r["pass"] = json!(problems.is_empty());
            r["reasons"] = json!(problems);
            r["cached"] = json!(true);
            r
        }
        None => {
            let speed = speed_probe(&client, &o, &budget).unwrap_or_else(|e| fail(4, &format!("speed probe: {e}")));
            let sm = smoke(&client, &o, &budget).unwrap_or_else(|e| fail(4, &e));
            // The container must still be the same run (a restart mid-probe invalidates the numbers).
            let after = guard::docker_inspect(&docker, &o.container).and_then(|i| guard::check(&o.container, &i, &client.host, client.port, None, &guard::GuardOpts { require_props: false, ..gopts.clone() }));
            match after {
                Ok(a) if a.started_at == g.started_at && a.fingerprint == g.fingerprint => {}
                Ok(_) => fail(3, "REFUSED: the container restarted or changed during the probe; result discarded"),
                Err(e) => fail(3, &format!("REFUSED: {e}; result discarded")),
            }
            let (id, problems) = judge(&speed, &sm, reference.as_ref(), &o);
            let at = now();
            let r = json!({"ver": 2, "key": key, "tag": o.tag, "at_epoch": at, "at_ms": now_ms(), "at": store::iso_minute(at), "container": g.container,
                "image": g.image, "model": g.model_arg, "model_file": model_id, "model_file_resolved": resolved, "draft_file": draft_id,
                "server_args": g.args, "speed": speed, "smoke": sm, "identity": id, "pass": problems.is_empty(), "reasons": problems,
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
            None => store::latest_other(&quick_dir, &o.tag, &key, store::at_ms(&result)),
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
