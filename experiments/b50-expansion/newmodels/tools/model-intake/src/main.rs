//! model-intake: rule-based (no AI) intake for a downloaded GGUF model.
//! Reads the GGUF header, fetches the HF model card + generation_config.json + config.json (or reads them
//! from --card-dir), extracts recommended settings by regex/JSON rules, and writes <name>.intake.md plus a
//! proposed EXTRA fragment. Anything unparsed or conflicting is listed as NEEDS-REVIEW.
//! usage: model-intake --name N --gguf FIRST.gguf (--repo ORG/NAME | --card-dir DIR) [--conf CONF] [--out DIR]
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

struct Gguf {
    kv: Vec<(String, String)>,
}

fn rd<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn rd_str(r: &mut impl Read) -> std::io::Result<String> {
    let n = u64::from_le_bytes(rd(r)?) as usize;
    if n > 1 << 26 {
        return Err(std::io::Error::other("string too long"));
    }
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(String::from_utf8_lossy(&v).into_owned())
}
fn rd_val(r: &mut impl Read, t: u32, keep: bool) -> std::io::Result<String> {
    Ok(match t {
        0 => u8::from_le_bytes(rd(r)?).to_string(),
        1 => i8::from_le_bytes(rd(r)?).to_string(),
        2 => u16::from_le_bytes(rd(r)?).to_string(),
        3 => i16::from_le_bytes(rd(r)?).to_string(),
        4 => u32::from_le_bytes(rd(r)?).to_string(),
        5 => i32::from_le_bytes(rd(r)?).to_string(),
        6 => f32::from_le_bytes(rd(r)?).to_string(),
        7 => (rd::<1>(r)?[0] != 0).to_string(),
        8 => rd_str(r)?,
        10 => u64::from_le_bytes(rd(r)?).to_string(),
        11 => i64::from_le_bytes(rd(r)?).to_string(),
        12 => f64::from_le_bytes(rd(r)?).to_string(),
        9 => {
            let et = u32::from_le_bytes(rd(r)?);
            let n = u64::from_le_bytes(rd(r)?);
            let mut first = vec![];
            for i in 0..n {
                let v = rd_val(r, et, false)?;
                if keep && i < 4 {
                    first.push(v);
                }
            }
            format!("[{} items, first {:?}]", n, first)
        }
        _ => return Err(std::io::Error::other(format!("unknown gguf type {t}"))),
    })
}
fn read_gguf(p: &str) -> std::io::Result<Gguf> {
    let mut r = BufReader::new(File::open(p)?);
    if &rd::<4>(&mut r)? != b"GGUF" {
        return Err(std::io::Error::other("not a GGUF"));
    }
    let _ver = u32::from_le_bytes(rd(&mut r)?);
    let _nt = u64::from_le_bytes(rd(&mut r)?);
    let nkv = u64::from_le_bytes(rd(&mut r)?);
    let mut kv = vec![];
    for _ in 0..nkv {
        let k = rd_str(&mut r)?;
        let t = u32::from_le_bytes(rd(&mut r)?);
        let v = rd_val(&mut r, t, true)?;
        kv.push((k, v));
    }
    Ok(Gguf { kv })
}
impl Gguf {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }
}

struct Cards {
    readme: String,
    genc: Option<Value>,
    cfg: Option<Value>,
    gated: bool,
    notes: Vec<String>,
}

fn fetch_cards(repo: &str) -> Cards {
    let tok = std::env::var("HF_TOKEN").ok(); // only if already set up on the host; never printed
    let mut c = Cards { readme: String::new(), genc: None, cfg: None, gated: false, notes: vec![] };
    for f in ["README.md", "generation_config.json", "config.json"] {
        let url = format!("https://huggingface.co/{repo}/raw/main/{f}");
        let mut req = ureq::get(&url).timeout(std::time::Duration::from_secs(30));
        if let Some(t) = &tok {
            req = req.set("Authorization", &format!("Bearer {t}"));
        }
        match req.call() {
            Ok(r) => {
                let body = r.into_string().unwrap_or_default();
                match f {
                    "README.md" => c.readme = body,
                    "generation_config.json" => c.genc = serde_json::from_str(&body).ok(),
                    _ => c.cfg = serde_json::from_str(&body).ok(),
                }
            }
            Err(ureq::Error::Status(401, _)) | Err(ureq::Error::Status(403, _)) => {
                c.gated = true;
                c.notes.push(format!("{f}: HTTP 401/403 (gated)"));
            }
            Err(ureq::Error::Status(404, _)) => c.notes.push(format!("{f}: not present in repo")),
            Err(e) => c.notes.push(format!("{f}: fetch error {e}")),
        }
    }
    c
}
fn load_cards(d: &str) -> Cards {
    let rd = |f: &str| std::fs::read_to_string(Path::new(d).join(f)).ok();
    Cards {
        readme: rd("README.md").unwrap_or_default(),
        genc: rd("generation_config.json").and_then(|s| serde_json::from_str(&s).ok()),
        cfg: rd("config.json").and_then(|s| serde_json::from_str(&s).ok()),
        gated: false,
        notes: vec![],
    }
}

/// sampling name -> (llama-server flag, regex name alternatives, json key)
const SAMPLING: &[(&str, &str, &str, &str)] = &[
    ("temperature", "--temp", r"temperature", "temperature"),
    ("top_p", "--top-p", r"top[_ -]?p", "top_p"),
    ("top_k", "--top-k", r"top[_ -]?k", "top_k"),
    ("min_p", "--min-p", r"min[_ -]?p", "min_p"),
    ("repeat_penalty", "--repeat-penalty", r"repetition[_ -]?penalty|repeat[_ -]?penalty", "repetition_penalty"),
    ("presence_penalty", "--presence-penalty", r"presence[_ -]?penalty", "presence_penalty"),
];

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}
fn fmt(x: f64) -> String {
    if x.fract() == 0.0 { format!("{}", x as i64) } else { format!("{x}") }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let (Some(name), Some(gp)) = (arg("--name"), arg("--gguf")) else {
        eprintln!("usage: model-intake --name N --gguf FIRST.gguf (--repo ORG/NAME | --card-dir DIR) [--conf CONF] [--out DIR]");
        std::process::exit(2);
    };
    let out = arg("--out").unwrap_or_else(|| ".".into());
    let g = read_gguf(&gp).unwrap_or_else(|e| {
        eprintln!("GGUF read failed: {e}");
        std::process::exit(3)
    });
    let cards = if let Some(d) = arg("--card-dir") {
        load_cards(&d)
    } else if let Some(r) = arg("--repo") {
        fetch_cards(&r)
    } else {
        Cards { readme: String::new(), genc: None, cfg: None, gated: false, notes: vec!["no repo/card-dir given".into()] }
    };

    let mut md = String::new();
    let mut review: Vec<String> = vec![];
    let mut extra: Vec<String> = vec![];
    md += &format!("# intake: {name}\n\nGGUF: `{gp}`\n\n");
    if cards.gated {
        review.push("repo is gated (HTTP 401/403): owner must provide access; no credentials created".into());
    }
    for n in &cards.notes {
        md += &format!("- card note: {n}\n");
    }

    // 1. GGUF header
    let arch = g.get("general.architecture").unwrap_or("?").to_string();
    md += &format!("## GGUF header (arch `{arch}`)\n\n");
    let key_re = Regex::new(r"(?i)(block_count|context_length|expert_count|expert_used_count|loops|nextn|mtp|draft|sliding|rope\.freq_base|general\.(name|size_label|file_type))").unwrap();
    for (k, v) in &g.kv {
        if key_re.is_match(k) {
            md += &format!("- `{k}` = {v}\n");
        }
    }
    let has_tmpl = g.get("tokenizer.chat_template").is_some();
    md += &format!("- chat template in GGUF: {}\n", if has_tmpl { "yes" } else { "NO" });
    if !has_tmpl {
        review.push("GGUF has no tokenizer.chat_template: needs --chat-template / --jinja file".into());
    }
    let mtp: Vec<_> = g.kv.iter().filter(|(k, _)| k.to_lowercase().contains("nextn") || k.to_lowercase().contains("mtp")).collect();
    md += &format!("- MTP/nextn head keys: {}\n", if mtp.is_empty() { "none".into() } else { format!("{} key(s)", mtp.len()) });
    let loop_keys: Vec<_> = g.kv.iter().filter(|(k, _)| k.ends_with("num_loops") || k.ends_with(".loops")).collect();

    // 2. sampling: generation_config.json is the base, README values are cross-checked
    md += "\n## Sampling\n\n| setting | value | source | confidence |\n|---|---|---|---|\n";
    let mut chosen: BTreeMap<&str, (f64, String)> = BTreeMap::new();
    for (n, flag, re, jk) in SAMPLING {
        let gv = cards.genc.as_ref().and_then(|v| v.get(*jk)).and_then(num);
        let rx = Regex::new(&format!(r"(?im)(?:^|[\s`*|(])-{{0,2}}(?:{re})\b[`*\s]*(?:=|:|of|to|at|is)?[`*\s]*([0-9]*\.?[0-9]+)")).unwrap();
        let mut rv: Vec<f64> = vec![];
        for m in rx.captures_iter(&cards.readme) {
            if let Ok(x) = m[1].parse::<f64>() {
                if !rv.contains(&x) {
                    rv.push(x);
                }
            }
        }
        // a plain "1" or "0" match straight after prose is noisy; keep only plausible values
        rv.retain(|x| *x >= 0.0 && *x <= 200.0);
        match (gv, rv.as_slice()) {
            (Some(v), r) if r.is_empty() || (r.len() == 1 && (r[0] - v).abs() < 1e-9) => {
                md += &format!("| {n} | {} | generation_config.json{} | high |\n", fmt(v), if r.is_empty() { "" } else { " + README agree" });
                chosen.insert(n, (v, flag.to_string()));
            }
            (Some(v), r) => {
                md += &format!("| {n} | {} | generation_config.json (README says {:?}) | NEEDS-REVIEW |\n", fmt(v), r);
                review.push(format!("{n}: generation_config={} but README mentions {:?} (thinking vs non-thinking modes?)", fmt(v), r));
                chosen.insert(n, (v, flag.to_string()));
            }
            (None, [v]) => {
                md += &format!("| {n} | {} | README only | medium |\n", fmt(*v));
                chosen.insert(n, (*v, flag.to_string()));
            }
            (None, []) => {}
            (None, r) => {
                md += &format!("| {n} | {} | README, first of {:?} | NEEDS-REVIEW |\n", fmt(r[0]), r);
                review.push(format!("{n}: README lists several values {:?} (modes?); took the first ({}), no generation_config value", r, fmt(r[0])));
                chosen.insert(n, (r[0], flag.to_string()));
            }
        }
    }
    for (_, (v, flag)) in &chosen {
        extra.push(format!("{flag} {}", fmt(*v)));
    }

    // 3. special knobs
    md += "\n## Special knobs\n\n";
    // README launch commands: --override-kv "a=int:2,b=str:x" (comma list) and a few mode flags
    let okv = Regex::new(r#"--override-kv[ =]+(?:"([^"]+)"|'([^']+)'|([^\s\\"']+))"#).unwrap();
    let mut kvs: Vec<String> = vec![];
    for c in okv.captures_iter(&cards.readme) {
        let v = c.get(1).or(c.get(2)).or(c.get(3)).unwrap().as_str();
        for p in v.split(',') {
            if !kvs.iter().any(|x| x.split('=').next() == p.split('=').next()) {
                kvs.push(p.to_string());
            }
        }
    }
    for p in &kvs {
        md += &format!("- README launch command sets `--override-kv {p}` (high)\n");
        let k = p.split('=').next().unwrap_or("");
        if let Some((_, d)) = g.kv.iter().find(|(gk, _)| gk == k) {
            md += &format!("  - GGUF default for `{k}`: {d}\n");
        }
        extra.push(format!("--override-kv {p}"));
    }
    let loops_re = Regex::new(r"(?i)(\d+)\s*(?:loops?|iterations?)|loops?\s*(?:=|:|of|to)?\s*(\d+)").unwrap();
    for (k, v) in &loop_keys {
        let rec: Vec<String> = loops_re.captures_iter(&cards.readme).filter_map(|c| c.get(1).or(c.get(2)).map(|m| m.as_str().to_string())).collect();
        md += &format!("- `{k}` default {v}; README loop mentions: {:?}\n", rec);
        let uniq: std::collections::BTreeSet<_> = rec.iter().collect();
        // pick the smallest README-mentioned count that differs from the default and appears near "recommend"
        let near = Regex::new(r"(?i)recommend[^\n]{0,120}?(\d+)\s*loops?|(\d+)\s*loops?[^\n]{0,80}?recommend|instead of[^\n]{0,40}?loops").unwrap();
        if let Some(c) = near.captures(&cards.readme) {
            if let Some(n) = c.get(1).or(c.get(2)) {
                extra.push(format!("--override-kv {k}=int:{}", n.as_str()));
                md += &format!("  - README recommends {} loops -> `--override-kv {k}=int:{}` (high)\n", n.as_str(), n.as_str());
            } else {
                review.push(format!("{k}: README has a loop recommendation but no number could be parsed"));
            }
        } else if uniq.len() > 1 && !kvs.iter().any(|p| p.starts_with(&format!("{k}="))) {
            review.push(format!("{k}: default {v}; README mentions loop counts {:?}, none flagged as recommended", uniq));
        }
    }
    let think = Regex::new(r"(?i)[^\n]*(enable_thinking|/no_think|/think\b|reasoning[_ ]effort|thinking mode|reasoning mode|preserve_thinking)[^\n]*").unwrap();
    let mut seen = 0;
    for m in think.find_iter(&cards.readme) {
        if seen < 3 {
            md += &format!("- thinking/reasoning mention: `{}`\n", m.as_str().trim().chars().take(160).collect::<String>());
        }
        seen += 1;
    }
    if seen > 0 {
        review.push(format!("thinking/reasoning controls mentioned {seen}x in the README: decide chat-template kwargs by hand"));
    }
    let fork = Regex::new(r"(?i)[^\n]*(fork|pull request|pull/\d+|PR\s*#\d+|custom llama\.cpp|not (?:yet )?supported (?:in|by) llama\.cpp|build llama\.cpp from)[^\n]*").unwrap();
    for m in fork.find_iter(&cards.readme).take(3) {
        md += &format!("- fork/PR note: `{}`\n", m.as_str().trim().chars().take(160).collect::<String>());
        review.push("README mentions a llama.cpp fork/PR/build requirement: check the image".into());
    }

    // 4. context length
    if let Some(cfg) = &cards.cfg {
        let ml = cfg.get("max_position_embeddings").or_else(|| cfg.pointer("/text_config/max_position_embeddings")).and_then(Value::as_u64);
        let gc = g.kv.iter().find(|(k, _)| k.ends_with(".context_length")).map(|(_, v)| v.clone());
        md += &format!("\n## Context\n\n- config.json max_position_embeddings: {:?}; GGUF context_length: {:?}\n", ml, gc);
        if let (Some(m), Some(c)) = (ml, gc.as_ref().and_then(|s| s.parse::<u64>().ok())) {
            if m != c {
                review.push(format!("context: config.json {m} vs GGUF {c}"));
            }
        }
    }

    // 5. existing conf comparison
    if let Some(cp) = arg("--conf") {
        md += "\n## Existing conf comparison\n\n";
        let conf = std::fs::read_to_string(&cp).unwrap_or_default();
        let mut ok = true;
        for e in &extra {
            let okv_key = e.strip_prefix("--override-kv ").map(|r| r.split('=').next().unwrap_or("").to_string());
            let flag = okv_key.as_deref().unwrap_or_else(|| e.split_whitespace().next().unwrap_or(""));
            let same = match &okv_key { Some(_) => conf.contains(e.strip_prefix("--override-kv ").unwrap()), None => conf.contains(e.as_str()) };
            if !same {
                ok = false;
                let has_flag = conf.contains(flag);
                md += &format!("- {} `{e}` ({})\n", if has_flag { "DIFF" } else { "MISSING" }, if has_flag { "flag present with another value" } else { "not in conf" });
            }
        }
        if ok {
            md += "- conf already contains every recommended flag\n";
        }
    }

    extra.dedup();
    let mut seen_k: Vec<String> = vec![];
    extra.retain(|e| match e.strip_prefix("--override-kv ").map(|r| r.split('=').next().unwrap_or("").to_string()) {
        Some(k) => { if seen_k.contains(&k) { false } else { seen_k.push(k); true } }
        None => true,
    });
    md += &format!("\n## Proposed EXTRA fragment\n\n```\n{}\n```\n", extra.join(" "));
    md += "\n## NEEDS-REVIEW\n\n";
    if review.is_empty() {
        md += "none\n";
    }
    for r in &review {
        md += &format!("- NEEDS-REVIEW: {r}\n");
    }
    let path = Path::new(&out).join(format!("{name}.intake.md"));
    std::fs::write(&path, &md).expect("write intake.md");
    println!("wrote {} ({} flags, {} needs-review)", path.display(), extra.len(), review.len());
}
