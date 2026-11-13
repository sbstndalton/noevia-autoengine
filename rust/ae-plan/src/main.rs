//! ae-plan: the autoengine planner CLI (Rust port of `ae plan` / `ae profile`).
//!
//!   ae-plan plan GGUF [--ctx N] [--no-reference] [--save] [--root DIR] [--hw FILE] [--out FILE]
//!                     [--rules FILE] [--reference CONFIG.json] [--budget N] [--images a,b]
//!   ae-plan predict GGUF --config CONFIG.json [--rules FILE] [--hw FILE]     (the `predicted` block of one config)
//!   ae-plan profile GGUF [--root DIR]
//!   ae-plan probe [--root DIR]
//!   ae-plan gguf PATH | config-id CONFIG.json   (JSON views used by tests/test_rust_plan.py)
//!
//! `plan` prints the full plan JSON (name, candidates, every variant) on stdout; `--save` also writes the same
//! document `ae plan --save` writes to state/plans/<model-key>.json (without `variants`, plus `variants_ranked`);
//! `--out FILE` writes that saved document to FILE instead. GGUF paths are relative to /srv/noevia-models
//! (absolute paths under it are accepted). `--hw FILE` reads a Hardware document instead of probing the host.
use ae_plan::model::load_profile;
use ae_plan::planner::{base_config, models_root, plan, predict, PlanArgs};
use ae_plan::probe::{probe, Hardware};
use ae_plan::pyutil::{get, py_eq};
use ae_plan::rules::Rules;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// ae.cli.rel: an absolute path under the models root becomes root-relative; anything else (relative paths, other trees,
/// and siblings that merely share the prefix such as `/srv/noevia-models2/x.gguf`) is returned unchanged.
fn rel(g: &str) -> String {
    rel_to(g, &models_root())
}

fn rel_to(g: &str, root: &str) -> String {
    if !Path::new(g).is_absolute() {
        return g.to_string();
    }
    let root = root.trim_end_matches('/');
    match g.strip_prefix(&format!("{}/", root)) {
        Some(r) => r.trim_start_matches('/').to_string(),
        None if g.trim_end_matches('/') == root => ".".to_string(),
        None => g.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::rel_to;

    #[test]
    fn rel_requires_a_path_boundary() {
        let root = "/srv/noevia-models";
        assert_eq!(rel_to("/srv/noevia-models/models/a/x.gguf", root), "models/a/x.gguf");
        assert_eq!(rel_to("/srv/noevia-models2/x.gguf", root), "/srv/noevia-models2/x.gguf");
        assert_eq!(rel_to("models/a/x.gguf", root), "models/a/x.gguf");
        assert_eq!(rel_to("/other/x.gguf", root), "/other/x.gguf");
        assert_eq!(rel_to("/srv/noevia-models/x.gguf", "/srv/noevia-models/"), "x.gguf");
    }
}

/// store.model_key
fn model_key(gguf_rel: &str) -> String {
    let base = Path::new(gguf_rel).file_name().unwrap().to_string_lossy().into_owned();
    let re = regex::Regex::new(r"-0000\d-of-0000\d").unwrap();
    let base = re.replace_all(&base, "").into_owned();
    let base = base.strip_suffix(".gguf").unwrap_or(&base).to_string();
    let h = Sha256::digest(gguf_rel.as_bytes());
    let hex: String = h.iter().map(|b| format!("{:02x}", b)).collect();
    let clean = regex::Regex::new(r"[^A-Za-z0-9_.-]").unwrap().replace_all(&base, "_").into_owned();
    format!("{}-{}", clean, &hex[..6])
}

fn find_root(arg: Option<String>) -> PathBuf {
    if let Some(r) = arg.or_else(|| std::env::var("AE_ROOT").ok()) {
        return PathBuf::from(r);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.parent().map(|p| p.to_path_buf());
        while let Some(d) = p {
            if d.join("rules.json").exists() {
                return d;
            }
            p = d.parent().map(|p| p.to_path_buf());
        }
    }
    std::env::current_dir().unwrap()
}

fn reference_for(rules: &Rules, m: &ae_plan::model::ModelProfile, g: &str) -> Option<Value> {
    let ht = rules.data.get("hand_tuned")?.get(g)?;
    let cfgv = ht.get("cfg")?;
    let ctx = cfgv.get("ctx").and_then(|c| c.as_i64()).unwrap_or_else(|| rules.fact_i("ctx_default", 32768));
    let mut r = base_config(m, g, ctx, rules);
    for (k, v) in cfgv.as_object()? {
        r.as_object_mut().unwrap().insert(k.clone(), v.clone());
    }
    r.as_object_mut().unwrap().insert("label".into(), json!("hand-tuned"));
    Some(r)
}

fn saved_doc(p: &Value) -> Value {
    let mut doc = serde_json::Map::new();
    for (k, v) in p.as_object().unwrap() {
        if k != "variants" {
            doc.insert(k.clone(), v.clone());
        }
    }
    let ranked: Vec<Value> = p["variants"].as_array().unwrap().iter().map(|v| json!({"label": v["label"], "predicted": v["predicted"]})).collect();
    doc.insert("variants_ranked".into(), Value::Array(ranked));
    Value::Object(doc)
}

/// json.dump(indent=1)
fn dump_indent1(v: &Value) -> String {
    let s = serde_json::to_string_pretty(v).unwrap();
    // serde pretty uses 2 spaces; Python indent=1 uses one
    s.lines().map(|l| { let n = l.len() - l.trim_start().len(); format!("{}{}", " ".repeat(n / 2), l.trim_start()) }).collect::<Vec<_>>().join("\n")
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ae-plan: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().ok_or("usage: ae-plan plan|profile|probe ...")?.clone();
    let (mut gguf, mut ctx, mut use_ref, mut save, mut root, mut hw_file, mut out) = (None, None, true, false, None, None, None);
    let (mut rules_file, mut ref_file, mut budget, mut images, mut config_file): (Option<String>, Option<String>, usize, Option<Vec<String>>, Option<String>) = (None, None, 3, None, None);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ctx" => { i += 1; ctx = Some(args.get(i).ok_or("--ctx N")?.parse::<i64>().map_err(|e| e.to_string())?); }
            "--no-reference" => use_ref = false,
            "--save" => save = true,
            "--root" => { i += 1; root = args.get(i).cloned(); }
            "--hw" => { i += 1; hw_file = args.get(i).cloned(); }
            "--out" => { i += 1; out = args.get(i).cloned(); }
            "--rules" => { i += 1; rules_file = args.get(i).cloned(); }
            "--reference" => { i += 1; ref_file = args.get(i).cloned(); }
            "--config" => { i += 1; config_file = args.get(i).cloned(); }
            "--budget" => { i += 1; budget = args.get(i).ok_or("--budget N")?.parse().map_err(|_| "--budget N".to_string())?; }
            "--images" => { i += 1; images = args.get(i).map(|s| s.split(',').map(|x| x.to_string()).collect()); }
            a if !a.starts_with("--") && gguf.is_none() => gguf = Some(a.to_string()),
            a => return Err(format!("unknown argument {}", a)),
        }
        i += 1;
    }
    let root = find_root(root);
    let state = root.join("state");
    let hardware = |hw_file: &Option<String>| -> Result<Hardware, String> {
        match hw_file {
            Some(f) => Hardware::from_json(&serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?),
            None => Ok(probe(Some(&state))),
        }
    };
    match cmd.as_str() {
        "probe" => {
            println!("{}", serde_json::to_string_pretty(&hardware(&hw_file)?.to_json()).unwrap());
        }
        "profile" => {
            let g = rel(&gguf.ok_or("profile GGUF")?);
            let m = load_profile(&format!("{}/{}", models_root(), g), None)?;
            println!("{}", serde_json::to_string(&m.to_json()).unwrap());
        }
        "predict" => {
            let g = rel(&gguf.ok_or("predict GGUF --config FILE")?);
            let rules = Rules::load(&rules_file.clone().unwrap_or_else(|| root.join("rules.json").to_string_lossy().into_owned()))?;
            let hw = hardware(&hw_file)?;
            let m = load_profile(&format!("{}/{}", models_root(), g), None)?;
            let f = config_file.ok_or("predict needs --config FILE")?;
            let cfg: Value = serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string(&predict(&m, &hw, &cfg, &rules).value).unwrap());
        }
        "gguf" => {
            let g = rel(&gguf.ok_or("gguf PATH")?);
            let path = if Path::new(&g).is_absolute() { g } else { format!("{}/{}", models_root(), g) };
            println!("{}", serde_json::to_string(&ae_plan::gguf::read_gguf(&path)?.to_json()).unwrap());
        }
        "config-id" => {
            // reads a config JSON document from the file named by the first positional argument
            let f = gguf.ok_or("config-id FILE")?;
            let v: Value = serde_json::from_str(&std::fs::read_to_string(f).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            println!("{}", ae_plan::planner::config_id(&v));
        }
        "plan" => {
            let g = rel(&gguf.ok_or("plan GGUF")?);
            let rules = Rules::load(&rules_file.clone().unwrap_or_else(|| root.join("rules.json").to_string_lossy().into_owned()))?;
            let hw = hardware(&hw_file)?;
            let m = load_profile(&format!("{}/{}", models_root(), g), None)?;
            let reference = match &ref_file {
                Some(f) => Some(serde_json::from_str::<Value>(&std::fs::read_to_string(f).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?),
                None if use_ref => reference_for(&rules, &m, &g),
                None => None,
            };
            let plan_ctx = ctx.or_else(|| reference.as_ref().and_then(|r| get(r, "ctx").as_i64()));
            let mut p = plan(&m, &hw, &g, &rules, &PlanArgs { ctx: plan_ctx, reference, available_images: images.as_deref(), budget });
            p.as_object_mut().unwrap().insert("name".into(), json!(m.name));
            if save || out.is_some() {
                let path = match &out {
                    Some(o) => PathBuf::from(o),
                    None => { let d = state.join("plans"); std::fs::create_dir_all(&d).map_err(|e| e.to_string())?; d.join(format!("{}.json", model_key(&g))) }
                };
                std::fs::write(&path, dump_indent1(&saved_doc(&p))).map_err(|e| e.to_string())?;
                eprintln!("saved {}", path.display());
            }
            println!("{}", serde_json::to_string(&p).unwrap());
        }
        c => return Err(format!("unknown command {}", c)),
    }
    let _ = py_eq;
    Ok(())
}
