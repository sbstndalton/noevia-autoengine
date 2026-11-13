//! Result cache / reference files under `<state>/quick/` and the ITERATIONS.md row writer.
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' }).collect()
}

pub fn result_path(dir: &Path, key: &str) -> PathBuf { dir.join(format!("{key}.json")) }
pub fn reference_path(dir: &Path, tag: &str) -> PathBuf { dir.join(format!("ref-{}.json", safe(tag))) }

pub fn read_json(p: &Path) -> Option<Value> { serde_json::from_str(&fs::read_to_string(p).ok()?).ok() }

pub fn write_json(p: &Path, v: &Value) -> Result<(), String> {
    if let Some(d) = p.parent() { fs::create_dir_all(d).map_err(|e| format!("mkdir {}: {e}", d.display()))?; }
    let tmp = p.with_extension("json.tmp");
    fs::write(&tmp, format!("{v}\n")).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, p).map_err(|e| format!("rename to {}: {e}", p.display()))
}

/// Sort key of a result: milliseconds when recorded (`at_ms`), else seconds*1000 (older files).
pub fn at_ms(v: &Value) -> u64 { v["at_ms"].as_u64().unwrap_or_else(|| v["at_epoch"].as_u64().unwrap_or(0) * 1000) }

/// Most recent result for the same tag that is strictly earlier than `current_ms` and has a valid probe (tg > 0),
/// excluding `key` (the default "before" column).
pub fn latest_other(dir: &Path, tag: &str, key: &str, current_ms: u64) -> Option<Value> {
    let mut best: Option<Value> = None;
    for e in fs::read_dir(dir).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.ends_with(".json") || name.starts_with("ref-") || name == format!("{key}.json") { continue; }
        let Some(v) = read_json(&e.path()) else { continue };
        if v["tag"].as_str() != Some(tag) || v["key"].is_null() || v["key"].as_str() == Some(key) { continue; }
        if at_ms(&v) >= current_ms || v["speed"]["tg"].as_f64().is_none_or(|t| t <= 0.0) { continue; }
        if best.as_ref().is_none_or(|b| at_ms(&v) > at_ms(b)) { best = Some(v); }
    }
    best
}

pub fn iso_minute(epoch: u64) -> String {
    let (days, rem) = ((epoch / 86400) as i64, epoch % 86400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}Z", rem / 3600, rem % 3600 / 60)
}

fn num(v: &Value) -> String {
    v.as_f64().map_or("-".to_string(), |x| format!("{x:.1}"))
}

const HEADER: &str = "# Engine iterations (one line per step: change, before -> after, keep/revert)\n\n\
| when | step | change | model | tg before -> after | pp before -> after | RAM peak GB | VRAM GiB | quality | verdict |\n\
|---|---|---|---|---|---|---|---|---|---|\n";

/// User text inside a markdown table cell: `|` escaped, newlines flattened.
pub fn cell(s: &str) -> String {
    s.replace('\\', "\\\\").replace('|', "\\|").replace("\r\n", " ").replace(['\n', '\r'], " ")
}

/// Same columns as ae/iterate.py `append_iterations`; RAM/VRAM are not measured by a quick check.
pub fn iterations_row(res: &Value, before: Option<&Value>, step: &str, change: &str, model_label: &str) -> String {
    let b = |k: &str| before.map_or(Value::Null, |x| x["speed"][k].clone());
    let q = match res["identity"]["status"].as_str() {
        Some("ok") => format!("identity ok {:.2}", res["identity"]["similarity"].as_f64().unwrap_or(0.0)),
        Some("fail") => format!("identity FAIL {:.2}", res["identity"]["similarity"].as_f64().unwrap_or(0.0)),
        _ => "identity -".to_string(),
    };
    let verdict = if res["pass"].as_bool() == Some(true) { "quick pass".to_string() }
        else { format!("quick FAIL ({})", cell(&res["reasons"].as_array().map(|r| r.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("; ")).unwrap_or_default())) };
    let method = res["speed"]["tg_method"].as_str().unwrap_or("tg_server");
    let (step, change, model_label) = (cell(step), cell(change), cell(model_label));
    format!("| {} | {step} | {change} (ae-quick, {method}) | {model_label} | {} -> {} | {} -> {} | - | - | {q} smoke {}/{} | {verdict} |\n",
            iso_minute(res["at_epoch"].as_u64().unwrap_or(0)), num(&b("tg")), num(&res["speed"]["tg"]),
            num(&b("pp")), num(&res["speed"]["pp"]), res["smoke"]["score"], res["smoke"]["total"])
}

pub fn append_iterations(path: &Path, row: &str) -> Result<(), String> {
    use std::io::Write;
    let fresh = !path.exists();
    let mut f = fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if fresh { f.write_all(HEADER.as_bytes()).map_err(|e| e.to_string())?; }
    f.write_all(row.as_bytes()).map_err(|e| e.to_string())
}

pub fn reference_doc(tag: &str, key: &str, at_epoch: u64, answers: &[String]) -> Value {
    json!({"tag": tag, "key": key, "at_epoch": at_epoch, "answers": answers})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_other_is_strictly_earlier_and_valid() {
        let d = std::env::temp_dir().join(format!("ae-quick-store-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let w = |k: &str, ms: u64, tg: f64| write_json(&result_path(&d, k), &json!({"key": k, "tag": "t", "at_ms": ms, "speed": {"tg": tg}})).unwrap();
        w("old", 1000, 5.0);
        w("bad", 2000, 0.0);      // invalid probe
        w("later", 4000, 9.0);    // newer than the current run
        w("same", 3000, 7.0);     // same instant: not strictly earlier
        w("cur", 3000, 8.0);
        let b = latest_other(&d, "t", "cur", 3000).unwrap();
        assert_eq!(b["key"], "old");
        assert!(latest_other(&d, "t", "cur", 1000).is_none());
        assert!(latest_other(&d, "other-tag", "cur", 9000).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn iso_dates() {
        assert_eq!(iso_minute(0), "1970-01-01T00:00Z");
        assert_eq!(iso_minute(1_794_545_818), "2026-11-13T04:56Z");
        assert_eq!(iso_minute(951_782_400 + 3661), "2000-02-29T01:01Z");
    }

    #[test]
    fn row_matches_existing_columns() {
        let res = json!({"at_epoch": 1_794_545_818u64, "pass": true, "reasons": [],
            "speed": {"tg": 8.31, "pp": 61.8}, "smoke": {"score": 7, "total": 8}, "identity": {"status": "ok", "similarity": 0.98}});
        let before = json!({"speed": {"tg": 7.5, "pp": 42.9}});
        let row = iterations_row(&res, Some(&before), "014b-n3", "MTP head n=3", "Flash-Next");
        assert_eq!(row, "| 2026-11-13T04:56Z | 014b-n3 | MTP head n=3 (ae-quick, tg_server) | Flash-Next | 7.5 -> 8.3 | 42.9 -> 61.8 | - | - | identity ok 0.98 smoke 7/8 | quick pass |\n");
        assert_eq!(row.matches('|').count(), 11);   // 10 columns, same as the header
        let bad = json!({"at_epoch": 0, "pass": false, "reasons": ["smoke 0/8 < 6", "identity 0.10 < 0.90"],
            "speed": {"tg": 193.7, "pp": 1.0}, "smoke": {"score": 0, "total": 8}, "identity": {"status": "fail", "similarity": 0.1}});
        assert!(iterations_row(&bad, None, "s", "c", "m").contains("- -> 193.7"));
        // user text cannot break the table
        let evil = iterations_row(&res, None, "s|1", "a | b\nc\r\nd", "m|x");
        assert_eq!(evil.matches('\n').count(), 1);
        assert_eq!(evil.matches("\\|").count(), 3);
        assert_eq!(evil.matches('|').count() - evil.matches("\\|").count(), 11);
        assert!(evil.contains("a \\| b c d (ae-quick, tg_server)"), "{evil}");
        assert!(iterations_row(&bad, None, "s", "c", "m").ends_with("| quick FAIL (smoke 0/8 < 6; identity 0.10 < 0.90) |\n"));
    }
}
