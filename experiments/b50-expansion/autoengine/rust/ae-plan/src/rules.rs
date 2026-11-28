//! Measured rules: static facts + an observation log from which the planner's priors are derived. Port of ae/rules.py
//! (the read side: facts, images, engines, derived efficiencies and lever gains; the rules file is never written here).
use crate::pyutil::{as_f64, get, median, py_eq, truthy};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub fn default_eff(metric: &str) -> f64 {
    if metric == "tg" { 0.6 } else { 0.25 }
}

pub fn model_class(is_moe: bool, n_gpus: usize, tiered: bool) -> &'static str {
    if tiered {
        return if is_moe { "moe-tiered" } else { "dense-tiered" };
    }
    if is_moe {
        return "moe-vram";
    }
    if n_gpus == 1 { "dense-1gpu" } else { "dense-2gpu" }
}

pub struct Rules {
    pub data: Value,
}

fn s_eq(o: &Value, k: &str, want: &str) -> bool {
    o.get(k).and_then(|v| v.as_str()) == Some(want)
}

impl Rules {
    pub fn load(path: &str) -> Result<Rules, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
        Ok(Rules { data: serde_json::from_str(&s).map_err(|e| format!("{}: {}", path, e))? })
    }

    /// `facts.get(key, default)`, unwrapping `{"value": ..}` entries.
    pub fn fact(&self, key: &str, default: Value) -> Value {
        match self.data.get("facts").and_then(|f| f.get(key)) {
            None => default,
            Some(Value::Object(o)) if o.contains_key("value") => o["value"].clone(),
            Some(v) => v.clone(),
        }
    }
    pub fn fact_f(&self, key: &str, default: f64) -> f64 {
        as_f64(&self.fact(key, crate::pyutil::num(default))).unwrap_or(default)
    }
    pub fn fact_i(&self, key: &str, default: i64) -> i64 {
        crate::pyutil::as_int(&self.fact(key, Value::from(default))).unwrap_or(default)
    }
    pub fn fact_b(&self, key: &str, default: bool) -> bool {
        truthy(&self.fact(key, Value::Bool(default)))
    }
    pub fn fact_s(&self, key: &str, default: &str) -> String {
        crate::pyutil::py_str(&self.fact(key, Value::String(default.into())))
    }

    pub fn images(&self) -> Map<String, Value> {
        self.data.get("images").and_then(|v| v.as_object()).cloned().unwrap_or_default()
    }
    pub fn engines(&self) -> Map<String, Value> {
        self.data.get("engines").and_then(|v| v.as_object()).cloned().unwrap_or_default()
    }
    fn observations(&self) -> &[Value] {
        self.data.get("observations").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }
    fn levers(&self) -> &[Value] {
        self.data.get("levers").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }
    /// [{model, image, ctx, config, ok, src, ..}]: configs measured to load at a ctx (planner measured_fit_row).
    pub fn measured_fit(&self) -> &[Value] {
        self.data.get("measured_fit").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }
    pub fn buffers(&self) -> &[Value] {
        self.data.get("buffers").and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn effs(&self, metric: &str, m: &[(&str, Option<&str>)]) -> Vec<f64> {
        let mut out = Vec::new();
        for o in self.observations() {
            if truthy(get(o, "spec")) {
                continue;
            }
            if m.iter().all(|(k, v)| v.map_or(true, |v| s_eq(o, k, v))) {
                let c = as_f64(get(get(o, "ceiling"), metric)).filter(|x| *x != 0.0);
                let v = as_f64(get(get(o, "measured"), metric)).filter(|x| *x != 0.0);
                if let (Some(c), Some(v)) = (c, v) {
                    let oh = if metric == "tg" { as_f64(get(o, "overhead_ms")).unwrap_or(0.0) } else { 0.0 };
                    let t_meas = 1e3 / v - oh;
                    out.push(if t_meas > 0.0 { (1e3 / c) / t_meas } else { v / c });
                }
            }
        }
        out
    }

    /// Median measured/ceiling for the closest observed group. Returns (eff, basis).
    pub fn efficiency(&self, metric: &str, cls: &str, engine: &str, image: &str, split: &str, model: Option<&str>) -> (f64, String) {
        if let Some(model) = model.filter(|m| !m.is_empty()) {
            let mut e = self.effs(metric, &[("geom", Some(model)), ("cls", Some(cls)), ("engine", Some(engine)), ("image", Some(image)), ("split", Some(split))]);
            if !e.is_empty() {
                return (median(&mut e), "same model".into());
            }
            let mut e = self.effs(metric, &[("geom", Some(model)), ("cls", Some(cls)), ("engine", Some(engine)), ("split", Some(split))]);
            if !e.is_empty() {
                let f = self.image_factor(metric, image, engine) / self.image_factor(metric, &self.obs_image(model, cls, split), engine);
                return (median(&mut e) * f, format!("same model x image {:.2}", f));
            }
        }
        let groups: [(Option<&str>, Option<&str>, &str); 4] = [
            (Some(image), Some(split), "exact"),
            (Some(image), None, "class+image"),
            (None, Some(split), "class+split"),
            (None, None, "class"),
        ];
        for (img, spl, label) in groups {
            let mut e = self.effs(metric, &[("cls", Some(cls)), ("engine", Some(engine)), ("image", img), ("split", spl)]);
            if !e.is_empty() {
                let mut f = 1.0;
                if (label == "class+split" || label == "class") && !image.is_empty() {
                    f = self.image_factor(metric, image, engine);
                }
                let basis = if f != 1.0 { format!("{} x image {:.2}", label, f) } else { label.to_string() };
                return (median(&mut e) * f, basis);
            }
        }
        let mut e = self.effs(metric, &[("engine", Some(engine))]);
        if !e.is_empty() {
            return (median(&mut e), "engine".into());
        }
        (default_eff(metric), "default".into())
    }

    fn obs_image(&self, model: &str, cls: &str, split: &str) -> String {
        for o in self.observations() {
            if s_eq(o, "geom", model) && s_eq(o, "cls", cls) && s_eq(o, "split", split) && !truthy(get(o, "spec")) {
                return crate::pyutil::py_str(get(o, "image"));
            }
        }
        self.fact_s("baseline_image", "prod")
    }

    /// How much faster image X is than the baseline image, from models measured on both.
    pub fn image_factor(&self, metric: &str, image: &str, engine: &str) -> f64 {
        let base = self.fact_s("baseline_image", "prod");
        if image == base {
            return 1.0;
        }
        let mut by: BTreeMap<(String, String, String), BTreeMap<String, Vec<f64>>> = BTreeMap::new();
        for o in self.observations() {
            if !s_eq(o, "engine", engine) || truthy(get(o, "spec")) {
                continue;
            }
            if let Some(v) = as_f64(get(get(o, "measured"), metric)).filter(|x| *x != 0.0) {
                let key = (crate::pyutil::py_str(get(o, "model")), crate::pyutil::py_str(get(o, "split")), crate::pyutil::py_str(get(o, "cls")));
                by.entry(key).or_default().entry(crate::pyutil::py_str(get(o, "image"))).or_default().push(v);
            }
        }
        let mut ratios = Vec::new();
        for imgs in by.values_mut() {
            if imgs.contains_key(image) && imgs.contains_key(&base) {
                let a = median(&mut imgs.get_mut(image).unwrap().clone());
                let b = median(&mut imgs.get_mut(&base).unwrap().clone());
                ratios.push(a / b);
            }
        }
        if ratios.is_empty() { 1.0 } else { median(&mut ratios) }
    }

    /// Median with/without ratio for a lever (e.g. "spec:draft-mtp") in a class; (1.0, 0) if unknown.
    pub fn lever_gain(&self, lever: &str, cls: &str, engine: &str, metric: &str) -> (f64, i64) {
        let key = format!("ratio_{}", metric);
        let val = |l: &Value| as_f64(get(l, &key)).filter(|x| *x != 0.0);
        let mut vals: Vec<f64> = self
            .levers()
            .iter()
            .filter(|l| s_eq(l, "lever", lever) && s_eq(l, "cls", cls) && s_eq(l, "engine", engine))
            .filter_map(val)
            .collect();
        if vals.is_empty() {
            let tiered = cls.ends_with("tiered");
            vals = self
                .levers()
                .iter()
                .filter(|l| {
                    let lc = l.get("cls").and_then(|v| v.as_str()).unwrap_or("");
                    s_eq(l, "lever", lever)
                        && s_eq(l, "engine", engine)
                        && lc.split('-').next() == cls.split('-').next()
                        && lc.ends_with("tiered") == tiered
                })
                .filter_map(val)
                .collect();
        }
        if vals.is_empty() { (1.0, 0) } else { let n = vals.len() as i64; (median(&mut vals), n) }
    }

    /// Median ratio of a lever measured on this model geometry only (no borrowing); (1.0, 0) if unknown.
    pub fn geom_lever_gain(&self, lever: &str, cls: &str, engine: &str, metric: &str, geom: &str) -> (f64, i64) {
        let key = format!("ratio_{}", metric);
        let mut vals: Vec<f64> = self
            .levers()
            .iter()
            .filter(|l| s_eq(l, "lever", lever) && s_eq(l, "cls", cls) && s_eq(l, "engine", engine) && s_eq(l, "geom", geom))
            .filter_map(|l| as_f64(get(l, &key)).filter(|x| *x != 0.0))
            .collect();
        if vals.is_empty() { (1.0, 0) } else { let n = vals.len() as i64; (median(&mut vals), n) }
    }
}

#[allow(dead_code)]
fn _eq(a: &Value, b: &Value) -> bool {
    py_eq(a, b)
}
