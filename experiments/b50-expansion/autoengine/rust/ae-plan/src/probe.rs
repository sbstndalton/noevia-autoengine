//! Hardware probe (sysfs, /proc, cached measurements). Port of ae/probe.py; `Hardware::from_json` reads the
//! same document `Hardware.to_dict()` writes, so a plan can be reproduced on any host.
use crate::pyutil::{as_f64, as_int, f64_repr, round0};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::Command;

pub const GIB: i64 = 1 << 30;

#[derive(Clone, Debug)]
pub struct Gpu {
    pub render: String,
    pub index: i64,
    pub pci: String,
    pub device_id: String,
    pub name: String,
    pub vram_bytes: i64,
    pub mem_bw_gbs: f64,
    pub fp16_tflops: f64,
    pub pcie_gts: f64,
    pub pcie_width: i64,
    pub pcie_gbs: f64,
    pub pcie_meas_gbs: Option<f64>,
    pub mem_bw_meas_gbs: Option<f64>,
}

impl Gpu {
    pub fn h2d_gbs(&self) -> f64 {
        match self.pcie_meas_gbs {
            Some(x) if x != 0.0 => x,
            _ => self.pcie_gbs * 0.82,
        }
    }
    /// `(g.mem_bw_meas_gbs or g.mem_bw_gbs)`
    pub fn bw_gbs(&self) -> f64 {
        match self.mem_bw_meas_gbs {
            Some(x) if x != 0.0 => x,
            _ => self.mem_bw_gbs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Hardware {
    pub gpus: Vec<Gpu>,
    pub ram_total: i64,
    pub ram_available: i64,
    pub ram_bw_gbs: f64,
    pub ram_bw_measured: bool,
    pub cpu_model: String,
    pub cpu_threads: i64,
    pub nvme_gbs: f64,
    pub nvme_measured: bool,
}

impl Hardware {
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        for g in &self.gpus {
            h.update(format!("{}:{}:{}:{}x{};", g.pci, g.device_id, g.vram_bytes, f64_repr(g.pcie_gts), g.pcie_width).as_bytes());
        }
        h.update(format!("{}:{}:{}", self.cpu_model, self.cpu_threads, round0(self.ram_total as f64 / GIB as f64)).as_bytes());
        let hex: String = h.finalize().iter().map(|b| format!("{:02x}", b)).collect();
        hex[..16].to_string()
    }

    pub fn from_json(d: &Value) -> Result<Hardware, String> {
        let f = |v: &Value, k: &str| -> Result<f64, String> {
            as_f64(&v[k]).ok_or_else(|| format!("hardware json: missing {}", k))
        };
        let s = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_string();
        let mut gpus = Vec::new();
        for g in d["gpus"].as_array().ok_or("hardware json: gpus")? {
            gpus.push(Gpu {
                render: s(g, "render"),
                index: as_int(&g["index"]).unwrap_or(0),
                pci: s(g, "pci"),
                device_id: s(g, "device_id"),
                name: s(g, "name"),
                vram_bytes: as_int(&g["vram_bytes"]).ok_or("vram_bytes")?,
                mem_bw_gbs: f(g, "mem_bw_gbs")?,
                fp16_tflops: f(g, "fp16_tflops")?,
                pcie_gts: f(g, "pcie_gts")?,
                pcie_width: as_int(&g["pcie_width"]).unwrap_or(0),
                pcie_gbs: f(g, "pcie_gbs")?,
                pcie_meas_gbs: as_f64(&g["pcie_meas_gbs"]),
                mem_bw_meas_gbs: as_f64(&g["mem_bw_meas_gbs"]),
            });
        }
        Ok(Hardware {
            gpus,
            ram_total: as_int(&d["ram_total"]).ok_or("ram_total")?,
            ram_available: as_int(&d["ram_available"]).unwrap_or(0),
            ram_bw_gbs: f(d, "ram_bw_gbs")?,
            ram_bw_measured: d["ram_bw_measured"].as_bool().unwrap_or(false),
            cpu_model: s(d, "cpu_model"),
            cpu_threads: as_int(&d["cpu_threads"]).unwrap_or(1),
            nvme_gbs: f(d, "nvme_gbs")?,
            nvme_measured: d["nvme_measured"].as_bool().unwrap_or(false),
        })
    }

    pub fn to_json(&self) -> Value {
        let gpus: Vec<Value> = self
            .gpus
            .iter()
            .map(|g| {
                serde_json::json!({"render": g.render, "index": g.index, "pci": g.pci, "device_id": g.device_id,
                    "name": g.name, "vram_bytes": g.vram_bytes, "mem_bw_gbs": g.mem_bw_gbs, "fp16_tflops": g.fp16_tflops,
                    "pcie_gts": g.pcie_gts, "pcie_width": g.pcie_width, "pcie_gbs": g.pcie_gbs,
                    "pcie_meas_gbs": g.pcie_meas_gbs, "mem_bw_meas_gbs": g.mem_bw_meas_gbs})
            })
            .collect();
        serde_json::json!({"gpus": gpus, "ram_total": self.ram_total, "ram_available": self.ram_available,
            "ram_bw_gbs": self.ram_bw_gbs, "ram_bw_measured": self.ram_bw_measured, "cpu_model": self.cpu_model,
            "cpu_threads": self.cpu_threads, "nvme_gbs": self.nvme_gbs, "nvme_measured": self.nvme_measured,
            "fingerprint": self.fingerprint()})
    }
}

fn read(path: &str) -> String {
    fs::read_to_string(path).map(|s| s.trim().to_string()).unwrap_or_default()
}

fn gts(s: &str) -> f64 {
    // r"([\d.]+)\s*GT/s" anchored at the start
    let n = s.chars().take_while(|c| c.is_ascii_digit() || *c == '.').count();
    if n == 0 || !s[n..].trim_start().starts_with("GT/s") {
        return 0.0;
    }
    s[..n].parse().unwrap_or(0.0)
}

fn lane_gbs(g: f64) -> f64 {
    for (k, v) in [(2.5, 0.25), (5.0, 0.5), (8.0, 0.985), (16.0, 1.969), (32.0, 3.938), (64.0, 7.563)] {
        if g == k {
            return v;
        }
    }
    g / 8.0
}

fn gpu_spec(did: &str) -> (&'static str, i64, f64, f64) {
    match did {
        "0xe212" => ("Arc Pro B50", 16, 224.0, 85.0),
        "0xe211" => ("Arc Pro B60", 24, 456.0, 98.0),
        "0xe20b" => ("Arc B580", 12, 456.0, 117.0),
        _ => ("", 8, 100.0, 20.0),
    }
}

/// Bottleneck link from the root port down to the card.
fn pcie_link(dev_path: &str) -> (f64, i64) {
    let p = fs::canonicalize(dev_path).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| dev_path.to_string());
    let parts: Vec<&str> = p.split('/').collect();
    for (i, part) in parts.iter().enumerate() {
        if part.starts_with("pci0000") {
            if i + 2 < parts.len() {
                let top = parts[..i + 2].join("/");
                let g1 = gts(&read(&format!("{}/current_link_speed", top)));
                let w = read(&format!("{}/current_link_width", top)).parse::<i64>().unwrap_or(0);
                let sw = parts[..i + 3].join("/");
                let g2 = gts(&read(&format!("{}/current_link_speed", sw)));
                let g2 = if g2 != 0.0 { g2 } else { g1 };
                let w2 = read(&format!("{}/current_link_width", sw)).parse::<i64>().unwrap_or(0);
                let w2 = if w2 != 0 { w2 } else { w };
                return (g1.min(g2), w.min(w2));
            }
        }
    }
    (gts(&read(&format!("{}/current_link_speed", p))), read(&format!("{}/current_link_width", p)).parse().unwrap_or(0))
}

pub fn probe_gpus(sys_root: &str) -> Vec<Gpu> {
    let mut rds: Vec<String> = fs::read_dir(sys_root)
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("renderD")).collect())
        .unwrap_or_default();
    rds.sort();
    let mut out = Vec::new();
    for rd in rds {
        let dev = format!("{}/{}/device", sys_root, rd);
        if read(&format!("{}/vendor", dev)) != "0x8086" {
            continue;
        }
        let did = read(&format!("{}/device", dev));
        let (name, vram, bw, tf) = gpu_spec(&did);
        let name = if name.is_empty() { format!("intel-{}", did) } else { name.to_string() };
        let (g, w) = pcie_link(&dev);
        let pci = fs::canonicalize(&dev).ok().and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())).unwrap_or_default();
        let gbs = crate::pyutil::round_nd(lane_gbs(g) * w as f64, 2);
        out.push(Gpu { render: rd, index: 0, pci, device_id: did, name, vram_bytes: vram * GIB, mem_bw_gbs: bw, fp16_tflops: tf,
            pcie_gts: g, pcie_width: w, pcie_gbs: gbs, pcie_meas_gbs: None, mem_bw_meas_gbs: None });
    }
    out.sort_by(|a, b| a.pci.cmp(&b.pci));
    for (i, g) in out.iter_mut().enumerate() {
        g.index = i as i64;
    }
    out
}

fn meminfo() -> std::collections::HashMap<String, i64> {
    let mut d = std::collections::HashMap::new();
    for line in read("/proc/meminfo").lines() {
        if let Some((k, v)) = line.split_once(':') {
            let parts: Vec<&str> = v.split_whitespace().collect();
            if let Some(n) = parts.first().and_then(|p| p.parse::<i64>().ok()) {
                d.insert(k.to_string(), if parts.len() > 1 { n * 1024 } else { n });
            }
        }
    }
    d
}

fn cpu_model() -> String {
    for line in read("/proc/cpuinfo").lines() {
        if line.starts_with("model name") {
            return line.split_once(':').map(|x| x.1.trim().to_string()).unwrap_or_default();
        }
    }
    "unknown".into()
}

fn ram_spec_gbs() -> f64 {
    let mut mts = 5600.0;
    if let Ok(o) = Command::new("udevadm").args(["info", "-q", "property", "-p", "/sys/devices/virtual/dmi/id"]).output() {
        let out = String::from_utf8_lossy(&o.stdout);
        let re = regex::Regex::new(r"MEMORY_DEVICE_\d+_CONFIGURED_SPEED_MTS=(\d+)").unwrap();
        if let Some(m) = re.captures(&out) {
            mts = m[1].parse().unwrap_or(5600.0);
        }
    }
    2.0 * 8.0 * mts / 1000.0
}

pub fn merge_measured(hw: &mut Hardware, m: &Value) {
    if let Some(x) = as_f64(&m["ram_bw_gbs"]).filter(|x| *x != 0.0) {
        hw.ram_bw_gbs = x;
        hw.ram_bw_measured = true;
    }
    if let Some(x) = as_f64(&m["nvme_gbs"]).filter(|x| *x != 0.0) {
        hw.nvme_gbs = x;
        hw.nvme_measured = true;
    }
    for g in hw.gpus.iter_mut() {
        let gm = &m["gpus"][&g.render];
        if let Some(x) = as_f64(&gm["h2d_gbs"]).filter(|x| *x != 0.0) {
            g.pcie_meas_gbs = Some(x);
        }
        if let Some(x) = as_f64(&gm["mem_bw_gbs"]).filter(|x| *x != 0.0) {
            g.mem_bw_meas_gbs = Some(x);
        }
    }
}

pub fn probe(state_dir: Option<&Path>) -> Hardware {
    let mi = meminfo();
    let mut hw = Hardware {
        gpus: probe_gpus("/sys/class/drm"),
        ram_total: mi.get("MemTotal").copied().unwrap_or(0),
        ram_available: mi.get("MemAvailable").copied().unwrap_or(0),
        ram_bw_gbs: ram_spec_gbs(),
        ram_bw_measured: false,
        cpu_model: cpu_model(),
        cpu_threads: online_cpus(),
        nvme_gbs: 3.5,
        nvme_measured: false,
    };
    if let Some(sd) = state_dir {
        let m: Value = fs::read_to_string(sd.join("hardware-measured.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        merge_measured(&mut hw, &m);
    }
    hw
}

/// os.cpu_count(): the online CPUs ("0-23,25").
fn online_cpus() -> i64 {
    let s = read("/sys/devices/system/cpu/online");
    let mut n = 0;
    for part in s.split(',') {
        match part.split_once('-') {
            Some((a, b)) => n += b.parse::<i64>().unwrap_or(0) - a.parse::<i64>().unwrap_or(0) + 1,
            None if !part.is_empty() => n += 1,
            None => {}
        }
    }
    if n > 0 { n } else { 1 }
}
