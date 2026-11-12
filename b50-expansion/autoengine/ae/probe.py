"""Hardware probe: per-tier capacity and bandwidth ceilings (crit "physics ceiling" style).

Cheap parts (sysfs, /proc) run anywhere. Measured parts (RAM memcpy, NVMe O_DIRECT read, GPU
bandwidth via the engine) run only inside an evalq job, and their results are cached in
state/hardware.json; spec values are used until a measurement exists.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field, asdict

GB = 1e9
GiB = 1 << 30

# PCI device id -> spec (bytes, peak memory bandwidth GB/s, fp16 dense TFLOPS (XMX), int8 TOPS)
GPU_SPECS = {
    "0xe212": {"name": "Arc Pro B50", "vram_gib": 16, "mem_bw_gbs": 224.0, "fp16_tflops": 85.0},
    "0xe211": {"name": "Arc Pro B60", "vram_gib": 24, "mem_bw_gbs": 456.0, "fp16_tflops": 98.0},
    "0xe20b": {"name": "Arc B580", "vram_gib": 12, "mem_bw_gbs": 456.0, "fp16_tflops": 117.0},
}
# GT/s -> usable GB/s per lane after 128b/130b encoding (gen3+) / 8b10b (gen1-2)
_LANE_GBS = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938, 64.0: 7.563}


@dataclass
class Gpu:
    render: str            # renderD128
    index: int             # ordinal in level_zero order (sorted by PCI address)
    pci: str
    device_id: str
    name: str
    vram_bytes: int
    mem_bw_gbs: float
    fp16_tflops: float
    pcie_gts: float
    pcie_width: int
    pcie_gbs: float        # theoretical one-direction
    pcie_meas_gbs: float | None = None
    mem_bw_meas_gbs: float | None = None

    @property
    def h2d_gbs(self) -> float:
        return self.pcie_meas_gbs or self.pcie_gbs * 0.82


@dataclass
class Hardware:
    gpus: list[Gpu]
    ram_total: int
    ram_available: int
    ram_bw_gbs: float               # spec / measured multi-thread read bandwidth
    ram_bw_measured: bool
    cpu_model: str
    cpu_threads: int
    nvme_gbs: float
    nvme_measured: bool
    probed_at: float = field(default_factory=time.time)
    notes: list = field(default_factory=list)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for g in self.gpus:
            h.update(f"{g.pci}:{g.device_id}:{g.vram_bytes}:{g.pcie_gts}x{g.pcie_width};".encode())
        h.update(f"{self.cpu_model}:{self.cpu_threads}:{round(self.ram_total / GiB)}".encode())
        return h.hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fingerprint"] = self.fingerprint()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Hardware":
        d = dict(d)
        d.pop("fingerprint", None)
        d["gpus"] = [Gpu(**g) for g in d["gpus"]]
        return Hardware(**d)


def _read(path: str, default: str = "") -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _gts(s: str) -> float:
    m = re.match(r"([\d.]+)\s*GT/s", s)
    return float(m.group(1)) if m else 0.0


def pcie_link(dev_path: str) -> tuple[float, int]:
    """Bottleneck link from the root port down to the card.

    Arc cards sit behind an on-board switch whose downstream link reports 2.5 GT/s x1 (virtual);
    the real limit is the first link below the root complex, so take the ancestor directly under
    pci0000:xx."""
    p = os.path.realpath(dev_path)
    parts = p.split("/")
    for i, part in enumerate(parts):
        if part.startswith("pci0000"):
            if i + 2 < len(parts):
                top = "/".join(parts[: i + 2])        # the root port
                gts = _gts(_read(f"{top}/current_link_speed"))
                w = int(_read(f"{top}/current_link_width", "0") or 0)
                # the upstream switch port may negotiate narrower than the root port
                sw = "/".join(parts[: i + 3])
                gts2 = _gts(_read(f"{sw}/current_link_speed")) or gts
                w2 = int(_read(f"{sw}/current_link_width", "0") or 0) or w
                return min(gts, gts2), min(w, w2)
    return _gts(_read(f"{p}/current_link_speed")), int(_read(f"{p}/current_link_width", "0") or 0)


def probe_gpus(sys_root: str = "/sys/class/drm") -> list[Gpu]:
    out = []
    for rd in sorted(glob.glob(f"{sys_root}/renderD*")):
        dev = os.path.join(rd, "device")
        vendor = _read(f"{dev}/vendor")
        if vendor != "0x8086":
            continue
        did = _read(f"{dev}/device")
        spec = GPU_SPECS.get(did, {"name": f"intel-{did}", "vram_gib": 8, "mem_bw_gbs": 100.0, "fp16_tflops": 20.0})
        gts, width = pcie_link(dev)
        out.append(Gpu(render=os.path.basename(rd), index=0, pci=os.path.basename(os.path.realpath(dev)),
                       device_id=did, name=spec["name"], vram_bytes=spec["vram_gib"] * GiB,
                       mem_bw_gbs=spec["mem_bw_gbs"], fp16_tflops=spec["fp16_tflops"], pcie_gts=gts,
                       pcie_width=width, pcie_gbs=round(_LANE_GBS.get(gts, gts / 8) * width, 2)))
    out.sort(key=lambda g: g.pci)
    for i, g in enumerate(out):
        g.index = i
    return out


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    d = {}
    for line in _read(path).splitlines():
        k, _, v = line.partition(":")
        parts = v.split()
        if parts:
            d[k] = int(parts[0]) * (1024 if len(parts) > 1 else 1)
    return d


def cpu_model() -> str:
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def ram_spec_gbs() -> float:
    """Spec dual-channel DDR5 estimate when no measurement exists (2 ch x 8 B x MT/s)."""
    mts = 5600
    try:
        out = subprocess.run(["udevadm", "info", "-q", "property", "-p", "/sys/devices/virtual/dmi/id"],
                             capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"MEMORY_DEVICE_\d+_CONFIGURED_SPEED_MTS=(\d+)", out)
        if m:
            mts = int(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return 2 * 8 * mts / 1000


def probe(state_dir: str | None = None) -> Hardware:
    mi = meminfo()
    hw = Hardware(gpus=probe_gpus(), ram_total=mi.get("MemTotal", 0), ram_available=mi.get("MemAvailable", 0),
                  ram_bw_gbs=ram_spec_gbs(), ram_bw_measured=False, cpu_model=cpu_model(),
                  cpu_threads=os.cpu_count() or 1, nvme_gbs=3.5, nvme_measured=False)
    if state_dir:
        merge_measured(hw, load_measured(state_dir))
    return hw


# ---- measured values (written by the probe job, read by everyone) ----

def load_measured(state_dir: str) -> dict:
    try:
        with open(os.path.join(state_dir, "hardware-measured.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def merge_measured(hw: Hardware, m: dict) -> None:
    if m.get("ram_bw_gbs"):
        hw.ram_bw_gbs, hw.ram_bw_measured = float(m["ram_bw_gbs"]), True
    if m.get("nvme_gbs"):
        hw.nvme_gbs, hw.nvme_measured = float(m["nvme_gbs"]), True
    for g in hw.gpus:
        gm = m.get("gpus", {}).get(g.render, {})
        if gm.get("h2d_gbs"):
            g.pcie_meas_gbs = float(gm["h2d_gbs"])
        if gm.get("mem_bw_gbs"):
            g.mem_bw_meas_gbs = float(gm["mem_bw_gbs"])


def save_measured(state_dir: str, update: dict) -> dict:
    cur = load_measured(state_dir)
    gp = cur.setdefault("gpus", {})
    for k, v in update.items():
        if k == "gpus":
            for r, gv in v.items():
                gp.setdefault(r, {}).update(gv)
        else:
            cur[k] = v
    cur["updated_at"] = time.time()
    os.makedirs(state_dir, exist_ok=True)
    tmp = os.path.join(state_dir, "hardware-measured.json.tmp")
    with open(tmp, "w") as f:
        json.dump(cur, f, indent=2)
    os.replace(tmp, os.path.join(state_dir, "hardware-measured.json"))
    return cur
