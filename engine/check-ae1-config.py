#!/usr/bin/env python3
"""AE-1 config check: engine/LLAMA_PIN.json + engine/config/models.ini.

Stdlib only, read-only, no network, no GPU. Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
Sections are chosen by their '# ae.<key> = <value>' annotations, never by model or file name.

Checks
  pin   schema v1: required fields and types, hex commits/sha256, api paths, lanes, vramCapMiB <= 15500.
  ini   syntax (blank, comment, [section], key = value), no duplicate sections, no duplicate keys
        (CLI aliases such as ngl / n-gpu-layers count as one key), no duplicate annotations.
  slot  annotations: known slot/lane/residency values, a slot is bound at most once, slot pin allowed for that slot.
  place retrieval is on the CPU (device none, no GPU layers, projector on CPU); gpu0/gpu1 presets use
        split-mode none + the lane's main-gpu; both = a multi-card split; auto keeps --fit on.
  kv    no 4-bit KV anywhere (q4_0 needs the owner's f16-KV waiver); code_rag KV is f16; forbidden env vars absent.
  vram  every gpu0/gpu1/both preset with a measured peak is < cap per card; resident presets on one card
        fit together; auto lanes leave fit-target headroom so --fit stays under the cap; slot-bound GPU
        presets must have a measured number.
"""
import argparse, json, os, re, subprocess, sys

HARD_CAP_MIB = 15500
SLOTS = {  # 2026-12-03-9slot-autorouter.md 1.2 (allowed devicePin per slot)
    "system_one": {"npu", "cpu", "gpu1"},
    "retrieval": {"cpu"},  # AE-1: retrieval must never take GPU VRAM (plan allows npu/gpu1 later)
    "fast_worker": {"gpu1", "gpu0"},
    "code_rag": {"gpu0", "gpu1"},
    "creative": {"gpu0", "gpu1", "cloud"},
    "sota_local": {"both", "gpu0"},
    "image_gen": {"gpu1", "gpu0", "cloud"},
    "design_3d": {"gpu1", "gpu0", "cloud"},
    "cloud_frontier": {"cloud"},
}
REQUIRED_SLOTS = ("retrieval", "code_rag")
LANES = {"gpu0", "gpu1", "both", "cpu", "auto"}
RESIDENCY = {"resident", "on_demand", "job_only"}
ANN_KEYS = {"slot", "lane", "residency", "vram-mib", "vram-mib-total", "vram-source", "forbid-env"}
F16_KV = {"f16"}
FOUR_BIT_KV = re.compile(r"^(q4_0|q4_1|iq4_nl|q4_k|tq\d.*|q[23].*)$")
CACHE_KEYS = ("cache-type-k", "cache-type-v", "cache-type-k-draft", "cache-type-v-draft")
ALIASES = {  # short/long CLI spellings of one llama-server option
    "ngl": "n-gpu-layers", "gpu-layers": "n-gpu-layers", "c": "ctx-size", "ctk": "cache-type-k",
    "ctv": "cache-type-v", "ctkd": "cache-type-k-draft", "ctvd": "cache-type-v-draft", "fa": "flash-attn",
    "sm": "split-mode", "mg": "main-gpu", "dev": "device", "ts": "tensor-split", "np": "parallel",
    "b": "batch-size", "ub": "ubatch-size", "t": "threads", "tb": "threads-batch", "m": "model",
    "md": "model-draft", "n": "n-predict", "fitt": "fit-target", "kvu": "kv-unified", "mmp": "mmproj",
}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_FIT_TARGET_MIB = 1024


class Report:
    def __init__(self):
        self.fail, self.warn, self.ok = [], [], []

    def check(self, cond, msg):
        (self.ok if cond else self.fail).append(msg)
        return cond


# ------------------------------------------------------------------ models.ini

def parse_ini(text, rep):
    """Return (globals, [section dicts]). Each section: name, line, keys {canon: (raw, value, line)}, ann {}."""
    glob, sections, cur = {}, [], None
    names = {}
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^#\s*ae\.([a-z0-9-]+)\s*=\s*(.*?)\s*$", line)
        if m:
            key, val = m.group(1), m.group(2)
            if not rep.check(cur is not None, f"ini:{no} annotation ae.{key} outside a section"):
                continue
            rep.check(key in ANN_KEYS, f"ini:{no} [{cur['name']}] unknown annotation ae.{key}")
            if not rep.check(key not in cur["ann"], f"ini:{no} [{cur['name']}] duplicate annotation ae.{key}"):
                continue
            cur["ann"][key] = val
            continue
        if line.startswith("#") or line.startswith(";"):
            continue
        m = re.match(r"^\[([^\]\s][^\]]*)\]$", line)
        if m:
            name = m.group(1)
            if not rep.check(name not in names, f"ini:{no} duplicate section [{name}] (first at line {names.get(name)})"):
                name = f"{name}#dup{no}"
            names.setdefault(m.group(1), no)
            cur = {"name": name, "line": no, "keys": {}, "ann": {}}
            sections.append(cur)
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*=\s*(.*?)\s*$", line)
        if not rep.check(m is not None, f"ini:{no} not 'key = value', [section] or comment: {raw!r}"):
            continue
        key, val = m.group(1), m.group(2)
        rep.check(val != "", f"ini:{no} empty value for {key}")
        if cur is None:
            rep.check(key == "version", f"ini:{no} only 'version' may precede the first section (got {key})")
            glob[key] = val
            continue
        canon = key if key.startswith("env.") else ALIASES.get(key, key)
        prev = cur["keys"].get(canon)
        if not rep.check(prev is None, f"ini:{no} [{cur['name']}] duplicate key {key}"
                         + (f" (same option as {prev[0]} at line {prev[2]})" if prev else "")):
            continue
        cur["keys"][canon] = (key, val, no)
    return glob, sections


def val(sec, key, default=None):
    v = sec["keys"].get(key)
    return v[1] if v else default


def int_list(s):
    try:
        return [int(x.strip()) for x in s.split(",")]
    except ValueError:
        return None


def check_ini(text, pin, rep):
    glob, sections = parse_ini(text, rep)
    rep.check(glob.get("version") == "1", "ini: version = 1 at top")
    cap = min(HARD_CAP_MIB, pin.get("vramCapMiB", HARD_CAP_MIB)) if isinstance(pin.get("vramCapMiB"), int) else HARD_CAP_MIB
    pin_lanes = {l.get("lane"): l for l in pin.get("lanes", []) if isinstance(l, dict)}
    presets = [s for s in sections if s["name"] != "*"]
    rep.check(len(presets) > 0, "ini: has presets")
    star = next((s for s in sections if s["name"] == "*"), None)
    bound = {}
    resident = {"gpu0": [], "gpu1": []}

    for s in sections:
        for k, (raw, v, no) in s["keys"].items():
            if k in CACHE_KEYS:
                rep.check(not FOUR_BIT_KV.match(v.lower()),
                          f"kv [{s['name']}] {raw} = {v}: 4-bit/low-bit KV needs the owner's f16-KV waiver")
                if v.lower() not in F16_KV | {"bf16", "f32"}:
                    rep.warn.append(f"kv [{s['name']}] {raw} = {v} (pre-rule quantised KV, unchanged in AE-1)")

    for s in presets:
        n, a = s["name"], s["ann"]
        rep.check("model" in s["keys"], f"ini [{n}] has model")
        lane = a.get("lane")
        if not rep.check(lane in LANES, f"place [{n}] ae.lane in {sorted(LANES)} (got {lane})"):
            continue
        slot = a.get("slot")
        if slot is not None:
            if rep.check(slot in SLOTS, f"slot [{n}] ae.slot {slot} is one of the 9 slots"):
                rep.check(slot not in bound, f"slot {slot} bound once (also [{bound.get(slot)}])")
                bound.setdefault(slot, n)
                rep.check(lane in SLOTS[slot], f"slot [{n}] {slot} may run on {sorted(SLOTS[slot])} (got {lane})")
        res = a.get("residency")
        if res is not None:
            rep.check(res in RESIDENCY, f"slot [{n}] ae.residency in {sorted(RESIDENCY)} (got {res})")
        for e in filter(None, (x.strip() for x in a.get("forbid-env", "").split(","))):
            rep.check(f"env.{e}" not in s["keys"] and not (star and f"env.{e}" in star["keys"]),
                      f"kv [{n}] forbidden env {e} not set")

        dev = (val(s, "device") or "").lower()
        ngl = (val(s, "n-gpu-layers") or "").lower()
        split = (val(s, "split-mode") or "").lower()
        mg = val(s, "main-gpu")
        if lane == "cpu":
            rep.check(dev == "none", f"place [{n}] cpu lane sets device = none")
            rep.check(ngl == "0", f"place [{n}] cpu lane sets n-gpu-layers = 0")
            rep.check(not split and not val(s, "tensor-split") and mg is None,
                      f"place [{n}] cpu lane has no split-mode/tensor-split/main-gpu")
            if "mmproj" in s["keys"]:
                rep.check((val(s, "mmproj-device") or "").lower() == "none"
                          or (val(s, "mmproj-offload") or "").lower() in ("off", "false", "0"),
                          f"place [{n}] cpu lane keeps the projector on the CPU (mmproj-device = none)")
            continue
        rep.check(dev != "none", f"place [{n}] {lane} lane does not set device = none")
        if lane in ("gpu0", "gpu1"):
            pl = pin_lanes.get(lane, {})
            rep.check(split == "none", f"place [{n}] {lane} lane sets split-mode = none")
            rep.check(mg is not None and str(pl.get("syclIndex")) == mg,
                      f"place [{n}] {lane} lane main-gpu = {pl.get('syclIndex')} (LLAMA_PIN lanes[].syclIndex)")
            rep.check(ngl not in ("", "0"), f"place [{n}] {lane} lane offloads layers (n-gpu-layers)")
        if lane == "both":
            rep.check(split in ("layer", "tensor", "row"), f"place [{n}] both lane uses a multi-card split-mode")
        if lane == "auto":
            rep.check((val(s, "fit") or "on").lower() != "off", f"place [{n}] auto lane keeps --fit on")
            ft = val(s, "fit-target", str(DEFAULT_FIT_TARGET_MIB))
            fl = int_list(ft)
            for ln in ("gpu0", "gpu1"):
                phys = pin_lanes.get(ln, {}).get("physicalMiB")
                if isinstance(phys, int) and fl:
                    rep.check(phys - min(fl) < cap,
                              f"vram [{n}] auto lane: {ln} {phys} MiB - fit-target {min(fl)} < {cap}")
            continue

        # measured VRAM
        vm, vt = a.get("vram-mib"), a.get("vram-mib-total")
        need = 1 if lane in ("gpu0", "gpu1") else 2
        if vm == "unmeasured" or (vm is None and vt is None):
            rep.check(slot is None and res is None,
                      f"vram [{n}] slot-bound or resident {lane} preset needs a measured ae.vram-mib")
            rep.warn.append(f"vram [{n}] {lane} lane, per-card peak unmeasured (on-demand only; Gate B before any slot binding)")
            continue
        if vm is not None:
            nums = int_list(vm)
            if rep.check(nums is not None and len(nums) == need, f"vram [{n}] ae.vram-mib has {need} integer(s)"):
                for i, x in enumerate(nums):
                    rep.check(0 < x < cap, f"vram [{n}] card {i if need == 2 else lane}: {x} MiB < {cap}")
                if res == "resident":
                    if lane == "both":
                        resident["gpu0"].append((n, nums[0])); resident["gpu1"].append((n, nums[1]))
                    else:
                        resident[lane].append((n, nums[0]))
        if vt is not None:
            t = int_list(vt)
            if rep.check(t is not None and len(t) == 1 and lane == "both",
                         f"vram [{n}] ae.vram-mib-total is one integer on a both lane"):
                rep.check(0 < t[0] < 2 * cap, f"vram [{n}] total {t[0]} MiB < 2 x {cap}")
                rep.check(res != "resident", f"vram [{n}] resident presets need a per-card ae.vram-mib")
                if vm is None:
                    rep.warn.append(f"vram [{n}] per-card split unmeasured (total {t[0]} MiB); Gate B confirms per card")
        rep.check("vram-source" in a, f"vram [{n}] ae.vram-source says where the number comes from")

    for card, items in resident.items():
        tot = sum(x for _, x in items)
        rep.check(tot < cap, f"vram resident on {card}: {' + '.join(f'[{k}] {x}' for k, x in items) or 'none'} = {tot} < {cap}")

    for slot in REQUIRED_SLOTS:
        rep.check(slot in bound, f"slot {slot} is bound to a preset")
    if "code_rag" in bound:
        s = next(x for x in presets if x["name"] == bound["code_rag"])
        for k in ("cache-type-k", "cache-type-v"):
            rep.check((val(s, k) or "").lower() == "f16", f"kv [{s['name']}] code_rag {k} = f16 (explicit)")
        ctx = int_list(val(s, "ctx-size", "0") or "0")
        rep.check(bool(ctx) and 0 < ctx[0] <= 65536,
                  f"kv [{s['name']}] code_rag ctx-size <= 65536 at f16 KV (got {val(s, 'ctx-size')})")
    return sections


# ------------------------------------------------------------------ LLAMA_PIN.json

def check_pin(pin, root, rep):
    req = {"version": int, "schema": str, "pinnedAt": str, "engineTag": str, "imageId": str, "engineCommit": str,
           "repo": str, "fork": dict, "build": dict, "sha256": dict, "api": dict, "vramCapMiB": int,
           "topology": dict, "lanes": list, "verification": dict}
    for k, t in req.items():
        rep.check(isinstance(pin.get(k), t), f"pin {k} is {t.__name__}")
    rep.check(pin.get("version") == 1 and pin.get("schema") == "noevia-autoengine/llama-pin@1", "pin schema v1")
    rep.check(re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", str(pin.get("pinnedAt", ""))) is not None, "pin pinnedAt is UTC ISO-8601")
    cap = pin.get("vramCapMiB")
    rep.check(isinstance(cap, int) and 0 < cap <= HARD_CAP_MIB, f"pin vramCapMiB <= {HARD_CAP_MIB} (got {cap})")
    commit = str(pin.get("engineCommit", ""))
    rep.check(HEX40.match(commit) is not None, "pin engineCommit is a full 40-hex sha")
    tag = str(pin.get("engineTag", ""))
    rep.check(re.match(r"^[a-z0-9._/-]+:[A-Za-z0-9._-]+$", tag) is not None and commit[:7] in tag,
              f"pin engineTag names the engine commit ({commit[:7]})")
    rep.check(re.match(r"^sha256:[0-9a-f]{64}$", str(pin.get("imageId", ""))) is not None, "pin imageId sha256:<64 hex>")
    fork = pin.get("fork") or {}
    for k in ("tree", "upstream", "backend"):
        rep.check(bool(fork.get(k)), f"pin fork.{k}")
    b = pin.get("build") or {}
    ex = b.get("executables") or {}
    rep.check(ex.get("commit") == commit, "pin build.executables.commit == engineCommit")
    for part in ("executables", "overlay"):
        p = b.get(part)
        if p is None:
            continue
        rep.check(HEX40.match(str(p.get("commit", ""))) is not None, f"pin build.{part}.commit is a full sha")
        rep.check(isinstance(p.get("files"), list) and p["files"], f"pin build.{part}.files listed")
    shas = pin.get("sha256") or {}
    rep.check("/app/llama-server" in shas, "pin sha256 has /app/llama-server")
    for path, h in shas.items():
        rep.check(HEX64.match(str(h)) is not None, f"pin sha256[{path}] is 64 hex")
    api = pin.get("api") or {}
    for k in ("load", "unload", "list"):
        rep.check(str(api.get(k, "")).startswith("/"), f"pin api.{k} is a path")
    rep.check(isinstance(api.get("behaviourVerified"), bool), "pin api.behaviourVerified is a bool")
    topo = pin.get("topology") or {}
    tmpl = topo.get("modelsIniTemplate")
    rep.check(bool(tmpl) and os.path.isfile(os.path.join(root, tmpl)), f"pin topology.modelsIniTemplate exists ({tmpl})")
    rep.check(isinstance(topo.get("modelsMax"), int) and topo.get("modelsMax", 0) >= 1, "pin topology.modelsMax >= 1")
    for k in ("modelsIniLiveSha256", "composeSha256"):
        if k in topo:
            rep.check(HEX64.match(str(topo[k])) is not None, f"pin topology.{k} is 64 hex")
    lanes = pin.get("lanes") or []
    ids = [l.get("lane") for l in lanes if isinstance(l, dict)]
    rep.check(len(ids) == len(set(ids)), "pin lanes unique")
    for need in ("gpu0", "gpu1", "cpu"):
        rep.check(need in ids, f"pin lanes has {need}")
    gpus = [l for l in lanes if isinstance(l, dict) and l.get("kind") == "gpu"]
    idx = [l.get("syclIndex") for l in gpus]
    rep.check(len(idx) == len(set(idx)) and all(isinstance(i, int) for i in idx), "pin gpu lanes have unique syclIndex")
    for l in gpus:
        rep.check(str(l.get("render", "")).startswith("/dev/dri/render"), f"pin {l.get('lane')} render node")
        rep.check(re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$", str(l.get("pci", ""))) is not None, f"pin {l.get('lane')} pci address")
        rep.check(isinstance(l.get("physicalMiB"), int) and l["physicalMiB"] >= (cap or 0), f"pin {l.get('lane')} physicalMiB >= cap")
        rep.check(bool(l.get("label")), f"pin {l.get('lane')} label")


def verify_image(pin, rep):
    """Read-only: docker image inspect only (no container start, no GPU)."""
    try:
        out = subprocess.run(["docker", "image", "inspect", pin["engineTag"], "--format", "{{.Id}}"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        rep.check(False, f"image docker image inspect {pin.get('engineTag')}: {e}")
        return
    rep.check(out.returncode == 0 and out.stdout.strip() == pin.get("imageId"),
              f"image {pin.get('engineTag')} id == pin imageId (got {out.stdout.strip() or out.stderr.strip()})")


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", default=os.path.join(here, "LLAMA_PIN.json"))
    ap.add_argument("--ini", default=None, help="default: the pin's topology.modelsIniTemplate")
    ap.add_argument("--root", default=root, help="repo root for relative paths in the pin")
    ap.add_argument("--verify-image", action="store_true", help="also docker image inspect the pinned tag (read-only)")
    ap.add_argument("-q", "--quiet", action="store_true", help="print failures and warnings only")
    args = ap.parse_args(argv)
    rep = Report()
    try:
        with open(args.pin) as f:
            pin = json.load(f)
    except (OSError, ValueError) as e:
        print(f"ERROR: cannot read pin {args.pin}: {e}")
        return 2
    if not isinstance(pin, dict):
        print("ERROR: pin is not a JSON object")
        return 2
    check_pin(pin, args.root, rep)
    ini = args.ini or os.path.join(args.root, (pin.get("topology") or {}).get("modelsIniTemplate", "engine/config/models.ini"))
    try:
        with open(ini) as f:
            text = f.read()
    except OSError as e:
        print(f"ERROR: cannot read ini {ini}: {e}")
        return 2
    check_ini(text, pin, rep)
    if args.verify_image:
        verify_image(pin, rep)
    if not args.quiet:
        for m in rep.ok:
            print(f"ok    {m}")
    for m in rep.warn:
        print(f"WARN  {m}")
    for m in rep.fail:
        print(f"FAIL  {m}")
    verdict = "PASS" if not rep.fail else "FAIL"
    print(f"{verdict}: {len(rep.ok)} ok, {len(rep.warn)} warn, {len(rep.fail)} fail ({os.path.relpath(args.pin, args.root)}, {os.path.relpath(ini, args.root)})")
    return 0 if not rep.fail else 1


if __name__ == "__main__":
    sys.exit(main())
