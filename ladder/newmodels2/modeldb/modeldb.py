#!/usr/bin/env python3
"""modeldb: "Artificial Analysis for the owner's hardware" (MS02, 2x Intel Arc Pro B50).

Full rebuild every run, no AI, stdlib only:
  modeldb.sqlite  tables models, runs, quality, speed, context, mtp, verdict
  index.html      self-contained page (inline SVG charts, small vanilla JS for sorting)

Read-only on every source. Missing or partial files are skipped and counted in `notes`.
usage: python3 modeldb.py [--out DIR]
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

HOME = Path.home()
WORK = HOME / "noevia-work"
LADDER = WORK / "agents/newmodels2/ladder"
RES = LADDER / "results"
EVALS = WORK / "evals"
MODELS_DIR = Path("/srv/noevia-models")
OUT = Path(__file__).resolve().parent
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1])

QUALITY_TAGS = {"ladder-p1": "greedy", "ladder-p1card": "card", "ladder-know100": "know100"}
AREAS = {  # same as evals/bin/report.py
    "knowledge": ["mmlu_pro", "gpqa"],
    "math": ["math", "math_tools"],
    "code": ["humaneval", "humaneval_tools", "mbpp"],
    "tools/agentic": ["bfcl", "minifix", "math_tools", "humaneval_tools"],
    "instructions": ["ifeval"],
}
VRAM_GB = 15.3  # usable per B50 after context/compute buffers (rules.json says 15.66 raw)
NOTES: list[str] = []


def note(s: str) -> None:
    NOTES.append(s)


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        note(f"unreadable {p}: {str(e)[:60]}")
        return None


def tload(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------- config line parsing
KV = re.compile(r"(\w[\w-]*)=(\[[^\]]*\]|\S+)")


def parse_cfg(line: str) -> dict:
    d = {k: v for k, v in KV.findall(line or "")}
    m = re.match(r"(\d{4}-\d\d-\d\dT[\d:]+Z)", line or "")
    d["_date"] = m.group(1) if m else ""
    return d


def last_line(p: Path) -> str:
    t = tload(p).strip().splitlines()
    return t[-1] if t else ""


def dev_label(dev: str | None) -> str:
    return {"1": "gpu1", "0": "gpu0", "both": "gpu0+gpu1", "01": "gpu0+gpu1", "0,1": "gpu0+gpu1"}.get((dev or "").strip(), dev or "")


def split_mode(cfg_line: str, conf_split: str) -> str:
    m = re.search(r"-sm (\w+)", cfg_line or "") or re.search(r"split=(\w+)", cfg_line or "")
    if m:
        return m.group(1)
    return conf_split or "none"


def is_spilled(file_gb: float | None, dev: str, flags: str, kv_ram: bool = False) -> bool:
    flags = flags or ""
    if kv_ram:
        return True
    uses_spill_flag = bool(re.search(r"--fit on|--n-cpu-moe|-ncmoe|--cpu-moe|-nkvo", flags))
    if not uses_spill_flag or not file_gb:
        return False
    cards = 2 if dev in ("both", "01", "0,1") else 1
    return file_gb > VRAM_GB * cards - 1.0


# ---------------------------------------------------------------- confs / model metadata
FAMILIES = [  # (conf regex, display, lab, params, arch)
    (r"bolt-e4b", "Nemotron 3.5 Bolt E4B", "NVIDIA", "4B eff (7.5B stored)", "dense"),
    (r"bolt74b", "Nemotron 3.5 Bolt 74B A9B", "NVIDIA", "74B (9B active)", "moe"),
    (r"flashnext", "Qwen3.8 Flash-Next", "Qwen (ISTA-DASLab quant)", "n/a", "moe"),
    (r"flint", "Flint Preview", "RecursiveSI", "n/a", "moe"),
    (r"gemma4-12b", "Gemma 4 12B", "Google", "12B", "dense"),
    (r"gemma4-26b", "Gemma 4 26B A4B", "Google", "26B (4B active)", "moe"),
    (r"gemma4-31b", "Gemma 4 31B", "Google", "31B", "dense"),
    (r"gemma4-e2b", "Gemma 4 E2B", "Google", "2B eff (4.6B stored)", "dense"),
    (r"gemma4-e4b", "Gemma 4 E4B", "Google", "4B eff (7.5B stored)", "dense"),
    (r"lfm3-omni-2b", "LFM3 Omni 2B", "LiquidAI", "2B", "dense"),
    (r"lfm3-1\.7b", "LFM3 1.7B", "LiquidAI", "1.7B", "dense"),
    (r"qwen35-4b", "Qwen3.5 4B", "Qwen", "4B", "dense"),
    (r"qwen35-9b", "Qwen3.5 9B", "Qwen", "9B", "dense"),
    (r"qwen36-35b", "Qwen3.6 35B A3B", "Qwen", "35B (3B active)", "moe"),
    (r"qwen38-27b", "Qwen3.8 27B", "Qwen", "27B", "dense"),
    (r"vkprod", "Gemma 4 E4B QAT (Vulkan engine test)", "Google", "4B eff", "dense"),
]


def conf_meta(conf: str) -> dict:
    """Metadata from evals/models/<conf>.conf (comment line, GGUF, DEV, SPLIT, CTX, EXTRA)."""
    d = {"gguf": "", "dev": "", "split": "", "ctx": "", "extra": "", "comment": ""}
    p = EVALS / "models" / f"{conf}.conf"
    t = tload(p)
    if not t:
        return d
    lines = t.splitlines()
    if lines and lines[0].startswith("#"):
        d["comment"] = lines[0].lstrip("# ").strip()
    for ln in lines:
        m = re.match(r'^(GGUF|DEV|SPLIT|CTX|EXTRA)=(.*)$', ln)
        if m:
            d[m.group(1).lower()] = m.group(2).strip().strip('"')
    return d


def file_size_gb(gguf: str, comment: str) -> tuple[float | None, str]:
    if gguf:
        p = MODELS_DIR / gguf
        try:
            if p.exists():
                size = p.stat().st_size
                # sharded: add sibling shards named -0000N-of-0000M
                m = re.match(r"(.*)-00001-of-(\d+)\.gguf$", p.name)
                if m:
                    size = sum(q.stat().st_size for q in p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf"))
                return round(size / 1e9, 2), "stat"
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r"([\d.]+) GB", comment or "")
    return (float(m.group(1)), "conf comment") if m else (None, "")


def quant_of(comment: str, gguf: str) -> str:
    for src in (comment, gguf):
        m = re.search(r"((?:qat-)?UD-[QI]Q?\d\w*|QAD-Q4_0|q4_0|Q\d_K_[MSL]|Q\d_K|Q\d_0|IQ\d_\w+|BF16)", src or "")
        if m:
            return m.group(1)
    return ""


# ---------------------------------------------------------------- build tables
def build(db: sqlite3.Connection) -> dict:
    cur = db.cursor()
    cur.executescript("""
    DROP TABLE IF EXISTS models; DROP TABLE IF EXISTS runs; DROP TABLE IF EXISTS quality;
    DROP TABLE IF EXISTS speed; DROP TABLE IF EXISTS context; DROP TABLE IF EXISTS mtp;
    DROP TABLE IF EXISTS verdict; DROP TABLE IF EXISTS meta;
    CREATE TABLE models(conf TEXT PRIMARY KEY, display TEXT, family TEXT, params TEXT, quant TEXT,
        source_lab TEXT, quant_source TEXT, file_gb REAL, file_gb_from TEXT, arch TEXT, native_ctx INTEGER,
        gguf TEXT, kind TEXT, comment TEXT);
    CREATE TABLE runs(conf TEXT, step TEXT, date TEXT, engine_image TEXT, devices TEXT, split_mode TEXT,
        flags TEXT, ctx INTEGER, spilled INTEGER, source TEXT);
    CREATE TABLE quality(conf TEXT, tag TEXT, task TEXT, score REAL, n INTEGER, stderr REAL, errors INTEGER);
    CREATE TABLE speed(conf TEXT, prompt_tokens INTEGER, decode_tps REAL, prefill_tps REAL, ttfa_s REAL, n INTEGER, spilled INTEGER);
    CREATE TABLE context(conf TEXT, size INTEGER, pass INTEGER, recalled INTEGER, needles INTEGER, kv_location TEXT,
        kv_type TEXT, reason TEXT, decode_tps REAL, prefill_tps REAL, ttfa_s REAL);
    CREATE TABLE mtp(conf TEXT, depth INTEGER, mode TEXT, temp TEXT, gain_pct REAL, acceptance REAL, exact INTEGER, status TEXT);
    CREATE TABLE verdict(conf TEXT, kind TEXT, tier TEXT, note TEXT);
    CREATE TABLE meta(k TEXT, v TEXT);
    """)
    seen: dict[str, set[str]] = {}  # conf -> sources that mention it

    def mark(conf, what):
        seen.setdefault(conf, set()).add(what)

    runs: list[tuple] = []
    meta_cache: dict[str, dict] = {}

    def cm(conf):
        if conf not in meta_cache:
            meta_cache[conf] = conf_meta(conf)
        return meta_cache[conf]

    def file_gb(conf):
        m = cm(conf)
        return file_size_gb(m["gguf"], m["comment"])[0]

    def add_run(conf, step, cfgline, source, ctx_override=None, kv_ram=False):
        c = parse_cfg(cfgline)
        m = cm(conf)
        dev = c.get("dev") or m["dev"]
        flags = c.get("extra", "").strip("[]") + (" " + c["two-gpu"].strip("[]") if c.get("two-gpu") else "")
        flags = flags.strip()
        ctx = ctx_override or (int(c["ctx"]) if str(c.get("ctx", "")).isdigit() else None)
        sp = is_spilled(file_gb(conf), dev, flags, kv_ram)
        label = dev_label(dev) + ("+ram" if sp else "")
        runs.append((conf, step, c["_date"][:10] if c["_date"] else "", c.get("img", ""), label,
                     split_mode(cfgline, m["split"] if dev != "1" else "none"), flags, ctx, int(sp), source))
        return sp

    # ---- quality
    qdata: dict[str, dict[str, dict]] = {}
    quality_rows = []
    for tag, qtag in QUALITY_TAGS.items():
        d = jload(EVALS / "results" / f"leaderboard-{tag}.json")
        if not isinstance(d, dict):
            continue
        for conf, v in d.items():
            tasks = (v or {}).get("tasks") or {}
            got = 0
            for t, r in tasks.items():
                if not isinstance(r, dict) or r.get("score") is None:
                    continue
                quality_rows.append((conf, qtag, t, round(100 * r["score"], 1), r.get("n"),
                                     round(100 * r["stderr"], 1) if r.get("stderr") is not None else None, r.get("errors", 0)))
                got += 1
            if got:
                mark(conf, "quality")
                add_run(conf, f"quality-{qtag}", (v or {}).get("config", ""), f"leaderboard-{tag}.json")
    cur.executemany("INSERT INTO quality VALUES(?,?,?,?,?,?,?)", quality_rows)

    # ---- speed
    speed_rows = []
    tdir = RES / "timing"
    for d in sorted(tdir.glob("*/")) if tdir.exists() else []:
        conf = d.name
        j = jload(d / "results.json") if (d / "results.json").exists() else None
        if not j:
            note(f"timing/{conf}: no results.json")
            continue
        cfgline = last_line(d / "server-config.txt")
        if not cfgline:
            cfgline = (j.get("meta") or {}).get("note", "")
        if not cfgline:
            note(f"timing/{conf}: no server-config.txt")
        sp = add_run(conf, "timing", cfgline, f"timing/{conf}")
        if cfgline and not parse_cfg(cfgline)["_date"]:
            pass
        for s in j.get("summary") or []:
            if s.get("decode_tps") is None and s.get("prefill_tps") is None:
                continue
            speed_rows.append((conf, s.get("prompt_tokens") or s.get("target"), s.get("decode_tps"), s.get("prefill_tps"),
                               s.get("first_answer_s"), s.get("n"), int(sp)))
        mark(conf, "speed")
        # run date from meta if the config line had none
        started = (j.get("meta") or {}).get("started", "")
        if started:
            runs[-1] = runs[-1][:2] + (started[:10],) + runs[-1][3:]
    cur.executemany("INSERT INTO speed VALUES(?,?,?,?,?,?,?)", speed_rows)

    # ---- context
    ctx_rows = []
    native: dict[str, int] = {}
    cdir = RES / "ctx"
    for d in sorted(cdir.glob("*/")) if cdir.exists() else []:
        conf = d.name
        nm = tload(d / "native-max.txt").strip()
        if nm.isdigit():
            native[conf] = int(nm)
        for sd in sorted(d.iterdir()):
            rj = sd / "result.json"
            if not (sd.is_dir() and sd.name.isdigit() and rj.exists()):
                continue
            r = jload(rj)
            if not r:
                continue
            size = int(r.get("ctx") or sd.name)
            if r.get("native_max"):
                native.setdefault(conf, int(r["native_max"]))
            kv = r.get("kv_location") or ""
            ctx_rows.append((conf, size, 1 if r.get("status") == "pass" else 0, r.get("recalled"), r.get("n_needles"), kv,
                             r.get("kv_type"), r.get("reason"), r.get("decode_tps"), r.get("prefill_tps"), r.get("first_answer_s")))
            add_run(conf, f"ctx-{size}", last_line(sd / "server-config.txt") or r.get("note", ""), f"ctx/{conf}/{size}",
                    ctx_override=size, kv_ram=(kv == "ram"))
            mark(conf, "ctx")
    cur.executemany("INSERT INTO context VALUES(?,?,?,?,?,?,?,?,?,?,?)", ctx_rows)

    # ---- mtp
    mtp_rows = []
    mdir = RES / "mtptune"
    for d in sorted(mdir.glob("*/")) if mdir.exists() else []:
        conf = d.name
        j = jload(d / "results.json") if (d / "results.json").exists() else None
        if not j:
            note(f"mtptune/{conf}: no results.json")
            continue
        add_run(conf, "mtp", last_line(d / "run-config.txt"), f"mtptune/{conf}")
        mark(conf, "mtp")
        for name, a in (j.get("arms") or {}).items():
            depth = a.get("depth") or 0
            if depth == 0 or a.get("status") not in (None, "ok"):
                continue
            tc = a.get("text_check") or {}
            exact = int(bool(tc.get("compared")) and tc.get("mismatch") == 0 and not tc.get("missing"))
            tdat = (a.get("temps") or {})
            for temp, g in (("0", a.get("gain_t0")),) + tuple((k, v) for k, v in (a.get("gain_sampling") or {}).items()):
                if not g or g.get("gain_pct") is None:
                    continue
                acc = ((tdat.get(temp) or {}).get("accept_rate"))
                mtp_rows.append((conf, depth, a.get("mode"), temp, g["gain_pct"],
                                 round(100 * acc, 1) if acc is not None else None, exact if temp == "0" else None, a.get("status")))
    cur.executemany("INSERT INTO mtp VALUES(?,?,?,?,?,?,?,?)", mtp_rows)

    # ---- models
    confs = sorted(set(seen) | {c for c in seen})
    models_rows = []
    for conf in confs:
        m = cm(conf)
        gb, gb_from = file_size_gb(m["gguf"], m["comment"])
        fam = next((f for f in FAMILIES if re.search(f[0], conf)), (None, conf, "", "", ""))
        kind = "engine-test" if "vkprod" in conf else "model"
        quant = quant_of(m["comment"], m["gguf"])
        qsrc = ""
        mm = re.search(r",\s*(unsloth(?: MTP repo)?|official LiquidAI|official|ISTA-DASLab GSQ-RCO|NVIDIA QAD)", m["comment"], re.I)
        if mm:
            qsrc = mm.group(1)
        models_rows.append((conf, fam[1], conf.replace("ladder-", ""), fam[3], quant, fam[2], qsrc, gb, gb_from, fam[4],
                            native.get(conf), m["gguf"], kind, m["comment"][:300]))
    cur.executemany("INSERT INTO models VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", models_rows)
    cur.executemany("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)", runs)

    # ---- verdict from MODEL-SCORECARD.md
    vrows = verdicts(set(confs))
    cur.executemany("INSERT INTO verdict VALUES(?,?,?,?)", vrows)

    # ---- engine measured bests (kept in meta, shown in the footnote)
    rules = jload(WORK / "autoengine/rules.json") or {}
    mb = rules.get("measured_best") or {}
    mbl = []
    for k, v in mb.items():
        me = v.get("measured") or {}
        cf = v.get("config") or {}
        mbl.append({"model": k, "tg": me.get("tg"), "pp": me.get("pp"), "image": cf.get("image"), "devices": cf.get("devices"),
                    "source": v.get("source")})
    cur.execute("INSERT INTO meta VALUES('engine_measured_best',?)", (json.dumps(mbl),))
    cur.execute("INSERT INTO meta VALUES('built_utc',?)", (time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),))
    cur.execute("INSERT INTO meta VALUES('notes',?)", (json.dumps(NOTES),))
    db.commit()
    return {"mbl": mbl}


VERDICT_RULES = [  # (regex on scorecard text, regex on conf name)
    (r"E4B QAT", r"gemma4-e4b-qat-q4$"),
    (r"Qwen3\.5-9B", r"qwen35-9b-q4$"),
    (r"Qwen3\.5-4B", r"qwen35-4b-q6$"),
    (r"LFM3-1\.7B", r"lfm3-1\.7b-q4$"),
    (r"LFM3-Omni", r"lfm3-omni"),
    (r"Qwen3\.8-27B", r"qwen38-27b-q4"),
    (r"Flint", r"flint-q4"),
    (r"Flash-Next", r"flashnext"),
    (r"Qwen3\.6-35B", r"qwen36-35b-q4"),
    (r"Gemma 4 26B", r"gemma4-26b-qatud"),
    (r"Gemma 4 E2B", r"gemma4-e2b"),
    (r"Gemma 4 12B", r"gemma4-12b"),
    (r"Bolt-E4B", r"bolt-e4b"),
]


def verdicts(confs: set[str]) -> list[tuple]:
    t = tload(LADDER / "MODEL-SCORECARD.md")
    if not t:
        note("MODEL-SCORECARD.md missing")
        return []
    out: dict[str, tuple] = {}

    def put(conf_re, kind, tier, why):
        for c in sorted(confs):
            if re.search(conf_re, c) and c not in out:
                out[c] = (c, kind, tier, why[:240])

    # Current picks table
    m = re.search(r"## Current picks\n(.*?)(?=\n## )", t, re.S)
    picks_txt = m.group(1) if m else ""
    for ln in picks_txt.splitlines():
        if ln.startswith("|") and not re.match(r"^\|\s*(Job|-)", ln):
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cols) < 4:
                continue
            job, model, why, status = cols[:4]
            for rx, crx in VERDICT_RULES:
                if re.search(rx, model):
                    kind = "candidate" if re.search(r"open|tranche", model + status, re.I) and "Main" in job else "pick"
                    tier = re.sub(r"\s*\(.*", "", job).strip().lower()
                    put(crx, kind, tier, f"{why}; {status}")
                    break
    # sentence-level lines outside the table (Dropped paragraph and bullets)
    after = t.split("## Current picks", 1)[-1].split("## Results log", 1)[0]
    for ln in after.splitlines():
        s = ln.strip().lstrip("- ").strip()
        if s.startswith("|") or not s:
            continue
        if s.startswith("Dropped:"):
            first, _, rest = s.partition(". ")
            items = re.sub(r"\([^)]*\)", "", first[len("Dropped:"):])
            for it in items.split(","):
                for rx, crx in VERDICT_RULES:
                    if re.search(rx, it):
                        put(crx, "dropped", "", "dropped per MODEL-SCORECARD")
                        break
            s = rest
        for sent in re.split(r"(?<=[.;])\s+", s):
            for rx, crx in VERDICT_RULES:
                if re.search(rx, sent):
                    if re.search(r"dropped", sent, re.I):
                        put(crx, "dropped", "", sent)
                    elif re.search(r"pick|leads|candidate|partner", sent, re.I):
                        put(crx, "pick", "mid tier", sent)
                    break
    return list(out.values())


# ---------------------------------------------------------------- reading back for the page
def rows(db, sql, *a):
    c = db.execute(sql, a)
    cols = [x[0] for x in c.description]
    return [dict(zip(cols, r)) for r in c.fetchall()]


def area_scores(qrows: list[dict]) -> dict:
    """{(conf, tag): {area: mean score}} using the areas of evals/bin/report.py"""
    by: dict = {}
    for r in qrows:
        by.setdefault((r["conf"], r["tag"]), {})[r["task"]] = r["score"]
    out = {}
    for k, tasks in by.items():
        out[k] = {}
        for a, ts in AREAS.items():
            v = [tasks[t] for t in ts if t in tasks]
            out[k][a] = sum(v) / len(v) if v else None
    return out


def task_means(qrows: list[dict]) -> dict:
    """{(conf, tag): (mean over all scored tasks, number of tasks)}; the scorecard's "mean"."""
    by: dict = {}
    for r in qrows:
        by.setdefault((r["conf"], r["tag"]), []).append(r["score"])
    return {k: (sum(v) / len(v), len(v)) for k, v in by.items()}


# ---------------------------------------------------------------- SVG helpers
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#7A6BD6", "#8C8C00", "#555555", "#B5651D"]
E = html.escape


def short(conf: str) -> str:
    return conf.replace("ladder-", "")


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 6))
        t += step
    return out


def scatter_svg(pts: list[dict]) -> str:
    W, H, L, R, T, B = 900, 520, 56, 20, 16, 48
    if not pts:
        return "<p>No models have both quality and speed yet.</p>"
    xmax = max(p["x"] for p in pts) * 1.08
    xmax = max(xmax, 40)
    ymin = max(0, math.floor((min(p["y"] for p in pts) - 5) / 10) * 10)
    ymax = 100

    def X(v): return L + (v / xmax) * (W - L - R)
    def Y(v): return T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Quality against decode speed" class="chart">']
    for t in nice_ticks(ymin, ymax):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/><text x="{L-8}" y="{Y(t)+4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    for t in nice_ticks(0, xmax):
        s.append(f'<line y1="{T}" y2="{H-B}" x1="{X(t):.1f}" x2="{X(t):.1f}" class="grid"/><text x="{X(t):.1f}" y="{H-B+16}" class="tick" text-anchor="middle">{t:g}</text>')
    s.append(f'<text x="{(L+W-R)/2}" y="{H-8}" class="axis" text-anchor="middle">decode speed, tokens per second (at 4K prompt, higher is faster)</text>')
    s.append(f'<text transform="translate(14 {(T+H-B)/2}) rotate(-90)" class="axis" text-anchor="middle">quality mean, % (greedy, mean of all tasks)</text>')
    s.append(f'<line x1="{X(25):.1f}" x2="{X(25):.1f}" y1="{T}" y2="{H-B}" class="speedline"/><text x="{X(25)+4:.1f}" y="{T+12}" class="tick">25 tok/s (mid-tier speed line)</text>')
    placed: list[tuple] = []
    for p in sorted(pts, key=lambda p: -p["y"]):
        cx, cy = X(p["x"]), Y(p["y"])
        col = {"pick": "var(--c-pick)", "candidate": "var(--c-cand)", "dropped": "var(--c-drop)"}.get(p["verdict"], "var(--c-none)")
        dash = ' stroke-dasharray="3 2"' if p["spilled"] else ""
        shape = (f'<rect x="{cx-5:.1f}" y="{cy-5:.1f}" width="10" height="10" fill="{col}" class="pt"{dash}/>' if p["two"]
                 else f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" class="pt"{dash}/>')
        label = p["label"]
        w = 5.6 * len(label)
        for dx, dy, anchor in ((8, 4, "start"), (-8, 4, "end"), (0, -9, "middle"), (0, 17, "middle"), (8, -8, "start"), (-8, -8, "end"), (8, 14, "start"), (-8, 14, "end")):
            lx = cx + dx
            x0 = lx if anchor == "start" else lx - w if anchor == "end" else lx - w / 2
            box = (x0, cy + dy - 10, x0 + w, cy + dy + 3)
            if x0 < 2 or x0 + w > W - 2:
                continue
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                placed.append(box)
                s.append(f'<text x="{lx:.1f}" y="{cy+dy:.1f}" class="lbl" text-anchor="{anchor}">{E(label)}</text>')
                break
        s.append(f'<g><title>{E(p["tip"])}</title>{shape}</g>')
    # legend
    lx = L + 8
    ly = H - B - 8
    leg = [("pick", "var(--c-pick)"), ("candidate", "var(--c-cand)"), ("dropped", "var(--c-drop)"), ("no verdict", "var(--c-none)")]
    items = "".join(f'<circle cx="{lx + i*92:.0f}" cy="{ly-4}" r="5" fill="{c}"/><text x="{lx + i*92 + 9:.0f}" y="{ly}" class="tick">{n}</text>' for i, (n, c) in enumerate(leg))
    s.append(items)
    s.append(f'<rect x="{lx+370}" y="{ly-9}" width="10" height="10" fill="var(--c-none)"/><text x="{lx+385}" y="{ly}" class="tick">square = two cards</text>')
    s.append(f'<circle cx="{lx+500}" cy="{ly-4}" r="5" fill="none" stroke="currentColor" stroke-dasharray="3 2"/><text x="{lx+509}" y="{ly}" class="tick">dashed = spilled</text>')
    s.append("</svg>")
    return "".join(s)


def bars_svg(picks: list[dict]) -> str:
    cats = list(AREAS)
    picks = [p for p in picks if any(p["areas"].get(a) is not None for a in cats)]
    if not picks:
        return "<p>No picks with quality scores yet.</p>"
    W, H, L, R, T, B = 900, 360, 44, 10, 14, 60
    gw = (W - L - R) / len(cats)
    bw = min(26, (gw - 14) / len(picks))

    def Y(v): return T + (1 - v / 100) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Per-category scores for picks" class="chart">']
    for t in (0, 20, 40, 60, 80, 100):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/><text x="{L-6}" y="{Y(t)+4:.1f}" class="tick" text-anchor="end">{t}</text>')
    for ci, c in enumerate(cats):
        x0 = L + ci * gw + (gw - bw * len(picks)) / 2
        for pi, p in enumerate(picks):
            v = p["areas"].get(c)
            if v is None:
                continue
            x = x0 + pi * bw
            s.append(f'<g><title>{E(p["label"])} {E(c)}: {v:.1f}</title><rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw-2:.1f}" height="{Y(0)-Y(v):.1f}" fill="{PALETTE[pi % len(PALETTE)]}"/></g>')
        s.append(f'<text x="{L + ci*gw + gw/2:.1f}" y="{H-B+18}" class="axis" text-anchor="middle">{E(c)}</text>')
    lx = L
    for pi, p in enumerate(picks):
        col, row = pi % 4, pi // 4
        s.append(f'<rect x="{lx + col*215}" y="{H-26+row*0}" width="10" height="10" fill="{PALETTE[pi % len(PALETTE)]}" transform="translate(0 {row*14-14})"/>'
                 f'<text x="{lx + col*215 + 14}" y="{H-17+row*14-14}" class="tick">{E(p["label"])}</text>')
    s.append("</svg>")
    return "".join(s)


def lines_svg(picks: list[dict], key: str, title: str, unit: str, logy=False) -> str:
    W, H, L, R, T, B = 290, 250, 44, 8, 22, 40
    ser = [(p, [(sp["prompt_tokens"], sp[key]) for sp in p["speed"] if sp.get(key) is not None]) for p in picks]
    ser = [(p, pts) for p, pts in ser if pts]
    if not ser:
        return ""
    xs = sorted({x for _, pts in ser for x, _ in pts})
    xmin, xmax = min(xs), max(xs)
    ymax = max(y for _, pts in ser for _, y in pts) * 1.08

    def X(v): return L + (math.log(v) - math.log(xmin)) / (math.log(xmax) - math.log(xmin) or 1) * (W - L - R)
    def Y(v): return T + (1 - v / ymax) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}" class="chart small"><text x="{L}" y="13" class="axis">{E(title)}</text>']
    for t in nice_ticks(0, ymax, 4):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/><text x="{L-5}" y="{Y(t)+4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    for x in xs:
        s.append(f'<text x="{X(x):.1f}" y="{H-B+14}" class="tick" text-anchor="middle">{x/1000:.1f}K</text>')
    s.append(f'<text x="{(L+W-R)/2}" y="{H-6}" class="tick" text-anchor="middle">prompt tokens ({E(unit)})</text>')
    for i, (p, pts) in enumerate(ser):
        col = PALETTE[picks.index(p) % len(PALETTE)]
        pts = sorted(pts)
        path = " ".join(f'{"M" if j == 0 else "L"}{X(x):.1f},{Y(y):.1f}' for j, (x, y) in enumerate(pts))
        s.append(f'<g><title>{E(p["label"])}</title><path d="{path}" fill="none" stroke="{col}" stroke-width="2"/>'
                 + "".join(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{col}"/>' for x, y in pts) + "</g>")
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- page
CSS = """
:root{--bg:#fff;--fg:#1d2026;--mut:#5d6470;--grid:#e3e6ea;--card:#f6f7f9;--line:#d5d9de;--c-pick:#0072B2;--c-cand:#E69F00;--c-drop:#9aa0a8;--c-none:#CC79A7;--warn:#a14a00}
@media (prefers-color-scheme:dark){:root{--bg:#14171b;--fg:#e6e8eb;--mut:#9aa2ad;--grid:#2a2f36;--card:#1b1f24;--line:#303640;--c-pick:#56B4E9;--c-cand:#F0B63A;--c-drop:#737a84;--c-none:#E39BC3;--warn:#f0b36a}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 8px}
.sub{color:var(--mut);margin:0 0 14px}
.chart{width:100%;height:auto;color:var(--fg)}.chart.small{width:32%;min-width:260px}
.grid{stroke:var(--grid);stroke-width:1}.tick{fill:var(--mut);font-size:11px}.axis{fill:var(--fg);font-size:12px}.lbl{fill:var(--fg);font-size:10.5px}
.speedline{stroke:var(--fg);stroke-dasharray:6 4;stroke-width:1.2;opacity:.65}.pt{stroke:var(--bg);stroke-width:1.2}
.pt[stroke-dasharray]{stroke:var(--fg)}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:var(--card);cursor:pointer;position:sticky;top:0;user-select:none}th:after{content:" \\2195";color:var(--mut);font-size:10px}
td:first-child,th:first-child,td.l,th.l{text-align:left}tr:hover td{background:var(--card)}
.tag{display:inline-block;padding:0 6px;border-radius:9px;font-size:11px;border:1px solid var(--line)}
.pick{color:var(--c-pick);border-color:var(--c-pick)}.candidate{color:var(--c-cand);border-color:var(--c-cand)}.dropped{color:var(--c-drop)}
.sp{color:var(--warn)}.mut{color:var(--mut)}.row{display:flex;flex-wrap:wrap;gap:6px}
.foot{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 16px}.foot li{margin:4px 0}
code{font-size:12px}
"""

JS = """
document.querySelectorAll('table.sortable').forEach(function(t){var h=t.tHead.rows[0].cells;
for(var i=0;i<h.length;i++)(function(i){h[i].addEventListener('click',function(){
var b=t.tBodies[0],r=[].slice.call(b.rows),d=h[i].dataset.dir==='1'?-1:1;h[i].dataset.dir=d===1?'1':'-1';
r.sort(function(a,c){var x=a.cells[i].dataset.v,y=c.cells[i].dataset.v;if(x===undefined||x==='')return 1;if(y===undefined||y==='')return -1;
var nx=parseFloat(x),ny=parseFloat(y);if(!isNaN(nx)&&!isNaN(ny))return (nx-ny)*d;return x.localeCompare(y)*d;});
r.forEach(function(x){b.appendChild(x)});});})(i);});
"""


def f1(v, d=1):
    return "" if v is None else f"{v:.{d}f}"


def build_page(db: sqlite3.Connection, extra: dict) -> str:
    models = rows(db, "SELECT * FROM models ORDER BY conf")
    qrows = rows(db, "SELECT * FROM quality")
    ar = area_scores(qrows)
    tm = task_means(qrows)
    speed = rows(db, "SELECT * FROM speed")
    ctx = rows(db, "SELECT * FROM context")
    mtp = rows(db, "SELECT * FROM mtp")
    ver = {r["conf"]: r for r in rows(db, "SELECT * FROM verdict")}
    runs = rows(db, "SELECT * FROM runs")
    built = rows(db, "SELECT v FROM meta WHERE k='built_utc'")[0]["v"]

    by_conf = {}
    for m in models:
        c = m["conf"]
        sp = sorted([s for s in speed if s["conf"] == c], key=lambda s: s["prompt_tokens"] or 0)
        trun = next((r for r in runs if r["conf"] == c and r["step"] == "timing"), None)
        anyrun = trun or next((r for r in runs if r["conf"] == c), None)
        cx = {x["size"]: x for x in ctx if x["conf"] == c}
        g = ar.get((c, "greedy"))
        cd = ar.get((c, "card"))
        near4k = min(sp, key=lambda s: abs((s["prompt_tokens"] or 0) - 4096)) if sp else None
        near1k = sp[0] if sp else None
        mt = [x for x in mtp if x["conf"] == c and x["temp"] == "0"]
        best_mtp = max(mt, key=lambda x: x["gain_pct"]) if mt else None
        v = ver.get(c)
        by_conf[c] = dict(m=m, label=short(c), greedy=g, card=cd, qg=(tm.get((c, "greedy")) or (None, 0))[0], qc=(tm.get((c, "card")) or (None, 0))[0], speed=sp, near4k=near4k, near1k=near1k,
                          ctx=cx, mtp=best_mtp, ver=v, run=anyrun, areas=g or {},
                          spilled=bool(trun and trun["spilled"]) or any(x["kv_location"] == "ram" for x in cx.values()),
                          two=bool(anyrun and "gpu0+gpu1" in anyrun["devices"]),
                          verdict=v["kind"] if v else "")
        by_conf[c]["partial"] = bool(g) and tm[(c, "greedy")][1] < 9

    # ---- table
    cols = [("model", "l"), ("verdict", "l"), ("quality greedy", ""), ("quality card", ""), ("decode tok/s (4K)", ""), ("prefill tok/s (4K)", ""),
            ("TTFA 4K s", ""), ("128K pass", ""), ("native-ctx pass", ""), ("MTP best gain %", ""), ("size GB", ""), ("devices", "l"), ("native ctx", "")]
    th = "".join(f'<th class="{c}">{E(n)}</th>' for n, c in cols)
    body = []
    order = sorted(by_conf.values(), key=lambda b: (b["m"]["kind"] != "model", -(b["qg"] or -1), b["label"]))
    for b in order:
        m = b["m"]
        n4 = b["near4k"]
        spl = b["spilled"]
        v = b["ver"]
        vt = f'<span class="tag {v["kind"]}" title="{E(v["note"] or "")}">{E(v["kind"])}{(": " + E(v["tier"])) if v["tier"] else ""}</span>' if v else ""
        c128 = b["ctx"].get(131072)
        nat = m["native_ctx"]
        cnat = b["ctx"].get(nat) if nat else None

        def pf(x):
            if not x:
                return '<td data-v=""></td>'
            tx = f'{"pass" if x["pass"] else "fail"} {x["recalled"]}/{x["needles"]}'
            return f'<td data-v="{x["pass"]}" title="{E(x["reason"] or "")}">{tx}{" (ram)" if x["kv_location"] == "ram" else ""}</td>'
        q = (lambda v, part: f'<td data-v="{f1(v)}">{f1(v)}{"*" if part and v is not None else ""}</td>')
        mt = b["mtp"]
        dev = b["run"]["devices"] if b["run"] else ""
        devhtml = E(dev.replace("+ram", "")) + (' <span class="sp" title="weights spilled to system RAM">spilled</span>' if "+ram" in dev or spl else "")
        body.append(
            f'<tr><td data-v="{E(b["label"])}" title="{E(m["comment"])}">{E(b["label"])}{" <span class=mut>(engine test)</span>" if m["kind"] != "model" else ""}</td>'
            f'<td data-v="{E(v["kind"]) if v else ""}">{vt}</td>'
            + q(b["qg"], b["partial"]) + q(b["qc"], False)
            + f'<td data-v="{f1(n4["decode_tps"]) if n4 else ""}">{f1(n4["decode_tps"]) if n4 else ""}{" <span class=sp>spilled</span>" if spl and n4 else ""}</td>'
            + f'<td data-v="{f1(n4["prefill_tps"], 0) if n4 else ""}">{f1(n4["prefill_tps"], 0) if n4 else ""}</td>'
            + f'<td data-v="{f1(n4["ttfa_s"]) if n4 else ""}">{f1(n4["ttfa_s"]) if n4 else ""}</td>'
            + pf(c128) + pf(cnat if nat != 131072 else None)
            + (f'<td data-v="{mt["gain_pct"]}">+{mt["gain_pct"]:.0f} (d{mt["depth"]}{"" if mt["exact"] else ", text differs"})</td>' if mt else '<td data-v=""></td>')
            + f'<td data-v="{m["file_gb"] or ""}">{f1(m["file_gb"], 1)}</td><td class="l" data-v="{E(dev)}">{devhtml}</td>'
            + f'<td data-v="{nat or ""}">{(str(nat // 1024) + "K") if nat else ""}</td></tr>')
    table = f'<div class="wrap"><table class="sortable"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'

    # ---- scatter
    pts = []
    for b in by_conf.values():
        if b["m"]["kind"] != "model" or b["qg"] is None or not b["near4k"]:
            continue
        pts.append(dict(x=b["near4k"]["decode_tps"], y=b["qg"], label=b["label"], verdict=b["verdict"], spilled=b["spilled"], two=b["two"],
                        tip=f'{b["label"]}: quality {b["qg"]:.1f}, decode {b["near4k"]["decode_tps"]:.1f} tok/s, {b["m"]["file_gb"]} GB, '
                            f'{b["run"]["devices"] if b["run"] else ""}{"; " + b["ver"]["tier"] if b["ver"] and b["ver"]["tier"] else ""}'))
    scat = scatter_svg(pts)

    picks = sorted([b for b in by_conf.values() if b["verdict"] in ("pick",) and b["greedy"]], key=lambda b: -(b["qg"] or 0))
    bars = bars_svg(picks)
    spicks = [b for b in sorted(by_conf.values(), key=lambda b: -(b["qg"] or 0)) if b["verdict"] == "pick" and b["speed"]]
    lines = (lines_svg(spicks, "decode_tps", "Decode tok/s", "median of 3") + lines_svg(spicks, "prefill_tps", "Prefill tok/s", "cold prompt")
             + lines_svg(spicks, "ttfa_s", "First answer, seconds", "cold prompt"))
    plegend = "".join(f'<span class="tag" style="border-color:{PALETTE[i % len(PALETTE)]}"><b style="color:{PALETTE[i % len(PALETTE)]}">&#9632;</b> {E(b["label"])}</span>' for i, b in enumerate(spicks))

    mbl = extra.get("mbl") or []
    eng = "; ".join(f'{E(x["model"][:40])}: {x["tg"]} tok/s decode, {x["pp"]} prefill ({E(str(x["image"]))})' for x in mbl[:3] if x.get("tg"))
    imgs = sorted({r["engine_image"] for r in runs if r["engine_image"]})
    nrow = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("models", "runs", "quality", "speed", "context", "mtp", "verdict")}
    notes = json.loads(db.execute("SELECT v FROM meta WHERE k='notes'").fetchone()[0])

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MS02 model database</title><style>{CSS}</style></head><body><main>
<h1>MS02 model database</h1>
<p class="sub">Every model tested on MS02 (2 x Intel Arc Pro B50, 16 GB each, plus system RAM). Built {E(built)} by <code>modeldb.py</code>, no AI involved. {nrow["models"]} configs, {nrow["quality"]} quality scores, {nrow["speed"]} speed points.</p>

<h2>All models</h2>
<p class="sub">Click a column to sort. * = mean over fewer than the 9 greedy tasks. Hover a model for its conf line, a verdict for the scorecard note. Blank means not measured yet.</p>
{table}

<h2>Quality against speed</h2>
<p class="sub">Up and to the right is better. The dashed line is the 25 tok/s mid-tier speed line. Greedy quality, decode speed at the 4K prompt.</p>
{scat}

<h2>Per-category quality of the picks</h2>
<p class="sub">Greedy runs. Knowledge = MMLU-Pro and GPQA; math; code = HumanEval, MBPP; tools/agentic = tool-using math and code; instructions = IFEval.</p>
{bars}

<h2>Speed against prompt length (picks)</h2>
<p class="sub">Cold prompts at about 1K, 4K and 14K tokens, no reasoning.</p>
<div class="row">{plegend}</div>
<div class="row">{lines}</div>

<h2>Methodology</h2>
<ul class="foot">
<li><b>Hardware and engine.</b> MS02 with two Intel Arc Pro B50 cards (GPU0 on a Gen5 x8 link, GPU1 on a Gen4 x4 link), llama.cpp via SYCL. Engine images seen in the runs: {E(", ".join(imgs)) or "none"}. {("Engine measured bests (autoengine rules.json): " + eng + ".") if eng else ""}</li>
<li><b>Quality.</b> Small fixed subsets: <b>n = 8 to 15 per task</b>, so a single task is about &plusmn;5 points or worse and the mean of all areas is roughly &plusmn;2 to 5. Greedy = temperature 0, thinking off, one slot (tag ladder-p1). Card = model-card sampling with thinking on (ladder-p1card, only run for the slow models). The knowledge-100 re-run (ladder-know100, n = 100) is kept in the database only. Quality mean = plain mean of all scored tasks (9 in the greedy suite, the figure the scorecard quotes); * marks a mean over fewer tasks. Area bars use the five areas of evals/bin/report.py.</li>
<li><b>Speed.</b> Cold prompts (cache off), median of 3, max 2048 tokens. Decode and prefill come from the server's own timings; TTFA is the first visible answer token.</li>
<li><b>Cards.</b> Circles = one card (GPU1). Squares = two cards (GPU0 + GPU1, layer split unless noted). A dashed outline and the word <span class="sp">spilled</span> mark runs where weights do not fit in video memory and part lives in system RAM, so those speeds are lower than a model that fits. Spilled is inferred: a fit/offload flag plus a file larger than the cards can hold (about {VRAM_GB} GB per card), or the context test reporting the KV cache in RAM.</li>
<li><b>Context.</b> 128K pass = needle test at 131072 tokens, 9 of 10 needles needed. Native-ctx pass is the model's own maximum when it is not 128K.</li>
<li><b>MTP.</b> Best greedy draft-depth gain over no drafting; "text differs" means the generated text was not identical to the no-draft run (quality with drafting is not scored).</li>
<li><b>Verdicts</b> come from the curated MODEL-SCORECARD.md and are matched by rules in modeldb.py; models without a rule show no verdict.</li>
<li>Rows tagged (engine test) are the Vulkan engine comparison on the production Gemma file and have no quality score.</li>
{("<li><b>Build notes.</b> " + E("; ".join(notes[:8])) + "</li>") if notes else ""}
</ul>
<script>{JS}</script></main></body></html>"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "modeldb.sqlite.tmp"
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    extra = build(db)
    page = build_page(db, extra)
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("models", "runs", "quality", "speed", "context", "mtp", "verdict")}
    db.close()
    os.replace(tmp, OUT / "modeldb.sqlite")
    (OUT / "index.html.tmp").write_text(page)
    os.replace(OUT / "index.html.tmp", OUT / "index.html")
    print("modeldb:", json.dumps(counts), f"notes={len(NOTES)}")
    for n in NOTES[:10]:
        print("  note:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
