#!/usr/bin/env python3
"""Aggregate Inspect logs into results/leaderboard-<tag>.md/.json and the SVG gallery + contact sheet.

usage: .venv/bin/python bin/report.py [TAG ...]   (default: pass1)
Reads results/runs/<TAG>/<model>/<task>/*.eval (newest per task), run.json, metrics-*.txt, server-status.json.
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.scorer import value_to_float

_to_float = value_to_float()

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

PRIMARY = {"ifeval": "final_acc"}
PAIRS = [("math", "math_tools"), ("humaneval", "humaneval_tools")]
AREAS = {
    "knowledge": ["mmlu_pro", "gpqa"],
    "math": ["math", "math_tools"],
    "code": ["humaneval", "humaneval_tools", "mbpp"],
    "tools/agentic": ["bfcl", "minifix", "math_tools", "humaneval_tools"],
    "instructions": ["ifeval"],
}


def suite_order():
    ids = []
    for line in Path("suite.conf").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ids.append(line.split("|")[1].strip())
    return ids


def metrics_file(p: Path) -> dict:
    d = {}
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"llamacpp:(\w+)\s+([0-9.eE+-]+)", line)
            if m:
                d[m.group(1)] = float(m.group(2))
    return d


def task_result(tdir: Path) -> dict | None:
    logs = sorted(tdir.glob("*.eval"), key=os.path.getmtime)
    if not logs:
        return None
    log = read_eval_log(str(logs[-1]))
    r: dict = {"log": str(logs[-1]), "status": log.status}
    tid = tdir.name
    if log.results and log.results.scores:
        sc = log.results.scores[0]
        key = PRIMARY.get(tid, "accuracy")
        if key not in sc.metrics:
            key = next(iter(sc.metrics))
        r["score"] = sc.metrics[key].value
        r["metric"] = f"{sc.name}/{key}"
        se = sc.metrics.get("stderr") or sc.metrics.get(key.replace("_acc", "_stderr"))
        r["stderr"] = se.value if se else None
    samples = log.samples or []
    # n = samples that were scored (errored samples carry no score and are not in the metric)
    r["n"] = sum(1 for s in samples if s.scores)
    r["n_total"] = len(samples)
    ps = {}
    for s in samples:
        if s.scores:
            v = next(iter(s.scores.values())).value
            # inspect's own mapping: C/I/P(=0.5)/N, bools, numbers; dict-valued scores (ifeval) are not paired
            try:
                ps[str(s.id)] = float(_to_float(v)) if not isinstance(v, (dict, list)) else 0.0
            except Exception:  # noqa: BLE001
                ps[str(s.id)] = 0.0
    r["per_sample"] = ps
    r["errors"] = sum(1 for s in samples if s.error)
    r["limit_hits"] = sum(1 for s in samples if getattr(s, "limit", None))
    r["no_answer"] = sum(1 for s in samples if s.output and not (s.output.completion or "").strip())
    out_tok = sum((u.output_tokens or 0) for s in samples for u in (s.model_usage or {}).values())
    r["out_tokens"] = out_tok
    r["reasoning_tokens"] = sum((u.reasoning_tokens or 0) for s in samples for u in (s.model_usage or {}).values())
    if log.error:
        r["error"] = log.error.message[:300]
    rj = tdir / "run.json"
    if rj.exists():
        r.update({k: v for k, v in json.loads(rj.read_text()).items() if k in ("rc", "wall_s")})
    a, b = metrics_file(tdir / "metrics-before.txt"), metrics_file(tdir / "metrics-after.txt")
    if a and b:
        dp = b.get("tokens_predicted_total", 0) - a.get("tokens_predicted_total", 0)
        ds = b.get("tokens_predicted_seconds_total", 0) - a.get("tokens_predicted_seconds_total", 0)
        pp = b.get("prompt_tokens_total", 0) - a.get("prompt_tokens_total", 0)
        ps = b.get("prompt_seconds_total", 0) - a.get("prompt_seconds_total", 0)
        r["gen_tok"] = dp
        r["gen_tps"] = dp / ds if ds > 0 else None
        r["prompt_tps"] = pp / ps if ps > 0 else None
    return r


def sanitize_svg(svg: str) -> str:
    # never let a renderer fetch anything: drop <image>, <script>, foreign hrefs, external CSS
    svg = re.sub(r"<(image|script|foreignObject)\b.*?(/>|</\1>)", "", svg, flags=re.S | re.I)
    svg = re.sub(r"""(xlink:)?href\s*=\s*(["'])(?!#).*?\2""", "", svg, flags=re.I)
    svg = re.sub(r"@import[^;]*;", "", svg)
    svg = re.sub(r"url\((?!\s*['\"]?#)[^)]*\)", "none", svg)
    return svg


def gallery(tag: str, models: list[str]) -> list[str]:
    from inspect_ai.log import read_eval_log as rel
    sys.path.insert(0, str(ROOT / "tasks"))
    from evaltasks import SVG_PROMPTS, extract_svg

    gdir = ROOT / "results" / "gallery" / tag
    gdir.mkdir(parents=True, exist_ok=True)
    rows = []
    notes = []
    for m in models:
        logs = sorted(glob.glob(f"results/runs/{tag}/{m}/svg_art/*.eval"), key=os.path.getmtime)
        if not logs:
            continue
        log = rel(logs[-1])
        by_id = {str(s.id): s for s in (log.samples or [])}
        cells = []
        for pid, _ in SVG_PROMPTS:
            s = by_id.get(pid)
            svg = extract_svg(s.output.completion) if s and s.output else None
            png = None
            if svg:
                (gdir / m).mkdir(exist_ok=True)
                (gdir / m / f"{pid}.svg").write_text(svg)
                try:
                    import cairosvg
                    pngp = gdir / m / f"{pid}.png"
                    cairosvg.svg2png(bytestring=sanitize_svg(svg).encode(), write_to=str(pngp),
                                     output_width=256, output_height=256, unsafe=False, background_color="white")
                    png = pngp
                except Exception as e:  # noqa: BLE001
                    notes.append(f"{m}/{pid}: render failed: {str(e)[:80]}")
            cells.append(png)
        rows.append((m, cells))
    if not rows:
        return notes
    from PIL import Image, ImageDraw
    W, H, LW, TH = 256, 256, 170, 28
    sheet = Image.new("RGB", (LW + W * len(SVG_PROMPTS), TH + H * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (pid, _) in enumerate(SVG_PROMPTS):
        d.text((LW + j * W + 6, 8), pid, fill="black")
    for i, (m, cells) in enumerate(rows):
        y = TH + i * H
        d.text((6, y + H // 2), m, fill="black")
        for j, png in enumerate(cells):
            x = LW + j * W
            if png:
                sheet.paste(Image.open(png).convert("RGB"), (x, y))
            else:
                d.rectangle([x + 2, y + 2, x + W - 2, y + H - 2], outline="red")
                d.text((x + 80, y + H // 2), "no valid SVG", fill="red")
            d.rectangle([x, y, x + W, y + H], outline="#cccccc")
    sheet.save(gdir / "contact-sheet.png")
    # html index
    h = ["<!doctype html><meta charset=utf-8><title>SVG gallery %s</title><table border=1 cellspacing=0><tr><th></th>" % tag]
    h += [f"<th>{html.escape(p)}</th>" for p, _ in SVG_PROMPTS] + ["</tr>"]
    for m, cells in rows:
        h.append(f"<tr><th>{html.escape(m)}</th>")
        for png in cells:
            h.append(f"<td><img src='{m}/{png.name}' width=200></td>" if png else "<td>no valid SVG</td>")
        h.append("</tr>")
    (gdir / "index.html").write_text("".join(h) + "</table>")
    return notes


def fmt(x, pct=True):
    if x is None:
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.1f}"


def main(tag: str):
    base = ROOT / "results" / "runs" / tag
    if not base.exists():
        print("no", base)
        return
    tasks = suite_order()
    models = sorted(p.name for p in base.iterdir() if p.is_dir())
    data = {}
    for m in models:
        data[m] = {"tasks": {}}
        st = base / m / "server-status.json"
        if st.exists():
            data[m]["server"] = json.loads(st.read_text())
        cfg = base / m / "server-config.txt"
        if cfg.exists():
            data[m]["config"] = cfg.read_text().strip().splitlines()[-1]
        for t in tasks:
            if (base / m / t).is_dir():
                r = task_result(base / m / t)
                if r:
                    data[m]["tasks"][t] = r
    # area scores = mean of available task scores in the area
    for m in models:
        tr = data[m]["tasks"]
        data[m]["areas"] = {a: (sum(tr[t]["score"] for t in ts if t in tr and "score" in tr[t]) /
                                max(1, sum(1 for t in ts if t in tr and "score" in tr[t])))
                            if any(t in tr and "score" in tr[t] for t in ts) else None for a, ts in AREAS.items()}
    present = [t for t in tasks if any(t in data[m]["tasks"] for m in models)]
    L = [f"# Leaderboard ({tag})", "",
         "Scores in % (n = samples scored). Temperature 0, thinking off (`--reasoning off`), one llama-server slot, "
         "fixed subsets (`--sample-shuffle 42 --limit N`). stderr in the JSON. Generated by bin/report.py.", "",
         "## Accuracy per task", "",
         "| model | " + " | ".join(present) + " |", "|---|" + "---|" * len(present)]
    for m in models:
        cells = []
        for t in present:
            r = data[m]["tasks"].get(t)
            if not r or "score" not in r:
                cells.append("-" if not r else "ERR")
            else:
                e = f" !{r['errors']}err" if r.get("errors") else ""
                cells.append(f"{fmt(r['score'])} ({r['n']}){e}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["", "## Areas (mean of task scores in the area)", "", "| model | " + " | ".join(AREAS) + " |", "|---|" + "---|" * len(AREAS)]
    def acell(m, a):
        # "*" = mean over only some of the area's tasks (others missing/errored): not comparable across models
        have = sum(1 for t in AREAS[a] if "score" in data[m]["tasks"].get(t, {}))
        want = sum(1 for t in AREAS[a] if t in present)
        return fmt(data[m]["areas"][a]) + ("*" if 0 < have < want else "")
    for m in sorted(models, key=lambda m: -sum(v or 0 for v in data[m]["areas"].values())):
        L.append(f"| {m} | " + " | ".join(acell(m, a) for a in AREAS) + " |")
    L += ["", "`*` = area mean over a subset of its tasks (some missing or errored); ranking counts a missing area as 0."]
    L += ["", "## Bare vs tools (scored on the sample ids both runs share; tools = sandboxed python tool, agent loop)", "", "| model | " +
          " | ".join(f"{a} -> {b}" for a, b in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for m in models:
        cells = []
        for a, b in PAIRS:
            ra, rb = data[m]["tasks"].get(a, {}), data[m]["tasks"].get(b, {})
            common = sorted(set(ra.get("per_sample", {})) & set(rb.get("per_sample", {})))
            if common:
                sa = sum(ra["per_sample"][i] for i in common) / len(common)
                sb = sum(rb["per_sample"][i] for i in common) / len(common)
                cells.append(f"{fmt(sa)} -> {fmt(sb)} ({100 * (sb - sa):+.1f}, n={len(common)})")
            else:
                cells.append("-")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["", "## Speed and cost", "", "| model | load s | decode tok/s (median over tasks) | prompt tok/s (median) | total wall min | generated tokens | errors | limit hits | reasoning tokens |", "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        tr = data[m]["tasks"].values()
        g = sorted(r["gen_tps"] for r in tr if r.get("gen_tps"))
        p = sorted(r["prompt_tps"] for r in tr if r.get("prompt_tps"))
        med = lambda xs: xs[len(xs) // 2] if xs else None  # noqa: E731
        L.append(f"| {m} | {data[m].get('server', {}).get('load_s', '-')} | {fmt(med(g), False)} | {fmt(med(p), False)} | "
                 f"{sum(r.get('wall_s', 0) for r in tr) / 60:.0f} | {int(sum(r.get('gen_tok', 0) for r in tr))} | "
                 f"{sum(r.get('errors', 0) for r in tr)} | {sum(r.get('limit_hits', 0) for r in tr)} | {sum(r.get('reasoning_tokens', 0) for r in tr)} |")
    L += ["", "## Failures / notes", ""]
    for m in models:
        st = data[m].get("server", {})
        if st.get("status") not in (None, "ok"):
            L.append(f"- {m}: server {st.get('status')}")
        for t, r in data[m]["tasks"].items():
            if r.get("status") != "success" or r.get("error") or r.get("rc", 0) != 0:
                L.append(f"- {m}/{t}: status={r.get('status')} rc={r.get('rc')} {r.get('error', '')}")
    notes = gallery(tag, models)
    L += [f"- {n}" for n in notes]
    L += ["", f"SVG contact sheet: results/gallery/{tag}/contact-sheet.png (index.html alongside).", ""]
    L += ["## Server configs", ""] + [f"- {m}: `{data[m].get('config', '-')}`" for m in models]
    (ROOT / "results" / f"leaderboard-{tag}.md").write_text("\n".join(L) + "\n")
    (ROOT / "results" / f"leaderboard-{tag}.json").write_text(json.dumps(data, indent=1, default=str))
    if tag == "pass1":
        (ROOT / "results" / "leaderboard.md").write_text("\n".join(L) + "\n")
        (ROOT / "results" / "leaderboard.json").write_text(json.dumps(data, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["pass1"]):
        main(t)
