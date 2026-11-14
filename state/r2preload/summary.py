"""r2-preload job summary: per run the load split, preload secs, speed, quality identity; then the gate per pair."""
import glob, hashlib, json, os, sys
sys.path.insert(0, ".")
from ae import c1

def h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:12] if x else None

out = {}
for step in sys.argv[1:]:
    d = f"state/iterations/{step}"
    rows = []
    for p in sorted(glob.glob(f"{d}/*.[AB][12].json")):
        r = json.load(open(p))
        cold = dict(r.get("cold") or {})
        cold.pop("requests", None)
        pre = (r.get("pre_state") or {}).get("out") or ""
        f = pre.split("preload-out ", 1)[1].split()[0] if "preload-out " in pre else None
        bg = open(f).read() if f and os.path.exists(f) else ""
        c1r = r.get("c1") or {}
        rows.append({"run": r.get("abab_run"), "t_load_s": cold.get("t_load_s"), "load_timing": cold.get("load_timing"), "load_order": c1.load_order(cold),
                     "t_healthy_s": r.get("load_s"), "t_preload_s": c1.preload_secs(bg), "t_prewarm_s": c1.prewarm_secs(bg),
                     "tg": r.get("tg"), "tg_4k": r.get("tg_4k"), "pp": r.get("pp"),
                     "smoke": (r.get("smoke") or {}).get("score"), "g2_texts": h(r.get("g2_texts")),
                     "g1_text": h(r.get("g1_text")), "acc": r.get("draft_acceptance"),
                     "load_max": c1r.get("load_max_window"), "noisy": c1r.get("noisy"), "c1": c1.summary_line(c1r),
                     "error": r.get("error")})
    by = {x["run"]: x for x in rows}
    ratios = [round(by[f"B{i}"]["t_load_s"] / by[f"A{i}"]["t_load_s"], 3)
              if by.get(f"A{i}", {}).get("t_load_s") and by.get(f"B{i}", {}).get("t_load_s") else None for i in (1, 2)]
    orders = [x["load_order"] for x in rows if x["load_order"]]
    order_ok = bool(orders) and all(o == sorted(o, key=str.encode) for o in orders)   # draft's lines dedupe into the main's
    ident = {k: len({x[k] for x in rows}) == 1 for k in ("g2_texts", "g1_text")}
    out[step] = {"rows": rows, "load_ratio_B_over_A": ratios,
                 "gate_load": all(x is not None and x <= 0.5 for x in ratios), "identical": ident, "loader_order": orders[0] if orders else None, "loader_order_ok": order_ok}
    json.dump(out[step], open(f"{d}/r2pre-summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
