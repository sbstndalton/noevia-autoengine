# Token-level agreement of every arm against its image's MTP-off arm (<img>-n0), plus a speed/acceptance table.
import glob, json, os, sys
out = sys.argv[1]
def toks(f):
    try: return json.load(open(f))["tokens"]
    except Exception: return None
rows = {}
for f in sorted(glob.glob(os.path.join(out, "*-*.json"))):
    tag, n = os.path.basename(f)[:-5].rsplit("-", 1)
    try: d = json.load(open(f)); t = d.get("timings", {})
    except Exception: continue
    rows.setdefault(tag, {})[n] = (t.get("predicted_per_second", 0), t.get("draft_n", 0), t.get("draft_n_accepted", 0), toks(f[:-5] + ".tok"))
for tag in sorted(rows):
    img = tag.rsplit("-n", 1)[0]; base = rows.get(img + "-n0", {})
    tps = [v[0] for v in rows[tag].values()]; dn = sum(v[1] for v in rows[tag].values()); da = sum(v[2] for v in rows[tag].values())
    match = []
    for n, v in sorted(rows[tag].items()):
        b = base.get(n, (0, 0, 0, None))[3]; a = v[3]
        if a is None or b is None: match.append("p%s:?" % n); continue
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
        match.append("p%s:%d/%d%s" % (n, k, len(a), "=" if a == b else ""))
    print("%-8s decode_tps mean=%.2f [%s] acc=%s/%s (%s) match_vs_off %s" % (tag, sum(tps)/max(1, len(tps)),
          " ".join("%.2f" % x for x in tps), da, dn, ("%.3f" % (da/dn)) if dn else "-", " ".join(match)))
