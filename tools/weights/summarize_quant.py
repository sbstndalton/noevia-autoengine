#!/usr/bin/env python3
"""Summarise quant_error.py output (JSONL shards) and propose a mixed-bit allocation at equal bytes.
usage: summarize_quant.py OUT.json shard1.jsonl [...]
Model: abs weight-noise energy of a tensor E = relmse * sum(w^2) (the noise power that enters the residual stream, activation
importance NOT included: a calibration/imatrix pass is needed to weight it). Predicted relmse at another type = class mean for that type
times the tensor's own factor (its relmse / mean relmse of its current type). Greedy upgrade/downgrade at a fixed total byte budget."""
import sys, json, re, collections
import numpy as np

recs = {}
for fn in sys.argv[2:]:
    for l in open(fn):
        r = json.loads(l); recs[r["name"]] = r
R = list(recs.values())
BPW = {"Q3_K": 3.4375, "IQ3_S": 3.4375, "IQ4_XS": 4.25, "IQ4_NL": 4.5, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5}
LADDER = ["Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
def cls(n): return re.sub(r"blk\.\d+\.", "blk.N.", n)
def layer(n):
    m = re.match(r"blk\.(\d+)\.", n); return int(m.group(1)) if m else -1
out = {"n_tensors": len(R)}
# per type mean relmse (parameter-weighted)
bt = collections.defaultdict(lambda: [0.0, 0.0])
for r in R:
    p = r["n_in"] * r["n_out"]; bt[r["type"]][0] += r["relmse"] * p; bt[r["type"]][1] += p
tm = {k: v[0] / v[1] for k, v in bt.items()}
out["type_mean_relmse"] = tm; out["type_mean_rel_rmse"] = {k: v ** 0.5 for k, v in tm.items()}
print("param-weighted rel RMSE by type vs Q8_0:", {k: round(v ** 0.5, 4) for k, v in tm.items()})
# per class
bc = collections.defaultdict(list)
for r in R: bc[cls(r["name"])].append(r)
rows = []
for c, rs in bc.items():
    E = sum(x["relmse"] * x["ref_rms"] ** 2 * x["n_in"] * x["n_out"] for x in rs)
    rows.append(dict(cls=c, n=len(rs), gib=sum(x["bytes"] for x in rs) / 2**30, bpw=8 * sum(x["bytes"] for x in rs) / sum(x["n_in"] * x["n_out"] for x in rs),
                     types=dict(collections.Counter(x["type"] for x in rs)), mean_rel_rmse=float(np.mean([x["rel_rmse"] for x in rs])),
                     max_rel_rmse=float(max(x["rel_rmse"] for x in rs)), noise_energy=E, mean_max_over_rms=float(np.mean([x["max_over_rms"] for x in rs])),
                     mean_top1pct_channel_energy=float(np.mean([x["top1pct_in_channels_energy_share"] for x in rs])),
                     mean_chan_ratio=float(np.mean([x["max_over_median_channel_rms"] for x in rs]))))
rows.sort(key=lambda x: -x["noise_energy"])
tot = sum(x["noise_energy"] for x in rows)
for x in rows: x["noise_share"] = x["noise_energy"] / tot
out["classes"] = rows
print("%-30s %3s %6s %5s %8s %8s %6s %7s %6s" % ("class", "n", "GiB", "bpw", "meanRMSE", "maxRMSE", "noise%", "max/rms", "top1%ch"))
for x in rows: print("%-30s %3d %6.2f %5.2f %8.4f %8.4f %5.1f%% %7.1f %6.3f" % (x["cls"], x["n"], x["gib"], x["bpw"], x["mean_rel_rmse"], x["max_rel_rmse"], 100 * x["noise_share"], x["mean_max_over_rms"], x["mean_top1pct_channel_energy"]))
# outliers
big = sorted(R, key=lambda r: -r["max_over_rms"])[:12]
out["highest_max_over_rms"] = [(r["name"], r["type"], round(r["max_over_rms"], 1), round(r["rel_rmse"], 4)) for r in big]
chn = sorted(R, key=lambda r: -r["max_over_median_channel_rms"])[:12]
out["strongest_outlier_channels"] = [(r["name"], r["type"], round(r["max_over_median_channel_rms"], 1), round(r["top1pct_in_channels_energy_share"], 3), round(r["err_share_in_top1pct_channels"], 3)) for r in chn]
print("\nhighest max/rms:", out["highest_max_over_rms"][:6]); print("strongest outlier input channels (max/median channel rms, top1% energy share, err share):", out["strongest_outlier_channels"][:8])
# per-layer: residual writers' Frobenius norm and noise
wl = collections.defaultdict(lambda: {"write_norm2": 0.0, "noise": 0.0, "bytes": 0})
for r in R:
    l = layer(r["name"])
    if l < 0: continue
    e = r["relmse"] * r["ref_rms"] ** 2 * r["n_in"] * r["n_out"]
    wl[l]["noise"] += e; wl[l]["bytes"] += r["bytes"]
    if re.search(r"(ffn_down|attn_output|ssm_out)\.weight$", r["name"]): wl[l]["write_norm2"] += r["ref_rms"] ** 2 * r["n_in"] * r["n_out"]
out["per_layer"] = {l: dict(write_fro=v["write_norm2"] ** 0.5, noise=v["noise"], gib=v["bytes"] / 2**30) for l, v in sorted(wl.items())}
wf = np.array([out["per_layer"][l]["write_fro"] for l in sorted(wl)])
print("\nresidual-writer Frobenius norm per layer: min %.1f median %.1f max %.1f; lowest layers %s" % (wf.min(), np.median(wf), wf.max(), [int(sorted(wl)[i]) for i in np.argsort(wf)[:8]]))
# greedy allocation at equal bytes
items = []
for r in R:
    if r["type"] not in BPW or r["type"] == "Q8_0": continue
    p = r["n_in"] * r["n_out"]; sumsq = r["ref_rms"] ** 2 * p
    f = r["relmse"] / tm[r["type"]]
    opts = {t: (tm[t] * f if t in tm else None) for t in LADDER}
    # types never observed as targets: extrapolate by 4x error per 2 bits (Q4 -> Q6 ~ /4), Q8_0 ~ 0
    opts["Q8_0"] = 0.0
    for t in LADDER:
        if opts[t] is None:
            opts[t] = tm["Q4_K"] * f * 2.0 ** (-(BPW[t] - 4.5) * 1.0) if t != "Q3_K" else tm["Q4_K"] * f * 4.0
    items.append(dict(name=r["name"], cur=r["type"], p=p, sumsq=sumsq, opts=opts, bytes=r["bytes"]))
def E_of(it, t): return it["opts"][t] * it["sumsq"]
def B_of(it, t): return it["p"] * BPW[t] / 8
# the type each tensor is at now must map onto the ladder for the model; IQ types are treated as the nearest ladder entry
near = {"IQ3_S": "Q3_K", "IQ4_XS": "Q4_K", "IQ4_NL": "Q4_K"}
for it in items: it["cur_l"] = near.get(it["cur"], it["cur"]); it["opts"][it["cur_l"]] = (recs[it["name"]]["relmse"])
cur_B = sum(B_of(it, it["cur_l"]) for it in items); cur_E = sum(E_of(it, it["cur_l"]) for it in items)
state = {it["name"]: "Q3_K" for it in items}
Bnow = sum(B_of(it, "Q3_K") for it in items)
import heapq
def step_gain(it, t):
    i = LADDER.index(t)
    if i + 1 >= len(LADDER): return None
    n = LADDER[i + 1]; dE = E_of(it, t) - E_of(it, n); dB = B_of(it, n) - B_of(it, t)
    return dE / dB, n, dB
h = []
for it in items:
    g = step_gain(it, "Q3_K")
    heapq.heappush(h, (-g[0], it["name"], g[1], g[2]))
by = {it["name"]: it for it in items}
while h and Bnow < cur_B:
    _, nm, n, dB = heapq.heappop(h)
    if Bnow + dB > cur_B * 1.0005: continue
    state[nm] = n; Bnow += dB
    g = step_gain(by[nm], n)
    if g: heapq.heappush(h, (-g[0], nm, g[1], g[2]))
new_E = sum(E_of(it, state[it["name"]]) for it in items)
ch = [(it["name"], it["cur"], state[it["name"]]) for it in items if (near.get(it["cur"], it["cur"]) != state[it["name"]])]
out["alloc"] = dict(bytes_now_GiB=cur_B / 2**30, bytes_new_GiB=Bnow / 2**30, noise_now=cur_E, noise_new=new_E, noise_reduction_pct=100 * (1 - new_E / cur_E), n_changed=len(ch),
                    upgrades=sum(1 for _, a, b in ch if BPW[b] > BPW[near.get(a, a)]), downgrades=sum(1 for _, a, b in ch if BPW[b] < BPW[near.get(a, a)]))
cc = collections.Counter()
for n, a, b in ch: cc[(cls(n), near.get(a, a) + "->" + b)] += 1
out["alloc_changes_by_class"] = {"%s %s" % k: v for k, v in sorted(cc.items(), key=lambda kv: -kv[1])}
print("\nGREEDY EQUAL-BYTES ALLOCATION (uniform importance): bytes %.2f -> %.2f GiB, weight-noise energy -%.1f%%, %d tensors change (%d up, %d down)" % (
    cur_B / 2**30, Bnow / 2**30, out["alloc"]["noise_reduction_pct"], len(ch), out["alloc"]["upgrades"], out["alloc"]["downgrades"]))
for k, v in list(out["alloc_changes_by_class"].items())[:20]: print("  ", k, v)
json.dump({**out, "alloc_tensor_plan": ch}, open(sys.argv[1], "w"), indent=1, default=str)
