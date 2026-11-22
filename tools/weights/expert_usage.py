#!/usr/bin/env python3
"""Flash-Next expert usage analysis from an AECT0001 routing trace (read-only).
Reports: per-expert skew, cold set, co-activation, temporal reuse, cross-layer predictability and a cache simulator
(static global hot pin vs whole-layer fit vs LRU) at equal VRAM bytes, using real per-expert byte sizes from the GGUF.
usage: expert_usage.py TRACE.bin GGUF... ; env OUT=result.json"""
import sys, struct, json, collections, itertools, os
from collections import OrderedDict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TRACE = sys.argv[1]; GGUF = sys.argv[2:]
NL, NE, K = 48, 512, 10


def parse(path):
    b = open(path, "rb").read(); assert b[:8] == b"AECT0001"
    at = 8; decode = True; dec = []; pre = collections.defaultdict(list); preseg = collections.defaultdict(list)
    cur = None; seg = 0; seen_dec = False
    while at < len(b):
        t = b[at]; p = at + 1
        if t == 1:
            decode = b[p + 16] != 0
            if not decode and seen_dec:
                seg += 1; seen_dec = False
            cur = None; at = p + 17
        elif t == 2:
            layer, n = struct.unpack_from("<HB", b, p)
            ids = struct.unpack_from("<%dH" % n, b, p + 3); at = p + 3 + 2 * n
            if not decode:
                continue
            seen_dec = True
            if cur is None or layer in cur:
                cur = {}; dec.append((seg, cur))
            cur[layer] = [i for i in ids if i != 0xFFFF]
        elif t == 3:
            layer, nt, k = struct.unpack_from("<HIB", b, p); tot = nt * k
            if len(b) < p + 7 + 2 * tot:
                break
            pre[layer].append(np.frombuffer(b, dtype="<u2", count=tot, offset=p + 7).reshape(nt, k)); preseg[(seg, layer)].append(pre[layer][-1]); at = p + 7 + 2 * tot
        else:
            raise SystemExit("bad tag %x" % t)
    parse.preseg = preseg
    return dec, pre


dec, pre = parse(TRACE)
T = len(dec)
R = np.full((T, NL, K), -1, np.int16)
for ti, (s, d) in enumerate(dec):
    for l, ids in d.items():
        R[ti, l, :len(ids)] = ids
print("decode tokens", T, "complete (token,layer) fraction", (R >= 0).all(2).mean())
segs = np.array([s for s, _ in dec]); print("segments(requests)", len(set(segs)), "tokens/segment median", int(np.median(np.bincount(segs))))
cnt = np.zeros((NL, NE), np.int64)
for l in range(NL):
    r = R[:, l, :]; r = r[r >= 0]; cnt[l] = np.bincount(r, minlength=NE)
pcnt = np.zeros((NL, NE), np.int64); ptok = 0
for l, arrs in pre.items():
    for a in arrs:
        pcnt[l] += np.bincount(a.ravel().astype(np.int64), minlength=NE)
        if l == 0:
            ptok += a.shape[0]
print("prefill tokens (layer0)", ptok)
out = {"decode_tokens": T, "prefill_tokens": int(ptok)}

import gguf_inventory
_, _, tensors = gguf_inventory.inv(GGUF)
eb = np.zeros(NL)
for name, ty, shape, nb in tensors:
    for key in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        if "." + key + "." in name:
            eb[int(name.split(".")[1])] += nb / NE
out["expert_bytes_mean_MB"] = float(eb.mean() / 1e6); out["layer_bytes_GiB_mean"] = float(eb.mean() * NE / 2**30)
print("expert MB per layer min/mean/max %.2f %.2f %.2f ; layer GiB %.3f" % (eb.min() / 1e6, eb.mean() / 1e6, eb.max() / 1e6, eb.mean() * NE / 2**30))

p = cnt / cnt.sum(1, keepdims=True)
ent = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(1)
srt = -np.sort(-cnt, 1); cum = srt.cumsum(1) / cnt.sum(1, keepdims=True)
top = {f: float(np.mean(cum[:, int(NE * f) - 1])) for f in (0.05, 0.1, 0.2, 0.3, 0.5)}
out["top_fraction_route_share"] = top; out["entropy_bits_mean_of_9"] = float(ent.mean())
print("route share of top x experts per layer:", {k: round(v, 3) for k, v in top.items()}, "entropy %.2f/9 bits" % ent.mean())
never = (cnt == 0); both_never = (cnt == 0) & (pcnt == 0)
out["decode_never_routed_share"] = float(never.mean()); out["decode_routed_le1_share"] = float((cnt <= 1).mean())
out["never_in_decode_or_prefill_share"] = float(both_never.mean())
out["never_decode_bytes_GiB"] = float((never * eb[:, None]).sum() / 2**30)
out["never_anywhere_bytes_GiB"] = float((both_never * eb[:, None]).sum() / 2**30)
print("never routed in decode: %.1f%% (%.1f GiB); never in decode OR prefill(%d tok): %.1f%% (%.1f GiB); <=1 decode route %.1f%%" % (
    100 * never.mean(), out["never_decode_bytes_GiB"], ptok, 100 * both_never.mean(), out["never_anywhere_bytes_GiB"], 100 * (cnt <= 1).mean()))
pp = pcnt / np.maximum(pcnt.sum(1, keepdims=True), 1)
corr = [np.corrcoef(p[l], pp[l])[0, 1] for l in range(NL) if pcnt[l].sum()]
out["decode_vs_prefill_freq_corr_mean"] = float(np.mean(corr)) if corr else None
print("decode vs prefill per-layer frequency corr", out["decode_vs_prefill_freq_corr_mean"])
out["per_layer_top10pct_share"] = [float(cum[l, 50]) for l in range(NL)]

same = []
for l in range(NL):
    a = R[:-1, l, :]; b = R[1:, l, :]; ok = (segs[:-1] == segs[1:])
    same.append(np.mean([len(set(x) & set(y)) / K for x, y, o in zip(a, b, ok) if o]))
out["reuse_prev_token_mean"] = float(np.mean(same))
print("experts shared with previous token, same layer: %.3f (random baseline %.3f)" % (np.mean(same), K / NE))

lifts = []
for l in range(0, NL, 4):
    M = np.zeros((NE, NE), np.int32)
    for t in range(T):
        ids = R[t, l]; ids = ids[ids >= 0]
        for i, j in itertools.combinations(ids, 2):
            M[i, j] += 1; M[j, i] += 1
    exp = np.outer(cnt[l] / T, cnt[l] / T) * T
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(exp > 0.5, M / exp, 0)
    sel = (M >= 15)
    lifts.append(float(np.percentile(lift[sel], 99)) if sel.any() else 0.)
out["pair_lift_p99_sampled_layers"] = float(np.mean(lifts)); print("within-layer pair co-activation lift p99 (1.0 = independent): %.2f" % np.mean(lifts))

half = T // 2; acc = []
for l in range(0, NL - 1, 6):
    Mx = np.zeros((NE, NE), np.float32)
    for t in range(half):
        a = R[t, l]; b = R[t, l + 1]
        if (a >= 0).all() and (b >= 0).all():
            Mx[np.ix_(a, b)] += 1
    hit = tot_ = bh = 0
    base = np.argsort(-cnt[l + 1])[:2 * K]
    for t in range(half, T):
        a = R[t, l]; b = R[t, l + 1]
        if (a < 0).any() or (b < 0).any():
            continue
        pred = np.argsort(-Mx[a].sum(0))[:2 * K]; hit += len(set(pred) & set(b)); bh += len(set(base) & set(b)); tot_ += K
    acc.append((hit / max(tot_, 1), bh / max(tot_, 1)))
out["next_layer_pred_recall20_table_vs_static"] = [float(np.mean([a for a, _ in acc])), float(np.mean([b for _, b in acc]))]
print("predict layer l+1 experts from layer l (top-20 recall of the 10 used): table %.3f vs static top-20 %.3f" % tuple(out["next_layer_pred_recall20_table_vs_static"]))

trn = np.zeros_like(cnt)
for t in range(half):
    for l in range(NL):
        ids = R[t, l]
        if (ids >= 0).all():
            trn[l, ids] += 1


def static_pin(train_cnt, budget):
    flat = np.argsort(-train_cnt.ravel(), kind="stable"); pin = np.zeros((NL, NE), bool); used = 0.
    for i in flat:
        l, e = divmod(int(i), NE)
        if used + eb[l] <= budget:
            pin[l, e] = True; used += eb[l]
    return pin


def evaluate(pin, lo, hi):
    hits = allhit = routes = layers_ = 0; ml_ = []
    for t in range(lo, hi):
        ml = 0
        for l in range(NL):
            ids = R[t, l]
            if (ids < 0).any():
                continue
            h = pin[l, ids].sum(); hits += h; routes += K; layers_ += 1
            allhit += (h == K); ml += (h != K)
        ml_.append(ml)
    return hits / routes, allhit / layers_, float(np.mean(ml_))


rows = []
for gib in (4, 8, 12, 16, 20, 24, 28, 32, 40):
    B = gib * 2**30
    pin = static_pin(trn, B); hr, ah, ml = evaluate(pin, half, T)
    L = min(NL, int(B // (eb.mean() * NE))); lp = np.zeros((NL, NE), bool); lp[:L] = True
    lhr, lah, lml = evaluate(lp, half, T)
    lru = OrderedDict(); used = 0.; hit = rt = ah2 = nl_ = 0
    for t in range(T):
        for l in range(NL):
            ids = R[t, l]
            if (ids < 0).any():
                continue
            h = 0
            for e in ids:
                k = (l, int(e))
                if k in lru:
                    h += 1; lru.move_to_end(k)
                else:
                    lru[k] = 1; used += eb[l]
                    while used > B:
                        kk, _ = lru.popitem(last=False); used -= eb[kk[0]]
            if t >= half:
                hit += h; rt += K; nl_ += 1; ah2 += (h == K)
    rows.append(dict(gib=gib, static_hit=hr, static_all_hit_layers=ah, static_miss_layers_per_token=ml, layerfit_hit=lhr,
                     layerfit_miss_layers_per_token=lml, lru_hit=hit / rt, lru_all_hit_layers=ah2 / nl_))
    print("budget %2d GiB  static-pin hit %.3f all-hit-layers %.3f miss-layers/tok %4.1f | layer-fit hit %.3f miss-layers/tok %4.1f | LRU hit %.3f all-hit %.3f" % (
        gib, hr, ah, ml, lhr, lml, hit / rt, ah2 / nl_))
out["cache_sim"] = rows
# --- per-request: does the request's own prefill routing predict its decode set? (prompt-routed warming)
ps = parse.preseg
def own_pin(counts, budget):
    return static_pin(counts, budget)
req_rows = []
for gib in (8, 16, 24):
    B = gib * 2**30; res = {"prefill_pin": [], "oracle_own_decode_pin": [], "global_other_requests_pin": []}
    for s in sorted(set(segs)):
        idx = np.where(segs == s)[0]
        if len(idx) < 50: continue
        pc = np.zeros((NL, NE), np.int64); ntok = 0
        for l in range(NL):
            for a in ps.get((s, l), []):
                pc[l] += np.bincount(a.ravel().astype(np.int64), minlength=NE)
                if l == 0: ntok += a.shape[0]
        if ntok < 20: continue
        oc = np.zeros((NL, NE), np.int64); oth = np.zeros((NL, NE), np.int64)
        for t in range(T):
            for l in range(NL):
                ids = R[t, l]
                if (ids < 0).any(): continue
                (oc if segs[t] == s else oth)[l, ids] += 1
        for name, c in (("prefill_pin", pc), ("oracle_own_decode_pin", oc), ("global_other_requests_pin", oth)):
            res[name].append(evaluate(static_pin(c, B), idx[0], idx[-1] + 1)[0])
    req_rows.append(dict(gib=gib, n_requests=len(res["prefill_pin"]), **{k: float(np.mean(v)) for k, v in res.items()}))
    print("per-request static pin @%d GiB over %d requests: prefill-routed %.3f | oracle own-decode %.3f | other-requests global %.3f" % (gib, len(res["prefill_pin"]), np.mean(res["prefill_pin"]), np.mean(res["oracle_own_decode_pin"]), np.mean(res["global_other_requests_pin"])))
out["per_request_pin"] = req_rows
o = os.environ.get("OUT", "expert_usage.json")
json.dump(out, open(o, "w"), indent=1)
np.save(o + ".cnt.npy", cnt)
