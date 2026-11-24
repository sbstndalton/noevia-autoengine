#!/usr/bin/env python3
"""CPU-only replay of the Flash-Next decode routing trace (AECT0001, 3,591 decode tokens, 48 layers, top-10 of 512).
Compares our ClassLRU (llama-moe-cache.cpp, crf half-life 128, 8 classes, victim = max age/2^class) with plain LRU and
MoE-Infinity's LCNU (core/prefetch/eviction_policy.cpp), and scores a MoE-Infinity-style kNN next-layer predictor.
Numpy only, no GPU. usage: replay_lcnu_knn.py TRACE.bin
"""
import sys, struct, math, collections
import numpy as np

NL, NE, K = 48, 512, 10


def parse(path):
    b = open(path, "rb").read(); assert b[:8] == b"AECT0001"
    at = 8; decode = True; dec = []; cur = None
    while at < len(b):
        t = b[at]; p = at + 1
        if t == 1:
            decode = b[p + 16] != 0; cur = None; at = p + 17
        elif t == 2:
            layer, n = struct.unpack_from("<HB", b, p)
            ids = struct.unpack_from("<%dH" % n, b, p + 3); at = p + 3 + 2 * n
            if not decode: continue
            if cur is None or layer in cur:
                cur = {}; dec.append(cur)
            cur[layer] = [i for i in ids if i != 0xFFFF]
        elif t == 3:
            layer, nt, k = struct.unpack_from("<HIB", b, p); at = p + 7 + 2 * nt * k
        else:
            raise SystemExit("bad tag")
    R = np.full((len(dec), NL, K), -1, np.int16)
    for ti, d in enumerate(dec):
        for l, ids in d.items(): R[ti, l, :len(ids)] = ids
    return R[(R >= 0).all(axis=(1, 2))]


class LRU:
    def __init__(s, cap): s.cap = cap; s.d = collections.OrderedDict()
    def has(s, k): return k in s.d
    def use(s, k, t):
        if k in s.d: s.d.move_to_end(k)
    def admit(s, k, t, l):
        if len(s.d) >= s.cap: s.d.popitem(last=False)
        s.d[k] = 1


class ClassLRU:
    """llama-moe-cache.cpp moe_cache_lru: crf decayed per layer clock, class=floor(log2 crf) (max 7), age/2^class victim."""
    HL = 128.0
    def __init__(s, cap):
        s.cap = cap; s.lists = [collections.OrderedDict() for _ in range(8)]; s.where = {}
        s.crf = collections.defaultdict(float); s.last = {}; s.clock = [0] * NL
    def has(s, k): return k in s.where
    def _cls(s, k): return min(7, int(math.log2(s.crf[k])))
    def use(s, k, t):
        l = k // NE
        s.crf[k] = s.crf[k] * 2 ** (-(s.clock[l] - s.last.get(k, s.clock[l])) / s.HL) + 1.0; s.last[k] = s.clock[l]
        if k in s.where:
            s.lists[s.where[k]].pop(k); c = s._cls(k); s.lists[c][k] = 1; s.where[k] = c
    def admit(s, k, t, l):
        if len(s.where) >= s.cap:
            best, bs = None, -1.0
            for c in range(8):
                if s.lists[c]:
                    v = next(iter(s.lists[c])); sc = (s.clock[v // NE] - s.last[v]) / 2 ** c
                    if sc > bs: best, bs = v, sc
            c = s.where.pop(best); s.lists[c].pop(best)
        c = s._cls(k); s.lists[c][k] = 1; s.where[k] = c
    def tick(s, l): s.clock[l] += 1


class LCNU:
    """MoE-Infinity LCNU (vectorised): evict argmax( layer_distance + cycle*(1/p-1) ), p = beta*ema + (1-beta)*freq."""
    def __init__(s, cap, alpha=0.3, beta=0.5):
        s.cap = cap; s.alpha = alpha; s.beta = beta; s.prior = K / NE; s.n = 0
        s.res = np.zeros((NL, NE), bool); s.visits = np.zeros(NL, np.int64)
        s.ema = np.full((NL, NE), np.nan); s.cnt = np.zeros((NL, NE)); s.first = np.zeros((NL, NE)); s.last = np.zeros((NL, NE))
        s.protect = None
    def has(s, k): return s.res[k // NE, k % NE]
    def use(s, k, t):
        l, e = k // NE, k % NE; v = s.visits[l]
        if np.isnan(s.ema[l, e]):
            s.ema[l, e] = (1 - s.alpha) * s.prior + s.alpha; s.cnt[l, e] = 1; s.first[l, e] = v - 1; s.last[l, e] = v
        else:
            if v > s.last[l, e]:
                s.ema[l, e] = s.ema[l, e] * (1 - s.alpha) ** (v - s.last[l, e]) + s.alpha; s.cnt[l, e] += 1
            s.last[l, e] = v
    def admit(s, k, t, l):
        if s.n >= s.cap:
            v = s.visits[:, None].astype(np.float64)
            recent = np.where(np.isnan(s.ema), s.prior, s.ema * (1 - s.alpha) ** (v - s.last))
            freq = (s.cnt + 4 * s.prior) / (v - s.first + 4)
            p = np.where(np.isnan(s.ema), s.prior, np.maximum(1e-12, s.beta * recent + (1 - s.beta) * freq))
            d = ((np.arange(NL) - l) % NL).astype(np.float64); d[l] = NL
            score = d[:, None] + NL * (1.0 / p - 1.0)
            score[~s.res] = -1.0
            for kk in s.protect: score[kk // NE, kk % NE] = -1.0
            i = int(np.argmax(score)); s.res[i // NE, i % NE] = False; s.n -= 1
        s.res[l, k % NE] = True; s.n += 1
    def tick(s, l): s.visits[l] += 1


def run(R, make, cap):
    c = make(cap); hits = tot = allhit = 0; misslayers = 0; T = len(R)
    for t in range(T):
        for l in range(NL):
            ks = [l * NE + int(e) for e in R[t, l]]
            if isinstance(c, LCNU): c.protect = set(ks); c.visits[l] += 0
            if isinstance(c, LCNU): c.tick(l)
            for k in ks: c.use(k, t)
            m = [k for k in ks if not c.has(k)]
            hits += K - len(m); tot += K; allhit += (not m); misslayers += bool(m)
            for k in ks:
                if not c.has(k): c.admit(k, t, l)
            if isinstance(c, ClassLRU): c.tick(l)
    return hits / tot, allhit / (T * NL), misslayers / T


def knn_recall(R, bank=2048, nbrs=32, ctx=2, power=2.0):
    """MoE-Infinity KNNPrefetcher: signature = routing at layers l-ctx+1..l, vote for layer l+1 experts. recall@K and recall@8."""
    T = len(R); sig = {l: [] for l in range(NL)}; rs = []; r8 = []; prevtok = []; base = []
    for t in range(T):
        for l in range(NL - 1):
            q = set((j, int(e)) for j in range(ctx) if l - j >= 0 for e in R[t, l - j])
            if len(sig[l]) >= 32:
                B = sig[l][-bank:]
                ov = np.array([len(q & s) for s, _ in B], dtype=np.float64)
                top = np.argsort(-ov)[:nbrs]; sc = np.zeros(NE)
                for i in top:
                    if ov[i] > 0:
                        for e in B[i][1]: sc[e] += ov[i] ** power
                act = set(int(e) for e in R[t, l + 1])
                order = np.argsort(-sc)
                rs.append(len(act & set(order[:K].tolist())) / K); r8.append(len(act & set(order[:8].tolist())) / K)
                if t > 0: base.append(len(act & set(int(e) for e in R[t - 1, l + 1])) / K)
            sig[l].append((q, [int(e) for e in R[t, l + 1]]))
    return np.mean(rs), np.mean(r8), np.mean(base)


if __name__ == "__main__":
    R = parse(sys.argv[1]); print("decode tokens", len(R))
    for cap in (6000, 9000, 11000, 14000):
        for name, mk in (("LRU", LRU), ("ClassLRU(ours)", ClassLRU), ("LCNU", LCNU)):
            h, a, m = run(R, mk, cap)
            print("cap %5d (%.0f%% of experts) %-14s expert-hit %.3f  layer-all-hit %.3f  miss-layers/token %.1f" % (cap, 100 * cap / (NL * NE), name, h, a, m * 1.0 * 1))
        sys.stdout.flush()
    r10, r8, base = knn_recall(R[:1500])
    print("kNN next-layer recall (of 10 true experts): top10 %.3f  top8 %.3f | previous-token-same-layer reuse %.3f" % (r10, r8, base))
