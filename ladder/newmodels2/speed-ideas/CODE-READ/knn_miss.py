import sys, collections, numpy as np
sys.path.insert(0, ".")
from replay_lcnu_knn import *
R = parse(sys.argv[1]); T = len(R)
for cap in (9000, 11000):
    c = LRU(cap); sig = {l: [] for l in range(NL)}
    miss_tot = cov = 0; cand_tot = 0
    for B in (2, 4, 8):
        pass
    covs = {2: 0, 4: 0, 8: 0}; cand = {2: 0, 4: 0, 8: 0}
    for t in range(T):
        for l in range(NL):
            ks = [l * NE + int(e) for e in R[t, l]]
            for k in ks: c.use(k, t)
            m = [k for k in ks if not c.has(k)]
            # score for THIS layer's misses was computed after layer l-1 (stored in pend)
            if t > 400 and l > 0 and pend is not None:
                for B in covs:
                    pre = set(pend[:B]); covs[B] += len(pre & set(k % NE for k in m)); cand[B] += len(pre)
            if t > 400: miss_tot += len(m)
            for k in ks:
                if not c.has(k): c.admit(k, t, l)
            pend = None
            if l < NL - 1:
                q = set((j, int(e)) for j in range(2) if l - j >= 0 for e in R[t, l - j])
                if len(sig[l]) >= 32:
                    Bk = sig[l][-2048:]
                    ov = np.array([len(q & s) for s, _ in Bk], float); top = np.argsort(-ov)[:32]; sc = np.zeros(NE)
                    for i in top:
                        if ov[i] > 0:
                            for e in Bk[i][1]: sc[e] += ov[i] ** 2
                    order = [int(e) for e in np.argsort(-sc)[:40] if not c.has((l + 1) * NE + int(e))]
                    pend = order
                sig[l].append((q, [int(e) for e in R[t, l + 1]]))
        if t > 1500: break
    print("cap", cap, "misses scored", miss_tot, {B: (round(covs[B] / max(1, miss_tot), 3), "prec", round(covs[B] / max(1, cand[B]), 3)) for B in covs})
