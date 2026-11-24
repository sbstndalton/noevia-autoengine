import sys
sys.path.insert(0, ".")
from replay_lcnu_knn import *
R = parse(sys.argv[1]); T = len(R)
for cap in (9000, 11000):
    c = LRU(cap); byrank = np.zeros(K); allm = 0; passes = 0
    # admission filter variant: do not admit a miss that has crf-less history (seen < 2 times) -> count hits
    for t in range(T):
        for l in range(NL):
            ks = [l * NE + int(e) for e in R[t, l]]
            for k in ks: c.use(k, t)
            if t > 400:
                for r, k in enumerate(ks):
                    if not c.has(k): byrank[r] += 1
            for k in ks:
                if not c.has(k): c.admit(k, t, l)
    tot = byrank.sum()
    print("cap", cap, "miss share by rank 0..9:", np.round(byrank / tot, 3).tolist(), " ranks>=7:", round(byrank[7:].sum() / tot, 3), "ranks>=5:", round(byrank[5:].sum() / tot, 3))
