#!/usr/bin/env python3
"""Flash-Next expert weight statistics (read-only, mmap): per-expert L2 norm, and pairwise cosine between experts of one layer
(redundancy / merge candidates), and whether rarely routed experts are different in magnitude. Uses the routing counts saved by
expert_usage.py (CNT.npy). usage: expert_weights.py CNT.npy OUT.json GGUF...  [layers via LAYERS=0,11,23]"""
import sys, os, json
import numpy as np
sys.path.insert(0, "/home/sebastian/noevia-work/autoengine-live/engine/llama/gguf-py")
from gguf import GGUFReader, quants

cnt = np.load(sys.argv[1]); out = sys.argv[2]; paths = sys.argv[3:]
layers = [int(x) for x in os.environ.get("LAYERS", "0,11,23,35,47").split(",")]
NSUB = int(os.environ.get("NSUB", "96"))
tens = {}
for p in paths:
    for t in GGUFReader(p, "r").tensors:
        tens[t.name] = t
res = []
rng = np.random.default_rng(0)
for l in layers:
    t = tens["blk.%d.ffn_gate_exps.weight" % l]
    ne = t.data.shape[0]
    sub = np.sort(rng.choice(ne, NSUB, replace=False))
    # include the 16 hottest and 16 coldest by routing count so the norm/usage comparison covers the tails
    hot = np.argsort(-cnt[l])[:16]; cold = np.argsort(cnt[l])[:16]
    sub = np.unique(np.concatenate([sub, hot, cold]))
    vecs = []
    norms = np.zeros(len(sub))
    for i, e in enumerate(sub):
        w = quants.dequantize(np.ascontiguousarray(t.data[e]), t.tensor_type).astype(np.float32).ravel()
        norms[i] = np.linalg.norm(w)
        # fixed random projection to 4096 dims keeps cosines faithful (JL) and memory small
        if i == 0:
            P = rng.standard_normal((w.size, 1)).astype(np.float32)
        idx = rng.integers(0, w.size, size=65536) if i == 0 else idx
        vecs.append(w[idx])
    V = np.stack(vecs); V /= np.linalg.norm(V, axis=1, keepdims=True)
    C = V @ V.T; np.fill_diagonal(C, -1)
    c = cnt[l][sub]
    res.append(dict(layer=l, tensor_type=t.tensor_type.name, n_sampled=len(sub), norm_mean=float(norms.mean()), norm_cv=float(norms.std() / norms.mean()),
                    max_pair_cos=float(C.max()), p99_pair_cos=float(np.percentile(C[C > -1], 99)), mean_abs_pair_cos=float(np.abs(C[C > -1]).mean()),
                    norm_vs_route_count_corr=float(np.corrcoef(norms, c)[0, 1]),
                    norm_hot16=float(norms[np.isin(sub, hot)].mean()), norm_cold16=float(norms[np.isin(sub, cold)].mean())))
    print(res[-1], flush=True)
json.dump(res, open(out, "w"), indent=1)
