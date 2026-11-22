#!/usr/bin/env python3
"""Error of re-quantising Flash-Next BF16 tensors to Q8_0 (read-only; computed in memory). usage: bf16_requant.py OUT.json GGUF...
Also reports bytes saved per decode token if all such tensors were Q8_0. Rel RMSE is vs the BF16 original."""
import sys, json, re, collections
import numpy as np
sys.path.insert(0, "/home/sebastian/noevia-work/autoengine-live/engine/llama/gguf-py")
from gguf import GGUFReader, quants, GGMLQuantizationType as G
out = sys.argv[1]; res = collections.defaultdict(list); tot = collections.Counter()
for p in sys.argv[2:]:
    for t in GGUFReader(p, "r").tensors:
        if t.tensor_type != G.BF16 or len(t.shape) != 2 or t.shape[0] % 32: continue
        c = re.sub(r"blk\.\d+\.", "blk.N.", t.name); tot[c] += int(t.n_bytes)
        l = int(t.name.split(".")[1]) if t.name.startswith("blk.") else -1
        if l >= 0 and l % 6 != 0 and l != 47: continue          # sample layers 0,6,12,..,47
        w = quants.dequantize(np.ascontiguousarray(t.data), G.BF16).astype(np.float32)
        q = quants.quantize(w, G.Q8_0); d = quants.dequantize(q, G.Q8_0)
        res[c].append(float(np.linalg.norm(d - w) / np.linalg.norm(w)))
rows = {c: dict(layers_sampled=len(v), rel_rmse_mean=float(np.mean(v)), rel_rmse_max=float(np.max(v)), bf16_GiB_total=tot[c] / 2**30, q8_0_saves_GiB=tot[c] * (1 - 34 / 64) / 2**30) for c, v in res.items()}
json.dump(rows, open(out, "w"), indent=1)
for c, r in sorted(rows.items(), key=lambda kv: -kv[1]["bf16_GiB_total"]): print("%-30s samp %2d relRMSE mean %.4f max %.4f  BF16 %.3f GiB -> Q8_0 saves %.3f GiB" % (c, r["layers_sampled"], r["rel_rmse_mean"], r["rel_rmse_max"], r["bf16_GiB_total"], r["q8_0_saves_GiB"]))
