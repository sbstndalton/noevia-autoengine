#!/usr/bin/env python3
"""Per-tensor quantisation error and outlier statistics of a GGUF against a higher-bit reference GGUF (read-only, mmap, streamed).
usage: quant_error.py TARGET.gguf REF.gguf OUT.jsonl [--sample-rows N] [--only substr]
Per 2-D weight: relative MSE target-vs-ref, p99 per-block rel err, ref rms / max-to-rms / kurtosis, input-channel energy concentration
(share of energy in the top 1% input channels, max/median channel rms) and the share of the quantisation error those channels carry."""
import sys, json, time, os
import numpy as np
sys.path.insert(0, "/home/sebastian/noevia-work/autoengine-live/engine/llama/gguf-py")
from gguf import GGUFReader, quants

tgt, ref, outp = sys.argv[1:4]
args = sys.argv[4:]
sample = int(args[args.index("--sample-rows") + 1]) if "--sample-rows" in args else 0
only = args[args.index("--only") + 1] if "--only" in args else None
shard = tuple(int(x) for x in args[args.index("--shard") + 1].split("/")) if "--shard" in args else None
import glob, zlib
rt, rr = GGUFReader(tgt, "r"), GGUFReader(ref, "r")
rmap = {t.name: t for t in rr.tensors}
BLK = 256


def deq(t, r0, r1):
    d = t.data[r0:r1]
    if t.tensor_type.name in ("F32", "F16", "BF16") and t.tensor_type.name != "BF16":
        return np.asarray(d, np.float32)
    return quants.dequantize(np.ascontiguousarray(d), t.tensor_type).astype(np.float32)


done = set()
for fn in glob.glob(os.path.join(os.path.dirname(outp), os.path.basename(outp).split(".")[0] + "*.jsonl")):
    done |= {json.loads(l)["name"] for l in open(fn)}
fo = open(outp, "a")
t0 = time.time()
for t in rt.tensors:
    if t.name in done or (only and only not in t.name):
        continue
    if shard and zlib.crc32(t.name.encode()) % shard[1] != shard[0]:
        continue
    if len(t.shape) != 2 or t.name not in rmap or not t.name.endswith(".weight"):
        continue
    u = rmap[t.name]
    if list(u.shape) != list(t.shape):
        continue
    n_in, n_out = int(t.shape[0]), int(t.shape[1])
    rows = np.arange(n_out)
    if sample and n_out > sample:
        rows = np.unique(np.linspace(0, n_out - 1, sample).astype(int))
    se = sr = 0.0; col_r = np.zeros(n_in); col_e = np.zeros(n_in); mx = 0.0; k4 = 0.0; cnt = 0; bl = []
    CH = 1024
    for i in range(0, len(rows), CH):
        rr_ = rows[i:i + CH]
        if sample:
            a = np.concatenate([deq(t, int(r), int(r) + 1) for r in rr_]); b = np.concatenate([deq(u, int(r), int(r) + 1) for r in rr_])
        else:
            a = deq(t, int(rr_[0]), int(rr_[-1]) + 1); b = deq(u, int(rr_[0]), int(rr_[-1]) + 1)
        e = a - b
        se += float((e.astype(np.float64) ** 2).sum()); sr += float((b.astype(np.float64) ** 2).sum())
        col_r += (b.astype(np.float64) ** 2).sum(0); col_e += (e.astype(np.float64) ** 2).sum(0)
        mx = max(mx, float(np.abs(b).max())); k4 += float((b.astype(np.float64) ** 4).sum()); cnt += b.size
        if n_in % BLK == 0:
            eb = (e.reshape(-1, BLK) ** 2).sum(1); rb = (b.reshape(-1, BLK) ** 2).sum(1)
            bl.append(eb / np.maximum(rb, 1e-30))
    rms = (sr / cnt) ** 0.5
    ncols = max(1, n_in // 100)
    top = np.sort(col_r)[::-1][:ncols].sum() / max(col_r.sum(), 1e-30)
    crms = np.sqrt(col_r / len(rows))
    topidx = np.argsort(col_r)[::-1][:ncols]
    rec = dict(name=t.name, type=t.tensor_type.name, ref_type=u.tensor_type.name, n_in=n_in, n_out=n_out, bytes=int(t.n_bytes),
               bpw=8.0 * int(t.n_bytes) / (n_in * n_out), relmse=se / sr, rel_rmse=(se / sr) ** 0.5, ref_rms=rms, max_over_rms=mx / rms,
               kurtosis=(k4 / cnt) / rms ** 4, top1pct_in_channels_energy_share=float(top),
               max_over_median_channel_rms=float(crms.max() / max(np.median(crms), 1e-30)),
               err_share_in_top1pct_channels=float(col_e[topidx].sum() / max(col_e.sum(), 1e-30)),
               blk_relmse_p99=float(np.percentile(np.concatenate(bl), 99)) if bl else None, rows=len(rows))
    fo.write(json.dumps(rec) + "\n"); fo.flush()
    print("%-34s %-7s relRMSE %.4f  maxrms %.1f  top1%%ch %.3f  %.0fs" % (t.name, t.tensor_type.name, rec["rel_rmse"], rec["max_over_rms"], top, time.time() - t0), flush=True)
