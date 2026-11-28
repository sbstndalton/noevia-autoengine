#!/usr/bin/env python3
"""Offline next-layer expert predictors on an AECT0001 decode routing trace (no GPU, no model).

For every decode token and MoE layer l+1, each predictor proposes M experts using only what is known before layer
l+1's router runs: this token's experts at layers <= l, earlier tokens, and counts from the training split. Reports
recall@M = |predicted & actual| / |actual| on a held-out split (by request segment, never by token).

Predictors:
  static   top-M experts of layer l+1 by training frequency (what a static hot set gives)
  prev     the experts of layer l+1 at the previous decode token, padded with static
  markov   sum over this token's layer-l experts e of P(e' at l+1 | e at l), from training co-occurrence
  mix      markov + w_prev * [e' in prev] + w_static * P_static(e'), weights fixed (no tuning on the test split)

Usage: python3 -I tools/route_predict.py state/traces/flashnext-0300-trace.bin [--json out.json]
"""
import argparse
import json
import struct
import sys
from collections import Counter, defaultdict

MAGIC = b"AECT0001"
MS = (10, 16, 32, 64)


def parse_tokens(data):
    """Decode tokens as (segment, {layer: tuple(ids)}); same segment rule as rust/verify-batch/src/trace.rs."""
    if data[:8] != MAGIC:
        sys.exit("not an AECT0001 trace")
    at, n = 8, len(data)
    tokens, cur, segment, in_decode, seen_decode = [], None, 0, False, False
    while at < n:
        tag = data[at]
        p = at + 1
        if tag == 0x01:
            if n - p < 17:
                break
            decode = data[p + 16] != 0
            if cur:
                tokens.append((segment, cur))
            cur = None
            if decode:
                cur, seen_decode = {}, True
            elif seen_decode:
                segment += 1
                seen_decode = False
            in_decode = decode
            at = p + 17
        elif tag == 0x02:
            if n - p < 3:
                break
            layer, cnt = struct.unpack_from("<HB", data, p)
            if n - p < 3 + 2 * cnt:
                break
            ids = struct.unpack_from("<%dH" % cnt, data, p + 3)
            if in_decode and cur is not None:
                cur[layer] = tuple(i for i in ids if i != 0xFFFF)
            at = p + 3 + 2 * cnt
        elif tag == 0x03:
            if n - p < 7:
                break
            _, ntok, k = struct.unpack_from("<HIB", data, p)
            total = ntok * k
            if n - p < 7 + 2 * total:
                break
            at = p + 7 + 2 * total
        else:
            sys.exit("bad record tag %#x at byte %d" % (tag, at))
    if cur:
        tokens.append((segment, cur))
    return tokens


def topm(scores, m, fill):
    out = [e for e, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:m]]
    if len(out) < m:
        have = set(out)
        out += [e for e in fill if e not in have][: m - len(out)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--json")
    ap.add_argument("--w-prev", type=float, default=0.5)
    ap.add_argument("--w-static", type=float, default=2.0)
    a = ap.parse_args()

    tokens = parse_tokens(open(a.trace, "rb").read())
    segs = sorted({s for s, _ in tokens})
    test_segs = set(segs[1::3]) if len(segs) >= 3 else {segs[-1]}
    train = [t for s, t in tokens if s not in test_segs]
    test = [(s, t) for s, t in tokens if s in test_segs]
    layers = sorted({l for _, t in tokens for l in t})
    pairs = list(zip(layers, layers[1:]))

    freq = {l: Counter() for l in layers}
    src_count = {l: Counter() for l in layers}
    co = {l: defaultdict(Counter) for l, _ in pairs}
    for t in train:
        for l in layers:
            freq[l].update(t.get(l, ()))
        for l, ln in pairs:
            src, dst = t.get(l, ()), t.get(ln, ())
            src_count[l].update(src)
            for e in src:
                co[l][e].update(dst)
    ntrain = max(1, len(train))
    static_rank = {l: [e for e, _ in freq[l].most_common()] for l in layers}
    p_static = {l: {e: c / ntrain for e, c in freq[l].items()} for l in layers}
    # P(e' at l+1 | e at l), rows cut to their 128 largest entries to keep scoring cheap
    cond = {}
    for l, _ in pairs:
        cond[l] = {e: [(d, c / src_count[l][e]) for d, c in row.most_common(128)] for e, row in co[l].items()}

    hit = {name: Counter() for name in ("static", "prev", "markov", "mix")}
    total = 0
    prev_tok, prev_seg = None, None
    for seg, t in test:
        prev = prev_tok if prev_seg == seg else None
        for l, ln in pairs:
            actual = set(t.get(ln, ()))
            if not actual or l not in t:
                continue
            total += len(actual)
            fill = static_rank[ln]
            prev_set = set(prev.get(ln, ())) if prev else set()
            mk = Counter()
            for e in t[l]:
                for d, pr in cond[l].get(e, ()):
                    mk[d] += pr
            mix = Counter(mk)
            for e in prev_set:
                mix[e] += a.w_prev
            for e in fill[:128]:
                mix[e] += a.w_static * p_static[ln].get(e, 0.0)
            for m in MS:
                hit["static"][m] += len(actual & set(fill[:m]))
                hit["prev"][m] += len(actual & set(topm({e: 1.0 for e in prev_set}, m, fill)))
                hit["markov"][m] += len(actual & set(topm(mk, m, fill)))
                hit["mix"][m] += len(actual & set(topm(mix, m, fill)))
        prev_tok, prev_seg = t, seg

    res = {
        "trace": a.trace,
        "decode_tokens": len(tokens),
        "segments": len(segs),
        "train_tokens": len(train),
        "test_tokens": len(test),
        "moe_layers": len(layers),
        "experts_per_route_mean": round(sum(len(v) for _, t in tokens for v in t.values()) /
                                        max(1, sum(len(t) for _, t in tokens)), 2),
        "weights": {"w_prev": a.w_prev, "w_static": a.w_static},
        "recall": {name: {str(m): round(h[m] / max(1, total), 4) for m in MS} for name, h in hit.items()},
    }
    print("decode tokens %d (train %d / test %d, %d segments), %d MoE layers, %.2f experts/route" % (
        res["decode_tokens"], res["train_tokens"], res["test_tokens"], res["segments"], res["moe_layers"],
        res["experts_per_route_mean"]))
    print("recall@M of layer l+1's experts   " + "  ".join("M=%-4d" % m for m in MS))
    for name, r in res["recall"].items():
        print("  %-8s                         " % name + "  ".join("%.3f " % r[str(m)] for m in MS))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
