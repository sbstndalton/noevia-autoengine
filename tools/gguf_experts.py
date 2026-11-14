#!/usr/bin/env python3
"""List the routed-expert tensors of a (split) GGUF: name, type, shape, file, offset, bytes per expert slice.
Reads only the header (metadata + tensor infos). Usage: gguf_experts.py FILE.gguf [FILE2.gguf ...] [--json | --layer-tsv]"""
import struct, sys, json

# ggml type -> (block elements, block bytes)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
         8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
         19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2)}

def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

def rstr(f):
    (n,) = rd(f, "Q"); return f.read(n).decode("utf-8", "replace")

def rval(f, t):
    simple = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if t in simple: return rd(f, simple[t])[0]
    if t == 8: return rstr(f)
    if t == 9:
        (et, n) = rd(f, "IQ")
        return [rval(f, et) for _ in range(n)] if n < 4096 or et == 8 else (f.seek(n * struct.calcsize(simple[et]), 1), f"<{n}>")[1]
    raise ValueError(f"gguf value type {t}")

def tensors(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", path
        (ver, nt, nkv) = rd(f, "IQQ")
        kv = {}
        for _ in range(nkv):
            k = rstr(f); (t,) = rd(f, "I"); kv[k] = rval(f, t)
        out = []
        for _ in range(nt):
            name = rstr(f); (nd,) = rd(f, "I"); dims = rd(f, "Q" * nd); (ty, off) = rd(f, "IQ")
            out.append((name, ty, dims, off))
        align = kv.get("general.alignment", 32)
        base = (f.tell() + align - 1) // align * align
    import os
    abs_ = sorted(((base + o), n) for n, ty, d, o in out)
    size = {n: (abs_[i + 1][0] if i + 1 < len(abs_) else os.path.getsize(path)) - o for i, (o, n) in enumerate(abs_)}
    return kv, [(n, ty, d, base + o, size[n]) for n, ty, d, o in out]

def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    rows = []
    for p in files:
        kv, ts = tensors(p)
        for name, ty, dims, off, span in ts:
            if "_exps" not in name: continue
            tn = TYPES.get(ty, (f"type{ty}",))[0]
            n_exp = dims[-1]
            per = span // n_exp  # from the tensor's span in the file (works for types this script does not know)
            rows.append(dict(file=p, name=name, type=tn, dims=dims, offset=off, n_expert=n_exp, expert_bytes=per))
    if "--layer-tsv" in sys.argv:
        layers = {}
        for r in rows:
            l = int(r["name"].split(".")[1]); layers[l] = layers.get(l, 0) + r["expert_bytes"]
        print("# layer\tbytes of one routed expert (all roles)")
        for l in sorted(layers): print(f"{l}\t{layers[l]}")
        return
    if "--json" in sys.argv:
        print(json.dumps(rows)); return
    by_type = {}
    for r in rows:
        by_type.setdefault((r["name"].split(".")[-2], r["type"], r["expert_bytes"]), 0)
        by_type[(r["name"].split(".")[-2], r["type"], r["expert_bytes"])] += 1
    for (role, t, b), n in sorted(by_type.items()):
        print(f"{role:16s} {t:8s} {b} B/expert  x{n} layers")
    layers = {}
    for r in rows:
        l = int(r["name"].split(".")[1]); layers[l] = layers.get(l, 0) + (r["expert_bytes"] or 0)
    v = sorted(layers.values())
    print(f"layers {len(layers)}; bytes per expert (all roles) min {v[0]} median {v[len(v)//2]} max {v[-1]}; "
          f"routed total {sum(r['expert_bytes'] * r['n_expert'] for r in rows) / 1e9:.2f} GB; n_expert {rows[0]['n_expert']}")
main()
