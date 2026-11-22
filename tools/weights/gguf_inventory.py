#!/usr/bin/env python3
"""Read-only GGUF inventory: tensor types, bytes per class, per-layer MoE sizes. Streams header only (mmap)."""
import sys, re, collections, json
sys.path.insert(0, "/home/sebastian/noevia-work/autoengine-live/engine/llama/gguf-py")
from gguf import GGUFReader
def inv(paths):
    cls = collections.defaultdict(lambda: [0, 0, set()])
    meta = {}
    tensors = []
    for p in paths:
        r = GGUFReader(p, "r")
        for k, f in r.fields.items():
            if k.endswith((".block_count", ".expert_count", ".expert_used_count", ".embedding_length", ".expert_feed_forward_length", ".context_length", ".nextn_predict_layers", ".head_count", ".head_count_kv", ".full_attention_interval")) or k == "general.architecture":
                try:
                    v = f.contents()
                except Exception:
                    v = None
                meta[k] = v
        for t in r.tensors:
            name = t.name
            c = re.sub(r"blk\.\d+\.", "blk.N.", name)
            e = cls[c]; e[0] += 1; e[1] += int(t.n_bytes); e[2].add(t.tensor_type.name)
            tensors.append((name, t.tensor_type.name, [int(x) for x in t.shape], int(t.n_bytes)))
    return meta, cls, tensors
if __name__ == "__main__":
    meta, cls, tensors = inv(sys.argv[1:])
    print(json.dumps(meta, default=str, indent=1))
    tot = sum(e[1] for e in cls.values())
    print("TOTAL GiB %.2f tensors %d" % (tot / 2**30, len(tensors)))
    for c, e in sorted(cls.items(), key=lambda kv: -kv[1][1]):
        print("%-34s n=%-4d %8.2f GiB %5.1f%%  %s" % (c, e[0], e[1] / 2**30, 100 * e[1] / tot, ",".join(sorted(e[2]))))
