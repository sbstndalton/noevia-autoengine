"""InferSSD expert alias TSV ("expert.source takes an alias TSV for direct GGUF reads"): one row per routed expert
part, `tensor  expert_idx  nbytes  source_path  offset`, offset absolute in the shard file. Same rows as InferSSD's
own framework/src/inferssd/source/experts.py gguf_entries (Apache-2.0; re-implemented on our GGUF reader).
Paths are written as the container sees them (/m/...)."""
from __future__ import annotations

import os
import re

from .gguf import read_gguf

ROLE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
MODELS_ROOT = "/srv/noevia-models"


def build(gguf_rel: str, out_dir: str) -> str:
    g = read_gguf(os.path.join(MODELS_ROOT, gguf_rel))
    rows = []
    for t in g.tensors:
        if not ROLE.match(t.name) or len(t.shape) != 3:
            continue
        n = t.shape[-1]
        nb = t.nbytes // n
        path = "/m/" + os.path.relpath(g.paths[t.shard], MODELS_ROOT)
        base = t.data_start + t.offset
        rows += [(t.name, e, nb, path, base + e * nb) for e in range(n)]
    if not rows:
        raise ValueError(f"no routed expert tensors in {gguf_rel}")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "experts.tsv")
    with open(p + ".tmp", "w") as f:
        f.write("tensor\texpert_idx\tnbytes\tsource_path\toffset\n")
        f.writelines(f"{a}\t{b}\t{c}\t{d}\t{e}\n" for a, b, c, d, e in rows)
    os.replace(p + ".tmp", p)
    return p
