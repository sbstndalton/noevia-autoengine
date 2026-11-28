"""InferSSD expert alias TSV ("expert.source takes an alias TSV for direct GGUF reads"): one row per routed expert
part, `tensor  expert_idx  nbytes  source_path  offset`, offset absolute in the shard file. Same rows as InferSSD's
own framework/src/inferssd/source/experts.py gguf_entries (Apache-2.0; re-implemented on our GGUF reader).
Paths are written as the container sees them (/m/...)."""
from __future__ import annotations

import copy
import json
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


def resolve(cfg: dict, gguf_rel: str, root: str) -> dict:
    """A planned ssd-tier config (tiered_by inferssd-sink, `{ssd_alias_tsv}` in extra_args) -> runnable: build the alias
    TSV under <root>/state/ssd/<model_key>, mount that directory at /ae/ssd and put the container path where the planner
    left the placeholder. Any other config (or an already resolved one) is returned unchanged."""
    from .planner import SSD_ALIAS_TSV, is_ssd_tier
    from .store import model_key
    args = [str(a) for a in cfg.get("extra_args") or []]
    if not is_ssd_tier(cfg) or not any(SSD_ALIAS_TSV in a for a in args):
        return cfg
    idx = os.path.join(root, "state", "ssd", model_key(gguf_rel))
    build(gguf_rel, idx)                                    # raises when the model has no routed experts
    c = copy.deepcopy(cfg)
    src = json.dumps(["/ae/ssd/experts.tsv"])
    c["extra_args"] = [a.replace(SSD_ALIAS_TSV, src) for a in args]
    c["mounts"] = [x for x in c.get("mounts") or [] if not str(x).endswith(":/ae/ssd:ro")] + [f"{idx}:/ae/ssd:ro"]
    return c
