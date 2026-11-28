"""Sealed candidate store (crit RUN_RECORDS idea: a seal binds the full inventory; any change = new candidate).

state/candidates/<model_key>/<candidate_id>/
    candidate.json   config, role, prediction, fingerprints (model / image / hardware)
    result.json      measurements + quality (written by the measuring job)
    seal.json        sha256 over the two files above + lifecycle (completed | rejected | failed)
state/best.json      model_key -> best sealed candidate id + fingerprints it was measured under
state/passes.json    model_key -> candidate ids that used a measured pass (owner cap: 3 per model)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

from .planner import config_id

PASS_CAP = 3


def model_key(gguf_rel: str) -> str:
    base = os.path.basename(gguf_rel)
    base = re.sub(r"-0000\d-of-0000\d", "", base).removesuffix(".gguf")
    h = hashlib.sha256(gguf_rel.encode()).hexdigest()[:6]
    return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', base)}-{h}"


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class SealError(RuntimeError):
    pass


class Store:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(os.path.join(root, "candidates"), exist_ok=True)

    def cdir(self, mkey: str, cid: str) -> str:
        return os.path.join(self.root, "candidates", mkey, cid)

    # ---------- pass budget ----------
    def passes(self, mkey: str, feature: str = "tune") -> list[str]:
        key = mkey if feature == "tune" else f"{mkey}@{feature}"
        return list(_read_json(os.path.join(self.root, "passes.json"), {}).get(key, []))

    def reserve_pass(self, mkey: str, cid: str, cap: int = PASS_CAP, feature: str = "tune") -> int:
        """Called right before a candidate runs. Keyed by candidate id, so a job that evalq re-queues
        (backup-window kill) does not spend a second pass on the same config. Refuses beyond the cap."""
        p = os.path.join(self.root, "passes.json")
        d = _read_json(p, {})
        mkey = mkey if feature == "tune" else f"{mkey}@{feature}"      # owner: <=3 passes per feature per model
        used = list(d.get(mkey, []))
        if cid in used:
            return len(used)
        if len(used) >= cap:
            raise SealError(f"{mkey}: pass cap {cap} reached ({', '.join(used)})")
        used.append(cid)
        d[mkey] = used
        _write_json(p, d)
        return len(used)

    def release_pass(self, mkey: str, cid: str, feature: str = "tune") -> None:
        """crit: a draft that never reached a healthy server (load/config failure) measured nothing and is free."""
        p = os.path.join(self.root, "passes.json")
        d = _read_json(p, {})
        key = mkey if feature == "tune" else f"{mkey}@{feature}"
        d[key] = [x for x in d.get(key, []) if x != cid]
        _write_json(p, d)

    # ---------- candidates ----------
    def create(self, mkey: str, cfg: dict, meta: dict) -> str:
        cid = config_id(cfg)
        d = self.cdir(mkey, cid)
        if os.path.exists(os.path.join(d, "seal.json")):
            return cid                                   # sealed: identical config already measured
        os.makedirs(d, exist_ok=True)
        _write_json(os.path.join(d, "candidate.json"), {"id": cid, "model_key": mkey, "config": cfg,
                                                       "created_at": time.time(), **meta})
        return cid

    def candidate(self, mkey: str, cid: str) -> dict:
        return _read_json(os.path.join(self.cdir(mkey, cid), "candidate.json"))

    def result(self, mkey: str, cid: str) -> dict | None:
        return _read_json(os.path.join(self.cdir(mkey, cid), "result.json"))

    def write_result(self, mkey: str, cid: str, result: dict) -> None:
        d = self.cdir(mkey, cid)
        if os.path.exists(os.path.join(d, "seal.json")):
            raise SealError(f"{cid} is sealed; a changed result needs a new candidate")
        _write_json(os.path.join(d, "result.json"), result)

    def seal(self, mkey: str, cid: str, lifecycle: str, note: str = "") -> dict:
        d = self.cdir(mkey, cid)
        sp = os.path.join(d, "seal.json")
        if os.path.exists(sp):
            raise SealError(f"{cid} already sealed")
        inv = {}
        for fn in ("candidate.json", "result.json"):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                inv[fn] = _sha(p)
        s = {"id": cid, "lifecycle": lifecycle, "inventory": inv, "sealed_at": time.time(), "note": note}
        _write_json(sp, s)
        return s

    def verify(self, mkey: str, cid: str) -> bool:
        d = self.cdir(mkey, cid)
        s = _read_json(os.path.join(d, "seal.json"))
        if not s:
            return False
        for fn, h in s["inventory"].items():
            p = os.path.join(d, fn)
            if not os.path.exists(p) or _sha(p) != h:
                return False
        return set(s["inventory"]) == {fn for fn in ("candidate.json", "result.json")
                                        if os.path.exists(os.path.join(d, fn))}

    def sealed(self, mkey: str) -> list[dict]:
        base = os.path.join(self.root, "candidates", mkey)
        out = []
        if not os.path.isdir(base):
            return out
        for cid in sorted(os.listdir(base)):
            s = _read_json(os.path.join(base, cid, "seal.json"))
            if s:
                out.append({"id": cid, "seal": s, "candidate": self.candidate(mkey, cid),
                            "result": self.result(mkey, cid), "valid": self.verify(mkey, cid)})
        return out

    def models(self) -> list[str]:
        base = os.path.join(self.root, "candidates")
        return sorted(os.listdir(base)) if os.path.isdir(base) else []

    # ---------- best ----------
    def best(self) -> dict:
        return _read_json(os.path.join(self.root, "best.json"), {})

    def set_best(self, mkey: str, entry: dict) -> None:
        p = os.path.join(self.root, "best.json")
        d = _read_json(p, {})
        d[mkey] = entry
        _write_json(p, d)

    def staleness(self, mkey: str, model_fp: str, image_ids: dict, hw_fp: str) -> list[str]:
        """Reasons the best entry no longer describes reality (=> re-tune)."""
        b = self.best().get(mkey)
        if not b:
            return ["no sealed best"]
        why = []
        if b.get("model_fp") != model_fp:
            why.append("model changed")
        if b.get("hw_fp") != hw_fp:
            why.append("hardware changed")
        img = b.get("image")
        if img in image_ids and b.get("image_id") and image_ids[img] != b["image_id"]:
            why.append(f"image {img} changed")
        return why
