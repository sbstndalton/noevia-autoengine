"""Measured rules: static facts + an observation log from which the planner's priors are derived.

rules.json = {
  "facts":        hand-written constraints with sources (tensor split crashes on new images, ...),
  "images":       image key -> {ref, tensor_split_ok, has_perplexity, ...},
  "engines":      engine availability / servability,
  "observations": [ {model, class, engine, image, split, spec, measured{tg,pp}, ceiling{tg,pp}, source} ],
  "levers":       [ {lever, class, engine, ratio_tg, ratio_pp, source} ]   (A/B pairs: with / without)
}
Derived values (efficiency per class, lever gains) are recomputed from the logs on every load, so
ingesting a new sealed candidate updates every later plan ("the rules file updates itself").
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import statistics
import time

DEFAULT_EFF = {"tg": 0.6, "pp": 0.25}


def model_class(is_moe: bool, n_gpus: int, tiered: bool) -> str:
    if tiered:
        return "moe-tiered" if is_moe else "dense-tiered"
    if is_moe:
        return "moe-vram"
    return "dense-1gpu" if n_gpus == 1 else "dense-2gpu"


_MISSING = object()


def merge3(base, ours, disk):
    """Three-way merge of JSON values: ours changed vs base -> ours (dicts recurse per key), else disk."""
    if isinstance(ours, dict) and isinstance(disk, dict) and isinstance(base, dict):
        out = {}
        for k in list(disk.keys()) + [k for k in ours.keys() if k not in disk]:
            b, o, d = base.get(k, _MISSING), ours.get(k, _MISSING), disk.get(k, _MISSING)
            if o is _MISSING:
                if b is _MISSING or d != b:
                    out[k] = d                      # new on disk, or changed there: keep
                continue                            # we deleted it and disk did not change it
            if d is _MISSING:
                if b is _MISSING or o != b:
                    out[k] = o                      # we added or changed it
                continue                            # disk deleted it, we did not touch it
            out[k] = merge3(b if b is not _MISSING else None, o, d)
        return out
    if isinstance(ours, list) and isinstance(disk, list) and isinstance(base, list):
        return disk + [x for x in ours if x not in base and x not in disk]
    return ours if ours != base else disk


class Rules:
    def __init__(self, data: dict, path: str | None = None):
        self.data = data
        self.path = path
        self._base = copy.deepcopy(data)    # what this process loaded: save() writes only what changed since

    # ---------- io ----------
    @staticmethod
    def load(path: str) -> "Rules":
        with open(path) as f:
            return Rules(json.load(f), path)

    def save(self, path: str | None = None) -> None:
        """Three-way merge with the file on disk, under a lock: a long job (an ABAB holds its Rules for ~30 min) must
        not overwrite edits made meanwhile (2026-11-14 04:00Z: 0517 reverted the 27B freeze entry). Keys this process
        did not change keep the disk value; dicts merge per key; lists keep the disk list plus this process's new items."""
        path = path or self.path
        with open(path + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                with open(path) as f:
                    disk = json.load(f)
            except (OSError, ValueError):
                disk = None
            out = merge3(self._base, self.data, disk) if disk is not None else self.data
            out["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(out, f, indent=1, sort_keys=False)
                f.write("\n")
            os.replace(tmp, path)
        self.data = out
        self._base = copy.deepcopy(out)

    # ---------- facts ----------
    @property
    def facts(self) -> dict:
        return self.data.get("facts", {})

    def fact(self, key: str, default=None):
        v = self.facts.get(key, default)
        return v["value"] if isinstance(v, dict) and "value" in v else v

    @property
    def images(self) -> dict:
        return self.data.get("images", {})

    def image_key(self, ref: str) -> str:
        for k, v in self.images.items():
            if v.get("ref") == ref or k == ref:
                return k
        return ref

    @property
    def engines(self) -> dict:
        return self.data.get("engines", {})

    # ---------- observations ----------
    @property
    def observations(self) -> list:
        return self.data.setdefault("observations", [])

    @property
    def levers(self) -> list:
        return self.data.setdefault("levers", [])

    def add_observation(self, obs: dict) -> None:
        key = obs.get("candidate_id")
        if key and any(o.get("candidate_id") == key for o in self.observations):
            return
        self.observations.append(obs)

    def add_lever(self, lev: dict) -> None:
        key = (lev.get("lever"), lev.get("candidate_ids") and tuple(lev["candidate_ids"]))
        if key[1] and any((l.get("lever"), l.get("candidate_ids") and tuple(l["candidate_ids"])) == key
                          for l in self.levers):
            return
        self.levers.append(lev)

    # ---------- measured best (ITERATIONS 041a/043a: measured beats predicted) ----------
    @property
    def measured_best(self) -> dict:
        """model_key -> {config, measured{tg, tg_4k, pp, yardstick}, src, label}; the planners rank it first."""
        mb = self.data.get("measured_best")
        return mb if isinstance(mb, dict) else {}

    @property
    def measured_fit(self) -> list:
        """[{model, image, ctx, config, ok, src, ...}]: configs measured to load at a ctx (planner measured_fit_row)."""
        mf = self.data.get("measured_fit")
        return mf if isinstance(mf, list) else []

    def set_measured_best(self, key: str, entry: dict) -> None:
        for k in ("config", "measured", "src", "label"):
            if k not in entry:
                raise ValueError(f"measured_best entry for {key} lacks {k!r}")
        if entry["config"].get("image") not in self.images:
            raise ValueError(f"measured_best image {entry['config'].get('image')!r} is not a rules image")
        mb = self.data.get("measured_best")
        if not isinstance(mb, dict):
            mb = self.data["measured_best"] = {}
        mb[key] = entry

    # ---------- derived priors ----------
    def _effs(self, metric: str, **match) -> list[float]:
        out = []
        for o in self.observations:
            if o.get("spec"):          # speculative runs are lever data, not base efficiency
                continue
            if all(o.get(k) == v for k, v in match.items() if v is not None):
                c = (o.get("ceiling") or {}).get(metric)
                v = (o.get("measured") or {}).get(metric)
                if c and v:
                    oh = o.get("overhead_ms", 0.0) if metric == "tg" else 0.0
                    t_meas = 1e3 / v - oh                  # fixed sync time is not bandwidth inefficiency
                    out.append((1e3 / c) / t_meas if t_meas > 0 else v / c)
        return out

    def efficiency(self, metric: str, cls: str, engine: str, image: str, split: str,
                   model: str | None = None) -> tuple[float, str]:
        """Median measured/ceiling for the closest observed group. Returns (eff, basis)."""
        if model:
            e = self._effs(metric, geom=model, cls=cls, engine=engine, image=image, split=split)
            if e:
                return statistics.median(e), "same model"
            e = self._effs(metric, geom=model, cls=cls, engine=engine, split=split)
            if e:
                f = self.image_factor(metric, image, engine) / self.image_factor(
                    metric, self._obs_image(model, cls, split), engine)
                return statistics.median(e) * f, f"same model x image {f:.2f}"
        for keys, label in (((cls, engine, image, split), "exact"), ((cls, engine, image, None), "class+image"),
                            ((cls, engine, None, split), "class+split"), ((cls, engine, None, None), "class")):
            e = self._effs(metric, **dict(zip(("cls", "engine", "image", "split"), keys)))
            if e:
                f = 1.0
                if label in ("class+split", "class") and image:
                    f = self.image_factor(metric, image, engine)
                return statistics.median(e) * f, label + (f" x image {f:.2f}" if f != 1.0 else "")
        e = self._effs(metric, engine=engine)
        if e:
            return statistics.median(e), "engine"
        return DEFAULT_EFF[metric], "default"

    def _obs_image(self, model: str, cls: str, split: str) -> str:
        for o in self.observations:
            if o.get("geom") == model and o.get("cls") == cls and o.get("split") == split and not o.get("spec"):
                return o["image"]
        return self.fact("baseline_image", "prod")

    def image_factor(self, metric: str, image: str, engine: str) -> float:
        """How much faster image X is than the baseline image, from models measured on both."""
        base = self.fact("baseline_image", "prod")
        if image == base:
            return 1.0
        ratios = []
        by = {}
        for o in self.observations:
            if o.get("engine") != engine or o.get("spec"):
                continue
            v = (o.get("measured") or {}).get(metric)
            if v:
                by.setdefault((o["model"], o.get("split"), o.get("cls")), {}).setdefault(o["image"], []).append(v)
        for imgs in by.values():
            if image in imgs and base in imgs:
                ratios.append(statistics.median(imgs[image]) / statistics.median(imgs[base]))
        return statistics.median(ratios) if ratios else 1.0

    def lever_gain(self, lever: str, cls: str, engine: str, metric: str = "tg") -> tuple[float, int]:
        """Median with/without ratio for a lever (e.g. 'spec:draft-mtp') in a class; (1.0, 0) if unknown."""
        key = "ratio_" + metric
        vals = [l[key] for l in self.levers if l.get("lever") == lever and l.get("cls") == cls
                and l.get("engine") == engine and l.get(key)]
        if not vals:
            # borrow only from a sibling class with the same memory regime (never tiered <-> VRAM)
            tiered = cls.endswith("tiered")
            vals = [l[key] for l in self.levers if l.get("lever") == lever and l.get("engine") == engine
                    and l.get(key) and l.get("cls", "").split("-")[0] == cls.split("-")[0]
                    and l.get("cls", "").endswith("tiered") == tiered]
        return (statistics.median(vals), len(vals)) if vals else (1.0, 0)

    def geom_lever_gain(self, lever: str, cls: str, engine: str, metric: str, geom: str) -> tuple[float, int]:
        """Median ratio of a lever measured on this model geometry only (no borrowing from other models / classes);
        (1.0, 0) if unknown. For layout levers whose evidence does not transfer across architectures."""
        key = "ratio_" + metric
        vals = [l[key] for l in self.levers if l.get("lever") == lever and l.get("cls") == cls
                and l.get("engine") == engine and l.get("geom") == geom and l.get(key)]
        return (statistics.median(vals), len(vals)) if vals else (1.0, 0)

    def n_obs(self, cls: str, engine: str, image: str) -> int:
        return sum(1 for o in self.observations if o.get("cls") == cls and o.get("engine") == engine
                   and o.get("image") == image)
