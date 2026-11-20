#!/usr/bin/env python3
"""Compare the 27B microbatch quality run and its earlier reference."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

WORK = Path.home() / "noevia-work"
LADDER = WORK / "agents/newmodels2/ladder"
BASE = "ladder-qwen38-27b-q4-2gpu-tensor-kvq8"
CANDIDATE = BASE + "-g1bias-ub1024"
P1_TASKS = (
    "mmlu_pro", "gpqa", "ifeval", "svg_art", "math",
    "math_tools", "humaneval", "humaneval_tools", "mbpp",
)


def p1(conf):
    root = WORK / "evals/results/runs/ladder-p1" / conf
    scores = {}
    for task in P1_TASKS:
        path = root / task
        jobs = sorted(path.glob("*.eval"))
        if len(jobs) != 1 or json.loads((path / "run.json").read_text())["rc"]:
            raise ValueError(f"expected one completed run at {path}")
        with ZipFile(jobs[0]) as archive:
            header = json.loads(archive.read("header.json"))
            result = header["results"]
            if header["status"] != "success" or result["completed_samples"] != result["total_samples"]:
                raise ValueError(f"incomplete run: {jobs[0]}")
            score, = result["scores"]
            metric = "final_acc" if task == "ifeval" else "accuracy"
            cap = sum(
                any(choice.get("stop_reason") == "max_tokens"
                    for choice in json.loads(archive.read(name))["output"]["choices"])
                for name in archive.namelist() if name.startswith("samples/") and name.endswith(".json")
            )
        scores[task] = {"score": 100 * score["metrics"][metric]["value"],
                        "n": result["total_samples"], "max_tokens": cap}
    return scores


def context(conf):
    raw = json.loads((LADDER / "results/ctx" / conf / "131072/result.json").read_text())
    fields = ("ctx", "status", "kv_type", "kv_location", "prompt_sha256", "prompt_tokens",
              "recalled", "n_needles", "first_answer_s", "prefill_tps", "decode_tps",
              "gpu_vram_peak_mib", "spilled")
    result = {field: raw[field] for field in fields}
    result["answer_sha256"] = hashlib.sha256(raw["answer"].encode()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", choices=("p1", "context"))
    args = parser.parse_args()
    if args.report == "context":
        result = {"baseline": context(BASE + "-g1bias"), "candidate": context(CANDIDATE)}
    else:
        base, candidate = p1(BASE), p1(CANDIDATE)
        if any(base[key]["n"] != candidate[key]["n"] for key in P1_TASKS):
            raise ValueError("P1 task sample counts differ")
        result = {"baseline": base, "candidate": candidate,
                  "mean_baseline": mean(row["score"] for row in base.values()),
                  "mean_candidate": mean(row["score"] for row in candidate.values())}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

