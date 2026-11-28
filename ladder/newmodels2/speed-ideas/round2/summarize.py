#!/usr/bin/env python3
"""Summarize matched steady-state timings, draft acceptance, and token identity."""
import argparse
import json
from pathlib import Path
import statistics


def capture(path):
    return {row["case"]: row for row in json.loads(path.read_text())["rows"]}


def med(rows, key):
    return statistics.median(row["timings"][key] for row in rows)


def timing(root, prefix, baseline):
    base = capture(root / baseline / "timing-first/tokens.json")
    configs = sorted(root.glob(prefix + "*"))
    print("| Config / run | Prompt | Prefill tok/s | Decode tok/s | Draft accepted | Exact vs base | Paired decode vs base |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for config in configs:
        for run in sorted(config.glob("timing-*/tokens.json")):
            observed = capture(run)
            if not set(observed).issubset(base):
                continue
            for size in sorted({int(key.split("-")[0]) for key in observed}):
                keys = [key for key in observed if key.startswith(f"{size}-")]
                rows = [observed[key] for key in keys]
                for key in keys:
                    if observed[key]["prompt_sha256"] != base[key]["prompt_sha256"]:
                        raise ValueError(f"{config.name} {key}: input differs")
                drafts = sum(row["timings"].get("draft_n", 0) for row in rows)
                accepted = sum(row["timings"].get("draft_n_accepted", 0) for row in rows)
                same = sum(observed[key]["tokens"] == base[key]["tokens"] for key in keys)
                ratios = [100 * (observed[key]["timings"]["predicted_per_second"]
                                 / base[key]["timings"]["predicted_per_second"] - 1) for key in keys]
                change = ", ".join(f"{ratio:+.1f}%" for ratio in ratios)
                print(f"| {config.name.removeprefix('ladder-speed2-')}/{run.parent.name} | {size} "
                      f"| {med(rows, 'prompt_per_second'):.2f} | {med(rows, 'predicted_per_second'):.2f} "
                      f"| {accepted}/{drafts} | {same}/{len(rows)} | {change} |")


def slots(root, prefix):
    def waves(n):
        path = root / f"ladder-speed2-{prefix}-slots{n}/timing-first/slots.json"
        return json.loads(path.read_text())["waves"]

    baseline = {row["case"]: row for wave in waves(1) for row in wave["rows"]}
    print("| Slots | Prompt / wave | Per-slot decode tok/s | Estimated aggregate decode tok/s | Wall tok/s | Exact vs one slot |")
    print("|---:|---|---|---:|---:|---|")
    for n in (1, 2, 4):
        for wave in waves(n):
            same, checked = 0, 0
            rows = wave["rows"]
            for row in rows:
                reference = baseline.get(row["case"])
                if reference is None or wave["label"] == "context-stress":
                    continue
                assert reference["prompt_sha256"] == row["prompt_sha256"]
                checked += 1
                if reference["tokens"] == row["tokens"]:
                    same += 1
                else:
                    i = next(i for i, (a, b) in enumerate(zip(reference["tokens"], row["tokens"]), 1) if a != b)
                    print(f"<!-- {prefix} np={n} {row['case']} slot {row['slot']} first mismatch "
                          f"{i}: {reference['tokens'][i-1]} vs {row['tokens'][i-1]} -->")
            rates = ", ".join(f"{row['timings']['predicted_per_second']:.2f}" for row in rows)
            print(f"| {n} | {rows[0]['prompt_tokens']} / {wave['label']} | {rates} "
                  f"| {wave['estimated_aggregate_decode_tg']:.2f} | {wave['aggregate_wall_tg']:.2f} "
                  f"| {same}/{checked} |")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["flash", "dense", "flash-slots", "dense-slots"])
    p.add_argument("--baseline")
    args = p.parse_args()
    results = Path(__file__).resolve().parent / "results"
    if args.suite.endswith("-slots"):
        slots(results, args.suite.removesuffix("-slots"))
    else:
        baseline = args.baseline or {"flash": "ladder-speed2-flash-d2", "dense": "ladder-speed2-dense-q8-plain"}[args.suite]
        timing(results, "ladder-speed2-" + args.suite + "-", baseline)


if __name__ == "__main__":
    main()

