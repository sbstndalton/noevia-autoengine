#!/usr/bin/env python3
"""Measure native greedy token IDs and throughput across simultaneous completions."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import runpy
import threading
import time

checker = runpy.run_path(str(Path(__file__).with_name("engine-token-check.py")))
build_prompts = checker["build_prompts"]
client = checker["client"]
digest = checker["digest"]


def completion(port, timeout, barrier, case, prompt, slot, count):
    request = client(port, timeout)
    data = {
        "prompt": prompt,
        "id_slot": slot,
        "stream": False,
        "return_tokens": True,
        "cache_prompt": False,
        "seed": 42,
        "temperature": 0,
        "top_k": 1,
        "ignore_eos": True,
        "n_predict": count,
        "response_fields": ["tokens", "timings", "id_slot", "truncated"],
    }
    barrier.wait(timeout=30)
    start = time.monotonic()
    result = request("completion", data)
    end = time.monotonic()
    tokens = result["tokens"]
    timing = result["timings"]
    if (len(tokens) != count or any(type(token) is not int or token < 0 for token in tokens)
            or result["id_slot"] != slot or result["truncated"]
            or timing["prompt_n"] != len(prompt) or timing["cache_n"] != 0
            or timing["predicted_ms"] <= 0):
        raise ValueError(f"{case}: expected {count} native tokens from slot {slot}, received {len(tokens)}")
    # Server decode ends slightly before local receipt. On loopback this gives an
    # estimated shared decode window, independent of the measured wall rate.
    first = end - timing["predicted_ms"] / 1000
    return {
        "case": case, "slot": slot, "prompt_tokens": len(prompt), "prompt_sha256": digest(prompt),
        "tokens": tokens, "sha256": digest(tokens), "estimated_ttft_s": first - start,
        "start": start, "first": first, "end": end, "timings": timing,
    }


def measure_wave(args, prompts, count, label):
    barrier = threading.Barrier(len(prompts))
    pool_size = len(prompts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as executor:
        tasks = [executor.submit(completion, args.port, args.timeout, barrier, case, prompt, i, count)
                 for i, (case, prompt) in enumerate(prompts)]
        rows = [task.result() for task in tasks]
    wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
    window = max(row["end"] for row in rows) - min(row["first"] for row in rows)
    generated = count * pool_size
    result = {
        "label": label, "rows": rows, "aggregate_wall_tg": generated / wall,
        "estimated_aggregate_decode_tg": (generated - pool_size) / window if window > 0 else None,
        "estimated_all_slots_decode_overlap_s": max(0, min(row["end"] for row in rows) - max(row["first"] for row in rows)),
    }
    rates = [round(row["timings"]["predicted_per_second"], 2) for row in rows]
    print(f"{label}: prompt_tokens={len(prompts[0][1])} slots={pool_size} per_slot={rates} "
          f"aggregate_decode={result['estimated_aggregate_decode_tg']} aggregate_wall={result['aggregate_wall_tg']:.2f}",
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--slots", type=int, choices=[1, 2, 4], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 14336])
    parser.add_argument("--stress-size", type=int)
    parser.add_argument("--passes", type=int, default=1)
    args = parser.parse_args()
    if args.timeout <= 0 or args.tokens < 2 or args.passes < 1:
        parser.error("positive timeout, at least two tokens and one pass required")
    request = client(args.port, args.timeout)
    prompts = build_prompts(request, args.corpus, args.sizes, 4 * args.passes)
    waves = []
    if args.stress_size:
        stress = build_prompts(request, args.corpus, [args.stress_size], args.slots)
    else:
        stress = []
    for start in range(0, len(prompts), args.slots):
        cases = prompts[start:start + args.slots]
        waves.append(measure_wave(args, cases, args.tokens, cases[0][0]))
    if stress:
        waves.append(measure_wave(args, stress, 32, "context-stress"))
    with args.out.open("x") as out:
        json.dump({"slots": args.slots, "waves": waves}, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()

