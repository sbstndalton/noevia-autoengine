#!/usr/bin/env python3
"""Capture and compare greedy llama-server token IDs and timing."""
import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


PROMPTS = (
    "Give a concise explanation of why a glass of ice water collects droplets.",
    "Write Python code to merge overlapping intervals. Include one example.",
    "All the blue boxes are empty. This box contains a coin. Can it be blue? Explain.",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def client(port, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/{path}",
            data=canonical(payload),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    return request


def build_prompts(request, corpus_path, sizes, runs):
    prompts = [(f"short-{index}", prompt) for index, prompt in enumerate(PROMPTS, 1)]
    if corpus_path:
        corpus = corpus_path.read_text(encoding="utf-8")
        prompts = []
        for size in sizes:
            for run in range(runs):
                offset = run * 65_536
                source = corpus[offset : offset + size * 12]
                ids = request("tokenize", {"content": source, "add_special": True})["tokens"]
                suffix = request("tokenize", {
                    "content": "\n\nSummarize the text above, with examples.\n\nSummary:",
                    "add_special": False,
                })["tokens"]
                if len(ids) < size or size <= len(suffix):
                    raise ValueError(f"corpus cannot supply {size} tokens at offset {offset}")
                prompts.append((f"{size}-{run+1}", ids[:size-len(suffix)] + suffix))

    return prompts


def capture(args):
    request = client(args.port, args.timeout)
    prompts = build_prompts(request, args.corpus, args.sizes, args.runs)
    if args.case:
        prompts = [row for row in prompts if row[0] in args.case]
        if len(prompts) != len(set(args.case)):
            raise ValueError('unknown prompt case')

    def complete(prompt, n_predict):
        return request("completion", {
            "prompt": prompt,
            "stream": False,
            "return_tokens": True,
            "cache_prompt": False,
            "seed": 42,
            "temperature": 0,
            "top_k": 1,
            "ignore_eos": True,
            "n_probs": args.n_probs,
            "post_sampling_probs": False,
            "n_predict": n_predict,
        })

    rows = []
    for name, prompt in prompts:
        if args.corpus and len(prompt) < 49152:
            raise ValueError(f"{name}: measured prompts must contain at least 49152 native token IDs")
        response = complete(prompt, args.tokens)
        tokens = response["tokens"]
        timings = response["timings"]
        if (not isinstance(tokens, list) or len(tokens) != args.tokens
                or any(type(token) is not int or token < 0 for token in tokens)
                or response.get("truncated") is True
                or (isinstance(prompt, list) and timings["prompt_n"] != len(prompt))):
            raise ValueError(f"{name}: expected a full, uncached completion with native token IDs")
        row = {
            "case": name,
            "prompt_sha256": digest(prompt),
            "tokens": tokens,
            "sha256": digest(tokens),
            "timings": timings,
        }
        if args.n_probs:
            probs = response["completion_probabilities"]
            if len(probs) != len(tokens) or any(stat["id"] != token or not stat["top_logprobs"]
                                                for stat, token in zip(probs, tokens)):
                raise ValueError(f"{name}: expected ranked target probabilities for every token")
            row["top_logprobs"] = [
                [[entry["id"], entry["logprob"]] for entry in stat["top_logprobs"]] for stat in probs
            ]
        rows.append(row)
        print(f"{name}: pp={timings['prompt_per_second']:.2f} tg={timings['predicted_per_second']:.2f} "
              f"sha256={row['sha256']} drafted={timings.get('draft_n', 0)}", flush=True)
        if args.idle:
            time.sleep(args.idle)
    if args.require_draft and not all(row["timings"].get("draft_n", 0) > 0 for row in rows):
        raise ValueError("drafting was not exercised on every prompt")
    result = {
        "version": 1,
        "label": args.label,
        "sha256": digest([[row["case"], row["prompt_sha256"], row["tokens"]] for row in rows]),
        "rows": rows,
    }
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    if args.corpus:
        for size in args.sizes:
            group = [row["timings"] for row in rows if row["case"].startswith(f"{size}-")]
            pp = statistics.median(row["prompt_per_second"] for row in group)
            tg = statistics.median(row["predicted_per_second"] for row in group)
            print(f"median {size}: pp={pp:.2f} tg={tg:.2f}")
    print(f"suite sha256={result['sha256']}")


def compare(args):
    left = json.loads(args.baseline.read_text(encoding="utf-8"))
    right = json.loads(args.candidate.read_text(encoding="utf-8"))
    for dump in (left, right):
        rows = dump["rows"]
        if (dump["version"] != 1 or not rows or any(digest(r["tokens"]) != r["sha256"] for r in rows)
                or digest([[r["case"], r["prompt_sha256"], r["tokens"]] for r in rows]) != dump["sha256"]):
            raise ValueError("invalid capture or hash")
    a, b = left["rows"], right["rows"]
    if [(r["case"], r["prompt_sha256"]) for r in a] != [(r["case"], r["prompt_sha256"]) for r in b]:
        raise ValueError("captures use different prompts or case order")
    if args.spec and (any(r["timings"].get("draft_n", 0) for r in a)
                      or not all(r["timings"].get("draft_n", 0) > 0 for r in b)):
        raise ValueError("expected plain greedy baseline and a candidate that drafted on every prompt")

    mismatches = 0
    for left_row, right_row in zip(a, b):
        x, y = left_row["tokens"], right_row["tokens"]
        if x == y:
            print(f"{left_row['case']}: match {left_row['sha256']}")
            continue
        mismatches += 1
        index = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        print(f"{left_row['case']}: differ at token {index + 1}, "
              f"{x[index:index+1]} vs {y[index:index+1]} (lengths {len(x)}/{len(y)})")
        if "top_logprobs" in left_row and "top_logprobs" in right_row and index < min(len(x), len(y)):
            left_probs = left_row["top_logprobs"][index]
            right_probs = right_row["top_logprobs"][index]
            print(f"  target top logprobs: {left_probs} / {right_probs}")
    print(f"{len(a)-mismatches}/{len(a)} equal. SHA-256 {left['sha256']} / {right['sha256']}")
    return int(mismatches > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("capture")
    run.add_argument("--port", type=int, required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--tokens", type=int, default=96)
    run.add_argument("--timeout", type=int, default=300)
    run.add_argument("--require-draft", action="store_true")
    run.add_argument("--corpus", type=Path)
    run.add_argument("--sizes", type=int, nargs="+", default=[49152])
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--case", action="append", help="Only capture this named prompt case. Repeat to select multiple.")
    run.add_argument("--n-probs", type=int, choices=range(11), default=0,
                     help="Capture pre-sampling target probabilities for diagnosis. Use 0 for timing.")
    run.add_argument("--idle", type=float, default=0)
    check = sub.add_parser("compare")
    check.add_argument("baseline", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--spec", action="store_true")
    args = parser.parse_args()
    if args.action == "capture" and (not 0 < args.port <= 65535 or args.tokens < 1
            or args.timeout < 1 or args.idle < 0 or args.runs < 1
            or any(size < 49152 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes)):
        parser.error("invalid capture options; measured prompt sizes must be at least 49152")
    try:
        if args.action == "capture":
            capture(args)
            return 0
        return compare(args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"engine-token-check: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
