#!/usr/bin/env python3
"""Compare target log-probabilities across captures up to first token divergence."""
import argparse
import json
from pathlib import Path


def compare(left, right):
    for a, b in zip(left["rows"], right["rows"], strict=True):
        if (a["case"], a["prompt_sha256"]) != (b["case"], b["prompt_sha256"]):
            raise ValueError("mismatched prompts")
        first_delta = None
        changed = 0
        greatest = 0.0
        split = None
        for pos, (t_a, t_b, p_a, p_b) in enumerate(
            zip(a["tokens"], b["tokens"], a["top_logprobs"], b["top_logprobs"], strict=True), 1
        ):
            s_a, s_b = dict(p_a), dict(p_b)
            largest = max([abs(s_a[k] - s_b[k]) for k in s_a.keys() & s_b.keys()], default=0.0)
            greatest = max(greatest, largest)
            if p_a != p_b:
                changed += 1
                if first_delta is None:
                    first_delta = pos
            if t_a != t_b:
                split = (pos, t_a, t_b, p_a[:2], p_b[:2])
                break
        a_draft = a["timings"].get("draft_n", 0)
        b_draft = b["timings"].get("draft_n", 0)
        print(f"{a['case']} draft_n={a_draft}/{b_draft} first_logprob_change={first_delta} "
              f"positions_with_drift={changed} max_shared_delta={greatest:.6f} divergence={split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    compare(json.loads(args.first.read_text()), json.loads(args.second.read_text()))


if __name__ == "__main__":
    main()

