#!/usr/bin/env python3
"""Insert measured B50 speed rows in the ladder's results log."""
from pathlib import Path
import argparse
import re

ROOT = Path.home() / "noevia-work"
CARD = ROOT / "agents/newmodels2/ladder/MODEL-SCORECARD.md"
ROWS = (
    "| 2026-11-20 | Qwen3.8 Flash-Next | GSQ-RCO IQ3_XXS + Q4_K_M MTP head | GPU0+GPU1+RAM, auto placement | SYCL 5f60181-master | 32K / f16, 128K / f16 | 9/9 exact greedy token sequences across two depth-2 starts | 20.57 / 18.01 at 4K/14K (plain 14.65 / 14.07) | native completion, no first-answer split | 131,072 (10/10 at 116,878 input tokens) | 0800-speed2-18b, 19a, 19b | MTP depth 2; auto placement; prefill 200.84 / 194.15 at 4K/14K; GPU0 guard 4,500 MiB. |",
    "| 2026-11-20 | Qwen3.8-27B V3.1 | UD-Q4_K_XL (Unsloth) | GPU0+GPU1, tensor split 8150:14255 | SYCL 5f60181-master | 32K / q8_0 | 6/6 exact greedy token sequences across the two wider MTP starts | 25.54 / 23.29 at 4K/14K | native completion, no first-answer split | 32K allocated; 128K validation tracked separately | 0800-speed2-44b, 46, 47 | 1024 microbatch prefill 472.13 / 460.78 at 4K/14K vs 407.89 / 397.86 at 512. |",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="Additional measured Markdown rows")
    args = parser.parse_args()
    rows = ROWS if args.rows is None else tuple(args.rows.read_text().splitlines())
    if not rows or any(not re.fullmatch(r"\| 2026-11-20 \|.+\|", row) for row in rows):
        parser.error("expected dated Markdown scorecard rows")
    current = CARD.read_text()
    addition = "\n".join(row for row in rows if row not in current)
    if not addition:
        return
    boundary = "\n\n## Context\n"
    if current.count(boundary) != 1:
        raise ValueError("expected one Context heading")
    updated = current.replace(boundary, "\n" + addition + boundary)
    for attempt in range(1, 100):
        stage = CARD.with_name(f".MODEL-SCORECARD.speed3-{attempt}.new")
        try:
            with stage.open("x") as output:
                output.write(updated)
        except FileExistsError:
            continue
        if CARD.read_text() != current:
            raise RuntimeError(f"scorecard changed concurrently; preserved draft at {stage}")
        stage.replace(CARD)
        return
    raise RuntimeError("no unused staging path")


if __name__ == "__main__":
    main()

