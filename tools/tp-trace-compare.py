#!/usr/bin/env python3
"""Compare one target row across independent SYCL tensor-parallel traces."""
import argparse
from collections import Counter
from pathlib import Path
import re

UBATCH = re.compile(r"\[tp-ubatch\] kind=(\d+) pos=(\d+) rows=(\d+)")
TENSOR = re.compile(
    r"\[tp-trace\] graph=\S+ sub=(\d+) dev=(\d+) node=(\d+) phase=(\w+) op=(\S+) "
    r"name=(.*?) shape=(\d+),(\d+),(\d+),(\d+) hash=([0-9a-f,]+)"
)


def read_target(log, pos, rows, occurrence):
    counts = Counter()
    frame = None
    for line in log.open():
        match = UBATCH.search(line)
        if match:
            kind, position, n_rows = map(int, match.groups())
            if frame is not None:
                return frame
            if kind == 0 and position == pos and n_rows == rows:
                counts[(position, n_rows)] += 1
                if counts[(position, n_rows)] == occurrence:
                    frame = []
        elif frame is not None and (match := TENSOR.search(line)):
            sub, dev, node, phase, op, name, n0, n1, n2, n3, raw = match.groups()
            frame.append((int(sub), int(dev), int(node), phase, op, name,
                          tuple(map(int, (n0, n1, n2, n3))), raw.split(",")))
    if frame is None:
        raise ValueError(f"{log}: no target frame for pos={pos}, rows={rows}, occurrence={occurrence}")
    return frame


def rows(frame, sample):
    seen = Counter()
    result = {}
    for sub, dev, node, phase, op, name, shape, hashes in frame:
        identity = (dev, phase, op, name)
        count = seen[identity]
        seen[identity] += 1
        result[identity + (count,)] = (sub, node, shape, hashes[sample])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--pos", type=int, required=True)
    parser.add_argument("--right-pos", type=int, help="start position of the right batch, defaults to --pos")
    parser.add_argument("--left-rows", type=int, required=True)
    parser.add_argument("--right-rows", type=int)
    parser.add_argument("--left-occurrence", type=int, default=1)
    parser.add_argument("--right-occurrence", type=int, default=1)
    parser.add_argument("--sample", choices=(0, 1, 2), type=int, default=0, help="first, middle or last sampled row")
    parser.add_argument("--right-sample", choices=(0, 1, 2), type=int,
                        help="sample a later verify row when the right batch starts earlier")
    args = parser.parse_args()

    left = rows(read_target(args.left, args.pos, args.left_rows, args.left_occurrence), args.sample)
    right_pos = args.pos if args.right_pos is None else args.right_pos
    right_sample = args.sample if args.right_sample is None else args.right_sample
    right = rows(read_target(args.right, right_pos, args.right_rows or args.left_rows, args.right_occurrence),
                 right_sample)
    comparable = len(left.keys() & right.keys())
    if comparable == 0:
        parser.error("no mutually identified tensor rows")
    different = 0
    for key, a in left.items():
        b = right.get(key)
        if b is None or a[3] == b[3]:
            continue
        different += 1
        if different <= 12:
            print(f"{key}: sub,node,shape,hash left={a} right={b}")
    print(f"different={different} comparable={comparable} only_left={len(left)-comparable} only_right={len(right)-comparable}")


if __name__ == "__main__":
    main()
