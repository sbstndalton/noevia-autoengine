#!/usr/bin/env python3
"""Build the frozen natural-text filler for the long-context yardstick (council r5 item 7): bench/longctx/corpus-v1.txt.

Source: the MIT-licensed llama.cpp markdown in engine/llama (git-tracked *.md; docs/ first, then the rest, each part
sorted by path), with fenced code blocks, tables, HTML and badge lines removed. Our own notes (AE-PORTS, SSD-PORT,
VBATCH, HOTX), AGENTS/CLAUDE, vendored and licence trees are left out. The file is frozen (v1): later llama.cpp
merges do not change it, so long-context rows stay comparable. Rebuild only for a new version (corpus-v2.txt).
  python3 tools/longctx_corpus.py [--out bench/longctx/corpus-v1.txt]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA = os.path.join(ROOT, "engine", "llama")
SKIP = re.compile(r"^(vendor/|licenses/|build|.*/vendor/|.*/vendors/|AE-PORTS\.md$|SSD-PORT\.md$|VBATCH\.md$|HOTX\.md$|"
                  r"AGENTS\.md$|CLAUDE\.md$)")
HEADER_END = "=== corpus start ===\n"


def clean(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    lines = [l for l in text.splitlines() if not l.lstrip().startswith(("|", "<", "![", "[!["))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def build() -> tuple[str, list[str], str]:
    files = subprocess.run(["git", "ls-files", "*.md"], cwd=LLAMA, capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if not SKIP.match(f)]
    files = sorted(f for f in files if f.startswith("docs/")) + sorted(f for f in files if not f.startswith("docs/"))
    parts, used = [], []
    for f in files:
        with open(os.path.join(LLAMA, f), errors="replace") as fh:
            t = clean(fh.read())
        if len(t) > 200:
            parts.append(t)
            used.append(f)
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "engine/llama"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    return "\n\n".join(parts) + "\n", used, commit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "longctx", "corpus-v1.txt"))
    a = ap.parse_args()
    body, used, commit = build()
    head = ("Long-context yardstick filler v1 (autoengine, council r5 item 7). Text from the llama.cpp documentation,\n"
            "MIT License, Copyright (c) 2023-2026 The ggml authors (see engine/llama/LICENSE). Cleaned: code blocks,\n"
            f"tables and HTML removed. Built from autoengine engine/llama at {commit}, {len(used)} files.\n"
            f"sha256 of the corpus body: {hashlib.sha256(body.encode()).hexdigest()}\n" + HEADER_END)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(head + body)
    with open(os.path.splitext(a.out)[0] + ".files.txt", "w") as f:
        f.write("\n".join(used) + "\n")
    print(a.out, len(body), "chars", len(body.split()), "words", len(used), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
