#!/usr/bin/env python3
"""Build the fixed mixed-text corpus for the `ctx` step. usage: build-ctx-corpus.py OUT [TOTAL_CHARS]
Same idea and sources as build-corpus.py (the timing corpus), but long enough to fill a 262K prompt with no
repeated text: round-robin 2400-character pieces of Python language documentation, Python standard-library
source, licence texts and /etc/services. A source that runs out is dropped instead of starting over.
Written once; every model is tested on the same file (its sha256 goes into each result)."""
import glob, os, sys, sysconfig
import pydoc_data.topics as topics
out = sys.argv[1]; PIECE = 2400; TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 2400000
def read(p):
    try: return open(p, encoding="utf-8", errors="replace").read()
    except OSError: return ""
std = sysconfig.get_paths()["stdlib"]
src = {
    "docs": "\n\n".join(topics.topics[k] for k in sorted(topics.topics)),
    "code": "\n\n".join(read(p) for p in sorted(glob.glob(os.path.join(std, "*.py")))),
    "legal": "\n\n".join(read(p) for p in sorted(glob.glob("/usr/share/common-licenses/*")) if os.path.isfile(p) and not os.path.islink(p)),
    "table": read("/etc/services"),
}
pos = {k: 0 for k in src}; parts = []; size = 0; order = ["docs", "code", "docs", "legal", "docs", "code", "table", "legal"]; i = 0; used = {k: 0 for k in src}
while size < TOTAL and any(pos[k] < len(src[k]) for k in src):
    k = order[i % len(order)]; i += 1
    if pos[k] >= len(src[k]): continue
    piece = src[k][pos[k]:pos[k] + PIECE]; pos[k] += PIECE
    parts.append(piece); size += len(piece); used[k] += len(piece)
open(out, "w", encoding="utf-8").write("\n\n".join(parts))
print("wrote", out, size, "chars; used per source:", used, "; available:", {k: len(v) for k, v in src.items()})
