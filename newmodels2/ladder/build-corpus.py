#!/usr/bin/env python3
"""Build the fixed mixed-text corpus for timing prompts. usage: build-corpus.py OUT
Round-robin 2400-character pieces of: Python language documentation (prose with examples), Python
standard-library source (code), licence texts (legal prose) and /etc/services (table data).
Written once; every model is timed on the same file (its sha256 goes into each result)."""
import glob, os, sys, sysconfig
import pydoc_data.topics as topics
out = sys.argv[1]; PIECE = 2400; TOTAL = 420000
def read(p):
    try: return open(p, encoding="utf-8", errors="replace").read()
    except OSError: return ""
std = sysconfig.get_paths()["stdlib"]
src = {
    "docs": "\n\n".join(topics.topics[k] for k in sorted(topics.topics)),
    "code": "\n\n".join(read(os.path.join(std, f)) for f in ("argparse.py", "textwrap.py", "heapq.py", "json/decoder.py", "csv.py", "shlex.py", "statistics.py")),
    "legal": "\n\n".join(read(p) for p in sorted(glob.glob("/usr/share/common-licenses/*")) if os.path.isfile(p) and not os.path.islink(p)),
    "table": read("/etc/services"),
}
pos = {k: 0 for k in src}; parts = []; size = 0; order = ["docs", "code", "docs", "legal", "docs", "code", "table", "legal"]; i = 0
while size < TOTAL:
    k = order[i % len(order)]; i += 1; s = src[k]
    if not s: continue
    piece = s[pos[k]:pos[k] + PIECE]; pos[k] = (pos[k] + PIECE) % max(len(s) - PIECE, 1)
    parts.append(piece); size += len(piece)
open(out, "w", encoding="utf-8").write("\n\n".join(parts))
print("wrote", out, size, "chars", {k: len(v) for k, v in src.items()})
