#!/usr/bin/env python3
"""List GGUF files and sizes in public Hugging Face repos (no token). usage: hf-list.py REPO..."""
import json, sys, urllib.request, urllib.error
for repo in sys.argv[1:]:
    try:
        meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=30))
    except urllib.error.HTTPError as e:
        print(f"## {repo}: HTTP {e.code}"); continue
    print(f"## {repo}  (gated={meta.get('gated')}, license={(meta.get('cardData') or {}).get('license')}, base={(meta.get('cardData') or {}).get('base_model')})")
    for s in sorted(meta["siblings"], key=lambda s: s.get("size") or 0):
        if s["rfilename"].endswith(".gguf"): print(f"   {(s.get('size') or 0)/1e9:8.2f} GB  {s['rfilename']}")
