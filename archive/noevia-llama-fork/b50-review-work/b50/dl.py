#!/usr/bin/env python3
# Sequential, resumable, sha256-verified Hugging Face downloads into /srv/noevia-models/candidates/hf-downloads/<name>/
import json,hashlib,os,subprocess,sys,time,urllib.request
ROOT="/srv/noevia-models/candidates/hf-downloads"
JOBS=[
 ("heretic-9b","mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF",["DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf"]),
 ("heretic-9b-mtp","prithivMLmods/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-MTP-GGUF",["DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf"]),
 ("qwen3.8-27b","unsloth/Qwen3.8-27B-GGUF",["Qwen3.8-27B-UD-Q4_K_XL.gguf","MTP/mtp-Qwen3.8-27B-Q4_0.gguf"]),
 ("flint","unsloth/flint-GGUF",["flint-UD-Q4_K_XL.gguf"]),
 ("ripple-65b","AtomicChat/Ripple-65B-Preview-GGUF",["Ripple-65B-Preview-AD-IQ3_XXS.gguf"]),
 ("qwen3.8-flash-next","unsloth/Qwen3.8-Flash-Next-GGUF",["MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf","UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf","UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf","UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf"]),
]
only=sys.argv[1:]
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<24),b""): h.update(b)
    return h.hexdigest()
for name,repo,files in JOBS:
    if only and name not in only: continue
    meta={s["rfilename"]:s for s in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true"))["siblings"]}
    for fn in files:
        if fn not in meta: print("MISSING in repo",name,fn,flush=True); continue
        m=meta[fn]; size=m["size"]; want=(m.get("lfs") or {}).get("sha256")
        d=f"{ROOT}/{name}/{os.path.dirname(fn)}".rstrip("/"); os.makedirs(d,exist_ok=True); p=f"{ROOT}/{name}/{fn}"
        if os.path.exists(p) and os.path.getsize(p)==size:
            if not want or sha(p)==want: print("OK already",name,fn,flush=True); continue
            print("BAD sha, re-downloading",name,fn,flush=True); os.remove(p)   # full size but corrupt: -C - cannot repair it
        if os.path.exists(p) and os.path.getsize(p)>size: os.remove(p)        # longer than the blob: resume can only fail
        t=time.time(); print("GET",name,fn,round(size/1e9,2),"GB",flush=True)
        for attempt in range(6):
            # -f: an HTTP error must not write (append, with -C -) an HTML error page into the partial file
            r=subprocess.call(["curl","-fsS","-L","-C","-","--retry","3","-o",p,f"https://huggingface.co/{repo}/resolve/main/{fn}"])
            if r==0 and os.path.exists(p) and os.path.getsize(p)==size: break
            if os.path.exists(p) and os.path.getsize(p)>size: os.remove(p)
            time.sleep(10)
        ok=os.path.exists(p) and os.path.getsize(p)==size and (not want or sha(p)==want)
        print("DONE" if ok else "FAILED-VERIFY",name,fn,f"{size/1e6/(time.time()-t):.0f} MB/s",flush=True)
