#!/usr/bin/env python3
# Sequential, resumable, sha256-verified HF downloads into /srv/noevia-models/candidates/hf-downloads/<name>/
# (adapted from ~/noevia-work/bigmodel/dl.py). Refuses to start a file if free space would drop below 80 GB.
import json,hashlib,os,shutil,subprocess,sys,time,urllib.request
ROOT="/srv/noevia-models/candidates/hf-downloads"; KEEP=80e9
JOBS=[
 ("nemotron-lightning-30b","unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",["NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf"]),
 ("muse-glimmer-30b","unsloth/Muse-Glimmer-30B-GGUF",["Muse-Glimmer-30B-UD-Q6_K_XL.gguf"]),
 ("nanbeige43-33b","bartowski/Nanbeige_Nanbeige4.3-33B-GGUF",["Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf"]),
 ("lfm25-24b-a2b","unsloth/LFM2.5-24B-A2B-GGUF",["LFM2.5-24B-A2B-UD-Q6_K_XL.gguf"]),
 ("granite42-30b","lmstudio-community/granite-4.2-30b-GGUF",["granite-4.2-30b-Q4_K_M.gguf"]),
 ("axion-35b","mradermacher/Axion-1.0-35B-GGUF",["Axion-1.0-35B.Q5_K_M.gguf"]),
 ("mellum21-12b","JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF",["Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf"]),
 ("nemotron-bolt-74b","unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF",[f"UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-0000{i}-of-00003.gguf" for i in (1,2,3)]),
 ("nemotron-dory-4b","nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",["NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"]),
 ("nemotron-bolt-e4b","unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",["NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf"]),
 ("nemotron-super-120b","unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF",[f"UD-IQ3_XXS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-IQ3_XXS-0000{i}-of-00003.gguf" for i in (1,2,3)]),
 ("deepseek-v41-flash","unsloth/DeepSeek-V4.1-Flash-1017-GGUF",[f"UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-0000{i}-of-00005.gguf" for i in (1,2,3,4,5)]),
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
        if fn not in meta: print("MISSING",name,fn,[k for k in meta if k.endswith(".gguf")][:20],flush=True); continue
        m=meta[fn]; size=m["size"]; want=(m.get("lfs") or {}).get("sha256")
        d=f"{ROOT}/{name}/{os.path.dirname(fn)}".rstrip("/"); os.makedirs(d,exist_ok=True); p=f"{ROOT}/{name}/{fn}"
        if os.path.exists(p) and os.path.getsize(p)==size and want and sha(p)==want: print("OK already",name,fn,flush=True); continue
        have=os.path.getsize(p) if os.path.exists(p) else 0
        if shutil.disk_usage(ROOT).free-(size-have)<KEEP: print("SKIP-DISK",name,fn,flush=True); continue
        t=time.time(); print("GET",name,fn,round(size/1e9,2),"GB",flush=True)
        for attempt in range(6):
            r=subprocess.call(["curl","-sS","-L","-C","-","--retry","3","-o",p,f"https://huggingface.co/{repo}/resolve/main/{fn}"])
            if r==0 and os.path.getsize(p)==size: break
            time.sleep(10)
        ok=os.path.getsize(p)==size and (not want or sha(p)==want)
        print("DONE" if ok else "FAILED-VERIFY",name,fn,f"{size/1e6/(time.time()-t):.0f} MB/s",flush=True)
