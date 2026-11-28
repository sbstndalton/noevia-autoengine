#!/usr/bin/env python3
# Third download wave (restart 2026-11-11 23:15Z: wave 1 was cut off after bolt-74b; LFM2.5 dropped, LFM3 added).
# Was: second download wave (newmodels agent, continuation). Same as dl.py (sequential, resumable, sha256-verified, into
# /srv/noevia-models/candidates/hf-downloads/<name>/) but instead of skipping a file that would leave <80 GB free it
# WAITS (polling every 5 min, up to WAIT_H hours per file) so the agent can delete tested, clearly-worse models first.
# Waits for the first-wave dl.py to exit before starting. Logs to logs/dl.log like dl.py (DONE <name> lines gate jobs).
import json,hashlib,os,shutil,subprocess,sys,time,urllib.request
ROOT="/srv/noevia-models/candidates/hf-downloads"; KEEP=80e9; WAIT_H=float(os.environ.get("WAIT_H","30"))
JOBS=[
 ("nemotron-bolt-e4b","unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",["NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf"]),
 ("nemotron-dory-4b","nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",["NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"]),
 ("qwen-agentworld-35b","unsloth/Qwen-AgentWorld-35B-A3B-GGUF",["Qwen-AgentWorld-35B-A3B-UD-Q4_K_XL.gguf"]),
 ("nemotron-super-120b","unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF",[f"UD-IQ3_XXS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-IQ3_XXS-0000{i}-of-00003.gguf" for i in (1,2,3)]),
 ("north-mini-code","unsloth/North-Mini-Code-1.0-GGUF",["North-Mini-Code-1.0-UD-Q4_K_XL.gguf"]),
 ("gemma4-31b","unsloth/gemma-4-31B-it-qat-GGUF",["gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"]),
 ("glm47-flash","unsloth/GLM-4.7-Flash-GGUF",["GLM-4.7-Flash-UD-Q4_K_XL.gguf"]),
 ("olmo31-32b","unsloth/Olmo-3.1-32B-Instruct-GGUF",["Olmo-3.1-32B-Instruct-UD-Q4_K_XL.gguf"]),
 ("phi4-rv-15b","dranger003/Phi-4-reasoning-vision-15B-GGUF",["ggml-phi-4-reasoning-vision-15b-q4_k.gguf"]),
 ("lfm3-1.7b","LiquidAI/LFM3-1.7B-GGUF",["LFM3-1.7B-Q8_0.gguf"]),
 ("lfm3-omni-2b","LiquidAI/LFM3-Omni-2B-GGUF",["LFM3-Omni-2B-Q8_0.gguf"]),
 ("qwen3-coder-next","unsloth/Qwen3-Coder-Next-GGUF",["Qwen3-Coder-Next-UD-IQ4_XS.gguf"]),
 ("mistral-small4-119b","unsloth/Mistral-Small-4-119B-2603-GGUF",["Mistral-Small-4-119B-2603-UD-IQ3_XXS.gguf"]),
 ("deepseek-v41-flash","unsloth/DeepSeek-V4.1-Flash-1017-GGUF",[f"UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-0000{i}-of-00005.gguf" for i in (1,2,3,4,5)]),
]
only=sys.argv[1:]
def log(*a): print(*a,time.strftime("%FT%TZ",time.gmtime()),flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<24),b""): h.update(b)
    return h.hexdigest()
t0=time.time()
while subprocess.call(["pgrep","-f","^python3 [s]cripts/dl.py"],stdout=subprocess.DEVNULL)==0 and time.time()-t0<48*3600:
    if int(time.time()-t0)%3600<300: log("WAIT-DL1")
    time.sleep(300)
for name,repo,files in JOBS:
    if only and name not in only: continue
    meta={s["rfilename"]:s for s in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true"))["siblings"]}
    if any(fn not in meta for fn in files): print("MISSING",name,flush=True); continue
    # reserve the whole model up front (all shards), so a model never ends up half-downloaded
    def need(): return sum(meta[fn]["size"]-(os.path.getsize(f"{ROOT}/{name}/{fn}") if os.path.exists(f"{ROOT}/{name}/{fn}") else 0) for fn in files)
    tw=time.time(); n=0
    while shutil.disk_usage(ROOT).free-need()<KEEP and time.time()-tw<WAIT_H*3600:
        if n%12==0: log("WAIT-DISK",name,f"need {need()/1e9:.1f} GB + 80, free {shutil.disk_usage(ROOT).free/1e9:.1f} GB")
        n+=1; time.sleep(300)
    if shutil.disk_usage(ROOT).free-need()<KEEP: print("SKIP-DISK",name,flush=True); continue
    allok=True
    for fn in files:
        m=meta[fn]; size=m["size"]; want=(m.get("lfs") or {}).get("sha256")
        d=f"{ROOT}/{name}/{os.path.dirname(fn)}".rstrip("/"); os.makedirs(d,exist_ok=True); p=f"{ROOT}/{name}/{fn}"
        if os.path.exists(p) and os.path.getsize(p)==size and want and sha(p)==want: print("OK already",name,fn,flush=True); continue
        t=time.time(); print("GET",name,fn,round(size/1e9,2),"GB",flush=True)
        for attempt in range(6):
            r=subprocess.call(["curl","-sS","-L","-C","-","--retry","3","-o",p,f"https://huggingface.co/{repo}/resolve/main/{fn}"])
            if r==0 and os.path.getsize(p)==size: break
            time.sleep(10)
        ok=os.path.getsize(p)==size and (not want or sha(p)==want)
        print("DONE" if ok else "FAILED-VERIFY",name,fn,f"{size/1e6/(time.time()-t):.0f} MB/s",flush=True); allok&=ok
    print("ALLDONE" if allok else "INCOMPLETE",name,flush=True)
