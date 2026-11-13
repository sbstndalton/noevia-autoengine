#!/usr/bin/env python3
# Seventh wave (DFlash2 drafter + target config/tokenizer for the converter, approved li34). Was: sixth wave (2026-11-13, lead li25 approved: Qwen3.8-27B UD-Q4_K_XL V3.1). Was: fifth wave (2026-11-12 08:40Z, owner 08:30Z: GLM-5.3-Flash-Coder-RCO Q3_K_M; runs beside dl4, which waits for disk on DeepSeek).
# Was: fourth download wave (2026-11-12 07:10Z, owner FINAL lineup + MoE-first order; KEEP 20 GB per T3 manager 06:15Z).
# Was: third download wave (restart 2026-11-11 23:15Z: wave 1 was cut off after bolt-74b; LFM2.5 dropped, LFM3 added).
# Was: second download wave (newmodels agent, continuation). Same as dl.py (sequential, resumable, sha256-verified, into
# /srv/noevia-models/candidates/hf-downloads/<name>/) but instead of skipping a file that would leave <80 GB free it
# WAITS (polling every 5 min, up to WAIT_H hours per file) so the agent can delete tested, clearly-worse models first.
# Waits for the first-wave dl.py to exit before starting. Logs to logs/dl.log like dl.py (DONE <name> lines gate jobs).
import json,hashlib,os,shutil,subprocess,sys,time,urllib.request
ROOT="/srv/noevia-models/candidates/hf-downloads"; KEEP=float(os.environ.get("KEEP_GB","20"))*1e9; WAIT_H=float(os.environ.get("WAIT_H","30"))
JOBS=[
 ("qwen3.8-27b-dflash2","z-lab/Qwen3.8-27B-DFlash2",["README.md","config.json","model.safetensors"]),
 ("qwen3.8-27b-target-cfg","Qwen/Qwen3.8-27B",['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json', 'chat_template.jinja', 'preprocessor_config.json', 'video_preprocessor_config.json']),
]
only=sys.argv[1:]
def log(*a): print(*a,time.strftime("%FT%TZ",time.gmtime()),flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<24),b""): h.update(b)
    return h.hexdigest()
t0=time.time()
while False and subprocess.call(["pgrep","-f","^python3 [s]cripts/dl.py"],stdout=subprocess.DEVNULL)==0 and time.time()-t0<48*3600:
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
    if allok: subprocess.call([os.path.expanduser("~/noevia-work/newmodels/scripts/intake.sh"),name,repo])
