#!/usr/bin/env python3
# usage: bmtest.py PORT OUT.json [FILLS=4096,32768] [NPRED=128]
# synthetic prompts only. measures prefill/decode t/s per fill, NVMe reads and MemAvailable during each phase.
import json,random,sys,time,urllib.request,threading
port,out=int(sys.argv[1]),sys.argv[2]
fills=[int(x) for x in (sys.argv[3] if len(sys.argv)>3 else "4096,32768").split(",")]
npred=int(sys.argv[4]) if len(sys.argv)>4 else 128
U=f"http://127.0.0.1:{port}"
def post(p,o,t=3600):
    r=urllib.request.Request(U+p,json.dumps(o).encode(),{"Content-Type":"application/json"}); return json.load(urllib.request.urlopen(r,timeout=t))
def disk():
    d={}
    for l in open("/proc/diskstats"):
        f=l.split()
        if f[2] in("nvme0n1","nvme1n1"): d[f[2]]=int(f[5])*512
    return d
def mem(): return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1])//1024
class Mon:
    def __enter__(s):
        s.d0=disk(); s.t0=time.time(); s.minmem=mem(); s.run=True
        def loop():
            while s.run: s.minmem=min(s.minmem,mem()); time.sleep(1)
        s.th=threading.Thread(target=loop,daemon=True); s.th.start(); return s
    def __exit__(s,*a):
        s.run=False; dt=time.time()-s.t0; d1=disk()
        s.res={"wall_s":round(dt,1),"min_memavail_mib":s.minmem,**{f"{k}_read_gb":round((d1[k]-s.d0[k])/1e9,2) for k in d1},**{f"{k}_read_mbps":round((d1[k]-s.d0[k])/1e6/dt,0) for k in d1}}
rnd=random.Random(7)
W="amber quiet northern hidden golden modest crooked silver patient ancient river harbour market library garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow granary tower repaired stood changed served filled kept painted appeared".split()
def text(n_tok):
    s=" ".join(rnd.choice(W) for _ in range(int(n_tok*1.3)))
    while True:
        n=len(post("/tokenize",{"content":s})["tokens"])
        if n<=n_tok: return s
        s=s[:int(len(s)*n_tok/n*0.995)]
R={"phases":[]}
def gen(name,prompt,raw=True,np_=npred):
    with Mon() as m:
        if raw: d=post("/completion",{"prompt":prompt,"n_predict":np_,"temperature":0,"cache_prompt":False,"ignore_eos":True})
        else: d=post("/v1/chat/completions",{"messages":[{"role":"user","content":prompt}],"max_tokens":np_,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}})
    t=d.get("timings",{})
    r={"name":name,"prompt_n":t.get("prompt_n"),"pp_tps":round(t.get("prompt_per_second",0),1),"tg_n":t.get("predicted_n"),"tg_tps":round(t.get("predicted_per_second",0),2),"draft_n":t.get("draft_n"),"draft_acc":t.get("draft_n_accepted"),**m.res}
    if not raw: r["text"]=d["choices"][0]["message"].get("content","")[:300]
    print(json.dumps(r),flush=True); R["phases"].append(r)
gen("warmup","Write one sentence about rivers.",raw=False,np_=32)
for p in ["Write a Python function that merges two sorted lists, with a docstring and tests.","Explain how a B-tree insert works, step by step.","Return a JSON array of five planets with name and radius_km. JSON only."]:
    gen("short",p,raw=False,np_=256)
for f in fills: gen(f"fill{f}",text(f-npred-8))
json.dump(R,open(out,"w"),indent=1)
