#!/usr/bin/env python3
# usage: speed4k.py PORT MODEL LOAD_S OUT.json  -- synthetic prompts only
import json,random,sys,time,urllib.request,re
port,model,load_s,out=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]; U=f"http://127.0.0.1:{port}"
def post(p,o,t=int(__import__("os").environ.get("REQ_T","1200"))):
    r=urllib.request.Request(U+p,json.dumps(o).encode(),{"Content-Type":"application/json"}); return json.load(urllib.request.urlopen(r,timeout=t))
def metrics():
    m={}
    for l in urllib.request.urlopen(U+"/metrics",timeout=10).read().decode().splitlines():
        k=re.match(r"^llamacpp:(\w+) ([0-9.e+-]+)$",l)
        if k: m[k.group(1)]=float(k.group(2))
    return m
R={"model":model,"load_s":load_s,"runs":[]}
def chat(name,prompt,n):
    t=time.time(); d=post("/v1/chat/completions",{"model":model,"temperature":0,"max_tokens":n,"messages":[{"role":"user","content":prompt}]})
    msg=d["choices"][0]["message"]; tm=d.get("timings",{})
    r={"name":name,"wall_s":round(time.time()-t,1),"content":(msg.get("content") or "")[:200],"reasoning_chars":len(msg.get("reasoning_content") or ""),
       "tg_tps":round(tm.get("predicted_per_second",0),2),"tg_n":tm.get("predicted_n"),"pp_tps":round(tm.get("prompt_per_second",0),1)}
    print(json.dumps(r),flush=True); R["runs"].append(r); return r
rnd=random.Random(7)
W="amber quiet northern hidden golden modest crooked silver patient ancient river harbour market library garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow granary tower repaired stood changed served filled kept painted appeared".split()
def text(n_tok):
    s=" ".join(rnd.choice(W) for _ in range(int(n_tok*1.3)))
    while True:
        n=len(post("/tokenize",{"content":s})["tokens"])
        if n<=n_tok: return s
        s=s[:int(len(s)*n_tok/n*0.995)]
smoke=chat("smoke","What is 17*23? Answer with just the number.",64)
R["smoke_ok"]="391" in smoke["content"]
chat("short1","Write a Python function that merges two sorted lists, with a docstring.",256)
chat("short2","Explain how a B-tree insert works, step by step.",256)
for i in (1,2):
    p=text(4096-136); m0=metrics(); t=time.time()
    d=post("/completion",{"prompt":p,"n_predict":128,"temperature":0,"cache_prompt":False,"ignore_eos":True})
    m1=metrics(); tm=d.get("timings",{})
    dl=lambda k: m1.get(k,0)-m0.get(k,0)
    r={"name":f"fill4k_{i}","wall_s":round(time.time()-t,1),"prompt_n":tm.get("prompt_n"),"tg_n":tm.get("predicted_n"),
       "metrics_pp_tps":round(dl("prompt_tokens_total")/max(dl("prompt_seconds_total"),1e-9),1),
       "metrics_tg_tps":round(dl("tokens_predicted_total")/max(dl("tokens_predicted_seconds_total"),1e-9),2),
       "timings_pp_tps":round(tm.get("prompt_per_second",0),1),"timings_tg_tps":round(tm.get("predicted_per_second",0),2)}
    print(json.dumps(r),flush=True); R["runs"].append(r)
w=R["runs"][-1]; R["pp4k_tps"]=w["metrics_pp_tps"]; R["tg4k_tps"]=w["metrics_tg_tps"]; R["tg_short_tps"]=R["runs"][2]["tg_tps"]
json.dump(R,open(out,"w"),indent=1); print("SUMMARY",json.dumps({k:R[k] for k in("model","load_s","smoke_ok","tg_short_tps","pp4k_tps","tg4k_tps")}))
