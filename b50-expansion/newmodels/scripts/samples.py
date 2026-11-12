#!/usr/bin/env python3
# usage: samples.py PORT MODEL OUT.json -- 3 synthetic sample prompts, full answers + timings (thinking off)
import json,sys,time,urllib.request
port,model,out=int(sys.argv[1]),sys.argv[2],sys.argv[3]
Q=["A train leaves at 09:40 and arrives at 13:05 after one 25-minute stop. What is its moving time? Explain briefly.",
   "Write a Python function is_prime(n) that is correct for all integers, with a short docstring.",
   "In two or three sentences, explain why the sky looks blue."]
R=[]
for q in Q:
    t=time.time(); r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps({"model":model,"temperature":0,"max_tokens":384,
      "messages":[{"role":"user","content":q}]}).encode(),{"Content-Type":"application/json"})
    d=json.load(urllib.request.urlopen(r,timeout=3600)); tm=d.get("timings",{})
    R.append({"q":q,"a":d["choices"][0]["message"].get("content"),"wall_s":round(time.time()-t,1),"tg_tps":tm.get("predicted_per_second"),"pp_tps":tm.get("prompt_per_second"),"tg_n":tm.get("predicted_n")})
    print(json.dumps(R[-1])[:400],flush=True)
json.dump(R,open(out,"w"),indent=1)
