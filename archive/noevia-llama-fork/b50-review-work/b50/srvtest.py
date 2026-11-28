import json,sys,time,urllib.request
port=sys.argv[1]
P=["Write a Python function that merges two sorted lists and explain its complexity.",
   "Explain how a hash map handles collisions, with a short example in prose.",
   "Return a JSON object listing five planets with name, radius_km and one fact each. JSON only.",
   "Summarise the plot of Romeo and Juliet in about 150 words."]
res=[]; errs=[]
for p in P+P[:2]:
    r=urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":300,"temperature":0}).encode(),{"Content-Type":"application/json"})
    try:
        d=json.load(urllib.request.urlopen(r,timeout=300)); t=d.get("timings",{})
    except Exception as e:  # one failed request must not throw away the others
        errs.append(str(e)[:200]); continue
    res.append((t.get("predicted_per_second",0),t.get("prompt_per_second",0),t.get("draft_n",0),t.get("draft_n_accepted",0),t.get("predicted_n",0)))
tg=[r[0] for r in res]; dn=sum(r[2] for r in res); da=sum(r[3] for r in res)
print(json.dumps({"errors":errs,"tg_mean":round(sum(tg)/len(tg),1) if tg else None,"tg_each":[round(x,1) for x in tg],"pp_each":[round(r[1],0) for r in res],"draft_n":dn,"draft_accepted":da,"accept_rate":round(da/dn,3) if dn else None,"tokens":sum(r[4] for r in res)}))
