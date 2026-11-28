#!/usr/bin/env python3
# Synthetic long-context multi-needle retrieval. usage: ctxtest.py PORT FILL_TOKENS N_NEEDLES SEED OUT.json
import json,random,re,sys,time,urllib.request
port,fill,nn,seed,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
rnd=random.Random(seed)
U=f"http://127.0.0.1:{port}"
def post(path,obj,timeout=3600):
    r=urllib.request.Request(U+path,json.dumps(obj).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=timeout))
def ntok(t): return len(post("/tokenize",{"content":t,"add_special":False})["tokens"])
subj="river harbour market library garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow granary tower".split()
verb="was repaired during the spring season;stood quiet through the long afternoon;changed hands twice in a single decade;served travellers from distant towns;filled slowly with the evening crowd;kept its old customs despite the rain;was painted again by the local guild;appeared in many stories told by sailors".split(";")
adj="amber quiet northern hidden golden modest crooked silver patient ancient hollow narrow bright distant gentle rugged".split()
def para():
    return " ".join(f"The {rnd.choice(adj)} {rnd.choice(subj)} {rnd.choice(verb)}." for _ in range(rnd.randint(4,7)))
names=set(); needles=[]
while len(needles)<nn:
    nm=f"{rnd.choice(adj).capitalize()}{rnd.choice(subj).capitalize()}"
    if nm in names: continue
    names.add(nm); needles.append((nm,"%06d"%rnd.randint(0,999999)))
sample=" ".join(para() for _ in range(40)); cpt=len(sample)/ntok(sample)
q="\n\nQuestion: Above, each Project X sentence states a vault code. List the vault code for every project mentioned as JSON mapping project name to code. Output only the JSON object."
head="Read the following document carefully.\n\n"
budget=fill-300  # chat template + answer margin
paras=[]; chars=0
while chars<budget*cpt*0.985:
    p=para(); paras.append(p); chars+=len(p)+2
pos=sorted({int((i+0.5)*len(paras)/nn) for i in range(nn)})
for k,(nm,code) in reversed(list(enumerate(needles))):
    paras.insert(pos[k] if k<len(pos) else len(paras),f"Project {nm}: the vault code for Project {nm} is {code}.")
def build(): return head+"\n\n".join(paras)+q
text=build(); n=ntok(text)
while n>budget and len(paras)>nn+2:
    for _ in range(max(1,int((n-budget)/ (cpt*30)))):
        i=rnd.randrange(len(paras))
        if "vault code" not in paras[i]: paras.pop(i)
    text=build(); n=ntok(text)
t0=time.time()
msg={"messages":[{"role":"user","content":text}],"max_tokens":nn*28+60,"temperature":0,"seed":1,"chat_template_kwargs":{"enable_thinking":False}}
try:
    d=post("/v1/chat/completions",msg)
    ans=d["choices"][0]["message"].get("content") or ""; rc=d["choices"][0]["message"].get("reasoning_content") or ""; tm=d.get("timings",{}); u=d.get("usage",{}); err=None
except Exception as e:
    ans="";rc="";tm={};u={};err=str(e)[:300]
wall=time.time()-t0
m=re.search(r"\{.*\}",ans,re.S); got={}
try: got=json.loads(m.group(0)) if m else {}
except Exception: got={k:v for k,v in re.findall(r"\"(\w+)\"\s*:\s*\"?(\d{6})",ans)}
order=[nm for nm,_ in sorted(needles,key=lambda x:paras.index(f"Project {x[0]}: the vault code for Project {x[0]} is {x[1]}."))]
gotn={re.sub(r"^Project\s+","",str(k)).strip():v for k,v in got.items()} if isinstance(got,dict) else {}
ok=[str(gotn.get(nm,"")).strip()==dict(needles)[nm] for nm in order]
res={"fill_tokens_requested":fill,"prompt_tokens":u.get("prompt_tokens",n),"n_needles":nn,"score":sum(ok)/nn,"per_depth_ok":ok,"prefill_tps":round(tm.get("prompt_per_second",0),1),"decode_tps":round(tm.get("predicted_per_second",0),2),"wall_s":round(wall,1),"completion_tokens":u.get("completion_tokens"),"reasoning_chars":len(rc),"error":err,"answer_head":ans[:160],"answer":ans[:1500]}
json.dump(res,open(out,"w")); print(json.dumps(res))
