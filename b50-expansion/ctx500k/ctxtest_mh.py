#!/usr/bin/env python3
# Copy of b50-expansion/ctxtest.py + a harder multi-hop check, all in ONE prompt (one prefill).
# Vault needles are generated exactly as in ctxtest.py (same seed -> same needles); chains use a separate RNG.
# Multi-hop: each Initiative -> team (fact 1) -> city (fact 2) -> radio channel (fact 3); the 3 facts are placed at
# random depths in shuffled order, with distractor teams/cities that are never asked about.
# usage: ctxtest_mh.py PORT FILL_TOKENS N_NEEDLES SEED OUT.json [N_CHAINS]
import json,random,re,sys,time,urllib.request
port,fill,nn,seed,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
nch=int(sys.argv[6]) if len(sys.argv)>6 else 6
rnd=random.Random(seed); crnd=random.Random(seed+7919)
U=f"http://127.0.0.1:{port}"
def post(path,obj,timeout=7200):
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
# ---- multi-hop chains (separate RNG) ----
syl="bar ven tor mal kis dun hal rek sol mir gan pol ter vas lum quin dor fen".split()
teamw="Falcon Heron Badger Otter Lynx Marten Kestrel Raven Stoat Plover Wren Vole Ibex Egret Bison Gecko".split()
crnd.shuffle(teamw)
def city():
    return (crnd.choice(syl)+crnd.choice(syl)+crnd.choice(["holm","ford","wick","stead","mere","gate"])).capitalize()
cities=[]
while len(cities)<2*nch+2:
    c=city()
    if c not in cities: cities.append(c)
inits=[]
while len(inits)<nch:
    nm=f"{crnd.choice(adj).capitalize()}{crnd.choice(subj).capitalize()}"
    if nm in names or nm in [i for i,_,_,_ in inits]: continue
    inits.append((nm,teamw[len(inits)],cities[len(inits)],"%04d"%crnd.randint(1000,9999)))
def fteam(i,t): return f"Note: Initiative {i} is run by the {t} team."
def fcity(t,c): return f"Note: the {t} team works out of the city of {c}."
def fchan(c,ch): return f"Note: the city of {c} uses radio channel {ch}."
facts=[]
for i,t,c,ch in inits: facts+=[fteam(i,t),fcity(t,c),fchan(c,ch)]
for k in range(nch):  # distractors: teams/cities that no asked Initiative reaches
    t=teamw[nch+k]; c=cities[nch+k]
    facts+=[fcity(t,c),fchan(c,"%04d"%crnd.randint(1000,9999))]
for c in cities[2*nch:]: facts.append(fchan(c,"%04d"%crnd.randint(1000,9999)))
crnd.shuffle(facts)
# ---- build document as in ctxtest.py ----
sample=" ".join(para() for _ in range(40)); cpt=len(sample)/ntok(sample)
q=("\n\nQuestion: Answer two tasks from the document above and output only one JSON object.\n"
   "Task 1: each Project X sentence states a vault code. Put every project and its vault code under key \"vault\" as an object mapping project name to code.\n"
   "Task 2: each Initiative is run by a team; that team works out of a city; that city uses a radio channel. These facts are in separate Note sentences far apart. "
   "Under key \"chains\", map every Initiative name to an object {\"team\": ..., \"city\": ..., \"channel\": ...}.\n"
   "Output only the JSON object.")
head="Read the following document carefully.\n\n"
budget=fill-500
paras=[]; chars=0
while chars<budget*cpt*0.985:
    p=para(); paras.append(p); chars+=len(p)+2
pos=sorted({int((i+0.5)*len(paras)/nn) for i in range(nn)})
for k,(nm,code) in reversed(list(enumerate(needles))):
    paras.insert(pos[k] if k<len(pos) else len(paras),f"Project {nm}: the vault code for Project {nm} is {code}.")
for f in facts: paras.insert(crnd.randrange(1,len(paras)),f)
special=lambda p: ("vault code" in p) or p.startswith("Note:")
def build(): return head+"\n\n".join(paras)+q
text=build(); n=ntok(text)
while n>budget and len(paras)>nn+len(facts)+2:
    for _ in range(max(1,int((n-budget)/ (cpt*30)))):
        i=rnd.randrange(len(paras))
        if not special(paras[i]): paras.pop(i)
    text=build(); n=ntok(text)
L=len(paras); depth={p:round(paras.index(p)/L,3) for p in facts}
print(json.dumps({"built_prompt_tokens":n,"chains":[[i,t,c,ch] for i,t,c,ch in inits]}),flush=True)
t0=time.time()
msg={"messages":[{"role":"user","content":text}],"max_tokens":nn*28+nch*60+600,"temperature":0,"seed":1,"chat_template_kwargs":{"enable_thinking":False}}
try:
    d=post("/v1/chat/completions",msg)
    ans=d["choices"][0]["message"].get("content") or ""; rc=d["choices"][0]["message"].get("reasoning_content") or ""; tm=d.get("timings",{}); u=d.get("usage",{}); err=None
except Exception as e:
    ans="";rc="";tm={};u={};err=str(e)[:300]
wall=time.time()-t0
s=re.sub(r"^```(json)?|```$","",ans.strip(),flags=re.M)
m=re.search(r"\{.*\}",s,re.S); got={}
try: got=json.loads(m.group(0)) if m else {}
except Exception: got={}
vault=got.get("vault",{}) if isinstance(got,dict) else {}
if not vault: vault={k:v for k,v in re.findall(r"\"(\w+)\"\s*:\s*\"?(\d{6})",ans)}
order=[nm for nm,_ in sorted(needles,key=lambda x:paras.index(f"Project {x[0]}: the vault code for Project {x[0]} is {x[1]}."))]
gotn={re.sub(r"^Project\s+","",str(k)).strip():v for k,v in vault.items()} if isinstance(vault,dict) else {}
ok=[str(gotn.get(nm,"")).strip()==dict(needles)[nm] for nm in order]
ch=got.get("chains",{}) if isinstance(got,dict) else {}
chn={re.sub(r"^Initiative\s+","",str(k)).strip():v for k,v in ch.items()} if isinstance(ch,dict) else {}
norm=lambda x: re.sub(r"(?i)^the\s+|\s+team$|^city of\s+","",str(x).strip()).strip().lower()
per=[]
for i,t,c,cn in inits:
    g=chn.get(i,{}); g=g if isinstance(g,dict) else {}
    per.append({"init":i,"team_ok":norm(g.get("team",""))==t.lower(),"city_ok":norm(g.get("city",""))==c.lower(),
                "channel_ok":str(g.get("channel","")).strip()==cn,"depths":[depth[fteam(i,t)],depth[fcity(t,c)],depth[fchan(c,cn)]]})
mh=sum(p["channel_ok"] for p in per)/nch
hop=sum(p["team_ok"]+p["city_ok"]+p["channel_ok"] for p in per)/(3*nch)
res={"fill_tokens_requested":fill,"prompt_tokens":u.get("prompt_tokens",n),"n_needles":nn,"score":sum(ok)/nn,"per_depth_ok":ok,
     "multihop_score":mh,"multihop_hop_acc":round(hop,3),"multihop":per,
     "prefill_tps":round(tm.get("prompt_per_second",0),1),"decode_tps":round(tm.get("predicted_per_second",0),2),"prompt_n":tm.get("prompt_n"),
     "wall_s":round(wall,1),"completion_tokens":u.get("completion_tokens"),"reasoning_chars":len(rc),"error":err,"answer":ans[:3000]}
json.dump(res,open(out,"w")); print(json.dumps({k:v for k,v in res.items() if k not in ("answer","multihop")}),flush=True)
