# offline re-score of existing sweeps/ctx-*.json with old vs new scorer (needles regenerated from seed 1)
import glob, json, random, re, sys
sys.path.insert(0, sys.argv[1]); import ctxtest
subj="river harbour market library garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow granary tower".split()
adj="amber quiet northern hidden golden modest crooked silver patient ancient hollow narrow bright distant gentle rugged".split()
def needles(nn, seed):
    rnd=random.Random(seed); names=set(); out=[]
    while len(out)<nn:
        nm=f"{rnd.choice(adj).capitalize()}{rnd.choice(subj).capitalize()}"
        if nm in names: continue
        names.add(nm); out.append((nm,"%06d"%rnd.randint(0,999999)))
    return out
def old(ans, nd):
    m=re.search(r"\{.*\}",ans,re.S); got={}
    try: got=json.loads(m.group(0)) if m else {}
    except Exception: got={k:v for k,v in re.findall(r"\"(\w+)\"\s*:\s*\"?(\d{6})",ans)}
    gotn={re.sub(r"^Project\s+","",str(k)).strip():v for k,v in got.items()} if isinstance(got,dict) else {}
    return [str(gotn.get(nm,"")).strip()==dict(nd)[nm] for nm,_ in nd]
for f in sorted(glob.glob(sys.argv[2]+"/ctx-*.json")):
    r=json.load(open(f)); nd=needles(r["n_needles"],1); a=r.get("answer","")
    o=old(a,nd); n=ctxtest.score_answer(a,nd,[x for x,_ in nd])
    flag = "" if (sum(o)==round(r["score"]*r["n_needles"]) ) else " (old-recompute!=stored)"
    if o!=n or flag: print(f"{f.split('/')[-1]}: stored={r['score']} old={sum(o)} new={sum(n)}{flag} ans={a[:120]!r}")
print("checked", len(glob.glob(sys.argv[2]+"/ctx-*.json")))
