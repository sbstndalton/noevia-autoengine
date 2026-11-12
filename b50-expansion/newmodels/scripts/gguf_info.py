#!/usr/bin/env python3
# usage: gguf_info.py FILE.gguf [more shards...]  -> key metadata + bytes per layer (experts vs rest), from headers only
import struct,sys,re,collections,os
def rd(f,fmt): b=f.read(struct.calcsize("<"+fmt)); return struct.unpack("<"+fmt,b)
def rstr(f): n,=rd(f,"Q"); return f.read(n).decode(errors="replace")
def rval(f,t):
    if t==8: return rstr(f)
    if t==9:
        et,n=rd(f,"IQ"); v=[rval(f,et) for _ in range(n)]; return v if n<=8 else f"[{n} items, first {v[:4]}]"
    fm={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]; return rd(f,fm)[0]
meta={}; ten=[]
for p in sys.argv[1:]:
    fs=os.path.getsize(p)
    with open(p,"rb") as f:
        assert f.read(4)==b"GGUF"; ver,nt,nk=rd(f,"IQQ")
        for _ in range(nk):
            k=rstr(f); t,=rd(f,"I"); v=rval(f,t)
            if p==sys.argv[1]: meta[k]=v
        al=meta.get("general.alignment",32); infos=[]
        for _ in range(nt):
            n=rstr(f); nd,=rd(f,"I"); dims=rd(f,"Q"*nd); typ,off=rd(f,"IQ"); infos.append((off,n))
        start=(f.tell()+al-1)//al*al; infos.sort()
        for i,(off,n) in enumerate(infos):
            end=infos[i+1][0] if i+1<len(infos) else fs-start; ten.append((n,end-off))
a=meta.get("general.architecture")
for k,v in meta.items():
    if k.startswith(a+".") or k in("general.name","general.size_label","general.file_type"):
        if "tokenizer" not in k: print(f"{k} = {v}")
lay=collections.defaultdict(lambda:[0,0]); other=0
for n,s in ten:
    m=re.match(r"blk\.(\d+)\.",n)
    if not m: other+=s; continue
    lay[int(m.group(1))][0 if "_exps" in n else 1]+=s
tot=sum(s for _,s in ten); ex=sum(v[0] for v in lay.values())
print(f"total {tot/1e9:.2f} GB, routed experts {ex/1e9:.2f} GB, non-block {other/1e9:.2f} GB, layers {len(lay)}")
print("per-layer GB (exps/rest):"," ".join(f"{i}:{v[0]/1e9:.2f}/{v[1]/1e9:.2f}" for i,v in sorted(lay.items())))
