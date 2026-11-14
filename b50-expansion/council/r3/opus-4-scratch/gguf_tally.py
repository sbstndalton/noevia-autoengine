import sys, re, struct, collections, importlib.util
spec = importlib.util.spec_from_file_location("c", "/home/sebastian/noevia-work/autoengine/engine/llama/gguf-py/gguf/constants.py")
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
QS = {int(k): v for k, v in c.GGML_QUANT_SIZES.items()}
TN = {int(t): t.name for t in c.GGMLQuantizationType}
def rd(f, fmt): return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))
def rstr(f): (n,) = rd(f,"Q"); return f.read(n).decode("utf-8","replace")
def skip_val(f, t):
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: f.read(sz[t]); return
    if t == 8: rstr(f); return
    if t == 9:
        (at,) = rd(f,"I"); (n,) = rd(f,"Q")
        if at in sz: f.read(sz[at]*n)
        else:
            for _ in range(n): skip_val(f, at)
        return
    raise ValueError(t)
def tensors(path):
    with open(path,"rb") as f:
        assert f.read(4)==b"GGUF"; (ver,)=rd(f,"I"); (nt,)=rd(f,"Q"); (nkv,)=rd(f,"Q")
        for _ in range(nkv): rstr(f); (t,)=rd(f,"I"); skip_val(f,t)
        out=[]
        for _ in range(nt):
            name=rstr(f); (nd,)=rd(f,"I"); dims=rd(f,"Q"*nd); (ty,)=rd(f,"I"); (off,)=rd(f,"Q")
            ne=1
            for d in dims: ne*=d
            bs,ts=QS[ty]; out.append((name,TN.get(ty,str(ty)),dims,ne//bs*ts,off))
        return out
ncm=int(sys.argv[2]); by=collections.Counter(); cnt=collections.Counter(); tot=0
for p in sys.argv[1].split(","):
    for name,ty,dims,nb,off in tensors(p):
        tot+=nb; m=re.match(r"blk\.(\d+)\.(.*)",name); cls="other"; sub=""
        if m and "_exps" in m.group(2):
            cls="cpu_exp" if int(m.group(1))<ncm else "gpu_exp"; sub=m.group(2).split(".")[0]
        elif "per_layer_token_embd" in name: cls="ple"
        k=(cls,ty,sub); by[k]+=nb; cnt[k]+=1
for k in sorted(by,key=lambda k:-by[k])[:40]:
    print(f"{k[0]:8s} {k[1]:8s} {k[2]:22s} n={cnt[k]:4d} {by[k]/2**30:7.2f} GiB")
print("total GiB %.2f"%(tot/2**30))
