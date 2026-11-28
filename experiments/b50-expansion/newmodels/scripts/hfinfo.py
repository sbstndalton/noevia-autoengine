#!/usr/bin/env python3
# usage: hfinfo.py repo [repo...]  -> created, gated, license, GGUF quants with total size, arch of first gguf (range read)
import json,sys,urllib.request,struct,re,collections
def get(u,rng=None):
    r=urllib.request.Request(u,headers={"Range":f"bytes=0-{rng}"} if rng else {})
    return urllib.request.urlopen(r,timeout=60).read()
def arch(repo,fn):
    b=get(f"https://huggingface.co/{repo}/resolve/main/{fn}",4_000_000)
    i=b.find(b"general.architecture")
    if i<0: return "?"
    j=i+len("general.architecture")+4; n=struct.unpack("<Q",b[j:j+8])[0]; return b[j+8:j+8+n].decode(errors="replace")
for repo in sys.argv[1:]:
    try: m=json.loads(get(f"https://huggingface.co/api/models/{repo}?blobs=true"))
    except Exception as e: print("==",repo,"ERR",e); continue
    lic=next((t for t in m.get("tags",[]) if t.startswith("license:")),"")
    q=collections.defaultdict(int); first={}
    for s in m["siblings"]:
        f=s["rfilename"]
        if not f.endswith(".gguf") or "mmproj" in f.lower(): continue
        k=re.sub(r"-0000\d-of-0000\d","",f); k=k.split("/")[0] if "/" in f else k
        q[k]+=s.get("size",0); first.setdefault(k,f)
    print("==",repo,m.get("createdAt","")[:10],"gated=",m.get("gated"),lic, "mmproj" if any("mmproj" in s["rfilename"].lower() for s in m["siblings"]) else "")
    a=None
    for k in sorted(q,key=q.get):
        print(f"   {q[k]/1e9:7.1f} GB  {k}")
    if q:
        try: print("   arch:",arch(repo,first[min(q,key=q.get)]))
        except Exception as e: print("   arch ERR",e)
