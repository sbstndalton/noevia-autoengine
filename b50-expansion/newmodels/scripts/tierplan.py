#!/usr/bin/env python3
# usage: tierplan.py GPU_WEIGHT_BUDGET_GB GPU0_SHARE hdr... -> suggested --n-cpu-moe N and -ts a,b (layer counts) for a
# layer-split tier: experts of layers < N on the CPU (mmap/page cache), everything else on the two GPUs.
import subprocess,sys,re
B=float(sys.argv[1]); share=float(sys.argv[2])
o=subprocess.run([sys.executable,"-I",__file__.replace("tierplan","gguf_info")]+sys.argv[3:],capture_output=True,text=True).stdout
L=[(int(a),float(e),max(float(r),0.03) if float(r)>=0 else 0.05) for a,e,r in re.findall(r"(\d+):([0-9.]+)/(-?[0-9.]+)",o.split("per-layer")[1])]
nb=float(re.search(r"non-block ([0-9.]+)",o).group(1)); tot_e=sum(e for _,e,_ in L)
for N in range(len(L)+1):
    g=sum(r+(e if i>=N else 0) for i,e,r in L)+nb
    if g<=B: break
cpu=sum(e for i,e,_ in L if i<N); per=[r+(e if i>=N else 0) for i,e,r in L]; c=0
for k,p in enumerate(per):
    c+=p
    if c>=share*(sum(per)+nb): break
print(f"layers {len(L)} experts {tot_e:.1f} GB; --n-cpu-moe {N}: GPU weights {g:.1f} GB, CPU experts {cpu:.1f} GB; -ts {k+1},{len(L)-k-1} (GPU0 {c:.1f} GB)")
