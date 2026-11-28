import glob,sys,os
from inspect_ai.log import read_eval_log
tag,model=sys.argv[1],sys.argv[2]
for d in sorted(glob.glob(f"/home/sebastian/noevia-work/evals/results/runs/{tag}/{model}/*/")):
    fs=sorted(glob.glob(d+"*.eval"))
    if not fs: continue
    L=read_eval_log(fs[-1],header_only=True)
    out=[]
    if L.results:
        for sc in L.results.scores:
            for k,m in sc.metrics.items():
                if k in("accuracy","mean") or (sc.name not in ["svg_valid"] and "stderr" not in k and len(sc.metrics)<8): out.append(f"{sc.name}:{k}={m.value:.3f}")
        out.append(f"n={L.results.completed_samples}/{L.results.total_samples}")
    print(os.path.basename(d.rstrip("/")),L.status," ".join(out))
