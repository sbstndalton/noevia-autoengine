#!/usr/bin/env python3
# usage: ~/noevia-work/evals/.venv/bin/python scores.py [tag=pass1] -> JSON {model: {task: [score, n, status]}} from the newest .eval per task
import sys,glob,os,json
from inspect_ai.log import read_eval_log
tag=sys.argv[1] if len(sys.argv)>1 else "pass1"; base=os.path.expanduser(f"~/noevia-work/evals/results/runs/{tag}")
out={}
for md in sorted(glob.glob(base+"/*/")):
    m=os.path.basename(md.rstrip("/")); out[m]={}
    for td in sorted(glob.glob(md+"*/")):
        t=os.path.basename(td.rstrip("/")); logs=sorted(glob.glob(td+"*.eval"),key=os.path.getmtime)
        if not logs: continue
        try: l=read_eval_log(logs[-1],header_only=True)
        except Exception as e: out[m][t]=[None,0,"unreadable"]; continue
        v=None; n=0
        if l.results and l.results.scores:
            s=l.results.scores[0]; met=s.metrics
            k=next((k for k in ("accuracy","final_acc","mean") if k in met),next(iter(met),None))
            v=round(met[k].value,3) if k else None; n=l.results.completed_samples
        out[m][t]=[v,n,l.status]
print(json.dumps(out,indent=1))
