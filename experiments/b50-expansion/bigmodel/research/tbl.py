import re,sys,html
KEY=re.compile(r"MMLU-Pro|MMLU-Redux|GPQA|AIME|HMMT|LiveCodeBench|SWE-bench Verified|SWE-Bench Verified|SimpleQA|HLE|Humanity|IFEval|IFBench|Activated|Params|Model|Codeforces|BrowseComp|Terminal",re.I)
for f in sys.argv[1:]:
    t=open(f,encoding="utf8",errors="ignore").read()
    print("########",f)
    rows=re.findall(r"<tr.*?</tr>",t,re.S)
    out=[]
    for r in rows:
        cells=[html.unescape(re.sub(r"<[^>]+>"," ",c)).split() for c in re.findall(r"<t[dh].*?</t[dh]>",r,re.S)]
        cells=[" ".join(c) for c in cells]
        out.append(" | ".join(cells))
    for l in t.splitlines():
        if l.startswith("|"): out.append(l)
    n=0
    for l in out:
        if KEY.search(l.split("|")[0] if l.startswith("|")==False else (l.split("|")[1] if len(l.split("|"))>1 else l)) and n<30: print("  ",l[:330]); n+=1
