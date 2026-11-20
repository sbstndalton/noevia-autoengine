import os
p=os.path.expanduser('~/noevia-work/agents/newmodels2/ladder/MODEL-SCORECARD.md')
s=open(p).read()
anchor="| qwen36-35b Q4 2gpu mtptune DONE 16:00Z rc=0 |  |  |  |\n"
row="| 2026-11-18 | Qwen3.8-27B | Q4 (`ladder-qwen38-27b-q4-2gpu`) | smoke | DONE | job 0580ag rc=0, 4675 s, 17:19Z. Default set p1 (0580ah) running. |\n"
if 'job 0580ag ' not in s and anchor in s:
    s=s.replace(anchor,anchor+row,1)
    open(p+'.new','w').write(s); os.replace(p+'.new',p); print('added')
else: print('skip')
