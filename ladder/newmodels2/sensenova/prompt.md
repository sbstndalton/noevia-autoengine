B50 LAST ITEM: SenseNova-Loop-9B (experimental). Budget 2 hours wall clock; stop cleanly before then.
Read ~/noevia-work/agents/newmodels2/ladder/LADDER.md section "LAST ITEM" and the TESTING RULES there, and follow them.
Steps:
1. Port the sensenova_loop arch (OpenSenseNova/llama.cpp fork, commit 24ea7bb) into our engine tree as our own modification (llama.cpp stays a binary; port only the arch). Work in ~/noevia-work/agents/newmodels2/sensenova/ (your folder). Build on the N5 (see agents/bin/n5-*.sh), never on MS02 production paths.
2. Download sensenova/SenseNova-Loop-9B-GGUF Q4_K_M and Q8_0 to the ladder model area used by other ladder confs (NOT /srv/noevia-models/models). Keep 120 GB free.
3. Smoke on GPU1 only. Then add ladder confs (new file + mv) for Q8 and Q4 using all cards per the rules, and queue the default set (smoke,p1,timing,ctx-131072) for both via the normal evals/queue job format, with est= set. If the fork exposes a loop count, add confs for loop 2 and 3 too.
Hard rules: never kill running jobs; never touch production containers, models.ini, /srv/noevia-models/models, other agents' folders, tailscale-router or NFS; no docker prune, force-push or stash; delete nothing; no secrets; no job starts 09:05-09:25Z; start no other agents.
At the end, append a short dated result line under "LAST ITEM" in LADDER.md (what built, what is queued, what failed and why).
