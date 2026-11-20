B50 SENSENOVA MTP: make MTP work for SenseNova-Loop-9B on our engine (owner 2026-11-19: MTP is the only way it is usable; it does 11.6 tok/s without MTP). Budget 3 hours wall clock; stop cleanly before then.

Context (read first):
- ~/noevia-work/agents/newmodels2/sensenova/RESULT.md (previous agent: arch port, images 5f60181-sensenova-a/-b, findings).
- ~/noevia-work/wt/sensenova-loop/engine/llama/SENSENOVA-LOOP.md and branch sensenova-loop (commits 12fa84c2, 0452c3ce) in ~/noevia-work/autoengine.
- The fork clone is ~/noevia-work/agents/newmodels2/sensenova/fork-src (use `git show 24ea7bb:<path>` and `git diff 9214bdb 24ea7bb -- <path>`; 9214bdb is the upstream base, 40de778 the arch commit, 24ea7bb "add SenseNova Loop MTP support").
- Ladder rules: ~/noevia-work/agents/newmodels2/ladder/LADDER.md (TESTING RULES). Confs: ~/noevia-work/evals/models/ladder-sensenova-loop-9b-{q8,q4}-2gpu-mtp.conf (--spec-type draft-mtp --spec-draft-n-max 2). Queued timing jobs 0594/0598 use them.

Work:
1. Diff the whole MTP path in the fork (everything 9214bdb..24ea7bb that MTP needs: src/llama-context.cpp, llama-batch, llama-graph, llama-memory-recurrent, llama-model, models/sensenova-loop.cpp, common/speculative.cpp, server speculative code) against our engine at 5f60181 + sensenova-loop. List what is missing or different in MTP-DIFF.md in this folder.
2. Port what is missing into branch sensenova-loop (worktree ~/noevia-work/wt/sensenova-loop). Commit locally. Our own modifications only; llama.cpp stays a binary.
3. Build on the N5 only (agents/bin/n5-*.sh / n5run; full build if common/ or server change). Never build on MS02. Make a copy-only image autoengine-llama:5f60181-sensenova-c.
4. GPU tests only through evalq jobs (evals/queue job format, with est=). Name them so they sort BEFORE 0594 (e.g. 0593a-..., 0593b-...) so they run right after the running job. Never kill or touch the running job 0593.
   - Test: greedy, same prompts, MTP off vs MTP on (n-max 1, 2, 3) on image c, and on image b to show whether the fix mattered. Record decode tok/s, draft acceptance, and whether the text matches for 50+ tokens (small divergence at near-ties is known and OK; garbage is not).
   - If c beats b: write -mtp confs pointing at image c (new file + mv) and repoint 0594/0598 to them, with the best n-max.
5. Results: RESULT.md in this folder plus one dated line under "LAST ITEM" in LADDER.md (what was missing, what you ported, tok/s and acceptance per arm, chosen config).

Hard rules: never kill running jobs; never touch production containers (noevia-*, cowork-*), models.ini, /srv/noevia-models/models, other agents' folders, tailscale-router or NFS; no docker prune, force-push or stash; delete nothing; no secrets; no job starts 09:05-09:25Z; do not write to agents/b50-active.txt; start no other agents.
