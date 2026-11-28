# newmodels agent: working notes

## Restart 2026-11-11 ~23:10Z (owner update)
- Wave-1 downloader (dl.py) had been cut off after nemotron-bolt-74b, so dory-4b, bolt-e4b and super-120b never came down.
  dl2.py was stopped; scripts/dl3.py now holds the remaining list in queue order (LFM2.5-8B dropped, LFM3 added).
  dl.py/dl2.py's `pgrep -f "[s]cripts/dl.py"` self-matched any agent process whose prompt mentions scripts/dl.py; dl3 anchors it with `^python3`.
- LFM2.5 dropped (owner): jobs 0043/0057 cancelled, the lfm25-24b-a2b download deleted, models/lfm25-*.conf removed.
- LFM3 (owner): only small dense sizes exist (LFM3-1.7B text, LFM3-Omni-2B, LFM3-VL-2B, Audio-2B). There is no MoE.
  Testing the official LiquidAI GGUFs LFM3-1.7B-Q8_0 and LFM3-Omni-2B-Q8_0 (text only). Arch "lfm3" is in the upstream build tree
  (19cce6919 "model : add LiquidAI/LFM3-1.7B" and the later LFM3 commits are ancestors of wt-up HEAD 63da5945c). Jobs 0060 and 0063.
- D jobs renamed 0061/0062 -> 0064/0065 so that they run after every P1, LFM3 included. DeepSeek stays at 0070.
- Gemma4-26B-A4B dropped from rankings, D selection and specialisation (historical row only). Gemma4-12B stays a candidate.
- I ran `git fetch` in llama-upstream/wt-up by mistake, which moved origin/master to 7bcbc04fb. I reset it with update-ref to 2cbe0ec42
  (the master merged into HEAD), so that 0039's image tag still names the tree it builds.

## Image decision (0039, 2026-11-11 23:31Z)
- Built llama-sycl:2cbe0ec4-b50 (upstream master 2cbe0ec42 + combo patches that applied cleanly, wt-up HEAD 63da5945c).
  Smoke OK; speed4k on Qwen3.6-35B-A3B layer split: pp4k 1072 t/s, tg4k 42.7 t/s.
- llama-bench layer split, Qwen3.6-35B-A3B UD-Q4_K_XL: new pp1024 1069 / tg64 45.1 (d8192: 991 / 42.3) vs
  combo 1474 / 45.0 (1364 / 42.4). Prefill regressed by 27 %, so per the rule IMAGE = llama-sycl:459ab1cd-combo-b50, and
  IMAGE.new (upstream) is the automatic fix image if a model fails on combo.
- The combo tree has every arch under test except "dory". Dory gets its own fork image (job 0061).

## Restart 2026-11-12 ~00:00Z (owner inbox: speed targets)
- ds-job.sh threshold raised 4 -> 8 t/s for the reduced P1.
- Report: t/s next to every specialisation pick; large/tiered ranked on quality once ~10 t/s, <8 t/s = "too slow for daily use";
  small/medium prefer faster when quality within noise. No speed-tuning sweeps; list speed levers as future work.
- Inbox 00:07Z: quality is the gate. Faster model preferred only when scores are within noise; never recommend a faster but clearly
  less accurate one. Speed levers in future work must show their quality effect next to the speed gain.
- Deletions are logged in DELETIONS.tsv (lightning-30b deleted 00:20Z: P1 64.5).
- Inbox 03:20Z draft heads: speed4k.sh takes XEXTRA/OUTSUF; nmjob.sh runs one extra speed4k with the conf's DRAFT= line into
  runs/M/draft/ and draftcmp.py writes compare.json (t/s both ways, acceptance, greedy-output identity). P1 always without draft.
  GGUF scan (nextn_predict_layers): only nemotron-super-120b has MTP among new models -> DRAFT="--spec-type draft-mtp --spec-draft-n-max 3".
  No same-tokenizer small draft on disk for the others (gemma-eagle3 head is for 26B-A4B only) -> "no draft head". DeepSeek: check after download.
- Nanbeige svg_art hit the 5400 s task timeout (9 t/s dense). Dense P1 job timeouts raised 10800 -> 18000 (0042/0044/0053/0055).

## 2026-11-12 07:10Z: owner lineup redirect (inbox 05:10Z-06:55Z)
- dl3 was WAIT-DISK on the cancelled DeepSeek V4.1 (233 GB, over the 150 GB cap): killed. coder-next + mistral had finished.
- dl4.py (KEEP 20 GB per T3 06:15Z): gemma4-26b-a4b-ud UD-Q4_K_XL + MTP, gemma4-31b MTP head, gemma4-e4b/e2b UD-Q8_K_XL + MTP,
  DeepSeek-V4-Flash-0731 UD-IQ3_XXS (104.2 GB, 4 shards), Qwen3.8-Flash-Next UD-Q4_K_XL (111.3 GB) last.
- Disk: 128 GB free at 07:05Z. Gemmas (~33 GB) then DeepSeek (104) needs ~10 GB more than we have (20 GB floor), and
  Flash-Next Q4 needs ~111 more. OWNER-ASK: deletions are on hold (05:40/05:50Z). Off-lineup files that could go:
  mistral-small4-119b 40G (untested, job cancelled), nanbeige43-33b 20G (tested, P1 ~79 on 8 tasks, 9 t/s), granite42-30b 17G
  (killed by owner), axion 24G, north 19G, olmo 20G, agentworld 21G, mellum 13G, phi4 9G (partial). Downloads wait for space.
- Draft heads: unsloth gemma-4 repos ship MTP drafters (arch gemma4-assistant, present in both images) -> DRAFT= in
  gemma4-26b-a4b-ud, gemma4-31b, gemma4-e4b, gemma4-e2b and nemotron-bolt-e4b (a Gemma-4-E4B finetune). DeepSeek-V4-Flash has a
  10.9 GB DSpark drafter: not run, no VRAM left in the tier. Qwen3.8-Flash-Next MTP needs the unsloth fork (not built: owner rule).
  Qwen3.8-27B built-in MTP: 0062c draftspeed for UD-Q4_K_XL vs UD-Q6_K_XL (layer split, newmodels image).
- Queue added: 0043d gemma4-26b-a4b-ud P1, 0043e deepseek-v4-flash (flagship-job.sh: >=8 t/s full P1, 3-8 reduced, <3 samples),
  0062a gemma4-e4b, 0062b gemma4-e2b, 0062c q38-27b MTP speed. Flash-Next Q4 job is queued once its download can start.
- Gemma4-26B-A4B is back in the lineup (owner 05:40Z+), overriding the earlier "dropped" note; the old QAT row stays historical.
- 08:45Z: GLM-5.3-RCO Q3_K_M (dl5.py, 75 GB, fits) queued 0043e. DeepSeek-V4-Flash job parked in newmodels/parked/ (not in queue) so it cannot hold the GPU lock while its download waits for disk; re-slot it as 0043f once ALLDONE.

## 2026-11-12 10:55Z b50-sonnet check
- Inbox empty. Scoring of glm47/gemma4-26b-ud/nanbeige/muse already in REPORT.md. 0043a bolt-74b P1 running since 09:38Z (est 150m, ~12:10Z); 7 task dirs started. Next: score bolt-74b when done, then qwen3-coder-next, glm53-rco, small/dense jobs. DeepSeek job parked until disk allows (117 GB free). No DONE yet: campaign continues.
- 11:05Z: bolt-74b scored P1 80.7, 16.84 t/s @4K; REPORT.md tables regenerated. Next: qwen3-coder-next (0043c), glm53-rco (0043e), small/dense jobs.
- 11:58Z: qwen3-coder-next scored P1 80.5, 25.89 t/s @4K; tables regenerated. Next: glm53-rco (0043e), small/dense jobs.
- 12:05Z b50-sonnet harness fix: speed4k.sh load-error grep matched llama.cpp's benign "failed to fit params ... n_gpu_layers already set by user" warning (emitted by glm5-next) and killed the container after 3 s (0043e rc=6, GGUFs were fine). Now filtered with grep -v "already set by user". 0043e requeued as 0043e2 (queue/). Re-score GLM-5.3-RCO when done; compare vs glm47-flash.
- 12:08Z b50-sonnet relaunch check: inbox empty. 0048 bolt-e4b running; 0043e2 glm53-rco queued behind it, then small/dense jobs. Nothing to score yet. No DONE: campaign continues; next launch scores bolt-e4b then glm53-rco.
- 12:36Z b50-sonnet: bolt-e4b scored P1 81.4, 33.42 t/s @4K (e4e716f). 0043e2 glm53 failed: SYCL0 had 131 MiB free, couldn't alloc 936 MiB pp buffer. Conf now -ts 33,12 -ub/-b 512; requeued as 0043e3. Dory-4b fails 'unknown architecture dory' on both images: needs 0061 fork-image job.
- 14:07Z b50-sonnet: gemma4-31b scored (P1 from scores.py; 9.82 t/s @4K; MTP short 10.8->24.9, 4K 9.8->6.6). Tables regenerated. Next: glm53-rco 0043e3, small/dense jobs.
- 14:17Z b50-sonnet: 0043e3 failed SYCL1 OOM (3.9 GiB buf, 15 GiB used) at -ts 33,12. Conf now -ts 36,9 --n-cpu-moe 38; requeued 0043e4 (next to run: 0060 lfm3 now).
- 14:47Z b50-sonnet: lfm3-1.7b scored P1 63.6, 91.0 t/s @4K. Tables regenerated. Next: 0043e4 glm53-rco, 0062a/b e4b/e2b, 0062c, 0063, 0061.
- 15:06Z b50-sonnet harness change: glm53-rco 0043e4 loaded (-ts 36,9 --n-cpu-moe 38; warm 4K 5.0 t/s, cold probe 3.99) but run-model.sh probe gate (<4 t/s abort) killed it. evals/bin/run-model.sh now reads PROBE_MIN_TPS (default 4, unchanged for others); flagship-job.sh sets 2 for the 3-8 t/s reduced branch. Requeued 0043e5.
- 17:06Z b50-sonnet: lead 17:04Z: stopped 0043e5 (killed its pgid + inspect, container gone), glm53 recorded as PARTIAL in REPORT.md. Owner 17:10Z: queued 0042-0129-nm-lfm3-kvg1-P1 (conf lfm3-1.7b-kvg1: DEV=01 -ts 0,1 -ot .*=SYCL0 = weights GPU0, KV GPU1; untested combo; meta row + dl.log ALLDONE alias added). Compare to lfm3-1.7b 63.6 / 91 t/s.
- 17:59Z b50-sonnet: lfm3-1.7b-kvg1 DONE: P1 68.3, 55.7 t/s / 1556 pp (diagnostic only, lead 18:00Z). Now: owner-approved deletions, then DeepSeek download.
- 18:05Z b50-sonnet: 7 off-lineup dirs deleted (161 GB, logged in DELETIONS.tsv), free 184 GB. dl4.py started DeepSeek-V4-Flash (104 GB); Flash-Next (111 GB) will not fit above the 20 GB floor after it, stays WAIT-DISK. Parked job 0043e-nm-deepseek-v4-flash goes back to queue as soon as ALLDONE.
- 18:25Z b50-sonnet: autoengine 18:20Z placement rule (one-card DEV=0 wins; kvg1 variant is slow, do not use). Audited confs: all models <=13 GB already DEV=0; the 17 GB ones (gemma4-26b-a4b-ud, glm47-flash, gemma4-31b) exceed a 16 GB card with KV so stay layer-split. lfm3-1.7b baseline already = DEV=0, no rerun needed. kvg1 conf stays as diagnostic only.
- 18:46Z b50-sonnet: draft sweep (lead 18:47Z). No Qwen3.8 0.6-2B exists (only 27B/Flash-Next) -> downloaded unsloth Qwen3-0.6B Q8_0 (639 MB, same 151936 vocab as coder-next, logged in dl.log) as draft. GLM-4.7-Flash and Bolt-74B GGUFs have no MTP head (scan), so only n-gram tried for GLM; Bolt-E4B already measured with Gemma-E4B MTP (draft/compare.json). draftcmp.py takes optional suffix; scripts/draftsweep.sh; jobs 0042-0140a/b/c queued (gemma26b mtp2/6 + E2B n2/4/6; coder-next 0.6B n2/4/8 + ngram m4/8/16; glm47 ngram m4/8/16). Results -> DRAFTS.md.
- 18:53Z b50-sonnet: DeepSeek-V4-Flash UD-IQ3_XXS ALLDONE (87 GB free); queued 0043f. Flash-Next Q4 (111 GB) WAIT-DISK: needs ~44 GB more above the 20 GB floor; candidates to free: glm53-rco-152e 75 GB (partial) or lfm/old Qwen3.8-27B Q4/Q6.
- 22:00Z b50-sonnet: evalq crash recovery (T3 22:00Z) fixed in evals/bin/evalq `recover_job`: a job left in running/ at runner start is requeued only if its job log, evalq.log and `journalctl -k --since <job start>` show no WATCHDOG/low_mem/OOM; otherwise (or if unsure) it goes to failed/ with `<job>.job.reason`. New `evalq recover` subcommand (refuses if live pid files) for tests; tested in /tmp/evtest with 5 fake jobs (low_mem, watchdog, clean, OOM-window, no-start). Takes effect at the next evalq runner start; the live runner was NOT restarted. Backup of the old script: /tmp/evalq.bak.
- 22:30Z b50-sonnet: swap check (owner 22:20Z): evals/bin/swapchk.sh start|end FILE writes 'in_before in_after delta out_delta OK|SWAPPED' (>50k pages swap-in). Hooked into run-model.sh (results/.../swap.txt) and speed4k.sh (newmodels/runs/<m>/swap.txt); report_tables.py appends SWAPPED to speed cells. ae jobs: call swapchk.sh the same way.
- 2026-11-13T10:45:32Z b50-sonnet: queued 0042-0415-sonnet-lctx-27b (long_context_gate 128K, 27B V3.1, 0310 config + MTP n3, CTX=131072, f16 KV; new conf models/q38-27b-v31-lctx.conf; added group N long_context_gate line to suite.conf; mem sampler in job). If it OOMs/won't fit I'll ask autoengine for KV offload flags.
- 2026-11-13T11:11:24Z b50-sonnet: Flash-Next GSQ-RCO IQ3_XXS downloaded + sha256 verified (75.8 GB, 2 shards) at /srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf; model-intake run; conf evals/models/qwen3.8-flash-next-iq3xxs.conf is a PLACEHOLDER placement (UD-Q4 conf, n-cpu-moe 30): autoengine sets the real one. UD files kept until acceptance passes (li48). 128K 27B gate job 0042-0415-sonnet-lctx-27b still queued.
