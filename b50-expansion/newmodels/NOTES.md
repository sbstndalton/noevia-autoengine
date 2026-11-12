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
