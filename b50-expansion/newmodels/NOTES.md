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
