# B50 checkpoint (written by the B50 manager, 2026-11-16 ~21:00Z)

Purpose: save progress before the weekly reset (Mon 2026-11-16 23:00Z). The owner will run Fable-only models afterwards. Nothing was killed mid-run.

## Running or queued in evalq
- 0304-b50-flint-q8-p1 (Flint Q8_0, GPU1 + system RAM, P1 quality). Started 19:14Z with a 3-hour budget, so it should end by about 22:15Z. LET IT FINISH. Do not kill it. Container: eval-srv-camp-flint-q8-gpu1ram.
- Queue depth after that: 0, unless the owner or Noevia adds jobs.
- 0302-b50-flint-timing: FAILED at 19:13Z (no first content within 128 tokens). Cause: reasoning-first output, the same issue as the P2 service. Needs a fix (reasoning off in the request, or count reasoning as the first token) before the 4K and 14K timing runs. Not queued.
- Held, not deleted: 31 B50 campaign jobs in ~/noevia-work/evals/held. Most span GPU0 and GPU1 (Flint Q4/Q8 ladders, Flash-Next, 27B ladders). Do NOT move them back while production runs on GPU0.

## Results so far
- Flint Q4 UD-Q4_K_XL, GPU1 only + system RAM (layers via --fit on, no -ngl): loads in about 12 s, 50 layers on GPU1, 24 partly in RAM. Smoke 0300 passed (rc 0, 1368 s; log shows 44.07 tokens/s over 9 tasks). P1 0301 passed (rc 0, 4419 s). Detail: ~/noevia-work/agents/newmodels2/FLINT-GPU1RAM.md. Caution: the top of that file may still show the old failed attempt; 0300 and 0301 are the valid results.
- Flint Q8_0 smoke 0303 passed; quality 0304 running.
- Flash-Next IQ3_XXS: 196K context works (262K not measured). See CAMPAIGN.REPORT.md.
- Campaign verdicts (sent to the Noevia thread): keep Qwen3.8-27B V3.1 Q4 for chat; Bolt-E4B Q8 faster than gemma-4-E4B Q8 but quality mixed.
- P2-LATENCY.md: P2 SYCL first token 0.5 s at 1K, 1.45 s at 4K, 4.9 s at 14K; decode 52/51/47 tokens/s (P2 now OFF).
- Council memos (Flint: Hydrogen, Sol, Opus; Haiku check): ~/noevia-work/agents/council-b50/. Haiku found Hydrogen's numbers and MTP gains unsupported; treat its claims as unverified.

## GPU state
- GPU1: used by 0304 until about 22:15Z, then free. The P2 container noevia-inference-llama-sycl-1 is STOPPED (not removed) and must not be touched by B50. Noevia decides when it returns.
- GPU0: production llama-1 (gemma-4-E4B), running and healthy. B50 must NOT use GPU0 without the owner's explicit yes.

## Open owner requests (need his yes)
1. Flint split on GPU0 + GPU1 + system RAM, with KV overflow to RAM and SSD. Needs his yes because GPU0 is production.
2. CPU-only Flint rerun (about a 15-minute wait for the weights to load from SSD). Needs his yes.

## How to relaunch
- Timing fix: edit the 0302 job so the request has chat_template_kwargs enable_thinking false (or count reasoning_content as the first token); then run the 4K and 14K timing for Q4 and Q8 through evalq (lock ~/noevia-work/b50.lock). One model on GPU1 at a time.
- Q8 quality: 0304 finishes by itself. Read its result in ~/noevia-work/evals/done or the evalq log.
- Held jobs: move only the ones that use GPU1 alone, and only after GPU0's plan is settled. Never move the both-card jobs back while GPU0 is production's.
- Agents: one Terra or Luna at a time; Sonnet high only as the ChatGPT substitute after a usage-limit failure; Gemini last and unverified.
- Automation: the B50 + Noevia 30-min check-in (scheduled-task:91f3e410-73de-4215-813f-bc7b9b4f6f3f) is disabled at the owner's request; re-enable it only when he says so.

## UPDATE 2026-11-16 21:10Z (overrides the "running" lines above)
- 0304-b50-flint-q8-p1 FINISHED: rc 0 at 20:58:29Z (6254 s). Its container is gone. Result in ~/noevia-work/evals/logs and the job's done/ record. Not yet written into FLINT-GPU1RAM.md; read the log for the Q8 P1 numbers.
- GPU1 is FREE as of 21:10Z. No B50 container on GPU1. Handed back to Noevia (line sent to the Noevia thread).
- evalq queue: empty. Noevia's job 0153-pb7-j1a-rerun started 21:07Z (theirs).
- 0302 timing fix is still NOT done (see above).

## UPDATE 2026-11-16 22:10Z (latest, supersedes earlier status)
- Q4 timing 0302: DONE rc 0 (results in agents/newmodels2/flint-gpu1ram-timing/results.json). First token (any, mostly hidden reasoning) 2.2 s at 1K, 8.1 s at 4K, 31 s at 14K; decode 46 / 44 / 41 tokens/s. No visible answer within 128 tokens (content-first time still unmeasured).
- Q8 timing 0306: DONE rc 0 at 21:51Z (results in agents/newmodels2/flint-gpu1ram-timing-q8/results.json). Numbers above.
- Opus Flint decision memo: one bounded job running (writes agents/newmodels2/FLINT-DECISION.md when done).
- evalq queue: empty. No GPU job running. GPU1 free. P2 still OFF.
- Q8 timing numbers (first token any, decode): 1K 4.2 s, 35.8 tok/s; 4K 14.1 s, 34.6 tok/s; 14K 48.2 s, 32.8 tok/s. Q4 for comparison: 1K 2.2 s, 46 tok/s; 4K 8.1 s, 44 tok/s; 14K 31 s, 41 tok/s.

## FINAL SAVE 2026-11-16 22:32Z (owner-ordered stop before the weekly reset; supersedes earlier status)
Status: nothing running or queued from B50. evalq queue empty (checked 22:31Z). No B50 eval container. GPU1 free. GPU0 is production llama-1 only (healthy, 41 h). P2 SYCL stopped, not removed, left alone.
Flint results (all rc 0 unless noted):
- Q4 UD-Q4_K_XL, GPU1 + RAM: smoke 0300 passed (44.07 tok/s over 9 tasks); P1 0301 passed (4419 s); timing 0302 DONE (1K first token 2.2 s, 4K 8.1 s, 14K 31 s; decode 46/44/41 tok/s). First token is hidden reasoning; visible-answer latency NOT measured.
- Q8_0, GPU1 + RAM: smoke 0303 passed; quality 0304 finished rc 0 at 20:58Z (6254 s); timing 0306 DONE (1K 4.2 s, 4K 14.1 s, 14K 48.2 s; decode 35.8/34.6/32.8 tok/s).
- Decision memo (Opus, bounded): ~/noevia-work/agents/newmodels2/FLINT-DECISION.md. Recommends Q4 on GPU1 + RAM for the lighter chat role (quality within noise; Q4 faster).
- Not measured: visible-answer latency, KV overflow to RAM/SSD, 64K KV, GPU0 split, whether Q8 SVG drop came from reasoning limit.
- Old job 0242 (-ngl 99 smoke) is HELD on purpose: it fails on that flag. Its fixed replacement was 0300.
Owner decisions still open: (1) Flint on GPU0+GPU1+RAM with KV overflow (needs his yes for GPU0); (2) CPU-only Flint rerun (about 15 min load; needs his yes).
How to relaunch: evalq only, one job at a time, GPU1 only unless the owner says yes for GPU0. Timing script: /tmp/flint-gpu1ram-stream.py (check fixed; backup flint-gpu1ram-stream.py.bak in this folder); Q8 timing server copy: flint-q8-timing-server.sh. Held jobs: ~/noevia-work/evals/held (31; both-card jobs stay held while GPU0 is production). Agents: one Terra or Luna at a time; Sonnet high only after a ChatGPT limit; Gemini last and unverified.
Automation: B50 + Noevia 30-min check-in disabled by the owner-order save step (not deleted).
