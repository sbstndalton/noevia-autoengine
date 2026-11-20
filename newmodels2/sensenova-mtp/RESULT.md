# B50 SenseNova-Loop-9B MTP (2026-11-19, Opus agent, 18:18-19:20Z)

## What was missing
- The fork's own MTP code (24ea7bb: 2 src/ files) was already in branch sensenova-loop. Full list: MTP-DIFF.md.
- Gap found in both the fork and our port: LLM_ARCH_SENSENOVA_LOOP was not in `llm_arch_supports_rs_rollback`
  (src/llama-arch.cpp). draft-mtp asks for n_rs_seq = n-max recurrent snapshots; for archs outside that list
  llama_context clamps it to 0. Then the server checkpoints the recurrent state of every linear-attention layer
  execution to the host on each speculative step. On every partly rejected draft it restores the checkpoint and
  replays the accepted tokens through the trunk, which costs a second ~86 ms decode.
  The loop graph builds its linear layers with the qwen35 builders (build_conv_state / build_rs), and these already
  keep per-token snapshots, so the fix is one switch case.

## Ported
- Branch sensenova-loop (worktree wt/sensenova-loop, local only): 9062473e (the arch case + comment), 82641a3a (note in
  engine/llama/SENSENOVA-LOOP.md).
- libllama only, g++ on the N5 (`cd engine && n5run --pull -- bash build-sensenova-lib.sh`), copy-only image
  **autoengine-llama:5f60181-sensenova-c** (engine/images/sensenova.Dockerfile on 5f60181-master).
  The libllama.so md5 is cde8a57f…; image b's is b2b41c03… (a copy is kept in wt/sensenova-loop/out/prev-b).

## A/B (evalq 0593a image c, 0593b image b; Q4_K_M, GPU1 only, ctx 8192, greedy, 3 prompts x 256 tokens)
Script: scripts/mtp-ab.sh + scripts/compare.py, raw output in ab/.

| image | n-max | decode tok/s (p1 p2 p3) | mean | draft accepted / drafted | rate |
|---|---|---|---|---|---|
| b | off | 11.73 11.65 11.63 | 11.67 | - | - |
| b | 1 | 13.18 15.84 14.16 | 14.39 | 300/379 | 0.79 |
| b | 2 | 13.00 17.62 14.42 | 15.02 | 327/551 | 0.59 |
| b | 3 | 12.92 17.98 15.26 | 15.39 | 352/703 | 0.50 |
| c | off | 11.76 11.77 11.73 | 11.75 | - | - |
| c | 1 | 17.92 19.62 18.36 | 18.63 | 332/427 | 0.78 |
| c | 2 | 19.64 23.97 22.32 | **21.98** | 425/665 | 0.64 |
| c | 3 | 19.82 24.89 22.27 | 22.33 | 451/920 | 0.49 |

- The fix mattered: at n-max 2, c does 22.0 tok/s against b's 15.0 (+46%) and 11.7 without MTP (1.87x).
- Text: every MTP arm on b and c has the same tokens (b == c token for token for every prompt and n-max). Against MTP
  off: p3 matches all 256 tokens, p2 matches the first 60, p1 the first 22.
  Both splits are near-tie rewordings and the text stays coherent, not garbage:
  - p1: "the shorter blue wavelengths are scattered" vs "the shorter wavelengths of blue and violet light are scattered".
  - p2: a different but correct bullet about the iterative approach.
  All n-max values split at the same token, which points to multi-row verify-batch numerics, not to the draft. The
  previous agent also saw p2 move at ~50 tokens between two exact mHC graphs.
- Prefill is unchanged for p2/p3 (~110 tok/s). On p1 it reads lower (~80) in every MTP arm on both images, so it is
  MTP setup and not the fix.

## Chosen config
- draft-mtp n-max 2 on image c. n-max 3 is +1.6% (22.3 vs 22.0, within noise) and wastes about half of its drafts
  (rate 0.49). Two-card timing will tell if 3 is worth a swap (one flag).
- Confs ladder-sensenova-loop-9b-{q8,q4}-2gpu-mtp.conf now set IMG=...-sensenova-c (new file + mv, with a dated
  comment). The job files keep the same conf names.

## Queue notes
- 0594 (Q8 -mtp timing) started 18:57:28Z, before the conf change, and exited rc=91 after 16 s: the ladder smoke gate
  needs state/<conf>.smoke.rc, and the -mtp conf names (made by the earlier 15:50Z rename) never had a smoke.
  Requeued, sorted after the running 0595: 0595a Q8 -mtp smoke, then 0595b Q8 -mtp timing.
  Also added 0597a Q4 -mtp smoke, so 0598 (Q4 -mtp timing, image c) passes the gate.
- The other SenseNova jobs (0595 ctx, 0596/0597 Q4 smoke/p1, 0599 ctx) use the non-MTP confs (image b). That is
  fine: b and c differ only when MTP is on.
- Superseded 0593a (image b only) moved unrun to superseded/ (replaced by 0593a=c and 0593b=b).

## Two-card follow-up (Q8_0, DEV=both -sm layer --fit on, image c, draft-mtp n-max 2)
- 0595a smoke under the -mtp conf: rc=0, all 9 tasks ran, 676 s (the non-MTP Q8 two-card smoke 0592 took 1384 s).
- 0595b timing: rc=0. Decode tok/s 1K 10.1/15.6/13.3, 4K 14.4/14.7/12.9, 14K 14.2/14.9/12.9 (mean 13.7). Completions
  are short (36-105 tokens), so these are noisy. Prefill is ~450 tok/s. No non-MTP two-card timing exists; the
  non-MTP decode probe of the same conf family read 8.8-9.1 tok/s (0592/0593), so MTP gives about 1.5x here. Q8 on two
  cards is slower than Q4 on GPU1 (layer split plus Q8 bytes). The Q4 two-card -mtp timing is 0598 (after 0597a smoke).
- 0595 (Q8 two-card ctx-131072, no MTP, image b): pass, 10/10 recalled, kv=gpu.
