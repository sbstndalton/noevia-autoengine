# Flint round 2 — fact check of the Argon memo (Fable, 2026-11-16)

Read-only. Nothing was started, stopped or changed. The only container run was `llama-server --help` on `autoengine-llama:5f60181-master`.

**Source used.** `~/noevia-work/autoengine-live` is at 51da5805, not 5f60181. `~/noevia-work/autoengine` is at 654f0e7. Commit 5f60181e exists in both, so every line below was read with `git show 5f60181:engine/llama/...`. Argon's line numbers (ggml-backend.cpp:1395, ggml-sycl.cpp:7916) are from the 51da5805 working tree; at 5f60181 they are 1640 and 7958. The logic at those lines is the same in both. The server log says "build 0 (unknown)", so the image tag is the only link to 5f60181.

## Verdicts

**1. Prefill mechanism — Fable is right, Argon is FALSE.**
- `ggml-backend.cpp:1638-1646`: a RAM-held weight first resolves to the CPU backend, because SYCL `supports_buft` is false (`ggml-sycl.cpp:7958`). That is exactly the condition the offload branch needs. It then hands the op to SYCL if `supports_op` and `offload_op` are true. Argon read the `supports_buft` test as blocking the offload; it is what enables it.
- `ggml-sycl.cpp:7981-7983`: `offload_op` is true when the batch is >= `op_offload_min_batch_size`, set from env `GGML_OP_OFFLOAD_MIN_BATCH`, default 32 (`ggml-sycl.cpp:8611`). So the variable does have an effect.
- `llama-context.cpp:934` installs `sched_copy_experts` (`:3825`); `ggml-backend.cpp:2399-2401` calls it for each RAM-held weight of a GPU split. It reads the expert ids and uploads only the experts used, once per micro-batch.
- Decode (batch 1) is below 32, so there the CPU computes the RAM-held experts.
- `server.log:330` "splits = 74 / 48": decode 48 = 23 CPU expert segments + 24 GPU segments + 1 for the token embedding. Prefill 74 = all on GPU, with a new split at each RAM-held weight (69 routed tensors plus the shared-expert tensors of blk.26, plus 2); the count fits to within one. If the CPU did the experts in both modes the two numbers would be equal. Not run with `GGML_SCHED_DEBUG`, so this is source plus count, not a trace.
- Experiments that make sense: larger `-ub` (yes: one upload round per micro-batch); `--no-op-offload` (yes, as the A/B arm that moves prefill experts to the CPU); more batch threads (only inside the `--no-op-offload` arm; with offload on, `-tb` does not touch expert work); `GGML_OP_OFFLOAD_MIN_BATCH` for short follow-ups (yes). How much of the 2.0-2.5 s per micro-batch is upload is still unmeasured; `GGML_SCHED_TIMELINE=1` (`ggml-backend.cpp:2607`) prints it.

**2. Reasoning budget — fields TRUE, the rest UNPROVEN and probably FALSE.**
- TRUE: the four request fields exist (`server-schema.cpp:354-397`), and the sampler needs both a start and an end tag (`sampling.cpp:315`).
- "thinking = 0" (`server.log:345`) does not show an empty start tag. The run used `--reasoning off` (server-config.txt: `reasoning=off`), and `server-context.cpp:1724` prints 0 whenever that flag is set.
- The template writes `<think>{{ reasoning_content }}</think>` for past turns, so `compare_reasoning_presence` (`chat-diff-analyzer.cpp:473-530`) should find start `<think>` and end `</think>`. I could not run the analyzer, so "silently skipped" is UNPROVEN; by reading, `--reasoning-budget N` alone should arm.
- FALSE: the proposed fix. The template ends with `<|assistant|>` and no newline (GGUF template; `server.log:344`), so the tag `"<|assistant|>\n"` never matches. And when end tags exist the server sets the start tag itself (`server-common.cpp:1546`) and ignores the request's value (`:1567-1570`).

**3. Placement — direction TRUE, numbers FALSE.**
- TRUE: `--fit on` kept the heavier front (blk.02-25, mostly 528-624 MiB of routed experts each) on the card and sent the lighter tail to RAM.
- FALSE: the spill is blk.26-48, 23 layers, not blk.25-48, 24. blk.26 has its whole FFN in RAM, blk.27-48 only routed experts. Proof: token embedding 311.58 + blk.26 455.37 + blk.27-48 9,416 = 10,182.95 MiB, the log's RAM total (`server.log:224-292`).
- `--n-cpu-moe N` moves only `_exps` tensors of blk.0..N-1 (`common.h:1286`, `arg.cpp:2770-2776`).
- Sum for `--n-cpu-moe 21`: model 23,888.80 - 311.58 (embedding, stays in RAM) - 9,830.00 (blk.02-20 routed) = 13,747.22; + KV 1,018.50 + compute 335.54 = **15,101 MiB**, not 15,368. Headroom **1,127 MiB** of 16,228 free (the fit-on run left 1,168).
- For 22: 14,637 MiB, headroom 1,591 MiB (Argon: 14,904). For 20: 15,549, headroom 679.
- **21 is the safe value**; 22 is the fallback. One unknown: the compute buffer holds the uploaded expert copy, and the largest RAM-held tensor grows from 176 MiB to roughly 210-270 MiB, so expect about 100 MiB less headroom.
- "4 to 5 more expert layers on the GPU": it is 4 (28 against 24), and blk.26's shared experts return to the card.
- FALSE: "21% fewer CPU bytes per token". RAM-held expert bytes are 9,830 MiB against 9,871 today. The only change is 19 CPU layers instead of 23.

**4. SVG failures — TRUE, one small exception.**
All 3 Q4 and all 6 Q8 failures have `stop_reason: max_tokens` at 8,192 output tokens; all 7 samples that stopped normally are valid (`svg_art/*.eval`, samples). Exception: Q8 `hummingbird` finished reasoning and was cut 191 characters into the SVG. Passing samples used 5,453-7,832 tokens, so the cap is tight for every prompt. GPQA: 6 of 8 hit the 3,072 cap in both runs, also TRUE.

**5. Threads and flags — topology and flags TRUE, E-core sighting UNPROVEN.**
- `lscpu -e`: CPUs 0-7 max 5,500 MHz, 8-23 max 4,700 MHz; `/sys/devices/cpu_core/cpus` = 0-7, `cpu_atom/cpus` = 8-23. One socket, one NUMA node, no SMT.
- `--help` lines 38-45: `--cpu-range`, `--cpu-strict` (default 0), `--poll` (default 50), `--cpu-range-batch` all exist. The launcher sets none, so threads are unpinned.
- "Decode threads seen on E-cores" was a one-off snapshot; nothing on disk records it.
- `--poll 0` does nothing here: the build is OpenMP (`server.log:9`), and the polling loop is compiled out under OpenMP (`ggml-cpu.c:3201-3337`). Affinity is applied under OpenMP (`ggml-cpu.c:3458-3460`).

**6. measured.md — TRUE, but both numbers are from other setups.**
- `autoengine-live/research/measured.md:112,126`: `--no-kv-offload` gave 0.41 tokens/s for the 27B **at 240K context** on a two-card layer split. Argon dropped the context size.
- `:64,119`: the 100 s for a 14-token prompt was model orn-p1 with `--cpu-moe --moe-cache-mib 20000 -ub 4096`. The "16-17 tokens/s" (`:102`) is Flash-Next IQ1_S. Neither was Flint.

## Corrected ranking, GPU1 only, Flint Q4

1. Visible-answer latency: rerun timing with `max_tokens` 4096, launch with `--reasoning auto` instead of `--reasoning off`, then `--reasoning-budget 1024`, `256`, `0`. No extra request fields. The first request shows whether the budget arms.
2. Prefill, real mixed text, env `GGML_SCHED_TIMELINE=1`: baseline, `-b 4096 -ub 2048`, `-b 4096 -ub 4096`, then `--no-op-offload` with `-tb 16` and `-tb 24`.
3. Prefix cache: `cache_prompt: true` on a 3-turn chat; then env `GGML_OP_OFFLOAD_MIN_BATCH` 32 / 128 / 512 on short follow-ups.
4. Placement: `--fit off -ngl 99 --n-cpu-moe 21 --load-mode none` (22 if the load fails). Expect a small decode gain only.
5. Decode pinning: `-t 8 --cpu-range 0-7 --cpu-strict 1`. Drop `--poll 0`.

Do not trust: Argon's prefill mechanism and every gain built on it (experiment 1 prefill +12-22%, experiment 3 prefill +15-30%, "256 experts dequantised by 16 CPU threads"); Argon's 15,368 / 14,904 MiB, "24 spilled layers", "-21% CPU bytes per token" and decode +10-20%; Argon's start-tag recipe and `<|assistant|>\n`; Argon's source line numbers. In Fable and Sol: "24 spilled layers" is 23; Fable's `--n-cpu-moe 22` and Sol's 24 are more cautious than the sum requires; every gain range in all three memos is an estimate, none was run.
