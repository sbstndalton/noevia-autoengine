# Why Flash-Next is not bit-reproducible run to run (b50-prefetch, 2026-11-14, code reading only)

Status: **CONFIRMED by E1 (job 0042-0529b, 2026-11-14 11:32-11:49Z; live image 51da580-live, 50g ncm42, IQ4NL_NCOLS=1).**

| pair (8 G2 prompts x 256 tokens, top-10 logprobs) | bit-identical | top-1 |
|---|---|---|
| DNN on, across launches (fn-flags vs fn-flags2, stored) | 2/8 | 0.997 |
| DNN on, across launches (fn-flags vs fn-rep) | 2/8 | 0.997 |
| DNN on, **same server** (fn-rep G2 vs its repeat) | 2/8 | 0.997 |
| `GGML_SYCL_ENABLE_DNN=0`, across launches (fn-dnn0 vs fn-dnn0-2) | **8/8** | 1.0 |
| `GGML_SYCL_ENABLE_DNN=0`, same server | **8/8** | 1.0 |

- With DNN on, the 2 identical prompts are the 13- and 14-token ones, as the batch-size analysis predicted. The
  prompt lengths are 13, 35, 27, 71, 14, 34, 26 and 76 tokens.
- The noise is inside one process too, so the cause is not launch state; it is the oneDNN GEMM itself.
- Smoke is 8 in all arms. Draft acceptance: 0.791 (on) vs 0.781 / 0.781 (off).
- Speed, NOISY (host 1-min load 11-20 during the job): ~3.6K-token prefill 234 / 246 t/s with DNN on vs 246 / 261
  and 224 / 255 with DNN=0, so no visible prefill cost at 3.6K. G2 decode (with n_probs) is similar.
- Not measured yet: a quiet-host ae-speed ABAB (@4K decode, prefill), and the 27B, which is deterministic already
  and whose large prefill GEMMs may need oneDNN.
- A deterministic oneDNN setting exists: `dnnl::primitive_attr::set_deterministic(true)` (oneDNN >= 3.4). The image
  is on oneAPI 2026.1; the fork already gates a feature on oneDNN >= 3.12.3 (ggml-sycl.cpp:53). Not tried yet. It
  would keep oneDNN on and make only its reduction order fixed, so it is the candidate to try if DNN=0 costs speed.

Original analysis (before E1) below.

## What the data shows
- Each arm is a fresh server launch, and requests use `cache_prompt: false` (ae/bench.py:100). No Flash-Next run
  ever repeated a prompt inside one server, so within-process repeatability is unknown.
- Divergence depends on **prompt length**, not on timing. The server sends a prompt as a main batch of P-4 tokens plus
  a 4-token batch (tools/server/server-context.cpp:4564-4580).
  - In the 0517 A/A pairs, 37-47-token prompts are bit-identical for all 256 tokens (12/12). The 24-25-token and
    80-94-token prompts differ at step 0 (6/6 each).
  - In the demo-quality A/A, 13-14-token prompts are identical; 26-76-token prompts differ.
  - Identical prompts stay identical through 256 MTP-assisted decode steps, so decode and the draft are deterministic.
    The noise enters in prefill at some batch sizes.

## Most likely cause (~50 %): oneDNN GEMM chosen by batch size, without deterministic mode
- F32 mat-muls move from oneMKL to oneDNN at M·N·K >= 256³ (ggml-sycl.cpp:3279, 3429-3436). The F32 router
  (2560 -> 512) crosses that at N >= 13, which fits the 9-10 clean vs 20-31 noisy boundary.
- Quantised dense mat-muls go to oneDNN f16 when N > 64, because the fused kernel stops at 64 (fused-gemm.hpp:45,75;
  ggml-sycl.cpp:3388). That fits 33-43 clean vs 67-90 noisy.
- `gemm.hpp:57-66` sets only the scratchpad and the f16 math mode, never `set_deterministic`. Guess, not verified:
  oneDNN uses a split-K kernel with atomics for these small-M shapes. The dense 27B (bit-identical) has much larger M.

## Less likely
- The fork's CPU tiled MoE path (~15 %): ggml-cpu/tiled/tiled.cpp:1203-1244, used when >= 8 tokens route to an
  expert. No race was found: rows per thread don't overlap, each thread has its own workspace, and there is a barrier
  after the activation conversion (ggml-cpu.c:1689).
- Scheduler prefetch and expert upload (~5 %): ordered by an event or a sync; no gap found.
- Ruled out:
  - the MoE schedule atomics (they change row order only; columns are independent, and N=9-10 is clean);
  - the radix top-k (routing uses the deterministic bitonic argsort);
  - copies between the cards (sync copies staged through host memory);
  - alignment, the hot tier (off without AE_HOT_EXPERTS), and MTP.

## Confirming experiment (one GPU job, two launches, ~25 min)
- E1: the 24-prompt A/A with `GGML_SYCL_ENABLE_DNN=0` (ggml-sycl.cpp:470), plus `repeat: 2` inside one server. If
  the 24-25- and 80-94-token prompts become identical, oneDNN is confirmed.
  - Candidate fix: `primitive_attr.set_deterministic(true);` after gemm.hpp:58. It needs oneDNN >= 3.4; the image's
    version is not checked. Behind a flag first, then a speed check, since DNN=0 is likely slower in prefill.
- E2, only if E1 stays noisy:
  - `GGML_CPU_TILED_MM=0`, then `GGML_OP_OFFLOAD_MIN_BATCH=100000`;
  - prompts of 24-31 and 70-94 tokens (37-47 are known clean).
