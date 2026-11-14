# Why Flash-Next is not bit-reproducible run to run (b50-prefetch, 2026-11-14, code reading only)

Status: **strong lead, not confirmed.** No GPU run has tested it yet.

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
