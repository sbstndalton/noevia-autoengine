# Flint quant decision (Q4 vs Q8, GPU1 + system RAM)

Written 2026-11-16 ~22:00Z by a read-only review agent from existing results. No GPU run was started.
Sources: FLINT-GPU1RAM.md, B50-CHECKPOINT.md, evals/logs/evalq.log + job logs 0300-0306,
flint-gpu1ram-timing/results.json (Q4), flint-gpu1ram-timing-q8/results.json (Q8),
evals/results/runs/flint-gpu1ram-{smoke,p1}{,-q8}/, evals/models/camp-flint-{q4,q8}-gpu1ram.conf.
Usage check: no Noevia usage line was found in the evalq or job logs, so the 97% stop could not be checked there.

## Setup (same for both)
Configs camp-flint-q4-gpu1ram / camp-flint-q8-gpu1ram: image autoengine-llama:5f60181-master, DEV=1 (GPU1 only),
CTX 32768, `--fit on --fit-target 1024`, 8/16 threads, f16 KV. Only the GGUF differs
(flint-UD-Q4_K_XL.gguf vs flint-Q8_0.gguf).
Placement: Q4 50/50 layers on GPU1, 24 partly overflowing to RAM (15,059 MiB used on GPU1).
Q8 50/50 layers, 34 partly overflowing (fit plan ~14.8-15.1 GiB on GPU1; full model ~41 GiB).

## 1. Flint Q4 (UD-Q4_K_XL)
- Smoke 0300: rc 0, 1368 s. 3 samples per task: MMLU-Pro 0.667, GPQA 0.333, IFEval 0.708, SVG 0.667,
  math 0.667, math tools 0.667, HumanEval 1.0, HumanEval tools 0.667, MBPP 1.0.
- P1 0301: rc 0, 4419 s. Scores in the table in section 3.
- Timing 0302 (second attempt 21:17Z, rc 0, 181 s; first attempt 19:13Z failed on the "no content" check).
  3 runs per size, cache_n 0:

| Prompt tokens | First token (s) | Prefill t/s | Decode t/s |
|---|---|---|---|
| 932 (1K) | 2.23 / 2.24 / 2.24 | ~427 | 46.0-46.1 |
| 4,012 (4K) | 8.10 / 8.15 / 8.11 | ~500 | 43.8-44.1 |
| 14,246 (14K) | 30.89 / 31.23 / 31.49 | ~460 | 40.7-40.9 |

IMPORTANT: every run ended with finish_reason "length" and an empty answer. The "first token" above is
`ttft_any_s`, the first REASONING token; `ttft_content_s` is null in all 9 runs. Flint thinks first even
with enable_thinking=false, and wrote no visible answer within 128 tokens. So the numbers above are
prefill time only. Real time-to-visible-answer = prefill + (reasoning length / decode speed), e.g. each
128 hidden tokens adds ~2.8 s at 46 t/s. The reasoning length is NOT measured.

## 2. Flint Q8_0
- Smoke 0303: rc 0, 1699 s. 3 samples per task: MMLU-Pro 0.0, GPQA 0.333, IFEval 1.0, SVG 0.0, math 0.667,
  math tools 1.0, HumanEval 1.0, HumanEval tools 1.0, MBPP 1.0.
- P1 0304: rc 0, 6254 s (1.42x the Q4 P1 wall time).
- Timing 0306: rc 0, 270 s, same script and prompts as 0302:

| Prompt tokens | First token (s) | Prefill t/s | Decode t/s |
|---|---|---|---|
| 932 (1K) | 4.81 / 4.24 / 4.23 | ~197-224 | 33.5-35.8 |
| 4,012 (4K) | 14.15 / 14.18 / 14.11 | ~286 | 34.5-34.8 |
| 14,246 (14K) | 48.38 / 48.13 / 48.43 | ~296 | 32.6-32.9 |

Same caveat: all reasoning-first, empty answer, `ttft_content_s` null.
Q8 vs Q4: prefill ~1.6-1.9x slower (first token +2 s at 1K, +6 s at 4K, +17 s at 14K), decode ~24% slower.

## 3. Quality: Q4 vs Q8 P1 (same suite, same samples, temperature 0, seed 42)

| Area | n | Q4 | Q8 | Diff (Q8-Q4) |
|---|---|---|---|---|
| MMLU-Pro | 10 | 0.70 | 0.70 | 0 |
| GPQA | 8 | 0.25 | 0.25 | 0 |
| IFEval (final_acc) | 12 | 0.792 | 0.931 | +0.139 |
| SVG validity | 8 | 0.625 | 0.250 | -0.375 (5/8 vs 2/8) |
| Math | 10 | 0.90 | 0.90 | 0 |
| Math tools | 10 | 0.80 | 0.90 | +0.10 (1 sample) |
| HumanEval | 15 | 0.867 | 0.800 | -0.067 (1 sample) |
| HumanEval tools | 8 | 0.625 | 0.625 | 0 |
| MBPP | 10 | 0.90 | 0.80 | -0.10 (1 sample) |
| Mean of 9 | | 0.718 | 0.684 | -0.034 |
| Mean without SVG | | 0.729 | 0.738 | +0.009 |

Reading: with n = 8-15, one sample moves an area by 6.7-12.5 points; stderr per area is 0.09-0.18.
Every difference except SVG and IFEval is one sample. Leaving out SVG, the means differ by 0.9 points,
inside the ~1.2-1.5 point noise band. IFEval favours Q8, SVG favours Q4; both are within ~2 stderr and
point opposite ways. SVG Q8 used 61k output tokens over 8 samples (max_tokens 8192); whether the Q8
SVG drop is long reasoning hitting the limit was NOT checked. Conclusion: no measurable quality cost of
Q4 vs Q8 on this suite.

## 4. Recommendation
Use Flint UD-Q4_K_XL (Q4) for a lighter Flash-Next chat role on GPU1 + RAM.
- Quality equal to Q8 within noise on P1 (mean 0.718 vs 0.684; 0.729 vs 0.738 without SVG).
- Faster: decode 46/44/41 vs 35/35/33 t/s; prefill first token 2.2/8.1/31 s vs 4.2/14.1/48 s at 1K/4K/14K.
- Less RAM spill (24 vs 34 partial layers), shorter eval wall time (4419 vs 6254 s).
Q8 has no measured benefit that pays for ~1.3x slower decode and ~1.7x slower prefill.
Caveat for the role itself: even Q4 needs ~31 s before the first (hidden) token at 14K, so long-context
chat on GPU1 + RAM is slow; 1K-4K prompts are the realistic range.

## Not measured
- Visible-answer latency (time to first content token) for both quants: Flint reasons first and
  ignores enable_thinking=false. Needs a run with a larger max_tokens that records reasoning length,
  or a working reasoning-off switch (e.g. reasoning budget 0 / template fix).
- Reasoning length per request, and whether hidden reasoning causes the Q8 SVG drop.
- KV overflow to RAM/SSD and 64K q8_0 KV (not run; 0302 first attempt stopped the sequence).
- GPU0 + GPU1 split (needs owner yes; GPU0 is production).
- CPU-only Flint (needs owner yes).
- Repeat P1 runs (single run each, so run-to-run noise for Flint itself is not measured).
