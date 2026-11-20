# Flint GPU1 + system RAM

| Config | Load time | Layer placement GPU1 / RAM | First token 1K / 4K / 14K | Decode t/s | P1 scores | Errors |
|---|---|---|---|---|---|---|
| Flint UD-Q4_K_XL; GPU1 only; 32K; f16 KV; fit on, 1024 MiB target; 8/16 threads | 12 s smoke; 6 s P1 (warm cache) | 50/50 layers offloaded, 24 partially overflowing to host (ATTN split). GPU model 13,705.84 MiB, GPU KV 1,018.5 MiB, GPU compute 335.54 MiB; CPU-mapped model buffers total 10,182.95 MiB. 256 experts, 6 active/token; the log does not provide expert counts per device. | Content TTFT unavailable at 932 prompt tokens; 4K and 14K not run. First reasoning delta 2.250 s. | 47.46 smoke probe; 45.69 first timing run | MMLU-Pro 0.70 (10); GPQA 0.25 (8); IFEval final 0.792 (12); SVG validity 0.625 (8); math 0.90 (10); math tools 0.80 (10); HumanEval 0.867 (15); HumanEval tools 0.625 (8); MBPP 0.90 (10) | Timing run 1 emitted reasoning but no content before 128-token limit, despite enable_thinking=false; the timing script rejected the result. |

Jobs 0300-b50-flint-smoke and 0301-b50-flint-p1 completed successfully. Job 0302-b50-flint-timing failed on its first streaming request: 932 actual prompt tokens, 128 output tokens, no content delta, finish reason length, cache_n=0. First-token content latency is therefore unavailable; 2.250 s measures the first reasoning delta only. The 4K/14K runs and 64K q8_0 KV test were not run because the requested sequence stops after a failed step.

Only host renderD129 was exposed to the test container; it appears as SYCL0 inside the container. P1 placement logs are in evals/results/runs/flint-gpu1ram-p1/camp-flint-q4-gpu1ram/server-*.log. The shared runner hardcodes `-ngl 99`; each evalq job used a temporary runner copy with `--n-gpu-layers auto` substituted. P1 used `-lv 4` for placement details. The timing result and log are under agents/newmodels2/flint-gpu1ram-timing/.

Cleanup check: our Q4 test container was absent from docker ps -a. GPU1 was not free: another operator’s 0304-b50-flint-q8-p1 had started with its separate Q8 test container. That job was left untouched. No Noevia container was touched by these jobs.

## Earlier attempt

0242-b50-flint-smoke failed because explicit `-ngl 99` conflicted with `--fit on`; no result was produced. Its container was removed.
