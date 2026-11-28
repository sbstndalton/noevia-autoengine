# B50 campaign: measured results and decision

The owner’s rule is to rank speed only after quality is within about two points of the best. This campaign cannot establish that threshold reliably for all candidates. GPU1 is committed to P2, GPU0 to production, and evalq is intentionally paused; no further GPU work is assumed.

## Recommended now

- Keep the existing Gemma E4B Q8 Fast role for now; Bolt E4B Q8 is a promising faster candidate, but its instruction score was lower and the small suite cannot prove quality equivalence (0154, 0156, 0177, 0179).
- Keep Qwen3.8-27B V3.1 UD-Q4_K_XL for the established 27B role; do not switch to Q6 or Q8 on incomplete quality and matched speed evidence (0164, 0166, 0181–0182, 0186–0188).
- Keep the existing Flash-Next IQ3_XXS chat option; do not replace it with Flint or Bolt 74B on these results. Flint Q8 quality and speed were not measured (0190–0192).
- Do not introduce the E4B draft configurations on speed alone: their quality was not measured (0157–0162, 0175–0180).

## How to read this

P1 uses small fixed subsets: for example MMLU-Pro 10, GPQA 8, IFEval 12, HumanEval 15 and MBPP 10 samples (baseline `evals/results/leaderboard.md`; campaign task logs under `evals/results/runs/0043-camp-*/`). Aggregate differences around 1.2–1.5 points can be noise; individual task uncertainty is much larger. This is not a two-point equivalence test. A single probe or one streaming run is not a benchmark. Server decode tokens/s excludes prefill; wall-clock throughput includes first-token and other time and can differ substantially. Context values below are configured windows with actual prompt sizes separately stated, not proven absolute model limits. A needle pass is evidence for that test, not general long-context quality.

Evidence paths below are relative to `~/noevia-work/`. Job IDs identify `evals/done/<ID>-0043-*.job`, or `evals/failed/` for failures; their runner logs are `evals/logs/<ID>-0043-*.log`. P1 task scores are in `evals/results/runs/0043-camp-<run>/<model>/<task>/inspect.out`. Context artifacts are `b50-expansion/sweeps/ctx-0043-camp-<name>.{txt,json}`. Streaming artifacts are `agents/newmodels2/stream-camp-<name>/<words>.json`.

## Fast: Bolt E4B vs Gemma E4B

| Q8 model | Knowledge / math / code / tools / instructions, % | One streaming run, server decode; wall | Evidence |
|---|---|---|---|
| Bolt E4B | 68.8 / 95.0 / 89.4 / 87.5 / 93.1 | 33.35 t/s; 17.12 s | P1 0154 `evals/results/runs/0043-camp-e4b-q8-p1/`; stream 0177 `stream-camp-bolt-e4b-q8/3100.json` |
| Gemma E4B | 43.8 / 95.0 / 79.4 / 87.5 / 100.0 | 30.82 t/s; 18.33 s | P1 0156 `evals/results/runs/0043-camp-gemma-q8-p1/`; stream 0179 `stream-camp-gemma4-e4b-q8/3100.json` |

The stream prompt was 3,553 tokens and output 512 tokens in each run. Bolt led this small P1 in knowledge and code; Gemma led instructions. Do not treat those differences as a universal quality ranking. Historical baseline `evals/results/leaderboard.md` reverses their knowledge ordering; its configurations and samples are not a matched repeat. Bolt BF16 P1 0152 gave 55.0 / 95.0 / 87.2 / 87.5 / 93.1 (`evals/results/runs/0043-camp-e4b-bf16-p1/`); Q8 is the practical candidate, subject to the same uncertainty.

## Qwen3.8-27B quant comparison

| Quant | P1 evidence | Speed evidence | Highest context actually evidenced |
|---|---|---|---|
| V3.1 UD-Q4_K_XL | MMLU-Pro 90%, GPQA 25%, HumanEval 93.3%, IFEval 93.1% (0164, `evals/results/runs/0043-camp-q38-27b-v31-q4-p1/`) | 24.21 server t/s, 30.06 s wall, 3,663-token prompt and 512 output (0186, `stream-camp-q38-27b-v31-q4-stream32/3100.json`) | 32,768 configured, 30,417 prompt tokens, 10/10 needles (0170, `ctx-0043-camp-q4-f16-32768.json`, f16 KV). Historical 128K long-context gate passed per `agents/newmodels2/PLAN.md`, citing `q38-27b-v31-lctx`; separate older configuration. |
| V3.1 UD-Q6_K_XL | MMLU-Pro 70%, GPQA 37.5%, HumanEval 93.3%, IFEval 93.1% (0166, `evals/results/runs/0043-camp-q38-27b-v31-q6-p1/`) | 15.57 t/s four-token probe only (0166, `.../probe.json`); matched stream failed 0187. Comparable sustained speed not measured. | 65,536 configured with successful P1, not a filled-context test (0166, `evals/logs/0166-0043-camp-q38-27b-v31-q6-p1.log`). Long-context needle maximum not measured; 0194–0198 failed to start. |
| Q8_0 | P1 quality not measured; 0181–0182 failed (`evals/logs/0181-*`, `0182-*`) | 14.34 t/s four-token f16-KV probe only (0167, `evals/results/runs/0043-camp-q38-27b-q8-f16-fit-probe/`); matched stream failed 0188 | 65,536 configured, 63,161 prompt tokens, 10/10 needles, q8_0 KV (0205, `ctx-0043-camp-q8q8-65536.json`). At 131,072 the server failed to start (0206, corresponding `.txt`); higher rungs skipped. |

The Q4/Q6 P1 results do not establish a reliable winner within two points; the Q8 needle result uses compressed KV and is not a comparable quant quality test. Q4 0171–0174 failed to start; this is not proof of its maximum capacity. Q6 0199–0203 skipped because the required f16 allocation-failure evidence was absent. Job exit zero alone does not mean a needle ran. No matched sustained Q6/Q8 speed or complete Q8 quality means no defensible three-way quant ranking.

## Flash-Next and Flint chat

Flash-Next GSQ-RCO IQ3_XXS reached a 196,608-token configured window with 194,265 actual prompt tokens and 10/10 needles; server prefill 130.6 t/s, decode 8.52 t/s, wall 1,506.5 s (0212, `b50-expansion/sweeps/ctx-0043-camp-flash-196608.json`). The 262,144 attempt 0213 stopped at the GPU1 guard before model execution; its maximum is not measured. At 3,663 prompt tokens and 512 output, one stream measured 15.19 server decode t/s and 72.31 s wall (0190, `stream-camp-flash-next-iq3xxs-stream32/3100.json`).

Flint Q8 was NOT measured: stream 0191 failed to allocate GPU memory before inference; Flint Q4 stream 0192 also failed allocation (`evals/logs/0191-*`, `0192-*`). Their campaign P1 and context ladders were not measured. Flash IQ3_XXS campaign P1 was not measured either. The older Flash Q4 leaderboard scores are for a different quant and cannot establish IQ3 quality (`evals/results/leaderboard.md`). There is no supported Flint-versus-Flash chat quality or speed winner.

## Bolt 74B 24GB vs 27B

The 24GB build P1 0169 scored MMLU-Pro 80%, GPQA 50%, HumanEval 93.3%, IFEval 86.1%, and math 80% (`evals/results/runs/0043-camp-bolt-74b-p1/`). Q4 27B 0164 scored 90%, 25%, 93.3%, 93.1%, and 100% respectively (`evals/results/runs/0043-camp-q38-27b-v31-q4-p1/`). Mixed results and small samples do not establish equivalence. The 74B four-token probe was 12.31 server t/s (0169 `probe.json`), not comparable to the 27B streaming result; 0189 failed compute-buffer allocation before streaming. The 262,144 context attempt 0185 failed to start (`ctx-0043-camp-bolt74-262144.txt`). Matched sustained speed and maximum context are not measured. The older leaderboard’s 74B is a different UD-Q4 build and must not be substituted.

## Draft / MTP

Six short prompts per arm, server-reported mean decode: Bolt BF16 19.7 → 49.6 t/s (0157–0158), Bolt Q8 34.5 → 80.5 (0159–0160), Gemma Q8 31.8 → 73.7 (0161–0162); source `b50-expansion/sweeps/0043-camp-<arm>-short.txt`. These gains are workload dependent. On one 3,553-token prompt with 512 output, Bolt Q8 33.35 → 48.27 server t/s, wall 17.12 → 12.38 s (0177–0178); Gemma Q8 30.82 → 43.99, wall 18.33 → 13.38 s (0179–0180), in the respective `stream-camp-*/3100.json` files. Draft quality was not measured: no completed draft P1 gate. The 27B and Flash context/stream tests already use MTP; their standalone draft gain and quality comparison were not measured here.

## Failed and skipped work

- 0150 selected an empty task group; only its arithmetic probe ran (`evals/logs/0150-*`). 0151 corrected the smoke.
- 0171–0174, 0185, 0194–0198 and 0206: context runner reports `FAILED TO START` in corresponding `b50-expansion/sweeps/ctx-0043-camp-*.txt`; its wrapper reported success, so these are not passes. Cause is not established by those artifacts.
- 0181–0183: server startup failed (rc 6, `evals/logs/0181-*` through `0183-*`); exact underlying cause not established from the captured runner logs. 0184 stopped because its required smoke failed (`evals/logs/0184-*`).
- 0187–0189 and 0191–0192: server GPU allocation failed (`evals/logs/<job>-0043-*.log`). No inference speed resulted.
- 0199–0203 skipped without required f16 OOM evidence; 0207–0208 skipped after the prior Q8 rung failed (`evals/logs/<job>-0043-*.log`).
- 0213 failed the GPU1 busy guard, rc 90, before model launch; this is not a model bug (`evals/logs/0213-0043-camp-flash-262144.log`).

## What would be needed next

When suitable isolated GPU capacity is available, not while P2 and production occupy the devices:

1. Repeat matched Fast P1 plus larger representative instruction, knowledge and code tests; repeat streaming at short and long prompts. Run the same quality suite with and without E4B MTP (planned 0241–0246) before adopting draft.
2. Run matched Q4/Q6/Q8 P1 and larger 100-item MMLU-Pro and GPQA extensions (planned 0238–0240), matched streaming, and context ladders with placement and actual needle results recorded. Check q8 KV quality separately. Diagnose failed starts before interpreting capacity.
3. Complete Flash IQ3_XXS and Flint Q4/Q8 smoke, P1, matched streams and context ladders (planned 0213–0223 and 0232–0237); specifically retry Flash 262,144 and measure Flint Q8.
4. Repeat Bolt 74B 24GB matched stream and context test with a viable allocation; compare its quality on the same expanded suite as 27B. These are proposed tests, not results and not authorization to disturb the paused queue.
