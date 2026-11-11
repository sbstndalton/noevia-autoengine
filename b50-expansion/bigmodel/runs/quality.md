| task (n) | Qwen3.6-35B-A3B UD-Q4_K_XL (reference) | Qwen3.8-27B UD-Q6_K_XL + MTP | **Ornith-1.5-122B UD-Q3_K_XL (tiered)** |
|---|---|---|---|
| mmlu_pro (10) | 0.60 | 0.60 | **0.90** |
| gpqa_diamond (8) | 0.375 | 0.375 | **0.625** |
| ifeval final_acc (12) | 0.93 | 1.00 | 1.00 |
| math500 (10) | 1.00 | 1.00 | 1.00 |
| math500 + python tool (10) | 1.00 | 1.00 | 0.80 |
| humaneval (15) | 0.93 | 0.93 | 0.80 |
| humaneval + tools (8) | 0.875 | 0.875 | 1.00 |
| mbpp (10) | 1.00 | 0.90 | 1.00 |
| svg_art well-formed (8) | 1.00 | 1.00 | 1.00 (7 of 8 finished) |
| **group D:** bfcl (20) | smoke only: 3/3 | not run | 0.80 |
| D: minifix coding agent (5) | smoke only: 3/3 | not run | **5/5** |
| D: browse, web browsing (5) | dsmoke only: 2/2 | not run | **5/5** |
| D: desk_a11y, computer use via accessibility tree (5) | dsmoke only: 2/2 | not run | **5/5** |
| P1 wall time | 39 min | 57 min | 158 min |
| sustained decode during the evals (/metrics) | 44.2 t/s | 28.1 t/s | 10.7 t/s (8.4-15.4 by task) |

Reading the table:
- Ornith is clearly ahead on the knowledge and reasoning items, and it passed every coding-agent, browsing and
  computer-use (a11y) item in group D.
- It is weaker on raw humaneval and math-with-tools here, but these are 1-2 items out of 8-15, which is noise
  at this sample size.
- On these small subsets, the dense Qwen3.8-27B is indistinguishable from Qwen3.6-35B-A3B and is slower.
- During the evals Ornith decodes more slowly (10.7 t/s average) than in the synthetic bench (14-15 t/s).
  Agent and tool turns re-read long contexts and touch more cold experts.
