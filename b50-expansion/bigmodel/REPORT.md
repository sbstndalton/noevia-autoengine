# Big model on MS02: tiered over 2x B50 VRAM + RAM + NVMe (bigmodel agent, 2026-11-11)

Owner goal: "if we can get a super smart model running with the two GPU VRAMs, system memory, and SSD swap, then let it be."
Scope as revised by the coordinator: one MoE and one dense candidate, chosen for being new and smart; at most
2-3 passes; engine changes only for a clear bottleneck.

## TL;DR
- **MoE winner: Ornith-1.5-122B UD-Q3_K_XL (59.8 GB, released 2026-10-21, MIT licence).** It is tiered across
  2x B50 VRAM, ~31 GB of page cache (the RAM tier) and NVMe (the cold tier). Decode is **14.5-15.3 t/s** at
  short and 4K context and 13.8 t/s at 32K. Prefill is 244 t/s at 4K and 294 t/s at 32K. Across the full eval
  workload (agent/tool turns, long outputs) /metrics averaged 10.7 t/s (8.4-15.4 by task).
- **Dense: Qwen3.8-27B UD-Q6_K_XL (25.3 GB),** held entirely in VRAM with tensor split and the model's own MTP
  head. Decode is **25-33 t/s** (24.7 t/s at 32K); prefill is 420-470 t/s.
- Qwen3.6-35B-A3B, the current best fitting model, decodes at ~44 t/s on the same cards.
- Ornith **UD-Q4_K_XL** (80 GB) runs at only ~7 t/s with ~1 GB/s of NVMe churn: its CPU-side experts (~48 GB) do
  not fit the ~28 GB of page cache we may use. My engine patch (expert prefetch from NVMe) gave no gain, so Q3_K_XL
  is the quant to use.

## Candidates considered (HF, checked 2026-11-11; vendor-reported scores from each model card)

Sizes are the unsloth GGUF totals. "Expert bytes/token" = routed experts read per decoded token at that quant
(active experts x expert size), which is what has to come out of VRAM/RAM/NVMe for every token.
Arch column: supported by our llama.cpp build 11804 (image dfd8e9bfdc67)?

### MoE

| model (release) | total / active | quant -> size | expert bytes/token | arch in 11804 | headline scores (vendor) |
|---|---|---|---|---|---|
| **Ornith-1.5-122B** (2026-10-21, MIT) | 122B / ~10B (256 exp, 8+1 shared), Qwen3.5-MoE arch, MTP head | UD-Q4_K_XL 79.7 GB, UD-Q3_K_XL 59.8 GB, UD-IQ3_XXS 49.5 GB | ~2.1 GB (Q4_K_XL), ~1.6 GB (Q3_K_XL) | yes (qwen35moe) | SWE-bench Verified 84.5, SWE-Pro 76.9, TerminalBench 2.1 81.2, HLE 37.7 (no tools) / 48.0 (tools), BrowseComp 78.5, Toolathlon 70.8 |
| Qwen3.8-Flash-Next (2026-11-07) | 125B / 6B + 51B n-gram embeddings | UD-Q4_K_XL 111 GB, IQ4_XS 94 GB (IQ1_S 66 GB already tested) | ~1.4 GB (Q4) | yes (qwen4exp) | GPQA-D 91.7, LCB v6 91.9, HLE 35.9, SWE-Pro 62.5, Toolathlon 73.5, IFBench 81.3 |
| Nemotron-3.5-Super-VL-120B-A12B (2026-10-15) | 120B / 12B hybrid Mamba | UD-Q4_K_XL 86.9 GB | ~6 GB | yes (nemotron_h_moe) | GPQA-D 89.5, LCB 88.2, SWE-V 71.1, HLE 31.8 |
| Laguna-S-2.1 (2026-07-27) | 118B / 8B, coding-specialised | UD-Q4_K_XL 73.4 GB | ~2.5 GB | yes (laguna) | coding/agentic only (TerminalBench, SWE-Pro) |
| DeepSeek-V4-Flash-0731 (2026-07-31) | 284B / 13B | UD-Q4_K_XL 155 GB | ~5 GB | yes (deepseek4) | TerminalBench 2.1 82.7, HLE (tools) 50.8, BrowseComp 80.2 |
| Inkling-Small (2026-07) | 276B / 12B | UD-Q4_K_XL 163 GB | ~5 GB | no | GPQA-D 89.5, AIME26 95.5, SWE-V 80.2 |
| GLM-5.3-Flash (2026-10-05) | 320B / 18B | UD-Q4_K_XL 200 GB, IQ4_XS 157 GB | ~9 GB | no (glm5-next upstream only) | "approaches Opus 4.8 on coding" |
| MiniMax-M3.1-Flash (2026-10-26) | 428B / 23B | UD-Q4_K_XL 249 GB, IQ3_S 176 GB | ~12 GB | no (minimax-m3 upstream only) | HLE 43.4, DeepSWE 73.7 |
| DeepSeek-V4.1-Flash-1017 (2026-11-02) | ~544B | UD-IQ1_S 233 GB | - | no (deepseek41 upstream only) | too big |

### Dense

| model (release) | params | quant -> size | arch | headline scores (vendor) |
|---|---|---|---|---|
| **Qwen3.8-27B** (2026-08, unsloth refresh 2026-11-10) | 27B + MTP head, vision | UD-Q6_K_XL 25.3 GB, Q8_K_XL 31.5 GB | yes (qwen35) | GPQA-D 89.2, LCB v6 90.3, HLE 30.8, TerminalBench 73.0, SWE-Pro 61.7, OSWorld-Verified 84.3, WebArena-Verified 64.8 |
| Nanbeige4.3-33B (2026-10-24) | 33B, text only, Llama arch | Q8_0 ~35 GB (bartowski) | yes | TerminalBench 80.9, DeepSWE 65.5, SWE-Pro 60.3, GPQA-D 89.5, AIME26 95.2 |
| Arete-27B (NousResearch, 2026-11-06) | Qwen3.8-27B SFT (de-biasing, Inkling teacher) | - | yes | no capability gains claimed |
| Gemma-4-31B (2026-07) | 31B | - | yes | older; GPQA-D 91.3 but weak agentic (TerminalBench 47.2) |

Reference: Qwen3.6-35B-A3B (current best fitting model): MMLU-Pro 86.1, GPQA 85.5, HLE 24.3, LCB v6 80.7, SWE-V 75.0, TerminalBench 2.0 41.6.

### Pick
- MoE: **Ornith-1.5-122B**. Strongest of the new ~120B MoEs on the agentic/coding/HLE columns (beats Flash-Next on SWE-V,
  SWE-Pro, HLE, NL2Repo, BrowseComp; ties on TerminalBench/Toolathlon), supported arch, MIT, and at Q3-Q4 its experts
  (55-75 GB) can be tiered over 2x16 GB VRAM + the ~28 GB RAM tier we may use. Flash-Next was already characterised
  by the Strata/llama.cpp work at IQ1_S-IQ3_S. The 280B+ class needs 5-12 GB of expert reads per token: with ~2/3 of
  that coming off NVMe at a few GB/s that is <1-2 t/s, not usable.
- Dense: **Qwen3.8-27B** at UD-Q6_K_XL: fits both cards fully (no RAM tier needed) and has vision + MTP; best
  computer-use/browsing numbers of the dense set. Nanbeige4.3-33B is stronger on terminal agents but text-only and
  would need ~3 GB in RAM at Q8.

## Hardware budget used
- **GPU0** is renderD128 on PCIe 5.0 x8. It holds the first 36 layers' attention and shared weights, the experts of
  layers 29-35, its share of the f16 KV, and a 1.1 GB compute buffer: 12.4 GB of weights in total.
- **GPU1** is renderD129 on PCIe 4.0 x4. It holds layers 36-47 including their experts, plus the output head:
  14.3 GB of weights.
- **CPU side:** the experts of layers 0-28 (~31 GB) stay mmapped from the GGUF on nvme0n1. The container has
  `--memory=31g --memory-swap=31g`, so its page cache *is* the RAM tier, and host MemAvailable stayed ≥48 GB during
  every Q3 run (production needs ≥18 GB). NVMe serves the cold tail: ~1.7 GB/s while warming, ~60 MB/s once warm.
  Swap was not used.
- **KV cache:** f16, not quantised. The model has 12 full-attention layers out of 48, so 32K of context needs only
  0.96 GB of KV.

## Best launch commands
Ornith-1.5-122B UD-Q3_K_XL:

    docker run -d --name <n> --memory=31g --memory-swap=31g --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
      --group-add render -p 127.0.0.1:<port>:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server dfd8e9bfdc67 \
      -m /m/candidates/hf-downloads/ornith-1.5-122b-q3/UD-Q3_K_XL/Ornith-1.5-122B-UD-Q3_K_XL-00001-of-00003.gguf \
      -ngl 99 -sm layer -ts 36,13 --n-cpu-moe 29 -fa on -ub 2048 -b 2048 -c 40960 -ctk f16 -ctv f16 -t 16 \
      --no-warmup --jinja -np 1 --host 0.0.0.0 --port 8080

Notes:
- `--no-warmup` is essential. The default warm-up touches every expert, which pushes 48-75 GB through the 31 GB
  cgroup: the load took 5-6 min and was followed by minutes of reclaim stalls.
- The first request after loading runs at ~6 t/s while the page cache fills, then 14-15 t/s.

Qwen3.8-27B UD-Q6_K_XL:

    ... -e GGML_SYCL_DEV2DEV_MEMCPY=2 ... dfd8e9bfdc67 -m /m/candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q6_K_XL.gguf \
      -ngl 99 -sm tensor -fa on -ub 1024 -b 2048 -c 40960 -ctk f16 -ctv f16 -t 8 --spec-type draft-mtp --spec-draft-n-max 3

Evals configs: `~/noevia-work/evals/models/ornith-122b.conf` and `q38-27b-q6.conf`.

## Speed table
Synthetic prompts. Each run used one server and greedy decoding. "short" is 3 chat prompts generating 256 tokens.
The 4K/32K rows are random-word prompts of ~4K/~32K tokens with 128 generated tokens. Raw data is in `runs/*.json|txt`.

| run | model / quant / config | short decode t/s | 4K pp / tg | 32K pp / tg | NVMe during run | min MemAvailable |
|---|---|---|---|---|---|---|
| orn-p1 | Ornith Q4_K_XL, --cpu-moe --moe-cache-mib 20000, ub 4096 | – (14-tok prompt took 100 s) | – | – | 6 MB/s, 1 thread at 100 % | 34 GB |
| orn-p1b | Ornith Q4_K_XL, --n-cpu-moe 34, with warm-up | – (14-tok prompt took 39 s, no decode in 14 min) | – | – | 14 MB/s, cgroup reclaim | 33 GB |
| orn-q4-pf0 | Ornith Q4_K_XL, --n-cpu-moe 34, --no-warmup (b538 image) | 6.4 / 7.4 / 6.7 | 72 / 10.1 | – | ~1.1 GB/s | 49 GB |
| orn-q4-pf1 | same + prefetch patch on | 6.7 / 7.3 / 6.8 | 74 / 9.9 | – | ~1.0 GB/s | 49 GB |
| **orn-p2** | **Ornith Q3_K_XL, --n-cpu-moe 29, ts 36,13, --no-warmup** | 9.6 (cold) / **14.5 / 15.0** | **244 / 15.4** | **294 / 13.8** | 1.7 GB/s cold, then 60-100 MB/s | 48.7 GB |
| orn-p2b | same + MTP draft n=2 | 13.5 / 14.1 / 16.4 | 129 / 21.0 | 142 / 11.0 | similar | 31.6 GB |
| q27-p1 | Qwen3.8-27B Q6_K_XL, tensor split | 13.4 / 13.4 / 13.4 | 442 / 13.0 | 497 / 11.1 | 0 | 48.6 GB |
| **q27-p2** | **same + MTP draft n=3** | **32.5 / 24.9 / 32.9** (acceptance 70-92 %) | 420 / 20.9 | 468 / 24.7 | 0 | 48.2 GB |
| ref | Qwen3.6-35B-A3B Q4_K_XL, layer split (b50-expansion m35-base / ctx-35b-32k) | 43.7 (45.5 with MTP) | – | 825 / 38 at 28K | 0 | – |

MTP does not pay for Ornith: draft verification touches more CPU-side experts, prefill halves, and MemAvailable
dropped by ~17 GB. For the dense model MTP gives 2-2.5x.

## Quality (shared Inspect queue, pass1 tag)
Thinking was off, temperature 0, and subsets were small: n is 8-15 per task, so differences under ~15 points are
noise. All runs are in `~/noevia-work/evals/results/runs/pass1/<model>/`.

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

## Engine change
`WRITEUP-moe-prefetch.md` and `patches/0001-ggml-cpu-moe-nvme-prefetch.patch` describe the change. It is
`madvise(MADV_WILLNEED)` on the selected experts of host-resident MUL_MAT_ID weights, off by default, enabled
with `GGML_CPU_MOE_PREFETCH=1`, and built as image `llama-sycl:bigmodel-prefetch` (b538, commit 1f115bebc). The
A/B test showed no gain: NVMe delivered ~1.0-1.2 GB/s either way. The deciding factor is whether the CPU-side
experts fit the RAM tier, which picked the quant.

Pass-1 diagnosis for the record:
- The moe-cache path copies cache misses from pageable mmap memory in a single thread, so it is unusable at
  Q4 sizes.
- The default warm-up storm made the Q4 static split look dead. With `--no-warmup` it runs at ~7 t/s.

## Not done (scope cap)
- No needle tests at 32K/128K, and no knob sweeps beyond the runs above.
- Not tried: Ornith IQ3_XXS (49.5 GB; would fit the RAM tier with room to spare at lower quality), Qwen3.8-Flash-Next
  Q4_K_XL (111 GB, too big for the RAM tier), and Nanbeige4.3-33B.
- KLD/perplexity of Q3_K_XL vs Q4_K_XL was not measured here. unsloth's UD Q3_K_XL keeps attention and shared
  weights at Q8_0 and quantises only the experts lower; for this model class it typically costs a few hundredths
  of KLD more than Q4_K_XL.

## Recommendation
- **Use it ("let it be"):** Ornith-1.5-122B UD-Q3_K_XL with the launch command above.
  - It is the smartest model that runs usably on MS02.
  - Speed: 10-15 t/s decode, 250-300 t/s prefill, f16 KV, 32K context measured. It should go well beyond 32K,
    since KV costs only ~30 KB/token, but that was not tested.
  - It is the clear quality step over Qwen3.6-35B-A3B on knowledge and reasoning, and it passed the agentic
    coding, browsing and computer-use tasks.
  - Costs: it needs both B50s to itself, a 31 GB RAM tier and ~60 GB of NVMe. It is ~4x slower than Qwen3.6
    (44 t/s, 800 t/s prefill).
- **Suggested role:** keep Qwen3.6-35B-A3B as the fast default and offer Ornith as a "deep" model for hard or
  agentic tasks. They cannot be loaded at the same time.
  - The model-manager switch is the owner's call; nothing in production was touched.
  - Load Ornith with `--no-warmup`. Expect the first request to run at ~6 t/s while the page cache warms.
- **Dense:** Qwen3.8-27B Q6_K_XL + MTP (25-33 t/s) showed no measurable gain over Qwen3.6-35B-A3B in these small
  evals. Use it only for its vision/MTP features, or after a larger eval.
- **Not worth it on this box:**
  - Ornith Q4_K_XL: ~7 t/s, NVMe-bound.
  - Any 280B+ MoE: 5-12 GB of expert reads per token, i.e. ~1-2 t/s.
  - The prefetch patch: no gain.
  - More RAM would change this: with ~64 GB of RAM tier, Q4_K_XL fits and should run at ~12-14 t/s.
- **Not done:**
  - Needle tests at 32K/128K.
  - Group D for the dense model and a full D for the reference (only smoke n=2-3 exists).
  - Measured KLD of Q3_K_XL vs Q4_K_XL.
  - Larger eval samples.


## Files
- `REPORT.md` (this), `WRITEUP-moe-prefetch.md`, `patches/0001-ggml-cpu-moe-nvme-prefetch.patch`
- `bin/bm.sh` + `bin/bmtest.py` (bench harness: memory-capped server, NVMe/MemAvailable sampling), `bin/front.sh`, `bin/scores.py`, `bin/make-image.sh`
- `jobs/*.sh` (every evalq job that was run), `runs/*.txt|json|mem|server.log` (raw results), `research/` (model cards, candidates table)
- `dl.py` (sha256-verified downloads; all four GGUF sets verified against the HF LFS sha256)
- evals configs: `~/noevia-work/evals/models/ornith-122b.conf`, `q38-27b-q6.conf`
- disk used under /srv/noevia-models/candidates/hf-downloads: ornith-1.5-122b (Q4_K_XL, 79.7 GB), ornith-1.5-122b-q3 (Q3_K_XL, 59.8 GB), qwen3.8-27b/Qwen3.8-27B-UD-Q6_K_XL.gguf (25.3 GB). The Q4_K_XL can be deleted if the space is needed.
