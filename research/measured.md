# Measured, hand-tuned results on MS02 (2x Arc Pro B50 16 GB, Core Ultra 9 285HX, ~61 GB RAM, NVMe nvme0n1)
Compiled 2026-11-12 (read-only research; no GPU/docker jobs run by this task). Paths are under ~/noevia-work/ unless absolute.
Abbrevs: pp = prefill t/s, tg = decode t/s. "D128" = /dev/dri/renderD128 = GPU0 = PCIe 5.0 x8; "D129" = GPU1 = PCIe 4.0 x4.
Images: A = dfd8e9bfdc67 (ghcr.io/ggml-org/llama.cpp, SYCL, build 11804 / c7fc50941; the "base"); B = llama-sycl:459ab1cd-combo-b50
(upstream 459ab1cdd + local b50 patch branch `b50-combo`, src llama-upstream/wt-combo); C = llama-sycl:2cbe0ec4-b50 (upstream master 2cbe0ec42 + combo patches that applied,
llama-upstream/wt-up). Image decision: B (C regressed prefill 27 %) -- newmodels/NOTES.md, newmodels/IMAGE, IMAGE.new.
GGUF root on host: /srv/noevia-models (mounted read-only at /m in containers; models/ , candidates/ subdirs).

## 1. Measured configs (per model)

### 1a. gemma4-12b (gemma-4-12b-it QAT q4_0, dense, 11.91 B params, 6.48 GiB)
GGUF: models/gemma-4-12b-it-qat-q4_0/gemma-4-12b-it-qat-q4_0.gguf (6,975,879,296 B); mmproj-gemma-4-12b-it-qat-q4_0.gguf (175 MB)
| # | engine/image | flags | device | pp | tg | source |
|---|---|---|---|---|---|---|
| a | llama-bench, A | -ngl 99 (pp512/tg64, default fa) | 1 card (device 0 of a 1-device run) | 734.96 +-2.48 | 24.49 +-0.15 | b50-expansion/r3-sycl-gemma-4-12b-it-qat-q4_0.gguf.txt |
| b | llama-bench, Vulkan | -ngl 99 | 1 card | 395.56 | 15.65 | b50-expansion/r2-gemma12-vulkan.txt |
| c | llama-server, A (eval) | -ngl 99 -fa on -ub 1024 -np 1 -c 32768 --jinja --reasoning off, f16 KV | D129 (DEV=1) | median 375.3 (prompt, whole eval) | median 22.5 | evals/results/leaderboard-pass1.md; evals/models/gemma4-12b.conf |
Quality (pass1, n small): mmlu_pro 90.0, gpqa 50.0, ifeval 100, svg 100, math 100, math_tools 80, humaneval 93.3, humaneval_tools 87.5, mbpp 100; P1 mean 0.8898 (newmodels/runs/summary.json). Wall 64 min, load 61 s.
BEST hand-tuned: row (a) -- SYCL image A, single card, -ngl 99, no split flags; 24.5 tg / 735 pp. Placement: router puts it on D128 (router/router.toml), evals used D129. Combo image B / tensor flags never measured for this model.

### 1b. q35-9b (Qwen3.5-9B UD-Q4_K_XL, dense, 9.20 B, 5.70 GiB)
GGUF: models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf (6,135,034,208 B); mmproj-F16.gguf 918 MB (also BF16/F32)
| # | engine/image | flags | device | pp | tg | source |
|---|---|---|---|---|---|---|
| a | llama-server, A (eval) | -ngl 99 -fa on -ub 1024 -np 1 -c 32768 --jinja --reasoning off | D129 | median 545.8 | median 29.2 | evals/results/leaderboard-pass1.md; evals/models/q35-9b.conf |
| b | llama-server via router, A | llama.sh 0: -ngl 99 -fa on -ub 1024 -np 1 -c 32768 --jinja | D128 | - | 31.3 cold / 31.4 warm (128 tok) | router/SMOKE.md; router/router.toml |
| c | llama-bench, Vulkan | -ngl 99 | 1 card | 885.71 (pp512) | 10.40 | b50-expansion/b50-2-single-9b.txt |
| d | Vulkan, both cards layer | -ngl 99 | 2 cards | 927.37 | 14.20 | b50-expansion/b50-both-layer-9b.txt |
| e | 256K ctx needle, A | f16 KV, one card | D129 | pp 685.2 | 11.29 (at 240k) ; needle 0.7 (7/10) | b50-expansion/sweeps/ctx-9b-1gpu-f16-256k.txt |
| f | same, q8_0 KV | | D129 | 677.8 | 6.54; needle 0.7 | b50-expansion/sweeps/ctx-9b-1gpu-q8-256k.txt |
Quality: mmlu_pro 60, gpqa 37.5, ifeval 100, svg 100, math 100, math_tools 100, humaneval 86.7, humaneval_tools 87.5, mbpp 100; P1 mean 0.8574. Wall 55 min.
BEST hand-tuned: row (b)/(a): SYCL image A, one card, ~29-31 tg, ~546 pp (SYCL beats Vulkan 3x on decode). No -ub/-fa sweep exists for this model.

### 1c. q36-35b-a3b (Qwen3.6-35B-A3B UD-Q4_K_XL, MoE 34.66 B total / ~3 B active, 40 layers = 30 GatedDeltaNet + 10 full-attn, 256 experts top-8, 20.81 GiB, + MTP block blk.40)
GGUF: models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (22,360,456,160 B; used by evals/router/bench);
      candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (22,853,663,008 B; MTP-capable; used by MTP and Strata-q36 runs); models/qwen36/mmproj-BF16.gguf 903 MB
All llama-bench rows: `-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2`, both cards. Numbers = pp1024 / tg64 | pp1024@d8192 / tg64@d8192.
| # | image | split / env | result | source |
|---|---|---|---|---|
| a | A | -sm layer | 963.79 / 44.87 | 924.95 / 42.48 | llama-upstream/sweeps/base-35b-layer.md |
| b | A | -sm tensor, GGML_SYCL_DEV2DEV_MEMCPY=2 | 937.10 / **47.46** | 892.25 / 46.17 (earlier run 926.23 / 47.51 | 888.99 / 46.49) | llama-upstream/sweeps/base-35b-tensor.md; b50-expansion/sweeps/c2-35b-tensor.md |
| c | B (combo) | -sm layer | **1474.12** / 44.96 | 1364.14 / 42.43 | llama-upstream/sweeps/combo-35b-layer.md |
| d | B | -sm tensor + DEV2DEV=2 | CRASH: "Abort was called at 3310 line in file ../../neo/level_zero/core/source/cmdlist/cmdlist_hw.inl" | llama-upstream/logs/combo-35b-tensor.raw |
| e | "new" 459ab1cd-b50 (no b50-combo patches) | layer | 1053.15 / 44.79 | 1010.12 / 42.31 ; tensor crashed identically | llama-upstream/sweeps/new-35b-layer.md, logs/new-35b-tensor.raw |
| f | C 2cbe0ec4-b50 | layer | 1068.78 / 45.05 | 990.85 / 42.29 | llama-upstream/sweeps/up-2cbe0ec4-35b-layer.md |
| g | A | layer, -ctk q8_0 -ctv q8_0 | 968.47 / 44.44 | 936.72 / 39.20 | b50-expansion/sweeps/c2-35b-layer-kvq8.md |
| h | A | layer, ZES_ENABLE_SYSMAN=1 | 943.18 / 44.73 | 929.78 / 42.29 | b50-expansion/sweeps/c2-35b-layer-sysman.md |
| i | A | layer, -ub 256/512/1024/2048 x fa 0/1 sweep | fa=1 ub=1024: 967.90 / 44.29 (@8192: 925.25 / 42.12); fa=0 ub=1024: 944.13 / 44.26 (@8192: 787.05 / 36.44); ub 256 fa1: 711/44.80; ub 512 fa1: 865/44.66; ub 2048 fa1: 961/44.44 | b50-expansion/sweeps/s1-35b-fa-ub.md |
| j | A | layer -ts 6,4 | (file has no result rows) | b50-expansion/sweeps/p1-35b-layer-ts64.md |
| k | Vulkan, both | pp512/tg64 | 836.25 / 19.26 | b50-expansion/r2-35b-vulkan-both.txt |
| l | A llama-server | layer, MTP: `--spec-type draft-mtp --spec-draft-n-max 2`, -ub 1024 -c 8192 -np 1 | tg mean 45.5 (baseline 43.7 w/o MTP); draft acceptance 0.831 (1117/1344) | b50-expansion/sweeps/m35-mtp2.txt, m35-base.txt (candidates/qwen36-mtp gguf) |
| m | A llama-server (eval, DEV=01 tensor + DEV2DEV=2, ctx 32768, --reasoning off) | | eval median tg 46.4, pp 358.6 (incl. long agent prompts); load 197 s; 39 min P1 | evals/models/q36-35b-a3b.conf, leaderboard-pass1.md |
| n | **Strata q36 SYCL port, MTP 3 drafts** | see 1e | **tg mean 76.4 (68.7-85.7)**, pp 486.7 @4.4K | strata-q36/WRITEUP.md |
Long ctx (llama-server A, layer split, f16 KV; needle = 10 needles): 28K pp 824.5 tg 38.03 (10/10); 115K pp 693.6 tg 27.4 (10/10, v2; first try 0/10 scoring glitch); 240K pp 534.5 tg 19.74 (10/10); tensor split f16 240K pp 550.1 tg 26.95 (10/10); q8 KV 240K layer tg 10.99 (10/10 on v2), tensor q8 115K tg 25.38 (b50-expansion/sweeps/ctx-35b-*.txt). Combo image B layer f16 115K: pp 922.4 tg 28.84 10/10 (ctx-up-combo-35b-layer-f16-128k.txt).
Quality: mmlu_pro 60, gpqa 37.5, ifeval 93.1, svg 100, math 100, math_tools 100, humaneval 93.3, humaneval_tools 87.5, mbpp 100; P1 mean 0.8571.
BEST hand-tuned: decode -> llama.cpp image A `-sm tensor` + `-e GGML_SYCL_DEV2DEV_MEMCPY=2` (47.5 tg, 937 pp; this is what evals/router use) -- but it CRASHES on images B/C ("new" builds). Prefill -> image B layer split 1474 pp / 45.0 tg (b50-combo patches). Absolute decode record: Strata q36 MTP3 76.4 t/s (1e).

### 1d. ornith-122b-q3 (Ornith-1.5-122B UD-Q3_K_XL; qwen35moe arch, 122 B total / ~10 B active, 256 experts 8+1 shared, 48 layers of which 12 full-attention; MTP head; 59.8 GB)
GGUF: candidates/hf-downloads/ornith-1.5-122b-q3/UD-Q3_K_XL/Ornith-1.5-122B-UD-Q3_K_XL-00001-of-00003.gguf (10,942,929 B shard 1) + -00002-of-00003 (49,791,670,080 B) + -00003-of-00003 (9,958,641,536 B). Q4_K_XL (79.7 GB) dir is no longer on disk.
KV: f16, ~30 KB/token (0.96 GB at 32K). Tiering: GPU0 12.4 GB weights (layers 0-35 attn+shared, experts of layers 29-35, KV, 1.1 GB compute buf); GPU1 14.3 GB (layers 36-47 incl. experts, output head); CPU experts of layers 0-28 (~31 GB) mmapped from NVMe, page cache = RAM tier, container --memory=31g --memory-swap=31g.
Common server args: `-ngl 99 -sm layer -fa on -b 2048 -c 40960 -ctk f16 -ctv f16 -t 16 --no-warmup --jinja -np 1`, image A, `docker run --memory=31g --memory-swap=31g --device renderD128 --device renderD129`.
| run | quant / flags | short tg | 4K pp / tg | 32K pp / tg | NVMe | source |
|---|---|---|---|---|---|---|
| orn-p1 | Q4_K_XL `--cpu-moe --moe-cache-mib 20000 -ub 4096` | 14-tok prompt took 100 s, unusable | | | 6 MB/s, 1 thr 100 % | bigmodel/REPORT.md |
| orn-p1b | Q4_K_XL `--n-cpu-moe 34`, with warmup | no decode in 14 min | | | 14 MB/s | same |
| orn-q4-pf0 | Q4_K_XL `-ts 39,10 --n-cpu-moe 34 -ub 2048 --no-warmup` (image b538) | 6.4 / 7.4 / 6.7 | 72 / 10.1 | | ~1.1 GB/s | bigmodel/runs/pf-result.md |
| orn-q4-pf1 | same + GGML_CPU_MOE_PREFETCH=1 (patch) | 6.7 / 7.3 / 6.8 | 74 / 9.9 | | ~1.0 GB/s | same (no gain) |
| **orn-p2** | **Q3_K_XL `-ts 36,13 --n-cpu-moe 29 -ub 2048 -b 2048 -ctk f16 -ctv f16 -t 16 --no-warmup`** | 9.6 cold / **14.5 / 15.0** | **244 / 15.4** | **294 / 13.8** | 1.7 GB/s cold, then 60-100 MB/s | bigmodel/REPORT.md; evals/models/ornith-122b.conf |
| orn-p2b | + MTP draft n=2 | 13.5 / 14.1 / 16.4 | 129 / 21.0 | 142 / 11.0 | | same (MTP does not pay) |
In-eval average: /metrics tg 10.7 t/s (8.4-15.4 by task); leaderboard median tg 9.7, pp 20.6; P1 wall 158-217 min; load 74 s.
Quality (n small): mmlu_pro 90, gpqa 62.5, ifeval 100, svg 100 (7/8 finished), math 100, math_tools 80, humaneval 80, humaneval_tools 100, mbpp 100, bfcl 80 (20), minifix 5/5, browse 5/5, desk_a11y 5/5; P1 mean 0.9028.
BEST hand-tuned: orn-p2 (Q3_K_XL, 14.5-15.3 tg, 244-294 pp). Min MemAvailable during run 48.7 GB (production needs >=18 GB).
Peers tiered the same way (newmodels): nemotron-bolt-74b `-ts 72,16 --n-cpu-moe 52`, nemotron-super-120b IQ3_XXS `-ts 77,12 --n-cpu-moe 64` (newmodels/confs/*.conf; no speeds measured in files I read).

### 1e. Strata 76 t/s MTP config (Qwen3.6-35B-A3B on the Strata SYCL port "strata-q36")
Source: strata-q36/WRITEUP.md, strata-q36/LOG.md, strata-q36/runs/par2-k24-mtp3.{cmd,log}, par1-k24-mtp0.cmd.
- Binary: strata-q36/Strata/build-sycl-aot/strata-q36 (branch q36-sycl, commit f114c85 = boundary-norm fix; AOT bmg-g21, built in image A with icpx 2026.1.1 via strata-q36/build.sh, Unix Makefiles).
- Model: /m/candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (MTP block blk.40 inside the GGUF; 22,853,663,008 B).
- Run command (inside container of image A, via strata-q36/bench/q36q.sh -> evalq):
  `python3 /work/bench/par.py llama-ls par2-k24-mtp3 -- --model /m/candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --layer-split 24 --max-context 8192 --mtp 3`
  (par.py execs `strata-q36 --serve <args>`). Container: `--network none --device renderD128 --device renderD129 --group-add render -e STRATA_UPDATE_CHECK=0 -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu -e ZES_ENABLE_SYSMAN=1` (strata-q36/bench/q36inner.sh).
- Layout: layer split at 24 (layers 0-23 on card 0, 24-39 + head + MTP block on card 1); dense Q8_0 4.90 GiB; experts 10.88 GiB dev0 / 7.87 GiB dev1 (all resident, no CPU pool); fp32 KV; 8K ctx; no SYCL graphs, no pipeline windows; prompt experts on native grouped kernels (no MMQ/XMX).
- Results (7 prompts, 300 tokens greedy): mtp0: prefill 187-228 (short) / 508.5 @4.4K, decode 45.72-46.23 / 40.83 @4.4K. **mtp3: decode 85.74/71.39/75.49/68.72/85.54/71.29, mean 76.4; 68.12 @4.4K; prefill 185-215 / 486.7 @4.4K; draft acceptance 63-89 %**; mtp3 tokens == mtp0 tokens 300/300 (exact verification).
- Caveats: not token-exact vs llama.cpp greedy (prefix match 40-78 tokens, then near-tie wording divergences), KL check still owed; prefill ~18 % behind llama.cpp (619 @4.4K). llama.cpp reference same run: 43.4-44.1 tg, 619 pp @4.4K, 42.2 tg @4.4K (strata-q36/ref/llama-ls.json).
- Earlier runs: first forward hung (DEVICE_LOST) because the last layer on dev 0 applied the next layer's attn_norm whose weight lives on dev 1; fixed f114c85. Also a oneMKL `gemm_batch ... stride_c` illegal-value bug (fixed with per-batch gemm).

### 1f. Other Strata / big-model measurements (context for placement tuning)
Flash-Next (Qwen3.8-Flash-Next-GSQ-RCO, 125 B / 6 B active, 49 layers) on the Strata SYCL engine (strata/LOG.md; router/engines/strata/flash-next-*.json). GGUF: candidates/strata-flash-next/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-0000{1,2}-of-00002.gguf (39,225,954,592 + 28,800,138,432 B); IQ3_S/...IQ3_S-00001-of-00002.gguf (54,817,524,224 B) + shard 2 hardlink of the same file. Packs: strata/packs/{iq2_xs,iq3_s} (1.5 GB each), MTP rt: strata/mtp/rt.
Env for all: ONEAPI_DEVICE_SELECTOR=level_zero:* STRATA_VERIFY_DEVICE_PLAN=1 STRATA_VERIFY_NO_HOST=1 STRATA_STAGER_THREADS=12 SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=1 STRATA_MIRROR_MIB=<n>.
| config | decode (story/code/json/doc2000/doc4000) | prefill | notes |
|---|---|---|---|
| IQ2_XS --layer-split 35, no MTP, --spec 2, 8K | 18.8 / 20.1 / 19.3 | - | smoke2 |
| IQ2_XS --layer-split 36 + MTP rt --spec 2, int8 KV, 8K, mirror 18000 MiB | 27.27 / 40.29 / 35.38 / 31.33 / 36.21 | 42-781 | x2-mtp-s2-k36 |
| IQ3_S --layer-split 41, spec2 | 21.1 / 32.1 / 26.7 / 28.2 / 25.5 | 480 / 714 | mirror 32000 MiB, MemAvail min 18.7 GB |
| IQ3_S K41 **spec3** (best) | 32.4 / 34.3 / 28.6 / 29.8 / 29.6 | 643 / 708 | +16 % vs spec2 |
| IQ3_S K41 spec4 | 19.8 / 35.8 / 29.0 / 30.1 / 26.2 | | |
| IQ3_S K41 spec2 --pipeline-windows 0 | 18.9 / 25.2 / 21.2 / 20.4 / 20.2 | | pipeline windows worth ~+25 % |
| IQ3_S fp16 KV needle: 30K / 62K / 126K / 254K, --kv-resident 20480 | tg 20.05 / 30.23 / 28.43 / 26.31 | pp 692.9 / 804.4 / 791.8 / 748.8 | strata/runs/r2-q3-fp16-*.json |
| IQ2_XS fp16 8K / 126K | 27.2, 46.12 (code), 40.9 ... ; 126K tg 37.0 | 908.4 pp @126K | r2-x2-* |
| through router (A. smoke, short answers) | 17.7 cold / 21.6 warm | | router/SMOKE.md (acceptance only 7/72 on short answers) |
Refused configs: IQ3_S split 39/40 (card1 holds only 3833 slots = 7 layers), IQ2_XS+MTP pw2 at split 35; auto split picks K=25 and is REFUSED ("experts of later layer-split stages are neither in VRAM nor mirrored; host mirror covers first stage only", engine #1980). Stage 1 must hold ALL its experts in VRAM.
llama.cpp on Flash-Next UD-IQ1_S (62 GB): `--cpu-moe --moe-cache-mib 12000` tg 16.3, `20000` tg 17.4 (pp ~26-42 on short prompts), container --memory=50g (b50-expansion/sweeps/fn-iq1s-cache12g.txt, cache20g.txt).

### 1g. Other llama.cpp results useful as references
| model | config | pp / tg | source |
|---|---|---|---|
| Qwen3.8-27B UD-Q6_K_XL (25.3 GB, dense, 64 layers/16 full-attn, MTP) | image A `-ngl 99 -sm tensor -fa on -ub 1024 -b 2048 -c 40960 -ctk f16 -ctv f16 -t 8 --spec-type draft-mtp --spec-draft-n-max 3`, env GGML_SYCL_DEV2DEV_MEMCPY=2 | short tg 32.5 / 24.9 / 32.9 (acc 70-92 %), 4K pp 420 / tg 20.9, 32K pp 468 / tg 24.7; without MTP tg 13.4 | bigmodel/REPORT.md; evals/models/q38-27b-q6.conf (GGUF candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q6_K_XL.gguf 25,299,061,664 B) |
| Qwen3.8-27B UD-Q4_K_XL (16.34 GiB, 17,559,178,144 B) | A, tensor + DEV2DEV=2 | pp1024 557.60 / tg64 15.34 (d8192 511.66 / 14.46); layer: 427.64 / 9.75; 1 GPU: file empty | llama-upstream/sweeps/base-27b-tensor.md, b50-expansion/sweeps/d1-27b-*.md |
| Gemma4-26B-A4B QAT q4_0 (13.43 GiB MoE, 25.23 B) | A layer | pp1024 1112.23 / tg64 33.18 (d8192 1063 / 29.97); eval median tg 31.1 | b50-expansion/sweeps/c2-26b-layer.md; models/gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf |
| Qwen3.5-4B Q8_0 | Vulkan 1 card | pp512 1271.99 / tg64 12.54 | b50-expansion/b50-1-single.txt |
| Nemotron-3.5-Lightning-30B UD-Q4_K_XL | image B, layer -ts 55,45 | 4K pp 1046.2 / tg 39.58 | newmodels/runs/summary.json |
Ctx: Qwen3.8-27B 240K needle: f16 KV and q8 KV on layer split FAILED (connection closed after 1157 s / 2838 s); `--no-kv-offload` (KV in RAM) 10/10 but pp 184.6, tg 0.41 (b50-expansion/sweeps/ctx-27b-*.txt).
ctx500k (524288 ctx plan, ctx500k/REPORT.md): KV math only; the 3 queued runs have no results table filled (results/ only mock.json). KV B/token f16: flint 28,672 (14 full layers), Qwen3.8-27B 65,536, Qwen3.6-35B 20,480, Gemma4-26B 20,480. Plan: flint f16 KV + --fit experts to RAM; fallback q36 yarn x2.

## 2. Lessons / rules learned
1. `--no-warmup` is essential for tiered/mmapped MoE: default warm-up touches every expert and pushes 48-75 GB through a 31 GB cgroup (5-6 min load + reclaim stalls). Q4_K_XL went from <0.5 t/s to ~7 t/s with it alone. First request after load still ~6 t/s while page cache fills. -- bigmodel/REPORT.md, runs/pf-result.md; evals/bin/run-model.sh probe comment ("ornith 5.9 t/s cold vs 15.3 warm").
2. mmap + container cap = RAM tier: `--memory=31g --memory-swap=31g`; page cache of the mmapped GGUF is the RAM tier; swap unused. CPU-side experts must FIT that tier: Q3_K_XL's ~31 GB fits (14-15 t/s), Q4_K_XL's ~48 GB does not (7 t/s, ~1 GB/s NVMe churn). More RAM (~64 GB tier) would predict 12-14 t/s for Q4. -- bigmodel/REPORT.md.
3. NVMe expert streaming: ~1.0-1.2 GB/s regardless of MADV_WILLNEED prefetch (patch bigmodel/patches/0001..., GGML_CPU_MOE_PREFETCH=1) = no gain; limit is random-read rate of the DRAM-less drive while cgroup is at its cap. 280B+ MoEs need 5-12 GB expert reads/token -> ~1-2 t/s. -- bigmodel/WRITEUP-moe-prefetch.md.
4. `--cpu-moe --moe-cache-mib N` copies misses single-threaded from pageable mmap -> unusable at Q4 sizes (orn-p1: 14-token prompt = 100 s). Use static `--n-cpu-moe N` + `-ts`. -- bigmodel/REPORT.md.
5. MTP: helps dense (Qwen3.8-27B 2-2.5x: 13 -> 25-33 t/s), negligible for q36-35B in llama.cpp (+4 %, 43.7 -> 45.5, acceptance 83 %), HURTS tiered Ornith (verification touches more CPU experts, prefill halves, MemAvailable -17 GB). In Strata q36 MTP=3 gives 1.67x (45.7 -> 76.4). -- bigmodel/REPORT.md; b50-expansion m35-*.txt; strata-q36/WRITEUP.md.
6. Tensor split (`-sm tensor`, needs `-e GGML_SYCL_DEV2DEV_MEMCPY=2`): fastest decode on image A (+6 % tg vs layer for the 35B: 47.5 vs 44.9; 27B 15.3 vs 9.75 = +57 %), but ABORTS on images B and C (cmdlist_hw.inl:3310, level_zero) -> use layer split there (newmodels/confs/nm-q36-layer.conf comment "tensor split crashed on 459ab1cd images"). `llama_params_fit is not implemented for SPLIT_MODE_TENSOR` is only a warning (run-model.sh ignores it). -- llama-upstream/logs/*-tensor.raw; evals/CHANGELOG.md.
7. Layer split ("-sm layer") runs the two cards serially; per-token decode is bounded by total bytes / ~180 GB/s (assumed 80 % of B50's 224 GB/s). A 6,4 or 36,13 `-ts` favours card 0. -- strata/writeups/adapt-strata-to-other-moe.md (estimate only).
8. "failed to fit params to free device memory ... n_gpu_layers already set by user" appears on EVERY `-ngl 99` run including good ones -- not a spill marker (llama.cpp --fit is skipped). Real spill guard = decode probe < 4 t/s (evals/bin/run-model.sh) or prefill < 30 t/s over 5 min (ctx500k/run.sh). Omit -ngl for --fit auto-placement. -- ctx500k/REPORT.md, evals/CHANGELOG.md. run-model.sh still aborts on other `failed to fit|out of memory|failed to load model`.
9. PCIe placement: D128 (GPU0, 04:00.0) is PCIe 5.0 x8 (26.6 GB/s H2D measured), D129 (GPU1, 08:00.0) is PCIe 4.0 x4 (6.8-6.9 GB/s measured). Anything that reads host RAM per token (RAM mirror, KV offload, CPU experts) must sit on D128; one-card models belong on D128 (router default), whereas evals/models/{q35-9b,gemma4-12b}.conf use D129. Strata level_zero:0 = D128. Root ports 00:06.0 / 00:06.1; card-internal switch ports read 2.5 GT/s x1 (virtual, ignore). -- strata/LOG.md, router/engines/llama.sh header.
10. Layer split sizing for tiered models is set by the SLOW card's capacity: Ornith `-ts 36,13` puts experts of layers 29-47 on GPU, 12.4 GB vs 14.3 GB weights; Strata stage 1 (D129) must hold all its experts, so split is fixed by card1 slots (IQ2_XS K=36, IQ3_S K=41).
11. KV: owner rule = offload KV to RAM/other GPU before quantising. f16 KV used everywhere. q8 KV costs decode (35B 128K: tg 27.4 -> 18.05; 256K 19.74 -> 10.99; 9B 11.29 -> 6.54) and a prefill of 4K prompts via q8 gave 968 vs 1053 pp. KV in RAM (`--no-kv-offload`) = 0.41 t/s at 240K (27B). Hybrid (GDN) models have tiny KV: 10-16 full-attn layers only. SWA models (flint) keep only window+ubatch cells for SWA layers (`--swa-full` off). -- b50-expansion/sweeps, ctx500k/REPORT.md.
12. Flash attention: `-fa 1` matters at depth: 35B @d8192 pp 925 (fa1) vs 787 (fa0), tg 42.1 vs 36.4; at 0 depth ~equal. ubatch: -ub 1024 best for pp (968 @fa1; 256 -> 711, 512 -> 865, 2048 -> 961). Ornith uses `-ub 2048 -b 2048`; Qwen3.8-27B `-ub 1024 -b 2048`. -- b50-expansion/sweeps/s1-35b-fa-ub.md.
13. `-t` : Ornith `-t 16`, Qwen3.8-27B `-t 8` (CPU thread count for host-side work).
14. Prefill is image-dependent: combo image B (b50 patches: includes `b50: enable xve_engines_per_core for bmg_g21`, SYCL FA oneDNN/DPAS/MKL-FA defaults on) gives 1474 pp vs 964 on image A (+53 %) for the 35B at same tg; plain upstream (C) only 1069. Env knobs printed by image B: GGML_SYCL_DNNL yes, GGML_SYCL_F16 yes, GGML_SYCL_SUPPORT_XMX yes, GGML_SYCL_GRAPH yes (graph disabled by default: GGML_SYCL_ENABLE_GRAPH: 0), GGML_SYCL_FA_ONEDNN 1, GGML_SYCL_ENABLE_MKL_FA 1, GGML_SYCL_FA_DPAS 1, GGML_SYCL_ENABLE_FLASH_ATTN 1, GGML_SYCL_DEV2DEV_MEMCPY 0 (set 2 for tensor split), GGML_SYCL_SPARSE_FA 0, GGML_SYCL_FA_ONEDNN_MAX_KV 0 (llama-upstream/logs/ab-combo.out). Build: `cmake -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF` (llama-upstream/build.sh).
15. ZES_ENABLE_SYSMAN=1 makes no difference to speed (35B layer: 943 pp / 44.7 tg vs 964 / 44.9). SYCL beats Vulkan on these cards: 9B tg 29-31 vs 10-14, 35B tg 45 vs 19, gemma-12B tg 24.5 vs 15.7.
16. Strata/SYCL engine: the ocloc version matters (26.18.38308.1 OK, 26.22.38646 known bad); no ninja, use Unix Makefiles; SYCL has no CUDA graphs here (~600 launches/token eager), MMQ stubbed -> prefill weaker than llama.cpp; Strata q36 needs both cards, layer split 24, 8K; cross-device weights read by a kernel give DEVICE_LOST (hang) -- strata-q36/LOG.md.
17. Hang hygiene: `timeout` on `docker run` does not stop the container (docker client ignores SIGTERM) -> use `docker rm -f` in a trap + idle watchdog; every run through evalq (holds b50.lock); never run in backup window (evalq BW 09:00-09:30Z now). -- strata-q36/LOG.md; evals/README.md.
18. Quality is the gate (owner 2026-11-12): faster model preferred only if scores within noise (differences <15 points on n=8-15 are noise); <8 t/s = "too slow for daily use"; report t/s next to every pick. -- newmodels/NOTES.md, evals/PROGRESS.md.
19. Image fix chain: speed4k.sh exit 5/6 (load fail) -> retry once with the alternate image (newmodels/scripts/nmjob.sh). Gemma4-26B-A4B dropped from rankings by owner.

## 3. Quality smoke test and evalq
Gate script: `~/noevia-work/evals/bin/gate-smoke.sh [MODEL]` (default q36-35b-a3b). It does NOT run a model; it validates an earlier smoke run's logs in `results/runs/smoke/MODEL/`: `server-status.json` must contain `"status":"ok"`; every task dir must have a latest Inspect `.eval` log with status `success`; at least 8 task dirs; at least one task with non-zero first metric. On pass it touches `done/.smoke-ok` (so subsequent calls exit 0); on fail it touches `queue/PAUSE`. Full pass jobs are `bin/gate-smoke.sh && bin/run-model.sh MODEL P1 pass1`.
The smoke run itself: `SIZE=smoke bin/run-model.sh MODEL SELECT` (`evalq model MODEL P1 --smoke`) = same tasks with every `--limit N` replaced by SMOKE_LIMIT (default 3) => 3 samples per task (so "10-item" is not accurate: it is ~3 items x 11 tasks; dsmoke for group D uses SMOKE_LIMIT=2). Example: evals/done/0001-q36-35b-a3b-A+B+C-smoke.job; evals/results/leaderboard-smoke.md (q36: 11 tasks, mmlu_pro 66.7, gpqa 100, ifeval 70.8, svg 100, math 66.7, math_tools 66.7, humaneval 100, humaneval_tools 100, mbpp 100, bfcl 100, minifix 100; decode median 46.5).
Suite (evals/suite.conf; Inspect 0.3.289 + inspect_evals; temp 0, seed 42, `--sample-shuffle 42`, one slot `-np 1`, `--max-connections 1`, `--reasoning off`, request timeout 2400 s, max-retries 1):
- P1: mmlu_pro (limit 10, max-tokens 2048), gpqa_diamond (8, 3072), ifeval (12, 2048), svg_art (8; custom), math500 (10; custom, sympy exact match), math500_tools (10, time-limit 600), humaneval (15, docker sandbox), humaneval_tools (8), mbpp (10, sandbox).
- D (agentic): bfcl (20; simple_python, multiple, parallel, parallel_multiple, irrelevance, multi_turn_base), minifix (5 synthetic bug-fix repos, hidden tests), browse (5, synthetic website), desk_a11y (5, simulated desktop via accessibility tree). V: desk_vision (5, needs MMPROJ and USE_MMPROJ=1). Pass criteria per task = Inspect accuracy; report via `.venv/bin/python bin/report.py [tag]` -> results/leaderboard*.md/json.
Launch via evalq (bin/evalq; FIFO; holds `flock ~/noevia-work/b50.lock`; systemd user unit `evalq`):
- `bin/evalq model MODEL SELECT [--timeout S --est MIN --idle S --smoke]` -> enqueues `bin/run-model.sh MODEL SELECT`. e.g. `bin/evalq model q36-35b-a3b P1 --timeout 7200 --est 60`; `... D --timeout 5400 --est 60`; `bin/evalq model q35-9b math,math_tools --smoke`.
- `bin/evalq add NAME [--timeout S --est MIN --idle S --containers a,b --nolock] -- 'CMD'`, e.g. `bin/evalq add mylabel --timeout 3600 --est 40 --containers b50-srv-mylabel -- 'cd ~/x && ./bench.sh'`; commands must NOT take the lock themselves.
- Other: `evalq status|ls|pause|resume|kill|cleanup`; third arg to run-model.sh = result tag (default pass1; smoke -> smoke); env: IMG (default dfd8e9bfdc67), PORT 18095, SIZE=smoke, SMOKE_LIMIT, USE_MMPROJ=1, REASONING_OVERRIDE=on, EXTRA_INSPECT, EXTRA_SERVER, REQ_TIMEOUT, TASK_TIMEOUT.
- Job file `queue/NNNN-name.job` (bash). Header line: `# evalq: timeout=3000 est=14 idle=900 lock=yes containers=eval-srv-MODEL`, then body e.g. `cd /home/sebastian/noevia-work/evals` / `bin/gate-smoke.sh && bin/run-model.sh q35-9b P1 pass1` (see evals/done/0003-p1-q35-9b.job). Jobs move queue/ -> running/ -> done/|failed/; logs in logs/NNNN-name.log.
- Directives/rules: timeout (TERM, KILL +60 s), idle watchdog (no log or results/runs output for `idle` s), MemAvailable < 8 GiB for 1 min -> kill, backup window (default 0800-0830Z, unit sets 0900-0930Z; jobs not started if [start,start+est+5 min] overlaps; running jobs killed at BW_KILL and requeued), container cleanup verified before releasing lock (`containers=` list + eval-* + sandboxes labelled eval.owner=evalq; refuses noevia-*/*inference*).
- Model conf `evals/models/NAME.conf` keys: GGUF (relative to /srv/noevia-models), DEV (0=D128, 1=D129, 01=both), SPLIT (layer|tensor), DENV (docker args), CTX, REASONING, EXTRA (llama-server args), VISION/MMPROJ. run-model.sh server cmd: `docker run -d --name eval-srv-MODEL $DENV $DA --group-add render -p 127.0.0.1:18095:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG -m /m/$GGUF --alias MODEL -ngl 99 [-sm $SPLIT] -fa on -ub 1024 -np 1 -c $CTX --jinja --reasoning off --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA`. It refuses if MemAvailable < 12 GB or another eval-srv runs, aborts on load errors, probes `17*23` twice (second warm answer judged; decode < 4 t/s -> status too_slow, rc 8), records /metrics before/after each task.
- Quick speed-only test used by newmodels: newmodels/scripts/speed4k.sh MODEL (smoke chat + short decode + two ~4K prefills; warm 4K decode/prefill from /metrics of the 2nd request; output newmodels/runs/MODEL/speed.json).
Existing eval jobs for engine experiments exist in queue/ (0100-inferssd-q36.job, 0101-llamacpp-q36.job) as a template for non-eval command jobs.

## 4. InferSSD status
- Source ~/noevia-work/inferssd/src @ 03b8d20ac8b5; notes inferssd/NOTES.md; image inferssd-sycl:03b8d20a-b50 built (build-b50, GGML_SYCL libs present; inferssd/build1.log "exit 0"). Image exists locally.
- Reader (ggml-ssd, io_uring) is backend-agnostic; routed experts always run on the CPU sink; GPU does dense/attention only; CUDA-only VRAM expert tier; "graph lane" documented for Vulkan/Metal shared-memory GPUs only. SYCL not mentioned in README/launcher; docs/configuration.md says another GPU backend runs dense layers while the CPU sink computes every expert (vram.budget must be 0). Decode stays on CPU for non-CUDA => expected CPU/NVMe-bound, no measured number.
- MEASURED t/s: NONE. inferssd/runs/ is empty. Bench script inferssd/scripts/bench.sh (`inferssd-server -ngl 99 -sm layer -fa on -c 8192 -t 16 -ub 1024 -b 1024 --no-warmup --fit off --defer-experts --no-repack --cache-ram 0 --ssd-expert-source /m/<gguf>` vs llama-server `--n-cpu-moe 99`, both `--memory=31g`) is queued as evalq jobs 0100-inferssd-q36 (inferssd) and 0101-llamacpp-q36 on Qwen3.6-35B-A3B (queue/, enqueued 2026-11-11T23:00Z), not yet run at time of reading. So "works on SYCL" is unproven; 0100 will tell.

## 5. Hardware measurements
- PCIe H2D (Strata probe): GPU0/D128 26.6 GB/s (PCIe 5.0 x8); GPU1/D129 6.8-6.9 GB/s (PCIe 4.0 x4) -- strata/LOG.md.
- GPU: Arc Pro B50 x2, 17095 MiB reported (15.92 GiB usable per card after runtime), 128 compute units, driver 1.15.38308+1, level_zero. Vendor HBM bandwidth 224 GB/s (assumed; effective GEMV ~180 GB/s is an ASSUMPTION in strata/writeups/adapt-strata-to-other-moe.md, not measured). The B50 PCI link inside card is a virtual 2.5 GT/s x1 switch (ignore).
- NVMe (nvme0n1, DRAM-less P310 per bigmodel notes; /srv/noevia-models 916 G, 757 G used, 160 G free): expert-page streaming 1.7 GB/s while warming Ornith Q3, 60-100 MB/s once warm, ~1.0-1.2 GB/s (0.68-1.22 observed) sustained for Q4 churn with MADV_WILLNEED or not. No pure sequential fio number found. HF downloads ran 40-55 MB/s (network).
- CPU: Core Ultra 9 285HX, AVX2 only (no AVX-512), dual-channel DDR5; CPU expert-GEMV bandwidth NOT measured (M1 in adapt-strata-to-other-moe.md proposes 45-55 GB/s assumption). RAM ~61.47 GiB total (newmodels mem.txt); MemAvailable ~48-53 GB idle with inference services up; production needs >=18 GB.
- No memory-bandwidth tool output (STREAM/mlc) found in the dirs read.

## 6. Where the GGUFs live (host paths; /srv/noevia-models is nvme0n1p1; ls -la only)
| model | path | bytes |
|---|---|---|
| gemma4-12b | /srv/noevia-models/models/gemma-4-12b-it-qat-q4_0/gemma-4-12b-it-qat-q4_0.gguf (+ mmproj-gemma-4-12b-it-qat-q4_0.gguf 175,115,616) | 6,975,879,296 |
| q35-9b | /srv/noevia-models/models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf (+ mmproj-{BF16,F16,F32}.gguf) | 6,135,034,208 |
| q36-35b-a3b (eval/router copy) | /srv/noevia-models/models/qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (+ mmproj-BF16.gguf 902,822,624) | 22,360,456,160 |
| q36-35b-a3b (MTP copy, Strata-q36 + MTP llama runs) | /srv/noevia-models/candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf | 22,853,663,008 |
| ornith-122b-q3 | /srv/noevia-models/candidates/hf-downloads/ornith-1.5-122b-q3/UD-Q3_K_XL/Ornith-1.5-122B-UD-Q3_K_XL-0000{1,2,3}-of-00003.gguf | 10,942,929 + 49,791,670,080 + 9,958,641,536 = ~59.76 GB |
| Qwen3.8-27B (ref) | /srv/noevia-models/candidates/hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-{Q4_K_XL (17,559,178,144), Q6_K_XL (25,299,061,664)}.gguf ; MTP/ subdir | |
| Flash-Next Strata | /srv/noevia-models/candidates/strata-flash-next/{IQ2_XS,IQ3_S}/ (see 1f) ; also candidates/hf-downloads/qwen3.8-flash-next/UD-IQ1_S | |
Other dirs under candidates/hf-downloads: axion-35b flint granite42-30b heretic-9b mellum21-12b muse-glimmer-30b nanbeige43-33b nemotron-{bolt-74b,bolt-e4b,dory-4b,super-120b} qwen-agentworld-35b. models/ also has gemma4-26b-qat, gemma-4-E4B-it-qat-UD-Q4_K_XL, Qwen3.5-4B-UD-Q8_K_XL.
Router engine scripts: router/engines/llama.sh (`DEV GGUF CTX PORT [ENV..] -- [extra args]`; image ${IMG:-dfd8e9bfdc67}; `-ngl 99 [-sm ${SPLIT:-layer}] -fa on -ub 1024 -np 1 -c CTX --jinja --metrics --no-webui`; container nrouter-llama; ports 18190); Strata via router/engines/strata/flash-next-iq{2xs,3s}.json -> strata-sycl.sh (image strata-sycl-dev default, container nrouter-strata, port 18191, `--spec 3 --layer-split 36|41 --kv fp16 --kv-resident 20480 --max-context 32768 --vram-reserve-mib 1024`). router/router.toml entries: qwen3.5-9b (D128), gemma-4-12b (D128), qwen3.8-27b (tensor, Q4_K_XL), qwen3.6-35b-a3b (tensor+DEV2DEV, image A), gemma-4-26b-a4b (layer), flash-next iq2xs/iq3s, q36 strata placeholder (disabled). No Ornith entry in the router.
Caveat: router's llama.sh default image is A; tensor split entries must not be pointed at images B/C (crash).
Note: while compiling this I ran `docker images` once (read-only listing) to confirm image tags; no containers were started.
