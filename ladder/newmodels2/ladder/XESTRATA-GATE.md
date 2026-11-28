# XeStrata / XeMaya gate on the two B50 cards

Run on MS02, 2026-11-17, 11:08Z to 14:05Z. Owner approval for this test, including both cards: 2026-11-17.
Background: `~/noevia-work/autoengine-live/research/xestrata.md` (the paper study and its gate) and `XEMAYA-XESTRATA-NOTES.md` (this folder).

## Verdict

**Keep as reference. Do not rebase our engine on it yet.**
The one reason: it matches our own Strata port but does not beat it, so a rebase buys no speed. Qwen3.6-35B on two cards: 43 tokens/s against our 46 without drafting, 64 against our 76 with. Flash-Next: 28 against our 27 to 40.

One thing it does better than anything we run today: Flash-Next on the IQ3_XXS file we have. 28 tokens/s decode against 15 on the llama.cpp path, and prompt processing 370 to 660 tokens/s against about 100 to 130, measured while sharing GPU0 with production. It comes as a prebuilt package, so there is no port to maintain. If Flash-Next speed matters before our own port is ready, XeMaya is the quickest way to get it (as a separate engine behind our server). A fair rerun on two whole cards would settle whether it also beats our port.

The gate in `xestrata.md` says: stop the adoption question if Qwen3.6-35B without MTP is under about 46 tokens/s on two cards, or answers are wrong.
Measured: 43.1 tokens/s at 1K, 41.6 at 4.5K, on two cards without MTP (job 0427aa), with GPU0 shared with production. Answers are right. So the speed half of the gate is missed by about 6% on short prompts and met at 4.5K (our port: 40.8 there). By the letter the gate says stop; in substance it is a draw.

Licence, in two lines: both projects are LGPL-3. That is fine when the engine runs as its own program behind our server; any change we make to its files must be published under the same licence.

## What was run

| Item | Value |
|---|---|
| Engine | XeMaya 0.1.0-beta.1, engine `strata xe0.2.8-1` (commit 4f0374c1, built 2026-11-12 with Intel icpx 2026.2.0, Intel GPUs only) |
| How obtained | Prebuilt Linux package from the project's GitHub release `xemaya-0.1.0-beta.1` (15.2 MB, sha256 9b48f6c2…e78b, checked against the release's SHA256SUMS). No compiler build. |
| Run-time libraries | Intel `dpcpp-cpp-rt==2026.2.0` and `onemkl-sycl-blas==2026.2.0` from PyPI (the versions the package pins), plus the package's own `requirements.txt` pins. pip 26.3 wheel from PyPI (sha256 f3b60b20…ad13). |
| Image | `ladder-xemaya:0.1.0-beta.1`, id `sha256:ad10426018cda71d097af2653ad65c6bd71f7fc5da23db9373ccf05b68e96953`, 20.4 GB. Built on top of `autoengine-llama:5f60181-master` (Ubuntu 24.04, compute runtime 26.18.38308.1, IGC 2.34.4). No apt, nothing installed on the host. Build context and Dockerfile: `tmp/xe/ctx/`. |
| Reference engine | llama.cpp SYCL `autoengine-llama:5f60181-master`, id `sha256:c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2` |
| Model files | Qwen3.6-35B-A3B UD-Q4_K_XL, our file (22.36 GB, no MTP head) and Unsloth's MTP file (22.85 GB, sha256 55983c5a…e9f1, downloaded from Hugging Face revision 5bc3e238 to `candidates/hf-downloads/ladder-qwen36-mtp/`). Qwen3.8 Flash-Next GSQ-RCO IQ3_XXS (75.8 GB, two shards, already on disk). |
| Method | The campaign's timing step: cold requests, temperature 0, thinking off, real mixed text from `timing-corpus.txt`, medians of 3 runs (2 for Flash-Next). Prompt processing and decode speed are the server's own timings; first answer is the client's clock. `xe-timing.py` is a copy of `stream-timing.py` for a server with no `/tokenize`: prompt size is set by characters, the token count is the server's. The same prompts go to both engines. |
| Isolation | Every container ran with `--network none`. The timing client runs inside the container, so no host port was opened (port 18095 was never used). |

## Stage 0: what to run

| | XeStrata upstream | XeMaya | Our vendored clone |
|---|---|---|---|
| Version | HEAD 721afe51 (2026-10-30), `xe0.2.8-1`. Latest release tag `xe0.2.2-1` (2026-10-24). | HEAD 8fa41416. Latest release `xemaya-0.1.0-beta.1` (2026-11-12), engine `xe0.2.8-1` + XeMaya changes. | 721afe51: the same commit as upstream HEAD. Not old. |
| Prebuilt Linux | deb/rpm for `xe0.2.2-1` only (835 to 942 MB, built for Ubuntu 26.04 / Fedora 44). Older than HEAD. | `tar.xz`, 15 MB, needs glibc 2.38 (Ubuntu 24.04). The run-time comes from PyPI. | none |
| Our GGUF files | `qwen4exp`, `qwen35moe`, `qwen35`, `qwen3moe`, `glm5-next`. IQ3_XXS and IQ3_S both have GPU kernels. | The same plus `deepseek41`. Its model command (`catalog.py`) lists only Qwen3.8, GLM-5.3 and DeepSeek; the engine itself still runs Qwen3.6 when given a hand-written config. | as upstream |
| Needs in a container | intel/llvm run-time (in the deb), Level Zero | Level Zero + compute runtime, Python 3.10+, the two PyPI wheels | a from-source intel/llvm compiler: not needed, not built |

Choice: **XeMaya 0.1.0-beta.1 prebuilt**. It is the newest engine code, the smallest download, built with stock icpx, and fits our Ubuntu 24.04 base image. No build was needed, so the multi-hour compiler build was never started.

Network audit (read in the source, and enforced by `--network none`):
- The engine binaries have no URL strings and link no network library.
- `serve/release_check.py` asks GitHub for the newest XeStrata release at start and every six hours. `XESTRATA_UPDATE_CHECK=0` turns it off; it is set in the image and on every run.
- `serve/mcp.py` and the model switcher call out only when configured. They were not configured.
- `setup.py`, `update.sh`, `tools/xemaya/fetch_hf.sh`, `tools/mtp_fetch.py` download models, compilers and packs. None of them was run.
- Downloads made for this test: the XeMaya release (GitHub), three sets of PyPI packages (pip, the package's pins, Intel's two run-time wheels), one model file (Hugging Face).

## Stage 1: Qwen3.6-35B-A3B UD-Q4_K_XL, GPU1 only

The model (22.4 GB) is larger than the card (16 GB). XeMaya keeps the most used experts on the card and the rest in RAM. llama.cpp uses `--fit`.

| Job | Engine and setting | Prompt tokens | First answer s | Prompt processing tok/s | Decode tok/s | Drafts kept / offered |
|---|---|---|---|---|---|---|
| 0422ac | XeMaya, our file (no MTP head) | 996 / 4,557 / 16,146 | 1.73 / 5.53 / 30.6 | 594 / 831 / 531 | 39.2 / 38.3 / 35.3 | none |
| 0422ad | llama.cpp SYCL 5f60181, `--fit`, same file, same prompts | 996 / 4,557 / 16,146 | 2.03 / 7.62 / 25.6 | 498 / 599 / 632 | 39.1 / 38.0 / 36.0 | none |
| 0422ag | XeMaya, MTP file, `--spec 0` (drafting off) | same | 1.25 / 5.29 / 30.7 | 823 / 869 / 529 | 41.7 / 41.3 / 37.1 | none |
| 0422af | XeMaya, MTP file, drafting on (engine default, up to 2 drafts) | same | 1.82 / 5.81 / 32.8 | 552 / 791 / 496 | 57.4 / 58.0 / 44.2 | 39/60, 43/74, 46/74 |

Other numbers: load to ready 39 s on the first start, 15 s after (llama.cpp 15 s). The very first request after the first start took 30.5 s (kernel compile; cached afterwards, later starts 0.6 to 1.4 s). GPU1 memory 14,863 MiB (XeMaya), 15,333 MiB (llama.cpp). Container RAM 16.7 GiB (XeMaya), 11.5 GiB (llama.cpp). XeMaya's expert cache hit rate rose from 72% to 99% over the run.

Reading: on one card XeMaya and our llama.cpp image are level without drafting (35 to 41 against 36 to 39). XeMaya's MTP drafting adds 38% to 40% at 1K and 4.5K and 19% at 16K.

Correctness:
- Five fixed prompts at temperature 0: all answers right on both engines (17*23 = 391, the eight primes, the code, the translation). Four of five are identical word for word.
- The nine long timing answers are sensible on both but differ after 3 to 36 words. Overall 4 of 14 identical (`results/xestrata/compare-q36-gpu1-xemaya-vs-llama.md`).
- XeMaya is not repeatable run to run on long prompts: two XeMaya runs without drafting agree on only 6 of 14 answers, and drafting on against off on 5 of 14. Its docs say the expert swaps make answers "differ a little from run to run". So the text comparison cannot separate "different engine" from "same engine, another run". No wrong answer was seen.
- The package's own parity tests (`glm5_parity`, `ds41_parity`, CPU device) pass, and the GPU self-test passes on GPU1 (job 0422ae). The package ships no parity test for the Qwen models and no reference files for them, so a forced-token check against llama.cpp was not possible without building tools.

Stage 1 check: passed on correctness; speed is level with what we have on one card. Went on to stage 2.

## Stage 2: both cards, sharing GPU0 with production

What the engine sees (job 0422ae): GPU0 `0000:04:00.0`, 10.0 GiB free of 15.9 with production's model loaded; GPU1 `0000:08:00.0`, 15.1 GiB free. Host to card: GPU0 26.4 GB/s, GPU1 6.9 GB/s. Model disk 3.98 GB/s. RAM read 69.5 GB/s.

Safety used for every both-card job: production checked before the start (container healthy, `/health`, one tiny request, which also loads its model so the engine sees the real free memory); `--vram-reserve-mib 2048` so the engine leaves 2 GiB of GPU0 free; a cap of 9,000 MiB for this test on GPU0, checked every 15 s; production `/health` plus a tiny request every 55 s, with an immediate stop of the test container on a failed health check or two slow or failed requests in a row; RAM floor 12 GB checked every 5 s.

### Qwen3.6-35B-A3B UD-Q4_K_XL (MTP file), both cards

| Job | Setting | Prompt tokens | First answer s | Prompt processing tok/s | Decode tok/s | Drafts kept / offered |
|---|---|---|---|---|---|---|
| 0427aa | `--layer-split auto`, `--spec 0` (the gate number) | 996 / 4,557 / 16,146 | 1.14 / 5.52 / 29.7 | 903 / 839 / 549 | **43.1 / 41.6 / 37.4** | none |
| 0427ab | `--layer-split auto`, drafting on | same | 1.21 / 5.79 / 31.6 | 869 / 792 / 515 | **63.6 / 55.9 / 45.5** | 38/62, 42/78, 49/76 |

Split chosen: blocks 0 to 14 on GPU0 (8.4 GiB room, 26.5 GB/s), blocks 15 to 39 on GPU1 (13.0 GiB room, 6.9 GB/s). The whole model sat in GPU memory (cache hit 99.8% to 100%). GPU memory held by the test: 8,193 MiB on GPU0, 13,386 MiB on GPU1. GPU0 in use with production: 14,175 of 16,303 MiB, so 2.1 GiB stayed free. Container RAM 4.2 GiB.
`XEMAYA_SLOW_LINK_GPUS=1` was needed: for this model family XeMaya leaves a card out of an automatic split when its link is under half the first card's, and GPU1 is at 26%.

Against what we have for this model on two cards:

| | Decode, no drafting | Decode with MTP | Prompt processing |
|---|---|---|---|
| XeMaya (GPU0 shared, 2 GiB reserved) | 43.1 short, 41.6 at 4.5K | 63.6 short, 55.9 at 4.5K (2 drafts) | 839 to 903 |
| Our Strata port (`strata-q36`, both cards whole; `research/measured.md` line 83) | 45.7 to 46.2 short, 40.8 at 4.4K | mean 76.4 short (68 to 86), 68.1 at 4.4K (3 drafts) | 187 to 228 short, 509 at 4.4K |
| llama.cpp SYCL, both cards whole | about 44 (`xestrata.md`) | not measured here | 964 to 1,474 depending on image (`measured.md` item 14) |

### Qwen3.8 Flash-Next GSQ-RCO IQ3_XXS, both cards

The model (75.8 GB) is larger than the GPU memory we may use (about 23 GiB) plus the RAM this test may take (28 GB cap, to keep 12 GB of the host free). So: `--mmap-experts --resident-budget-gib 12`. 12 GiB of experts are copied into RAM, the rest are read from the SSD while it runs.

| Job | Setting | Prompt tokens | First answer s | Prompt processing tok/s | Decode tok/s | Expert cache hit |
|---|---|---|---|---|---|---|
| 0429za | `--layer-split auto`, no MTP layer (`--spec 2`, the smallest this path accepts) | 3,826 / 14,303 / 26,993 | 13.4 / 31.5 / 57.3 | 289 / 456 / 472 | **12.2 / 13.6 / 14.7** | 62% first prompt, then 80% to 82% |
| 0429zb | `--layer-split auto`, MTP layer on (`--spec 4 --spec-min-p 0.5`, the settings XeStrata's installer writes) | 3,826 / 14,303 / 26,993 | 10.4 / 24.6 / 41.1 | 372 / 584 / 657 | **28.4 / 27.3 / 28.7** | 87% first prompt, then 94% to 99% |

Drafts kept with the MTP layer: 46 of 68, 40 of 67, 40 of 63 (medians). The MTP layer's files are the ones our own Strata port built on 2026-11-11 (`~/noevia-work/strata/mtp/rt`, copied to `tmp/xe/home/mtp/rt`); XeMaya read them as they are.

| | No MTP layer (0429za) | MTP layer (0429zb) |
|---|---|---|
| Load to ready | 45 s | 45 s |
| GPU memory held by the test, GPU0 / GPU1 | 8,699 / 14,992 MiB | 8,759 / 15,663 MiB |
| GPU0 left free beside production (10,176 MiB free at the start) | 1,477 MiB | 1,417 MiB |
| Container RAM (cap 28 GiB) | 23.6 GiB | 19.4 GiB |
| Lowest free host RAM | 30 GB | 27 GB |
| Read from the SSD per request | 4.6 to 10 GB | 0.4 to 2.5 GB |

How it used the cards. The planner measured both links (26.4 and 6.9 GB/s) but priced a miss the same on both ("miss cost x1.00"), so GPU1's slower link did not change its choice. It does not know GPU0 is shared; it only sees less free memory there.
- Without the MTP layer it compared a layer split (cut at block 19, 30.0 ms per decode step predicted) with keeping every layer on GPU0 and using GPU1 only as an extra expert store (28.3 ms predicted), and took the second. All layers ran on GPU0. GPU0 kept 2,160 experts (3.55 GiB), GPU1 8,784 (14.2 GiB), RAM 7,431 (12 GiB); 27 GiB of experts stayed on the SSD.
- With the MTP layer it took a real layer split: blocks 0 to 17 on GPU0 (3,990 experts, 5.55 GiB), blocks 18 to 47 on GPU1 (5,393 experts, 9.54 GiB), 12 GiB in RAM, 13 GiB left on the SSD. The cache hit rate was much higher (94% to 99% against 80%), which is a large part of the speed difference between the two runs, beside the drafts.

Against what we have for Flash-Next:

| | Decode tok/s | Prompt processing tok/s | Conditions |
|---|---|---|---|
| XeMaya, IQ3_XXS, this test, MTP layer | 28.4 at 3.8K, 27.3 at 14K, 28.7 at 27K | 372 to 657 | GPU0 shared with production, 28 GB RAM cap |
| XeMaya, IQ3_XXS, this test, no MTP layer | 12.2 at 3.8K, 14.7 at 27K | 289 to 472 | the same |
| llama.cpp SYCL 2dd4f55, IQ3_XXS (scorecard, jobs 0190, 0212) | 15.2 at 3.7K (its conf sets MTP drafting, 2 drafts); 8.5 at 194K | about 96 at 3.7K (from 72.3 s wall), 131 at 194K | both cards whole, 31 GB RAM cap |
| Our Strata port (`measured.md` section 1f) | 27 to 40 at 8K (IQ2_XS, MTP, int8 KV); 29 to 34 (IQ3_S, 3 drafts) | 643 to 714 (IQ3_S), 42 to 781 (IQ2_XS) | both cards whole, 18 to 32 GB RAM mirror, other quant files (now in the N5 archive) |

How the 27 to 40 figure was produced: `research/measured.md`, section 1f, row "IQ2_XS --layer-split 36 + MTP rt --spec 2, int8 KV, 8K, mirror 18000 MiB": 27.27 / 40.29 / 35.38 / 31.33 / 36.21 tokens/s on five prompt kinds (story, code, json, two documents), run directly with the engine on both cards with nothing else on them. It is a different quant (IQ2_XS, 68 GB) from the IQ3_XXS file measured here.

Not like for like: XeMaya had about 8.5 GiB of GPU0 and a 28 GB RAM cap. Our port's numbers had both cards whole and a larger RAM mirror, on other quant files. A fair rerun needs GPU0 free of production, which this test was not allowed to ask for.

Stage 2 check: passed on safety (it fitted in GPU0's free memory with 1.4 to 2.1 GiB left, production stayed healthy) and it produced every number asked for. On speed: Qwen3.6 is just under the gate figure; Flash-Next is level with our own port and about twice the llama.cpp path.

## Production during the test

`noevia-inference-llama-1` was never stopped, restarted or changed. It stayed healthy in every check. Its tiny request took 0.10 s before each both-card job and 0.11 to 0.15 s during the Qwen3.6 jobs, and 0.11 to 0.15 s (one sample 0.27 s) during the two Flash-Next jobs. No check failed and no stop was triggered. Logs: `results/xestrata/*/prod-watch.log`.
One limit of this watch: production loads other models on request. Had a user asked for a larger production model during a both-card job, it would have found less free GPU0 memory. The both-card jobs were kept short (2.5 to 5.5 minutes each, about 15 minutes in all) for that reason.

## What failed, and why

| Job | What happened | Cause |
|---|---|---|
| 0425aa, 0425ab | Qwen3.6 both cards: engine exit 2 after 1 s | `--vram-reserve-later-mib` is not accepted for this model family. Removed. |
| 0427ac | Flash-Next: engine crashed (SIGSEGV) 2 s after start | The Flash-Next path needs a "pack" folder (`--pack`) holding an index of the model. XeMaya's own `models` command writes a config without it, so **XeMaya's documented install path does not start Flash-Next from a clean folder**. Built the pack with the package's `tools/iq_pack.py` (1.5 GB, a few seconds, no GPU): `tmp/xe/home/packs/fn-iq3xxs`. |
| 0428ba | Flash-Next: engine refused the arguments | This path does not accept `--spec 0`; it needs a window of at least 2. Used `--spec 2`. |
All four ended before any model data was loaded. Production checks before and after each were normal.

evalq guards: evalq itself has no rule about which card a job uses. It runs jobs one at a time under the b50 lock, keeps clear of the backup window, and watches time, idle output and free RAM. The GPU1-only rule lives in the campaign's own scripts (`run-step.sh` refuses any conf that is not `DEV=1`). The 31 older both-card jobs in `evals/held` were not touched. The gate's jobs are separate files that call `xe-run.sh`, which carries its own both-card guards (above). No `queue/PAUSE` was created or removed, and no other job was killed or interrupted. Three of the gate's jobs were placed ahead of queued, not yet started, campaign jobs; one rename happened as a campaign job was starting and did not affect it.

## Stage 3: DeepSeek-V4.1-Flash Coder (written estimate only, nothing downloaded)

Source: Hugging Face `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` (public, MIT on its card; listing read 2026-11-17).

| File | Size |
|---|---|
| `IQ2_XXS/` backbone, six shards (192 experts a layer) | 72.1 GB |
| `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, the table | 110.6 GB |
| `mmproj-…-BF16.gguf` (vision, optional) | 1.0 GB |
| Download without vision | 182.7 GB |

- Disk: `/srv/noevia-models` has 236 GB free. With the 120 GB floor only 116 GB may be added, so the download does not fit today. About 67 GB must be freed or archived first (the 22.85 GB Qwen3.6 MTP file from this test can go once it is no longer wanted).
- Fit: the table is read from the SSD and never loaded, so it costs disk only. The 72 GB backbone is the same size class as Flash-Next (75.8 GB), which ran here: about 23 GiB in GPU memory beside production, 12 to 28 GB in RAM, the rest read from the SSD. So it should load. Not verified.
- Speed, a guess from other people's numbers and ours: XeMaya's own run on 64 GB of GPU memory gave 16.7 tokens/s decode (two cards) and 19.5 to 21.7 (three cards), with every needed expert on the cards. XeMaya has no drafting for DeepSeek. Here about a third of the experts would sit on the cards, as in the Flash-Next run without the MTP layer (12 to 15 tokens/s). Expect about 5 to 12 tokens/s decode and prompt processing in the tens of tokens/s (their notes say experts that do not fit are read again for every 1,024 prompt tokens). Slower than Flash-Next on this machine.
- XeMaya checked this file against llama.cpp on 16 forced tokens only, and says tool calls and thinking are not qualified for DeepSeek.

## Verified by running, and not verified

Verified by running: everything in the tables above, each with its job ID; the device probe and self-tests (0422ae); the timing client against XeMaya's own mock engine with no GPU; checksums of every download.

Not verified:
- Token-exact agreement with llama.cpp (no reference files for Qwen in the package).
- Any context above 32K, any quality suite, tool calls, vision.
- XeStrata's own deb, an intel/llvm build, AOT kernels for the B50.
- Flash-Next with GPU0 free of production, with a larger RAM budget, or with int8 KV.
- IQ3_S for Flash-Next (not downloaded: IQ3_XXS is supported).
- What happens to production if it loads a larger model while a both-card test holds GPU0 memory.

## How to rerun

See `STATUS.md`, section "XeStrata / XeMaya gate". Scripts: `xe-run.sh`, `xe-timing.py`, `xe-probe.sh`, `xe-compare.py`, confs in `xe-confs/`, engine configs in `tmp/xe/home/configs/`. Results: `results/xestrata/<conf>/` (`summary.md`, `results.json`, `sanity.json`, `engine.log`, `server.log`, `mem-samples.log`, `prod-watch.log`).
