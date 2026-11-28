# Strata SYCL bring-up on MS02 (2x Arc Pro B50) - log

Start: 2026-11-11 01:52Z. Strata commit dbb2d16. Agent: Claude.

## Safety review (before build)
- Engine sources (sycl/src, src/core, src/program): no socket/curl/getaddrinfo/system()/exec; "bind" hits are MtpDrafter::bind. No network in engine.
- Build: cmake/strata_ggml.cmake uses vendored third_party/strata-ggml (no FetchContent/ExternalProject/file(DOWNLOAD)). Only the parity-test Catch2 mention (not built: target `strata` only).
- sycl/serve/server_intel.py: one urlopen, the optional model_switcher URL from config (not configured). Not used: engine run directly by CLI (stdin/stdout), no listener.
- Not run: setup.sh, START-HERE, update.sh, strata update/launch, sycl/setup_intel.py, docker build of sycl/tools/Dockerfile (community base image).
- gguf-py: sparse git checkout of only /gguf-py of ggml-org/llama.cpp at the commit setup.py pins (3cf03257, 2026-09-20) into ext/llama.cpp; 23 .py files grepped: no urllib/requests/socket/subprocess/exec/eval use (only URL strings in metadata parsing/tests).
- venv: ~/noevia-work/strata/venv (python 3.14) with requirements.txt pins numpy 2.5.3, regex, pyyaml, tqdm, jinja2, truststore, certifi, requests (PyPI).

## Toolchain (image dfd8e9bfdc67, llama.cpp SYCL)
icpx 2026.1.1 (20260724), cmake 3.28.3, gcc, git, ocloc 26.18.38308.1 (not the known-bad 26.22.38646) -> AOT bmg-g21 possible. **No ninja** -> build with "Unix Makefiles" (build-aot.sh), no install. No numpy in image.

## Build
`docker run -d --name strata-build -u $(id -u):$(id -g) -e HOME=/tmp --entrypoint bash -v ~/noevia-work/strata:/work --cpus 12 dfd8e9bfdc67 -c "nice -n 10 /work/build-aot.sh"`
build-aot.sh: cmake -S sycl -B build-sycl-aot -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DSTRATA_SYCL_AOT=bmg-g21 -DSTRATA_SYCL_I8_ESIMD=AUTO -DSTRATA_SYCL_IQ_DECODE_FAST=ON; cmake --build -j12 --target strata

## Downloads
dl/dl_ista.py: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF @ ed59f920 (setup.py pin), IQ2_XS shard1+2, IQ3_S shard1 (shard 2 identical sha for all quants) -> /srv/noevia-models/candidates/strata-flash-next/. API lfs sha256 == setup.py ISTA_FILES sha256 (checked per file). ~40 MB/s.

Build result (02:00Z): `BUILD EXIT 0`, `errors: 0`, Strata/build-sycl-aot/strata (101 MB, AOT bmg-g21). Many register-spill notes for ESIMD attention kernels (informational).
Downloads verified (sha256 == HF lfs oid == setup.py): IQ2_XS shard1 (41 MB/s), shard2 (42 MB/s), IQ3_S shard1 (55 MB/s). IQ3_S shard2 = hard link of the identical IQ2_XS shard2 (same sha). Total on disk 122.8 GB.
Packs: `STRATA_GGUF_PY=ext/llama.cpp/gguf-py venv/bin/python Strata/tools/iq_pack.py --gguf <shard1> --out packs/<q>` (1.5 GB each, dense + tokenizer).
MTP draft layer: `tools/mtp_fetch.py fetch --out mtp` (HTTP range reads of 31 mtp.* tensors from Qwen/Qwen3.8-Flash-Next @ pinned de4b8e4d, 5.2 GB, sha256 verify rc=0), `mtp_pack.py --experts q2_0`, `mtp_rt.py --out mtp/rt`, data/draft_vocab.bin copied into mtp/rt (setup does the same).

## Hardware facts found
- card0 (04:00.0): PCIe probe 26.6 GB/s H2D (upstream PCIe 5.0 x8). card1 (08:00.0): 6.8-6.9 GB/s (upstream 4.0 x4). => the stage that reads the RAM mirror must be card0.
- 15.92 GiB per card, ~12.5-12.9 GiB free after weights/KV at 8K.

## Runs (all via bench/run.sh -> flock b50.lock -> bench/inner.sh -> bench/drive.py; engine in `--serve` mode over stdin, container `strata-run`, `--network none`)
Base env: ONEAPI_DEVICE_SELECTOR=level_zero:* STRATA_VERIFY_DEVICE_PLAN=1 STRATA_VERIFY_NO_HOST=1 STRATA_STAGER_THREADS=12 SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=1 STRATA_UPDATE_CHECK=0 STRATA_MIRROR_MIB=<n>

### smoke1 (02:36Z) IQ2_XS, --layer-split auto, 8K: REFUSED
auto picked K=25; "REFUSED: 4643 experts of the later layer-split stages are neither in VRAM nor mirrored (the host mirror covers the first stage only)" (#1980 in source, generate.cpp:5432). Engine limitation: only stage 0 has a host mirror.
### smoke2 (02:45Z) IQ2_XS, --layer-split 35 (card1 = layers 35-47 fully resident, 6656 slots), no MTP, --spec 2, 8K, 64 tokens: OK
ready 27.6 s. card0 7700 slots in VRAM + 10220 mirrored (13.58 GiB pinned); card1 6656/6656. Decode 18.8 / 20.1 / 19.3 tok/s (story/code/json, no drafts: suffix drafter only). Output coherent (decoded text checked).
### x2-mtp-s2 (02:50Z) IQ2_XS + MTP, --layer-split 35: REFUSED
--pipeline-windows 2 (auto on 2x B-series with MTP) keeps 328 MiB more on card0 and card1 lost room: card1 6397 slots < 6656 -> 259 experts neither in VRAM nor mirrored.
### x2-mtp-s2-k36 (02:59Z) IQ2_XS + MTP rt, --spec 2, --layer-split 36, 8K ctx, int8 KV, reserve 1024, 256 greedy tokens, 2 rounds: OK
Engine args: --pack /work/packs/iq2_xs --native <IQ2_XS shard1> --ple-gguf <shard2> --expert-profile data/expert-profile-sycl.bin --expert-cache auto --stream-experts --prefill auto --spec 2 --mtp /work/mtp/rt --max-context 8192 --kv int8 --vram-reserve-mib 1024 --layer-split 36 ; STRATA_MIRROR_MIB=18000
ready 26.4 s. card0 7458 slots in VRAM, 10462+ mirrored (pinned ~14 GiB); card1 all of layers 36-47 resident. Pipeline windows 2 on. MemAvailable min 35.0 GB during run.
| prompt | prompt toks | prefill tok/s (r1/r2) | decode tok/s (r1/r2) | drafts acc/off | VRAM hits/lookups |
|---|---|---|---|---|---|
| story | 31 | 42/63 | 27.27/27.13 | 93/162 | 73% |
| code | 35 | 66/67 | 40.29/39.99 | 116/139 | 79% |
| json | 38 | 67/65 | 35.38/35.50 | 113/147 | 70% |
| doc2000 | 2460 | 663/734 | 31.33/35.17 | 115/155 | 70% |
| doc4000 | 4316 | 781/776 | 36.21/35.79 | 118/137 | 64% |
Round 1 and 2 token streams identical (greedy).

## Qwen3.6-35B-A3B (coordinator addition, 03:05Z): NOT RUNNABLE on the SYCL engine
docs/QWEN36.md (lines 7-9, 140): Qwen3.6 runs on Strata's CUDA/HIP-only path src/qwen35 (q36_engine.cu, q36_main.cpp); "The Intel Arc and Mac engines do not run it". Checked: grep -c qwen35 sycl/CMakeLists.txt = 0; sycl/src has no qwen35 port; SYCL build compiles geometry flash_next only. No run attempted (needs a dpct port of src/qwen35). llama.cpp stays the server for Qwen3.6 on the B50s.

## PCIe / device mapping (03:20Z)
Root ports: 00:06.0 (-> GPU0 04:00.0 renderD128) PCIe 5.0 x8; 00:06.1 (-> GPU1 08:00.0 renderD129) PCIe 4.0 x4 (coordinator measurement, re-read via sysfs). The card-internal switch ports read 2.5 GT/s x1 (virtual, ignore).
Engine mapping: level_zero:0 = "CUDA0" measured 26.6 GB/s H2D under the engine's probe, level_zero:1 = "CUDA1" 6.8-6.9 GB/s, in every run (probe runs at load) -> CUDA0 = GPU0/renderD128 (fast), CUDA1 = GPU1 (slow).
Consequence applied: stage 0 (CUDA0) holds most layers and is the only stage with a RAM mirror; IQ2_XS split 36 (75/25 layers), IQ3_S split 41 (85/15). Stage 1 must hold ALL its layers' experts in VRAM (engine #1980), so the split is fixed by card1's slot count, not by speed.

### IQ3_S sweep (chain1 03:14Z, chain2 03:54-04:02Z), 8K ctx, int8 KV, reserve 1024, MTP rt, 256 greedy tokens, 1 round each
--layer-split 39 and 40: REFUSED (card1 only 3833 IQ3_S slots = 7 layers). Working: 41 (card1 layers 41-47, 3584/3584 resident) and 42.
K=41: card0 ~5000 slots + 15992 experts mirrored (29.87 GiB pinned, STRATA_MIRROR_MIB=32000); ready 31-33 s; MemAvailable min 18.7 GB.
Decode tok/s (story / code / json / doc2460 / doc4316) and prefill tok/s (doc2460 / doc4316):
| config | decode | prefill |
|---|---|---|
| K41 spec2 pw2(default) | 21.1 / 32.1 / 26.7 / 28.2 / 25.5 | 480 / 714 |
| K42 spec2 | 21.6 / 31.4 / 25.9 / 27.9 / 25.6 | 629 / 695 |
| K41 spec3 | 32.4 / 34.3 / 28.6 / 29.8 / 29.6 | 643 / 708 |
| K41 spec4 | 19.8 / 35.8 / 29.0 / 30.1 / 26.2 | 646 / 710 |
| K41 spec2 --pipeline-windows 0 | 18.9 / 25.2 / 21.2 / 20.4 / 20.2 | 636 / 704 |
spec3 = best (+16% mean decode vs spec2); pipeline windows worth ~+25%. Speculation is verified greedy, output tokens are the model's own (no quality change).

### 04:36Z stop (3-hour mark)
chain3 (IQ3_S and IQ2_XS at spec3, 2 rounds, plus a 7.5K-token prompt) never got the GPU lock: other benchmark jobs held the queue from 04:02Z. I cancelled it while it was still waiting, so it did no GPU work. No strata-* containers are left. Not measured: the 7.5K prompt, contexts above 8K, IQ2_XS at spec3.

## Round 2 (04:37Z-)
- KV options in this engine (generate.cpp:2455): --kv fp16 (unquantised, the engine default) | int8 | q4_0 | k8v4. No bf16/fp8. Host-resident KV: --kv-resident N (min 20480) keeps the whole K/V in pinned RAM and N cells per QSA layer in VRAM. The engine's automatic pick is off for a layer split (generate.cpp:4149); an explicit value is allowed. "KV on the other GPU": the layer split already puts each layer's KV on that layer's card.
- Needle test ported: bench/mkneedle.py (ctxtest.py's generator, 10 needles, seed 1, Strata tokenizer) -> prompts-needle{7500,30000,62000,126000,254000}.json (7179/29670/61683/125703/253701 tokens); bench/score.py scores with the ctxtest rules and decodes the text.
- writeups/1980-gpu1-ram-mirror-feasibility.md: study only, no patch (recommendation: not worth it on the x4 link).
- chain-r2a queued 04:39Z: fp16 vs int8 at 8K for both quants (incl. the 7.5K needle); IQ3_S fp16 32K/64K/128K/256K needles with --kv-resident 20480; IQ2_XS 128K.
- 04:53Z: the lock is held by b50-bench-p1-35b-layer-ts64 (not mine) since 04:04Z. llama-bench is at 100% CPU, stuck after backend load; its `timeout 900` has not ended it after 49 min, and 8 jobs are queued behind it. Not touched.
- inner.sh now skips any run that would start between 07:20 and 08:30Z (a backup-window guard per run, not only per chain).
