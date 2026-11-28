# Strata Qwen3.6-35B-A3B on SYCL (two Arc Pro B50): port write-up

## Status (2026-11-11 12:10Z): WORKS - greedy decode on both B50s, MTP 76 t/s mean (llama.cpp 44)
- Hang root cause: the last layer on card 0 applied the next layer's attention norm, whose weight is on card 1
  (DEVICE_LOST). Fixed in f114c85: the boundary layer leaves that norm to the next card.
- Parity vs llama.cpp greedy (300 tokens, 7 prompts): NOT token-exact. Matching prefix 40-78 tokens (44 on the 4.4K
  prompt), then near-tie wording divergences with coherent text on both sides. Deterministic. A KL check is still owed.
- MTP (3 drafts) gives the same 300 tokens as plain greedy on all 7 prompts: verification is exact.

| (both cards, --layer-split 24, 8K ctx, fp32 KV) | prefill | decode (6 short prompts) | decode 4.4K |
|---|---|---|---|
| llama.cpp SYCL layer split (this ref run) | 619 t/s @4.4K | 43.4-44.1 | 42.2 |
| llama.cpp + MTP (owner's number) | - | 45.5 | - |
| strata-q36 SYCL, no MTP | 508.5 @4.4K | 45.7-46.2 | 40.8 |
| strata-q36 SYCL, MTP 3 drafts | 486.7 @4.4K | 68.7-85.7 (mean 76.4) | 68.1 |

MTP acceptance 63-89%. The 65-85 t/s hypothesis holds for decode with MTP, without SYCL graphs or pipeline windows.
Prefill is 18% behind llama.cpp (no MMQ/XMX prompt experts in the SYCL build).

The older sections below describe the state before the fix.

## Problem
Strata runs Qwen3.6-35B-A3B only on its CUDA/HIP path (src/qwen35). On the B50s, llama.cpp SYCL gives 968 t/s prefill
and 43.7-44.3 t/s decode, and its MTP adds only 4%. The goal was to port Strata's q36 engine to SYCL (MTP verified in
one pass, layer split across the cards) and measure it.

## Design
- **Option (b): translate `q36_engine.cu`** (4k lines, self-contained) and reuse the kernels that sycl/ already ported.
  Option (a), adding a second family to the Flash-Next SYCL engine (`generate.cpp`, 13.9k lines, built for one
  geometry), would have been a bigger diff.
- The image has no SYCLomatic and no CUDA headers, so the port is done by hand in three parts:
  - `sycl/src/qwen35/q36_cuda_compat.hpp` maps the CUDA surface the engine uses:
    - device indices go through free-function queries;
    - `__shared__` becomes `group_local_memory`;
    - shuffles run on 32-lane sub-groups, and every launch requires that size;
    - `<<<>>>` launches become `parallel_for`;
    - runtime calls run on dpct's current device;
    - the cuBLAS calls go to oneMKL;
    - there are no CUDA graphs, so the engine runs eagerly.
  - `sycl/tools/q36_port.py` mechanically rewrites the launches and shared arrays. Its output is
    `q36_engine.dp.cpp` and `q36_kernels.dp.hpp`.
  - `sycl/tools/q36_split.py` applies the hand edits as anchored replacements, so they can be re-applied when upstream
    changes:
    - **layer split** `--layer-split K[,K2]`: each device has its own activation buffers, queue, GEMM and device
      scalars (`Engine::use_dev`). Every layer's weights, experts, recurrent state and KV cache live on that layer's
      device. The residual and normed rows hop through host memory at a stage boundary. The head, the MTP block and
      `hlast` sit on the last device, and the embeddings are copied to both devices.
    - a port of upstream `route_topk<256,8>`. The SYCL kernel library only has Flash-Next's 512/top-10 router.
    - `STRATA_Q36_TRACE=1`: a wait and a log line before each layer, for finding the hang.
- Reused unchanged from sycl/:
  - `native_mmvq` (with the packed Q8_0 copies)
  - `native_expert_grouped` for Q4_K/Q5_K/Q6_K (`STRATA_Q6K_EXPERTS=ON`)
  - the q8_1 quantisers, `iq_embed_rows`, `prefill::Gemm` (oneMKL)
- MMQ is stubbed in the SYCL build, so prompt-chunk experts run on the native grouped kernels. Prefill will be slower
  than on CUDA.
- KV cache is fp32, as upstream. No output-altering options were used.

## Files changed (branch q36-sycl, local commits only)
- `sycl/src/qwen35/q36_cuda_compat.hpp`: new.
- `sycl/src/qwen35/q36_engine.dp.cpp`, `sycl/src/qwen35/q36_kernels.dp.hpp`: generated output plus the hand edits.
- `sycl/tools/q36_port.py`, `sycl/tools/q36_split.py`: new.
- `sycl/CMakeLists.txt`: new targets `strata_qwen35` and `strata-q36` (option `STRATA_SYCL_Q36`, on by default).
- Harness, outside the repo, in `~/noevia-work/strata-q36/`:
  - `build.sh` and `runbuild.sh`: the build.
  - `bench/ref.py` and `bench/refjob.sh`: the llama.cpp reference.
  - `bench/par.py`: the parity and speed client, which drives `--serve`.
  - `bench/q36q.sh` and `bench/q36inner.sh`: queue runs through evalq, with a timeout, an idle watchdog and container
    removal.

## Build and run
```
# build (under evalq or b50.lock): image dfd8e9bfdc67, Unix Makefiles, AOT bmg-g21
docker run --rm --name q36-build --network none -e HOME=/tmp --cpus 12 -u $(id -u):$(id -g) \
  -v ~/noevia-work/strata-q36:/work --entrypoint bash dfd8e9bfdc67 /work/build.sh strata-q36
# run (queued through evalq)
bench/q36q.sh par-k24-mtp0 python3 /work/bench/par.py llama-ls par-k24-mtp0 -- \
  --model /m/candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --layer-split 24 --max-context 8192 --mtp 0
```

## Evidence so far
- Both builds: `BUILD EXIT 0`, 0 errors.
- Load with `--layer-split 24` at 8K context:
  - 4.90 GiB of dense weights on the GPUs.
  - device 0: experts 10.88 GiB, with 12.37 GiB free before them.
  - device 1: experts 7.87 GiB, with 11.89 GiB free before them.
  - both cards keep more than 1 GiB free after the experts.
- The first smoke run reached the prompt attention and failed in oneMKL (`stride_c`). That is fixed.
- llama.cpp reference saved in `ref/llama-ls.json`:
  - token ids and greedy 300 tokens for each of the 6 srvtest prompts, plus a 4,424-token prompt;
  - decode 43.4-44.1 t/s, and 42.2 t/s on the long prompt;
  - prefill 619 t/s on the 4,424-token prompt, at llama-server's default batch settings.
- **Parity: not measured (FAIL / blocked).** Two runs hung in the first forward pass: `par-k24-mtp0` (07:17Z) and
  `dbg-nowarm` (08:43Z, 6-token prompt, no warm-up).

## Performance vs llama.cpp
| | prefill | decode |
|---|---|---|
| llama.cpp SYCL, layer split (owner's numbers) | 968 t/s (pp1024) | 43.7-44.3 t/s |
| llama.cpp SYCL, this reference run | 619 t/s (4.4K prompt) | 43.4-44.1 t/s (42.2 at 4.4K) |
| strata-q36 SYCL | not measured (hang) | not measured (hang) |

## Known gaps
1. **The first-forward hang.** Next steps, already queued in evalq as jobs 0028-0030:
   - rebuild with `STRATA_Q36_TRACE`;
   - a traced run to see which layer or kernel stops;
   - the same run with `STRATA_Q36_OLD_KERNELS=1`, which rules the q36 fast kernels in or out.
   - If the trace shows layer 0 never finishing, suspect a `group_barrier` or local-memory use that a sub-group never
     reaches, or the host spinning in `queue::wait`. If it stops at layer 24, suspect `hop()`.
   - A single-device check is not possible with the full model: experts alone are 18.75 GiB on 16 GB cards, and this
     port has no CPU expert pool. A truncated-layer debug mode would be the next tool.
2. No SYCL graphs: about 600 launches per decode token run eagerly.
3. No pipeline windows yet. With MTP, the verify window runs serially across the two stages.
4. `--batch` with a split is refused. The vision path is untested.
5. Prompt experts have no MMQ on SYCL, so prefill will lag llama.cpp until an XMX/ESIMD grouped GEMM is wired in. The
   Flash-Next port has `xmx_moe` and `esimd_moe`.

## Risks
- The hang may be a kernel that assumes CUDA warp behaviour (for example warp-synchronous code without barriers in
  `k_route_group` or `k_group_small`), which can differ on Xe2's 32-wide sub-groups.
- Bit parity with CUDA is not expected (different libdevice maths). The parity target is token agreement with
  llama.cpp.

## Remaining effort (estimate)
| Work | Estimate |
|---|---|
| Find and fix the hang, then a first parity number | 0.5-1 day (needs 2-4 lock slots) |
| MTP validation | 0.5 day |
| SYCL graphs for decode | 1 day |
| Pipeline windows across the two cards | 2-3 days |
| XMX prompt experts | 2-3 days |

The 65-85 t/s target needs at least graphs plus MTP working, so roughly 1-2 weeks in all.
