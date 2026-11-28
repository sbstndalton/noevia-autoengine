# strata-q36 SYCL port - running log (ms02, two Arc Pro B50)

## 05:19Z setup
- `git clone ~/noevia-work/strata/Strata ~/noevia-work/strata-q36/Strata`, branch `q36-sycl` from dbb2d16. The other agent's tree is not touched.
- No SYCLomatic (dpct/c2s) and no CUDA headers in image dfd8e9bfdc67, so the port is by hand: a small CUDA-compat
  header plus a mechanical rewrite script.
- GGUF tensor types (gguf-py from ext/llama.cpp, read only): dense Q8_0; experts gate/up Q4_K (1 layer Q5_K), down Q5_K
  (3 layers Q6_K); router F32 (1 BF16); 40 main layers (30 GDN + 10 attention, every 4th) + MTP block blk.40.
- The sycl/ tree already has every shared kernel q36 calls (native_mmvq, native_expert_grouped for Q4_K/Q5_K/Q6_K with
  STRATA_Q6K_EXPERTS=ON (the default), native_quantize_q8_1, iq_embed_rows, prefill::Gemm on oneMKL) EXCEPT
  native_router_topk<256,8> (the port has Flash-Next's 512/10 only) and MMQ (stubbed in sycl prefill.cpp: built() false,
  so prompt experts run on the native grouped kernels).

## Design
- Option (b): translate src/qwen35/q36_engine.cu, reusing sycl/ kernels. (a) would mean teaching the Flash-Next engine
  (generate.cpp, 13.9k lines, compiled for one geometry) a second family; q36_engine.cu is 4k lines and self-contained.
- sycl/src/qwen35/q36_cuda_compat.hpp: threadIdx/... via free-function queries, __shared__ -> group_local_memory,
  shuffles on 32-lane sub-groups, launches as parallel_for, cudaMalloc/... on dpct's current device, cuBLAS -> oneMKL.
- sycl/tools/q36_port.py: launch-syntax and __shared__ rewrite (output committed as q36_engine.dp.cpp).
- sycl/tools/q36_split.py: hand edits as anchored replacements: layer split over N devices, router top-k port, eager mode.

## 05:32Z first syntax check
`icpx -fsycl -fsyntax-only` of q36_engine.dp.cpp (1 core, nice 19, not a cmake build): 9 errors -> fixed
(__fadd_rn/__fmul_rn/__fdividef/__isnanf, native_router_topk missing -> ported k_route_topk<256,8>). Clean after.
Commit 26cdde7.

## 05:27Z build queued (flock), 05:34Z llama.cpp reference queued
The lock queue had 8 jobs ahead (256K-context runs of the other agent).

## 06:35Z build 1: BUILD EXIT 0 (strata-q36, AOT bmg-g21, 102 MB binary)
## 06:45Z llama.cpp reference run 1 failed: llama-server could not find libllama-server-impl.so (needs cd /app + LD_LIBRARY_PATH). Fixed in bench/refjob.sh.
## 07:10Z smoke run (--layer-split 24, 6-token prompt)
Load OK: 753 tensors, 4.90 GiB dense; device 0 experts 10.88 GiB (12.37 free), device 1 7.87 GiB (11.89 free), 15.92 GiB per card;
all 18.75 GiB of experts placed in 31.9 s. Then: `oneMKL gemm_batch_f16f16f32: Illegal value supplied for parameter stride_c`
(attention values GEMM: heads interleaved in a row, stride_c < ldc*n). Fix: per-batch oneMKL gemm for that case. Build 2: EXIT 0.
## 07:12Z llama.cpp reference (b11804 image, both cards, -sm layer, -fa on, c 8192): ref/llama-ls.json
p1..p6 prompt 24/26/30/27/24/26 tokens, tg 43.9/44.1/44.0/43.7/43.6/43.4 t/s; long 4424 tokens: pp 619 t/s, tg 42.2.
## 07:17Z par-k24-mtp0 HUNG
Loaded as in the smoke run, then no output. One host thread at 100% CPU. `timeout 1200 docker run` did not end it (the docker
client ignores SIGTERM, the container keeps running); it held b50.lock until 08:42Z, through the backup window. The coordinator
removed q36-run at 08:42Z. My fault: no `-k`, no docker rm -f on timeout, no idle watchdog.
## 08:43Z dbg-nowarm (--no-warmup, 6-token prompt, --n 8): hung at the same point (after expert placement, so in the first
forward pass). Removed q36-run by name at 08:46Z.
Diagnosis so far: the first forward hangs on a 6-token (decode-path, T <= 8) forward, warm-up off, so it is not the 512 chunk.
Candidates: a kernel that never ends (a barrier the 32-lane sub-groups do not all reach, or a group_local_memory use in a
non-uniform path) with the host spinning in queue::wait; or a cross-device wait in hop()/stage_forward().
## 08:50Z fixes + queued diagnosis (via evalq, FIFO on b50.lock)
- bench/q36inner.sh: `timeout -k 30`, trap that runs `docker rm -f q36-run` on every exit, idle watchdog (no log change 5 min -> kill).
- bench/q36q.sh queues runs through `evalq add` (timeout 1260 s, idle 360 s, containers q36-run).
- STRATA_Q36_TRACE=1: a queue wait + log line before every layer of a forward (q36_split.py).
- Queued: 0028-q36-build3, 0029-q36-trace-new (trace on), 0030-q36-trace-old (trace + STRATA_Q36_OLD_KERNELS=1, i.e. without
  the q36_kernels fast kernels). They sit behind 26 queued eval jobs; not run in this session.

## 10:53Z trace pass (evalq 0001a-c): ROOT CAUSE
trace-new: layers 0..23 start on dev 0, then `UR_RESULT_ERROR_DEVICE_LOST`. trace-old: idle watchdog (no trace output in 5 min).
Cause: the last layer on a device ends with k_moe_out(_small) applying the NEXT layer's attn_norm (h = rms(x) * w_{l+1}); w_24
lives on device 1, so a device-0 kernel read device-1 memory. Fix (q36_split.py): the boundary layer runs without the next
norm; after the hop k_rms runs on the new device. Commit f114c85.
## 11:55Z round 1, par1-k24-mtp0 (0001d build4 EXIT 0, 0001e run): RUNS
| prompt | n | pp t/s | tg t/s | prefix match vs llama.cpp |
|---|---|---|---|---|
| p1..p6 | 24-30 | 187-228 | 45.72-46.23 | 40/78/70/62/40/78 of 300 |
| long | 4424 | 508.5 | 40.83 | 44 of 300 |
Divergences decoded (gguf vocab): near-tie wording, both texts coherent (p1 "Explain its time and space complexity" vs
"Explain its complexity"; p2 "(Brief context)" vs "(Briefly, for context)"). Deterministic (p5 = p1, p6 = p2).
## 12:06Z round 2, par2-k24-mtp3: MTP
tg 85.74/71.39/75.49/68.72/85.54/71.29 (mean 76.4 t/s), long 68.12; pp 185-215, long 486.7.
Drafts (DONE fields 6/7): 219/246, 201/294, 207/279, 196/312, 219/246, 201/294, 213/261 -> 63-89% accepted.
mtp3 tokens == mtp0 tokens, 300/300 on all 7 prompts (verification exact).
Stopped here per the owner's 2-3 pass rule. Not done: SYCL graphs, pipeline windows, KL check.
