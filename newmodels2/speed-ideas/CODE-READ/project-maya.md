# CODE-READ: Project Maya (mw00/project-maya @ 8c618a5 v1.1.76, MIT, CUDA/HIP engine; NO SYCL, see docs/INTEL_ARC.md = stock llama.cpp SYCL)
Read: src/hy4/hy4_lane.hpp (whole) + hy4_lane.cpp (waits/reserve 255-380, the gate/up/down lane job 700-790), src/hy4/hy4_model.cu 5981-6030 (GPU-fetch design comment + struct Fetch),
CHANGELOG v1.1.71 (full), include/maya/kernels/cpu/{iq2v_rows,iq3v_rows,iq_avx2}.hpp + src/kernels/cpu/ file list. Not read: CUDA kernels (not portable), DS4/GLM/MM3 engines.
Clone: /srv/noevia-models/b50-scratch/code-read/project-maya. Already ported by us: Maya AVX2 rows_mr (speed-r5-p 1de4d4fb, 7 Flash-Next quants, bitwise-exact test).

## X1. The CPU lane job structure (hy4_lane.cpp ~700-790): the target shape for our fused miss op
(1) Lane::parallel_for(n, f, node_of): workers pinned one per PHYSICAL core, NUMA node by node. One layer = (a) quantize activations once per token (parallel_for nq), (b) parallel_for(groups*gu_chunks)
 gate+up where groups = (expert, up to gn tokens) so each expert is decoded once for its tokens, kRowChunk rows per item, (c) quantize each entry's h ONCE (before: 12x over), (d) parallel_for(groups*dn_chunks) down,
 (e) serial weighted sum. That is 3 parallel regions per layer, no per-op ggml graph overhead. Same structure as arcint M1.
(2) Ours: ggml CPU graph: 3 mul_mat_id + glu + add_id... per layer, each with its own barrier and its own from_float; 49 CPU splits per pass (RESULT-neon 21f).
(3) Port = the CPU half of arcint.md M1; can be shipped FIRST as a plain ggml custom op (precedent in our tree: llama_kimi_cpu_sink_compute via ggml_custom_4d in llama-graph.cpp:2540)
 without any GPU doorbell: one node per layer with args (x, ids/weights, cpu_map) -> y. (4) Bit-exact vs current CPU path if same rows kernels and same per-token summation order.
(5) No Maya number for this exact change; v1.1.71 "#1082: lane threads no longer wait for each other in a queue at every layer" = 3.3x decode on a BUSY PC, +2 % idle (Hy4-Flash, V100 box).
(6) Screen: replace the 3 mul_mat_id of ONE layer type by the fused op in a unit test (test-moe-cpu-mr exists) and time 1 layer with 5 verify tokens, 5 missed experts: abort if > 0.7 ms
 (our current ~1.5 ms/CPU-split average = 75 ms/49).

## X2. Lane wait policy: spin through the gaps, measured spin length, pinned caller, event polling (hy4_lane.hpp LaneWaits, hy4_lane.cpp:255-380)
(1) A sleeping thread comes back late (ms on Windows, less on Linux) and every lane job after it pays that; the measured set keeps workers spinning for max(spin_us, 2x the longest gap seen lately) so they never sleep inside an answer;
 ev_poll_us=2000: the host POLLS the GPU event up to 2 ms before the blocking wait; pin_caller: the thread that feeds the lane sits on the core the workers leave free. HY4_LANE_RESERVE: when other programs use the PC the lane leaves
 min(4,cores/8) cores idle (a worker the OS takes off its core mid-item stalls the whole job): 3.3x on a busy PC.
(2) Ours: ggml threadpool defaults; ggml_backend_sycl_synchronize = stream->wait() (ggml-sycl.cpp:7333, blocking). RESULT-neon / IDEAS-MATRIX / ITERATIONS.md contain NO test of --poll, --cpu-strict, -C masks, --prio
 (grep empty). MS02 is shared with other agents/jobs, so busy-PC behaviour is relevant: -t 16 was worse than -t 4 -tb 16 (21g).
(3) Port/screen (config only): llama-server/bench flags --poll 100 --cpu-strict 1 -C <P-core mask 0xFF if P=0-7> --prio 2 with -t 4 -tb 16 (21g best); for the sync, an env-gated spin-poll on the SYCL event for N us before queue.wait().
(4) Exact. (5) Unknown; only evidence is Maya's Windows/V100 numbers (+2 % idle) -> expect small unless the latency finding is wake-up latency. (6) Screen: 49152-1, 24 tokens, ms/pass; abort if not < 0.97x.

## X3. GPU fetch with measured share (hy4_model.cu 5981+, --gpu-fetch auto): hybrid of GPU-over-PCIe and CPU lane
(1) Each MoE layer keeps ALL its experts in pinned+mapped RAM (an expert's 3 matrices in one blob, same layout as VRAM); the GPU copies the routed ones it lacks over the bus and computes them with the VRAM kernels; no host
 involvement (k::fetch_resolve, k::fetch_copy). Modes: gpu (all misses on GPU, missed expert enters the slot of the lowest-scored expert when it scores higher: scores = picks fading over HY4_FETCH_HORIZON tokens), mix K (each token's
 first K misses per layer on the GPU, rest on the lane), lane. `auto` times the three at first start with a short greedy decode and keeps the fastest; the lane unless another is >= 3 % faster; verdict stored per PC/GPU/model/VRAM-experts.
 HY4_FETCH_AHEAD=1 (experimental): next layer's router applied to this layer's FFN input, its misses copied while this layer runs.
(2) Ours: cpu_share is a fraction of misses CPU vs upload; no GPU in-place read; no auto-measure. (3) Port: arcint M2 (in-place read) + a `mix K` knob + a first-start micro-calibration (our harness can do it offline: pick K per model, store in conf).
(4) Exact for lane/gpu individually; "gpu and mix answers differ from the lane's in the last bits" (their words) = same class as our 21e near-ties. (5) no isolated number in the docs; arcint M2 +8.5 %.

## X4. Items checked and DROPPED
 - HY4_HOT (hot experts placed in VRAM from a use file, swaps between requests, +6..+10 %): our W1/D3: pin loses to LRU, fast adaptation neutral. No code worth porting beyond what LLAMA_MOE_CACHE_ADAPT does.
 - "CPU lane 4-bit expert copies": re-quantizing to 4-bit copies for the CPU; NOT exact for our IQ3_XXS (needs a requant) -> lossy; skip (owner exactness).
 - --kv-spill auto (old KV rows to a file on SSD): our q8_0 KV fits on-card at 262,144 for both models (RESULT-neon line 400). N/A.
 - --drafting auto (time no-draft / MTP / DFly2 once per PC, keep fastest): we have fixed measured choices (MTP d=2 / head); DFlash2 dropped (r5-c). The idea "calibrate once per PC and persist" is good harness hygiene only.
 - HY4_ATTN_WMMA/IX_WMMA (CUDA/HIP matrix cores for indexer): our INDEXER_DPAS / LIGHTNING_INDEXER already DPAS.

## RANKED TOP-5 (Maya)
1. X1 fused per-layer CPU miss op (exact, effort M, ships without GPU risk; expected -20..-50 ms/pass of the 75-100 ms CPU).
2. X2 wait/affinity config screen (zero code, minutes; likely 0..5 %).
3. X3 mix-K share between GPU in-place read and CPU (depends on arcint M2).
4. Persisting a per-PC micro-calibration verdict (harness, no speed by itself).
5. (none further worth code; X4 items dropped)
