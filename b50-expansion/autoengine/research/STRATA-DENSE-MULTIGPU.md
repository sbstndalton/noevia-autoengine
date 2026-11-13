# Strata: dense multi-GPU decode, and what applies to the 27B on 2x Arc B50

Owner item li55-1. Author: b50-haiku-strata (read-only research, 2026-11-13). Nothing built, no GPU, no models touched.
Measured facts are cited file:line or URL. Anything not measured is marked **(guess)**.

## Bottom line

1. **Strata has two multi-GPU engines.** The default is a *layer (pipeline) split*: each card owns a range of layers, one hand-off per verify window. The other is sFNX's *tensor split*: every card owns a slice of every layer (heads, FF width). sFNX also has a **27B dense build** (`make FNX_MODEL=27b FNX_NCARD=2`), which is the exact analogue of our problem.
2. **The sFNX tensor split does 2 cross-card sums per layer (128 per 64-layer pass), the same count as our llama.cpp path (134/pass).** The difference is not the count. Strata's sums are *device-side*: a GPU kernel writes tagged words into host-mapped pinned memory and spins on them; the host never waits. Ours are *host-side*: two full queue drains, two blocking `.wait()`s and two copies per allreduce.
3. **The transferable lesson is the handshake, not the split.** Replace the blocking `ggml_sycl_comm_exchange` with a device-side tagged-word ring over mapped host memory. Strata's SYCL port already has the pieces (`sycl_doorbell.hpp`, `wait_flag_ge`). This is the only lever I found that addresses the measured 72 ms/pass of host wait.
4. **Layer split plus pipeline windows is what Strata does for Intel B-series today** (`pipeline_auto.hpp`). It is not better than a tensor split for a dense 27B on a bandwidth-bound card (see §2).

## 0. Sources read

| Source | Version | What I used |
|---|---|---|
| Our Strata snapshot `~/noevia-work/strata/Strata` (= Niko1221/Strata main, dbb2d16) | 2026-11-10 | docs, `src/split/`, `sycl/` |
| `~/noevia-work/strata-q36/Strata` (q36-sycl, f114c85) | — | q36 SYCL patches, LOG.md |
| Upstream Strata, shallow clone `~/noevia-work/research-src/strata-upstream` | 13eedf55, 2026-11-12 | checked: **no** `s27*` files (the test `tests/split/test_split_engine.py:768-771` asserts they are removed) |
| sFNX, shallow clone `~/noevia-work/research-src/sfnx` (github.com/johnfink8/sfnx, MIT) | 980873394, 2026-11-07 | the 27B engine: `src/s27_*.{cu,cuh,hpp}`, `README.md:105-128`, `docs/design.md:121-150`, `docs/benchmarks.md:167-232` |
| XeStrata vendor clone (`autoengine/vendor/XeStrata`) | 721afe5 | confirmed: layer split only, 0 hits for allreduce / tensor split |
| Our ggml-sycl (`autoengine/engine/llama-unsloth/ggml/src/ggml-sycl/ggml-sycl.cpp`) | — | the live N=2 allreduce |
| `autoengine/research/WICI-TRANSPORT.md`, `xestrata.md`, `kernels-arch.md`, `DESIGN.md:137` | — | context |
| `agents/b50-link-runs/s1/d01a-27b-report.md` | 10:45Z | the per-pass numbers below |

Licence: sFNX is MIT (`sfnx/LICENSE`), and Strata's `docs/SPLIT_ENGINE.md` says it travels with the code. So porting its algorithm, with credit, is allowed. XeStrata is LGPL-3 (`xestrata.md` §1), so do not copy its files.

## 1. Tensor vs layer split for dense models, and how the choice is made

**Layer split (Strata default, every engine).** Cards get contiguous layer ranges. A token crosses cards once per verify window. Strata calls this "pipeline parallelism, not tensor parallelism" (`docs/MULTI_GPU.md`, "How the split works"). Placement: `--layer-split auto` searches placements for 2-4 cards and keeps the one whose expert caches hold the most of the profile (`docs/MULTI_GPU.md` "auto"). For dense models in the layer split, one card works while the other waits; this is why `pipeline_auto.hpp:1-30` exists.

**Tensor-style split (sFNX, NVIDIA and AMD only).** Chosen by a rule on the card model, count and memory, not by a cost model (`docs/SPLIT_ENGINE.md`, "When it starts by itself"): 2 RTX A6000 or 2 RTX PRO 6000, or 4 R9700 on AMD. Anything else keeps the layer split with no message. Its 27B build splits:
- attention **by heads**: 24 query heads and 4 KV heads, so each card takes 8 query heads plus the 2 KV heads they read (`docs/design.md:127-128`);
- the dense FFN **by width**: 17,408 in 32-value blocks (`docs/design.md:131`; `src/split/src/model.hpp:32`);
- the recurrent (GDN) layers as Flash-Next's, by value heads (`src/split/src/model.hpp:27-36`).

Each card keeps the K/V of its own heads, so only the sums cross cards (`docs/design.md:127-128`).

**Measured tradeoff (sFNX, RTX-class cards, 880 GB/s; not our hardware).**
- 27B Q8_0, one request: llama.cpp ~24 tok/s on this box, one card (`README.md:121-124`). sFNX on 2 cards: 41.8 tok/s one lane without drafts, 255 tok/s on code edit with drafts (`docs/benchmarks.md:222-232`).
- Two cards vs three: 255 vs 318 on code edit (`docs/benchmarks.md:222-232`), so the split scales with cards.

**Bandwidth arithmetic for us (guess-grade, from b50-link's roofline of 37 ms/pass).** A tensor split reads each weight once across two cards in parallel, so its floor is about half a card's read time per token. A layer split reads all weights sequentially, so without overlap its floor is about twice that. Pipeline windows overlap two windows, which is how Strata gets back part of that gap. For a dense 27B the tensor split has the better floor, provided the sums are cheap. Your measured 27B tensor split is already +57% over one card (`autoengine/DESIGN.md:137`), which agrees.

**How it picks, in one line.** Strata uses layer split by default; it uses a tensor split only where a rule (sFNX) has measured it faster on that card model.

## 2. How cross-card exchange is done

### 2a. sFNX (the tensor split; CUDA, HIP in the same tree)

- **API and path.** No P2P in the published Strata copy. Sums go through page-locked host memory that both cards read and write with ordinary loads and stores (`docs/SPLIT_ENGINE.md`, "No card writes into another card's memory"). In sFNX there is also a peer-push variant (`docs/design.md:133-134`), which the authors measured *slower* on the 27B: 28.9 ms vs 19.4 ms at 4 rows, because GPU 0 sits on the other socket (`docs/design.md:133-134`).
- **Protocol** (`sfnx/src/s27_ring3.cuh:1-104`). Words carry three fp16 values plus a 16-bit tag (`r3_put`, `r3_take`, lines 32-49), so the reader knows a word is new with no separate flag or fence. Reads are `volatile` spins with a timeout (`r3_take`: `clock64() - t0 > 4e9`, sets an error bit rather than hanging). For 2 cards there is one ring step: put my half to the partner, take the partner's half, sum, put the finished half into the partner's gather buffer, take the other finished half (`k_ring3`, lines 51-99).
- **Window = one CUDA graph per card.** `s27_engine.cu:537` "every card's work for one window ... captured into a graph". The cross-card spins happen inside the graph. Host calls are only at init and ring clears (`s27_engine.cu:299,307,317`).
- **Tag wrap** is handled by zeroing the buffers every 128 tags (`s27_ring3.cuh:4-7`).

### 2b. Strata layer split (both CUDA and SYCL)

- One hand-off per verify window through pinned RAM (`docs/MULTI_GPU.md`, "How the split works").
- Overlapped variant: `handoff_publish` plus `wait_flag_ge`, a mapped flag the next stage's GPU spins on, so the host does not sync between stages (`include/strata/kernels/verify_kernels.hpp:79-97`; `docs/MULTI_GPU.md` "Overlapped hand-off"). On the SYCL port `wait_flag_ge` exists (`sycl/src/kernels/cuda/verify_kernels.dp.cpp:2131,2546`), but **`handoff_publish` does not** (grep: 0 hits in `sycl/`).
- The SYCL port documents why the flags are atomics, not `volatile`: "the spin read its first value from L3 forever" on Intel (`sycl/include/strata/sycl_doorbell.hpp:4-10`). Use system-scope atomics (`sys_atomic_u32`, line 26) for both sides.

### 2c. Our llama.cpp SYCL allreduce (what we run)

- N=2 only, degenerate ring. FP32 path under 32K elements, BF16-compressed above (`ggml-sycl.cpp:7870-7900`; the live call sites are 8052 and 8082).
- The exchange (`ggml-sycl.cpp:7925-7960`): `q0->wait(); q1->wait();` (drain both queues), two `memcpy` to host, `e0.wait(); e1.wait();` (host blocks), host-to-host `std::memcpy` ×2, two `memcpy` back to device. So per allreduce: 2 full-queue drains, 2 host waits, 4 copies.
- The source comment says the two devices live in separate SYCL contexts, so a raw peer-USM memcpy "would be a silent no-op" (`ggml-sycl.cpp:8046-8048`). **Mapped host memory is the only cross-card path in this stack**, which is the same situation Strata's SYCL port is in (`prefill.cpp:683`: "Without P2P ... MAPPED pinned host buffers").
- **Measured** (`b50-link-runs/s1/d01a-27b-report.md`, 27B, MTP n=2, per target pass): allreduce 133.9 calls, 74.8 ms (87% of an 86 ms pass). Host waits 72.2 ms, 91% of all host-wait time, all in `ggml_sycl_comm_exchange`. Launches 4,556 per pass.
- Per call that is about 0.56 ms. sFNX's measured flag round trip is 2.1-2.3 us over peer memory and 13-20 us for stream flags on HIP (`kernels.cu:994`; `kernels.cu:963-967`). Even the slow number is ~30x less. **(guess)** the gap is the host round trip and drains, not the bytes: 134 calls × a few tens of KB is small.

### 2d. Syncs per layer

| Engine | Cross-card exchanges per layer | Host syncs per layer |
|---|---|---|
| sFNX 27B | 2 (attention merge, FFN sum); 128 per window | 0 (inside the window graph) |
| Strata layer split | 0 per layer (one hand-off per window) | 0 per layer (overlap mode); 1 per window otherwise |
| Ours, llama.cpp SYCL | 2 (134/pass including MTP) | 2 blocking waits + 2 queue drains per allreduce |

## 3. Overlap, and tricks to cut per-layer syncs

- **Device-side spin instead of host wait** (sFNX §2a, Strata §2b). The main one. It removes the host from the critical path.
- **Tagged words** (sFNX `s27_ring3.cuh`). Data and validity in one 64-bit store, so no fence or flag write. A third fewer bytes than two values a word: 19.4 → 18.5 ms per 4-row window (`docs/design.md:132-133`).
- **Window graphs** (sFNX `s27_engine.cu:537`; Strata `engine.hpp` "window graphs"). The whole window, sums included, is one graph per card. Our build has `GGML_SYCL_GRAPH` on at build time but `GGML_SYCL_ENABLE_GRAPH` off at runtime (WICI-TRANSPORT.md, candidates; `ggml/CMakeLists.txt:254`). SYCL graphs are "not done" in our q36 port (`strata-q36/LOG.md:70`).
- **Multi-row verify is nearly free when bandwidth-bound.** Strata's measured cost model for the 27B: verify 16.1 ms at 1 row, 24.8 ms at 8 rows, 42.8 ms at 16 (`src/split/src/batch_plan.hpp:23-25`, measured 2026-10-29). The 1→8 rows step costs ~50% more time for 8x the tokens. Speculative decode is cheap here, which is why MTP wins for us too.
- **Overlap in prefill**: each half's sum crosses the links while the other chunk computes (`docs/design.md:145-148`). Decode has no equivalent, because each token depends on the previous sum.
- **Pipeline windows** (Strata layer split; `docs/MULTI_GPU.md` "Pipeline windows"). The first card starts the next verify window while the last card verifies this one, guessing full acceptance. Measured +17-23% on 2x Arc Pro B65 for Flash-Next (`docs/INTEL_ARC.md`, "Mixed-IQ3 decode kernels"; `docs/INTEL.md:520-523`), +25% on our 35B (`strata/LOG.md:72`). Not relevant to a tensor split, since it is a layer-split technique.
- **Not used by Strata:** NCCL/RCCL allreduce (sFNX's RCCL is `dlopen`ed and off by default, `hip/rccl_dl.hpp:20`); fused allreduce kernels; sequence parallel. Strata's SYCL port has no RCCL or oneCCL.

## 4. What is already in our engine, and what is portable

| Item | In our llama.cpp engine? | In Strata (SYCL)? | Portable? |
|---|---|---|---|
| Tensor split with allreduce | yes (`ggml-sycl.cpp` comm; `DESIGN.md:137`) | no (layer split only, XeStrata too) | — |
| Layer split + hand-off | no | yes (`docs/MULTI_GPU.md`) | yes, but worse for dense 27B |
| Device-side flag spin | no (host `.wait()`) | yes: `wait_flag_ge`, `sycl_doorbell.hpp` | **yes, direct** |
| Tagged-word exchange (no flags) | no | no (CUDA/HIP only, `s27_ring3.cuh`) | yes: algorithm is plain C++ and maps to SYCL with `sys_atomic_u32` |
| Window graph incl. cross-card waits | partly (flag only) | yes (CUDA; SYCL graphs not done) | maybe; measure SYCL graph support first |
| Pipeline windows | no | yes, 2 Battlemage only (`pipeline_auto.hpp`) | yes, layer split only |
| Multi-row speculative verify | yes (MTP) | yes | already used |
| Peer P2P | no (separate SYCL contexts) | stubbed (`docs/INTEL.md:374`) | not on B50 unless verified |

**Rust.** The exchange kernel is device code. It has to be SYCL (or CUDA-style C++), since Rust does not target these Intel devices in our stack. Rust fits the host side: buffer ownership, tag/epoch bookkeeping, timeout policy, and the device-side plan builder (`batch_plan.hpp`-style). The existing `sys_atomic_u32` pattern is the template for the ABI.

## 5. What we should port or try, ranked

| # | Item | Expected gain | Effort | Existing code to reuse | Risk |
|---|---|---|---|---|---|
| 1 | **Replace the N=2 `ggml_sycl_comm_exchange` host waits with a device-side tagged ring over mapped host memory** (one put, one take, gather, per sum; no drains) | **Largest lever.** It targets the 72 ms/pass host wait. **(guess)** a pass could fall from 86 ms toward the 37 ms roofline plus ~2-3 ms of sums, i.e. roughly 1.5-2x decode. Measure before believing | M-L. A SYCL kernel plus ggml comm glue. Needs the owner's C++ OK (same as b50-link step 2a) | `sycl_doorbell.hpp` (atomics), `wait_flag_ge` (`verify_kernels.dp.cpp:2546`), algorithm from `s27_ring3.cuh:51-99` | Level Zero visibility of mapped host memory on B50 (not yet measured here); the `volatile` pitfall; tag wrap (zero buffers every 128 tags, per `s27_ring3.cuh:4-7`); need a timeout that sets an error bit |
| 2 | **Stage the whole window as one graph that includes the cross-card spins** | Removes ~4,556 launches per pass and host re-launch (**guess**: a few ms/pass) | M. Depends on SYCL graph support in our oneAPI build | Strata window-graph code (`engine.hpp` window graphs, `graph.cpp`) | SYCL graph bugs on Battlemage; test `GGML_SYCL_ENABLE_GRAPH=1` first (flag only) |
| 3 | **Two sums → one 3-value fp16 word per sum** (tags in the spare bits) | ~5% on the sums (`docs/design.md:132-133`) | S once #1 exists | `r3_put`/`r3_take` packing (`s27_ring3.cuh:32-49`) | Precision: fp16 words; keep the RING_MAX check (`s27_ring3.cuh:33`) |
| 4 | Keep MTP n=2/3 drafts on verify windows; measure multi-row verify cost on the B50 (the 27B cost curve above is from 880 GB/s cards) | Confirms whether n=3 pays on B50 | S | existing MTP path | Acceptance rate may fall |
| 5 | Pipeline windows (layer split, 2 cards) | +17-23% for a layer split (Flash-Next, measured). **For the dense 27B: do not expect it to beat #1** | S-M | `pipeline_auto.hpp` rule, `docs/MULTI_GPU.md` "Pipeline windows" | Only a fallback if the tensor split cannot be fixed |
| 6 | Peer push instead of host mailboxes | Measured slower on NVIDIA 27B (`design.md:133-134`). Unknown on B50 | M | `k_ring_a2a_push` (`kernels.cu:996`) | Needs verified P2P on B50 (none in our stack) |

Not recommended now: porting sFNX's 27B engine wholesale (CUDA/HIP, ~1,600 lines of Q8-only matvecs, NVIDIA-tuned `s27_attn.cuh`). Port the exchange only.

## 6. Caveats and open items

- I did not run or build any of this. All "measured" numbers are the authors' (sFNX on RTX-class cards at 880 GB/s) or our b50-link trace. Strata's Intel numbers are on 2x Arc Pro B65 (Battlemage, 32 GB class), not B50. **(guess)** B50 is the same Xe2/BMG-G21 family, so `bmg-g21` AOT applies, but bandwidth and P2P behaviour differ.
- `sfnx` is at 980873394 (2026-11-07). The published Strata copy does not contain the 27B files, so the 27B source is only in the sFNX repo.
- The sFNX numbers come from a 2-card NVIDIA box with an uneven socket layout (GPU 0 on the other socket, `design.md:133-134`). Our B50 pair may not have the same topology problem, or may have a worse one.
- Not checked: whether Level Zero keeps mapped-host writes from card A visible to a spin on card B quickly enough for ~128 hops per pass. This is the first thing to measure before item #1 is built.
- Not checked: the owner's C++ exception. Item #1 needs it (per b50-link's note).
