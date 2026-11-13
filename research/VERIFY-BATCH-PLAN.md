# MTP verify batches through the SSD sink: implementation plan (Opus design pass, 2026-11-13T06:10Z, read-only)

Owner li40 approved: Rust + minimal C++ wiring. Line numbers refer to engine/inferssd/engine.

I've put together the plan below. The main finding: the grouped prefill path already does "load the union of experts once, then compute each token's routes" over SSD and RAM, and the tier interface already has a hook for running batched routes on the GPU. The SYCL tier just never filled that hook in. So the work is mostly connecting existing pieces, plus one small Rust crate. The `ssdport` tree doesn't have the graph hook yet, so line numbers are from InferSSD.

**1. How 1-token decode flows now, and where multi-token hooks in**

- **Graph:** `src/llama-graph.cpp:2047` takes the sink only when `(cpu_sink_decode && n_tokens == 1) || cpu_sink_prefill`. It builds a `ggml_custom_4d` node (`:2097`) whose inputs are input, ids, weights, the optional post-norm, and the next-layer hint. The hint only exists when `n_tokens == 1` (`:1635`, `:2088`). The warning at `src/llama-context.cpp:1680` is printed when a batch skips the sink. The graph flags come from `:3049-3050`.
- **Node:** `src/ssd/cpu-runtime.h:394` `llama_kimi_cpu_sink_compute`. The decode branch (`:455-468`) asserts one token, calls `prefetch_hint(layer+1)`, then `run_activation`.
- **Sink:** `ggml/src/ggml-cpu/ssd/cpu-sink.cpp:4587` `kimi_cpu_sink_run_activation`. It runs `prefetch_drain` (in-flight prefetches become hits), `prepare` (which does the tier lookup at `cpu-sink-vram.inc:321`, refused above 16 slots at `:327`), then `vram.launch` with the f32 input row (`:358`). Next come `prefetch_schedule` (next layer, at most 64 hints, `cpu-sink.cpp:4361`, `:1334`), the CPU loop over misses (ready-first, up/gate, then down, `vram.admit`, `cache.admit`), and finally `vram.finish` plus the slot-order sum.
- **New hook:** extend the `:2047` condition to `cpu_sink_decode && n_tokens <= AE_VERIFY_MAX` with a new `descriptor->decode_batch` flag, and also build the hint for multi-token batches. Then add a third branch in `cpu-runtime.h:436`.

**2. What already handles several rows per expert**

- **Grouped CPU path:** `kimi_cpu_prefill_run_activation` (`cpu-prefill.cpp:456`) reads each distinct expert once, computes token×slot routes, and reports `ram_*` / `ssd_*` / `gpu_routes`. It calls `kimi_cpu_sink_stream_hybrid` (`cpu-sink.cpp:3810`). One problem: it switches the tier and RAM cache into prefill mode (`cpu-prefill.cpp:471`, `:480-483`; `cpu-sink.cpp:4403-4410`, and again in `stream_hybrid` at ~`:3830`), which must not happen during decode.
- **GPU-batch interface already exists:** `kimi_vram_prefill_api` (`ggml-ssd/gpu/vram-tier-api.h:188-246`) has route-level `launch`/`finish` and a "vector" engine for small batches (`vector_tokens`). SYCL leaves all of it empty (`sycl-tier.cpp:1097-1124`, lane = NONE). CUDA has an implementation in `ggml-cuda/ssd/vram-tier.cpp` that can be ported.
- **`decode_engine`:** it takes **one input row only** (`decode-engine.cpp:149`, size check `input_bytes == latent*4`; up/gate use src1 stride 0 at `:189-190`). It handles at most 16 hits (`:80`, `runs[16]` at `:168`). But `ggml_sycl_mul_mat_vec_q_id` (`mmvq.hpp:29`) already accepts a separate input row per hit (`src1_row_stride`), and down already uses that. So multi-row works with no new kernel: treat each (expert slot, token) pair as one hit, copy the matching token's input row into place on the host, and quantize all of them in one call with the existing `quantize_row_q8_1_sycl` (it already takes a row count, `:202`). Raise the cap to 32.

**3. Rust vs C++, with a C interface sketch**

New Rust crate `rust/verify-batch` (staticlib, `panic=abort`, same pattern as `expert-cache/src/trace.rs:89`). It owns these decisions:

```c
// union planning: dedupe ids[ntok][k]; each route's index into the union; order = VRAM hits, RAM, SSD
int  aeb_plan(int32_t layer, const int32_t *ids, int ntok, int k, const uint8_t *held,
              int32_t *uni, int32_t *route_idx, uint8_t *mult);              // returns |U|
// slot reservation: which union members may take VRAM refill slots; split into engine passes of <=32 pairs
int  aeb_reserve(const int32_t *uni, int n, const uint8_t *mult, int free_slots, uint8_t *take_slot);
// next-layer prefetch: hint[ntok][k] -> ranked union, at most 64 (weight = multiplicity * acceptance prior)
int  aeb_prefetch(int32_t next_layer, const int32_t *hint, int ntok, int k, int32_t *out);
// after verify: n_accepted, so heat and tier token counters advance by the accepted tokens
void aeb_commit(uint64_t epoch, int n_accepted);
// MTP head: 0 = whole block in VRAM, 1 = whole block resident in RAM, 2 = through the sink
int  aeb_mtp_policy(uint64_t vram_free, uint64_t ram_free, uint64_t expert_bytes, int n_experts);
```

C++ wiring only:
- the graph condition and flag;
- the `cpu-runtime.h` branch;
- a `decode_batch` bit on `kimi_cpu_sink_prefill_batch` that skips the prefill-mode switches and runs RAM-cache admission;
- the SYCL `prefill_api` vector lane, ported from CUDA;
- the `decode_engine` changes above.

For the MTP head: the whole 512-expert block is about 1.6 GB, so the policy places it with a tensor override (`blk.48.ffn_*_exps`) in VRAM if the budget allows, otherwise resident in RAM. That way the draft context never needs its own sink.

**4. Implementation order, each step with its check**

1. **Rust `aeb_plan` / `aeb_reserve` / `aeb_prefetch`.** `cargo test`: union, route indices, sentinel −1, duplicates, cap of 32. Feed the existing `aec_trace_route` traces through it to measure real union sizes, with no model needed.
2. **Interim fallback: per-token loop over `run_activation`.** Call `aeb_prefetch` before the first token, and let RAM-cache admission avoid repeat reads. Check: greedy output matches the head-off run; the `cpu-runtime.h:494` debug line shows `reads` ≈ union.
3. **`decode_batch` mode in the grouped path.** Unit test: the existing CPU sink tests (`testing.h`) with ntok=3 match three single-token runs bit for bit, and `ssd_bytes` = union bytes.
4. **`decode_engine` multi-row change.** Host test: `SSD_SYCL_TIER_VERIFY`'s host-side dequantize reference (`sycl-tier.cpp:712`) on 3 rows.
5. **SYCL `prefill_api` vector lane** (`vector_tokens = 4`, resident hits only, no transient uploads).
6. **MTP head policy.**
7. **One GPU run:** `SSD_SYCL_TIER_VERIFY=1` with draft n=2. Pass if the verify mismatch count is 0, output matches head-off, `gpu_routes > 0`, and the "multi-token" warning at `llama-context.cpp:1680` never prints.

**5. Speed model and risks**

Per token: 48 layers × 10 × 3.1 MB ≈ 1.49 GB of expert traffic. Let o be the overlap between consecutive tokens' expert sets and m the miss rate. A union is U ≈ 10(1 + 2(1−o)); with o ≈ 0.5 (a guess from the decayed heat, to be measured in step 1) U ≈ 20, not 30. With per-draft acceptance a ≈ 0.7, each verify yields 1 + a + a² ≈ 2.19 tokens for about 2.0× the single-token miss bytes.

Speed-up comes from three things:
- all of a layer's misses are submitted at once, so NVMe queue depth goes from ~10 to ~20 (throughput up about 1.3–1.8×);
- attention, launch, sink-call and sync costs are paid once per verify instead of once per token;
- VRAM hits get 3 rows for almost nothing.

Expected ≈ 2.19 / (2.0 / 1.4) ≈ 1.5×, minus two 1-layer draft passes, which are cheap once the head is resident.

Risks:
- **Low overlap or low acceptance.** If o < 0.3 or a < 0.5, the SSD-bound case can come out even or worse. Gate on the measured U from step 1.
- **VRAM bandwidth.** Every (expert, token) pair re-reads its expert's weights from VRAM, which is about 93 MB per layer at full hit.
- **Rejected drafts skewing the cache.** Their routes inflate expert heat and the tier's consecutive-token rule (SYCL-TIER.md 003c). `aeb_commit` must fix the counts after each verify.
- **Grouped path's RAM-cache handling.** It reads borrowed RAM entries under explicit leases and does not cache what it reads from SSD by default. Leaving that unchanged would make verify reads useless for the next tokens.
- **Ported vs new code.** The interface is unchanged, but the SYCL batch lane is the largest C++ piece. Confirm with the owner that porting CUDA code is acceptable there.

### Critical Files for Implementation
- /home/sebastian/noevia-work/autoengine/engine/inferssd/engine/src/ssd/cpu-runtime.h
- /home/sebastian/noevia-work/autoengine/engine/inferssd/engine/ggml/src/ggml-cpu/ssd/cpu-prefill.cpp
- /home/sebastian/noevia-work/autoengine/engine/inferssd/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp
- /home/sebastian/noevia-work/autoengine/engine/inferssd/engine/ggml/src/ggml-sycl/ssd/decode-engine.cpp
- /home/sebastian/noevia-work/autoengine/engine/inferssd/engine/ggml/src/ggml-sycl/ssd/sycl-tier.cpp