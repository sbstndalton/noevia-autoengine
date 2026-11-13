# WiCi transport: what is public, and what maps to our SYCL engine

Date: 2026-11-13. Read-only research. No repo files, builds or models touched.

## Part 1: wici-ai public repos

Org listing (github.com/wici-ai, via WebFetch and `gh api`):

| Repo | Licence | Relevant? |
|---|---|---|
| inferssd (C++) | Apache-2.0 | Yes, but SSD streaming, not network GPU |
| sglang (fork) | Apache-2.0 | No transport code seen |
| vkd3d-proton (fork) | LGPL-2.1 | Not portable to MIT/Apache use; D3D12-to-Vulkan |
| thinkless (TS) | none shown (`gh` returns null) | Unknown; not a GPU transport |
| spatial-album, spatial-album-backend | not shown | No |

**No remote-GPU transport implementation is public.** The only "transport" names in inferssd are:
- `engine/ggml/src/ggml-ssd/gpu/transport.h` (Apache-2.0 header): a `transport_v1` vtable (`dense_has`, `dense_prepare`, `dense_read_ahead`, `dense_copy`) for copying weights homed on the SSD into the GPU. Local, not Wi-Fi.
- `engine/ggml/src/ggml-cuda/ssd/transport.cpp` (path seen in the tree; not read).
- The only network surface is the OpenAI-compatible HTTP server (`inferssd serve`).

No code for delta or changed-only sync, nor for asynchronous or pipelined command submission, was found in any public wici-ai repo. Code search in the org found hits only in `ggml-cuda.cu` and an Android demo, neither matching. The per-repo source was not cloned, so this is a search-based negative, not a full audit.

Product claims (press, not code): zeli.app/story/50321939 says the runtime "cuts network overhead through caching, data reuse, and asynchronous execution", and a quoted blog mentions dedup of repeated payloads and keeping state resident. It also mentions the command stream being encoded and decoded. These are claims with no public implementation to inspect. The YouTube video could not be read (redirect only), so the "deltas and no waiting" claim is unverified.

GVirtuS and an arXiv id (2608.24204) appear in a Chinese summary. Neither was checked, and GVirtuS's licence is not confirmed, so treat them as unverified and not portable.

**Licence conclusion:** the only portable code is inferssd (Apache-2.0), and it has nothing for this problem. Its llama.cpp snapshot is MIT.

## Part 2: mapping to our engine

Our tree already has the upstream MIT `ggml-rpc` backend (`engine/ggml/src/ggml-rpc/`, option `GGML_RPC`, default OFF). It is a request/reply socket protocol, so it is the most direct starting point for a remote-GPU path. Its per-op sync behaviour was not read.

### (i) Fewer blocking syncs / async queues / graph replay

Facts from `engine/ggml/src/ggml-sycl/ggml-sycl.cpp`:
- `ggml_backend_sycl_cpy_tensor_async` is registered as `NULL` (line ~7339), so the scheduler falls back to blocking copies.
- `dev2dev_memcpy` host-forward path does `.wait()` on both copies (lines ~1027-1028); the SYCL peer path waits too (line ~1064).
- `ggml_backend_sycl_synchronize` is a full `queue->wait()` (line ~6740).
- `GGML_SYCL_GRAPH` defaults ON at build time (`ggml/CMakeLists.txt:254`), but runtime `GGML_SYCL_ENABLE_GRAPH` defaults to 0 (line ~456). Our runs had it off.
- Event-based cross-device waits already exist in the split path (`ext_oneapi_submit_barrier`, lines ~3856-4001), and a comm exchange with slots and barriers (lines ~8112-8171). Those are the non-blocking building blocks.

Candidates:
1. Replace `.wait()` at lines ~1027/1064 with `ext_oneapi_submit_barrier` / events, so a device switch only orders rather than drains. Saving: the ~0.6 ms per switch is mostly drain plus launch latency; expect a fraction of that per switch, not a full recovery. Medium effort, owned by the SYCL backend.
2. Set `GGML_SYCL_ENABLE_GRAPH=1` and measure: this is a flag change, no port. Saving is launch overhead, roughly tens of microseconds per kernel times kernels per token; measure before assuming.
3. Re-enable `cpy_tensor_async` (line ~7339) for the same-device case. Low value on its own.

### (ii) Resident KV/weights, transfer only deltas

Our engine already keeps weights and KV resident per device. The per-token traffic that matters is:
- Activations moved across the device switch (small: hidden size times 2-4 bytes, a few tens of KB per switch).
- Logits to host: `llama-context.cpp:2446` does `ggml_backend_tensor_get_async` of `n_outputs*n_vocab*4` bytes. For vocab 248k that is about 1 MB per token. At PCIe 4.0 x8 (B50, ~12-14 GB/s practical) that is roughly 70-80 µs, plus a sync.

"Deltas" do not help here: logits change completely every token. The only delta-like win is to stop shipping logits, which is (iii).

Porting value: none needed. The engine already does not resend weights or KV. Remote transport ideas (dedup, caching) are irrelevant inside one box.

### (iii) GPU-side sampling

Our tree has backend sampling: `src/llama-context.cpp` (lines ~375-389, 1170-1300, 2151-2223, 2680-2684) with `llama_sampler_backend_*`, `sampled_tokens`, `sampled_candidates`, and `llama_get_sampled_token_ith`. The SYCL backend has a radix top-k in `ggml/src/ggml-sycl/topk-radix.cpp`, which the file header says is shared with the backend sampler. The sampler is not confirmed to be enabled for our server runs; check the server flags and `needs_raw_logits`.

Expected saving if backend sampling is active for greedy or top-k: the per-token copy drops from about 1 MB of f32 logits to a few bytes of token id plus a small candidate set, saving roughly 70-80 µs of transfer plus one sync per token. Against 83 ms/token of Flash-Next, that is under 0.1%. It is worth doing for cleanliness and for speculative/MTP, where logits are read repeatedly, but it is not a throughput lever. Note that `set_logits` in `common/sampling.cpp:130-165` falls back to a full-vocab host copy when no sampled probs or logits exist, which is the case to avoid.

The per-token budget is dominated by the device-switch and sync count, not the logits copy. Fix (i) first.

## Summary

- wici-ai: no public remote-transport, delta or async-pipelining code. Only inferssd (Apache-2.0, SSD streaming) is portable, and it is not relevant.
- Biggest local lever: replace blocking `.wait()` in the SYCL cross-device copy path with event/barrier ordering (ggml-sycl.cpp ~1027, ~1064), and measure `GGML_SYCL_ENABLE_GRAPH=1`. New code, not a port.
- Delta sync: not applicable; weights and KV are already resident.
- GPU sampling: exists in our tree; enabling it saves about 80 µs per token, small.
- Upstream `ggml-rpc` is the starting point if a networked path is ever wanted; not needed for in-box work.

## Sources

- https://github.com/wici-ai (org listing)
- https://github.com/wici-ai/inferssd (Apache-2.0; `engine/ggml/src/ggml-ssd/gpu/transport.h`)
- https://github.com/wici-ai/sglang, https://github.com/wici-ai/vkd3d-proton, https://github.com/wici-ai/thinkless
- https://zeli.app/story/50321939 (product runtime claims; quoted blog)
- https://www.ai.joaoqueiros.com/blog/wici-one-networkchuck-wireless-gpu-inferssd-deepseek-local-ai
- https://wici.ai
- https://youtu.be/cFdoXn6yvE4 (redirects to youtube.com/watch?v=cFdoXn6yvE4; transcript not obtained)
- Local: `engine/llama/ggml/src/ggml-sycl/ggml-sycl.cpp`, `engine/llama/src/llama-context.cpp`, `engine/llama/common/sampling.cpp`, `engine/llama/ggml/src/ggml-rpc/`, `engine/llama/AE-PORTS.md`
