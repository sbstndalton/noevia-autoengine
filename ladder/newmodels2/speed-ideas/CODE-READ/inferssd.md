# InferSSD (wici-ai/inferssd, Apache-2.0, llama.cpp fork for MoE-from-SSD) — code read 2026-11-23
Clone: .../code-read/inferssd. IMPORTANT: our tree `engine/inferssd/engine` is this code (imported); the production SYCL tree is `engine/llama` (build-speed5-sycl.sh builds `llama/`), which carries only parts (`ggml-cpu/ssd/cpu-prefill.cpp`, `ggml/src/ggml-ssd/*`, maya_moe_cpu_avx2.h, tiled/). So "in our fork" below is checked per tree.

## M1. RAM expert cache with next-layer prefetch slots (`ggml/src/ggml-ssd/host/expert-cache.h`, 1460 lines)
Entry states: `prefetched` (read ahead, not requested yet), `inflight` (a prefetch read writes into the slot; invisible to lookups), `lent` (prefill read-ahead borrowed it). `prefetch_reserve(layer, expert, roles, keep, prior)` picks a victim, `prefetch_done` publishes, `prefetch_restore` gives the slot back exactly if the read is abandoned; `staging_per_layer` slots per layer land the next-layer prefetch; with a GPU tier ("gpu_tier") the RAM cache keeps ONLY those staging slots. Stats `prefetch_hits/prefetch_unused`. cache_policy "window" (default). Ours: `llama-moe-cache.cpp` (ClassLRU) is a different, GPU-slot cache; the inflight/restore bookkeeping is exactly what an async H2D prefetch (tokenwing M1) needs. Port: reuse the slot state machine design (not code, different backend). Exact.

## M2. CPU sink for experts (`ggml/src/ggml-cpu/ssd/cpu-sink.cpp` 4915 lines, `cpu-sink-vram.inc`, `src/ssd/cpu-runtime.h`)
CPU computes the experts that are not on the GPU and only the activation crosses PCIe; GPU part and CPU part summed. Our speed-r5-j/l "AVX-VNNI multi-row MoE" + Maya kernels already cover this; the InferSSD sink adds a per-token `cpu_share` style split (we have `cpu_share`). Nothing new at kernel level; our tiled/Maya path is ahead (see koboldcpp.md: dpwssd).

## M3. VRAM tier with elastic reclaim (`ggml-cuda/ssd/vram-tier.cpp` 2658, `vram-slot-table.h`, `group-matmul.cu`)
CUDA-only (group-matmul = one launch for all selected experts of a layer). Ours: SYCL `fused-gemm.cpp` grouped XMX MoE GEMM merged upstream (PR 29245/30156) + `MMID_MMVQ_MAX_TOKENS=5` (kept, +10.7%). Elastic: slots reclaimed when the prefill compute buffer needs VRAM (tokenwing "VRAM lending" same). Possible use: 262K prefill scratch pressure on GPU0 (10,240 MiB cap): lend expert-cache slots during prefill, return after. Exact. Effort M. Screen: check peak scratch vs cap at 194K prefill (already fits per 14b/14c), abort if no OOM/retry seen.

## M4. Prompt cache to disk (`tools/server/inferssd/prompt-cache.cpp` 631 lines)
See omlx.md M1: this is the code to port for `--cache-disk`. Functions: `server_prompt_can_restore_prefix`, `server_prompt_reuse_full` (LCP + checkpoint choice for hybrid/RS models: a prefix may be restored only at n_tokens == prompt end or exactly at a stored checkpoint), `server_prompt_cache::use_dir/save/load/update`. Exact.

## M5. moe-copy LRU simulator (`scripts/moe-copy-lru-sim.py`)
Parses `moe_copy/moe_cache` log lines and replays LRU/prefetch policies offline. Directly reusable for our early-abort screens (expert miss replay) with a different log format; ~100 lines to adapt. Use for tokenwing M1/M3 screens.

## Not useful: Windows io-ring, Metal, macOS packaging, DeepSeek-V4 engram state (`state-dsv4.cpp`).
