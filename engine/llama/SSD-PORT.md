# SSD expert sink + SYCL VRAM tier: port from InferSSD into the combo tree

Source: `engine/inferssd/engine` (wici-ai/inferssd @ 03b8d20a, Apache-2.0, plus our SYCL tier stages A/C, IQ formats,
host budget; see `engine/inferssd/SYCL-TIER.md`). InferSSD's own llama.cpp base is upstream f42e29fd (b8961); the hook
list below was taken from a blob-by-blob diff of `engine/inferssd/engine` against that base, not from line numbers.
Target: this tree (combo llama.cpp, MIT, base wt-combo 59945a57a). Licences: `licenses/LICENSE-inferssd`,
`licenses/NOTICE-inferssd` (InferSSD's LICENSE and NOTICE, verbatim). Copied files keep their SPDX headers.

## 1. Copied verbatim (no edits unless listed in section 3)

| path (same in both trees) | role |
|---|---|
| `ggml/src/ggml-ssd/` | settings registry/parser, telemetry, host arbiter/ledger/budget, read rings (io_uring, pool), store index (c0), stream runtime, GPU provider/tier ABI headers |
| `ggml/src/ggml-cpu/ssd/` | CPU sink executor (decode), grouped CPU prefill, VRAM-tier bridge (`cpu-sink-vram.inc`), API table |
| `ggml/src/ggml-sycl/ssd/` | SYCL VRAM expert tier: provider, tier (stage A refill + stage C pinned), decode engine, slot table |
| `src/ssd/` | llama-side: options/context owner, model adapter (architecture rules), sink runtime/graph node, deferred-expert index helpers, page drop |
| `include/llama-ssd.h` | C API: options, phase transition, preload, host reservations |
| `common/inferssd/options.{h,cpp}` | `--ssd-*` option names, `common_ssd_prepare`, schema printer |
| `tools/server/inferssd/runtime.h` | server phase-transition and preload helpers |
| `tools/server/server-ssd-reservation.h` | RAII host reservation / memory-change notifier |

Not copied (not needed for the sink/tier or replaced by combo's own code): InferSSD's chat templates, reasoning budget,
prompt cache on disk, usage records, checkpoint helpers, inferssd-probe, expert-pack tool, CUDA tier, Metal/Vulkan
changes, DeepSeek-V4/V4.1/Muse graphs (combo has its own), `src/inferssd/state-*`, InferSSD's qwen4exp graph (combo's
qwen4exp is kept; only the prefetch hint is added).
