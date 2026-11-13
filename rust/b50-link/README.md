# b50-link

Low-chatter transport helpers for the two Intel Arc Pro B50 GPUs (Battlemage, `xe`, Level Zero), built for
the Noevia autoengine. `libb50link.so` + C ABI in `include/b50link.h`.

## Default build = the upload ring (step 2e)

`cargo build --release` produces a **ring-only** `libb50link.so`: the `b50l_ring_*` C ABI, an async
pinned-staging **SSD -> pinned -> GPU upload ring** for the InferSSD expert tier. Per upload, on the ring's
own in-order async L0 immediate command list: device-reset the slot's completion event, fill the pinned slot
(host memcpy, or `pread` an fd straight in), DMA pinned -> device signalling that event. The event is returned
so the tier wraps it with `sycl::make_event` and makes the consuming decode/batch kernel depend on it
device-side -- the caller thread never host-waits. Measured: **+10% tg@4K** on Flash-Next IQ3_XXS
(12.83 -> 14.11 t/s), correct output, `reuse_wait_spins=0`. Enabled by `GGML_SYCL_B50LINK_RING=1` in the
SSD tier, which `dlopen`s `/app/libb50link.so`.

Build + stage into the image context: `engine/build-b50link.sh` (copies the `.so` into the llama build
context's `bin/`, which the Dockerfile copies to `/app`).

## Optional features (off by default, dev only)

- `--features trace`: a step-0 `LD_PRELOAD` Level Zero trace layer (host waits / copies / launches per decode
  pass) + the `b50-report` tool. Known bug: it breaks oneMKL GEMM JIT under `LD_PRELOAD`; use on non-oneMKL
  paths only until fixed.
- `--features relay`: a step-2a event-ordered tensor-split allreduce relay (`b50l_link_*`). Correct on
  hardware in isolation but parked: a ring-reuse/timeline race needs a device-timeline-reset fix.

`cargo test --all-features` covers all three (mock Level Zero).
