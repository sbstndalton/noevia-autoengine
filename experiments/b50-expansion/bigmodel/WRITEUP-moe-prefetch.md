# WRITEUP: NVMe-tier prefetch for mmap-backed MoE experts (ggml-cpu)

Patch: `patches/0001-ggml-cpu-moe-nvme-prefetch.patch`, applied to llama.cpp b50-master e97638707 (branch
`bigmodel-moe-prefetch` in `llama/src`, commit 1f115bebc). It is off by default; turn it on with `GGML_CPU_MOE_PREFETCH=1`.
Image: `llama-sycl:bigmodel-prefetch`, built incrementally on the upstream b50 build tree (`jobs/build-prefetch.sh`).

## Problem seen in pass 1
Ornith-1.5-122B UD-Q4_K_XL is 80 GB, of which ~75 GB are experts. The CPU-side experts were mmapped, and the container
was capped at 31 GB: the RAM we may use while leaving at least 18 GB to production.
- `--cpu-moe --moe-cache-mib 20000` (stock 11804): a 14-token prompt took 100 s (0.14 t/s). One llama-server thread ran
  at 100 % while NVMe read 6 MB/s. The cache fills by copying experts one at a time from mmapped (pageable) memory
  in the main thread.
- `--n-cpu-moe 34` (static: 14 layers of experts on the GPUs, 34 layers, ~48 GB, on the CPU): 14 tokens took 39 s, and
  no decode finished within the 14-minute probe. The 16 compute threads were mostly waiting, NVMe read 14 MB/s, and
  iowait was 11 %. With 48 GB of CPU experts and ~28 GB of page cache, most expert pages are faulted in
  synchronously, one readahead window per fault.
UD-Q3_K_XL in the same static layout runs at 14-15 t/s. Its CPU experts take ~31 GB, roughly the cap, and NVMe
reads drop to ~60 MB/s once warm. So the deciding factor is whether the experts fit the RAM tier, not compute.

## Change
In `ggml_compute_forward_mul_mat_id`, thread 0 first counts the rows per expert, which tells us which experts are
selected. If src0 lives in a host buffer, every thread then calls `madvise(MADV_WILLNEED)` on its share of the
selected experts' byte ranges. The kernel queues readahead for all selected experts at once, giving NVMe a deep queue,
instead of the compute threads faulting pages in one after another. For pages already in RAM the call is a cheap
syscall. When enabled, the patch adds one barrier per MUL_MAT_ID op.

## Result
A/B on Ornith-1.5-122B UD-Q4_K_XL. Both runs used the same patched image and the same server args (`-ngl 99 -sm layer -ts 39,10 --n-cpu-moe 34
-ub 2048 -c 40960 f16 KV -t 16 --no-warmup`, 31 GB container cap); only the env flag differed (off vs on). Logs: runs/orn-q4-pf0, runs/orn-q4-pf1.

| phase | prefetch off: tg t/s (NVMe GB/s) | prefetch on: tg t/s (NVMe GB/s) |
|---|---|---|
| short 1 | 6.41 (1.12) | 6.67 (1.07) |
| short 2 | 7.40 (1.04) | 7.33 (0.98) |
| short 3 | 6.74 (1.22) | 6.78 (1.12) |
| 4K fill: pp / tg | 72.1 / 10.1 (0.73) | 74.3 / 9.9 (0.68) |

No measurable gain: the differences are within run-to-run noise. The NVMe tier delivered ~1.0-1.2 GB/s with or
without the hint, so readahead depth was not the limit. The likely limit is the random-read rate of the DRAM-less
P310 while the memory cgroup sits at its cap (page-cache reclaim plus refaults of ~5 MB expert slices). Q4_K_XL stays
at ~7 t/s, below the 8 t/s bar, so the recommendation stays UD-Q3_K_XL: its CPU-side experts (~31 GB) fit the RAM tier.
Side finding: the pass-1 Q4 runs were unusable mainly because llama-server's warm-up touches every expert, pushing
48 GB through a 31 GB cgroup. `--no-warmup` alone (on the newer build) took Q4_K_XL from <0.5 t/s to ~7 t/s.
The patch is kept, off by default.

## Limits and next steps
- Gate, up and down are separate MUL_MAT_ID ops, so the down experts are only prefetched when the down op runs.
  Prefetching all three tensors at the gate op, or the next layer's likely experts, would overlap more I/O. Not done.
- The moe-cache upload path (the copy callback in `llama-moe-cache.cpp`) copies misses from pageable mmap memory in
  the main thread. The matching fix there would stage misses through a pinned buffer filled by several threads.
