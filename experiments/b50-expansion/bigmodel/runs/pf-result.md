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
