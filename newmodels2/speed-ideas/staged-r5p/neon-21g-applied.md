
### 2026-11-24 — `21g` (`speed-r5-p` best config): decode thread count for the CPU MoE-miss splits, 49,152, 64 tokens
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | timeline cpu (ms/pass) |
|---|---:|---:|---:|---:|---:|---:|
| `-t 16` (baseline) | 171.97 | 17.88 | 167.77 | 43 / 56 | 76.8% | 70.5-81.0 |
| `-t 8 -tb 16` | 175.95 | 17.95 | 159.54 | 42 / 52 | 80.8% | 76.0-92.4 |
| `-t 12 -tb 16` | 174.90 | 17.09 | 175.50 | 43 / 54 | 79.6% | 77.9-106.1 |
| **`-t 4 -tb 16`** | 172.65 | **18.13** | **157.93 (-5.9%)** | 42 / 51 | 82.4% | 75.7-78.3 |
- Parity: the 8 / 12 / 4 arms all equal the long-standing reference `9a9617000341`; the `-t 16` baseline flipped a near-tie at token 22 this run (`b8a4a2a5ac11`), the same run-to-run CPU/GPU placement effect as 21e.
- **Finding: the CPU expert time per pass (~75-80 ms) does not shrink with 4x more threads**, so it is latency, not compute (4 threads are as fast as 16). New hypothesis being tested in `21h`: the host experts are mmap'd and the container is capped at `--memory=40g` (page cache counts), so the 40 GiB of experts plus the 27 GiB lazy PLE table do not stay resident and misses fault pages back from NVMe. 21h samples cgroup `pgmajfault` / `workingset_refault_file` with 40g vs 54g caps.
- Interim verdict: `-t 4 -tb 16` is the new best decode setting (157.9 ms/pass, 18.13 tg); keep 16 threads for prefill.
