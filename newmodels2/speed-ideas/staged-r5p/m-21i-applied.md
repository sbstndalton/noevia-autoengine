| D12 | momoe | --moe-cache-cpu-share 0.5 (half the misses uploaded over PCIe) | **DROP (early)** | 21i: 177.6 ms/pass first 3 passes vs 164.3 baseline |
| K1 | profiler (21i) | OMP_WAIT_POLICY=active (no OpenMP worker sleep between CPU splits) | **KEEP** | 21i: 142.4 vs 167.3 ms/pass, 22.13 vs 17.93 tg, exact |
