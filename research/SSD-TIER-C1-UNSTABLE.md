# Backlog: the SSD-tier Flash-Next config is C1 cache-unstable in every run (b50-prefetch, 2026-11-14)

## What happens
- Config: the 040a SSD-tier config (Flash-Next IQ3_XXS with the SSD sink: `--ssd-host-budget-mib 20000`, VRAM tiers,
  `--memory=31g`, MTP n=2).
- Every ABAB run of it has major page faults inside the measured window. C1 (ae/c1.py) therefore marks every run
  `cache_unstable`, and the ABAB verdict is "cache-unstable; rerun under C1". A rerun cannot fix this.

| job | A (hint on) majflt in window | B (hint off) majflt in window |
|---|---|---|
| pf1 (0529, noisy host) | 1408, 206 | 167, 127 |
| pf1r (0562, quiet host) | 414, 133 | 44, 87 |

- The minimum MemAvailable on the host was 22-26 GB, so the host is not short of RAM.
- Likely, not verified: the faults are the container's own pages under its 31 g limit. The non-expert weights are
  mmapped (`--no-repack`, `--defer-experts`), and the sink's 20 GB RAM cache plus ~22 GB headroom sit near the cap.
- The prefetch-on runs fault more in all four pairs, which fits extra page pressure from prefetch slots.

## Why it matters
No speed change to the SSD-tier path can pass a C1 ABAB as configured. Every SSD-tier A/B so far has been judged
"noisy" or "cache-unstable".

## Next steps (not done)
1. Log per-run RSS, cgroup memory.events (`high`, `max`) and `memory.stat` (pgmajfault, file vs anon) for one run.
   That shows whose pages fault.
2. If the faults are the container's own: either raise `--memory` (e.g. 36 g, if the host allows it), or mlock the
   non-expert weights (`--mlock`, ulimit memlock=-1 is already used by the live config). Then re-check that a
   measured window has 0 major faults.
3. Or teach C1 to count only faults that come from other processes (the noise C1 is meant to catch), as was done for
   CPU use in c4e22a6.
- 2026-11-14 dn1: the live Flash-Next config (51da580-live, ncm42) was also C1 cache-unstable in all 4 runs, so this is not specific to the SSD tier.
