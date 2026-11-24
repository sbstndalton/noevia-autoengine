
### 2026-11-24 — `21h` (`speed-r5-p`, `-t 4 -tb 16`): container memory cap 40g vs 54g + cgroup page-fault sampling — **hypothesis rejected**
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | sha |
|---|---:|---:|---:|---:|---:|---|
| `cap40` (baseline) | 158.28 | 15.70 | 174.49 | 41 / 54 | 75.9% | `e083b74b5dce` (near-tie flip at token 28) |
| `cap54` | 168.76 | 19.25 | 155.86 | 43 / 52 | 82.7% | `9a9617000341` (long-standing reference) |
- cgroup samples every 15 s: during decode the 40g container took only ~50 major faults / 15 s and `workingset_refault_file` stayed in the thousands: expert pages are **not** being evicted and re-read. `cap54` 155.9 ms/pass equals 21g `t4-tb16` 157.9 at 40g; the 40g arm here (174.5) is a slow run. **Run-to-run noise at 49K is about +-10% ms/pass**, so single-run screens can only resolve gains above ~10%.
- Early abort did not fire: the baseline had only 3 main-model decode timeline rows (64 tokens, TIMELINE=4), below the 5-pass minimum; the watcher now uses 3.
- Verdict: keep `--memory=40g`. The 75-80 ms CPU time per pass stays unexplained; `perf` needs root (`perf_event_paranoid=4`), so `speed-r5-q` (`3a2a3d3a`) adds `GGML_CPU_OP_PROF=N`, per-op timing of the small CPU graphs (thread 0, compute + barrier, plus call and first-node latency). `21i` = profile + early-abort screens (`OMP_WAIT_POLICY=active`, `--moe-cache-cpu-share 0.5`, `--spec-draft-n-max 3`).
