
### 2026-11-24 — `21i` (`speed-r5-q`, `-t 4 -tb 16`, q8_0 KV, Flash-Next 262K, 49,152, 64 tokens): CPU op profile + early-abort screens — **KEEP `OMP_WAIT_POLICY=active` (+23.4% tg, -14.9% ms/pass, exact)**
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | parity |
|---|---:|---:|---:|---:|---:|---|
| `prof` (baseline, `GGML_CPU_OP_PROF=192`) | 176.57 | 17.93 | 167.31 | 43 / 56 | 76.8% | `9a9617000341` reference |
| **`omp-active`** (`-e OMP_WAIT_POLICY=active`) | 179.30 | **22.13** | **142.37** | 44 / 55 | 80.0% | **64/64 MATCH** (base and long-standing reference) |
| `share50` (`--moe-cache-cpu-share 0.5`) | n/a | n/a | 177.6 (first 3 passes) | n/a | n/a | **DROPPED-EARLY** vs 164.3 |
| `nmax3` | n/a | n/a | n/a | n/a | n/a | FAILED rc=1 (harness race: early-aborted container still being removed; fixed `1bb2da19`, rerun queued) |
- **Profile of the decode CPU splits** (per CPU graph, 49 per pass): `graph_us` 790-1,890 = MUL_MAT_ID (2.7 per graph) 370-980 us + GLU 44-186 us + GET_ROWS 75-255 us + **first_node_us 57-233 us**: the OpenMP worker threads sleep between the GPU parts of a layer and pay a wake-up on every CPU split (plus wake latency inside each barrier). During prefill the CPU graphs are one GET_ROWS (lazy `per_layer_token_embd` rows), 1.2-1.7 ms each.
- `OMP_WAIT_POLICY=active` keeps the 4 decode threads spinning: **142.4 ms/pass vs 167.3** (outside the ~10% run noise), tokens identical. Cost: the OpenMP pool spins at 100% on its cores while the server is busy.
- Verdict: KEEP (env in the run confs from now on). Next: confirm with repeats + 194K depth, then `-t 8` and n_max 3 on top, then the fused per-layer CPU miss op (remaining MUL_MAT_ID/GLU per-op barriers).
