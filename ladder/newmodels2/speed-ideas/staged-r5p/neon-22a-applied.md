
### 2026-11-24 — `22a`: f16-KV track (owner rule: never quantise KV), 49,152 prompt, 64 tokens
| Model / arm | context | host KV layers | pp | tg | ms/pass | accepted / drafted | acceptance | parity | result |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 27B q8_0 (fallback ref) | 262,144 | 0 | 495.64 | 30.05 | 77.65 | 37 / 51 | 72.5% | `f36d19736431` | ref |
| 27B f16 | 262,144 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | **does not fit**: SYCL0 cannot allocate the 8,192 MiB f16 KV buffer (7,926 MiB usable after 8,294 MiB of weights) |
| **27B f16** | **172,032** | 0 | **496.99** | **26.07** | 89.51 | 37 / 51 | 72.5% | **64/64 MATCH** | **fits** (KV 10,752 + 672 MiB) |
| 27B f16 | 262,144 | 6 (6,144 MiB in RAM) | n/a | n/a | n/a | n/a | n/a | n/a | loads (ready GPU0 14,693 MiB) but the prompt's compute-buffer alloc fails at 49,148 tokens (rc=2): needs h=7-8 or `-ub 256` (next GPU window) |
| Flash-Next q8_0 (fallback ref) | 262,144 | 0 | 131.37 | 14.41 | 190.15 | 41 / 55 | 74.5% | `e083b74b5dce` | ref (no OMP fix in this job) |
| **Flash-Next f16** | **262,144** | 0 | **136.59** | **16.31** | 167.95 | 41 / 53 | 77.4% | **64/64 MATCH** | **fits full native context** (expert cache 14.8 -> 11.2 GiB) |
- **27B**: f16 costs **+15% ms/pass at 49K** (attention reads twice the KV bytes); largest native context with f16 and zero host layers measured so far: **172,032** (estimate ~176K). Full 262,144 needs host KV layers (h >= 7 likely).
- **Flash-Next**: f16 fits the full 262,144 with zero host layers; the smaller expert cache did not cost speed in this pair (both arms are slow runs without `OMP_WAIT_POLICY=active`; noise +-10%).
- Next (after the 04:30-06:20Z production window): f16 + `OMP_WAIT_POLICY=active` as the new Flash-Next baseline; 27B f16 262K with h=7/8 and `-ub 256`; 27B f16 h=0 max context bisect (172K-180K); 233K recall + 194K depth with f16 for the configs that fit.
