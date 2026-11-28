| Slots | Prompt / wave | Per-slot decode tok/s | Estimated aggregate decode tok/s | Wall tok/s | Exact vs one slot |
|---:|---|---|---:|---:|---|
| 1 | 4096 / 4096-1 | 18.39 | 18.39 | 2.92 | 1/1 |
| 1 | 4096 / 4096-2 | 19.38 | 19.38 | 3.85 | 1/1 |
| 1 | 4096 / 4096-3 | 19.51 | 19.51 | 4.15 | 1/1 |
| 1 | 4096 / 4096-4 | 21.15 | 21.15 | 4.53 | 1/1 |
| 1 | 14336 / 14336-1 | 20.68 | 20.68 | 1.47 | 1/1 |
| 1 | 14336 / 14336-2 | 18.60 | 18.60 | 1.54 | 1/1 |
| 1 | 14336 / 14336-3 | 20.57 | 20.57 | 1.51 | 1/1 |
| 1 | 14336 / 14336-4 | 18.03 | 18.03 | 1.49 | 1/1 |
<!-- flash np=2 4096-1 slot 0 first mismatch 18: 13753 vs 9378 -->
<!-- flash np=2 4096-2 slot 1 first mismatch 11: 3349 vs 1546 -->
| 2 | 4096 / 4096-1 | 4.71, 13.72 | 9.11 | 3.55 | 0/2 |
<!-- flash np=2 4096-3 slot 0 first mismatch 13: 440 vs 11 -->
| 2 | 4096 / 4096-3 | 4.79, 13.18 | 9.41 | 4.64 | 1/2 |
<!-- flash np=2 14336-1 slot 0 first mismatch 60: 15693 vs 21616 -->
<!-- flash np=2 14336-2 slot 1 first mismatch 12: 3349 vs 1248 -->
| 2 | 14336 / 14336-1 | 1.53, 13.88 | 2.96 | 1.49 | 0/2 |
<!-- flash np=2 14336-3 slot 0 first mismatch 13: 11 vs 440 -->
<!-- flash np=2 14336-4 slot 1 first mismatch 39: 2880 vs 381 -->
| 2 | 14336 / 14336-3 | 1.47, 12.59 | 2.86 | 1.48 | 0/2 |
| 2 | 57344 / context-stress | 0.37, 14.75 | 0.16 | 0.08 | 0/0 |
<!-- flash np=4 4096-1 slot 0 first mismatch 18: 13753 vs 9378 -->
<!-- flash np=4 4096-2 slot 1 first mismatch 25: 12654 vs 9017 -->
<!-- flash np=4 4096-3 slot 2 first mismatch 13: 440 vs 11 -->
<!-- flash np=4 4096-4 slot 3 first mismatch 114: 7557 vs 1679 -->
| 4 | 4096 / 4096-1 | 1.60, 2.49, 5.38, 8.39 | 6.10 | 4.07 | 0/4 |
<!-- flash np=4 14336-1 slot 0 first mismatch 27: 3425 vs 11 -->
<!-- flash np=4 14336-2 slot 1 first mismatch 12: 3349 vs 1248 -->
<!-- flash np=4 14336-3 slot 2 first mismatch 57: 12654 vs 4114 -->
<!-- flash np=4 14336-4 slot 3 first mismatch 3: 4114 vs 3766 -->
| 4 | 14336 / 14336-1 | 0.48, 0.71, 1.50, 10.28 | 1.83 | 1.40 | 0/4 |
| 4 | 28672 / context-stress | 0.37, 0.32, 0.29, 16.63 | 0.21 | 0.16 | 0/0 |
