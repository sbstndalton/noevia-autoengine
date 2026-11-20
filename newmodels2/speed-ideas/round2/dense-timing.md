| Config / run | Prompt | Prefill tok/s | Decode tok/s | Draft accepted | Exact vs base | Paired decode vs base |
|---|---:|---:|---:|---:|---:|---|
| dense-f16-d2/timing-first | 4096 | 406.81 | 25.61 | 171/226 | 1/3 | +99.5%, +85.7%, +118.1% |
| dense-f16-d2/timing-first | 14336 | 397.75 | 22.49 | 164/240 | 2/3 | +84.2%, +90.0%, +77.0% |
| dense-f16-plain/timing-first | 4096 | 427.14 | 12.53 | 0/0 | 2/3 | -1.6%, -1.6%, -1.5% |
| dense-f16-plain/timing-first | 14336 | 416.82 | 11.49 | 0/0 | 1/3 | -5.3%, -5.2%, -4.8% |
| dense-q8-d1/timing-first | 4096 | 408.59 | 21.27 | 132/152 | 1/3 | +65.7%, +62.8%, +70.2% |
| dense-q8-d1/timing-first | 14336 | 396.91 | 19.32 | 128/156 | 0/3 | +65.3%, +59.5%, +60.5% |
| dense-q8-d2/timing-first | 4096 | 408.88 | 25.55 | 167/234 | 2/3 | +105.6%, +77.9%, +101.8% |
| dense-q8-d2/timing-first | 14336 | 397.91 | 22.51 | 163/242 | 2/3 | +95.5%, +82.0%, +87.2% |
| dense-q8-no-proposals/timing-first | 4096 | 407.95 | 11.66 | 0/0 | 1/3 | -8.5%, -8.4%, -8.3% |
| dense-q8-no-proposals/timing-first | 14336 | 396.49 | 11.09 | 0/0 | 3/3 | -9.0%, -8.4%, -8.2% |
| dense-q8-plain/timing-first | 4096 | 429.37 | 12.74 | 0/0 | 3/3 | +0.0%, +0.0%, +0.0% |
| dense-q8-plain/timing-first | 14336 | 418.09 | 12.11 | 0/0 | 3/3 | +0.0%, +0.0%, +0.0% |
| dense-q8-plain/timing-repeat | 4096 | 421.51 | 12.56 | 0/0 | 2/3 | -1.5%, -1.4%, -1.2% |
| dense-q8-plain/timing-repeat | 14336 | 411.44 | 12.00 | 0/0 | 3/3 | -1.2%, -0.9%, -0.5% |
