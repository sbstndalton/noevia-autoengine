# Live test 27b @ 20261114T003825Z

Base `http://127.0.0.1:18302`, ctx check 32768, needles 1. Overall: **PASS**

| check | value | threshold | status |
|---|---|---|---|
| decode @4K | -  | >= 20.0 t/s | SKIP |
| decode short | -  | >= 21.0 t/s | SKIP |
| warm TTFT (chat turns 2-8, median) | -  | <= 2.0 s | SKIP |
| tool call well-formed + follow-up | -  | == True | SKIP |
| chat history recall (turn 8) | -  | == True | SKIP |
| needles @32K (1 needle) | 1  | >= 1 | PASS |
| decode @32K (info; threshold is for 128K) | 25.58 t/s | - | INFO |
| crashes | 0  | == 0 | PASS |
| MemAvailable minimum | 41.08 GB | >= 18.0 GB | PASS |
| VRAM headroom >= 0.4 GiB/card | -  | 0.4 GiB | MANUAL |

## MemAvailable (GB) before / after each check

- needles: 41.4 -> 41.1
