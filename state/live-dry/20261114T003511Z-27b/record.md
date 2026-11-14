# Live test 27b @ 20261114T003511Z

Base `http://127.0.0.1:18302`, ctx check 32768, needles 1. Overall: **PASS**

| check | value | threshold | status |
|---|---|---|---|
| decode @4K | 20.99 t/s | >= 20.0 t/s | PASS |
| decode short | 21.96 t/s | >= 21.0 t/s | PASS |
| warm TTFT (chat turns 2-8, median) | 0.59 s | <= 2.0 s | PASS |
| tool call well-formed + follow-up | True  | == True | PASS |
| chat history recall (turn 8) | True  | == True | PASS |
| needles @32K (1 needle) | 1  | >= 1 | PASS |
| decode @32K (info; threshold is for 128K) | 25.27 t/s | - | INFO |
| crashes | 0  | == 0 | PASS |
| MemAvailable minimum | 41.22 GB | >= 18.0 GB | PASS |
| VRAM headroom >= 0.4 GiB/card | -  | 0.4 GiB | MANUAL |

## MemAvailable (GB) before / after each check

- chat: 49.0 -> 45.5
- speed: 45.5 -> 42.2
- tools: 42.2 -> 41.2
- needles: 41.2 -> 41.4
