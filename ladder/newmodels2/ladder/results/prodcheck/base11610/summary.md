# prodcheck: base11610

Image: `noevia-embed:b11610-n5`

Server args: `--models-preset /config/models.ini --models-max 1 --metrics --kv-offload --cache-type-k f16 --cache-type-v f16 --n-gpu-layers auto --fit on --fit-target 1024 --threads 8 --threads-batch 16 --host 0.0.0.0 --port 8080`

Run 2026-11-17T20:21:07Z to 2026-11-17T20:32:33Z, GPU1 only, router mode, production models.ini copy (ladder/prodcheck/models.ini).

| Check | Result | Notes |
|---|---|---|
| 1 fast model (gemma-4-E4B QAT) loads and answers | PASS | first request incl. load 10.65 s; answer '391' |
| 2 thinking | PASS | default request ok: True; enable_thinking request ok: True; reasoning chars 458 / 458; finish stop / stop |
| 3 vision (mmproj-BF16) | PASS | 'The color of the left half is **red**, and the color of the right half is **blue**.' |
| 4 tool call | PASS | parsed args {"city": "Paris"} |
| 5 long prompt | FAIL | None prompt tokens; first token None s (first visible None s); prefill None tok/s; decode None tok/s |
| 6 model switching | PASS | Qwen3.5-4B-UD-Q8_K_XL ok 35.1s; Qwen3.5-9B-UD-Q4_K_XL ok 69.47s; gemma-4-12b-it-qat-q4_0 ok 12.5s; gemma-4-E4B-it-qat-UD-Q4_K_XL ok 3.0s |

Models listed by the router: Qwen3.5-4B-UD-Q8_K_XL, Qwen3.5-9B-UD-Q4_K_XL, Qwen3.6-35B-A3B-UD-Q4_K_XL, Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan, embeddinggemma-2-Q8_0, gemma-4-12b-it-qat-q4_0, gemma-4-26B_q4_0-it, gemma-4-26B_q4_0-it-Vulkan, gemma-4-E4B-it-qat-UD-Q4_K_XL, nomic-embed-text-v1, qwen3-reranker-0.6b-q8_0

Full responses: results.json. Server log: server.log.
