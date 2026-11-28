# prodcheck: vk12429

Image: `ghcr.io/ggml-org/llama.cpp@sha256:2d9c3250035f658f5b3e67ee8d3919dbac0979248bf5a1323998ec376af5d749`

Server args: `--models-preset /config/models.ini --models-max 1 --metrics --kv-offload --cache-type-k f16 --cache-type-v f16 --n-gpu-layers auto --fit on --fit-target 1024 --threads 8 --threads-batch 16 --host 0.0.0.0 --port 8080`

Run 2026-11-17T19:00:06Z to 2026-11-17T19:03:40Z, GPU1 only, router mode, production models.ini copy (ladder/prodcheck/models.ini).

| Check | Result | Notes |
|---|---|---|
| 1 fast model (gemma-4-E4B QAT) loads and answers | PASS | first request incl. load 12.46 s; answer '391' |
| 2 thinking | PASS | default request ok: True; enable_thinking request ok: True; reasoning chars 458 / 458; finish stop / stop |
| 3 vision (mmproj-BF16) | PASS | 'The color of the left half is **red**, and the color of the right half is **blue**.' |
| 4 tool call | PASS | parsed args {"city": "Paris"} |
| 5 long prompt | PASS | 45469 prompt tokens; first token 37.77 s (first visible None s); prefill 1217.3 tok/s; decode 25.31 tok/s |
| 6 model switching | PASS | Qwen3.5-4B-UD-Q8_K_XL ok 40.24s; Qwen3.5-9B-UD-Q4_K_XL ok 71.65s; gemma-4-12b-it-qat-q4_0 ok 14.08s; gemma-4-E4B-it-qat-UD-Q4_K_XL ok 3.28s |

Models listed by the router: Qwen3.5-4B-UD-Q8_K_XL, Qwen3.5-9B-UD-Q4_K_XL, Qwen3.6-35B-A3B-UD-Q4_K_XL, Qwen3.6-35B-A3B-UD-Q4_K_XL-Vulkan, embeddinggemma-2-Q8_0, gemma-4-12b-it-qat-q4_0, gemma-4-26B_q4_0-it, gemma-4-26B_q4_0-it-Vulkan, gemma-4-E4B-it-qat-UD-Q4_K_XL, nomic-embed-text-v1, qwen3-reranker-0.6b-q8_0

Full responses: results.json. Server log: server.log.
