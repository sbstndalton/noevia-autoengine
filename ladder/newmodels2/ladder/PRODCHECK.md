# Production check: which engine image should replace production's Vulkan b11610

Run 2026-11-17, 18:57Z to 20:33Z, on MS02 GPU1 only (/dev/dri/renderD129), port 127.0.0.1:18096, through evalq (jobs 0443aa, 0443ab, 0449aa, 0449ab, 0450zz). Production was not touched.

## Recommendation

Use the SYCL image `autoengine-llama:5f60181-master`. It passed all six checks and is the fastest: on a 48.8K-token prompt the first token arrives in 18.6 s, against 41.6 s on upstream Vulkan 12429. Decode is 37.8 tok/s against 25.3. Production's own build crashed on the same prompt ("device lost").

Args: change only the image. Production's command line and models.ini worked unchanged on both new images. Router mode passed the same args to each model process on all three images.

If SYCL is not wanted, upstream Vulkan `ghcr.io/ggml-org/llama.cpp@sha256:2d9c3250035f658f5b3e67ee8d3919dbac0979248bf5a1323998ec376af5d749` (build 12429) also passed every check, with the same args. It is still a large step up from b11610.

## Results

| Check | SYCL 5f60181 | Vulkan 12429 | Production b11610 (baseline) |
|---|---|---|---|
| 1 gemma-4-E4B QAT loads and answers ("391") | PASS, 2.7 s incl. load | PASS, 11.8 s | PASS, 10.7 s |
| 2 thinking: reasoning and a final answer, finish=stop | PASS (default request and enable_thinking) | PASS | PASS |
| 3 vision, mmproj-BF16, generated red/blue PNG | PASS | PASS | PASS |
| 4 tool call parsed into tool_calls (get_weather, city Paris) | PASS | PASS | PASS |
| 5 long prompt, cold, cache_prompt false | PASS: 48,842 tokens, first token 18.6 s, prefill 2,655 tok/s, decode 37.8 tok/s | PASS: 48,842 tokens, first token 41.6 s, prefill 1,181 tok/s, decode 25.3 tok/s | FAIL: 48,600 target was over context (its tokenizer counted 49,655). At 47,800 target, `ggml_vulkan: device lost` after 338 s. The model process died; the router restarted it for the next request. |
| 6 model switching, E4B to Qwen3.5-4B Q8, Qwen3.5-9B Q4, Gemma 4 12B QAT, back to E4B | PASS (22.5 / 18.3 / 7.4 / 2.1 s incl. load) | PASS (36.4 / 68.9 / 10.6 / 2.8 s) | PASS (35.1 / 69.5 / 12.5 / 3.0 s) |

The first token in check 5 is a reasoning token. Thinking is on for E4B in models.ini, and all 256 output tokens were reasoning (finish=length), so the "first visible answer" time is not measured here. Pass 1 of the two new images (results/prodcheck/pass1/) used a 45,469-token prompt and gave the same picture: SYCL 2,670 tok/s prefill, 38.1 decode; Vulkan 1,217 and 25.3.

## What the args really do (the oddity)

In router mode the command line wins over models.ini. Each model process for E4B was started with `--cache-type-k f16 --cache-type-v f16 --kv-offload`. So:
- `no-kv-offload = true` under `[*]` has no effect. KV is on the GPU for every model, including the CPU-only presets (Qwen3.6-35B-A3B, gemma-4-26B) that set `no-kv-offload = true` themselves.
- The per-model `cache-type-k/v = q8_0` (E4B, Qwen3.5-9B) and `bf16` (Qwen3.5-4B, Gemma 4 12B) are ignored; every model runs f16 KV.

This is the same on all three images, so it does not block the swap. Cleaning it up is a separate, untested change. To keep today's behaviour, delete the dead `no-kv-offload = true` line from `[*]`. Dropping `--kv-offload` or the `--cache-type-*` flags from the command line would change the KV placement and type for every model; test that before doing it.

## Not tested here

- GPU0 (production's card). Only GPU1 was used.
- Quality suites on the new images (the ladder's P1 runs cover SYCL for single models; Vulkan 12429 has only the sanity prompts of VULKAN-FA-TEST.md).
- The embedding, reranker and CPU-offload MoE presets (nomic, embeddinggemma, qwen3-reranker, Qwen3.6-35B, gemma-4-26B and their -Vulkan variants). They were listed by the router but not loaded.
- Long load over hours. Note that the SYCL image is 16.9 GB, against 1.2 GB for the Vulkan images.
- Both Gemma 4 12B loads warn that image_max_tokens is capped to 512 because its ubatch is 512. This is the same on all three images and is not a regression.

## Files

- Runner: `ladder/prodcheck.sh CAND` (sycl, vk12429, base11610) and checks `ladder/prodcheck.py`.
- models.ini copy: `ladder/prodcheck/models.ini`, byte-identical to production's (sha256 2768e68c...). Nothing needed changing for GPU1: the card is chosen by the container's device mapping.
- Results: `ladder/results/prodcheck/<cand>/summary.md`, results.json, server.log, server-config.txt, test-red-blue.png. Pass 1: `ladder/results/prodcheck/pass1/`.

## Follow-up check (prodcheck2): embedding, reranker and CPU-only MoE presets

Run 2026-11-17 23:03Z to 23:06Z on GPU1, jobs 0454aa (SYCL `autoengine-llama:5f60181-master`) and 0454ab (baseline `noevia-embed:b11610-n5`). The runner and setup were the same as above: `ladder/prodcheck.sh CAND prodcheck2`, checks in `ladder/prodcheck2.py`, production's args and the same models.ini copy. Full table: `results/prodcheck2/summary.md`, numbers in `compare.json`.

Verdict: PASS, with no regression against b11610.

- `nomic-embed-text-v1`: dimension 768 on both. Cosine between the SYCL and b11610 vector for each of 5 texts is 0.9989 to 0.9992 (minimum 0.9989). On both images the related pairs score above the unrelated pair. Bread pair 0.804 / 0.808 and cat-kitten 0.604 / 0.604, against cat-revenue 0.273 / 0.271.
- `embeddinggemma-2-Q8_0`: not served as an embedding model on either image. The response is HTTP 501, "does not support embeddings, start it with --embeddings", because its preset has no `embedding = true` (nomic's has). So this is a production config gap, the same on b11610, not an engine regression. Adding `embedding = true` (and a pooling type) to that preset would need its own test.
- `qwen3-reranker-0.6b-q8_0`: no rerank on either image. `/v1/rerank` and `/rerank` both return HTTP 501, "start it with --reranking", because the preset does not turn reranking on. It behaves the same as b11610, so it is not a regression. Production reranks through the separate TEI container (`noevia-inference-rerank-1`), so the score order could not be compared here.
- `Qwen3.6-35B-A3B-UD-Q4_K_XL` (CPU-only, device none): loads on both, in 31.0 s and 18.4 s with the load. The answer is correct (red, green, blue). The text differs by a few words in the second sentence; the meaning is the same. Decode is 14.04 tok/s on SYCL and 13.48 on b11610.
- `gemma-4-26B_q4_0-it` (CPU-only): loads on both, in 19.1 s and 18.8 s. The text is word-for-word the same. Decode is 20.14 tok/s on SYCL and 20.17 on b11610.

The two -Vulkan MoE presets were not tested. They are partly on the GPU, not CPU-only.
