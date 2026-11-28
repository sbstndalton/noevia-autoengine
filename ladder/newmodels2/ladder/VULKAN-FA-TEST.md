# Vulkan prompt-processing test: production build against a newer upstream build

Run 2026-11-17, 09:30Z to 10:03Z, on MS02 GPU1 only (test card, /dev/dri/renderD129). Production was not touched and stayed healthy.

Question: does a newer llama.cpp Vulkan build (with the Intel FA prefill kernel, upstream PR 29357, commit a963f65) process prompts faster for production's model?

## Verdict

Yes, by a lot. With the same flags production uses today, the newer build processes prompts 3.7 times faster at 1K tokens, 9.4 times faster at 4K and 25 times faster at 14K. The wait for the first word of a 14K-token prompt drops from 195 s to 8 s. Decode speed is unchanged (about 43 / 41 / 36 tokens/s at 1K / 4K / 14K on both builds).

The gain comes from the new build, not from a larger batch. On the old build, changing -ub (512, 1024, 2048) changes nothing. On the new build, -ub 512 and -ub 1024 are the best; -ub 2048 is 7% slower at 14K and -ub 4096 is 20% slower. The community tip "use -ub 2048 or 4096 with -b 8192" does not hold on this card and model.

The old build gets slower as the prompt grows (603, 238, then 75 tokens/s). The new build stays near 1,850 to 2,270 tokens/s.

Limit of the claim: the two builds are 819 commits apart. This test shows the new build is faster. It does not prove that PR 29357 alone is the cause, though the pattern (slow-down that grows with prompt length, gone in the new build) fits a flash-attention prefill fix.

## Results

Medians of 3 cold requests per prompt size (cache_prompt false, temperature 0). Model file: `models/gemma-4-E4B-it-qat-UD-Q4_K_XL/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`. Context 32768, f16 KV, flash attention on, thinking off, all layers on GPU1. The model does not think here, so "first token" is the first visible answer token.

| Row | Image | Batch flags | First token s (1K / 4K / 14K) | Prompt processing tok/s (1K / 4K / 14K) | Decode tok/s (1K / 4K / 14K) | Job | Result |
|---|---|---|---|---|---|---|---|
| A | production b11610 | -ub 512 -b 2048 | 1.72 / 17.31 / 193.91 | 603 / 238 / 75 | 44.4 / 42.5 / 36.0 | 0418a | ok |
| A2 | production b11610 | -ub 1024 -b 2048 (production's real setting) | 1.66 / 17.29 / 194.82 | 621 / 238 / 75 | 43.4 / 41.0 / 35.3 | 0418c | ok |
| B | production b11610 | -ub 2048 -b 8192 | 1.66 / 17.28 / failed | 620 / 238 / failed | 43.4 / 39.3 / failed | 0418e | FAILED at 14K: Vulkan "device lost" |
| C | upstream b12429 | -ub 512 -b 2048 | 0.49 / 1.93 / 8.15 | 2150 / 2178 / 1824 | 43.5 / 42.1 / 36.4 | 0418b | ok |
| C2 | upstream b12429 | -ub 1024 -b 2048 | 0.46 / 1.88 / 8.00 | 2267 / 2229 / 1862 | 43.2 / 41.3 / 35.9 | 0418d | ok |
| D | upstream b12429 | -ub 2048 -b 8192 | 0.46 / 2.06 / 8.63 | 2270 / 2021 / 1725 | 43.5 / 39.8 / 34.7 | 0418f | ok |
| E | upstream b12429 | -ub 4096 -b 8192 | 0.46 / 2.46 / 9.93 | 2276 / 1686 / 1490 | 43.9 / 38.5 / 33.5 | 0418g | ok |

Actual prompt sizes: 1005, 4103 and 14500 tokens. Rows A2 and C2 were added because production does not run -ub 512 for this model: its live server was started with `--ubatch-size 1024 --batch-size 2048 --cache-type-k f16 --cache-type-v f16 --flash-attn on --kv-offload` (read from the production log; models.ini says ubatch-size 1024 for this model). C2 against A2 is the like-for-like comparison.

SYCL comparison: not run here. The ladder job for the same file on the SYCL image (`ladder-gemma4-e4b-qat-q4`, timing job 0438) is already queued and will give that row. For scale, the non-QAT gemma-4-E4B Q8 on SYCL measured about 3,000 to 3,350 tokens/s prompt processing and 29 to 31 tokens/s decode (jobs 0415 to 0417).

## What failed

- Row B (production build, -ub 2048 -b 8192): the 1K and 4K sizes ran, then the first 14K request died after about three minutes with `ggml_vulkan: device lost on Vulkan0` / `vk::Device::waitForFences: ErrorDeviceLost`. So the larger batch is not only useless on the production build, it is unsafe there. GPU1 recovered by itself: the next two jobs (D, E) ran clean.
- Nothing else failed. No capped requests, no errors, cache_n 0 on every request.

## Answer sanity

Three fixed prompts at temperature 0 (17*23, why the sky is blue, an is_prime function): all seven runs gave the same sensible answers ("391", Rayleigh scattering, correct code). The nine timing prompts: the new build's answers are word-for-word the same as production's on 8 of 9 prompts (C: 9 of 9). The one that differs is a 4K prompt where the answer has the same content in slightly different words (text similarity 0.76); the production build itself shows the same kind of difference between its own -ub settings. No wild differences, no errors on the new image.

## Images

- Production (unchanged): `noevia-embed:b11610-n5`, digest `sha256:d64043576ad8fb29170563c769a997dbc1b9928f0d4a127fb9e4a9706ccb475b` (the same digest as an upstream ghcr.io/ggml-org/llama.cpp image). llama.cpp build 11610, commit 091b6a7fc.
- New: `ghcr.io/ggml-org/llama.cpp:server-vulkan`, pulled 2026-11-17, pinned in the confs as `ghcr.io/ggml-org/llama.cpp@sha256:2d9c3250035f658f5b3e67ee8d3919dbac0979248bf5a1323998ec376af5d749`. llama.cpp build 12429, commit 9fba51d2c (2026-11-15). GitHub compare: 98 commits ahead of a963f65 and 0 behind, so it contains the FA kernel. Nothing was built on MS02. Binary path `/app/llama-server`, same as production; every flag the harness passes was accepted. `--list-devices` on GPU1: `Vulkan0: Intel(R) Arc(tm) Pro B50 Graphics (BMG G21) (16303 MiB)`.

## Exact flags

`docker run -d --device /dev/dri/renderD129 --group-add <render> -p 127.0.0.1:18095:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server <image> -m /m/<file> --alias <conf> -ngl 99 -fa on -ub 1024 -np 1 -c 32768 --jinja --reasoning off --metrics --no-webui --host 0.0.0.0 --port 8080 <batch flags> -ctk f16 -ctv f16`

The batch flags come last, so they override the `-ub 1024` earlier in the line.

## How it was run

- Confs: `~/noevia-work/evals/models/ladder-vkprod-{a-old-ub512,a2-old-ub1024,b-old-ub2048,c-new-ub512,c2-new-ub1024,d-new-ub2048,e-new-ub4096}.conf`.
- Runner: `ladder/vkprod-timing.sh` (new). It starts the server exactly as the `timing` step of `run-step.sh` does and runs the same `stream-timing.py`. It differs in two ways: it does not need a passed smoke (it sends three sanity prompts and keeps every full answer instead), and it never touches `queue/PAUSE`. `run-step.sh` and `bin/run-model.sh` were not edited.
- Jobs 0418a to 0418g through evalq, placed ahead of the queued quality runs. Nothing was interrupted: the queue was idle for the backup window, the jobs started at 09:30Z and the ladder continued with 0419 at 10:03Z. The two production-build jobs that finished took 11 minutes each (their estimate was 10) because of the slow 14K prompts.
- Results: `ladder/results/timing/ladder-vkprod-*/` (results.json, summary.md, sanity.json, server.log, props.json).

## What a production change would consist of

This test changed nothing in production. A change needs the owner's yes and belongs to the production team.

- Image: move `noevia-inference-llama-1` from `noevia-embed:b11610-n5` to an image built from upstream build 12429 or later (the tested digest is above). The embed container uses the same image tag and would need its own decision.
- Flags: none. Keep `ubatch-size = 1024` and `batch-size = 2048` for this model. Do not raise them.
- Not tested here, so to check before a switch: router mode with models.ini, thinking on, the vision projector, 49152 context with `--fit on` and `--n-gpu-layers auto`, the other models in models.ini (Qwen3.5, Gemma 4 12B, the MoE Vulkan presets), quality suite scores on the new build, and whether the device-lost failure of row B can still happen on the new build under long load.
