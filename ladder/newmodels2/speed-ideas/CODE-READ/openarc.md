# CODE-READ: OpenArc (SearchSavior/OpenArc @ f13da14, Python server on OpenVINO GenAI / Optimum-Intel)
Read: src/engine/ov_genai/llm.py (pipeline load, draft model, scheduler config, perf metrics), src/engine/ov_genai/utils.py extract_scheduler_config_from_loader, file inventory (178 files: server routes, CLI, TTS/ASR wrappers, demos).
There are NO kernels, NO Intel/XMX code, NO MoE/expert code in this repo: it configures openvino_genai.LLMPipeline / ContinuousBatchingPipeline.
Clone: /srv/noevia-models/b50-scratch/code-read/openarc.

## Q1. What the code actually does for speed
 - Speculative decoding = openvino_genai.draft_model(path, device) passed as pipeline kwarg; num_assistant_tokens or assistant_confidence_threshold per request (llm.py 242-345). Small separate draft model; no MTP head, no DFlash.
 - SchedulerConfig passthrough (cache_size, dynamic_split_fuse, prefix caching, use_cache_eviction etc. via generate_ov_scheduler_config) only for the continuous-batching (non-SDPA) backend.
 - prefill_metrics(): reports prefix_cache_hit_tokens (OpenVINO's prefix cache), new_input_tokens, prefill throughput.
 - Everything else (tokenizer, TTS Kokoro/Qwen3-TTS, ASR Whisper/Qwen3-ASR, diffusion) is serving glue.
## Q2. Ours / verdict
 We have: draft-mtp (model's own head, 65-78 % accept), ngram, prefix/ctx checkpoints (--cache-ram, 149.6 MiB GDN checkpoints, 31K slot restore 67.7 s -> 1.9 s). OpenVINO prefix caching = the same idea as our checkpoint reuse (IDEAS-MATRIX #5, still unverified at 49K with MTP).
 Nothing portable at code level; OpenVINO GPU plugin kernels are closed/JIT inside OpenVINO, not in this repo.
## RANKED TOP-5 (OpenArc)
1. none (code-level conclusion: wrapper only). Keep IDEAS-MATRIX row 18 "N/A".
2. Reminder (not from OpenArc): run the shared-prefix checkpoint A/B at 49K (matrix #5) - that is the feature OpenArc exposes to users via prefix_cache_hit_tokens.
