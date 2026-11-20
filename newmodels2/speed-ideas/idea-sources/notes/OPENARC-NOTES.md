# OpenArc notes (2026-11-17)

Source: https://github.com/SearchSavior/OpenArc (Apache-2.0). Read: README and the docs pages for performance, models and configuration. Not read: install, commands, API and tool-use pages, the source, issues.

What it is: an inference server for Intel hardware (Arc GPUs, CPU, NPU) built on OpenVINO GenAI, Intel's own runtime. OpenAI-style API. Serves chat models, vision models, embeddings, rerank, Whisper, text-to-speech and image models. Several models can be loaded at once, each pinned to a device (GPU.0, GPU.1, CPU).

Why it matters to us: it is a different engine from llama.cpp, made by the card's maker. It is the most relevant "other engine" for our two Arc B50 cards, more so than vLLM.

| Point | What the docs say | For us |
|---|---|---|
| Model format | OpenVINO IR folders only. No GGUF yet ("experimental GGUF support coming"). Quants are int4 and int8 (names like int4_asym, int8_asym, awq). | Our GGUF files and the Q8/Q4 campaign do not carry over. Each model needs a separate OpenVINO copy, and its quality must be measured again. |
| Speed | No tokens/s or first-token numbers on the pages read. It reports per-request timing and has a benchmark command. | Unknown until we measure. |
| Two cards | Pipeline split across GPU.0 and GPU.1 exists, but the docs say it "has issues and may not work". | Do not count on it. One card per model. |
| Models bigger than a card | GPU + CPU split exists. CPU offload for MoE models is a preview, tested on Qwen3.6-35B-A3B on B580 and B70. | Weaker than llama.cpp here; our RAM and SSD tiering has no match. |
| Prompt cache | Prefix caching and scheduler settings (batching several requests). | Same idea as what we have. |
| Drafting | Draft-model speculative decoding. MTP and DFlash "still validating". | Behind our build, which has MTP today. |
| Extras | Speech, embeddings, rerank, images in one server. | Useful reference for the non-chat services; not B50 engine work. |
| Limits | Latest models need nightly OpenVINO builds. Compiled-model cache grows and is never cleaned. | Maintenance cost. |

Verdict: worth ONE bounded test, not a switch. Take one small model that fits a single card and that we have already measured (gemma-4-E4B or Qwen3.5-4B), get its OpenVINO int8 and int4 copies from the OpenVINO organisation on Hugging Face, run it on GPU1 with the same timing step and the same quality suite, and compare with the llama.cpp SYCL rows in the scorecard. If OpenVINO is clearly faster at equal quality for card-sized models, it becomes a candidate for the fast-reply role only. Big models, MoE models and long context stay on llama.cpp.
