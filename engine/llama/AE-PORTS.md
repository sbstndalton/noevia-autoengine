# AE ports onto the combo llama.cpp tree

Base: wt-combo at 59945a57a9812d6d987e386ad58f7cfc058f4b62 (MIT, llama.cpp).

## PR #31037 - trimmed MTP draft output head
- Files: src/llama-model.cpp, src/llama-model.h, src/models/qwen35.cpp, src/models/qwen35moe.cpp (moe extension is ours, not in the PR).
- Switch: env `LLAMA_MTP_DRAFT_VOCAB=<K>` (keep first K token-id rows of the MTP head; unset = off, the PR default).
  Optional `LLAMA_MTP_DRAFT_TYPE=<ggml type, e.g. q4_K>` requantizes the kept rows.
- GPU verify: model-load log line `MTP draft head trimmed to K of N tokens` (and `MTP draft head requantized from A to B`). Absent when switch is unset.

## PR #31415 - MTP graph reallocation fix
- Files: src/models/qwen35.cpp (graph_mtp token/embd input via ggml_build_forward_select + ggml_build_forward_order). Not applied to qwen35moe.cpp (code differs, no hadamard path).
- Switch: none (unconditional fix).
- GPU verify: no per-step graph reallocation/"graph splits" churn in MTP draft decode; no log line of its own.

Status: compile-checked only (llama-server, SYCL bmg_g21); never run on GPU.
