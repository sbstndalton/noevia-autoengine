# SenseNova Loop MTP path: fork (OpenSenseNova/llama.cpp 24ea7bb) vs our engine (5f60181 + branch sensenova-loop 0452c3ce)

2026-11-19, B50 SenseNova MTP agent. Fork clone: agents/newmodels2/sensenova/fork-src. Engine: wt/sensenova-loop/engine/llama.

## What the fork's MTP commit (40de778..24ea7bb) changes in src/
`git diff --stat 40de778 24ea7bb` touches only two engine files (the rest is conversion/, gguf-py/, docs/, tests/):

| fork change | file | in our branch? |
|---|---|---|
| `mtp_on_hybrid_qwen` includes LLM_ARCH_SENSENOVA_LOOP (MTP context gets a plain attention KV cache for the MTP block, not the hybrid wrapper) | src/llama-model.cpp create_memory | yes (line ~3492) |
| load_arch_hparams accepts `n_layer_nextn <= 1` (was `!= 0` refused) | models/sensenova-loop.cpp | yes |
| MTP block must be a full-attention layer (`is_recr(n_layer)` refused) | models/sensenova-loop.cpp | yes |
| hc_* router tensors created with `nextn_flags(ml).trunk` flags, F32 check skips null | models/sensenova-loop.cpp | yes |
| build_arch_graph: LLM_GRAPH_TYPE_DECODER_MTP -> `llama_model_qwen35::graph_mtp` | models/sensenova-loop.cpp | yes |

`diff <(git show 24ea7bb:src/models/sensenova-loop.cpp) ours`: only our additions (LLAMA_SENSENOVA_MHC_REF switch and the
stacked-delta mHC Sinkhorn). The MTP-relevant code is identical.

## Arch commit (9214bdb..40de778) pieces the MTP path depends on
All present: graph_max_nodes branch for SENSENOVA_LOOP (ours keeps the n_tokens*40 floor), hybrid memory filters
(`il < n_layer()`, so the MTP block is out of the trunk caches), IMROPE rope type, hparams loop/mHC fields, the
qwen35 graph_base split (sensenova graph calls graph_base::build_output, which sets res->t_h_nextn, the row the MTP
head reads), `crop_before_nextn` on the last trunk layer.

## The shared MTP machinery (same code serves qwen35 and sensenova_loop)
| area | fork (upstream 9214bdb) | ours (5f60181) | matters for SenseNova? |
|---|---|---|---|
| src/llama-batch.cpp | - | identical | no |
| src/llama-memory-hybrid.cpp | - | identical | no |
| src/llama-memory-recurrent.cpp find_slot | warns on non-consecutive pos only if n_pos == 1 | warns always | log line only |
| src/llama-kv-cache.cpp | seq_rm via cells.seq_rm(seq,p0,p1); set_input_relative_pos | per-cell loop; no relative pos | no (same result; relative pos is another arch) |
| models/qwen35.cpp graph_mtp | tok_embd branch on ubatch.token | ggml_build_forward_select (graph reuse), optional trimmed head (LLAMA_MTP_DRAFT_VOCAB) | same math |
| models/qwen35.cpp fused qkv_gate / beta_alpha | TENSOR_SKIP_IF_VIRTUAL, separate_flags | TENSOR_NOT_REQUIRED (ported in 0452c3ce) | no (we load the GGUF directly) |
| common/speculative.cpp draft-mtp driver | upstream | AE: device h rows (llama_set_embeddings_nextn_dev / llama_set_embd_state_src), same 3 modes (shared mem / chained heads / single head) | single trained head path, same as qwen35 |
| src/llama-context.cpp | upstream | AE: verify batches up to AE_VERIFY_MAX (4) in one ubatch, h_nextn device buffer, InferSSD hooks | arch-independent |
| tools/server | upstream | AE (image's own binary, 5f60181-master) | arch-independent; MTP is detected from blk.(block_count-1).nextn.eh_proj |

## Arch gates in our engine that list QWEN35 but not SENSENOVA_LOOP
- **src/llama-arch.cpp llm_arch_supports_rs_rollback (MTP-relevant, missing in the fork too).** draft-mtp asks for
  n_rs_seq = n-max recurrent snapshots (common.h need_n_rs_seq); llama_context clamps it to 0 for archs not in this
  list. With 0, the server's seq_rm type is FULL-checkpoint: every speculative step copies the recurrent state of all
  42 linear-attention executions to a host checkpoint (ckpt.update_tgt), and every partly rejected draft restores it
  and replays the accepted tokens through the trunk (a second ~86 ms decode). The loop graph's linear layers are the
  qwen35 builders (build_conv_state / build_rs / build_recurrent_attn), which already write per-token snapshots per
  executed layer, so adding the arch is the whole fix. PORTED (ours): commit 9062473e, image 5f60181-sensenova-c.
- llama-model.cpp ~2179: MTP draft head trim (LLAMA_MTP_DRAFT_VOCAB, default unset). Optional speed knob only; the head
  is ~2 ms of an ~86 ms token here (decode is op-launch bound, not bandwidth bound). Not needed for MTP to work.
- llama-model.cpp ~695/886/920 (tensor-split segment granularity for fused Q-gate tensors): tensor split only; the
  SenseNova confs use -sm layer. Not MTP.
- llama-model.cpp ~2442 (prism.hadamard allow-list): no Hadamard keys in the SenseNova files. Not MTP.
- llama-context.cpp ~3534 (node budget): SENSENOVA_LOOP has its own, larger branch above it.

## Verdict
One gap, ours and the fork's alike: the rs-rollback arch list (above), ported as 9062473e. Otherwise nothing the fork
needs for MTP is missing from branch sensenova-loop: the previous agent's port (12fa84c2) already
carried both src/ hunks of 24ea7bb, and the rest of the MTP path is the generic qwen35 machinery that our engine runs
(27B qwen35 MTP 2 = 26.4 tok/s). Image b has never been run with --spec-type (0594/0598 are still queued), so whether
MTP works and how fast is measured in evalq 0593a (image c) and 0593b (image b), MTP off vs n-max 1/2/3. See RESULT.md.
