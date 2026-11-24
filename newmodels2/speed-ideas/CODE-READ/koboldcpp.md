# koboldcpp (LostRuins/koboldcpp, commit 2026-11-22) — code read 2026-11-23
Clone: .../code-read/koboldcpp. kcpp_src/gpttype_adapter.cpp (9557 lines) wraps upstream llama.cpp; most "features" are server policy.

## M1. Tiled CPU matmul (`ggml/src/ggml-cpu/tiled/tiled.cpp`, `tiled-kernel.cpp` 714)
256x256 weight tile unpacked to uint8 + src1 q8_K tile, 16x16 microtile, `bsums` min-correction, per-thread 512 KB workspace. OUR TREE ALREADY CONTAINS IT and is AHEAD: diff vs koboldcpp HEAD is 47 lines, all ours: `tiled_madd_add_i16_avx2` using `_mm256_dpwssd_avx_epi32` (AVX-VNNI) and a dpbusd horizontal sum. Nothing to port; if kobold later adds a 256-bit VNNI path, re-diff.

## M2. MTP draft-mismatch recovery by recurrent-state checkpoint (`gpttype_adapter.cpp` l.1195-1235, l.4006 `mtp_uses_spec_checkpoint`)
When `common_context_can_seq_rm == FULL` (no partial rollback), before each verify batch it saves `common_prompt_checkpoint` (`update_tgt(... LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)` and the draft ctx state) and restores on mismatch. Ours: `n_rs_seq` rollback buffers in `src/llama-context.cpp:228` (partial recurrent rollback, cheaper than a checkpoint copy). We are ahead; skip.

## M3. Context shift / fast-forward / smartcontext (`DoContextShifting` l.2922, `ContextRewind` l.826, `smartcontext` vector)
Shifting removes a middle span of KV and re-rotates; for hybrid GDN/recurrent models kobold itself disables it (l.3839: recurrent/hybrid with fastforward+contextshift -> warning). Not exact for us (priority #1 is native 262,144 without YaRN, no shifting). Fast-forward = longest-common-prefix reuse = our slot prefix reuse. Skip.

## M4. Draft types: kobold auto-detects MTP/DSpark/DFlash draft GGUFs (`speculative_draft_type_from_model` l.277) and uses upstream `common/speculative.cpp` — same code as ours. Nothing new.

## Verdict: no mechanism to port. (3627-line `common/speculative.cpp` and `llama-kv-cache-dsv4.cpp` are upstream-equivalent.)
