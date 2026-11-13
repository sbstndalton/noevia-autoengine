# MTP verify batches through the SSD sink (branch `vbatch`)

Design: `research/VERIFY-BATCH-PLAN.md` (line numbers there are InferSSD's; the ported files are listed in
`SSD-PORT.md`). Planner crate: `rust/verify-batch` (C ABI `include/verify_batch.h`).

## Images

| tag | commit | contents | status |
|---|---|---|---|
| `autoengine-llama:94068b4-vbatch` | 94068b4 | ssdport fd1c917 + master + the 0-row sink fix below; no verify-batch code yet | built 07:05Z (evalq `0042-0180-ae-build-vbatch-0`, 406 s, rc 0; image sha256:362ca09de754) |

## 0. Fix: 0-row MoE layer under the sink (commit 94068b4, cherry-pickable to ssdport)

GPU validation 018a aborted on the first request at `llama-graph.cpp: GGML_ASSERT(n_tokens >= 1)` in
`build_moe_ffn`. In `build_moe_ffn`, `n_tokens` is `cur->ne[1]`, and the combo graphs crop the last layer to the
ubatch's output rows (`ggml_get_rows(cur, inp_out_ids)`, e.g. `qwen4exp.cpp` `crop_before_nextn`). So a prompt ubatch
without outputs (every prompt chunk except the last) reaches the last MoE layer with 0 rows while `cpu_sink_prefill`
is set. Fix: with the sink active, a 0-row MoE layer returns `ggml_scale(cur, 0)`: an empty tensor of the FFN's
shape, with no sink node and no MUL_MAT_ID over the deferred experts. The sink branch also requires `n_tokens >= 1`.
Other hooks checked: the context hooks see `ubatch.n_tokens`, which is never 0. The prefill read-ahead planned by
layer n-2 for the cropped layer n-1 is dropped by the next call's `lookahead_handover` (planned layer mismatch).
Expected after the fix: prompt chunks run to completion. `[kimi_cpu_prefill_layer]` and `[kimi_cpu_prefill_sources]`
lines appear for layers with at least one row only, so the last layer is absent for chunks without outputs.
