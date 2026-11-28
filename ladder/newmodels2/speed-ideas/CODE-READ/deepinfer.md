# deepinfer (deepseek-ai/deepinfer, Python + CUDA/Ascend, DeepSeek-V4 engine) — code read 2026-11-23
Clone: .../code-read/deepinfer. Multi-GPU/EP/Hopper oriented; very little transfers. Read: `csrc/engine/mtp_varlen.hpp` (275 lines), `tilelang_ops/schedule_mtp_varlen.py`, `layers/mtp_info_pool.py`, test dirs.

## M1. Throughput-optimal variable MTP draft length (`mtp_varlen.hpp` `MtpVarlenScheduler::schedule`)
1. Inputs per sequence: draft tokens with per-position accept-rate estimates produced by the MTP head's CONFIDENCE output (`accept_rates`, previous round `prev_accept_rates`); an offline `_decode_perf_curve` (batch rows -> forward ms), online `ForwardRuntimeEstimator` (median-of-medians slope vs graph size, window 9) and `SamplerRuntimeEstimator` (median sampler ms by num_seqs). It sorts all draft positions by accept rate descending and adds them one by one: cur_expected += rate, cur_bsz += 1, time = baseline(graph_size(cur_bsz)) + slope*graph + sampler; picks the row count with best expected tokens / ms; then hands the extra rows to the highest-rate positions (seqlens_q). Rates from round N-2 choose the total, N-1 distribute (asynchronous "ZOS" schedule: next step is scheduled before the previous result is on the host; GPU corrects seqlen_q).
2. Ours: `--spec-draft-p-min` threshold (confidence head), fixed n_max; no cost curve. Same idea as MTPLX CostModelDepthPolicy and sfnx plan_rows; implement ONE (MTPLX version, simplest, single sequence). Port S-M. EXACT.
3. Source number: not stated in code.
4. Screen: see MTPLX.md M2.

## M2. Batch-invariant tests (`tests/models/test_batch_invariant.py`, `test_ve_batch_invariant.py`)
Test pattern: logits of a request alone == logits inside any batch. We already pursue this (speed-ideas-4 `GGML_SYCL_DNN_DETERMINISTIC`, 6/6 plain vs MTP exact). No code to take except the test shape; our 96/96 token check is the equivalent.

## M3. Not transferable: DeepEP/DeepGEMM userbuffers (`parallel_utils/userbuffer.py`, NVLink symmetric memory), EPLB, Ascend ops, tilelang kernels.
