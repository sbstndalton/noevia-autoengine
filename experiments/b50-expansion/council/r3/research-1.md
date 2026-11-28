# Council r3, quick researcher 1 (Sonnet): other engines and papers

Method and limits: about 10 web searches (search summaries only, no page fetches, no GitHub PR bodies) plus read-only greps of the fork
(`autoengine/engine/llama`). I ran nothing and touched no GPU. Claims from search snippets are marked (unverified). Skipped: everything in
r1/r2 research and VERIFIED-PLANs (ik graph split, atomic-counter MoE GEMM, stream-loading prefill, per-expert CPU barriers, DALI,
ik _R4, HybriMoE, DraftExpert, SP-MoE, KT AVX2, Hadamard KV, MXFP4 PR 29809) and what the fork already has.
Nothing new from SGLang, mistral.rs, OpenVINO. IPEX-LLM is archived (r2 note).
Already in the fork, so NOT findings (checked by grep): oneDNN SDPA flash-attention for Battlemage incl. `GGML_SYCL_FA_ONEDNN_MAX_KV`
(upstream PR 25222, fattn-onednn.cpp:72; the scale is a device buffer, so the upstream use-after-return fix does not apply),
GDN partial-rollback snapshots (`n_rs_seq` in llama-memory-recurrent.h:74), `-sm tensor` (upstream 24152 is in the b50-lead inbox),
reorder for Q4_0/IQ3/Q8_0 MoE, suffix-drafter idea (plan S3.2).

## 1. Upstream SYCL "improve MoE prefill throughput" (llama.cpp PR #23142, release b9291)
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9291 (PR number and title seen there; diff not read). Licence: MIT.
- What it gives: the release note says `k_copy_src1_to_contiguous` now uses a precomputed contiguous mapping so each expert's rows sit in one
  slice with known start/end. Our fork still has the old kernel (ggml-sycl.cpp:5694, one work-group per routed row, indexed through
  `row_mapping[src1_row]`). Targets Flash-Next GPU-resident-expert prefill (MUL_MAT_ID gather/scatter), lossless by construction (a copy).
  Benchmark numbers: none found (unverified).
- Port: small. Read the PR diff, cherry-pick or re-implement the mapping build; check it composes with our `GGML_SYCL_MOE_IQ_REORDER` path.
  Gate: op test `MUL_MAT_ID` bit-identical, then a prefill-only A/B on Flash-Next.

## 2. Upstream fix: SYCL use-after-free with async memcpy in MoE prefill (PR #24676, release b9674)
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9674. Licence: MIT.
- What it gives: correctness, not speed. We rely on `tensor_set_async` and per-ubatch expert upload (r2 finding 2), and Flash-Next is
  "not bit-reproducible even on an identical config" (lead STATUS 06:10Z). A host buffer freed before the async copy finishes is one
  plausible cause of run-to-run drift; worth ruling out first.
- Port: tiny (read the 1-file diff, compare with our upload path). Caveat: I did not read the diff, so the link to our drift is a hypothesis.

## 3. Upstream reordered Q4_K / Q5_K / Q6_K for SYCL MUL_MAT_ID (PR #24452, release b9664)
- Source: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9664. Licence: MIT.
- What it gives: reorder MoE GEMV beyond our Q4_0/IQ3/Q8_0 set, with a clean fallback instead of an abort. Useful only if any Flash-Next
  tensors (shared experts, mixed-quant layers) are Q4_K/Q5_K/Q6_K and still take the generic AoS path: check the GGUF tensor-type table
  first (header-only). Also a model for backlog U1 (IQ4_XS/IQ4_NL not on reorder MMVQ, ~19 % of 27B bytes).
- Port: small to medium; the fork's reorder switches are per-type env flags (`g_ggml_sycl_moe_*_reorder`, ggml-sycl.cpp:115-116), so a K-quant flag follows the same pattern, default off.

## 4. Baseten: suffix automaton stacked on an MTP drafter, as a measured recipe
- Source: https://www.baseten.co/blog/boosting-mtp-acceptance-rates-in-tensorrt-llm/ (vendor blog); SuffixDecoding https://neurips.cc/virtual/2025/poster/115453; independent study https://www.themoonlight.io/en/review/an-empirical-study-of-speculative-decoding-on-software-engineering-tasks (review page, unverified). Licence: Arctic Inference (Snowflake) is Apache-2.0 (unverified); ideas only for the rest.
- What it gives: adds numbers to plan S3.2 (not a new idea): Baseten reports up to +40 % throughput vs MTP alone on agentic coding traffic;
  the SE study finds model-free drafting gives ~1.3x on average, 2.27x on code repair, little on fresh code, and warns that looping agent
  traces inflate acceptance. Arctic quotes ~20 microseconds per speculated token on CPU, so it should not steal decode time from the CPU experts.
  Practical rule from these sources: use the suffix draft only when its match length is long, otherwise fall through to MTP.
- Port: medium, Rust policy outside the C++ (a suffix automaton over the prompt plus accepted output, feeding the existing verify batch).
  Gate: greedy-identical, measured on QA-named agentic traces only.

## 5. Speculating Experts: next-layer expert speculation from the current hidden state (arXiv 2603.19289, March 2026)
- Source: https://arxiv.org/abs/2603.19289 (via https://www.alphaxiv.org/abs/2603.19289). Licence: the HTML page is CC BY-NC-SA 4.0, ideas only.
- What it gives: reports 5-14 % lower TPOT than on-demand CPU expert loading on Qwen3-30B-A3B; transfers were 84-88 % of TPOT there
  (unverified). Overlaps our backlog item (router-based next-layer predictor, 63 % catch vs 23 % fixed hot set) and b50-prefetch;
  our SSD note says only ~58 MB/token comes from SSD when warm, so the ceiling for us is small. Treat as a cross-check of b50-prefetch,
  not a new project.
- Port: small to medium, planner plus one extra host GEMV per layer.

## 6. DASC: compress GDN state checkpoints for hybrid linear-attention serving (arXiv, Aug 2026)
- Source: via https://www.emergentmind.com/papers/2608.30386 (secondary; arXiv id unverified). Licence: paper only.
- What it gives: our 27B is hybrid (GDN plus a few full-attention layers). Snapshots for rollback and a prompt/prefix cache hold full
  recurrent states; DASC packs only long-retention state units, from the weights. Would cut memory per cached prefix and per rollback slot
  (`n_rs_seq` widens the state tensors by 1 + n_rs_seq groups). Not lossless by default (it drops short-horizon units), so it needs a quality gate. Memory-only, no speed claim.
- Port: hard, research-grade, low priority; only if prefix-cache memory becomes a limit.

## 7. KVBuffer: IO-aware serving for linear attention (SGLang, Qwen3-Next) (unverified)
- Source: https://www.themoonlight.io/fr/review/kvbuffer-io-aware-serving-for-linear-attention (review page only; I read no paper or code). Licence: SGLang is Apache-2.0; the method licence is unknown.
- What it gives: a way to cut state read/write IO for GDN layers in decode/verify. Our r1 plan measured GDN at ~5 % of prefill, so
  the gain is likely small; the idea may matter more for the 3-row verify batches (state IO per round). Read the paper before doing anything.
- Port: unknown. Not recommended until someone sizes the GDN share of 27B decode from the existing per-op profile.

## Ranking (gain per effort, lossless first)
1. Finding 1 (#23142 MoE prefill mapping): small, lossless, probably free for Flash-Next prefill.
2. Finding 2 (#24676 async memcpy fix): tiny; may explain the Flash-Next determinism drift (hypothesis).
3. Finding 3 (K-quant MoE reorder): only after the GGUF tensor-type check shows K-quants on the generic path.
4. Finding 4 (suffix plus MTP recipe): sharpen S3.2's gating rule, medium effort.
5. Finding 5, then 6, 7: cross-checks or low priority.
Honest summary: the engine is already close to current upstream SYCL; the only concrete upstream gaps I found are #23142, #24676 and #24452. Everything else is already ported or in the backlog.
