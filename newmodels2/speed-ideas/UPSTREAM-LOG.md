# Upstream Digest Triage Log (`speed-ideas-5`, Gemini 4 Neon)

Updated: 2026-11-21T09:21Z

- 2026-11-21 [llama.cpp #31428 `418fe97b`] `sycl: Improve Grouped XMX GEMM by avoiding SLM staging` -> **ALREADY_IN_TREE** (`engine/llama/ggml/src/ggml-sycl/fused-gemm-esimd.cpp` + `-ze-opt-enable-auto-large-GRF-mode` already present in `wt/speed-ideas-5`).
- 2026-11-21 [llama.cpp b12599..b12602] Releases -> **TRACKED** (SYCL change was #31428 above; check #32636 MoE cache graph-node reserve separately).
- 2026-11-21 [inferzero #72/#74 `e197680a`/`19d9501a`] `ARC_BATCH=64` (Alchemist Linux i915) & `ARC_XSPLIT_TAB=1` (B390 split race) -> **TESTED_EQUIV / N/A** (`UR_L0_BATCH_SIZE=16`, immediate cmdlists, v1/v2 L0, copy engine already queued in `1200-speed5-08b-27b-bal-ur-screen`; B50 Xe2 uses `xe` KMD, not i915).
- 2026-11-21 [inferzero L-audit `36fe637e`] A770 big-tile GEMM 64-bit addr recompute / B390 2D block loads -> **NOTED** (our Xe2 ESIMD GEMM already uses 2D block loads; check `gdn_recur` L1 prefetch if GDN shows up as bottleneck on 27B).
- 2026-11-21 [inferzero `34209c9b`, `a3a026be`, `60907693`, `f44337d5`, `356fa75a`, `07397072`, `1cae017d`, releases `2026.11.21.06/07`] Bench/PowerShell/doc/queue updates -> **SKIP** (no Xe2 kernel change).
- 2026-11-21 [ik_llama.cpp #2962 `2ecf12dd`] Raon-1 nano CUDA MTP fix -> **SKIP** (CUDA/Raon-1 specific).
- 2026-11-21 [OpenArc #200/#201/#203] Metrics/docs/tool-call -> **SKIP** (not SYCL/llama.cpp engine).
