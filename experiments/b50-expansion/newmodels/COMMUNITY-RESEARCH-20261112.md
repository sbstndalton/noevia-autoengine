
## 2026-11-12 05:20Z: community research results (T3 manager, 2 Haiku researchers). Use this download list.
Reddit is blocked, so the sources are HF, unsloth docs, HN, GitHub and Artificial Analysis. Consensus is weak for small models and strong for big ones. Verify repo names and file sizes on HF before downloading. Use unsloth's UD (dynamic) quants.

**Download (unsloth), in priority order:**
1. **Qwen3.8-27B dense**, `unsloth/Qwen3.8-27B-GGUF`, UD-Q4_K_XL (~17 GB). HN favourite, MTP reportedly enabled. Test with low/medium reasoning; the default xhigh overthinks.
2. **Qwen3.6-35B-A3B MTP GGUF** (the unsloth MTP variant). Most-cited local coding model. MTP via `--spec-type draft-mtp` (llama.cpp PR #22673). We already run the plain q36, so compare plain vs unsloth vs MTP.
3. **Qwen3.6-27B**, `unsloth/Qwen3.6-27B-GGUF` and `unsloth/Qwen3.6-27B-MTP-GGUF`, UD-Q4_K_XL (~18 GB).
4. **Qwen3.8-Flash-Next** (big MoE, ~6B active; sources disagree on total size, 125–180B), `unsloth/Qwen3.8-Flash-Next-GGUF`.
   - newmodels: start with a quant that fits VRAM+RAM, roughly 2–3 bit UD at 42–64 GB.
   - autoengine: UD-Q4_K_XL (~111 GB) is the SSD-tiering showcase.
   - It replaces Ornith-122B. Compare it against Ornith's existing historical scores; spend no new GPU time on Ornith.
   - Researchers flag "superseded" as unproven: Ornith's vendor table wins 12/14 rows. So our own head-to-head on tool calling matters.

**Keep:** Qwen3.5-9B (small leader, best tool calls) and Gemma4-12B (89 in our P1).

**Skip or ignore:**
- Qwen4: no weights yet.
- Any `stealth-model/*` or "Qwen3.8-4B" repos: unofficial.
- Qwen3-Coder-Next 80B: dual-card SYCL load failures reported, so it stays lower priority, but it is already queued, so let it run.

**Known risks to check before blaming a model:**
- **MTP on SYCL is unproven.** Tested only on CUDA, and Vulkan gave garbage. Check that outputs match non-MTP before trusting speedups.
- **Dual-GPU failures:** llama.cpp issue #22885 reports dual Intel GPU allocation failures on Qwen3.6-27B and Coder-Next with Intel NEO compute-runtime 26.x. The workaround was 25.40.x. Note our runtime version if loads fail.
- **Vendor claims:** unsloth's "+10–15% accuracy" and the MTP speedups are vendor or single-setup claims. Our own measurements decide.
