# B50 engine speed round 4

Started 2026-11-20 around 19:38Z. Finish or send the single controller report around 00:08Z. Stop before 00:38Z. The private autoengine worktree is wt/speed-ideas-4, created from the pushed round-three tip e66369ed. The ms02 B50 router permitted Codex, and the first usage sample was L0 at 8%. Leave the 1000-kvhost-* jobs and peer worktree in place. Use only the three scoped models and 49,152 or more input IDs for every non-smoke GPU run. All outputs and large staging files live in /srv/noevia-models/b50-scratch/speed4.

## Current state

- a96909b0 adds opt-in fused layer-specific FFN traces and a switch giving the fixed XMX kernel priority for fused one-row gate/up on eligible weights. Trace records the full leading-row activation and fused output, without breaking the fusion. It also records the down projection input and output. 9ae67837 adds evalq and smoke staging for the isolated round. Both commits pushed.
- The first N5 configure saw the existing oneAPI SDK and lacked libverify_batch.a and its matching header. Copied these verified round-three build inputs and reran. Build v2 is in scratch n5-a-v2.log and has no compile errors as of 19:48Z. No GPU jobs in this round yet.
- Layer 1 has IQ4_XS gate/up and IQ4_NL down, so it cannot use the new XMX precedence. First probe must distinguish fused activation drift from down-projection drift and upstream changes. Later same-type Q5_K and Q6_K layers can use the switch.
- Existing round-three plain -e is still producing its six outputs. At 48K, case 2 differs from the repeat-stable -c control, while case 1 and case 3 match. Therefore preserve both comparisons. The new engine must be checked against a same-image plain arm and the deterministic -c baseline.
- SYCL DPAS attention already shares V across query rows. For the 27B (D=256, GQA=6), width 3 requires three score subtiles and uses a two-subtile loop which reads K twice within a workgroup. The next candidate can share a single K load across all three by holding three accumulators and leaving the 128-key split/reduction layout intact. Test only after the FFN diagnosis is underway.

## Next action

After N5 v2 succeeds, move the library to scratch and make the copy-only -a image from -e. Confirm server ldd -r and --version with no devices. Queue paired 49,152 native-ID probes using the same input as the prior trace. Keep meta subgraph splitting off. Enable GGML_SYCL_TRACE_FFN_LAYER=1, GGML_SYCL_MKL_FA_DEBUG=1 and LLAMA_TRACE_TARGET_LOGITS=1 for the diagnostics only, alongside the three round-three flags. Use the exact arm flags and native checker for subsequent uninstrumented full suites. Compare logs by target position and device. Inspect the first differing operation and only then choose the next kernel change.
