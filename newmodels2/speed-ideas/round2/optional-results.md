### 4. 27B prefill and cross-GPU exchange

Two optional config probes ran on the same master image and the same 32K, q8_0, depth-2 tensor split as item 2. Jobs 0800-speed2-44a through 48 passed. Each candidate had its own smoke. Timings and repeats used 96-token completions, three cold requests each at 4,096 and 14,336 input tokens.

| Configuration | Prefill tok/s at 4K / 14K | Decode tok/s at 4K / 14K | Whole-token suite SHA-256 prefix |
|---|---:|---:|---|
| ubatch 512, initial control | 408.88 / 397.91 | 25.55 / 22.51 | b06dff0b4f4f |
| ubatch 1024, initial | 477.17 / 464.78 | 25.83 / 23.39 | 57aa750a924e |
| ubatch 512, repeat control | 407.89 / 397.86 | 25.78 / 23.27 | 3a211dc83282 |
| ubatch 1024, repeat | 472.13 / 460.78 | 25.54 / 23.29 | 57aa750a924e |
| Event-ordered exchange, initial | 409.46 / 399.38 | 26.55 / 23.89 | fdfd0021f95b |
| Event-ordered exchange, repeat | 406.49 / 396.50 | 24.49 / 24.55 | 23044fb6a0d3 |

- **Prefill.** At these batch sizes the existing library GEMM path already dequantizes each Q4_K/Q5_K matrix once per matmul per microbatch. The fused, per-tile dequant route has a 64-column ceiling. Increasing the microbatch to 1,024 uses the existing per-matrix path for twice as many prompt tokens per chunk and halves its invocations on these inputs. No separate layer-major kernel was added. The prefill gain was 16.7% at both sizes in the first comparison and 15.7% / 15.8% in the repeat. GPU0 ended at 7,514 MiB versus about 7,184 MiB for the control. Decode stayed near the existing range.
- **Prefill correctness.** The wider config matched itself 6/6 across restarts and matched the round-one plain q8_0 suite 6/6. It matched the round-two plain control 4/6, its identical repeat 3/6, and the two 512-microbatch MTP controls 4/6 and 3/6. The two 512-microbatch MTP controls matched each other 2/6. Keep the 1,024-microbatch conf as the prefill speed candidate. Exactness against arbitrary plain runs and its 128K floor remain unverified.
- **Exchange.** `GGML_SYCL_B50LINK=2` activates the existing event-ordered relay for small tensor-split transfers. The logs confirm both target and draft initialized it with 192 slots and passed its startup self-test in both rounds. The existing four-chunk exchange stayed enabled for large messages. The relay improved 14K decode in both rounds (23.89 / 24.55 vs the stronger control's 23.27, +2.7% / +5.5%). At 4K the medians straddled the control, 26.55 and 24.49 vs 25.78. Relay token identity was 3/6 across its two launches and 2/6 to 5/6 versus controls. Keep it as a long-context timing experiment. General-purpose speed and exactness did not clear the gate.
- The isolated confs are `ladder-speed2-dense-ub1024` and `ladder-speed2-dense-relay`. No combined config, build, or deployment was needed.

### Flint and next experiments

Flint stayed at the previous 45.7 / 43.9 / 40.6 tok/s at 1K / 4K / 14K. It twice recalled 0/10 at 128K because thinking ran to the cap, so there was no additional Flint timing run.

1. Stabilize 27B target prefill. Compare the first-output row under the same kernels and accumulation order with and without next-token capture and recurrent snapshots. This is the path to retaining roughly 10 tok/s of 14K decode gain for exact workloads.
2. Try a dynamic resident expert cache and prefetch on Flash-Next. The prior same-quant XeMaya run reached 27.3 tok/s around 14K with a resident cache and MTP. It is a separate engine and workload, so the gain needs a matched check on the current engine under the same GPU0 cap.
3. Limit how much long prefill can run while another slot is decoding. Re-measure both slots' overlapped decode and cold end-to-end throughput before considering two slots as an opt-in default for an agent pool.

All 52 round-two evalq jobs ended successfully. Production and held jobs stayed in place. The worktree is `wt/speed-ideas` on `speed-ideas-2`, git head `5991c5906c2be7375aff7d9498926e8edacf5bf1`. It has no configured remote. All engine runs used `autoengine-llama:5f60181-master`; no new image was built.
