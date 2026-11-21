# B50 engine speed ideas — 2026-11-20

Ran 07:08Z–10:45Z on MS02. Results are from Flash-Next IQ3_XXS, Qwen3.8-27B UD-Q4_K_XL, and model-free GEMVs on B50 GPU1. The owner's Qwen3.6 jobs remain held and optional Flint work stayed with the ladder.

**Decision** Keep the token-ID checker, the GEMV benchmark and the existing optimized GEMV defaults. Both experimental speed flags stay local and off by default. The Flash-Next expert split was slower and changed token IDs. Early output allocation had no repeatable speed advantage. Existing 27B MTP was 91–97% faster but failed exact greedy equality on two long prompts.

## 1. Flash-Next expert placement

- `--override-tensor` picks a buffer per whole GGUF tensor. Qwen routed weights are packed as `[input, output, expert]`; a tensor override cannot divide expert IDs. Layer split moves whole layers. Row split is rejected by the SYCL `MUL_MAT_ID` implementation for split buffers. Meta tensor split partitions FFN channels within every expert and reduces their activations.
- Experimental branch `speed-ideas`: `4682a7a1` initial implementation, `1ec33008` scoped N5 build, `a693dbcd` Flash-Next ranked partitions with CPU fallback. The 75.84 GB file has 512 experts per layer, 39.97 GiB of routed FFN weights, and a 26.82 GiB lazy per-layer embedding. Both GPUs get disjoint sets of top-ranked expert slices, with a fixed CPU fallback for the remaining IDs. Original route indices and accumulation order are preserved. The original CPU weights are mapped read-only. The ranking is from the prior 3,591-token Flash-Next trace, SHA-256 `9863f27ac1eeac3e1ee84cf428962f53302188be64eae052d6724f11eaa37b1f`.
- N5: fresh worktree excluded untracked `vendor/`; the first CMake configure failed. Copied the matching vendor tree and verify-batch build inputs from the existing build checkout. CPU `test-hot-experts` passed on N5. The follow-up `7facbc08` test additionally checked all three I32 maps against the original FFN in 36 CPU cases (F32, Q8_0 and IQ3_XXS/IQ4_NL, one/three/37 tokens), all bitwise equal. Copy-only image `autoengine-llama:5f60181-speed-a` digest `54367a23de4173cf156fd25393ef866518b49e20ec1c9c270a4ee603b84c8245`. Its libllama SHA-256 is `faf5803fc4e489a39258c92943ce8370825cd23c435d44fa76388aad0b8a6729`. The server binary started for the CPU-only ABI check with no missing relocations.
- Evalq `0700-speed-e` through `0700-speed-h` all passed their load/timing gates. Both arms used a 10,240 MiB GPU0 cap, 32K f16 KV and 31 GiB container cap. Six greedy 64-token completions, three fixed prompts per size, with uncached prompts and 3 s between requests.
- Baseline was regular layer/fit placement on `5f60181-master`. The split used `--cpu-moe` and fixed assignments on `5f60181-speed-a`: 73 GPU0, 153 GPU1 and 286 CPU experts at each of 48 trunk layers. Pinned buffers were 5,835.1 and 12,229.6 MiB. Runtime GPU0 use was 9,918 MiB baseline and 9,128 MiB candidate.

| Prompt | Layer pp | Split pp | Layer tg | Split tg |
|---:|---:|---:|---:|---:|
| 4,096 | 236.50 | 102.92 | 15.09 | 14.43 |
| 14,336 | 234.06 | 102.01 | 14.69 | 14.06 |

- **Stop.** Decode slipped about 4%, prefill lost 56%, and exact tokens matched 1/6 timing cases (first differences at tokens 12–19). Timing suite SHA-256 baseline `aa558d5a1bdbf945064b34475afa020b807ed83fa1a5c370319ab55483db2fa9`, split `fb6fd47e6e9f79b03c49594771a23a31396a6d43e26fe0bf4489dee80a069340`. In smoke, 1/3 cases matched. Cgroup file refaults increased by 122 versus 10,355 during the two timing arms. This comparison measures the combined placement and CPU fallback; it does not isolate cross-card transfer overhead. No follow-up split/MTP or optional Flint experiment after the result.
- Independent existing ladder job 0622 used the external MTP head and standard 4,500 MiB cap: 146.32/134.14 pp and 17.68/15.82 tg at 4K/14K. Its 128K follow-up 0623 recalled 10/10. This is a different workload and cap from the matched pair.

## 2. Qwen3.8-27B decode weights and output head

- Source and model-header checks show existing planar SYCL reorder paths for Q4_K and Q8_0. The target's output projection is Q6_K (1,042,944,000 bytes), and its input embedding is Q4_K. The microbenchmark measures Q4_K/Q8_0 in the default/optimization-disabled paths and Q6_K with an allocation made before or after a fixed ballast.
- GPU1-only evalq `0700-speed-i-gemv` passed. Existing default optimized path, opt disabled / enabled ABBA, 5,120 × 17,408 weights and 30 timed GEMVs per sample after warm-up:
  - Q4_K: opt-off 182.77/113.79, opt-on 250.03/248.44 effective GB/s (two-arm medians 148.28 → 249.23).
  - Q8_0: opt-off 69.60/69.45, opt-on 284.73/285.07 effective GB/s (69.52 → 284.90).
  - Opt-off and opt-on produce different output hashes for each quant, consistent within the two repeats of each mode. The switch changes layout and may also select a different kernel. These values are weight bytes divided by GEMV time and include caching effects.
  - Q6_K half-head (5,120 × 124,160, 7,000 MiB ballast, early/late/late/early): 224.49/224.48 early and 224.35/224.35 late effective GB/s, all four with the same SHA-256 `31a23be7356bd4d5e537db836c303a7f9c96adb7ef6e0329da2c63d6b37c0f02`. No allocation-order benefit in this probe.
- Keep the existing default Q4_K/Q8_0 planar paths. No duplicate kernel implementation. Probe in `wt/speed-ideas/tools/b50-gemv-bench.py` (`79a1d274`, `c19f6d64`), raw results in `results/gemv-first/`.
- `84ad115c` and `74a2d7df`: `LLAMA_OUTPUT_HEAD_FIRST=1` gives the existing output tensor a separate early allocation within its original SYCL/Meta buffer type before the trunk allocations. The default uses the existing allocator. The N5 build, existing CPU tests and server ABI check passed. Copy-only image `autoengine-llama:5f60181-speed-b` digest `d2a53f538588d8fe00d18e5e53d32d5f3412a4987412c4895f0371f3c4a43e38`, libllama SHA-256 `6859430c8ebe6011618e6c7cfd6d73e68f3959970a5284c009a4e0546e6e22e2`. Flag-off smoke/timing passed and measured 25.75/23.87 tg and 409.50/399.35 pp at 4K/14K. Flag-on smoke `0700-speed-p` returned rc=6 because the server's buffer name is `Meta()`, so the opt-in check skipped the allocation and the activation marker was absent. Timing `0700-speed-q` properly returned rc=91. `77a56cf5` checks the ggml buffer type rather than its display name for the retry. The failed smoke was a setup error.

- Corrected build `autoengine-llama:5f60181-speed-c` at `77a56cf5` passed the N5 build, 36 three-pass CPU cases and the server ABI check. Image digest `5499c114aff71b4a150b576d7c4bb2a9172f81c45df3766ca7057d297111983d`. Library SHA-256 `7c9ba3f2395b2ecea89d9035d6aeec027f96da753f39c237ccfd6d658033ef18`. Both arms of `0700-speed-r` through `0700-speed-u` passed smoke and timing. The early allocation activated for `output.weight` (632.83 MiB reported for the largest Meta shard). Both timing arms used 7,184 MiB on GPU0.

| Prompt | Default-order pp | Head-first pp | Default-order tg | Head-first tg | Exact |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 413.66 | 407.87 | 26.78 | 24.92 | 1/3 |
| 14,336 | 402.97 | 397.57 | 22.20 | 23.80 | 1/3 |

- **Stop.** Decode was 7% slower at 4K and 7% faster at 14K in this pair. The earlier flag-off arm already reached 23.87 tok/s at 14K. Both arms had 228 s end-to-end evalq runtime. They matched 3/3 short cases and 2/6 timing cases. Long suite SHA-256 default `5ff61b4f7d55696cd17edecba7329ba22969fc43cff84fcee2280f12ba045c10`, head-first `4893c1324ec9896e1199414b454330b658b12bc38dbcfc72338ea53128170d9e`. The two flag-off runs on the -b and -c builds also differed on three long outputs, so the token drift cannot be attributed to the allocation flag alone. Raw comparator outputs are in `dense-head-*-token-comparison.txt`.

## 3. Token correctness

- Native `/completion` tool and README in `wt/speed-ideas/tools/`, committed as `79a1d274`. It hashes token IDs at temperature zero, checks prompt identity, and reports the first unequal token. Its speculative check requires actual draft activity on all prompts. N5 mock HTTP test passed exact match, first differing token, missing/reversed draft evidence, and tamper rejection. Exact-config 27B plain and MTP captures and their smokes passed `0700-speed-j` through `0700-speed-m`. MTP ran on every prompt.
- The same 27B tensor split (8150:14255), q8_0 KV, batch/microbatch 1024/512 and 32K context on `5f60181-master`. Only depth-2 MTP changed. Native raw completion rather than the ladder chat workload.

| Prompt | Plain pp | MTP pp | Plain tg | MTP tg | Accepted / drafted | Exact |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 430.17 | 409.67 | 12.76 | 24.40 | 165 / 236 | 2/3 |
| 14,336 | 418.34 | 398.95 | 12.13 | 23.85 | 166 / 236 | 2/3 |

- MTP speed gain was 91% at 4K and 97% at 14K. Short cases matched 3/3 with SHA-256 `5c20a4785ab55ad7e9585aefc2f341a5e42f86654faf23e0da0c4c79eac6802f`. Long cases matched 4/6 and the comparator exited 1. First mismatches were case 4096-3 at token 11 (1330/2250) and 14336-3 at token 27 (357/264). Long suite SHA-256 plain `57aa750a924eafbef7f9a990869f986435799ca44458d03c0abe4337eaef822e`, MTP `b5604065ab2e8e9c90a53cfdf67e64b7101649788f32a7274e312a66f81d4c85`. Under the exact-output criterion the current MTP setting fails this suite.

## 4. Submit overhead

- Prior B50 VTune 0614, same 27B GGUF with a different KV/context configuration: 1,799 GPU kernels per output token at 4K and 1,696 at 32K (both cards). Level Zero append averaged 2.34/2.36 µs per launch or 4.21/4.00 ms per emitted token, overlapping GPU compute. See `autoengine/research/R5-PASS-ANATOMY.md` and the corresponding `anatomy.json` evidence. The old 27B graph flag run 021 was 23.09 → 23.05 tok/s. Fresh exact g1bias-config trace `0700-speed-z-dense-submit-profile` passed. It used a cached 4,096-token prefix, 160 emitted tokens and 88/141 accepted drafts (72 target passes). The trace window matched the request within 0.06%.
- The two cards executed 2,092.7 kernel instances per generated token. The Level Zero append API also issued 2,092.7 calls per token, averaging 2.63 µs per call and 5.504 ms of summed host time per token. It overlaps device work. Event waits summed to 18.89 ms per token, also overlapping device work. Both cards were idle between decode segments for about 2.16 ms per token under the profiler. The slower card had 80.56 ms per target pass of copy-adjacent idle time, an association from the trace rather than a measurement of time recoverable by improving copies.
- Decision: defer general SYCL graph or batched-submission work. The launch API numbers set a ceiling for that part of host work. The trace shows exchange and device wait as stronger candidates, and prior whole-graph replay was flat. Raw JSON, SQLite trace and VTune summary are under `results/dense-vtune-4k/`.


## Next experiments by expected impact

1. Make 27B MTP verification match greedy token for token while keeping its measured 1.91–1.97× decode gain. Reproduce the first mismatches with the fixed prompts and compare verify-row and single-row logits plus recurrent state.
2. Measure aggregate decode at one, two and four concurrent slots. Reuse the existing multi-slot driver and check every slot's token IDs against its isolated baseline.
3. Prototype layer-major decode-once prefill for the 27B's Q5_K/Q4_K weights. Profile the reuse and int8 tile path first, then check 4K/14K throughput, exact greedy output and KL against a reference.

Local branch `speed-ideas` ends at `ae1f7ac0`. Build artifacts and the mock fixture are under `artifacts/`. All speed jobs have ended. Jobs 0700-a through 0700-d remain held as requested.

## Round 2 — 2026-11-20

Ran 10:47Z–14:57Z on MS02. All GPU tests used evalq with the existing production-health and GPU0 guards. Results below are from the three owner-scoped models.

### 1. Flash-Next IQ3_XXS external MTP

Kept depth 2 with automatic draft placement and the default zero cutoff. The named config `evals/models/ladder-speed2-flash-d2.conf` passed its own smoke, both timings, and the 128K recall check. Job 0800-speed2-19b recalled 10/10 at 116,878 input tokens with f16 GPU KV, 134.9 prefill tok/s, and 14.85 decode tok/s. GPU0 used 3,628 MiB in the guard samples. The image was `autoengine-llama:5f60181-master` (image ID `c851866569a380f29e715d398bc413fff59dc7c0c38622b0a4c3ccbd449c18a2`), with the existing external Q4_K_M-trained MTP head. No engine changes were needed.

All 32K timing arms emitted 96 tokens on each of nine cold raw completions, three prompts at each size. Values below are medians at 1,024 / 4,096 / 14,336 input tokens. Acceptance pools three requests at each size. Exactness is full native-token identity against the first depth-2 capture.

| Arm | Prefill tok/s | Decode tok/s | Accepted / drafted at 1K, 4K, 14K | Exact |
|---|---|---|---|---:|
| Plain greedy | 202.73 / 208.23 / 210.79 | 14.67 / 14.65 / 14.07 | — | 3/9 |
| Depth 1 | 152.80 / 202.49 / 196.47 | 18.10 / 19.09 / 16.71 | 129/156, 130/152, 123/160 | 2/9 |
| Depth 2, initial | 128.25 / 181.24 / 194.70 | 18.09 / 19.96 / 17.74 | 168/231, 172/224, 163/239 | 9/9 |
| Depth 2, repeat | 175.90 / 200.84 / 194.15 | 19.76 / 20.57 / 18.01 | 168/231, 172/224, 163/239 | 9/9 |
| Depth 3 | 165.28 / 204.93 / 195.72 | 18.48 / 20.59 / 18.36 | 184/298, 189/282, 183/294 | 1/9 |
| Depth 4 | 155.29 / 198.19 / 192.84 | 20.17 / 19.37 / 17.49 | 202/322, 195/348, 194/354 | 1/9 |
| Depth 2, p-min 0.25 | 160.01 / 201.03 / 194.39 | 19.33 / 20.42 / 18.62 | 168/231, 171/223, 164/236 | 8/9 |
| Depth 2, p-min 0.70 | 159.92 / 202.73 / 196.56 | 20.32 / 20.05 / 18.31 | 150/160, 150/159, 144/161 | 5/9 |
| Depth 2, draft on GPU0 | 159.74 / 199.08 / 195.21 | 20.55 / 21.06 / 18.22 | 172/224, 171/223, 165/238 | 1/9 |
| Depth 2, draft on GPU1 | 160.15 / 198.79 / 193.16 | 19.93 / 20.40 / 18.50 | 166/234, 168/230, 165/234 | 0/9 |

- Existing depth-2 MTP gained 23–35% at 1K, 36–40% at 4K, and 26–28% at 14K versus the matched plain model. The ladder's roughly 6 tok/s plain result is from a different workload. Both MTP depth-2 launches emitted the same IDs and had identical acceptance counts.
- Depth 1 lost at every paired 4K/14K prompt. Depth 3 gained only 0.1% at 4K and 1.9% at 14K against the closing depth-2 medians. Depth 4 gained at 1K and lost at 4K and 14K. The 0.25 cutoff barely altered proposal counts; the 0.70 cutoff raised acceptance to 89–94% with fewer proposals and had mixed speed changes. The native flag `--spec-draft-p-split` has a parser but no consumer in the checked source.
- GPU0 and GPU1 pins used `--spec-draft-device SYCL0|SYCL1 --spec-draft-ngl all` with the same 1,536 MiB planning cushion and 4,500 MiB GPU0 guard. The pins finished at 3,954 and 3,186 MiB of GPU0 VRAM respectively, versus 4,219 MiB for automatic placement. GPU0 was faster than GPU1 at 4K; GPU1 was faster at 14K. The cushion also changes trunk fit versus the automatic arm. Both pins changed most token sequences. No placement or depth/cutoff change cleared both the speed and exact-token tests.
- Jobs 0800-speed2-10a through 19b all passed. Per-prompt paired rates, acceptance and exactness are in `round2/flash-timing.md`, with config, server logs, and token JSON under `round2/results/`. The native token test extensions are committed locally at `5991c590` on `speed-ideas-2`.

### 2. Qwen3.8-27B exactness and speed

The depth-2 target remained much faster, but none of the exactness arms met both 6/6 identity and 23 tok/s at 14K. These jobs used `autoengine-llama:5f60181-master`, tensor split 8150:14255, batch/ubatch 1024/512, 32K allocated context, and greedy native completion with no prompt-cache reuse. Each timing used three cold prompts at each size and 96 generated tokens per prompt. Probability probes were separate 40-token requests on the two round-one disagreement prompts. Jobs 0800-speed2-20a through 28 all finished cleanly. The table compares IDs with the plain run at the same KV precision.

| Target KV / MTP | Prefill tok/s at 4K / 14K | Decode tok/s at 4K / 14K | Accepted / drafted at 4K, 14K | Exact |
|---|---:|---:|---|---:|
| q8_0 plain | 429.37 / 418.09 | 12.74 / 12.11 | — | Reference |
| q8_0 plain, identical repeat | 421.51 / 411.44 | 12.56 / 12.00 | — | 5/6 |
| q8_0 depth 2 | 408.88 / 397.91 | 25.55 / 22.51 | 167/234, 163/242 | 4/6 |
| q8_0 MTP initialized, p-min 1.01 | 407.95 / 396.49 | 11.66 / 11.09 | 0/0, 0/0 | 4/6 |
| q8_0 depth 1 | 408.59 / 396.91 | 21.27 / 19.32 | 132/152, 128/156 | 1/6 |
| f16 plain | 427.14 / 416.82 | 12.53 / 11.49 | — | Reference |
| f16 depth 2 | 406.81 / 397.75 | 25.61 / 22.49 | 171/226, 164/240 | 3/6 |

- Depth 2 was 2.01x faster at 4K and 1.86x at 14K than plain q8_0. The 14K median was 22.51 tok/s in this round, below 23, versus the earlier 23.85 tok/s on the same 96-token suite. Shallowing the draft lowered throughput. f16 did not restore equality or raise 14K throughput.
- The 96-token q8_0 timing mismatches were 4096-3 at token 31 (357 vs 1061) and 14336-3 at token 27 (264 vs 357). In the separate probability probes, both prompts had changed target probabilities at token 1, before verification. At token 11, the plain target's top-two gaps were just 0.01335 and 0.02530 log-probability; MTP switched their ranking (2250/1330 and 12103/43697). In f16, token 11 flipped between 2250/1330 with a plain gap of 0.00711, and token 27 flipped between 264/357 with a plain gap of 0.00973.
- Zero-proposal MTP also changed target log probabilities from token 1 and flipped both token-11 near-ties in the diagnostic suite, with zero draft tokens recorded for all requests. The plain/plain repeat likewise showed log-probability drift from token 1 and flipped token 11 on the 4K timing case. The exact same plain image and config also matched only 4/6 round-one plain sequences at the same 96-token generation length.
- This localizes the observed divergence to a target numerical difference already present at prefill's first sampled output. Draft verification, rejected-draft rollback, and q8_0 KV are each unnecessary for the observed flips. MTP initialization changes the target prefill graph: it enables unmasked `h_nextn` output and two recurrent snapshots, while the plain target crops before the final layer FFN and uses zero snapshots. These differences can change the execution path and accumulation order. The repeat also demonstrates baseline variation with the graph settings held fixed. The probe did not resolve the individual kernel or explain the source of that baseline variation.
- Full native tokens and target top-five probabilities are in `round2/results/ladder-speed2-dense-*/timing-*/`. Reproduce with `round2/diagnose.py` and the round-one comparator extended at `5991c590`. The existing checker mock passed through the N5. The scoped wrapper's rsync reported that some stale nonempty directories in the N5 mirror could not be deleted. No engine build or new image was needed.

### 3. Multi-slot concurrent decode

Keep one slot as the Noevia default for both models. Two slots occasionally raised total cold-output throughput on 4K prompts, but the gains were small or inconsistent and per-request latency and token identity deteriorated. Four slots stalled earlier requests further. Both two- and four-slot allocations passed the GPU0 limit.

All arms ran on `autoengine-llama:5f60181-master`, with 131,072 context tokens allocated and MTP depth 2. The 27B used its 8150:14255 tensor split with q8_0 KV. Flash-Next used the selected auto-placement conf with its original trunk fit target and f16 KV. Four distinct prompts at each size were run individually, in two simultaneous pairs, and in one simultaneous group of four. All requests emitted 128 tokens. The client compared native token IDs with each prompt's isolated reference. The server reported per-slot decode rates. Aggregate decode is estimated from the first to last decode interval, which includes stalls when another slot is processing a prompt. Wall throughput divides the total generated tokens by the whole cold request wave.

| Model | Slots | Per-slot decode tok/s range at 4K / 14K | Aggregate decode tok/s at 4K / 14K | Aggregate wall tok/s at 4K / 14K | Exact token IDs |
|---|---:|---:|---:|---:|---:|
| 27B | 1 | 24.47–26.52 / 23.19–25.14 | median 24.69 / 23.93 | median 7.35 / 2.58 | Reference |
| 27B | 2 | 10.65–22.94 / 3.27–19.93 | 21.30–28.36 / 6.33 | 8.03–9.29 / 2.61–2.95 | 4/8 |
| 27B | 4 | 3.81–14.02 / 1.09–16.18 | 14.61 / 4.15 | 9.61 / 2.99 | 5/8 |
| Flash-Next | 1 | 18.39–21.15 / 18.03–20.68 | median 19.44 / 19.59 | median 4.00 / 1.50 | Reference |
| Flash-Next | 2 | 4.71–13.72 / 1.47–13.88 | 9.11–9.41 / 2.86–2.96 | 3.55–4.64 / 1.48–1.49 | 1/8 |
| Flash-Next | 4 | 1.60–8.39 / 0.48–10.28 | 6.10 / 1.83 | 4.07 / 1.40 | 0/8 |

Each of the stress waves completed with 114,688 total input tokens, 57,344 per slot at two and 28,672 per slot at four, plus 32 output tokens per slot. These waves measure load and capacity. The standard-size waves provide the isolated token comparisons.

| Model | Slots | Context per slot | GPU0 VRAM sampled at end | Guard limit | Stress result |
|---|---:|---:|---:|---:|---|
| 27B | 1 | 131,072 | 9,060 MiB | 10,240 MiB | Baseline |
| 27B | 2 | 65,536 | 9,069 MiB | 10,240 MiB | 2/2 complete |
| 27B | 4 | 32,768 | 9,313 MiB | 10,240 MiB | 4/4 complete |
| Flash-Next | 1 | 131,072 | 3,634 MiB | 10,240 MiB | Baseline |
| Flash-Next | 2 | 65,536 | 4,099 MiB | 10,240 MiB | 2/2 complete |
| Flash-Next | 4 | 32,768 | 4,157 MiB | 10,240 MiB | 4/4 complete |

All smokes and measurements passed in jobs 0800-speed2-31a through 38b. Every per-request timing, draft count and token sequence is recorded in `round2/results/ladder-speed2-*-slots*/timing-first/slots.json`. The complete per-slot tables and first mismatches are in `round2/dense-slots.md` and `round2/flash-slots.md`. Captures used the slot client in commit `5991c590`.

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

## Round 3 — 2026-11-20

The owner prioritized Qwen3.8-27B target-pass determinism and set a minimum of 49,152 native input token IDs. The measurements below use the V3.1 UD-Q4_K_XL model, two B50s with tensor split 8150:14255, one slot, and q8_0 K/V. Timings use 1,024-microbatch, 73,728 context, zero prompt-cache hits, and 96 emitted IDs. The full suite has three prompts at 49,152 and three at 65,536. Per-op traces use the same 49,152-ID prompt, 57,344 context, and a 512 microbatch. Tracing synchronizes device work and can split fused operations.

### First divergence and engine changes

1. **Plain repeat drift starts in oneDNN GEMM during target prefill.** In two plain and two MTP starts, the earliest sampled mismatch was GPU1 at the block-3 Q5_K value projection in the first 512-token block. The full quantized weight and activation fingerprints match in all four starts (`52ad167c3eaa053a` and `aaad6adcabe7d167`). The projection output differs before the collective and before full attention or K/V dequantization. The following Q4_K key projection also differed. oneDNN verbose identifies a SYCL `jit:gemm:any` matmul from F16 operands to F32, dimensions `1x768x5120:1x5120x512`. The unstable output reaches the first target logits before drafting. The traces localize the first unstable primitive and do not identify its internal reduction algorithm. See `round3/49152-operator-evidence.txt`.
2. **Deterministic oneDNN matmul stabilizes that trace.** `GGML_SYCL_DNN_DETERMINISTIC=1` sets the oneDNN matmul primitive attribute (commit `386df038`, image `-c`). In two fresh plain launches, all 62,508 tensor/graph fingerprints, 1,696 full input fingerprints, 106 ubatch records and 16 full target-logit reads matched. oneDNN logged `attr-deterministic:1` for the affected shape. See `round3/49152-flag-on-evidence.txt`.
3. **Plain and MTP still differed at the last prompt FFN.** With deterministic GEMM on, comparable named prefill fingerprints matched through layer 63 attention. The final four-token block went through a one-row layer-63 FFN in plain and a four-row FFN in MTP. Their last FFN outputs and first full logit rows differed. `LLAMA_QWEN35_ALIGN_PREFILL_FFN=1` moves the plain gather after the last FFN when only some output rows are requested (commit `8e1d8aa3`, image `-d`). In the paired 48K retest the full first logit row matched. See `round3/49152-flag-on-verify-evidence.txt` and `round3/49152-prefill-aligned-evidence.txt`.
4. **The first verification row diverged at layer-0 Q5_K QKV even with aligned prefill.** The same first-row normalized activation (`eedbdc0b6ce8a949` on both cards) gave different projections at width 1 and width 3, before convolution and the recurrent update. `GGML_SYCL_XMX_FIXED_DECODE_TILE=1` lets eligible reordered types enter XMX at width 1 and runs the same masked four-column tile at widths 1–4 (commit `fb079a42`, image `-e`). In the paired trace with all three flags, the first QKV row matched on both cards, as did all 96 emitted IDs. The first remaining mismatch at a named reduction boundary is `ffn_out-1` on GPU0, before its reduction. See `round3/49152-fixed-tile-evidence.txt`.

All three engine flags are opt-in. A tracing result covers the observed prompts, tensor rows and execution path. Use native IDs from the uninstrumented suite for the token-parity and speed decisions.

### Timings

Each cell lists 49,152 / 65,536 prompt IDs in tok/s. Full-suite rows use the per-size median for three prompts. Case-1 rows are one prompt per size.

| Engine and arm | Prefill | Decode |
|---|---:|---:|
| Original SYCL, plain case 1 | 423.72 / 398.54 | 10.88 / 10.42 |
| Original SYCL, MTP depth 2 case 1 | 408.55 / 379.92 | 21.21 / 18.12 |
| Rebuilt SYCL, deterministic flag off, MTP depth 2 case 1 | 406.57 / 379.39 | 21.11 / 18.07 |
| Deterministic GEMM, plain first | 424.31 / 402.05 | 10.84 / 10.43 |
| Deterministic GEMM, plain repeat | 423.44 / 401.27 | 10.83 / 10.43 |
| Deterministic GEMM, MTP depth 2 | 405.20 / 380.49 | 21.21 / 18.04 |
| All three flags, MTP depth 2 | 404.71 / 380.80 | 21.32 / 18.19 |

The original case-1 plain and MTP arms matched 0/2. With deterministic GEMM alone, both plain launches matched all six full sequences. The first plain and MTP suites matched 2/6. First native-ID differences on 49,152-1, 49,152-2, 65,536-1 and 65,536-2 occurred at output tokens 76, 9, 91 and 9. The same-image deterministic flag off/on comparison for MTP kept both case-1 sequences identical. Decode changed by +0.49% at 49,152 and −0.16% at 65,536. Prefill changed by +0.47% and +0.29%. This pair showed a sub-0.5% cost or gain.

The earlier 128K quality check used 116,878 input IDs. The 1,024 microbatch gave 325.58 prefill tok/s versus 285.31 for the 512 baseline (+14.1%), and 359.14 s versus 409.81 s to first visible output. Both scored 10/10, with byte-identical answers. Decode was 21.39 versus 21.42 tok/s. The 1,024 arm used 25,615 MiB total GPU memory and stayed within the GPU0 cap without offload. See jobs 0608 and 0900-speed3-01b.

The uninstrumented MTP arm with all three flags emitted the same six sequences and accepted the same draft counts as MTP with deterministic GEMM alone (167/233 and 161/242). It matched two of the six sequences from the repeated plain reference. The one-prompt improvement in the traced graph did not carry to that uninstrumented MTP comparison.

### Build and setup evidence

Capped N5 builds and ABI checks passed for the copy-only overlays. Image suffixes `-b`, `-c`, `-d`, and `-e` are under `autoengine-llama:5f60181-speed-r3`. The code is in MS02 worktree `wt/speed-ideas-3`, branch `speed-ideas-3`. The trace tools and native captures are in `wt/speed-ideas-3/tools` and `round3/results`. The new capture command requires a corpus and at least 49,152 native IDs.

The first P1 job hit ENOSPC during SDK staging. Moving the partial SDK out of the root filesystem reclaimed 4.4 GiB, and the owner’s relocated P1 retry completed all nine tasks. Another setup failure came from the runner's lock process-name check. The runner now verifies the inherited exclusive lock on the correct file descriptor, and the retried smokes and measurements completed. See `round3/CHECKPOINT.md` for job IDs and retry details.

## Round 4 — 2026-11-20

All model measurements use uncached native prompts of 49,152 or 65,536 IDs. Image a adds fused-FFN tracing. Image b adds fixed-width fused GLU and two plans that share q8_0 attention K blocks across verification rows. Image c adds overlapped relay uploads. Image d skips draft query attention and FFN during cache-only catch-up.

- The image-a traced pair on 49,152-2 differed at token 9 (9238 versus 13987). The first width-1 versus width-3 mismatch in the comparable verification records was the input to layer 3's attention output projection. Current FFN trace alone did not establish exactness or a gain.
- The six-image-a plain sequences matched the prior fixed-tile and aligned-prefill plain baseline 6/6 (round 3 job 22). They matched the prior deterministic-GEMM-only baseline 3/6 (round 3 job 18). Image-a plain medians were 429.47 and 401.35 prefill tok/s and 11.28 and 10.80 decode tok/s at 48K and 64K.
- The earlier asynchronous KV-in-RAM trace submitted every split of the first large prefill graph. The final GPU split followed a 12 MiB CPU-to-meta attention activation copy. Split submission alone cannot identify the failing op. The new completion trace waits on each activation copy and compute split.
- Separately, the native-context UB256 load sample is in a Level Zero event wait before KV allocation. The exact shipped SYCL image maps 0x32d2e6 to the return address of the quantized weight-padding memset wait in ggml_backend_sycl_buffer_init_tensor. A default-off compute-kernel alternative is building on N5 at 4e9a9abb. Both paths zero the same padding bytes.

Image-a MTP control finished all six cases. Median prefill was 403.73/379.91 tok/s and decode 21.22/18.13 tok/s at 48K/64K. It matched 1/6 of the same-image plain sequences and 2/6 of the round-three deterministic-GEMM-only plain reference. Same-image first differing token numbers were 76, 9, 92, 9 and 66.

The completion-traced KV request reproduced the disconnect after every scheduler split and activation transfer in the first 512-token target microbatch completed. The fault window is now after target compute, where MTP copies hidden state to host memory. The native-capacity padding-kernel build got past model initialization and allocated 3,264 MiB of CPU KV. GPU1 next refused the draft graph's 1,198 MiB compute buffer with 58 MiB usable. A smaller independent draft microbatch and a revised split are queued against the same engine.

The native retries first hit the GPU0 cap at 10,271 MiB (14b), then missed the GPU1 draft scratch request by 92 MiB (14c). Seven host layers reached health with 11,169 MiB on GPU0 (14d) and were excluded. The harness now explicitly checks the GPU0 cap at ready and completion. At ten host layers and the original 8150:14255 split (14e), the 262,144-context server reached health in 11.9 s and exited rc=0 at 9,659 MiB of GPU0 use. Target KV used 5,440 MiB of RAM. Target and draft used q8_0 K/V and microbatches 128 and 64 respectively. This is allocation and warmup evidence. The 48K output-traced run 15b still disconnected after the first 512-token target graph and 10 MiB hidden-state read both completed.

The image-b alignment pair matched all 24 emitted IDs on the traced 49,152-2 prompt. The trace checker matched all 514 sampled hashes for each of the first three verification rows compared with single-row greedy at positions 49,152–49,154. Image a had mismatched 490 of those 514 samples for the first row. This is evidence that the aligned plan fixed the first measured divergence. Timings with trace remain diagnostic only.

Image-b plain decode was 11.30/10.79 tok/s at 48K/64K. The aligned kernels changed the greedy sequence on five of six prompts versus image a and on three versus the round-three deterministic-only reference. For the 49,152-2 screen case, image-b greedy matches the deterministic-only reference across all 96 tokens.

The uninstrumented image-b MTP screen matched both the same-image and deterministic-only greedy references for all 96 IDs twice on the 49,152-2 prompt. Decode was 22.20 and 21.99 tok/s, a median of 22.10 versus 20.08 on the image-a MTP control for this prompt (+10.0%). Prefill was 408.12 and 401.55 tok/s. All requests had zero cache hits. This is one prompt evaluated twice. Full-suite and 23 tok/s validation remain open.

Draft acceptance on that case moved from 54/82 to 61/66. It is an end-to-end gain on the same input, with a different emitted sequence and different acceptance from the old MTP arm.

On 49,152-2, two repeats per arm preserved all output IDs and 61/66 draft acceptance. The event-ordered relay took the median from 22.10 to 22.60 tok/s. The new side upload queues took it to 22.83 tok/s (+1.0% versus event-ordered). Both relay modes logged successful activation and self-tests in target and draft contexts.

The narrowed gate diagnostic stopped while resolving split state at the second microbatch. The KV peer's fix at 2fbe3b5e invalidated stale split-state entries before graph allocation. Image I completed the 49,152-ID request with four RAM-held target layers and depth-two MTP. It measured 142.20 prefill and 12.14 decode tok/s, versus 355.87 and 20.96 for the GPU-only control. GPU0 had 7,482 MiB in use at finish. Output first differed at token 37 of 64. The prefill crash was cleared on this input. Mixed-KV output parity and native-length recall remain open.

The combined image-f validation (job 1100-speed4-21) passed all six same-kernel MTP-versus-plain sequences: 576/576 native IDs, three uncached 49,152-ID inputs and three uncached 65,536-ID inputs, 96 output IDs each. The plain reference is image b with fixed fused GLU, fixed XMX decode tiles and shared-K plan 2. This establishes parity for that aligned arithmetic path; it does not restore the previous greedy sequences (1/6 against image-a plain). GPU0 finished at 8,351 MiB, below the 10,240 MiB cap.

Decode by prompt was 19.68/22.90/20.25 tok/s at 48K and 18.32/18.39/19.85 at 64K, medians 20.25 and 18.39. Median prefill was 403.74 and 376.77 tok/s. The 23 tok/s gate did not pass. Different prompts had different draft acceptance: 55/80, 61/66, 57/75 at 48K; 55/79, 55/78, 58/72 at 64K. The earlier single-prompt screen was the strongest acceptance case, so its speed is not the suite median.

Catch-up-only job 20 hit an engine setup assertion before timing: output-ID input was registered but pruned from the KV-only graph and had no allocated buffer. Commit 23e10c2d registers that input only for graphs that consume it. The N5 build and no-device ABI check passed; copy-only image g and the same uncached 48K screen are queued as job 23. This setup failure is not a performance or model verdict.

The full MTP validation also matches 3/6 sequences against each repeated round-three deterministic-GEMM-only plain reference (job 18), and 1/6 against the fixed-tile/aligned-prefill plain reference (job 22). All compared prompt-ID hashes match.

The repaired image-g KV-only catch-up screen (job 23) completed rc=0 with the same 49,152-2 prompt twice, no cache hits, all 96 IDs unchanged and the same 61/66 draft acceptance. Decode was 23.66 and 23.42 tok/s, median 23.54, versus image-f catch-up-off 23.08/22.79, median 22.94 (+2.64%). Prefill was 417.73/412.29 versus 401.80/408.16 tok/s for the off control. GPU0 finished at 8,311 MiB. The setup assertion is repaired, not abandoned. This clears 23 tok/s on the repeated screen case only; it is not a six-case median result.

Full image-g validation job 1100-speed4-24-catchup-final is queued as one launch with all six 48K/64K prompts and no repeat capture. A peer's running 241K KV-recall job 1000-kvhost-23b has est=160 minutes and timeout=15000 seconds; it is unchanged. The speed report is sent at this clear result rather than waiting past the round budget. Retain the pending job and inspect its eventual native-ID capture against image-b plain and image-f job 21. No Flash-Next or Flint measurements were added. New shared-KV optimization belongs to the Gemini peer on speed-ideas-5; round four makes no further changes in that area.

Keep the opt-in aligned arithmetic and relay modes as measured candidates, and keep the repaired KV-only catch-up flag for full-suite validation. Do not claim original-plain parity or a 23 tok/s suite median. Next ideas by expected benefit: overlap the draft head with independent target/relay work while keeping hidden state on-device; reduce small cross-GPU reduction/host submission overhead using the existing event protocol; extend exactness checks across split-K tile boundaries and longer generated sequences before broader rollout. The Gemini shared-KV work proceeds separately.
