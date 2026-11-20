# B50 speed round 3 checkpoint

Owner steering at 15:33Z: prioritize 27B target determinism. Leave the Flash-Next jobs in held and the existing P1 and max-context jobs to evalq. Use MS02 evalq for GPU runs, N5 for builds and only the current worktree for engine changes. Pause optional work until exact greedy parity and at least 23 tok/s at 14K. First report to the requested controller thread when finished or around 19:30Z.

## Current evidence

- Candidate microbatch 1024 passed smoke and 128K before the priority change. Matching 116,878-input-token context prompt and identical answer SHA-256. Prefill 285.31 to 325.58 tok/s, 10/10 both, 21.42 to 21.39 decode, 25,615 MiB total GPU peak and 9,563 MiB sampled on GPU0. Scorecard rows added.
- P1 0900-speed3-01c was left to run and exited rc=1 after the root filesystem reached ENOSPC while SDK staging was in progress. Its logs are incomplete. The attempted compiler staging files were moved to /tmp/noevia-speed3-sdk.N3j6v6bL/sdk, preserving them and recovering 4.4 GiB immediately. Root recovered to 24 GiB available afterward. The 0628 max-context job exited rc=6 independently of round-three tracing; keep its owner job untouched.
- Round-three branch speed-ideas-3 in wt/speed-ideas-3 at 94be7ba5. The new opt-in GGML_META_TRACE fingerprints full first, middle and last rows on both GPUs before and after each tensor-parallel reduction. GGML_META_TRACE_SUBGRAPH=N records individual nodes inside one selected subgraph. llama-context traces target and draft ubatch kinds, positions and widths.
- Matching N5 libggml-base and libllama built and copied into autoengine-llama:5f60181-speed-r3-a, manifest 0ec683cc9f370c4edc76a9700403b8b42e371941cc1b24f0c21f716ed9a0f76f. ABI and existing CPU checks passed. Scope carrier GGML-SYCL binary is the original 5f60181-master binary.
- The 0900-speed3-10 jobs trace the existing UB512 q8_0 two-GPU tensor split 8150:14255 on 4K/14K case 3, two fresh launches each of plain and depth-2 MTP, with 8 emitted tokens and ranked target logprobs. Both new config smokes passed. The trace logs and native token IDs are in results/ladder-speed3-10-*.

## Exact next action

Compare the first mutually identifiable target batches with tools/tp-trace-compare.py. Check plain/plain first, then plain/MTP across the first shared prefill and verify-input position. If the first mismatch occurs before the collective, instrument the first differing subgraph; if it first occurs after the collective, investigate its BF16 payload/order and staging. Treat synchronization in the tracer as a possible perturbation. No nondeterminism fix has been validated yet.



## 16:11Z update

The owner now requires at least 49,152 native input tokens for every measurement and only load checks in smoke. The previous 10 and 10d runs are localization leads only. Both showed the first sampled difference upstream of any layer-3 attention or collective at GPU1 Vcur-3 (and later Kcur-3). The op trace found a 768 x 512 output for the GPU1 value projection. Model header types are Q5_K for V and Q4_K for K. The target attention path for the first short-run ubatch itself was TILE, downstream of the first V difference. Do not use those short-prompt logs to claim the long-prompt root cause.

Branch speed-ideas-3 now has 7618574e for projection/input and full-logit hashes plus the 48K floor, and 386df038 for the opt-in GGML_SYCL_DNN_DETERMINISTIC oneDNN matmul primitive. The second tracing build image -b is packaged from exact N5 artifacts and uses the original SYCL .so. The code in run-arm.sh enforces the minimum before start, uses synthetic ctx-corpus.txt, skips the short request warm-up, and smoke checks health/props only.

Jobs 0900-speed3-14* will reproduce the root cause on 49,152 inputs with 57,344 context, two launches each of plain and depth 2. The trace collects vendor GEMM implementation, full V/K inputs, sampled per-op activations, and full target logit hashes without using these runs for speed. Jobs 0900-speed3-15* measure one case at 49,152 and at 65,536, both at 73,728 ctx and UB1024. These jobs follow the separately queued P1 retry. Only our own 10d files were reordered earlier to gather operator evidence before the P1 retry; the retry is now running.

The N5 original-SDK build is underway in n5-sycl-v5.log, session 61280, and compiled past the failed startup stages. V1 failed on ocloc's newer GLIBCXX. V2 added the matching libstdc++ alias and resolved that error. V3's LIBRARY_PATH alone did not supply driver defaults. V4 added the explicit runtime flags and isolated a missing libirc_s.a. V5 supplements the static C/C++ support archives and is compiling GGML-SYCL for bmg_g21. The SDK archive stays in the isolated out directory.

Next: inspect 48K Vcur/Kcur full input hashes and the first differing sampled output across plain repeats, and identify the vendor primitive from the verbose line. Package the N5-built GGML-SYCL library in copy-only image -c alongside the image -b trace changes. Run 48K/65,536 full six-prompt native checks with the deterministic mode off/on only as needed to isolate the cost and 2 plain launches, then compare with depth 2. If width-dependent drift remains, use the first verify row at pos=49152 to localize it. No new probes below 49,152. Deadline around 19:30Z for the single parent message.


## 16:24Z update

N5 SYCL AOT build succeeded in n5-sycl-v5.log. New copy-only image autoengine-llama:5f60181-speed-r3-c passed the server ABI check. Manifest 6b121b99914b15e9ea64f3e5269431be3fe92736acccf834d3ee42c82df5e1f1. SYCL library SHA-256 9e7073b150ac3191d986b360b226aa1b8965312758e25cdffd68ef0416b61be4. Branch at 24700117, no remote. The offline N5 harness mock verified two measured completions totaling 49,152 and 65,536 input IDs and zero short warm-up requests.

Queued after 14/15: 16 plain flag-on, two 49,152-input launches with the same UB512 trace; 17 same-image MTP flag-off control at 49,152 and 65,536 with UB1024; 18 UB1024 flag-on, six 96-output prompts (3 per size at 49,152 and 65,536), two plain and two MTP launches. P1 retry was already running and these jobs follow it in the queue. Inspect every candidate log for the deterministic primitive activation marker before claiming effects. Timer observer SSH exec session 66919 reports 14/15 milestones.


## 17:32Z update

Jobs 14 all passed using a single 49,152-ID prompt in each of four fresh launches. The first observed difference in both plain/plain and MTP/MTP occurred on GPU1 in the first 512-token prefill block, at the block-3 Q5_K value projection Vcur-3. Full weight and activation hashes were identical on all four launches (52ad167c3eaa053a and aaad6adcabe7d167), and sampled Vcur outputs differed. Kcur-3 later differed too with the same activation hash and stable Q4_K weights. Vendor logs identify gpu:1 oneDNN jit:gemm:any, F16 input and weights, F32 result, 1x768x5120:1x5120x512. The first target logit hash varied before drafts, and actual target verification at 49152 used 3 rows versus plain's 1. These comparisons identify the first measured unstable op upstream of the collective, full attention, and KV dequant. They do not establish the library's internal reduction order. All four eight-token diagnostic outputs matched. Evidence in 49152-operator-evidence.txt.

Uninstrumented original image -b MTP control 15b first had 21.21 tok/s at 49,152 and 18.12 at 65,536 (case 1, 96 output IDs each, draft accepts 56/76 and 52/85). Plain control is in flight. P1 retry completed rc=0 and the 17:06 usage check returned L0 at 7%. Next action is compare 16 flag-on plain traces with identical settings, then verify 17/18 speeds and token parity. Continue only the 27B determinism work.


## 17:53Z update

The required floor is 49,152 native prompt IDs for every measurement. This supersedes the earlier 14K goal context. Timing uses 49,152 and 65,536 prompts. Stage 15 flag-off baseline case 1 measured plain decode 10.88 / 10.42 and MTP depth 2 decode 21.21 / 18.12 tok/s respectively, with 0/2 exact plain/MTP sequences (first changes at tokens 76 and 91).

Stage 16 reproduced exact plain repeats on the 49,152-ID trace prompt at UB512. Across two starts, all 106 ubatch records, 62,508 tensor/graph fingerprints, 1,696 full tensor-input fingerprints, and 16 full target-logit reads matched. oneDNN verbose showed attr-deterministic:1 on the affected GEMM. Evidence is in 49152-flag-on-evidence.txt.

Stage 17 is the same-image -c, flag-off MTP cost control at UB1024. Stage 19 (jobs keyed 17za and 17zb) is the exact settings match to stage 16 with MTP depth 2, so it can isolate first prefill or verify mismatch after eliminating plain repeat drift. Stage 18 is the uninstrumented, UB1024 flag-on six-prompt suite across two independent starts per arm. Use native IDs to quantify plain repeats and cap parity. Stage 18 all jobs queued. Check scorecard and phase completion around 19:20Z. Send the single requested parent-thread update by about 19:30Z.


## 18:07Z update

Same-image stage 17 flag-off MTP produced exactly the same two case-1 sequences as the baseline image, with 21.11 / 18.07 decode and 406.57 / 379.39 prefill across 49,152 and 65,536 input IDs. A fragile lslocks process-name assumption caused a set of jobs to exit before launch at 17:53Z. Script now confirms evalq gave it the inherited FD 9 exclusive flock and that it points at b50.lock. A held vs unlocked synthetic descriptor check passed. Retried stage 19 and both stage 18 smokes passed. All eight jobs are watched by one until-loop SSH session 70798.

Stage 19, deterministic GEMM on, shows all comparable same-shape named rows matching through prefill except the last prompt block at 49,148, whose four rows end at input token 49,152. Both arms match all three sampled rows through layer 63 attention and before its FFN. Plain crops that FFN to 1 row, MTP uses 4. Matching final-row inputs to the FFN section therefore give different outputs and the first full target logits differ (7da97986e4e1d78d vs b4c607be0717b3ee). The first verifier row at position 49,152 differs by layer 0 linear attention output *before* reduction, with 1 vs 3 width. The eight diagnostic output IDs match. See 49152-flag-on-verify-evidence.txt.

Added opt-in LLAMA_QWEN35_ALIGN_PREFILL_FFN to keep full width through the final FFN in plain Qwen35 when prefill outputs are cropped (8e1d8aa3). N5 overlay build passed and copy-only image -d (manifest 595c42f2ba8a437163f930fb7975dedd1e5546dd7d911e7fd0a8ec2a98193446) passed ABI. Stage 20 pair uses -d and both opt-ins on 49,152 IDs, with subgraph 0 per-op traces for verify localization and full first-logit hashes. It will start immediately after the first uninstrumented stage 18 MTP timing. Repeat labels in stage 18 are timing-lockrepeat. Usage at 18:05Z was 8% actual, L4 projected for new agent launches; no new agents here.


## 18:35Z update

Stage 18 MTP initial passed its full six-prompt uninstrumented capture. Medians 21.21 / 18.04 decode and 405.20 / 380.49 prefill at 49,152 and 65,536. Stage 17 vs 18 case-1 token IDs match 2/2. Flag-on decode deltas +0.49% and -0.16%, prefill +0.47% and +0.29%, same -c image. First plain timing started around 18:31Z, stage 18 repeats still queued. The opened SSH until-loop for these arms remains session 70798.

Both stage 20 smokes and timings passed. With both flags, exact first target-logit FNV is 1cd7a572b72d7878 across plain and depth 2. Per-op trace with identical first-row normalized activation on both GPUs (eedbdc0b6ce8a949) found first matching-width tensor mismatch before the convolution at block-0 Q5_K QKV MUL_MAT. GPU0 row0 c2ea3cb2ba3f1587 vs abf1f52efc69adbe (1 vs 3 rows); GPU1 likewise. The retained convolution state fingerprints agree on GPU0, and the first eight output token IDs match. Evidence in 49152-prefill-aligned-evidence.txt. This separates the last-FFN prefill effect from the decode-width effect.

Added opt-in GGML_SYCL_XMX_FIXED_DECODE_TILE in fb079a42. It uses the same masked four-row-width XMX kernel for 1-4 columns on supported reordered weights and enables these types at width 1. N5 build n5-fixed-decode-tile.log, exec session 52002. If passed before the next timing slot, package -e from -d with only N5 GGML-SYCL library and add one paired diagnostic with all three flags, 49,152 IDs and subgraph 0. Main stage 18 suite runs separately. Need finish report by about 19:30Z and ensure all scoped GPU work settles before 20:00Z. Exact source/branch log in wt/speed-ideas-3. No parent message yet. Usage at 18:32Z returned L0 at 8% actual.


## 19:00Z update

Initial flag-on 18 suite passed both arms (6 x 96 outputs each). Plain 10.84 / 10.43 decode, 424.31 / 402.05 prefill, MTP 21.21 / 18.04 decode, 405.20 / 380.49 prefill. Cross matched 2/6. Other cases split at 76, 9, 91 and 9. Both use 49,152 and 65,536 native IDs, UB1024 and 73,728 context. Stage 18 plain repeat started 18:58, expected by 19:16Z.

N5 fixed four-column XMX build passed. Copy-only -e manifest 4e13d30c37a70d1a09000e884702670a062f7f35ba476ac9164ac6124ef9cafa with SYCL lib hash 953f7b49d718f41621d2785750a2cb8842f5a830f28832a6445f80710e07b9c1; ABI passed. Stage 21 paired trace used identical plain/MTP first logits, then matched first Q5_K QKV row at 49,152 on the two GPUs (abf1f52efc69adbe and be3c616b8af8c387). First comparable named tensor-parallel boundary still differing was ffn_out-1 on GPU0 before its reduction. Raw first verifier logits need not be identical. Whole 96-token sequence matches between -e plain and MTP, and to the -c plain 49152-1 control. Drafting exercised. Evidence in 49152-fixed-tile-evidence.txt.

Preserved the queued old -c MTP repeat as a file in round3 and replaced it with -e 22 MTP uninstrumented full six-prompt measurement, same 73,728 context and UB1024, all three opt-in flags. It follows the -c plain repeat. Verify using native token IDs against both -c plain launches and capture exact throughput. No relation to the original stage 18 flag-on timing beyond same suite and method. The old until-loop remains session 70798 for plain repeat; it times out at 19:30Z, then monitor the new stage 22 if needed. Parent update still owed once, around 19:30Z after the long-arm evidence. Do not pass the 20:00Z stop.

## 19:37Z update

The -c plain repeat passed and matched all six 96-token sequences from the first plain launch. Repeat prefill/decode medians were 423.44/10.83 and 401.27/10.43 at 49,152 and 65,536. Scorecard updated.

The uninstrumented -e MTP run with all three flags finished rc=0 at 19:36:18Z. Prefill 404.71 / 380.80, decode 21.32 / 18.19 tok/s. It matched all six -c MTP outputs and both size-specific draft counts, and matched two of six -c plain outputs. The uninstrumented -e plain run started 19:36:38Z. Use its tokens.json against -e MTP and -c plain. The old MTP repeat remains preserved in round3.

Sent the one requested controller message (message ID message:mcp:51ce07a8-97a8-4cc0-85a3-7a1f30df27a0:thread-send:b50-speed-round3-2026-11-20-final). Do not send another controller message. Finish RESULT.md, ladder LAST ITEM and scorecard after the final arm, and stop before 20:00Z.
