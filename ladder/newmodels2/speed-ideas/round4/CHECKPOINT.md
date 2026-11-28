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

## Relaunch 20:17Z

The B50 router permitted Codex. Usage was 9% weekly, projected L4 for new launches; this active assignment continues without any agents launched. The parent reconfirmed this relay owns only speed-ideas-4, its scratch files/images and 1100-speed4-* evalq jobs. The KV-in-RAM peer retains 1000-kvhost-* and gets the queue's earlier sort order.

- Image -a and both probes completed. At pos 49152 on prompt 49152-2 the fused IQ4_XS activation changes with width 1 versus 3 despite identical input hashes. The IQ4_NL down output matches bitwise on both cards. The first mismatching reduced output is layer-3 attention. Initial full logits match; the row-0 verification logits differ and the traces still emit different token 9.
- 07f05067 adds fixed-width masked fused GLU and a 27B long-q8 DPAS verify plan. Plan 1 holds the same split layout with two score tiles per K load. Plan 2 shares the loaded K block across up to three score tiles, with unchanged V accumulation. N5 build and no-device ABI passed; scratch image-b records the hash. Controls 03/04, paired 05/06 traces, paired 07/08 full suites, and split-K control 09 were staged through evalq. Every full suite has three 49,152-ID and three 65,536-ID prompts, 96 output tokens.
- 74f0cac0 adds side upload queues gated on each last scratch consumer and independent relay signal per ready sender as B50LINK=3. N5 Rust unit tests passed 50/50, including both-direction early delivery and a timeout after one direction released. N5 is rebuilding SYCL for copy-only image -c. Compare mode 2 and mode 3 on the same candidate at 48K before interpreting the speed or claiming overlap is beneficial.
- 6218e0b1 adds an opt-in KV-only graph for output-free 27B draft catch-up. The source preserves the existing K/V projection and storage path. It skips query attention, FFN and head that have no consumer for that graph. It needs an N5 libllama build after -c and a 48K/64K comparison against the same engine with the flag off.

Next: once each pair finishes, use tools/engine-token-check.py compare and tools/tp-trace-compare.py at 49152. Compare to the round-three deterministic plain reference as well as the local plain arms. Run relay and KV-only arms after the new smokes. Record RESULT.md and a dated LADDER.md line, then send the single controller report by about 00:08Z.

## Resume 2026-11-20T21:00:44Z

- Confirmed exclusive assignment for both tracks with controller. KV records are in agents/newmodels2/kvhost. The relay N5 build finished. Existing speed jobs are advancing. The traced KV prefill submitted split 33/34 after copying attn_pregate-15 (12 MiB); asynchronous submission leaves the first failing op unproven. Native UB256 sampled Level Zero urEventWait in SYCL weight-buffer allocation, before KV. Next build KV-only draft library on N5 and package the relay overlay.

- Relay image c passed no-device ABI and version checks (sha256:d1f3612261a291ee1bdc987b8f07c1945783cd9b12293a7b21efce86ab1e3af4). Comparative relay mode 2/3 jobs 10/11 queued for the same 48K and 64K cases.

- KV host diagnostic patch split-trace-wait.patch records destination completion for each activation transfer and each compute split. Building only on N5. Keep tracing optional because it serializes the graph and can hide scheduling races.

- Image d passed N5 hot-expert checks and no-device ABI. Same-image KV-only catch-up off/on jobs 12/13 queued against 48K and 64K inputs. Check the MTP KV-only graph log in the on arm, then compare full sequences, acceptance and timing.
- KV host completion-trace image passed N5 split graph checks for 1/3/64 rows and the no-device ABI. Queued 1000-kvhost-13a/b with four host layers and exchange chunking disabled. Its raw trace should distinguish copy completion from dependent compute. This is a diagnostic trial.
- Image a 48K trace still differed at emitted token 9. Same-image width 1/3 trace matches until the inputs to layer-3 attention output projection, then 490 of 514 compared records differ. The proposed shared-K plan specifically aligns launch geometry for that hypothesis.

- Native load stack resolved with addr2line and objdump. Offset 0x32d2e6 is immediately after event::wait in ggml_backend_sycl_buffer_init_tensor, waiting on the queue memset of quantized padding. Added default-off GGML_SYCL_ZERO_PADDING_KERNEL to zero the same bytes and wait using a device kernel. N5 rebuild started at 4e9a9abb.

- Padding kernel compiled and linked on N5 and the overlay passed the no-device ABI. Staged 1000-kvhost-14a against the prior G 262144-context UB256 sampling configuration with the zero-padding kernel on. Copied the prior scoped config because the queue helper rejects a slash in LD_PRELOAD. Compare the exact startup phase and allocator logs against 12a before any verdict. The evalq service has a 09:00–09:30Z start guard.

- Image-a full MTP control 04 completed rc=0. Same-image greedy parity 1/6 (token 9 first difference), round-three deterministic-only parity 2/6. MTP medians 21.22 and 18.13 tok/s decode at 48K and 64K. KV host completion trace next in queue.

- KV 13a loaded. 13b still exited on a 49,152-ID request, but all final split 33 copies and the entire 3,146-node final GPU split completed. The fault window is after target graph compute. MTP logs explicitly say h_nextn rows are copied to ordinary CPU output memory (meta has no events). Instrument output extraction before choosing a transfer fix.
- KV native 14a with padding kernel got past model tensor init, six host layers (3,264 MiB host KV), and target compute buffer (1,208 MiB). GPU1 then refused 1,198 MiB for draft scratch with 58 MiB usable. Staged 14b using UB128, independent draft UB64, and 9100:13305 split to reduce GPU1 peak while keeping the guard. No capacity verdict yet.

- Added output-trace.patch atop the completion trace to mark h_nextn submit and completion. N5 build in progress. This diagnostic isolates the post-compute failure without changing activation bytes.

- Output-trace image passed N5 graph checks and no-device ABI. Queued KV 15a/b with the same 48K input and the post-graph hidden-state read trace.

- Native 14b hit rc=96 with 10,271 MiB versus a 10,240 MiB cap. Kept target UB128 and draft UB64, shifted the split back to 8650:13755, and queued 14c. Guard and production reserve are unchanged.

- Native 14c got through target UB128 and draft KV with the revised split. Draft UB64 requested 1,067 MiB with 975 MiB usable on GPU1. 14d moves one more full-attention cache to RAM to cover that 92 MiB gap. Same engine, guard and 262144 capacity target.

- Native 14d allocated both contexts and reached health, but reported 11,169 MiB on GPU0. Excluded it because it exceeds the 10,240 MiB cap. Added explicit cap checks at ready and completion to the KV harness, so short smokes cannot mark an over-budget load as passed between watchdog polls. Queued 14e with ten host layers and the original split to reduce both GPU peaks.

- 15b confirmed the 10 MiB h_nextn read completed after the first 512-token target microbatch. The crash still happened before the next scheduler split. Added transition trace from entry through memory context, graph build/allocation and input staging for the next microbatch. Building on N5.

- Native 14e passed rc=0 with 262,144 allocated context, GPU0 9,659 MiB at ready and finish, 5,440 MiB target KV in CPU RAM, target UB128, draft UB64, q8_0 K/V in both contexts, and the original 8150:14255 split. The server listened after 11.9 s. This is a capacity smoke only. Full-length requests still depend on fixing the prefill crash.

- Ubatch-transition trace passed N5 split graph tests and no-device ABI. Queued 16a/b to locate the last step before the next target scheduler split.

- 16b completed target ubatch at pos 0 and its h_nextn read. At pos 512 it applied memory state and built the graph, then faulted during allocation before input staging. The host kernel recorded BCS copy-engine page faults on both cards in the same window. Building allocator markers and will overlay the already built padding kernel to exercise the newly isolated path.

- Allocator-trace overlay passed N5 graph checks and no-device ABI. Staged KV 17a/b with padding-kernel on and stage traces through split graph and allocator reservation.

- Image-b 05/06 traced pair finished rc=0 on 49152-2. All 24 output IDs match. At the first width-3 verification batch, compare each row against sequential plain at pos 49152, 49153 and 49154. All 514 comparable operation samples matched per row, including the previously differing layer-3 attention projection input. Tracing slows decode (17.31 MTP tok/s), so use uninstrumented 07/08 for the speed and full-suite decision.

- 17b still reproduced the prefill crash with padding-kernel on. Graph placement was unchanged. It entered ggml_gallocr_alloc_graph on the reused reservation and never reached a new reservation. Added markers around the reuse check, buffer reset, and individual tensor initialization. Building the next diagnostic on N5.

- Tensor-allocation trace passed N5 and no-device ABI and is queued as 18a/b. If it isolates a reuse/reset failure, try a minimal allocator fix before another capacity run.

- First uninstrumented image-b plain sequence (49152-1) differs from image-a plain. Added verify plan 3 at b55c409b, which retains the single-query staging, tile size and split-K reduction for each verifier row. This is a separate candidate for parity against the earlier greedy path. N5 build in progress.

- N5 CPU-backed meta tests reused one mixed-placement scheduler at 256, 512, 512 and 256 visible keys with 64 query rows each. They matched the CPU reference exactly. The synthetic check does not reproduce the device-specific failure. Source is in wt/kvhost-split/out/kvhost-split/test-scheduler-reuse.cpp and output is in scratch kvhost/n5-scheduler-reuse.log.

- Plan 3 built and passed no-device ABI. Staged 1100-speed4-14/15 pairs on four prompts, including 49,407 IDs immediately before a 256-key boundary. Check same-image parity and compare overlapping cases against the fixed-tile and deterministic-only greedy baselines.

## Efficiency order
The earlier worker quiesced and moved speed jobs 08–13 into held. This worker held 14/15 before they started and left running 07 alone. Job 16 is a new screen of the image-b alignment candidate using one guarded launch, two repeats of the same 49,152 native IDs, and 96 output IDs. Use the existing 07 plain result for that case. No other speed arm is queued pending this result. Held jobs stay held. KV 18a/b is the existing new diagnostic configuration with a smoke dependency.

- Image-b 07 plain full suite completed. Medians at 48K/64K were 427.35/400.81 prefill and 11.30/10.79 decode. It matched image-a plain 1/6 and round-three deterministic-only plain 3/6. The 96-token 49152-2 sequence matches the deterministic-only reference and is the baseline for screen 16.

- 18b locates the second-microbatch failure to initializing attn_gated-15 after allocating its CPU-to-meta activation copy. Added a narrow gate trace and a check for missing mirrored RHS shard mapping. Building on N5 and staging no alternate gate path until this result identifies the failed boundary.

- Gate trace passed N5 checks and ABI. Staged KV 19 as one launch with its own GPU guard and health check followed by one 49,152-ID diagnostic.

- The controller reawakened the KV peer. I transferred sole KV ownership back to that peer. Its H engine change 30d57c3e binds each gate shard to the mirrored buffer offsets and its 19a/b live comparison is queued. Held my own pending diagnostic 19 to let H run first. This round continues as the sole speed-ideas-4 writer.

- Combined 16 screen, image b, 49,152-2, no cache hits. MTP decode 22.20 and 21.99 tok/s versus 20.08 image-a control on the same input (+10.0% at 22.10 tok/s median). Both repetitions matched all 96 IDs against same-image greedy and the round-three deterministic-only greedy reference. Next single speed arm is 17, image c relay mode 2 control. Read before mode 3.

- KV peer reports H (30d57c3e) loaded but 49,152-token prefill still disconnected. It controls next KV experiments and will report their results independently.

- 17 event-ordered mode 2 activated on both contexts. Two exact repeats matched 16, including draft acceptance (61/66). Decode 22.74 and 22.45 tok/s, same-case median 22.60. Queued only the corresponding mode 3 arm 18.

- Prepared image f combining image c relay and image d KV-only catch-up library. No GPU jobs staged for f pending the active mode-3 result. Loader and version verified without devices.

- Mode-3 18 activated both contexts and matched mode 2 on all IDs and draft counts. 22.93 and 22.73 tok/s, median 22.83 versus 22.60 (+1.0%). Queued image-f catch-up-off arm 19 as the only next speed test.

- With the 16/17/18 screens complete, runner head 8d433180 allows final multi-case validation to skip a second full-suite pass while retaining the in-job readiness check. Image f control 19 is staged and awaits the active KV peer test.

- KV peer's I engine 2fbe3b5e invalidates stale split-state entries before graph allocation. Its 20b first completed an uncached 49,152-ID mixed-KV request with depth-two MTP: 142.20 prefill, 12.14 decode tok/s, 37/52 draft acceptance, 7,482 MiB GPU0 at finish. Comparing 64 IDs to GPU-only control differs first at token 37. This clears the measured prefill crash. The peer owns further parity and native-length testing.

- Image f catch-up-off control repeated exactly, 23.08 and 22.79 tok/s. Activation of the overlapped relay was confirmed. Queued only catch-up-on arm 20 on the same image and input. Check the MTP KV-only catch-up log after it runs.

## Resume 22:40Z, Sol 6.1
Router b50 codex YES; usage 12%, L4 for new launches. No new agents. Accepted exclusive speed-ideas-4 writer assignment; KV peer unchanged. Active KV recall 21b retained. Queued combined six-case MTP validation 21 with image f, plan2, relay3, catch-up off, comparing image-b plain and both prior plain references. Queue 20 remains catch-up-only screen. Queued 22 plan3 one-case/two-request screen against existing references; no redundant held suites released.

## 23:19Z parity result and catch-up repair
Job 21 completed rc=0: 6/6 native-ID sequences (576/576 IDs) match image-b plan2 greedy, zero cached input tokens, GPU0 final 8351 MiB. 48K median 20.25 (19.68/22.90/20.25); 64K 18.39 (18.32/18.39/19.85). Only 1/6 match image-a greedy, so parity is to the aligned candidate's same-kernel greedy reference. Prior deterministic-only reference comparison remains to be recorded. Not a 23 tok/s suite pass. Held optional plan3 screen 22 because item1 now has 6/6 same-kernel parity and previous reference geometry is a separate candidate.
Catch-up-on 20 failed before timing with llm_graph_input_out_ids::set_input asserting on a graph-pruned tensor's null buffer. Fix 23e10c2d skips registering that unused input in KV-only graph; N5 build and no-device ABI pass, image g. Queued combined 23 same 48K-2 prompt x2, both uncached, behind the KV peer. No verdict from setup error; continue fixing/rerunning if the next path fails.
Controller assigned new shared-KV work to Gemini on speed-ideas-5. This agent owns only item1 exactness and item3 draft/relay overlap on speed-ideas-4; no writes to peer branch/worktree.

23 catch-up repair passes rc=0. Both 48K-2 requests preserve all 96 IDs and 61/66 acceptance: 23.66 and 23.42 tok/s, median 23.54, versus off 23.08/22.79 (22.94). Prefill 417.73/412.29. The setup assertion is fixed. Queued 24 as one six-case final pass, no second capture.
Optional 22's hold raced evalq's selected-file launch and it exited rc=127 after its file moved. This is cancellation bookkeeping, not an engine verdict. The held copy remains held because the six-case same-kernel exactness decision is already measured; do not interpret that rc as a failed plan3 model run.

## Report boundary 23:26Z
Source pushed: speed-ideas-4 @23e10c2d. No speed writer/build is running. Only untracked out/ build artifacts remain. Job 24 is QUEUED, not run, behind running peer 1000-kvhost-23b (160m estimate). No job is killed or altered. This is a clear partial-result report: 6/6 parity on image f at suite medians 20.25/18.39; image g screen23.54 and exact2/2. Final image-g six-case validation remains required. Next action: after job24 completes compare its tokens.json with job21 and image-b plain, report per-size medians and draft acceptance, then decide whether to retain KV-only catch-up. Do not re-run completed screen configs beyond the three-pass cap. The optional22 hold raced the queue and rc127 is cancellation only; held copy stays held.
