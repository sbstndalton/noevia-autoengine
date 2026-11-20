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
