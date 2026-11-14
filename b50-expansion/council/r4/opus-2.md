# Council r4, member 2 (Opus): prefill, long context and KV cache

Written 2026-11-14 ~20:00Z. Read-only. I read code on the autoengine master working tree (`engine/llama`, master 3ab8509), the r1-r3
VERIFIED-PLANs and member-2 papers, the last 60 lines of b50-lead.STATUS.md, ITERATIONS, BACKLOG-ENGINE and the claim sheet. Evidence on disk:
- the 27B per-op profile at 4K / 32K / 128K (`agents/r1-flagsweep-27b-runs/prof-report.md`, job 0533);
- b50-link's null-exchange run (`agents/b50-link-runs/s2-step0/results.jsonl`, job 0501);
- r1-kv-once's kernel numbers (ITERATIONS 13:23Z);
- cache-check and top-k-mask server logs (`state/cache-check/*.log`, `state/topkmask/ab/*/server.log`).

I also read the other r4 papers (opus-3, opus-4, research-1/2) so that nothing here overlaps. No GPU, containers or evalq jobs.
Tags: **[M]** measured (cited), **[C]** read in code (file:line), **[E]** my estimate.

**Not repeated:**
- r1: 5 (exchange pipeline, in r1-prefill-xchg), 6 (padded-GQA TILE, dropped at +5.2 %), 7 (multi-row sparse FA, r1-sparsefa).
- r2: 4 (implicit causal mask), 7 (context-aware ubatch), 10 (MTP window), 11 (generation-time checkpoints).
- r3: 1 (state path), 6 (NVMe spill), 12 (oneDNN compile ahead).
- r4 opus-4 #1 (planner `--cache-ram`) and #2 (merged near-end split for short turns).
- KV quantisation or eviction (owner rule); KV offload (not needed below ~200K).

| # | Idea | Model | Gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | F16 K/V in the existing XMX (DPAS) decode attention kernel | 27B (Flash-Next draft) | 27B decode **+10-16 % @128K**, +7-9 % @64K, +4-6 % @32K, ~+1 % @4K [E from M] | M | inside the G2 gate; not bit-identical |
| 2 | Fill the 27B prefill exchange bubble: exchange copies on the copy engine, next segment's weights dequantised meanwhile | 27B | prefill **+5-9 %** (4K), +4-6 % (128K) [E from M] | M-L | bit-identical |
| 3 | Budget the per-slot context checkpoints in host RAM (planner) | both | long sessions: bounds 2-5 GB of unbudgeted RAM growth, protects Flash-Next's expert page cache, keeps chats cacheable | S | unchanged |
| 4 | Long prompts: take the P-4 checkpoint from the recurrent snapshot slots, with no 4-token pass, and read it off the TTFT path | both | **-0.2 to -0.35 s TTFT** per long prompt [M parts] | M | same semantics as today |

---

## 1. F16 K/V in the existing XMX (DPAS) decode attention kernel

**Evidence**
- [M, 0533 @128K] FLASH_ATTN_EXT is **36.8 % of a 27B decode pass**.
  - Per card per pass: 15.8 target calls (rows3) at 2.41-2.45 ms, 1.9 draft-head calls (rows1) at 3.05 ms, 0.6 rows4 calls at 2.43 ms: **~45 ms per card**.
  - At 32K the rows3 call is 0.638 ms and the rows1 call 0.80 ms.
- [M, r1-kv-once] The TILE kernel is **ALU-bound at 3 rows, not byte-bound**.
  - Reading each KV head once got nb 1 to 1,354-1,410 us, which is the bandwidth floor: 265 MB per call per card (129K cells x 2 KV heads x 1 KiB) at ~190 GB/s.
  - At nb 3 it stayed at 2,715 us. "the rest of FA at nb 3 is vector-ALU work in this kernel."
  - So padding TILE was the wrong tool. The rows need matrix units.
- [C] The tree already has an XMX decode kernel that groups all query heads of one KV head into one work-group (G <= 32 heads, <= 31 query tokens): `fattn-dpas.cpp`.
  - `ggml_sycl_flash_attn_ext_dpas_supported` (:51) accepts only q4_0/q8_0 K/V. Our F16 cache therefore never reaches it. In `ggml_sycl_get_best_fattn_kernel` (fattn.cpp:250) the DPAS check sits before TILE, so F16 falls through to TILE (:285).
  - The kernel already has the F16 DPAS helper (`fa_dpas_f16`, :142, `dpas.hf.hf` with f32 accumulation), which it uses for P.V. It already splits the keys over work-groups (`fattn_dpas_case`, :609-616) and combines the parts.
  - Only Q.K^T is integer: Q is quantised to s8 (:226-253) and multiplied with the raw q4_0/q8_0 blocks.
- r1 opus-2 noted that DPAS runs only with q4_0/q8_0 KV (r1/opus-2.md:249) and chose the TILE pad instead. That was measured and dropped. This item is the other branch.

**Change** (switch `GGML_SYCL_FA_DPAS_F16`, default 0)
- `fattn-dpas.cpp`:
  - `ggml_sycl_flash_attn_ext_dpas_supported` (:35-96): accept K = V = F16 when the switch is on (4-byte-aligned rows; head sizes as `fattn_dpas_head_ok`).
  - `fattn_dpas_kernel` (:205): replace `bool Q8` with a KV kind {q4_0, q8_0, f16}. For f16:
    - stage Q x scale as f16 in SLM (RTMAX x D x 2 B = 16 KiB at 32 rows, D 256), not s8 + per-block scales;
    - S = Q K^T by `fa_dpas_f16`, D/16 steps per 8-row tile and 16 keys;
    - `stage` (:296 ff.) copies f16 rows (RW = D/2 dwords; the odd-stride trick is not needed);
    - in P.V, read V f16 directly, with no block dequant. Online softmax, sinks, mask, split and combine stay as they are.
  - `fattn_dpas_case` / the dispatcher (:568-640, :706-722): instantiate D 256 (and 128) for f16; keep the `LG` large-GRF rule.
- `ggml-sycl.cpp:476` and `common.hpp:148`: read the switch next to `GGML_SYCL_FA_DPAS`.
- Optional stage 3, only after the item ships and r3 item 12 has its compile log: lift `FA_DPAS_MAX_Q` for F16 to ~128.
  - The use: short follow-up chunks at long context (32-128 new tokens) that would trigger a fresh oneDNN SDPA compile.
  - Take DPAS while the oneDNN key is not compiled yet. That is a TTFT fallback, not a throughput path.

**Expected** [E from M]
- 27B @128K: calls approach the ~1.4-1.5 ms floor. That is ~18 ms saved per card per pass of a ~148 ms pass (13.1 t/s at ~1.94 tokens per pass): **+10-16 %**.
- @64K: **+7-9 %**. @32K: rows3 0.64 -> ~0.40 ms, ~5 ms of ~95 ms: **+4-6 %**. @4K: ~+1 %.
- The MTP draft head's rows1 calls (3.05 ms @128K, slower than the 3-row calls today) gain the most per call.
- Flash-Next: its dense draft-head attention and the dense masked QSA path below the sparse threshold also take this kernel. Expect +1-4 % at 32K+; r1-flagsweep-27b's queued Flash-Next 64K profile (0611) gives the number.
- No VRAM cost.

**Effort / risk.** M, ~250 lines in one file plus tests. **C++ scope** (a kernel variant inside an existing kernel). Risk medium:
- Numerics change against TILE: Q rounded to f16, f32 accumulation, P in f16 as in the q8 path.
- r1-kv-once saw MTP acceptance move 0.561 -> 0.516 @128K with a different kernel, so acceptance is a gate here.

**Tests**
- test-backend-ops FLASH_ATTN_EXT, new F16 cases near tests/test-backend-ops.cpp:12871:
  - hs 256, nh 12 and 24, nr2 6, kv {256, 4096, 32768, 131072}, nb {1, 2, 3, 4, 8, 31}, mask, F16 K/V;
  - all OK vs CPU on SYCL0 and SYCL1 with the switch at 0 and at 1.
- Perf mode at kv 131072: nb 3 <= 0.65x of TILE, nb 1 <= 0.55x, else stop.
- One 27B job (<= 45 min), switch 0 vs 1 on the frozen config: fit128k decode @128K ABAB, a 32K probe, ae-speed @4K, needle 3/3 @128K, G2 + smoke 9, MTP acceptance at 4K and 128K.
- **Ship:**
  - >= +8 % @128K and >= +3 % @32K in both pairs;
  - @4K not below -1 %;
  - acceptance within +-0.02 at both lengths;
  - needle 3/3.

---

## 2. Fill the 27B prefill exchange bubble: copies on the copy engine, next segment's weights dequantised meanwhile

**Evidence**
- [M, job 0501] Null exchange (`GGML_SYCL_B50LINK_NULL=1`, timing only) on a 3.65K prompt: **428.9 -> 549.0 t/s (+28 %)** with the head; 451.9 -> 582.3 without.
  - r1-prefill-xchg's chunked exchange recovers ~+10.5 % (x1).
  - So **~+16 % (~0.29 s per 1024-token ubatch) is still exchange time**.
- [C] During that time the GPU does no math.
  - Every SYCL copy runs on the one compute (CCS) queue (R2-AUDITS §2: ordinal 0 = 1 CCS queue; ordinal 1 = a copy-only BCS that SYCL never uses).
  - The add after the exchange depends on the H2D (ggml-sycl.cpp:8503-8519).
  - The meta backend submits subgraph i+1 only after `comm_allreduce` returns (ggml-backend-meta.cpp:2541-2570).
- [C] Wide prefill matmuls dequantise the whole weight to f16 first.
  - `ggml_sycl_fused_dequant_gemm` declines for N > `GGML_SYCL_FG_MAX_N` = 64 (fused-gemm.hpp:46, :75).
  - `ggml_sycl_op_mul_mat_sycl` then calls `to_fp16_sycl(src0)` into a pool buffer before the oneDNN GEMM (ggml-sycl.cpp:3380-3395).
  - [E] Per card per ubatch that is ~12 G weights: ~24 GB of f16 written plus ~7 GiB of quants read, **~0.16-0.2 s**.
- These two facts fit together. The dequantisation of segment i+1's weights does not depend on segment i's allreduce, so it can run inside the bubble.
  - FFN segment: gate/up/down, 3 x 89 MB f16 per card, ~1.9 ms.
  - Attention or GDN segment: ~1 ms.
  - Both fit inside a ~3.6 ms chunked exchange.

**Change** (two switches, default 0; after r1-prefill-xchg merges, on top of its chunked path)
- **Stage 0, no model** (one evalq slot of minutes). Add a `sep-overlap` section to `rust/b50-link/probe/devring_probe.cpp`. Per card, time:
  - (i) a q5_K 8704x5120 `to_fp16` kernel alone;
  - (ii) a 10.5 MB D2H + H2D pair on the SYCL queue;
  - (iii) the same pair on b50-link's BCS `Ring` (`b50l_ring_new(..., copy_ordinal)`, already used by the SSD tier);
  - (iv) (i) concurrent with (iii).
  - **Go only if** (iv) <= 1.15 x max(i, iii) and (iii) <= 1.1 x (ii).
- **Stage 1, `GGML_SYCL_XCHG_BCS=1`.** The chunked exchange's D2H/H2D for messages >= 1 MiB go through the BCS ring.
  - Completion goes back into SYCL as events, the way B50LINK=2 already orders its relay. The add kernels `depends_on` the last H2D event.
  - Logic in Rust (`rust/b50-link/src/xpipe.rs`, the chunk loop); C++ wiring in the large BF16 branch of the SYCL allreduce (ggml-sycl.cpp:8484-8520).
- **Stage 2, `GGML_SYCL_PREDQ=1`.**
  - `ggml_backend_meta_graph_compute` (:2548), before `comm_allreduce(i)`: hand each device the MUL_MAT src0 tensors of subgraph i+1 that will take the f16 route (quantised, contiguous, N > 64).
    - Use a new optional proc address `ggml_backend_comm_predequant`, looked up like `ggml_backend_comm_allreduce_tensor` (:1931).
    - The pick (stop at a 300 MiB per-card budget, keep graph order) is a small Rust function in b50-link.
  - The SYCL side enqueues those `to_fp16` kernels on the compute queue right after the exchange's compress kernels, into a per-device pre-dequant table keyed by `src0->data`.
  - `ggml_sycl_op_mul_mat_sycl` (:3383): if the table has src0 for this graph compute, skip `to_fp16_sycl` and use that buffer. Clear the table at graph end.
- Stage 3, held: two-micro-batch overlap (half-ubatch A's exchange under half B's compute).
  - Build it only if stage 2 leaves >= 8 % between it and the null-exchange ceiling.
  - It is L effort, and it doubles the dequant passes unless both halves share them.

**Expected** [E from M]
- Stage 2 hides ~0.16-0.2 s of the ~0.29 s exposed exchange per ubatch: **2.16 -> ~1.98 s at 4K (+8-9 %)**.
- At 128K the ubatch is ~3 s on average: **+4-6 %**.
- Stage 1 alone may shorten the exchange a little (the BCS does not take compute slots) or change nothing. Its job is to free the CCS.
- Decode: untouched (messages < 1 MiB keep today's path). Flash-Next: untouched (layer split, no allreduce).
- VRAM: <= 300 MiB per card; at 128K the 27B has 2.1 GiB of headroom.

**Effort / risk.** M-L: Rust chunk loop on the ring, ~120 lines of C++ wiring, the meta hook. **C++ scope.** Risk medium:
- cross-engine ordering is the stale-data class;
- pool lifetime of the pre-dequant buffers.

Mitigations:
- r1-prefill-xchg's check mode `GGML_SYCL_XCHG_VERIFY=1` reads both cards back after every exchange;
- the pre-dequant path is the same kernel on the same bytes, so the output must be byte-identical.

**Tests**
- Stage 0 gate as above.
- Unit: a Rust test of the pick (budget, order).
- One 27B job:
  - `XCHG_VERIFY=1` clean for 4K and 32K prompts with both switches on;
  - greedy 3 x 512 byte-identical, switches 0/0 vs 1/1;
  - ABAB ae-speed pp @4K plus fit128k pp, decode @4K.
- **Ship:** pp >= +5 % @4K in both pairs, 128K pp not lower, decode within +-1 %, byte-identical.

---

## 3. Budget the per-slot context checkpoints in host RAM (planner)

**Evidence**
- [C] `n_ctx_checkpoints = 32` per slot (common/common.h:663). `checkpoint_min_step = 8192` (:665), but a checkpoint at `last_user_pos` is always taken (server-context.cpp:4559). So a chat adds about one checkpoint per turn.
- [M] Checkpoint size:
  - Flash-Next 112.6 MiB ("created context checkpoint 1 of 32 ... size = 112.610 MiB", state/topkmask/ab/fit-off.r1/server.log:643).
  - 27B ~170 MB [E from M]: a 31K slot file of 2,526 MB holds 2 checkpoints plus 1.95 GiB of KV plus the 123 MiB draft (OMLX-SSD-KV.md:115).
- So a 24-turn chat holds **~2.6 GB (Flash-Next) to ~4 GB (27B)**, and up to 3.5 / 5.4 GB at 32.
  - [C] This RAM is counted nowhere while the chat is live: only `alloc()` counts checkpoints, when a state moves into the prompt cache (server-task.cpp:1767-1776).
  - Once it moves there, an entry larger than `--cache-ram` is skipped. Live configs use 2048 MiB (state/live/frozen.json:39-40). So any chat with more than ~12 checkpoints, or ~17 on Flash-Next, can no longer be cached at all.
- [M] Flash-Next runs in `--memory 50g` with ~34.6 GB of CPU experts in the page cache. Anonymous growth inside the cgroup evicts expert pages first.
  - ITERATIONS / BACKLOG P8: the page-cache state swings decode by up to 35 %.
  - opus-3 #4 (r4) proposes re-reading evicted pages. This item stops the eviction at its source.

**Change**
- `rust/ae-plan/src/planner.rs` + `ae/planner.py` (parity suite): emit `--ctx-checkpoints N`.
  - The size per checkpoint comes from the GGUF: recurrent state rows x layers, plus the draft's partial state. r1 item 13's memory model has the inputs.
  - N = clamp(budget / size, 2, 8), with budget = `ckpt_ram_gb` in rules.json (default 0.75 GB).
  - The bytes count against the RAM rule (`ram_budget`, planner.rs:216-221) next to `--cache-ram`.
  - Expected values: Flash-Next 6, 27B 4.
- The value also goes into opus-4 #1's `--cache-ram` sizing (its "~1 GiB checkpoints" figure).
- `live_run.py` / `ae-launch` take the value from the plan. No engine change: the flag exists (common/arg.cpp:1692).
- Why fewer checkpoints keep almost all of the value [C]: a restore uses the newest checkpoint before the first divergent token. Chat divergences are almost always in the last turn: an edit, a regenerate, or a re-rendered reply. N >= 4 covers the last three turns.

**Expected.**
- RAM growth over a long chat is bounded at N x size (0.5-0.7 GB) instead of 2.6-5.4 GB.
- Long chats stay cacheable under `--cache-ram 2048`.
- Flash-Next's expert residency stays where the session started. No effect on ae-speed or single-prompt benchmarks.

**Effort / risk.** S, Rust and Python only. Low risk: an edit more than N turns back re-prefills from the newest older checkpoint, or from 0. That is rare, and it is correct.

**Tests**
- Rust golden test with the real headers: Flash-Next 112.6 MiB per checkpoint gives N = 6. Parity suite.
- One Flash-Next job (~30 min, can share opus-3 #4's residency session).
  - Setup: QA-named 24-turn replay (`tools/multislot.py`, reasoning on, 2 tool calls), frozen config, arm A = 32 vs arm B = plan.
  - Record per turn: process RSS, decode t/s, prompt-cache "skipped" lines.
  - Record `cachectl residency --class cpu_experts` at turns 1, 12 and 24.
  - Then an edit-last-message turn and a regenerate.
- **Ship:**
  - B's RSS growth <= N x size + 10 %;
  - residency at turn 24 within 1 % of turn 1;
  - turn 13-24 median decode >= A's;
  - edit/regenerate TTFT equal in both arms;
  - no "skipped" line in B.

---

## 4. Long prompts: the P-4 checkpoint from the recurrent snapshot slots, read off the TTFT path

**Evidence**
- [M] Every long prompt ends in a separate 4-token pass, which cuts at P-4 for the near-end checkpoint. Measured cost of that tail:
  - 27B: 0.27 s (p1 task 5), 0.25 s (task 18), 0.32 s (p2a, 31K) (state/cache-check/server-*.log, last progress line vs `prompt eval time`).
  - Flash-Next: 0.36 s on a 3,650-token prompt (state/topkmask/ab/speed-off.r1/server.log:115-116). Below 32 tokens there is no op offload, so its experts run on the CPU.
  - On Flash-Next one checkpoint copy is 58 ms (fit-off.r1:640-643).
- [C] The recurrent memory already keeps per-token state snapshots.
  - `n_rs_seq` slots for MTP rollback (llama-memory-recurrent.cpp:102: rows = cells x (1 + n_rs_seq)).
  - The SYCL GDN kernel writes the last K = n_rs_seq + 1 states of **every** ubatch, whatever its length (gated_delta_net.cpp:142-150: slot = n_tokens - 1 - t).
  - The conv windows are written per slot (llama-graph.cpp:4339-4360).
  - Both models run n_rs_seq = 2: `--spec-draft-n-max 2` in frozen.json for both (common.h:416-421), and Flash-Next logs `n_rs_seq = 2` (fit-off.r1:355). So slot 4 does not exist yet.
- So the state at P-4 can be produced by the last full ubatch itself, with no extra pass.
- [C] Decode passes write only slots < min(n_tokens, K) (llama-graph.cpp:4343). With MTP n = 2 (3-token verify passes), slots 3 and 4 survive generation. Slot 4 can therefore be copied out **during** generation instead of before the first token.
- Scope: this is for spans > T, where opus-4 #2 (r4) does not apply: first turns, pasted documents, long tool results. opus-4 #2 handles short follow-up turns with an end-of-generation checkpoint. Both edit the same server lines, so one worker should do both, as opus-4 suggests for r3-statepath.

**Change** (flag `--ctx-checkpoint-rs`, default off)
- `common/common.cpp:1749`: n_rs_seq = max(spec need, checkpoint offset) when the flag is on. Offset 4 today; r3 1(b)'s tail + 1 up to a cap of 8.
  - Memory: +2 slots = ~2 x 170 MB on the 27B (~170 MB per card), ~225 MB on Flash-Next.
  - The planner adds it to the VRAM fit. At 128K on Flash-Next it needs r3 item 4(b)'s GPU1 headroom first; otherwise the plan leaves the flag off.
- `src/llama-memory-recurrent.cpp` (`state_write_data`) + `include/llama.h` / `src/llama-context.cpp`: `llama_state_seq_get_data_rs(ctx, dst, size, seq, flags, slot)` writes the partial state from rs slot s instead of slot 0. An async variant fills a host buffer on a side queue and returns an event.
- `tools/server/server-context.cpp`:
  - the near-end split (:4555-4583): when the flag is on and offset <= n_rs_seq, do not break the batch at P-offset. The last batch ends at P.
  - `create_checkpoint` (:2741-2810): the P-offset checkpoint is created from slot = offset with the async read, marked pending, and awaited before any `load_tgt`. Slot data stays valid until a pass longer than `offset` tokens runs; the server waits on the event before such a pass.
  - The P-offset-n_ubatch checkpoint stays as today: its slots are overwritten by the next ubatch.

**Expected** [M parts, E sum]
- One pass fewer and one checkpoint copy off the TTFT path for every prompt longer than T.
- 27B: **-0.2 to -0.3 s** (3-4 % at 3.6K, 6-10 % for 1-2K prompts).
- Flash-Next: **-0.3 to -0.35 s**.
- Decode: unchanged (the extra slots are written only on prefill ubatches; ~2 ms per ubatch).
- Output: a regenerate after restore resumes from exactly the state of the original pass. The first-token logits differ from today's split only as a different ubatch split does.

**Effort / risk.** M (~150 lines C++ in server + memory + API). **C++ scope.** Risk medium: the pending-checkpoint lifetime, and the rule that no pass longer than the offset runs before the read completes.

**Tests**
- Stage 0, free: r3-statepath's queued 27B job 0710 runs cache-check at `-lv 4`. Its `create_check` timestamps split the 4-token tail into pass time and copy time.
  - Stop if pass + copy < 150 ms.
  - If opus-4 #2's step 0 adds short turns to the same job, one log answers both.
- Unit (test-server-component): a 3,650-token prompt with the flag gives 4 decode batches, not 5. The pending checkpoint has pos_max = P-5, and its bytes equal a checkpoint taken by today's split path.
  - Do the byte comparison on CPU with a tiny hybrid test model: the recurrent kernel is sequential per token, so a split changes no state byte.
- GPU, one job per model:
  - cache-check p1 (repeat + regenerate) and an "edit the final 3 tokens" case;
  - TTFT per case;
  - greedy text after restore identical to a cold prefill of the same prompt with the same split;
  - G2 + smoke.
- **Ship:** TTFT of prompts > T at -0.15 s or better in both arms, restore cases unchanged, smoke 27B >= 9, Flash-Next >= 8.

---

## Held items whose gates are now met (for the verifier; evidence already on disk)

- **r2 #4, implicit causal mask (27B long prefill).**
  - Gate: "FA + input upload >= 15 % of the 128K ubatch". 0533 shows FLASH_ATTN_EXT alone at **21.7 % @128K** (873 ms per ubatch, summed over cards).
  - My estimate is at the top of its +1.5-5 % range, or above. If oneDNN re-reads the [1, 1, q, seq] mask per head (12 heads per card), the mask traffic at the end of 128K is ~3.2 GB per layer per card, about twice the K/V bytes.
  - A no-model oneDNN probe at the 27B shape (H 12, Hkv 2, q 1024, seq 128K, d 256; explicit vs implicit causal; the scratch probe build_sdpa cites is not in the tree, so write a small one from `build_sdpa`, fattn-onednn.cpp:159) settles this in one short evalq slot.
- **r2 #10, MTP window (27B @128K).**
  - Gate: r1 item 6's verdict. It is in: dropped.
  - 0533 prices the target: the draft head's two rows1 calls per pass are 2 x 3.05 ms per card at 128K, ~4 % of a pass.
  - With item 1 above those calls drop to ~1.4 ms, so the window would add ~+2 % on top. Run it after item 1.
- **r3 #12, oneDNN SDPA compile ahead.**
  - Gate: "median compile >= 30 ms per card" (item 1(c)'s log).
  - 0533 already hints at it: FLASH_ATTN_EXT costs **412 ms per ubatch at 4K but 262 at 32K**. The 4-ubatch run compiles a new (q, seq) key per ubatch, the 32-ubatch run spreads those compiles thinly.
  - Read item 1(c)'s log for the exact number.
- **r1 #4, QSA tile skip (Flash-Next 128K prefill).** Still held. Its 1.3x microbenchmark was never run and needs no model. It can share item 2's stage 0 evalq slot.

## Checked and not proposed

- **Lower-precision exchange:** the 27B prefill allreduce already exchanges BF16 (ggml-sycl.cpp:8484-8520).
- **Fused dequant GEMM at N > 64 for prefill:** each 64-column tile would dequantise the weight again (16x at N 1024). Item 2 hides the dequant pass instead of fusing it.
- **GQA packing for the oneDNN prefill SDPA** (6 query heads as rows): needs a 6x mask (1.5 GB at 128K) unless the causal mask is implicit (r2 #4).
- **DPAS kernel for full prefill ubatches:** at most 32 rows per K/V read, against oneDNN's larger q tiles. Only the short-chunk fallback in item 1, stage 3.
- **`-ub 2048` for the 27B:** it would halve the dequant passes per token, but r1-flagsweep-27b has the cell queued.
- **Two-micro-batch overlap** as a first step: item 2, stage 3, held.
- **N-bucket padding of prefill GEMMs** (to reuse oneDNN matmul primitives): oneDNN's GPU GEMMs are generated by nGEN, which is fast. There is no evidence the JIT cost matters. The odd-chunk excess in the logs is more likely checkpoint and first-shape costs, which item 4's stage 0 attributes.
- **KV quantisation, eviction, sparse KV for the 27B:** owner rule / lossy.

## Order

1. **#1** first: the largest long-context decode lever left on the 27B, code-only until one 27B job, no VRAM cost.
2. **#3** with it: S, Rust only. Its job can share opus-3 #4's Flash-Next session.
3. **#4** stage 0 from job 0710's logs (free), then code. Give it to the r3-statepath worker together with opus-4 #2.
4. **#2** after r1-prefill-xchg merges: stage 0 probe first (minutes, no model), then stages 1-2.
