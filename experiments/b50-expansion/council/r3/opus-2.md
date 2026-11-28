# Council r3, member 2 (Opus): prefill, long context and KV cache

Written 2026-11-14 ~11:15Z. Read-only. I read code on the autoengine master working tree (`engine/llama` @ 7715483), the r1 and r2
VERIFIED-PLANs and member-2 papers, ITERATIONS, BACKLOG-ENGINE, the claim sheet, the 128K fit logs (`state/fit128k/server-*.log`, job 0513)
and the cache-check logs (`state/cache-check/server-p1-cache-ram.log`, job 0461; summary in research/OMLX-SSD-KV.md). I also read
council/r3/opus-3.md so this paper does not overlap with it. No GPU, containers or evalq jobs.
Tags: **[M]** measured (cited), **[C]** read in code (file:line), **[E]** my estimate.

**Already taken, so not repeated:**
- r1: 5 (exchange pipeline), 6 (padded-GQA FA), 7 (multi-row sparse FA), 1(e) (`-ub 4096`), 9 (warm-up and kernel cache), 10 (pinned upload).
- r1, held or rejected: the QSA tile skip (held), chunked DeltaNet (rejected), any KV quantisation (owner rule).
- r2: 3 (top-k mask kernel), 7 (context-aware ubatch), 10 (MTP window), 11 (generation-time checkpoints), opus-2 #4 (implicit causal mask, held).
- Done or refused elsewhere: `--cache-ram` and slot save/restore (done), `--cache-reuse` (refused on hybrid models), D2.
- r3 opus-3 #3 (move the CPU-expert layers to GPU0 to free GPU1). My item 5 only adds one cell to that job.

The common thread of this paper: the **host-side state and compile paths** that the speed benchmarks never exercise. Benchmarks repeat the same
prompt in the same slot. Real use switches conversations, extends messages and continues long prefixes, and those paths cost seconds.

| # | Idea | Model | Gain | Effort | Output |
|---|---|---|---|---|---|
| 1 | SYCL `get_tensor_2d`: read KV state back in one copy per device, not one blocking copy per 1 KiB row | 27B (`-sm tensor`) | conversation-switch stall **2.0 s → ~0.1 s** @3.6K [M→E]; slot save **17.1 s → ~1 s** @31K | S | byte-identical state |
| 2 | Spill prompt-cache states that exceed `--cache-ram` to NVMe (Rust store, C++ wiring) | both | return to a 31K conversation: **67.7 s → ~3 s** (27B), ~140 s → ~3 s (Flash-Next) | M | same as the in-RAM restore |
| 3 | Put the near-end checkpoint before the chat-template tail, not at end-4 | both | extended or edited last message: re-prefill **1057 → ~35 tokens** (2.46 s → ~0.2 s, 27B) [M] | S | prefix-cache semantics (as today) |
| 4 | oneDNN SDPA partitions: compile the next ubatch's key ahead, and cap the cache (LRU) | both | 3-6 % of continuation-turn TTFT and of one-shot long prefill [E], if stage 0 shows ≥ 30 ms per compile | S-M | bit-identical |
| 5 | Flash-Next draft head on SYCL0 (one more cell in opus-3 #3's fit128k job) | Flash-Next | **~3 GiB more GPU1 headroom @128K** on top of opus-3 #3 | S (config + planner) | inside the A/A floor |

---

## 1. SYCL `get_tensor_2d`: KV state readback without 234,000 blocking copies

**What the code does [C].**
- Under `-sm tensor`, each KV tensor (`[n_embd_k_gqa, kv_size]`) is split along axis 0 across the two cards, 2 KV heads (1 KiB per token) per card.
- Saving a sequence's state (`llama_state_seq_get_data_ext`) makes `llama_kv_cache::state_write_data` call `io.write_tensor` once per layer and cell range (llama-kv-cache.cpp:2448, 2475). That reaches the meta buffer:
  - the meta iface has no `get_tensor_n` (ggml-backend-meta.cpp:1764), so `ggml_backend_tensor_get_n` falls back to `get_tensor` per tensor;
  - `ggml_backend_meta_buffer_get_tensor` (:1636-1729) calls `ggml_backend_tensor_get_2d(simple, …, size = 1 KiB, n_copies = n_cells, stride_tensor = 1 KiB, stride_data = 2 KiB)` once per card.
- The SYCL buffer has `.get_tensor_2d = NULL` (ggml-sycl.cpp:1226). So `ggml_backend_tensor_get_2d` loops (ggml-backend.cpp:589-593) and calls `ggml_backend_sycl_buffer_get_tensor` **once per row**. That is `stream.memcpy(…).wait()` of 1 KiB (ggml-sycl.cpp:1019-1021).
- For a 3,657-token 27B state that is 16 layers × (K + V) × 2 cards × 3,657 rows = **234,048 blocking copies**, plus 14.6K for the MTP draft context's layer.
- The set direction already has the fix: `ggml_backend_sycl_buffer_set_tensor_2d` (:965-1004) packs contiguous device rows through the pinned staging ring. That is why restoring is fast and saving is not.

**Evidence [M].** Job 0461, `server-p1-cache-ram.log`, 27B, `--cache-ram 8192`:
- Unrelated prompt Q evicts P (3,657 tokens) from the slot: `selected slot by LRU` at 0.18.568, `launch_slot_` at 0.20.582. That is **2.01 s** spent in `prompt_save` before Q starts (server-context.cpp:1908). Q's own prompt eval is 7.31 s.
- P + suffix after Q: save Q (3,603 tokens) and load P take **2.08 s** together (0.28.305 → 0.30.389). So the load is under 0.1 s, as the batched set path predicts.
- The same slot by LCP, with no save: 0 s.
- Slot save at 31K (`--slot-save-path`): **17.1 s** for 2,526 MB. Restore: 1.9 s (OMLX-SSD-KV.md:115-116). It is the same get path.
- 2.0 s / 234K copies = 8.6 µs per wait, a plausible Level Zero small-copy round trip.

**Expected gain [E].**
- The bytes are ~230 MB of KV plus ~150 MB of recurrent state at 3.6K. Batched D2H through the staging ring at a conservative 3-5 GB/s is **~0.1 s instead of 2.0 s per conversation switch**.
- At 25K tokens (just under the frozen 2 GiB `--cache-ram` cap): ~13 s today → ~0.6 s.
- Slot save @31K: 17.1 s → ~1 s.
- The stall sits **in front of the next request's TTFT**: `prompt_save` runs inside slot selection.
- Callers that benefit:
  - every LRU switch (another chat, a title or summary side request in its own conversation);
  - child tasks (:2717);
  - `--cache-idle-slots` (:3101);
  - slot save (:3277);
  - r2 #11 if it is built;
  - item 2 below.
- Flash-Next is not affected. Layer split gives one contiguous get per layer.

**Change (S, ~60 lines C++, a mirror of existing code).**
- `ggml/src/ggml-sycl/ggml-sycl.cpp`: add `ggml_backend_sycl_buffer_get_tensor_2d` next to `set_tensor_2d`. When `stride_tensor == size` (device rows contiguous; true for every meta KV call) and staging is available:
  - for each block of `staging_slot_size / size` rows (8 MiB slots, :760), enqueue one D2H `memcpy` into the next staging slot;
  - wait for the oldest slot, then host-scatter its rows to `data + i*stride_data`.
  
  Two slots in flight overlap the copy with the scatter. Otherwise fall back to today's loop. Register it at :1226 (and :1737 if that iface is a device-buffer type too).
- Switch `GGML_SYCL_GET_2D` (default 0 per the C++ rule; 0 keeps the NULL entry).
- Optional, same switch: in `ggml_backend_meta_buffer_get_tensor`, issue the two cards' blocks back to back before waiting, so the x8 and x4 links run at once.

**Risk.** Low. The output buffer must hold exactly the same bytes, and that is testable. The staging ring is shared with the set path, so keep one owner per call (both run on the server thread).

**Test that proves it.**
1. No model, one evalq slot of a few seconds: a new `tests/test-sycl-get2d.cpp`.
   - Fill a SYCL buffer with a pattern, then read it back through `get_tensor_2d` and through the per-row loop.
   - Sizes {1 KiB, 4 KiB, 8 MiB + 7}, n_copies {1, 3, 3,657, 200,000}, stride_data {size, 2 × size}.
   - Must be byte-equal on SYCL0 and SYCL1.
2. 27B, one evalq job: `tools/cache-check.py` p1 and p2 with the switch at 0 and at 1.
   - The gap between the `selected slot by LRU` and `launch_slot_` lines: 2.0 s → ≤ 0.2 s.
   - Slot-save time: 17.1 s → ≤ 1.5 s.
   - **sha256 of the slot file identical** for 0 vs 1.
   - The P + suffix request gives the same greedy text.
- **Ship:** byte-identical slot files and save time ≤ 0.15x. No speed ABAB needed: decode and prefill never call this path.

---

## 2. Spill prompt-cache states that exceed `--cache-ram` to NVMe

**What the code does [C].**
- `server_prompt_cache::alloc` returns early when a state is larger than the RAM cap: `prompt state size … exceeds cache size limit, skipping` (server-task.cpp:1775-1780).
- At the frozen `--cache-ram 2048`, the 27B (81 KB per token with checkpoints and MTP state [M, OMLX-SSD-KV.md:116]) drops every conversation above ~25K tokens. Flash-Next drops those above roughly 60-70K.
- Evicted states (the oldest first, :1798) are freed. Nothing writes them anywhere.

**Why it matters [M].** Going back to a long conversation after any other request means a full re-prefill:
- 27B 31K: **67.7 s** cold (OMLX-SSD-KV.md:114).
- Flash-Next 31K: ~140 s (fit128k curve, ~220 t/s at 31K).

Slot save/restore already turns that into ~2 s plus the delta (:117), but only a client that calls `/slots` gets it. The r1 analysis deferred an SSD KV
sidecar because slot save "already gives the warm-prefix win". It did so while saving cost 17 s. With item 1, a save costs ~1 s, so doing it
automatically on eviction is cheap. This is **not** the block-hash KV sidecar (option 4). It is whole-state spill in the existing state format,
with no new KV layout.

**Change (M).**
- New Rust crate `rust/prompt-spill` with a C ABI, like b50-link:
  - `spill_put(key, bytes, meta)`, `spill_get(key)`, `spill_list()` (token arrays for the LCP search);
  - an LRU byte budget, atomic rename on write, crc32;
  - `O_DIRECT` writes and reads (or `posix_fadvise(DONTNEED)` after the write), so spill files never take page cache from Flash-Next's mmapped experts (BACKLOG P8: page-cache state swings decode by up to 35 %).
  
  Unit tests in Rust: budget eviction, a torn write, a crc mismatch giving a miss.
- C++ wiring in `tools/server/server-task.cpp`:
  - `alloc`: on over-limit and on oldest-eviction, hand the state bytes plus checkpoints to `spill_put`. Use the same serialisation as `save_slot_checkpoints`, server-context.cpp:2849.
  - `load`: include the spilled entries in the f_keep/f_sim search, and on a win read the entry and go through today's `llama_state_seq_set_data_ext` path.
  
  Flags `--cache-disk-dir`, `--cache-disk-mib` (default off), rules.json and planner `start` for our own containers only.
- Do the file write off the server thread after the D2H copy, so only item 1's ~1 s blocks.

**Expected gain [E from M].**
- Return to a 31K conversation: 27B 67.7 s → ~2-4 s (1.9 s measured restore plus the delta).
- Flash-Next: ~140 s → ~2-4 s.
- Disk: ~2.5 GB per 31K 27B state, so a 64 GB budget holds ~25 long conversations.
- No effect on single-conversation benchmarks.

**Risk.** Medium-low. A restore of a stale or foreign file is the danger. Key the file on the token hash plus model hash, n_ctx, cache types and image
tag, and on any mismatch it is a miss. Restored output follows today's cache semantics, not a cold run.

**Test.**
- `tools/cache-check.py` new case p4: conversation A (31K) → B (3K) → A + a 50-token question, spill on vs off.
  - The last request's TTFT ≤ 5 s (today ~68 s).
  - Its greedy text identical to a reference run with `--cache-ram 8192`, where A stays in RAM.
  - `fincore` of the spill dir ≈ 0 after the write.
  - Flash-Next variant: `cachectl residency --class cpu_experts` unchanged after spill and restore.
- **Ship:** TTFT ≤ 0.1x on p4 for both models, identical text, residency within 1 %. Needs item 1 first, for the 27B.

---

## 3. Near-end checkpoint before the chat-template tail, not at end-4

**What the code does [C].**
- During prompt processing the server breaks the batch so that it can checkpoint at `n_prompt − (4 + n_ubatch)` and `n_prompt − 4` (`checkpoint_offsets`, server-context.cpp:4570).
- A hybrid model can only resume at a checkpoint whose `pos_min < pos_min_thold`, and `pos_min_thold` is the first unmatched position (:4232, :4297).
- The chat template ends every prompt with a tail after the last user content: end-of-turn, newline, `<|im_start|>`, `assistant`, newline, and `<think>` plus newline when reasoning is on. That is 5-7 tokens, **more than 4**. So the end-4 checkpoint lies inside the tail.
- When the next prompt extends or edits the last user message (or appends context to it), the match stops at the tail start. The end-4 checkpoint is then rejected, and the server falls back to end-(4+n_ubatch). That re-prefills about one whole ubatch.

**Evidence [M].** cache-check p1: "P + suffix" (28 tokens appended to P's user text) **re-evaluated 1,057 tokens and reused 2,622** = 3,650 − 1,028
(OMLX-SSD-KV.md:108). Prompt eval took 2,457 ms. With a checkpoint at the tail start it would be ~35 tokens. The p2 "same document, different final
question" case shows the same 1,020-token floor (:117). That one diverges earlier, so this item does not fix it.

**Change (S, server only, C++ scope).**
- When a task starts, compute `tail = n_prompt − pos(last end-of-generation token in the prompt)` (`llama_vocab_is_eog`; for Qwen this is the `<|im_end|>` that closes the last user turn).
- If 4 ≤ tail+1 ≤ 64, use `{4 + n_ubatch, tail + 1}` instead of `{4 + n_ubatch, 4}`. Otherwise keep 4 (for example an assistant-prefill prompt).
- This is a **replacement, not an extra break**, so a fresh prompt still runs the same number of passes. The regenerate case (same prompt again) still works: it re-evaluates tail+1 tokens instead of 4.
- Files: `tools/server/server-context.cpp` (the offsets at :4565-4579, and a `tail_offset` field set where `last_user_pos` is computed, :4511). Switch `--ctx-checkpoint-tail` (default off).

**Expected gain [M→E].**
- "Extended / edited last message" turns: 27B 2.46 s → ~0.2 s, Flash-Next ~4.7 s → ~0.3 s, each such turn.
- Zero cost elsewhere.
- How often clients do this is unmeasured. r2 #11's stage-0 transcript replay should add two QA turns: an extended message and a re-asked question.

**Risk.** Low. The same checkpoint machinery and count. Only the position moves by 1-3 tokens.

**Test.** Rerun cache-check p1 with `-lv 4` (the `checking checkpoint with [a, b] against t` trace lines, :4292), switch 0 vs 1.
- P + suffix after Q: `prompt_n` ≤ 40 with the switch on (1,057 with it off).
- P again: unchanged.
- The greedy text of each request identical to the switch-off run.
- **Ship:** `prompt_n` ≤ 40 on the extension case for both models, no change on the other cases, smoke 9 / 8.

---

## 4. oneDNN SDPA partitions: compile the next key ahead, and cap the cache

**What the code does [C].**
- Every prefill call with ≥ 32 rows (`GGML_SYCL_FA_ONEDNN_MIN_Q`, fattn-onednn.cpp:15) looks up a compiled partition keyed on device, H, Hkv, **q, seq**, d and the strides (:357-374).
- On a miss it builds and **compiles** the oneDNN graph synchronously (`build_sdpa`, :159-218).
- `seq` is n_kv padded to 256 (llama-kv-cache.cpp:1317). So:
  - a fresh prompt walks the keys 1024, 2048, …, which repeat across fresh prompts;
  - **a continuation turn (cached prefix P0) gets a new seq for every ubatch**;
  - the last partial ubatch gets a new q on almost every request.
- Each miss compiles once per card (the device is in the key).
- The map is a process-lifetime `static std::unordered_map` with **no eviction**, so a long-running server collects compiled partitions forever.

**Evidence [M, weak].**
- cache-check p1: P cold (8 new keys) 8,423 ms vs Q (2 new keys) 7,315 ms for a similar length. That bounds a compile at ≲ 0.18 s, first-request effects included.
- fit128k (keys uncached) shows ~2.05 s per 1,024-token ubatch at 3-4K, against ~1.89 s for Q's cached keys. That is ~40-80 ms per compile.
- Also: the Flash-Next TTFT cliff that r1 measured (25 tokens 0.76 s, 49 and 56 tokens 1.74 s) starts at 32 rows. That is both `GGML_OP_OFFLOAD_MIN_BATCH` and this oneDNN threshold. r1 item 1(a)'s sweep will show whether the cliff stays when only the offload cutoff moves.

**Stage 0 (log only, piggyback, no extra GPU minutes).** Add `GGML_SYCL_FA_ONEDNN_LOG=1`: one line per compile (key, ms, cache size). Ask
r1-flagsweep-27b to set it on one queued cell. **Go only if the median compile is ≥ 30 ms per card.**

**Change (S-M).**
- (a) **Compile-ahead:**
  - after serving key (q ≥ 256, seq), queue a background compile of (q, seq + q), the next ubatch of a long prefill, on one worker thread;
  - the map holds `std::shared_future<sdpa_partition>` under a mutex. The main thread blocks only if it reaches a key that is still compiling.
  
  oneDNN compile does not touch the queue, so this is safe next to execution.
- (b) **LRU cap** (256 entries per device).
- (c) Optional and quality-gated: pad n_kv to 1024 for prefill ubatches (llama-kv-cache.cpp:1317 when n_tokens ≥ 32), so continuation keys repeat across turns. The extra cells are empty and masked to −inf. oneDNN may choose another config at another seq, so this goes through G2, not the identity gate.

Switch `GGML_SYCL_FA_ONEDNN_AHEAD` (default 0). (a) and (b) use the same partitions, so they are **bit-identical**.

**Expected gain [E].**
- Continuation turns: today #ubatches × 2 cards × compile. A 4K-token turn after a 30K prefix on the 27B is 4 × 2 × ~70 ms ≈ 0.56 s of ~9.7 s (**~6 %**); (a) hides all but the first.
- One-shot 128K prefill: 2 × 128 compiles, ~18 s of 382 s (**~4.7 %**) if compile ≈ 70 ms; (a) hides them, because each ubatch runs 2-7 s.
- Bounded host memory with (b).

**Risk.** Low for (a) and (b). One thread-safety point: concurrent compile on the same engine, which oneDNN supports.

**Test.**
- Stage-0 log.
- Then 27B, one evalq job, switch 0 vs 1:
  - a continuation probe: 30K cached prefix plus 2K new tokens at three different offsets;
  - fit128k pp.
  - Greedy 3 × 512 byte-identical, and the log shows 0 synchronous compiles after the first ubatch.
- **Ship:** continuation TTFT ≥ +4 % in both pairs, or fit128k pp ≥ +3 %, identical output.

---

## 5. Flash-Next: draft head on SYCL0 (one more cell in opus-3 #3's job)

**What the code does [C/M].**
- With the n-cpu-moe layout the planner puts the draft on the last card (`draft_device`, rust/ae-plan/src/planner.rs:105-118). Only the SSD-tier path emits `--spec-draft-device SYCL0` (:691).
- The fit128k log confirms it: `layer 48 is assigned to device SYCL1` for the draft (server-flashnext.log:14).
- So GPU1, the card with **1.0 GiB headroom @128K** [M, 0513], also holds:
  - the 2.4 GB draft;
  - its 128K KV (2 KV heads × 256 plus indexer keys, ~0.3 GiB @135K);
  - its compute buffer, including the QSA fallback masks (~0.3-0.5 GiB).
- GPU0 sits at 5.3 / 16 GiB.

**Change (S, config + planner).**
- Add `--spec-draft-device SYCL0` (common/arg.cpp:4306; used before in 014) as one more cell in opus-3 #3's fit128k job: with and without their `-ts` change.
- If it passes: `draft_device` picks the card with the most free VRAM at the target `-c` for layer-split MoE (planner.rs plus Python parity), and rules.json measured_best gets the flag.

**Expected gain [E].**
- GPU1 headroom @128K +~3 GiB, on top of opus-3 #3's 2-3 GiB.
- That headroom is what r1 1(e) (`-ub 4096`), r2 #7, r1 #10's buffers, more GPU-expert layers and a `-c 135168` live window for Flash-Next all wait for ("128K not run (unstable)" today).
- Cost: one cross-card copy of the target's hidden rows per draft round (~30 KB, ~0.1-0.6 ms of a ~106 ms pass, ≤ 0.5 %). In prefill, ~10-40 MB per 4 s ubatch.

**Risk.** Low. Same weights and kernels, other card. Flash-Next is not bit-reproducible, so the A/A floor applies.

**Test.**
- Load log shows the draft layer on SYCL0.
- fit128k: GPU1 peak −2.5 GiB or more, and decode @128K and acceptance within ±0.02 of today.
- C1 ABAB @4K: within −1.5 %, smoke ≥ 8.
- **Ship:** GPU1 headroom ≥ 3 GiB @128K with @4K inside noise. Then the unlocked configs get their own A/Bs.

---

## Measured long-context costs (from the 0513 logs, for the held items' gates)

The server logs a timestamp per `-b` chunk, so the length cost can be read off without a profile:
- **27B:** 2,048-token chunks take 4.05 s at 4-8K, 5.2 s at 32K, 5.9 s at 64K and **8.08 s at 129K**. Per 1,024-row ubatch that is 2.0 → 4.0 s, about +16.5 ms per 1K KV cells. Summed over a 128K prompt this is **~136 s of the 382 s (36 %)**.
  - Attention work per card per ubatch is 4 · 1024 · 256 · 12 heads · 16 layers · n_kv ≈ 26 TFLOP at 128K. Doing that in ~1.9 s is **~14 TFLOPS, ~16 % of the B50's ~85 TFLOPS fp16 XMX**.
  - That matches 64-row q tiles that each stream their KV head from DRAM (64 FLOP/byte against a balance point of ~380). Sharing the KV head over the 6 GQA heads would make it compute-bound.
  - Hypothesis for r1 item 2(a)'s 128K profile: read GPU memory throughput during FLASH_ATTN_EXT; ~200 GB/s confirms it. r2 #12's `-ub 2048` cell should also run at fit128k, because oneDNN may choose a bigger q tile for bigger q.
- **Flash-Next:** 1,024-token ubatches take 4.0 s at 4-8K, 4.9 s at 32K, 5.6 s at 64K and **7.5 s at 128K**. That is **~224 s of the 763 s (29 %)** for 12 QSA layers that keep ~2,063 of 128K cells per query but compute densely (qwen4exp.cpp:995). This meets the held r1 QSA tile skip's "length cost is real" premise with a number. Its 1.3x microbench gate still stands.

## Checked and not proposed

- **MTP draft prompt processing outside the window:** if r2 #10 ships, `process()` can skip prompt ubatches older than P − W. That is ~3 % of a 128K 27B prefill (one layer plus its attention). Fold it into r2 #10's branch, not a new item.
- **The draft context rebuilding the same KQ mask as the target (27B):** ~75-90 ms per ubatch at 128K (fill plus two uploads), ~1 % averaged. Fold it into r2 #4 if that is revived.
- **Prompt-cache buffer zero-fill:** none. `common_state_data` uses a no-init allocator (common/common.h:1332).
- **Flash-Next state save:** layer split, one get per layer. Item 1 does not apply.
- **Finer checkpoints inside the last ubatch** (GDN state snapshots every 256 tokens, without extra passes): this would fix p2's "different final question" floor too. But it needs kernel, graph and server changes (M-L). Revisit after r2 #11's stage 0 shows how often it happens.
- **KV quantisation or eviction:** owner rule. **KV offload:** not needed below ~200K on the 27B [M, WORK-SPLITS.md:31]. Flash-Next's is plan S4.4 (P13).

## Order

1. **#1** now: the smallest change, byte-identical, and it shows up in two existing measurements. One no-model test plus one cache-check job.
2. **#3** with it, in the same cache-check job (`-lv 4`).
3. **#5** as one extra cell in opus-3 #3's fit128k job.
4. **#4** stage 0 on any queued 27B cell; build only on go.
5. **#2** after #1 merges (it depends on fast saves). It is the largest real-use TTFT gain, but invisible to ae-speed.
