# Council r4, member 1 (Opus): decode kernels, GPU-to-GPU exchange, MTP draft path

Read first: council/r3/VERIFIED-PLAN.md, r1/r2 verified plans (accepted and held lists), b50-lead.STATUS.md (last 60 lines),
autoengine ITERATIONS.md, BACKLOG-ENGINE.md, research/LIVE-TEST-RUNBOOK.md (claim sheet).
Code read on autoengine master (engine/llama, rust/b50-link) as checked out on 2026-11-14 ~20:00Z. No GPU, no containers, no jobs.

Data used (all read-only, already on disk):
- 27B per-op profiles at 4K / 32K / 128K: `agents/r1-flagsweep-27b-runs/prof/27b-{4k,32k,128k}/prof-1.tsv` and `prof-report.md`
  (image 51da580-live: IQ4NL_NCOLS=1, no IQ4 reorder, no kv-once).
- 27B pre-fix profile `agents/b50-link-runs/s3-iq4nl/prof+nl/prof-1.tsv`; Level Zero trace `agents/b50-link-runs/s1/d01a-27b-report.md`.
- Exchange probe `agents/b50-link-runs/s0/probe.txt`; chunked prefill exchange profile `agents/r1-prefill-xchg-runs/x1/c4+prof/prof-1.tsv`.
- r1-kv-once kernel numbers (ITERATIONS 13:23Z, `agents/r1-kv-once.STATUS.md`).

Gains are single-item estimates. They do not add up, and none may be quoted before its own measurement.

| # | Idea | Model | Expected gain | Effort | Risk | Identity |
|---|---|---|---|---|---|---|
| 1 | XMX (DPAS) flash attention for the f16 KV cache: decode and verify rows | 27B (Flash-Next if its shapes match) | 128K decode +10-13 %, 32K +5-6 %, 4K +1 % | M-L (C++ scope) | medium | not bit-identical (G2 gate) |
| 2 | Per-direction exchange: the slow x4 link on the critical path once, not twice | 27B | decode +1.0-1.5 %; prefill +3-4 % without xpipe | S | low-medium | bit-identical |
| 3 | Prefill: run FFN segments in two row chunks and overlap each chunk's allreduce with the other chunk's compute | 27B | prefill +8-11 % at 4K, +5-7 % at 128K (on top of xpipe) | L (C++ scope) | high | likely bit-identical (check) |

I found nothing new worth a slot for the MTP draft path itself (see "Checked, not proposed" at the end). Its real levers are already
in the plan: the head trim under tensor split (r1 item 11) and device top-k (held r1 opus-1 #5).

---

## 1. XMX flash attention for the f16 KV cache (decode + verify rows)

**Evidence.**
- At 128K, attention is 36.8 % of 27B decode GPU time (prof-report.md, 128K: FLASH_ATTN_EXT 93.4 of 253.9 ms per target pass, both cards).
  In the model, one verify call (`FLASH_ATTN_EXT|dev0|rows3|kv129280`) takes **2,408 us**. It reads 2 KV heads x 129,280 tokens x
  1,024 B (K and V, 256 dims each, f16) = **265 MB per card**, so it runs at **110 GB/s**, about half of the 200-218 GB/s that
  this card's large mat-vecs reach (q6_K output head: 2,385 us for 521 MB = 218 GB/s, same profile).
- At 32K: about 0.68 ms per call for 66 MB = 97 GB/s. At 4K: 104 us for 7.9 MB = 76 GB/s.
- The kernel is the TILE kernel: f16 K/V, `gqa_opt_applies` true (GQA 6, mask, n_kv % 256 == 0) and `Q->ne[1] = 3` skip VEC
  (fattn.cpp:268-285). It does Q.K in `half2` FMA (fattn-tile.hpp:345-357, `Q_k` / `K_k` as `sycl::half2`).
- **The TILE kernel is compute-bound at 3 rows, not memory-bound.** r1-kv-once's numbers prove it: with all 6 GQA heads in one tile,
  **one** query row at 128K ran in 1,354 us (about 198 GB/s, the bandwidth limit). With **three** rows and the same bytes read once,
  it ran in 2,715 us (half that bandwidth). Doing three times the arithmetic doubled the time, so the FMA units are the bottleneck.
  That is why kv-once gave only +5 % at 128K: it removed re-reads, but the arithmetic stayed the limit.
- The tree already has an XMX decode attention kernel for Xe2: `fattn-dpas.cpp` (722 lines). One work-group = one KV head x all
  query rows x one key slice (each KV head read once per pass). It splits the keys to fill one wave (:608-616) and combines the parts
  (:635-648). It does P.V with f16 DPAS (`fa_dpas_f16`, :144-160). But it only accepts **q4_0 / q8_0** K/V
  (`ggml_sycl_flash_attn_ext_dpas_supported`, :51), and Q.K uses s8 x s4/s8 DPAS on the quantized blocks. The 27B runs f16 KV
  (the KV rule: no KV quantization), so it never takes this kernel.
- With 18 rows (3 tokens x 6 heads) per KV head, an f16 DPAS Q.K needs about 4.8 GFLOP per 128K call, which is negligible for XMX.
  The kernel then becomes bandwidth-bound: 265 MB at ~190 GB/s = **~1.4 ms instead of 2.4 ms**.

**Expected gain** (calibrated on kv-once: its −17 % kernel time measured +5.2 % in 0538, and this model predicts +4.4 %):
- **128K:** 16 verify calls + ~2 draft calls per pass, each about 1.0 ms faster: ~18 ms of ~166 ms per pass (13.1 t/s at 2.18 tokens
  per pass). **+10-13 %, 13.1 -> ~14.6-14.8 t/s.**
- **32K:** about 0.33 ms x 18 = 6 ms per pass: **+5-6 %**.
- **4K:** about 1 ms per pass: **+1 %**.
- Draft steps (one query row) at long context also take this kernel (TILE one-row today: 3,104 us in the kv-once tbo at 128K).
- Flash-Next: only if its dense FA calls are f16 with GQA <= 32 and a head size in {64, 96, 128, 256, 512}. Check the load log
  first. No gain is claimed for it.

**Change** (switch `GGML_SYCL_FA_DPAS_F16`, default 0):
- `ggml/src/ggml-sycl/fattn-dpas.cpp`:
  - Turn the `bool Q8` template parameter into a KV kind {Q4_0, Q8_0, F16}. F16 is the new case.
  - Q.K: stage Q as f16 8-row x 16-dim tiles in SLM. Then call `fa_dpas_f16(a = Q tile, b = K^T 16 dims x 16 keys, one key per lane)`
    with an f32 accumulator, instead of `fa_dpas_s8_s4` / `fa_dpas_s8_s8`. No Q quantization and no K scales.
  - K/V staging: copy f16 rows straight in with 16-byte loads (the `ST = 1` path). V needs no dequantization: it is already the f16
    B operand of the existing P.V DPAS.
  - Keep the split heuristic (:608-616), but size it on f16 tile bytes. An f16 tile is about 1.9x a q8_0 tile, so check SLM per
    work-group and the waves per core.
- `ggml_sycl_flash_attn_ext_dpas_supported` (:35-97): accept K = V = F16 when the switch is on. Alignment: `nb1 % 16 == 0` for the
  16-byte path. Add `GGML_SYCL_FA_DPAS_F16_MIN_KV` (default 2048) so that short contexts stay on TILE until the perf test says otherwise.
- `fattn.cpp`: no reordering needed. The DPAS check (:250) already comes before VEC/TILE. Check that the worst-case memory estimate
  (:457ff) counts the split partials for F16.
- This is a new kernel variant, not a port, so it is **C++ scope** (the lead's OK is needed first). It is a template case in an
  existing in-tree kernel, so it stays inside the r3 rules.

**Tests.**
- **Step 0, no code, no model, about 10 GPU minutes; can ride on any queued job.** test-backend-ops perf of the *existing* DPAS kernel
  with q8_0 K/V at hs 256, 2 KV heads, GQA 6, nb 1 and 3, kv 4,096 / 32,768 / 131,072, against TILE f16 on the same shapes. The shape
  cases are in r1-kv-once's branch (4c7aed5, tests only, cherry-pick).
  - Go if DPAS q8_0 at nb 3 / 131,072 reaches >= 150 GB/s on its own bytes (2 x 131,072 x 2 x 272 B = 143 MB in <= 0.95 ms). That
    shows the XMX kernel is not compute-bound at 18 rows.
  - Stop if it is below 120 GB/s: then the problem is the work-group shape, not the arithmetic.
- test-backend-ops FLASH_ATTN_EXT, f16 K/V, switch 0 vs 1, on SYCL0 and SYCL1, all OK:
  - hs {128, 256}; KV heads {1, 2, 4}; GQA {1, 4, 6, 8}; nb {1, 2, 3, 4, 8, 31}; kv {256, 1,024, 4,096, 32,768, 131,072};
  - mask on, with and without sinks.
- Perf: nb 3 / GQA 6 / hs 256 / kv 131,072 at switch 1 <= 0.6x of switch 0.
- **GPU check: one 27B job, <= 60 min.**
  - The 0538 long-context ABAB from r1-kv-once (`agents/r1-kv-once-runs/b-long.py`: 3 needles @130K + 256-token decode), switch 0 vs 1.
  - Then a 32K probe and ae-speed @4K. Then G2 8 x 256 + smoke.
  - Report MTP acceptance per arm. kv-once lost 0.045 acceptance, and that was never explained: check it here.
- **Ship:** 128K >= +8 % in both pairs; 32K >= +3 %; @4K >= −0.5 %; needle 3/3; acceptance within +-0.02;
  G2 top-1 >= 0.99 and KL <= 0.005; smoke >= 9. Not bit-identical by construction (f32 accumulation vs TILE's half2 KQ).

**Risk.** Medium.
- (a) f16 tiles double the SLM per key, so the kernel may need a smaller key tile and lose occupancy. The perf test catches this.
- (b) Numerics differ from TILE; the G2 gate covers it.
- (c) The vISA inline asm is Xe2-only. That is fine: `fattn_dpas_support_arch` already restricts it.

---

## 2. Per-direction exchange: the slow link on the critical path once, not twice

**Evidence.**
- The two cards sit on very different links. GPU0 (0000:04:00.0) is PCIe 5.0 x8; GPU1 (0000:08:00.0) is PCIe 4.0 x4 (r3 item 4).
- Both exchange paths wait for **both** D2H copies before either upload starts:
  - legacy: `ggml_sycl_comm_exchange`, ggml-sycl.cpp:8250-8280 (`e0.wait(); e1.wait();` then two host memcpys, then both H2D);
  - B50LINK=2: `relay_loop`, rust/b50-link/src/xchg.rs:235-245 waits card 0 then card 1, copies both (:257-260), then signals
    `go[0]` and `go[1]` together (:282-285).
- So the upload to GPU1 starts only after GPU1's own slow D2H. The pass then waits on GPU1, which has crossed its x4 link twice
  (D2H then H2D).
- The probe shows the byte cost is real at decode sizes: `sep_legacy` takes 25.8 us at 20 KB and 43.9 us at 61 KB. The extra 41 KB
  cost 18 us. That fits two slow-link crossings (2 x 41 KB / ~6.5 GB/s = 12.6 us) plus two host memcpys.
- Decode does 130 allreduces per verify pass at 61 KB (3 rows x 5120 x f32), and ALLREDUCE is 6.4 ms per target pass (prof-report 4K).

**Change.** Per direction: as soon as card c's D2H is done, copy its partial into card 1−c's upload slot and release card 1−c's
upload. The fast-link direction then no longer waits for the slow one.
- Card 1's input (p0) is ready after D2H0 (fast) + memcpy + H2D1 (slow).
- Card 0's input (p1) is ready after D2H1 (slow) + memcpy + H2D0 (fast).
- Both finish at about one slow crossing + one fast crossing, instead of two slow crossings.

The partial sums and the adds are unchanged, so the output is bit-identical.
- Legacy C++ path, behind `GGML_SYCL_XCHG_PERDIR=1` (default 0), `ggml_sycl_comm_exchange` (ggml-sycl.cpp:8250-8280):
  1. `e0.wait()`, `memcpy(host_in[1] <- host_out[0][0])`, enqueue q1's H2D;
  2. then `e1.wait()`, `memcpy(host_in[0] <- host_out[1][0])`, enqueue q0's H2D.
  - **Stale-data guard (the one real subtlety):** today `e_d.wait()` also proves that queue d's previous H2D read of `host_in[d]`
    has finished (comment at :8269-8270). With the new order we write `host_in[1]` before waiting on q1. So keep the previous call's
    H2D events in `ggml_backend_sycl_comm_context` and wait `last_h2d[1]` before that memcpy. It is a host wait on an event that is
    almost always already complete (about 1 us).
- B50LINK=2 relay (`relay_loop`, xchg.rs:235-286):
  - Poll both D2H events (the `wait_d2h` limits stay). On card c's completion, copy `out[c] -> inp[1-c]` and signal `go[1-c]`.
  - Failure semantics stay per pass: any failed direction zeroes both slots and sets `ERR_RELAY` before either go event fires.
    The linkstall fix's "no stale data, ever" rule is kept.
  - Rust tests in `xchg_sim.rs`:
    - card 1's D2H completes late: `go[1]` must be signalled before it, and both outputs must be byte-exact;
    - fault injection on either direction must give zeros on both sides plus ERR.
- Optional probe section `sep-perdir` in `rust/b50-link/probe/devring_probe.cpp` (a copy of `sep_legacy` with the new order).
  Measures the change with no model.

**Expected gain.** About 61 KB / 6.5 GB/s − 61 KB / 25 GB/s = **~7 us per 3-row call**, less for the one-row draft exchanges:
- 130 x 7 us = ~0.9-1.2 ms per pass, **+1.0-1.5 % decode @4K**;
- prefill without xpipe (10 MB BF16 messages: ~1.5 ms vs ~0.4 ms per crossing): **5.45 -> ~4.4 ms per allreduce, +3-4 % prefill**.
  If xpipe already runs the two directions independently for large messages, prefill gains nothing; check `xpipe.rs` first.

**Tests.**
- Step 0 (no model, <= 5 GPU minutes, can ride along): `devring_probe sep-perdir` at 20 / 61 / 245 KB. Go at <= 0.85x of
  `sep_legacy` at 61 KB (<= 37 us).
- test-backend-ops is not needed (no kernel change).
- 27B: greedy 3 x 512 byte-identical, switch 0 vs 1 (MTP on and off); smoke >= 9.
- **No ABAB of its own.** It rides in the r3 item 5 (27bfuse) 27B ABAB as one more switch, with the small-item rule: byte-identical,
  and @4K not below −0.5 % in both pairs.

**Effort** S (about 40 lines of C++, about 60 lines of Rust plus tests). **Risk** low-medium: stale-data class, covered by the H2D
event guard and the sim tests. **Files:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (`ggml_sycl_comm_exchange`, the comm context struct
:8117-8170), `rust/b50-link/src/xchg.rs`, `rust/b50-link/src/xchg_sim.rs`, `rust/b50-link/probe/devring_probe.cpp`.

---

## 3. Prefill: run FFN segments in two row chunks and hide each chunk's allreduce behind the other chunk's compute

**Evidence.**
- After r1-prefill-xchg's chunked exchange (x1, `c4+prof`), each 1,024-row allreduce still costs **3.6 ms**.
  That is 130 x 3.6 = ~470 ms per ubatch of about 2.25-2.5 s, roughly **19-21 % of 27B prefill**.
- During that time the compute engine is idle: the meta backend computes subgraph i on both cards, then calls the allreduce on its
  last node, then starts subgraph i + 1 (ggml-backend-meta.cpp:2533-2560).
- The FFN segment between two allreduces (`RMS_NORM -> MUL -> gate/up MUL_MAT (+GLU) -> down MUL_MAT`) is row-separable: every op
  works per token row. In the same profile its matmuls are large at 1,024 rows:
  - gate/up: `MUL_MAT iq4_xs 5120x8704` 3.6 ms, `q5_K 5120x8704` 2.4 ms;
  - down: `q5_K 8704x5120` 2.3 ms, `iq4_xs 8704x5120` 3.5 ms.
  So half a segment (512 rows) takes about 3-3.5 ms of compute, which is longer than half an exchange (~1.8 ms).

**Change** (switch `GGML_SYCL_META_ROWCHUNK=2`, default off; prefill only, at `ne[1] >= 512`):
- The meta backend, `ggml-backend-meta.cpp` graph_compute (:2533-2563):
  - When subgraph i + 1 is row-separable (only MUL_MAT with weight src0, GLU, ADD, MUL, RMS_NORM, SCALE, UNARY, and every non-weight
    input split along ne[1]), run it as two row views A (rows 0..n/2) and B (n/2..n).
  - Prepare the views once per graph at split time, in the meta context, next to `cgraph_main`.
  - Order on each card:
    1. `begin(AR_i, rows A)`;
    2. `begin(AR_i, rows B)`;
    3. `end(AR_i A)`, then compute segment A;
    4. `begin(AR_{i+1} A)`;
    5. `end(AR_i B)`, then compute segment B;
    6. `begin(AR_{i+1} B)`;
    7. the next segment (an attention segment, not row-separable) waits `end(AR_{i+1} A)` and `end(AR_{i+1} B)`.
  - Net effect: B's input exchange is hidden behind A's FFN, and A's output exchange behind B's FFN. Two of the three exchange halves
    per FFN segment pair are covered.
- New comm entry points, looked up like today's (`get_proc_address`, :1931-1934): `ggml_backend_comm_allreduce_tensor_begin` /
  `_end`. The SYCL side (ggml-sycl.cpp, next to `ggml_backend_sycl_comm_allreduce_tensor` :8364ff):
  - `begin` records a marker on the compute queue; the D2H runs on the per-device second in-order queue that xpipe already creates
    (it waits on the marker, a same-device event, so not the cross-device `submit_barrier` that aborted in cmdlist_hw.inl:3310);
    then the relay/xpipe path, then the H2D on that queue;
  - `end` makes the compute queue depend on the H2D event and runs the add.
- Bytes and adds per row are unchanged. Whether the GEMM on 512 rows equals the GEMM on 1,024 rows bit for bit depends on the XMX GEMM
  path. The test decides it, and if it is not identical the item falls to the G2 gate.

**Expected gain.**
- Hidden time is about 1.8 ms on about 2 of every 3 exchange halves around FFN segments: 64 FFN segments x ~3.4 ms
  (two halves of 1.8 ms, capped by compute) = ~220-240 ms per ubatch.
- Cost: the FFN weights are read twice per ubatch (about 4.5 GB per card at ~200 GB/s = +22 ms), plus 2x launches.
- Net **~200 ms of ~2.3 s: +8-11 % prefill at 4K, +5-7 % at 128K** (FA grows there). Decode is untouched (rows < 512).
- Bound: until a microbenchmark shows that the copy queue and the GEMM really overlap on this card (see Step 0), this is an upper
  estimate. If both queues land on the compute engine and serialize, the gain is ~0.

**Tests.**
- **Step 0 (no model, one short GPU job): overlap microbenchmark.** A 1,024 x 5120 x 8704 GEMM on the compute queue while a 10 MB
  D2H + H2D runs on (a) a second queue on ordinal 0 and (b) an ordinal-1 copy-only queue (R2-AUDITS: both cards have one).
  - Go only if the GEMM slows by <= 10 % and the copy finishes inside it.
  - Choose (a) or (b) from the numbers.
- Unit test (CPU backend pair or the meta test harness): the row-chunked segment's output equals the unchunked output byte for byte,
  for n = 512, 1,024, 1,000 (odd split).
- The meta backend refuses chunking on any non-row-separable node: a test with a FLASH_ATTN_EXT in the segment must take today's path.
- **GPU check, one 27B job:** ae-speed pp and fit128k pp ABAB, switch 0 vs 1, on top of the xpipe default; greedy 3 x 512 identity;
  G2 if not identical; smoke.
- **Ship:** prefill >= +6 % in both pairs at 4K, 128K not below −1 %, decode within +-1 %, smoke 9.

**Gate before staffing:** r1-prefill-xchg (x2) has its verdict, so the item builds on whichever exchange ships. **Effort** L
(meta-backend chunking + two new comm entry points + the copy-queue path). **Risk** high (stale-data class, same family as li72; a
queue dependency error gives wrong prefill rows). **C++ scope.** Logic that can live in Rust: the row-separability check and the
chunk plan can be a small Rust function over a node-type table, called from the C++ wiring.

---

## Checked, not proposed (so nobody re-derives them)

- **MTP draft attention "only 256 KV cells".** The 4K profile has `FLASH_ATTN_EXT|rows3|kv256`. Those are the target's calls during
  the short warm-up tasks in the same run, not the draft. The draft's own calls are `rows1|kv3840` (70 calls, about 2 per pass).
  The MTP context does see the prompt (`process()` runs on every prefill ubatch, speculative.cpp:1700ff).
- **Graph rebuild per pass.** Not an issue: `graphs reused = 114` for 118 target passes (d01a server.log); llama-context.cpp:2344.
- **Host sampling.** The d01a trace puts the target's time outside `llama_process` at 0.17 ms per pass (20 ms over 118 passes), so
  host-side sampling and bookkeeping are not a lever for the greedy benchmark.
- **JIT stalls on new shapes.** The images are AOT for bmg_g21 (`-DGGML_SYCL_DEVICE_ARCH=bmg_g21`). The slow first rows2/rows9 calls
  in the profile (about 100 ms once) are one-off library primitive set-up. That belongs to r1 item 9 (routed warm-up).
- **Large K-quant mat-vecs.** These are at the roofline already (q5_K 5120x8704 fused 200 GB/s, q6_K head 218 GB/s). Small 3072
  shapes run at 131-146 GB/s, but they go through the XMX multi-column path whose knobs r1 item 2(b) sweeps, and the same-input pairs
  are held as r2 opus-1 #3.
- **Shared q8_1 activation quantization for same-input matmuls.** Part of r2 opus-1 #3 (held). Not proposed again.
- **Fewer allreduces** (parallel residual, attention replicated on both cards): lossy, or more bytes than the 49 us it saves.
  **BF16 partials at decode:** lossy, for about 1.4 %.
- **MTP n=3 after the IQ4 fixes.** n=3 lost 5 % in 041a when a 4th verify row cost +12.6 % (S2.0 row curve, before IQ4NL_NCOLS and
  the reorder). Rows are cheaper now, so n=3 with p-min may win. This is the planned S1.5/P2 sweep (accept27.py); just run it on the
  reorder default. No new item.
- **Trimmed draft head as a zero-copy view.** With K <= 124,160 the first K vocab rows sit entirely on SYCL0, so a view avoids
  017a's copy assert. But it runs on one card and is not faster than r1 item 11's split copy at the same K. If item 11 hits a VRAM
  problem at 128K, the view is the fallback.
