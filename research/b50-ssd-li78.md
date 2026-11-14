# b50-ssd: li78 "SSD squeeze" Stage 0-1 results (2026-11-14)

Owner ask: squeeze faster cold expert reads for Flash-Next (and models that stream weights from SSD).
Verdict: **the two-SSD stripe (li78 route 1) does not work on this box.** The second NVMe is a QLC drive that reads
random data at ~1 GB/s; every split read waits for its slowest piece. The code is done, tested and byte-exact, and
stays off by default. Prefetch from routing history (route 2) is also weak. The SSD path is already at the P310's
ceiling; the remaining levers are fewer misses (RAM budget) and better storage.

All disk runs: evalq jobs 0113-0117 (B50 lock), read-only on /srv/noevia-models, O_DIRECT, before 08:40Z.
Raw results: `~/noevia-work/ssd-lab/results/*.jsonl`. Job scripts: `tools/ssd-lab/`.

## 1. Disks (ssd-matrix; fio stand-in: fio is not installed and there is no sudo)

| | P310 1 TB (models, Gen4 x4, CPU lanes) | P3 500 GB (root, Gen3 x4 behind PCH) |
|---|---|---|
| random 128K QD1 | 0.71 GB/s, p50 188 us | 0.24 GB/s, p50 530 us |
| random 512K QD4 | 4.2-4.4 GB/s | 0.87 GB/s |
| best any QD/size | **4.47 GB/s** (QD>=8 at 128K, QD>=2 at 1M) | **1.02 GB/s** |
| writes | - | 20-60 MB/s once its SLC cache is full (20 GB took 820 s) |

- Both at once, best: **5.49 GB/s** -> li78 Stage-0 gate (combined >= 6 GB/s) **fails**.
- The P3 is QLC and DRAM-less. Fragmentation is not the cause (368 extents for 20 GB, same as the GGUF). It was still
  ~1 GB/s 15 min after the copy (s0b); no file older than 30 days exists on root to test fully settled data.
- io_uring vs pread pool (host, P310): +2..7 % at QD 2-4, ~0 at QD >= 8. The CPU sink keeps ~24 reads in flight,
  so io_uring buys little there (container check: section 4).

## 2. Two-SSD stripe (route 1)

Layout: the GGUF stays whole and unchanged on the P310; a dense side file on the P3 holds the units a repeating
pattern assigns to it (128 KiB units). Opt-in `AE_SSD_STRIPE=<manifest>`; the manifest pins the source's size, dev,
inode and mtime, so a changed model falls back to plain reads.

| layout (P3 share) | ssd-matrix 512K-1M, QD 4-32 | cold replay, Flash-Next trace, 120 tokens ABAB |
|---|---|---|
| plain (P310 only) | 4.40-4.48 GB/s | **4.0-4.06 GB/s, 208-212 ms/token** |
| 4:3 (43 %) | 1.9-2.2 GB/s (-46..-56 %) | 1.54-1.76 GB/s, 479-547 ms/token (-56 %) |
| 5:1 (17 %) | 2.3-4.2 GB/s (-6..-48 %) | 3.47 GB/s, 243 ms/token (**-14 %**) |

Byte gate (stripe-verify, plain vs striped reads): 4:3 3000 windows / 25.2 GB identical; 5:1 1500 windows / 12.5 GB
identical. The losses are the disk, not the code: a striped read ends with its slowest piece, and the P3's tail
(p99 3-14 ms) is several times the P310's.

Would change it: a second fast NVMe (Gen4 TLC with DRAM, e.g. a second P310-class drive on CPU lanes). li78's
+40-70 % estimate assumed a second drive near the P310's speed; that is not measured here. All code below is ready
for it (pattern and unit are per manifest).

## 3. Routing trace (route 2 and the size of the problem)

Source: b50-cache 0300 trace (Flash-Next IQ3_XXS, 3591 decode tokens, 48 layers, 10 experts/layer), copied to
`ssd-lab/traces/flashnext-0300-trace.bin`. Expert sizes from the GGUF (`tools/gguf_experts.py`): 1.31-2.33 MB per
expert (gate+up+down), 422-922 KB per role; routed experts total 42.9 GB.

- **838 MB of expert reads per token** with nothing cached; plain cold replay = 208 ms/token = 4.8 t/s from reads alone.
- RAM LRU over (layer, expert): 8 GB -> 82 % hits, 148 MB/token from SSD; 16 GB -> 93 %, 58 MB; 24 GB -> 97 %, 23 MB;
  32 GB -> 99 %, 8 MB. A static frequency pin trained on half the trace is much worse (32 GB -> 88 %).
- Warm Flash-Next is **not** SSD-bound: the live config is mmap + `--n-cpu-moe 42` in a 50 GB container, so ~37 GB of
  CPU experts sit in page cache. SSD speed matters for cold starts, model swaps and >RAM models (SSD sink).
- Prefetch of layer L during layer L-1 (`route-stats`, LRU + prefetch simulation): previous-token prefetch saves
  nothing (those experts are already cached); layer co-occurrence prefetch is 19-23 % useful and *raises* demand
  misses below 16 GB (cache pollution); at 24-32 GB it saves 2-5 MB/token. Only a router-based predictor (apply layer
  L+1's gate to layer L's hidden state, ProMoE-style) can do better; that is engine compute work.

## 4. io_uring in containers (Stage 1)

Docker's default seccomp (moby/profiles main) blocks io_uring_setup/enter/register. `tools/ssd-lab/seccomp-b50-io_uring.json`
= that default plus those three syscalls, for B50 TEST containers only (production seccomp unchanged).
Test (evalq 0117, image eval-sandbox:1, static ssd-matrix, read-only mounts, `--network none`):
- default seccomp: `io_uring_setup` -> EPERM (as expected); custom profile: io_uring works.
- P310, io_uring vs pread pool inside the container: 128K QD4 +8.4 %, QD16/32 +0.1..0.2 %; 512K +1.7..3.0 %;
  1M +0.2..4.6 %; mean **+2.4 %**. Container vs host io_uring: +0.5 % (no container cost).
- At the CPU sink's operating point (~24 reads of 0.4-0.9 MB in flight) the disk is saturated and the gain is ~0-3 %.
  The li78 Stage-1 gate (>= 3 % on the SSD-tier benchmark, production unchanged) is unlikely to pass; an engine A/B
  (`SSD_READ_RING=pool` vs io_uring with this profile, >RAM model, after 13:10Z through evalq) would settle it. Not run:
  lead's call whether it is worth a GPU slot.

## 5. Kernel 7.0 check (li78 item 6)

From the installed 7.0.0-43 uapi and internal headers: io_uring's only dma-buf use is ZCRX (network zero-copy RX).
The block layer has the PCI P2PDMA iterator (`blk_dma_iter.p2pdma`, `BLK_FEAT_PCI_P2PDMA`), which needs a p2pmem
provider (xe registers none, li77). No dma-buf token reaches bio/blk types and io_uring has no dma-buf buffers for
read/write. The dma-buf read series is not in 7.0; li77's dead-end verdict holds.

## 6. What was built (branch b50-ssd)

- `rust/stripe-read`: layout + manifest + side-file copy + io_uring batch reader; bins `ssd-matrix` (disk matrix,
  concurrent, striped A/B), `stripe-copy` (budget and min-free guards: 38 GB, 60 GB free), `stripe-verify` (byte
  gate), `trace-replay` (cold A/B on a real routing trace with real expert offsets). 13 tests.
- `rust/hot-experts`: `route-stats` (LRU/pin miss bytes per token, next-layer recall, LRU + prefetch simulation). 12 tests.
- Engine: `ggml-ssd/io/stripe.{h,cpp}` + `fallback-ring.h`: with `AE_SSD_STRIPE` set, the Linux read ring splits
  striped reads into pieces (io_uring or pool), returns one completion per caller read, keeps the inner ring inside
  its limits, and reports a plain read's byte count at the file's end. Unset: unchanged code path.
  `tests/ssd/test-ae-ssd-stripe` passes on the host for io_uring and pool. Not built into an image (no point on this
  hardware); build-s0 builds it when wanted.

## 7. Recommendations

1. Drop route 1 on current hardware; keep the code (off by default). Revisit only with a second fast NVMe.
2. For Flash-Next cold starts: keep the page-cache prewarm (sequential, ~4.4 GB/s = ~17 s for 71 GB); that is the
   P310 ceiling.
3. For >RAM models on the SSD sink: the RAM budget is the lever (section 3: 16 -> 32 GB cuts SSD bytes 7x).
4. io_uring in containers: works with the custom profile, but +2.4 % mean raw and ~0 at saturation; only worth an
   engine A/B if a GPU slot is free. Never change the production container's seccomp for it.
5. Router-based expert prediction is the only prefetch with real upside; it needs a design and a GPU A/B.
