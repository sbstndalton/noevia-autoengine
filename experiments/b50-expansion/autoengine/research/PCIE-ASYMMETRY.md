# MS02 PCIe asymmetry (owner li95, 2026-11-15)

Topology (manager li95, from sysfs):
- GPU0: CPU root port 00:06.0, Gen5 x8.
- GPU1: CPU root port 00:06.1, which tops out at Gen4 x4.
- Models SSD: CPU root port, Gen4 x4 (the drive's own maximum).

## Measured (job 0617, `tools/pciebw`, state/pcie/pciebw.jsonl)

Method: SYCL, one context and in-order queue per card (as ggml-sycl uses), pinned host memory from that card's context, median of 6-30 copies, no model loaded.

| path | 1 MiB | 4 MiB | 16 MiB | 256 MiB |
|---|---|---|---|---|
| GPU0 host->device | 22.6 GB/s | 25.5 | 26.1 | **26.5** |
| GPU0 device->host | 24.0 | 27.3 | 28.3 | **28.5** |
| GPU1 host->device | 6.6 | 6.7 | 6.8 | **6.9** |
| GPU1 device->host | 6.8 | 7.1 | 7.1 | **7.1** |
| GPU0 -> GPU1, staged like the exchange (D2H, host memcpy, H2D), sequential | 3.35 | 3.36 | 3.32 | 4.21 |
| GPU1 -> GPU0, same | 3.41 | 3.41 | 3.36 | 4.14 |
| GPU0 -> GPU1, 4 MiB chunks pipelined | | | | **6.64** |
| GPU1 -> GPU0, same | | | | **6.94** |

- **GPU1 has 26 % of GPU0's bandwidth** (6.9 vs 26.5 GB/s up, 7.1 vs 28.5 down). That matches Gen4 x4 against Gen5 x8. Both links run at about 85-89 % of their raw rate.
- **No shared bottleneck:** both cards copying at the same time get exactly their solo rates (26.4 + 6.8 GB/s up, 28.5 + 7.1 down). CPU memory and the root complex are not the limit.
- **Card-to-card goes through the host.** A direct USM copy between the cards in one shared context was refused (UR out-of-device-memory error). Peer copies are not available, as found earlier.
- **Per leg, at 16 MiB:** GPU0 D2H 0.60 ms, host memcpy 1.99 ms (8.4 GB/s pinned->pinned), GPU1 H2D 2.46 ms.
  - The slow leg is always GPU1's.
  - At 1-16 MiB the single-threaded host memcpy takes about 40 % of a sequential staged copy.
  - The pipelined copy reaches 6.6-6.9 GB/s, which is GPU1's link rate. Once overlapped, the exchange is bounded by GPU1's x4 link and by nothing else.

## What this means for our paths

(a) **27B tensor-split exchange** (b50-link / ggml_sycl_comm_exchange, legacy or B50LINK=2, XCHG_CHUNKS):
- Each allreduce moves the same bytes over both cards. GPU0 finishes its legs ~4x sooner and then waits for GPU1's.
- No chunk size or staging choice can favour GPU0: the transfer is symmetric and GPU1's leg sets the time.
- XCHG_CHUNKS=4 (0615: pp +9 %) already overlaps D2H, memcpy and H2D. That is the right fix, and the pipelined probe shows it now runs at GPU1's link rate.
- Decode messages are ~20 KB per allreduce. They are latency-bound, not bandwidth-bound, so this asymmetry does not affect 27B decode.

(b) **Flash-Next layout:**
- The measured_best -ts 42,7 (r3-fnlayout) already puts 42 of 49 layers on GPU0. The layer-split crossing moves one small activation per token, which is latency, not bandwidth.
- **Op offload** (GGML_OP_OFFLOAD_MIN_BATCH=128): prefill ubatches upload the CPU-resident expert weights to the card that runs the op. ggml-backend's scheduler takes the first backend that accepts the op (ggml-backend.cpp:1640), which is SYCL0, the fast card.
  - On GPU1 the same upload would take 3.9x as long. Keep GPU0 as device 0 in every layout.
  - Do not let a draft or layout change reorder the devices: the draft already runs on SYCL0 via --spec-draft-device.

(c) **Anything streamed from host RAM should go to GPU0:**
- The expert-upload ring and SSD tier, any KV or prompt-cache spill to host, the hot-expert pin and prewarm uploads.
- Today they do: the tier and hot set default to GPU0, and GPU1 holds only spill layers. Keep it that way in the planner (GPU1 = the light card).

## Proposals, ranked by expected gain

1. **Flash-Next prefill: larger ubatch for the op-offload path.**
   - Each 1024-token ubatch uploads the CPU experts it routes to. ncm 42 keeps 36.6 GB of experts on the CPU; at 26.5 GB/s, a full sweep is up to ~1.4 s against a ~4.5 s ubatch (pp ~225 t/s).
   - -ub 2048 halves the per-token upload cost, if the compute buffer fits on GPU0.
   - Expected: prefill +10-20 % at 4K+, decode unchanged. One C1 ABAB (pp, decode within +-1 %) plus G2.
2. **27B exchange in 16-bit** (BF16/F16 payload for the allreduce staging):
   - It halves the bytes over GPU1's x4 link. Prefill exchange is ~2.7 GB per 1024-token ubatch (5120 x 1024 x 4 B x 128 allreduces), ~0.39 s at 6.9 GB/s, against a ~2.25 s ubatch.
   - Expected: pp +5-8 %. It changes numerics, so it needs the G2 floor, and decode is unaffected. Code: b50-link xpipe conversion kernels.
3. **Drop the host memcpy from the staged exchange.** Use one pinned buffer visible to both cards' contexts: a shared context for the staging buffers, or importing one host allocation into both contexts.
   - It frees the relay thread's ~8.4 GB/s memcpy.
   - Expected: small (0-3 % pp, since the pipelined path is already at GPU1's link rate), lower CPU use on P-cores. Only worth it after 1 and 2.
4. **Keep GPU0 = device 0, and keep GPU1 as the light card** in the planner's layouts (no change, a rule to keep). For example, never put the tiered expert cache or a host-streamed KV on GPU1.

None of these is enabled by this note (pacing). Each one needs its own job.

## Owner's hardware question

- **Moving the models SSD:** nothing to gain. It is on CPU lanes at its own Gen4 x4 maximum (4.0-4.45 GB/s measured on 2026-11-12, far below either GPU link).
- **Swapping the two GPUs:** nothing to gain. The cards are identical and the work is symmetric. The slow link would just move to the other card, and today's layouts already put the heavy host traffic on whichever card is device 0.
- **What would help: a x8 (or wider) link for the second card.** GPU1's root port 00:06.1 is limited to Gen4 x4, so the slot, not the card, sets the limit.
  - If the board offers a slot or bifurcation setting that gives the second card Gen4/Gen5 x8, the 27B prefill exchange ceiling rises ~2-4x. Estimated +8-15 % 27B prefill, since the exchange is ~17 % of a prefill ubatch.
  - Decode and Flash-Next would gain little.
  - I cannot see from sysfs whether such a slot exists. Moving the card from 00:06.1 only helps if the target port trains at x8 or wider.
