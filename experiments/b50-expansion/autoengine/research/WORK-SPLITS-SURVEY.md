# Work splits: existing code survey and bandwidth inputs (read half, li56)

Author: b50-haiku-splits (read-only research, 2026-11-13). Nothing built, no GPU, no model loaded. Only the GGUF header was read (`python3 -I`, metadata + tensor table, no tensor data). Source clones are under `research-src/` (not run). Every claim is cited; **(guess)** marks estimates. autoengine owns `WORK-SPLITS.md` and should replace guesses with measurements.

## 0. Bottom line

1. **The 27B is not a plain 64-layer dense model for KV purposes.** `full_attention_interval = 4` (GGUF KV `qwen35.full_attention_interval`). Only 16 of the 64 target layers have KV (L03, L07, …, L63); 48 are Gated-DeltaNet/SSM layers with a fixed-size state. KV is **64 KiB/token at f16**, not 256 KiB. At 128K that is 8 GiB; at 256K, 16 GiB (§1).
2. **Host-RAM KV at decode is PCIe-bound, and the measurement already proves it.** `-nkvo` at 240K gives 0.41 t/s (`research/measured.md:112,126`). The model predicts 0.43 t/s from 15 GiB over the 6.8 GB/s x4 link. Do not spend effort on KV-on-host decode.
3. **CPU attention (NEO, KTransformers style) is cheap on PCIe but expensive on DRAM.** Per token it sends only q and output vectors. It must read the whole KV from RAM, which is 64 KiB × context. The break-even is about **35K tokens** on one host socket (guess, §3). It is not a 128K answer.
4. **The two-card tensor split is limited by host handshakes, not link bytes.** Allreduce moves about 2.7 MB per pass (0.4 ms at 6.8 GB/s, guess). Measured cost is 74.8 ms per pass (`research/STRATA-DENSE-MULTIGPU.md` §2c, citing `b50-link-runs/s1/d01a-27b-report.md`). Fixing the handshake is the largest lever in this survey.
5. **VRAM, not bandwidth, caps the context.** Two 16 GB cards hold about 223–239K tokens of f16 KV after weights (§1). Asymmetric `-ts` does not change that, because the weights split evenly. The only ways past ~230K are to move layers to RAM (§4) or to quantise KV, which the owner rule forbids (`measured.md:126`).

## 1. Facts from the 27B GGUF (read-only header)

File: `/srv/noevia-models/candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf`, 17.66 GB, GGUF v3, 866 tensors. Parsed with a stdlib reader (`python3 -I`), which read only the header.

| Item | Value | Source |
|---|---|---|
| arch | `qwen35`, block_count **65** = 64 target + 1 MTP (`nextn_predict_layers = 1`) | GGUF KV |
| heads | 24 Q, **4 KV**, head_dim 256 (key and value) | `qwen35.attention.*` |
| full-attention layers | every 4th: L03,07,…,63 = **16** (+ L64 MTP block) | `full_attention_interval = 4`; tensor names `attn_k` present |
| SSM layers | 48 (`attn_qkv`, `attn_gate`, ssm_* tensors); inner 6144, state 128, 48 time-step heads | `qwen35.ssm.*` |
| FFN | 17408 wide, dense | `feed_forward_length` |
| context | 262144 trained | `context_length` |
| KV f16 per token | 2 × 4 × 256 × 2 B × 16 = **65,536 B** (= 64 KiB) | matches `measured.md:113` |
| KV Q8_0 per token | 34,816 B (for reference; owner rule says do not) | calc |
| KV per 128K / 256K | 8.0 GiB / 16.0 GiB (f16) | calc |
| SSM state | ~150 MiB total, constant in context (48 × 48 heads × 128 × 128 × 4 B, f32 assumed) | **(guess, unverified)** |

Weights (tensor table, bytes per layer; types Q5_K ×199, Q8_0 ×119, IQ4_XS ×91, Q6_K ×50, F32 ×360 norms):

| Part | GiB | Per token read on decode |
|---|---|---|
| 16 attention layers | 3.72 total (avg 238 MiB) | yes, all |
| 48 SSM layers | 11.46 total (avg 245 MiB, range ~195–330) | yes, all |
| layers 0–63 total | 15.18 | yes |
| output head (`output.weight`) | 0.97 | yes |
| `token_embd` | 0.67 | one row only |
| MTP block (L64) | 0.33 | draft passes only |

**Decode read per target pass ≈ 16.2 GiB (17.3 GB).** Per card, even tensor split = 8.1 GiB.

**Context fit, f16 KV, tensor split (guess for buffers).** Usable per card 15.92 GiB (`measured.md:159`). Free per card after an even weight split and 0.5–1 GiB of compute buffers is 6.8–7.3 GiB. That gives **222K–239K tokens** of f16 KV in total. The measured 240K f16 failure on layer split (`measured.md:112`) sits at this edge.

## 2. Bandwidth and compute inputs, and how to measure them

Known (cited): GPU0 PCIe 5.0 x8 H2D 26.6 GB/s; GPU1 PCIe 4.0 x4 6.8–6.9 GB/s (`measured.md:124,158`). Card VRAM 224 GB/s is an **assumed** vendor figure; ~180 GB/s effective is also assumed (`measured.md:122,159`). Host: Core Ultra 9 285HX, **AVX2 only, no AVX-512, no AMX**, dual-channel DDR5, one NUMA node, 24 threads (`measured.md:161`; `lscpu`). Host RAM ~61 GiB, 29 GiB available now (`free -g`).

Unmeasured (needed for autoengine): DDR5 speed (the DIMM rate is not read; `dmidecode` needs root, so ask Sebastian), real host read bandwidth, CPU GEMV throughput, PCIe small-transfer latency.

Derived numbers:

| Quantity | Value | Basis |
|---|---|---|
| One card reads whole pass at 224 GB/s | 77 ms | 17.3 GB / 224 |
| Tensor split, each card reads half, 224 GB/s | 38.6 ms | matches the 37 ms roofline (`WICI-TRANSPORT-IDEAS.md:48`) |
| Layer split, serial, 180 GB/s effective | 96 ms | measured layer tg64 9.75 t/s = 103 ms (`measured.md:108`) |
| Tensor split measured | tg64 15.34 t/s = 65 ms (`measured.md:108`) | |
| Host KV crossing per token (`-nkvo`) | L × 64 KiB (240K: 15 GiB) | calc |
| Same, on GPU1 link | 2.3 s/token → 0.43 t/s at 240K | calc; measured 0.41 |
| CPU-attention traffic over PCIe per token | 16 layers × (q 12 KiB + out 12 KiB) ≈ 384 KiB | calc |
| CPU-attention KV read from DRAM per token | L × 64 KiB; 128K = 8 GiB | calc |
| Break-even context for CPU attention under a 38.6 ms GPU pass | ≈ 35K at 60 GB/s DRAM | **(guess: 60 GB/s not measured)** |
| CPU attention FLOPs per token | ≈ 393k × L; 128K ≈ 52 GFLOP, so 0.3–0.5 s on AVX2 | **(guess: 100–200 GFLOPS realistic)** |
| Device KV read per token, tensor split | 4 GiB per card at 128K = 19 ms at 224 GB/s | calc (each card holds 2 of 4 KV heads) |
| CPU-resident layer read per pass | ~4 ms per 245 MiB layer at 60 GB/s vs 1.1 ms on a card | **(guess: DRAM rate)** |
| Allreduce bytes per pass | 134 calls × 20 KiB fp32 = 2.7 MB → 0.4 ms at 6.8 GB/s | calc; measured 0.56 ms per call, host-bound (`STRATA-DENSE-MULTIGPU.md` §2c) |

**How to measure (suggested, not run here; it needs a gcc build, which autoengine runs under its own rules):**
- Host read bandwidth: `gcc -O2 -pthread -o /tmp/membw-b50 autoengine/tools/membw.c && /tmp/membw-b50 2048 8 5` (usage at `tools/membw.c:2`, prints best GB/s). Sweep threads 4/8/16 and keep the best. Read-only, no GPU.
- DIMM speed: ask Sebastian to run `sudo dmidecode -t memory` (not run; root).
- CPU GEMV: a small AVX2 Q4/Q8 dot-product loop, one socket, timed on 128 MB of weights. Not run.
- PCIe small-transfer latency: time 16 KiB H2D copies on each card. This is the number for the per-layer handoff cost. Not run.

## 3. Split 1: CPU attention near host-RAM KV

| System | How it splits | Crosses PCIe per token | Measured gain (source) | Licence | Language / HW | Fit to llama.cpp SYCL |
|---|---|---|---|---|---|---|
| llama.cpp `-nkvo` / `--no-kv-offload` | KV in host RAM, attention on device | full KV for every layer, L × 64 KiB | our 0.41 t/s at 240K (`measured.md:112`); no `-nkvo` vs on comparison found | MIT | C++ / SYCL | **Exists.** `common/arg.cpp:2387`; `llama.h:411` (`offload_kqv`). Wrong direction for decode |
| llama.cpp `--op-offload` | copies CPU-held weights to GPU for batched prompt work (threshold 32 tokens, source-side default) | prompt time only | prefill only; no decode gain | MIT | C++ | exists, `arg.cpp:2940`; one-line web summary, anecdotal |
| KTransformers (kvcache-ai, SOSP 2025) | CPU runs routed experts (AMX kernels) and some attention; GPU runs shared experts; async scheduling with "Expert Deferral" | small vectors per layer | claims 1.25–4.09× decode, 4.6–19.7× prefill vs llama.cpp, own benchmark (SOSP paper; [SGLang blog](https://lmsys.org/blog/2025-10-22-KTransformers)) | **Apache-2.0** (checked via `gh api`) | C++ + Python; AMX-tuned kernels | **Low.** Gains come from AMX. Our CPU has no AMX (`measured.md:161`). The async scheduling idea is portable, not the kernels |
| NEO (MLSys 2025, arXiv 2411.01142) | moves part of attention and its KV to host CPU, asymmetric GPU–CPU pipelining with two sub-batches | q/out vectors | up to 7.5× throughput on T4, 14–26% on A10G/H100, **batch throughput, not single-stream latency** ([MLSys page](https://proceedings.mlsys.org/paper_files/paper/2025/hash/66a026c0d17040889b50f0dfa650e5e0-Abstract-Conference.html)) | **not checked** (repo not found under the names I tried) | Python/CUDA (guess) | Idea only: needs batch ≥2 to pay. We are single-stream |
| InfiniGen (OSDI 2024) | full KV in host RAM; speculate next layer's important tokens from current attention input and prefetch only those | top-k × KV per layer | up to 3.0× over prior offload KV managers ([USENIX](https://www.usenix.org/conference/osdi24/presentation/lee)) | **not checked** | Python/CUDA (guess) | Idea only. Still PCIe-bound; at top 10% it would be about 0.24 s at 240K → ~4 t/s (guess). Needs a quality gate |
| FlexGen (ICML 2023) | LP placement of weights, KV and activations over GPU/CPU/disk, zig-zag block schedule | block-batched | throughput-oriented, OPT-30B/175B on a T4 ([arXiv 2303.06865](https://arxiv.org/pdf/2303.06865.pdf)) | Apache-2.0 (checked) | Python | Placement logic is the reusable part. Batch-throughput focus |
| PowerInfer (arXiv 2312.12456) | hot/cold neuron split across GPU and CPU, for ReLU-sparse FFN | per-layer activations | claimed up to 11.7× over llama.cpp (secondary mirror; unverified) | MIT (checked) | C++ | Low. Qwen3.8 FFN is not ReLU-sparse (**guess**) |
| LM-Offload (UC thesis) | quantisation-aware tensor offload + CPU thread control | — | up to 2.95× FlexGen, 2.88× ZeRO-Inference (thesis) | no code found | — | Idea: thread control for the CPU side only |

**Verdict for Split 1.** Keep KV on the cards. Host-side attention pays only at context ≲ 35K on this CPU, and it needs an AVX2 attention kernel that does not exist in our stack. That work is a large port for a gain that matters only for mid-length prompts. The reusable idea is NEO's asymmetric pipelining. We are single-stream, so only the scheduling part transfers.

## 4. Split 2: hybrid dense layer split, GPU and CPU overlapped

Existing flags (llama.cpp at `llama-upstream/wt-up` @63da5945c):
- `-ngl` / `-ot` (`--override-tensor`, `common/arg.cpp:2726`) pins matching tensors to CPU buffers. Use `-ot "blk\.(5[0-9]|6[0-3])\..*=CPU"` style patterns. Supported on the SYCL build (not verified on B50).
- `-sm` modes: none/layer/row/tensor (`common/arg.cpp:2800`, `include/llama.h:202-205`). **No pipeline-parallel mode**. Layer split runs cards serially (`measured.md:122`).
- `--spec-draft-override-tensor` (`common/arg.cpp:4153`) can place the MTP draft's tensors separately, e.g. on GPU1.

Costs for a dense 27B split across GPU and CPU:
- A CPU layer is read from DRAM each pass: 245 MiB → about 4 ms at 60 GB/s (guess), versus 1.1 ms on a card. Dense decode is a chain, so the CPU layer cannot overlap with the same token's GPU layers. **Overlap only comes from amortisation:** a verify window of n MTP tokens reads each layer once, so the CPU cost is spread over accepted tokens. Strata's cost curve shows the verify pass is nearly flat in rows (16.1 ms at 1 row, 24.8 ms at 8, on 880 GB/s cards; `STRATA-DENSE-MULTIGPU.md` §3). Our B50 curve is not measured.
- Reason to do it at all: memory. Each CPU layer frees 0.24 GiB of VRAM, which is about 3.8K tokens of f16 KV. Eight CPU layers free 1.9 GiB, about **31K tokens** more context. The cost is roughly 32 ms per pass before amortisation (guess), so this is a long-context trade, not a speed win.
- Async CPU/GPU overlap (KTransformers' Expert Deferral) needs independent work per token. For a dense model the only independent work is the next verify window, which is pipeline windows (`STRATA-DENSE-MULTIGPU.md` §3, +17–23% measured on Flash-Next, a layer split, not dense).

Verdict: partial layers on CPU are a memory tool, not a speed tool. Use only when §1's fit runs out and a longer context is wanted. Measure before planning on it.

## 5. Split 3: asymmetric two-GPU splits

- **Uneven `-ts` is the wrong lever here.** Both cards have the same VRAM and bandwidth (`measured.md:159`). Weights already split evenly. An uneven split only helps when the cards differ, or to fit a layer split where the slow card holds fewer layers (`measured.md:125`).
- **Allreduce is latency-bound, not link-bound.** 2.7 MB per pass at 6.8 GB/s is 0.4 ms (calc). The measured 74.8 ms is host waits and queue drains (`ggml-sycl.cpp:7925-7960`, cited in `STRATA-DENSE-MULTIGPU.md` §2c). Moving the sums to GPU1's slow link is not the problem. Replacing the handshake is (Strata's device-side tagged ring).
- **Head-parallel attention** already splits the dense 27B that way: 24 Q and 4 KV heads, so each card takes 2 KV heads and its own K/V (`sfnx/docs/design.md:127-128`, read in `STRATA-DENSE-MULTIGPU.md` §1). Our `-sm tensor` does this (`llama.h:205`). Each card reads half of KV per token (19 ms at 128K, §2).
- **Draft on the slow card (GPU1).** The MTP block is 0.33 GiB. Its per-step read on GPU1 is about 1.5 ms (224 GB/s, guess). Per step it exchanges one 10 KiB hidden state over the x4 link (calc). That is cheap in bytes, but it adds a sync per draft step. Use `--spec-draft-override-tensor` to test it (the flag exists; the gain is unmeasured).
- **Context ceiling.** VRAM sets it (§1). Asymmetric weights do not raise it, because total weight bytes and the total KV budget are fixed.

## 6. What to port or try, ranked

| # | Item | Expected gain | Effort | Existing code to reuse | Risk |
|---|---|---|---|---|---|
| 1 | **Device-side tagged handshake for the N=2 tensor-split allreduce** (replaces `ggml_sycl_comm_exchange` host waits) | largest; targets the 72 ms/pass host wait. **(guess)** pass could fall from ~65–86 ms toward ~40 ms | M–L (SYCL kernel + ggml glue; needs owner C++ OK) | `sycl_doorbell.hpp`, `wait_flag_ge` (`STRATA-DENSE-MULTIGPU.md` §2b), `s27_ring3.cuh:51-99` algorithm | Mapped-host visibility across cards on B50 unmeasured; `volatile` pitfall; tag wrap every 128 tags |
| 2 | **Measure multi-row verify cost on B50** (MTP n=2 vs 3) | decides whether a slower pass is amortised; cheap | S | existing MTP path (`measured.md:120`) | acceptance may fall |
| 3 | **Context ceiling: keep f16 KV, and if longer context is needed, CPU-resident layers via `-ot`** (8 layers = +31K tokens) | context, not speed | S to try | `-ot` (`arg.cpp:2726`) | cost ~32 ms/pass before amortisation (guess) |
| 4 | Draft placement on GPU1 via `--spec-draft-override-tensor` | small; measure | S | `arg.cpp:4153` | extra sync per draft step |
| 5 | Host-side AVX2 attention for ≤35K context (NEO-style pipelining) | mid-context only; unknown | L | none in our stack | needs a new AVX2 kernel; batch-throughput paper, not single-stream |
| 6 | InfiniGen-style top-k KV prefetch from host | only if KV must live on host | M | none | PCIe-bound still; quality gate needed |
| 7 | Pipeline windows (layer split) | +17–23% on Flash-Next (layer split); dense 27B not expected to beat #1 | S–M | `pipeline_auto.hpp` rule (`STRATA-DENSE-MULTIGPU.md` §5) | fallback only |

Not recommended: porting KTransformers' AMX kernels (no AMX on this CPU); porting NEO or InfiniGen before a single-stream measurement; KV-on-host decode for anything past ~128K (measured 0.41 t/s at 240K).

## 7. Caveats

- Measurements here are the cited ones. The 224/180 GB/s, 60 GB/s DRAM, GFLOP and buffer figures are assumptions, marked above. No host or card bandwidth was measured by me.
- KTransformers' speedups are its own benchmarks, mainly AMX-based; the SGLang PR numbers are upstream, not independent. NEO's numbers are on T4/A10G/H100 and are batch throughput.
- Licences checked via `gh api`: KTransformers Apache-2.0, PowerInfer MIT, FlexGen Apache-2.0. NEO and InfiniGen were not checked.
- llama.cpp line refs are from `llama-upstream/wt-up` @63da5945c. The oMLX note cites an older checkout (485af1ff), so line numbers may differ.
- The `-sm row` mode's behaviour on SYCL is unverified.
- Not checked: whether `-ot` CPU patterns and `--op-offload` behave as expected on the SYCL build.
