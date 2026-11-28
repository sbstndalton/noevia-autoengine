# Qwen3.8-27B with tensor-split weights and CPU KV

Checkpoint on 2026-11-21, 08:20 UTC. **Candidate O (`c4da80ed`, image `autoengine-llama:5f60181-kvhost-o`, 6 target KV layers in RAM, `ub=256`, `q8_0` target + draft KV, MTP depth 2)** passed the full **241,664-context 10/10 needle recall** (`1000-kvhost-34b-o-h6-u256-241r-recall`, smoke `34a`) at **95.16 prefill / 9.87 decode tok/s** on 214,571 uncached prompt tokens (2,255 s to first answer token — **4.27x faster prefill and 2.47x faster decode than Candidate J/h8**). On the 48K/102K screen (`1000-kvhost-33b-o-h6-u256-241-screen`, smoke `33a`), Candidate O hit **190.29 prefill / 14.77 decode tok/s** at 49,152 tokens with **64/64 exact greedy token parity vs stock** (`f36d1973643123143f62ee61b6df6affd5e108d0d9f4968441b384d4b47a30c5`, 37/51 drafts) and **144.01 prefill / 9.66 decode tok/s** at 102,400 tokens (210.3 ms/step, 6.7% faster per decode step than N). Peak GPU0 stayed at **10,175 MiB** (<= 10,240 MiB production-shared budget), total GPU VRAM peak **26,441 MiB** (GPU1 ~16,266 MiB), host anon peak **4,905 MiB**, min free host RAM **43.6 GB**.

## Results table

| Configuration | Commit / Image | Alloc ctx | Filled prompt | Recall / Parity | Prefill tok/s | Decode tok/s | GPU0 / Total GPU / Min free RAM |
|---|---|---:|---:|---|---:|---:|---|
| Stock, GPU-only q8_0 KV (`control48`) | `5f60181-master` | 57,344 | 49,152 | Parity control (`f36d19736431`, 37/51) | 355.87 | 20.96 | GPU-only |
| Stock, GPU-only q8_0 KV (`0608`) | `5f60181-master` | 131,072 | 116,878 | 10/10 needles | 285.31 | 21.42 | 24.6 GB total |
| I, 4 host layers (`20b`) | `2fbe3b5e` / `kvhost-i` | 57,344 | 49,152 | Differs at tok 37 (37/52) | 142.20 | 12.14 | 7,482 MiB GPU0 |
| I, 4 host layers (`21b`) | `2fbe3b5e` / `kvhost-i` | 131,072 | 116,878 | 10/10 needles | 63.71 | 10.16 | 8,800 MiB GPU0 / 43.8 GB free |
| J, 8 host layers (`23b`, superseded) | `14c9802d` / `kvhost-j-padding` | 241,664 | 49,152 | Screen (37/52 drafts) | 70.28 | 8.89 | 9,849 MiB GPU0 |
| J, 8 host layers (`23b`, superseded) | `14c9802d` / `kvhost-j-padding` | 241,664 | 214,571 | 10/10 needles (9,622 s TTFA) | 22.30 | 4.00 | 9,849 MiB GPU0 / 26,086 MiB / 40.3 GB free |
| L3, 4 host layers (`29b`) | `a738c38e` / `kvhost-l3` | 57,344 | 49,152 | **64/64 exact parity vs stock** (`f36d19736431`, 37/51) | 263.11 | 15.97 | 57K ctx screen |
| M, 4 host layers (`30e`) | `52644bdb` / `kvhost-m` | 57,344 | 49,152 | Differs (`9332ee2e`, 38/50) | 262.43 | 16.62 | 57K ctx screen |
| N, 4 host layers (`32f`) | `06e38ea8` / `kvhost-n` | 57,344 | 49,152 | Differs (`456580ee`, 39/47) | 264.96 | 17.79 | 57K ctx screen |
| N, 6 host layers, ub=256 (`32h`) | `06e38ea8` / `kvhost-n` | 241,664 | 49,152 | **64/64 exact parity vs stock** (`f36d19736431`, 37/51) | 190.16 | 14.52 | ~10.1-10.2 GB GPU0 |
| N, 6 host layers, ub=256 (`32h`) | `06e38ea8` / `kvhost-n` | 241,664 | 102,400 | Deep screen (`97ce1909`, 35/54, 225.3 ms/step) | 143.50 | 10.36 | ~10.2 GB GPU0 |
| **O, 6 host layers, ub=256 (`33b`)** | **`c4da80ed` / `kvhost-o`** | **241,664** | **49,152** | **64/64 exact parity vs stock** (`f36d19736431`, 37/51) | **190.29** | **14.77** | **10,175 MiB GPU0** |
| **O, 6 host layers, ub=256 (`33b`)** | **`c4da80ed` / `kvhost-o`** | **241,664** | **102,400** | Deep screen (`d20811ff`, 32/62, **210.3 ms/step**) | **144.01** | **9.66** | **10,177 MiB GPU0** |
| **O, 6 host layers, ub=256 (`34b`)** | **`c4da80ed` / `kvhost-o`** | **241,664** | **214,571** | **10/10 needles PASS** (161 tok, 106/108 drafts, 2,255 s TTFA) | **95.16** | **9.87** | **10,175 MiB GPU0 / 26,441 MiB / 43.6 GB free** |

## Engine progression (branch `kvhost-split`)

- **A–I (`c6e4be45`..`2fbe3b5e`)**: Made tensor-split host KV attention functional on CPU, fixed mirrored gate overwrite, kept built-in MTP draft KV on GPU, added `GGML_SYCL_ZERO_PADDING_KERNEL=1`, fixed Meta split-state stack overflow (`2fbe3b5e`, regression `bd8162a9`).
- **J (`14c9802d`)**: Aligned 64-row q8 query tiling + prefetch. First 241,664 10/10 needle pass (`23b`, 8 host layers, 22.30 pp / 4.00 tg).
- **K (`4e9a0eb5`)**: Sharded `ggml_backend_meta_buffer_type_get_alloc_size` for `FLASH_ATTN_EXT`, added `LLAMA_KV_HOST_LAYERS_GPU1_HEAVY=1`, `LLAMA_KV_HOST_HUGEPAGE=1`, and initial AVX-VNNI fast decode (`GGML_CPU_FA_Q8_FAST_DECODE=1`).
- **L / L2 / L3 (`689ab812`, `189e070c`, `a738c38e`)**: Added `LLAMA_KV_HOST_GPU_PREFILL=1` (SYCL0 GPU-tiled host-KV prefill) with CPU kept last in scheduler and Meta simple0 explicit-only. Jumped 48K 4-host-layer prefill from 142 to 263 tok/s with 64/64 exact parity.
- **M (`52644bdb`)**: Per-tile `gf` expand for SYCL0 VRAM reuse, unrolled VNNI decode, pre-seeded `global_max` exact-bound V-skip.
- **N (`06e38ea8`)**: Async H2D host-KV tiles (`ggml_backend_tensor_copy_async`), 1 split per tile, fused permute+F16 cast, zero-spill XOR-VNNI + AVX2 exp. Fit 6 host layers + `ub=256` at 241,664 ctx (`32h`: 190.16 pp / 14.52 tg at 48K, 64/64 parity).
- **O (`c4da80ed`)**: GQA-grouped 4-batch XMX GEMM + pre-cast F16 Q prefill (`gqa_group=4x6`), 4-head single-pass contiguous DRAM decode (`chunk_kv=512`). Beat N on 48K (`190.29 pp / 14.77 tg`, 64/64 exact parity), cut 102K per-step decode latency by 6.7% (`210.3 vs 225.3 ms/step`), and passed full 241,664 10/10 recall (`34b`: **95.16 pp / 9.87 tg**, 10,175 MiB GPU0, 26,441 MiB total GPU, 43.6 GB min free RAM).

## Evidence & artifacts

- `results/ladder-kvhost-o-h6-u256-241/241664-smoke/` (`1000-kvhost-33a-o-h6-u256-241-smoke`): ready/final GPU0 10,086 MiB, rc=0.
- `results/ladder-kvhost-o-h6-u256-241/241664/` (`1000-kvhost-33b-o-h6-u256-241-screen`): 48K 190.29 pp / 14.77 tg (64/64 exact parity vs `ladder-kvhost-control48/57344/tokens.json`), 102.4K 144.01 pp / 9.66 tg, peak GPU0 10,177 MiB, rc=0.
- `results/ladder-kvhost-o-h6-u256-241r/241664-smoke/` (`1000-kvhost-34a-o-h6-u256-241r-smoke`): ready/final GPU0 10,086 MiB, rc=0.
- `results/ladder-kvhost-o-h6-u256-241r/241664/` (`1000-kvhost-34b-o-h6-u256-241r-recall`): 10/10 needles at 214,571 prompt tokens, 95.16 pp / 9.87 tg, 106/108 drafts accepted, GPU0 peak 10,175 MiB, total GPU 26,441 MiB, host anon 4,905 MiB, min free RAM 43.6 GB, rc=0.

## Next action

With owner authorization to optimize llama.cpp base code and userspace GPU/DMA stack:
1. Investigate shrinking the 748.63 MiB MTP draft context `Meta()` compute buffer so 4–5 host layers (or `ub=512`) fit at 241,664 context under the 10,240 MiB GPU0 budget.
2. Allocate host KV cache in pinned SYCL host USM (`ggml_backend_dev_host_buffer_type` / `SYCL_Host`) for true zero-staging Gen5 x8 PCIe DMA during GPU-tiled prefill.
3. Reduce per-tile VRAM traffic in `build_attn_mha` GPU prefill and test dual-GPU/userspace Level Zero knobs (`DEV2DEV_MEMCPY=1`, immediate command lists) on the 48K/102K screen.
