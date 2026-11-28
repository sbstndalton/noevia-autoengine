
### 2026-11-24 — NEW OWNER RULE: never quantise the KV cache (f16/bf16 KV; q8_0 numbers are fallback comparison only); app-level compaction when the full context does not fit
- f16 KV bytes, from the logged q8_0 sizes (q8_0 = 1.0625 B/value, f16 = 2 B/value), main model + MTP draft KV:

| Model | attention layers (KV heads x dim) | f16 49,152 | f16 131,072 | f16 262,144 | q8_0 262,144 |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B | 16 + 1 MTP (4 x 256) | 3,264 MiB | 8,704 MiB | 17,408 MiB | 9,248 MiB |
| Flash-Next | 12 + MTP (2 x 256) | 1,440 MiB | 3,840 MiB | 7,680 MiB | 4,080 MiB |

- Fit estimate: 27B at 262K q8_0 holds 14,157 MiB on GPU0 (KV ~4.6 GiB of it, tensor split). f16 at 262K would need ~18.2 GiB on GPU0 with h=0: **does not fit**. Estimated largest h=0 context ~172K (GPU0 ~9,533 MiB + 0.0332 MiB/token, budget 15,500), or 262K with ~6 of 16 attention layers' KV in host RAM (`LLAMA_KV_HOST_LAYERS=6`, ~6 GiB RAM). Flash-Next 262K f16 fits by giving 3.6 GiB of expert cache back (DEV_MIB 9200,5600 -> 7400,3800).
- Queued `22a`: 27B q8 ref / f16 262K h=0 (expected OOM, logged) / f16 172,032 h=0 / f16 262K h=6; Flash-Next q8 ref / f16 262K; all 49,152, 64 tokens. Then: 233K recall and depth speed for the f16 configs that fit.
