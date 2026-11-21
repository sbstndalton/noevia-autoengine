# Held 15.5 GiB GPU0 Jobs (run when PROD-LLAMA-OFFLINE is set)
- `1200-speed5-12c-27b-g241-h0-smoke.job` + `1200-speed5-12d-27b-g241-h0-deep.job`: Qwen3.8-27B @ 241,664 ctx with `LLAMA_KV_HOST_LAYERS=0` (all 17 `q8_0` KV layers in VRAM, balanced 50/50 `-ts 14255,14255`, `GGML_SYCL_FA_SHRINK_SCRATCH=1`). Needs full 15.5 GiB GPU0 budget.
