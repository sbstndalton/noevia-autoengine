# Two-card mode for the ladder (DEV=both): GPU0 + GPU1 + system RAM

Written 2026-11-18 11:35Z. Owner: research tests may share GPU0 (production's card). The GPU1-only results stay as
they are; they are the "universal single-GPU" data. Two-card confs are `<original>-2gpu`.

## GPU0 now (measured 2026-11-18 11:20Z)

- Card: Intel Arc Pro B50, 16,303 MiB (SYCL `--list-devices`, PCI 0000:04:00.0 = renderD128 = GPU0).
- Free, as SYCL sees the whole card: 15,840 MiB. Production's model (gemma-4-E4B QAT) was asleep
  (router `sleep-idle-seconds = 1800`), so production held about 463 MiB.
- Free, as production's own engine sees it: 14,288 MiB. Production runs `noevia-embed:b11610-n5`, a Vulkan build (not
  `autoengine-llama:5f60181-master`: the engine swap from PRODCHECK.md has not happened). Vulkan's budget reports about
  1,550 MiB less than SYCL for the same card.
- How it is read: `docker run --rm -e ZES_ENABLE_SYSMAN=1 --device /dev/dri/renderD128 <img> /app/llama-server --list-devices`
  (2 s, whole-card free memory; it showed 839 MiB free on GPU1 while the running job held it, so it counts other processes).
  xpu-smi is not installed; xe fdinfo of other processes needs root.

## Largest production footprint on GPU0

Production: router mode, `--models-max 1` (one model at a time), every model `--fit on --fit-target 1024`,
`--kv-offload`, f16 KV (the command line overrides the per-model KV types in models.ini, see PRODCHECK.md).
Projected by `llama fit-params` with production's image and args on GPU0 (no allocation), plus the mmproj file:

| Preset | model + KV + compute (MiB) | mmproj (MiB) | total, about (MiB) |
|---|---|---|---|
| Qwen3.5-4B-UD-Q8_K_XL, 32K, MTP draft | 7,263 | 644 | 8,700 (with MTP draft and image compute) |
| gemma-4-12b-it-qat-q4_0, 12K | 7,865 | 167 | 8,300 |
| Qwen3.5-9B-UD-Q4_K_XL, 24K, MTP draft | 6,514 | 879 | 8,000 |
| gemma-4-E4B-it-qat-UD-Q4_K_XL, 48K (the live one) | 4,688 | 946 | 5,900 |
| Qwen3.6-35B-A3B -Vulkan (n-cpu-moe 37), 16K | 4,287 | 861 | 5,400 |
| gemma-4-26B -Vulkan (cpu-moe, moe-cache 1536), 16K | 2,504 | 1,139 | 5,500 |
| Qwen3.6-35B / gemma-4-26B (device none), embed, reranker | about 0 to 0.5 GB | | small |

Largest: about 8,700 MiB (Qwen3.5-4B Q8 with MTP and vision).

## The reserve

Production must always be able to load its largest preset fully on GPU0 and still keep its own 1,024 MiB fit margin,
measured in its own (Vulkan) numbers:

    8,700 (largest preset) + 1,024 (production fit margin) + 1,552 (Vulkan reports less free than SYCL) + 527 (driver,
    sleeping process, slack) = 11,803 MiB reserve on GPU0

Research budget on GPU0 = 16,303 - 11,803 = **4,500 MiB**. The fit plans 512 MiB under that (3,988 MiB), so the guard has room.

Is that useful? Yes: Gemma 4 26B Q4 (14.25 GB) fits fully on GPU1 + 4 GB of GPU0 with KV on the cards; the 35B Q8 gets
about 19.5 GB on the cards instead of 15. It is a modest second card, not a full one. If production moves to a bigger
default model, raise the reserve (GPU2_GPU0_BUDGET_MIB) before the next two-card job.

## How the mode works (ladder/gpu2.sh)

- A conf with `DEV=both` binds renderD128 and renderD129 (in the container SYCL0 = GPU0, SYCL1 = GPU1).
- `SPLIT=layer`: `-sm layer --fit on --fit-target T0,1024`. This llama.cpp build takes a per-device margin list
  (`-fitt MiB0,MiB1`). T0 = GPU0 free at the start minus 3,988 MiB, so the fit leaves production's reserve free whatever
  production holds at that moment. Checked with `llama fit-params` on GPU0: with target 10,300 it put 24 layers on the
  card with 23 expert blocks moved to the CPU, 3,938 MiB used, 10,332 MiB left free (target met). Layers and experts
  that do not fit go to system RAM (`--n-gpu-layers auto`).
- `SPLIT=tensor`: llama.cpp's fit is not implemented for tensor split, so the margin does nothing there. The mode gives
  GPU0 a fixed `-ts` share of 3,988 and refuses a model that would not fit the cards (no RAM spill). No conf uses it yet.
- The T0 figure is measured again at every server start (ctx retries and walks, each mtptune arm).
- The conf must have `--fit on` and must not set `--fit-target`, `-ts`, `-sm`, `--device` or `-mg`.
- DEV=1 behaviour is byte-identical (checked: same docker run argument list for two DEV=1 confs with old and new run-step.sh).

## Guard

Before the start: production container running and healthy, `/health` answers, GPU0 free leaves T0 >= 1,024
(else exit 95). Then every 10 s for the whole step (run-step.sh starts it; it covers smoke, p1, timing, ctx, mtptune, p1card):

- production `noevia-inference-llama-1`: running, healthy, same RestartCount and StartedAt as at the start. A restart or
  "unhealthy" trips the guard. Read-only `docker inspect`; production is never stopped or touched.
- production `/health`: two failures in a row trip it.
- this run's own GPU0 memory (xe fdinfo of our container, drm-total-vram0 on 0000:04:00.0) over 4,500 MiB trips it. That
  is the reserve rule: room for production (card total minus our share) stays at or over 11,803 MiB.
- GPU0 free under 768 MiB (whole card, probed every 5 minutes) trips it.
- Reading our own GPU0 memory failing 6 times in a row trips it (fail-safe).

A trip removes our container only (`eval-srv-ladder-*`), writes the reason to `state/<conf>.<step>.gpu2stop`, logs
`GPU2_GUARD_STOP: <reason>` and the step exits 96.

Production loading a model into its reserve while we run is expected and allowed: GPU0 free then drops (for example to
about 2.6 GB with the 8.7 GB preset), but our share stays inside the budget, so the run goes on.

## Files

- `gpu2.sh` (new), `run-step.sh`, `ctx-run.sh`, `mtp-tune.sh`, `queue-model.sh`, `make-confs.sh` (kinds 2gpu, 2gpuslow),
  `mtp-heads.tsv` (comment: the twins match the same prefixes). Self-test without GPU: `bash tmp/gpu2-selftest.sh`.
- Confs: `~/noevia-work/evals/models/ladder-*-2gpu.conf` (8).

## Open

- SYCL `llama fit-params` (autoengine-llama:5f60181) segfaults (rc 139); the projection above used production's Vulkan
  build. The SYCL server itself fits fine on GPU1 (all `--fit` ladder confs).
- First real two-card run: job 0520aa (Gemma 26B smoke), after the running job 0520.
