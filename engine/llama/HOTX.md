# Static hot-expert GPU pin on the n-cpu-moe path (branch `hotx`)

Survey: `PORT-CANDIDATES.md` li58 item 2c / li59 ("static hot-expert GPU pin inside MUL_MAT_ID"), skew from
`ITERATIONS.md` 2026-11-13T19:20Z (top 20 % of a layer's experts = 60 % of its decode routes).
Target: Flash-Next GSQ-RCO IQ3_XXS (arch qwen4exp) with the 043a layout
`-sm layer -ts 26,22 --n-cpu-moe 42 -ub 1024 -b 1024 -t 16` + MTP n=2 (17.38 t/s short / 13.51 @4K / pp 195).

## Design

`--n-cpu-moe 42` keeps the routed experts of layers 0-41 in host memory, so every decode token reads 10 experts per
layer from DRAM on the CPU. The pin copies the most-routed experts of those layers into device memory once, and
`build_moe_ffn` (src/llama-graph.cpp, the generic MoE builder qwen4exp uses) computes such a layer in two passes:

```
ids      = selected experts [n_used, n_tokens]          (unchanged router / top-k / weights)
hot_ids  = get_rows(hot_map,  ids)   hot_map[e]  = slot of e in the device copy, -1 if cold   (device, I32 [1, n_expert])
cold_ids = get_rows(cold_map, ids)   cold_map[e] = e if cold, -1 if hot                       (host,   I32 [1, n_expert])
experts  = FFN(device copies, hot_ids) + FFN(host tensors, cold_ids)     FFN = up/gate MUL_MAT_ID, swiglu, down MUL_MAT_ID
```

then the existing path continues (biases, router weights, sum over the used experts). MUL_MAT_ID writes a zero row for
id -1 on every path used here (ggml-cpu ~1670 and the CPU repack kernel; SYCL fused MMVQ decode, per-expert loop,
grouped GEMM and the device schedule), and a zero row stays zero through swiglu and down, so each pass contributes only
its own experts and the sum equals the single pass. This is the same structure the MoE cache uses for its CPU part
(`cache.cpu_ids`); no new kernels. The FFN is built twice rather than splitting each projection, because the
intermediate rows of each pass are already zero where the other pass owns the expert.

Pieces:

| file | what |
|---|---|
| `src/llama-hot-experts-plan.{h,cpp}` | model-free: ranking parser, greedy budget plan, device map parser |
| `src/llama-hot-experts.{h,cpp}` | creation (budget, allocation, copy, maps, op checks, logs), lookup by layer / expert tensor |
| `src/llama-graph.cpp` `build_moe_ffn` | the two passes (only for a layer with a pin, when the MoE cache does not serve it, no LoRA, no Hadamard-folded or precision-policy expert) |
| `src/llama-context.cpp` | creation after the first `sched_reserve` of the first default context, then a second reserve; memory breakdown; node budget; **`sched_copy_experts` skips id -1** (it asserted `id >= 0`: the offloaded prefill MUL_MAT_ID of the cold pass now uploads only the cold experts it uses) |
| `src/llama-model.cpp` | while `AE_HOT_EXPERTS` is set: records each expert tensor's file offset and keeps a dup'd fd (a repacked CPU tensor has no readable original bytes) |
| `tests/test-hot-experts.cpp` | two-pass == single pass on CPU (plain and CPU_REPACK host experts), parser/plan/device-map checks |
| `rust/hot-experts` | the policy: trace -> ranked hot.tsv |

When it is created: in `llama_context`'s constructor after the worst-case graphs are reserved, so the budget sees the
dense weights, the KV cache and the compute buffers of that context. It is a model-level object (`model.hot_experts`),
made once by the first `LLAMA_CONTEXT_TYPE_DEFAULT` context and shared by later contexts (the MTP head context reuses
it, it does not make its own). Not created with the MoE cache (`--moe-cache-mib`), the SSD sink (`--ssd-*`), tensor
split mode, or a no_alloc model.

Budget per GPU = min(reported free, total - this context's model+KV+compute bytes on it) - margin, capped by
`AE_HOT_EXPERTS_MIB`. The ranking is taken line by line in file order: a line is pinned if its layer's experts are all
CPU-resident, the layer is below `AE_HOT_EXPERTS_K` hot experts, and the expert (+ the layer's tensor overhead for its
first one) fits its device's remaining budget. Layers that end below `AE_HOT_EXPERTS_MIN_K` are dropped. Hot experts are
read from the host tensor when it is in a host buffer (plain CPU / mmap), else from the model file.

Errors (bad ranking line, bad env value, allocation failure, an op the device does not run) are logged as
`llama_hot_experts: <reason>; hot-expert pin disabled` and the context continues without the pin.

## Environment

| variable | default | meaning |
|---|---|---|
| `AE_HOT_EXPERTS` | unset = **off** | path of the ranked hot.tsv. Unset: no new code runs; graphs, allocations and logs are as on master |
| `AE_HOT_EXPERTS_MIB` | 0 = no cap | per-GPU cap of the pinned bytes, MiB |
| `AE_HOT_EXPERTS_MARGIN_MIB` | 1536 | VRAM left free on each GPU after the pin (covers the MTP context's KV/compute buffers, later reallocations) |
| `AE_HOT_EXPERTS_K` | 0 = no cap | at most K hot experts per layer |
| `AE_HOT_EXPERTS_MIN_K` | 1 | drop layers that would get fewer hot experts (each pinned layer adds a device pass) |
| `AE_HOT_EXPERTS_DEVICE` | `0` | GPU index (in the context's GPU order: 0 = SYCL0) for the hot experts, or `layer` = the GPU that runs the layer (with `-ts 26,22`: layers 0-25 on SYCL0, 26-47 on SYCL1) |
| `AE_HOT_EXPERTS_DEVICE_MAP` | empty | per-layer override, `a-b:d,c:d` (inclusive layer ranges), wins over `AE_HOT_EXPERTS_DEVICE` |

Suggested first runs (043a args unchanged, plus `-e AE_HOT_EXPERTS=/path/hot.tsv` in the container):
1. default (GPU0, auto budget); 2. `AE_HOT_EXPERTS_DEVICE=layer` (both GPUs, no cross-device activation copies);
3. if a run OOMs at the MTP context or later, raise `AE_HOT_EXPERTS_MARGIN_MIB` or set `AE_HOT_EXPERTS_MIB`.

## Expected log lines (stderr; summary lines are WARN so llama-server shows them at default verbosity)

```
llama_hot_experts: ranking /path/hot.tsv: 23031 entries
llama_hot_experts: SYCL0: budget N MiB (free F of T MiB, this context C MiB, margin 1536 MiB, cap none)
llama_hot_experts: SYCL1: budget N MiB (...)
llama_hot_experts: skipped ranking entries: 0 invalid/repeated, M of layers not pinnable (...), 0 over AE_HOT_EXPERTS_K=0, B over budget, 0 of layers below AE_HOT_EXPERTS_MIN_K=1
llama_hot_experts: SYCL0: X MiB of hot experts (plan X' MiB)
llama_hot_experts: pinned P experts of 42 layers (S% of their ranked routes); these layers run their routed experts as a device pass plus a host pass
llama_context: reserving ...                      (a second reserve after the pin)
```
With `-v`: one INFO line per layer, `llama_hot_experts: layer  L:  K of 512 experts on SYCL0, S% of the layer's ranked routes`.
"M of layers not pinnable" counts the ranking lines of layers 42-47 (their experts are already on GPU1) and of any
layer whose experts are not in host memory. The memory breakdown at exit counts the pin under the GPU's model bytes.
In a profile, each pinned layer shows an extra `ffn_moe_hot_ids-L` / `ffn_moe_cold_ids-L` GET_ROWS and a MUL_MAT_ID
triple on the device (`ffn_moe_down_hot-L`), the CPU MUL_MAT_ID with fewer active experts, and `ffn_moe_down_merged-L`.

What to check on the GPU: same output as without the pin (greedy, temp 0: tokens may differ only by float rounding;
the device and the host kernels sum in different orders), decode t/s short / @4K, prefill (its cold pass uploads only
the cold experts it uses), VRAM headroom (no OOM after the MTP context is created).

## The ranking (hot.tsv) and how to make one

`rust/hot-experts` (lib + bin `hot-experts`): reads an `AECT0001` routing trace (format `rust/verify-batch/src/trace.rs`),
counts the routes of **decode** tokens per layer (prefill records ignored; route records after a `begin` with
decode = 0 ignored), ranks all (layer, expert) pairs by `p = routes / decode tokens of the layer` (global, best first;
ties by layer then expert) and writes `# comments` then `layer \t expert \t count \t p` lines.

```
cd rust/hot-experts
CARGO_TARGET_DIR=$PWD/target ~/bin/devrun cargo run --offline --release -- <trace.bin> --n-expert 512 -o hot.tsv
# options: --min-count N (default 1), --k-max K (per layer), --layers a-b,c
```

Generated for Flash-Next from b50-cache's 0300 trace (3,591 decode tokens, 48 layers, the IQ3_XXS's weights):
`state/hotx/flashnext-0300-hot.tsv` (23,031 pairs; source
`autoengine-cache/state/cache/0300-profile/out/trace/trace.bin`). Skew: top 10 % = 40.2 %, top 20 % = 60.4 % of a
layer's decode routes; the first 4,896 lines (~102/layer) cover 60.1 % of all routes.
A trace from the IQ3_XXS itself on QA prompts would be the better source; the 0300 trace comes from the same weights.

## Tests

- `tests/test-hot-experts` (ctest label `main behavior backend`, links ggml + the plan file; no model, no GPU).
  Two-pass vs single-pass on the CPU backend, 36 plain cases (f32/f32, q8_0/q4_0, iq3_xxs/iq4_nl, iq2_xxs/iq4_nl x
  T = 1, 3, 37 x 1, 7, 31 hot of 32 experts, n_used 6; checked after `up` and after down x router weight): all
  **bitwise identical** (max err 0). 6 CPU_REPACK cases (q4_0_8x8, iq4_nl_8x8 host experts, plain hot copy): max abs
  err <= 6.1e-5 on outputs up to ~630 (the repacked kernel sums in another order); q8_0 has no repack layout on this
  CPU (skipped). Plus ranking parser / budget plan / device map checks. Result 0042-0466: "all checks passed".
  The SYCL build's binary aborts in the GPU-less build container at SYCL registration ("can not find preferred GPU
  platform"), so build-hotx.sh ran the CPU-only build of the test; with GPUs it runs from the image as `/app/test-hot-experts`.
- `rust/hot-experts`: `CARGO_TARGET_DIR=$PWD/target ~/bin/devrun cargo test --offline` (6 tests, pass).

## Status

GPU validation is done by the lead (not run here: no GPU or model runs on this branch yet).

| image | commit | status |
|---|---|---|
| `autoengine-llama:5d5b093-hotx` | 5d5b093 | built 19:00Z (evalq `0042-0466` rc 0, 451 s; image sha256:b58e0b7ca126). Only compiler warning in touched files is the pre-existing `missing field 'post_exp_norm' initializer` (llama-graph.cpp:2512). test-hot-experts PASS (CPU-only build). Contains `/app/test-hot-experts`. GPU validation pending |

How to enable (043a command unchanged): mount the ranking and set the env, e.g.
`-v /home/sebastian/noevia-work/autoengine-hotx/state/hotx:/hotx:ro -e AE_HOT_EXPERTS=/hotx/flashnext-0300-hot.tsv`
(optionally `-e AE_HOT_EXPERTS_DEVICE=layer`, `-e AE_HOT_EXPERTS_MIB=...`).
