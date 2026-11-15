# R5-PASS-ANATOMY: 27B decode pass anatomy without per-op sync (council r5 item 5)

Worker r1-flagsweep-27b, 2026-11-14, job 0042-0614 (quiet start: P-core busy 0.79, 1-min load 3.1-6.0). Script only:
`tools/pass-anatomy.sh` + `tools/pass_anatomy.py`; raw results in `~/noevia-work/agents/r1-flagsweep-27b-runs/anatomy/`.

## Method

- Server: llama-server, 27B measured_best env (`GGML_SYCL_IQ4_REORDER=1`, `IQ4NL_NCOLS=1`, `DEV2DEV_MEMCPY=2`,
  `SYCL_ENABLE_DEFAULT_CONTEXTS=0`) with the frozen flags (`-sm tensor`, MTP n=2, `-ub 1024 -b 2048`, `-c 135168`) on the
  master image `autoengine-llama:18d06fc-master`, which already carries VTune 2026.4 (no derived image was needed).
- `vtune -collect xpu-offload` (Level Zero host API + GPU task timing, no per-op queue sync). Per context: warm-up, prompt
  prefilled (n_predict 1, cached), then the same prompt for 256 decode tokens (4 prompt tokens re-evaluated), then pause +
  SIGTERM (`vtune -command stop` hangs with the target suspended, so it is not used).
- Two findings about the tool, handled in the analyzer: `-start-paused` does NOT stop the GPU/host task tracing (the
  result holds load, warm-up and prefill too), and the stored timestamps tick at 10 GHz, not at the 1 GHz
  `dd_marker_info.sys_frequency`. The analyzer splits the timeline at > 0.5 s idle gaps and takes the cluster whose length
  matches the decode request's server time: 11320 ms vs 11326 ms (4K) and 12917 vs 12924 ms (32K), 0.05 % both. All numbers
  below are inside that window, divided by the request's target passes (102 at 4K, 96 at 32K).
- **VTune overhead.** Tracing slows the pass: 108.6 ms/pass at 4K and 131.9 ms at 32K under VTune, against about 87 ms
  unprofiled at 4K (0563: 87.2 ms prose on the frozen 27B). Kernel durations are GPU timestamps and are taken as real;
  idle time is inflated by roughly the overhead (about 22-24 ms/pass at 4K). Where a gate is about idle time, both the
  measured value and a value scaled to an 87 ms pass are given.

## Summary (4K; 32K in brackets), per target pass

| quantity | card 1 | card 2 |
|---|---|---|
| GPU busy, ms (share of the 111 ms VTune pass) | 67.6 (60.9 %) [79.4, 59.0 %] | 65.5 (59.0 %) [76.3, 56.7 %] |
| of which kernels / copies, ms | 64.3 / 3.2 [76.0 / 3.3] | 64.3 / 1.2 [75.1 / 1.3] |
| busy share of an 87 ms unprofiled pass (estimate) | about 78 % | about 75 % |
| idle inside decode segments, ms (next to a copy / other) | 37.7 (8.2 / 29.5) [48.7 (14.3 / 34.4)] | 40.1 (35.6 / 4.5) [52.1 (46.5 / 5.6)] |
| kernel instances | 2565 [2569] | 2568 [2572] |

Both cards together: mat-vec kernels 112.4 ms [113.1], all other kernels 16.3 ms [38.0, of which FA 25.1], copies 4.4 ms
(617 per pass), host waits 336 `zeEventHostSynchronize` per pass (34.0 ms of host time, overlapping GPU work).

Decode structure: 5.6 GPU segments per pass (split at > 0.3 ms with both cards idle): about 3.0 short ones (49-87 kernels,
3.7 ms mean = the MTP draft decodes) and 2.3 long ones (the verify decode, which itself shows about one > 0.3 ms both-idle
gap; 41 ms mean per segment). Both-idle time between segments: 5.2 ms/pass at 4K, 5.9 ms at 32K (under VTune).

## Gates (written before the run)

- **GPU busy >= 90 % on both cards: NO.** 59-61 % under VTune, about 75-78 % of an unprofiled 87 ms pass. About 20 ms of
  each pass is not kernel time even after removing the tracing overhead. r1 #5 step 2 is not closed by this gate.
- **Idle between decodes > 8 ms/pass (r1 #5 step 2): NO.** 5.2 ms (4K) / 5.9 ms (32K) even with VTune overhead in it. The
  gaps between the four decodes are not where the time goes.
- **Idle next to exchange copies > 6 ms/pass on a card (size r4 item 10 for decode): YES on card 2.** Card 2 idles 35.6 ms
  per pass (46.5 at 32K) while a copy is in flight on either card or right next to its own copy; card 1 8.2 ms (14.3).
  Scaled to an 87 ms pass that is still about 16 ms on card 2. Caveat: with about 300 copies per card per pass the
  "next to a copy" test is generous; the asymmetry (card 2 waits, card 1 does not) is the robust part: card 2 waits on the
  exchange from card 1.
- **Item 9 (quantise + 48-row q8_0 >= 1.0 ms/pass/card): YES.** `quantize_row_q8_1` runs 901 times per pass (450 per card,
  2.0 us each) = 0.89 ms/card; the small q8_0 XMX mat-vecs (global dim 40: 190 per pass, 0.36 ms/card; dim 640: 42 per
  pass, 0.34 ms/card) add up to 1.25-1.59 ms/card with quantise. Rank item 9 by these counts: 450 quantise launches per
  card per pass at about 2 us is the larger part.

## Synced (0533) vs unsynced (this run)

The per-op-synced profile (prof-report.md) overstates by op class: MUL_MAT x1.16, FLASH_ATTN x1.0, GET_ROWS x1.4,
ALLREDUCE x1.3-1.4, GATED_DELTA_NET x1.3, RMS_NORM x2.1, SET_ROWS x1.9, ADD x3.1, SCALE x5.2, UNARY x9.3 (UNARY and MUL/ADD
classes overlap because of fused kernels). Estimates of small-op savings built on prof-report.md should be divided by
these factors; mat-vec and FA estimates hold within about 15 %.

## Generated tables (`tools/pass_anatomy.py report`)

### 27B 4k: 256 tokens, 102 target passes, drafts 154/200; server 108.62 ms/pass under VTune, GPU window 110.985 ms/pass (window = the decode request's cluster: 11320.4 ms vs server 11326.3 ms, tick rate 1e+10 Hz)

| card | busy % | busy ms/pass | kernels ms | copies ms | idle ms/pass | instances/pass |
|---|---|---|---|---|---|---|
| dev1 | 60.9 | 67.569 | 64.346 | 3.223 | 43.416 | 2564.6 |
| dev2 | 59.0 | 65.504 | 64.288 | 1.216 | 45.481 | 2567.6 |

Gates (written before the run):

- GPU busy >= 90 % on both cards (remainder is kernels; close r1 #5 step 2): 59.0 % -> **no**
- idle between decodes > 8 ms/pass (r1 #5 step 2 gate): 5.19 ms -> **no**
- idle next to exchange copies > 6 ms/pass on a card (size r4 item 10 for decode): 35.57 ms -> **yes**
- item 9: quantise kernels + q8_0 mat-vecs >= 1.0 ms/pass/card: 1.84 ms/card (quantise 0.89, q8_0 mat-vec 0.96; q8_0 includes every q8_0 mat-vec, see table) -> **yes**

Decode segments (both cards idle > 0.3 ms splits them): 5.64 per pass, idle between them 5.192 ms/pass

| kind (kernels) | per pass | dur ms median | mean | gap before ms median | mean |
|---|---|---|---|---|---|
| 49-87 | 3.05 | 4.496 | 3.73 | 0.563 | 0.825 |
| 157-4879 | 2.28 | 36.373 | 40.989 | 0.922 | 0.939 |
| 10-17 | 0.2 | 4.006 | 2.962 | 0.47 | 1.876 |
| 1-6 | 0.05 | 0.266 | 0.543 | 0.352 | 2.734 |
| 32-35 | 0.04 | 3.341 | 2.617 | 0.848 | 0.745 |
| 118-119 | 0.02 | 3.951 | 3.951 | 1.36 | 1.36 |

Both-cards-idle gaps per pass: 0.01-0.05 ms: 187.25 x, 4.131 ms; 0.05-0.3 ms: 15.25 x, 1.488 ms; 0.3-1 ms: 3.69 x, 1.99 ms; 1-5 ms: 1.89 x, 2.772 ms; <0.01 ms: 3551.77 x, 9.052 ms; >5 ms: 0.05 x, 0.43 ms

Idle inside segments per card: dev1 37.737 ms (next to a copy 8.223, other 29.513); dev2 40.096 ms (next to a copy 35.571, other 4.525)

Copies: 617.0 per pass, 4.439 ms (all cards). Host waits: 336.27 calls, 33.979 ms per pass: zeEventHostSynchronize 336.27 x 33.979 ms

Top 20 non-mat-vec kernels (both cards):

| kernel | class | per pass | ms/pass | us mean |
|---|---|---|---|---|
| flash_attn_tile | FLASH_ATTN_EXT | 37.92 | 3.5381 | 93.3 |
| get_rows_sycl_float | GET_ROWS | 197.92 | 2.5004 | 12.63 |
| rms_norm_mul_f32_sycl | RMS_NORM | 451.53 | 2.0532 | 4.55 |
| quantize_row_q8_1_sycl | MUL_MAT | 901.39 | 1.7713 | 1.97 |
| launch_gated_delta_net | GATED_DELTA_NET | 96.0 | 1.4969 | 15.59 |
| set_rows_sycl | SET_ROWS | 171.84 | 0.9168 | 5.34 |
| concat_T_sycl_non_cont | CONCAT | 95.06 | 0.7456 | 7.84 |
| bin_bcast_sycl<op_add> | ADD | 259.92 | 0.719 | 2.77 |
| rms_norm_scale_f32_sycl | RMS_NORM | 192.0 | 0.5185 | 2.7 |
| rope_multi_sycl | ROPE | 75.84 | 0.3116 | 4.11 |
| kernel_ssm_conv_impl | SSM_CONV | 96.0 | 0.2835 | 2.95 |
| ggml_backend_sycl_comm_allreduce_tensor | ALLREDUCE | 267.84 | 0.2031 | 0.76 |
| add_unary_mul_sycl | ADD | 96.0 | 0.1825 | 1.9 |
| launch_fattn | FLASH_ATTN_EXT | 37.92 | 0.1753 | 4.62 |
| ggml_cpy_f32_i32_sycl | CPY | 96.0 | 0.1648 | 1.72 |
| unary_mul_sycl | MUL | 133.92 | 0.1638 | 1.22 |
| ggml_sycl_op_unary | UNARY | 96.0 | 0.1278 | 1.33 |
| scale_f32_sycl | SCALE | 96.0 | 0.089 | 0.93 |
| ggml_cpy_f32_f32_sycl | CPY | 37.92 | 0.0788 | 2.08 |
| ggml_sycl_op_arange | OTHER | 96.0 | 0.0732 | 0.76 |

Mat-vec kernels:

| kernel | per pass | ms/pass | us mean | top global dims |
|---|---|---|---|---|
| xmx_mul_mat_launch_ks<xmx_traits_q45_k> | 408.67 | 46.2729 | 113.23 | [5440] 110.94/pass 22.118 ms, [3840] 156.67/pass 10.882 ms, [6400] 77.45/pass 6.567 ms, [10880] 31.84/pass 4.398 ms |
| launch_mul_mat_vec_q_glu<iq4_xs> | 56.0 | 24.0293 | 429.09 | [139264] 56.0/pass 24.029 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q6_k> | 93.06 | 14.2968 | 153.63 | [155200] 1.96/pass 4.663 ms, [5440] 17.82/pass 4.145 ms, [3840] 49.51/pass 4.052 ms, [6400] 3.96/pass 0.614 ms |
| reorder_mul_mat_vec_iq_q8_1_sycl_ncols | 104.96 | 12.2547 | 116.75 | [81920] 65.35/pass 7.853 ms, [139264] 19.8/pass 2.809 ms, [98304] 9.9/pass 1.020 ms, [49152] 9.9/pass 0.572 ms |
| dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd | 20.49 | 11.5906 | 565.66 | [248320] 3.96/pass 9.356 ms, [10240] 12.39/pass 1.756 ms, [12288] 3.94/pass 0.472 ms, [17408] 0.02/pass 0.004 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q8_0> | 235.67 | 1.7809 | 7.56 | [40] 190.12/pass 0.717 ms, [640] 41.59/pass 0.672 ms, [3840] 3.96/pass 0.392 ms |
| dequantize_mul_mat_vec_glu_reorder_esimd | 4.37 | 1.4578 | 333.4 | [34816] 4.37/pass 1.458 ms |
| dequantize_mul_mat_vec_q5_K_sycl_reorder_esimd | 2.94 | 0.266 | 90.44 | [10240] 1.92/pass 0.191 ms, [6144] 0.63/pass 0.036 ms, [17408] 0.16/pass 0.022 ms, [12288] 0.16/pass 0.016 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q3_k> | 2.0 | 0.1943 | 97.17 | [10880] 2.0/pass 0.194 ms |
| q8_0_esimd_launch<esimd_dmmv_row_pair_policy> | 10.18 | 0.1363 | 13.4 | [2048] 8.25/pass 0.126 ms, [96] 1.88/pass 0.007 ms, [20480] 0.04/pass 0.004 ms |
| reorder_mul_mat_vec_iq_q8_1_sycl | 1.04 | 0.1066 | 102.59 | [81920] 0.65/pass 0.068 ms, [139264] 0.2/pass 0.025 ms, [98304] 0.1/pass 0.009 ms, [49152] 0.1/pass 0.005 ms |

Synced (0533 GGML_SYCL_OP_PROFILE, 36 passes) vs unsynced (this run), ms per target pass summed over cards (ALLREDUCE unsynced = exchange kernels + copies):

| op class | synced ms | synced calls | unsynced ms | synced / unsynced |
|---|---|---|---|---|
| MUL_MAT | 132.306 | 939.1 | 114.158 | 1.16 |
| ALLREDUCE | 6.44 | 133.9 | 4.642 | 1.39 |
| RMS_NORM | 5.632 | 643.3 | 2.633 | 2.14 |
| FLASH_ATTN_EXT | 3.938 | 37.9 | 3.713 | 1.06 |
| GET_ROWS | 3.408 | 197.9 | 2.5 | 1.36 |
| ADD | 2.791 | 363.8 | 0.901 | 3.1 |
| GATED_DELTA_NET | 1.938 | 96.0 | 1.497 | 1.29 |
| SET_ROWS | 1.76 | 171.8 | 0.917 | 1.92 |
| CONCAT | 1.309 | 101.9 | 0.762 | 1.72 |
| UNARY | 1.201 | 229.9 | 0.128 | 9.38 |
| SSM_CONV | 0.701 | 96.0 | 0.283 | 2.48 |
| ROPE | 0.634 | 75.8 | 0.312 | 2.03 |
| CPY | 0.609 | 96.0 | 0.244 | 2.5 |
| SCALE | 0.464 | 96.0 | 0.089 | 5.21 |
| ARANGE | 0.453 | 96.0 | 0.0 | None |
| CONT | 0.266 | 37.9 | 0.0 | None |
| GLU | 0.179 | 28.0 | 0.057 | 3.14 |

### 27B 32k: 256 tokens, 96 target passes, drafts 160/189; server 131.855 ms/pass under VTune, GPU window 134.552 ms/pass (window = the decode request's cluster: 12917.0 ms vs server 12923.8 ms, tick rate 1e+10 Hz)

| card | busy % | busy ms/pass | kernels ms | copies ms | idle ms/pass | instances/pass |
|---|---|---|---|---|---|---|
| dev1 | 59.0 | 79.357 | 76.025 | 3.332 | 55.195 | 2569.1 |
| dev2 | 56.7 | 76.302 | 75.052 | 1.25 | 58.25 | 2572.1 |

Gates (written before the run):

- GPU busy >= 90 % on both cards (remainder is kernels; close r1 #5 step 2): 56.7 % -> **no**
- idle between decodes > 8 ms/pass (r1 #5 step 2 gate): 5.90 ms -> **no**
- idle next to exchange copies > 6 ms/pass on a card (size r4 item 10 for decode): 46.48 ms -> **yes**
- item 9: quantise kernels + q8_0 mat-vecs >= 1.0 ms/pass/card: 1.87 ms/card (quantise 0.91, q8_0 mat-vec 0.96; q8_0 includes every q8_0 mat-vec, see table) -> **yes**

Decode segments (both cards idle > 0.3 ms splits them): 5.68 per pass, idle between them 5.903 ms/pass

| kind (kernels) | per pass | dur ms median | mean | gap before ms median | mean |
|---|---|---|---|---|---|
| 5-86 | 3.38 | 5.944 | 4.787 | 0.664 | 1.036 |
| 129-4879 | 2.29 | 42.937 | 49.088 | 0.948 | 1.05 |
| 1-1 | 0.01 | 0.004 | 0.004 | None | None |

Both-cards-idle gaps per pass: 0.01-0.05 ms: 273.16 x, 5.954 ms; 0.05-0.3 ms: 13.6 x, 1.495 ms; 0.3-1 ms: 3.55 x, 2.218 ms; 1-5 ms: 2.03 x, 3.087 ms; <0.01 ms: 3416.79 x, 8.631 ms; >5 ms: 0.08 x, 0.599 ms

Idle inside segments per card: dev1 48.708 ms (next to a copy 14.291, other 34.417); dev2 52.053 ms (next to a copy 46.477, other 5.576)

Copies: 618.4 per pass, 4.582 ms (all cards). Host waits: 337.54 calls, 34.288 ms per pass: zeEventHostSynchronize 337.54 x 34.288 ms

Top 20 non-mat-vec kernels (both cards):

| kernel | class | per pass | ms/pass | us mean |
|---|---|---|---|---|
| flash_attn_tile | FLASH_ATTN_EXT | 37.96 | 24.7489 | 652.0 |
| get_rows_sycl_float | GET_ROWS | 197.96 | 2.5295 | 12.78 |
| rms_norm_mul_f32_sycl | RMS_NORM | 451.75 | 2.0781 | 4.6 |
| quantize_row_q8_1_sycl | MUL_MAT | 907.98 | 1.8209 | 2.01 |
| launch_gated_delta_net | GATED_DELTA_NET | 96.0 | 1.5503 | 16.15 |
| set_rows_sycl | SET_ROWS | 171.92 | 0.9436 | 5.49 |
| concat_T_sycl_non_cont | CONCAT | 96.0 | 0.7674 | 7.99 |
| bin_bcast_sycl<op_add> | ADD | 259.96 | 0.729 | 2.8 |
| rms_norm_scale_f32_sycl | RMS_NORM | 192.0 | 0.5236 | 2.73 |
| rope_multi_sycl | ROPE | 75.92 | 0.382 | 5.03 |
| launch_fattn | FLASH_ATTN_EXT | 37.96 | 0.3602 | 9.49 |
| kernel_ssm_conv_impl | SSM_CONV | 96.0 | 0.2883 | 3.0 |
| ggml_backend_sycl_comm_allreduce_tensor | ALLREDUCE | 267.92 | 0.2018 | 0.75 |
| add_unary_mul_sycl | ADD | 96.0 | 0.1839 | 1.92 |
| ggml_cpy_f32_i32_sycl | CPY | 96.0 | 0.1652 | 1.72 |
| unary_mul_sycl | MUL | 133.96 | 0.165 | 1.23 |
| ggml_sycl_op_unary | UNARY | 96.0 | 0.1284 | 1.34 |
| ggml_cpy_f32_f32_sycl | CPY | 37.96 | 0.0888 | 2.34 |
| scale_f32_sycl | SCALE | 96.0 | 0.0885 | 0.92 |
| ggml_sycl_op_arange | OTHER | 96.0 | 0.0733 | 0.76 |

Mat-vec kernels:

| kernel | per pass | ms/pass | us mean | top global dims |
|---|---|---|---|---|
| xmx_mul_mat_launch_ks<xmx_traits_q45_k> | 412.0 | 46.8429 | 113.7 | [5440] 112.0/pass 22.427 ms, [3840] 158.0/pass 10.994 ms, [6400] 78.0/pass 6.647 ms, [10880] 32.0/pass 4.444 ms |
| launch_mul_mat_vec_q_glu<iq4_xs> | 56.0 | 24.153 | 431.3 | [139264] 56.0/pass 24.153 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q6_k> | 93.98 | 14.4598 | 153.86 | [155200] 1.98/pass 4.726 ms, [5440] 18.0/pass 4.202 ms, [3840] 50.0/pass 4.076 ms, [6400] 4.0/pass 0.622 ms |
| reorder_mul_mat_vec_iq_q8_1_sycl_ncols | 106.0 | 12.5555 | 118.45 | [81920] 66.0/pass 8.033 ms, [139264] 20.0/pass 2.882 ms, [98304] 10.0/pass 1.053 ms, [49152] 10.0/pass 0.587 ms |
| dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd | 19.81 | 11.6537 | 588.2 | [248320] 3.98/pass 9.450 ms, [10240] 11.88/pass 1.726 ms, [12288] 3.96/pass 0.478 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q8_0> | 238.0 | 1.801 | 7.57 | [40] 192.0/pass 0.729 ms, [640] 42.0/pass 0.682 ms, [3840] 4.0/pass 0.391 ms |
| dequantize_mul_mat_vec_glu_reorder_esimd | 3.96 | 1.347 | 340.3 | [34816] 3.96/pass 1.347 ms |
| xmx_mul_mat_launch_ks<xmx_traits_q3_k> | 2.0 | 0.1964 | 98.21 | [10880] 2.0/pass 0.196 ms |
| q8_0_esimd_launch<esimd_dmmv_row_pair_policy> | 7.92 | 0.1213 | 15.33 | [2048] 7.92/pass 0.121 ms |

Synced (0533 GGML_SYCL_OP_PROFILE, 32 passes) vs unsynced (this run), ms per target pass summed over cards (ALLREDUCE unsynced = exchange kernels + copies):

| op class | synced ms | synced calls | unsynced ms | synced / unsynced |
|---|---|---|---|---|
| MUL_MAT | 131.882 | 939.0 | 114.952 | 1.15 |
| FLASH_ATTN_EXT | 24.505 | 37.9 | 25.109 | 0.98 |
| ALLREDUCE | 6.266 | 133.9 | 4.784 | 1.31 |
| RMS_NORM | 5.609 | 643.2 | 2.664 | 2.11 |
| GET_ROWS | 3.521 | 197.9 | 2.53 | 1.39 |
| ADD | 2.788 | 363.8 | 0.913 | 3.05 |
| GATED_DELTA_NET | 2.002 | 96.0 | 1.55 | 1.29 |
| SET_ROWS | 1.837 | 171.8 | 0.944 | 1.95 |
| CONCAT | 1.35 | 101.9 | 0.775 | 1.74 |
| UNARY | 1.185 | 229.9 | 0.128 | 9.26 |
| ROPE | 0.701 | 75.8 | 0.382 | 1.84 |
| SSM_CONV | 0.695 | 96.0 | 0.288 | 2.41 |
| CPY | 0.608 | 96.0 | 0.254 | 2.39 |
| SCALE | 0.469 | 96.0 | 0.088 | 5.33 |
| ARANGE | 0.456 | 96.0 | 0.0 | None |
| CONT | 0.263 | 37.9 | 0.0 | None |
| GLU | 0.178 | 28.0 | 0.059 | 3.02 |

