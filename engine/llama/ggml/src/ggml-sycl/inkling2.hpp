#pragma once

#include "common.hpp"

// Fused SYCL op chains of the Inkling 2 graph (ported from upstream PR #33060).
// Gated behind GGML_SYCL_INKLING2_FUSE bitmask (default 0 = ALL OFF):
//   bit 0 (1):  situ       (9 ops -> 1 kernel)
//   bit 1 (2):  l2_clip    (2-4 ops -> 1 kernel)
//   bit 2 (4):  depth_mix  (6-8 ops -> 1 kernel)
//   bit 3 (8):  short_conv (8-35 ops -> 1 kernel)
//   bit 4 (16): loop_ctrl  (12 ops -> 2 kernels, T <= 8)
//   31:         all 5 enabled

#define GGML_SYCL_SHORT_CONV_MAX_K     8
#define GGML_SYCL_DEPTH_MIX_MAX_ROWS   16
#define GGML_SYCL_LOOP_CTRL_MAX_TOKENS 8

int ggml_sycl_try_fuse_inkling2(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
