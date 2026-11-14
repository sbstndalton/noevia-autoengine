#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_sycl_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_sycl_try_gdn_cache_fusion)
void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache);

// GGML_SYCL_FUSE_GDN_GATHER: the input state is read straight from the cache rows that the folded
// GET_ROWS(states, ids) would have gathered: row ids[seq] of `base`, `row_stride` floats apart
struct ggml_sycl_gated_delta_net_state_gather {
    const float *   base;
    const int32_t * ids;
    int64_t         row_stride;
};

// both variants above with the state read through `gather` (nullptr = from src[5] as usual)
void ggml_sycl_op_gated_delta_net_gather(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                         const ggml_sycl_gated_delta_net_fused_cache * cache,
                                         const ggml_sycl_gated_delta_net_state_gather * gather);
