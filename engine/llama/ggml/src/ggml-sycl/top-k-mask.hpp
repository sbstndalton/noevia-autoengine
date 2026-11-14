#pragma once

#include "common.hpp"

// GGML_SYCL_TOP_K_MASK (default 0): port of ggml-cuda/top-k-mask.cu, off keeps the fallback graph
extern int g_ggml_sycl_top_k_mask;

bool ggml_sycl_top_k_mask_supported(const ggml_tensor * op);

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
