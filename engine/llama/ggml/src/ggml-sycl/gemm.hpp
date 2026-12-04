//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include <cstdlib>
#include <cstring>

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
        else if constexpr (std::is_same_v<T, int8_t>) return dt::s8;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
        const dnnl_dim_t outer = std::min(batches_a, batches_b);
        const dnnl_dim_t ra    = batches_a / outer;
        const dnnl_dim_t rb    = batches_b / outer;
        GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

        dnnl::memory::dims a_dims    = { outer, ra, m, k };
        dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims    = { outer, rb, k, n };
        dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        dnnl::memory::dims   c_dims    = { outer, std::max(ra, rb), m, n };
        dnnl::memory::dims   c_strides = { m * n * std::max(ra, rb), m * n, 1, m };
        const auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);
        dnnl::primitive_attr primitive_attr;
        primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        static const bool deterministic = [] {
            const char * env = std::getenv("GGML_SYCL_DNN_DETERMINISTIC");
            const bool enabled = env && std::strcmp(env, "1") == 0;
            if (enabled) {
                GGML_LOG_INFO("SYCL oneDNN matmul: deterministic primitive attribute enabled\n");
            }
            return enabled;
        }();
        if (deterministic) {
            primitive_attr.set_deterministic(true);
        }

#ifdef GGML_SYCL_F16
        if (at != dt::s8 && bt != dt::s8) {
            primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
        }
#endif

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
        auto c_mem = dnnl::memory(matmul_pd.dst_desc(), eng, c);

        const auto scratchpad_md = matmul_pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        auto matmul_prim = dnnl::matmul(matmul_pd);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });

        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        matmul_prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1);
    }

    // Transposed native layout C^T[N, M] = B^T[N, K] * A^T[K, M] so activations are DNNL_ARG_SRC
    // and weights are DNNL_ARG_WEIGHTS. Supports s8x s8 (per-row/per-col or K-group scales) and f16x s8.
    static bool row_gemm_int8(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * w_s8, const void * a_buf, dt a_dt,
        const void * w_scales, int w_group_k, dt w_scale_dt,
        void * c_f32, const queue_ptr & q) {
        try {
            auto stream = ctx.stream_dnnl(q);
            auto eng    = ctx.engine_dnnl(q);

            // SRC = B^T: [1, N, K] row-major (strides {N*K, K, 1})
            const dnnl::memory::dims src_dims    = { 1, n, k };
            const dnnl::memory::dims src_strides = { (dnnl_dim_t) n * k, k, 1 };
            const auto src_md = dnnl::memory::desc(src_dims, a_dt, src_strides);

            // WEIGHTS = A^T: [1, K, M] col-major (strides {M*K, 1, K}) since w_s8 is [M, K] row-major
            const dnnl::memory::dims wei_dims    = { 1, k, m };
            const dnnl::memory::dims wei_strides = { (dnnl_dim_t) m * k, 1, k };
            const auto wei_md = dnnl::memory::desc(wei_dims, dt::s8, wei_strides);

            // DST = C^T: [1, N, M] row-major (strides {N*M, M, 1}) == C[M, N] col-major!
            const dnnl::memory::dims dst_dims    = { 1, n, m };
            const dnnl::memory::dims dst_strides = { (dnnl_dim_t) n * m, m, 1 };
            const auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            static const bool deterministic = [] {
                const char * env = std::getenv("GGML_SYCL_DNN_DETERMINISTIC");
                return env && std::strcmp(env, "1") == 0;
            }();
            if (deterministic) {
                attr.set_deterministic(true);
            }
            if (a_dt == dt::f16) {
                attr.set_fpmath_mode(dnnl::fpmath_mode::f16, /*apply_to_int=*/ true);
            }
            dnnl::memory wei_scales_mem;
            if (w_scales != nullptr && w_group_k > 0) {
                const int n_groups = k / w_group_k;
                // mask bits for [1, K, M]: bit 1 = K, bit 2 = M -> groups {w_group_k, 1}
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 1) | (1 << 2), { w_group_k, 1 }, w_scale_dt);
                // w_scales layout: [M, n_groups] row-major == [1, n_groups, M] with strides {M*n_groups, 1, n_groups}
                const dnnl::memory::dims sc_dims    = { 1, n_groups, m };
                const dnnl::memory::dims sc_strides = { (dnnl_dim_t) m * n_groups, 1, n_groups };
                wei_scales_mem = dnnl::memory(dnnl::memory::desc(sc_dims, w_scale_dt, sc_strides), eng, const_cast<void *>(w_scales));
            }

            auto matmul_pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
            const std::string impl = matmul_pd.impl_info_str();
            if (impl.find("ref") != std::string::npos) {
                static bool logged_ref = false;
                if (!logged_ref) {
                    logged_ref = true;
                    GGML_LOG_WARN("SYCL oneDNN int8 matmul fell back to ref (%s), disabling\n", impl.c_str());
                }
                return false;
            }
            static bool logged_ok = false;
            if (!logged_ok) {
                logged_ok = true;
                GGML_LOG_INFO("SYCL oneDNN int8 matmul active: impl=%s a_dt=%d group_k=%d m=%d n=%d k=%d\n",
                              impl.c_str(), (int) a_dt, w_group_k, m, n, k);
            }

            auto src_mem = dnnl::memory(src_md, eng, const_cast<void *>(a_buf));
            auto wei_mem = dnnl::memory(wei_md, eng, const_cast<void *>(w_s8));
            auto dst_mem = dnnl::memory(matmul_pd.dst_desc(), eng, c_f32);

            const auto scratchpad_md = matmul_pd.scratchpad_desc();
            ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
            void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
            auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

            auto matmul_prim = dnnl::matmul(matmul_pd);
            std::unordered_map<int, dnnl::memory> args;
            args.insert({ DNNL_ARG_SRC, src_mem });
            args.insert({ DNNL_ARG_WEIGHTS, wei_mem });
            args.insert({ DNNL_ARG_DST, dst_mem });
            args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });
            if (w_scales != nullptr && w_group_k > 0) {
                args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_scales_mem });
            }
            matmul_prim.execute(stream, args);
            return true;
        } catch (const dnnl::error & e) {
            static bool logged_err = false;
            if (!logged_err) {
                logged_err = true;
                GGML_LOG_WARN("SYCL oneDNN int8 matmul error (status=%d): %s\n", (int) e.status, e.what());
            }
            return false;
        }
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
