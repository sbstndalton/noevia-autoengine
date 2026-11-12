// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Adapted from ggml-cuda/ssd/generic-compute-adapter.cu (Apache-2.0): the CUDA
// stream, cudaMalloc/cudaMallocHost, cudaMemcpyAsync and kernels become an in-order sycl::queue, USM allocations,
// queue.memcpy and parallel_for; the per-expert matrix-vector products become one launch of ggml-sycl's
// ggml_sycl_mul_mat_vec_q_id per arena block.
#include "decode-engine.h"
#include "../common.hpp"
#include "../mmvq.hpp"
#include "../quantize.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ssd_sycl {
namespace {

size_t padded_columns(int columns) {
    return (size_t(columns) + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
}
// Bytes of one Q8_1 row of `columns` values, padded as ggml-sycl's quantizer pads (MATRIX_ROW_PADDING).
size_t q8_1_row_bytes(int columns) { return padded_columns(columns) / QK8_1 * sizeof(block_q8_1); }

template <class T> T * device_alloc(sycl::queue * q, size_t count, size_t & accounted) {
    T * p = sycl::malloc_device<T>(count, *q);
    if (!p) { throw std::runtime_error("SYCL expert engine: device allocation failed"); }
    accounted += count * sizeof(T);
    return p;
}
template <class T> T * host_alloc(sycl::queue * q, size_t count, size_t & accounted) {
    T * p = sycl::malloc_host<T>(count, *q);
    if (!p) { throw std::runtime_error("SYCL expert engine: pinned host allocation failed"); }
    accounted += count * sizeof(T);
    return p;
}

} // namespace

bool engine_supports(int type) {
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

decode_engine::decode_engine(sycl::queue * queue, int latent, int hidden, int max_hits, int weight_type,
        int down_type, size_t slot_stride, const size_t role_bytes[3]) :
        q_(queue), latent_(latent), hidden_(hidden), max_hits_(max_hits), up_type_(weight_type), down_type_(down_type),
        stride_(slot_stride) {
    for (int i = 0; i < 3; ++i) { role_[i] = role_bytes[i]; }
    if (!engine_supports(weight_type) || !engine_supports(down_type)) {
        throw std::runtime_error(std::string("unsupported format for the SYCL expert tier: ") +
            ggml_type_name(ggml_type(weight_type)) + "/" + ggml_type_name(ggml_type(down_type)));
    }
    auto whole_blocks = [](int columns, int type) { return columns % ggml_blck_size(ggml_type(type)) == 0; };
    if (latent <= 0 || hidden <= 0 || latent > 16384 || hidden > 16384 || max_hits < 1 || max_hits > 16 ||
            !whole_blocks(latent, weight_type) || !whole_blocks(hidden, down_type) ||
            latent % QK8_1 || hidden % QK8_1 || role_[0] < ggml_row_size(ggml_type(weight_type), latent) * size_t(hidden) ||
            role_[2] < ggml_row_size(ggml_type(down_type), hidden) * size_t(latent) ||
            slot_stride < role_[0] + role_[1] + role_[2]) {
        throw std::runtime_error("unsupported SYCL expert geometry");
    }
    q8_in_bytes_ = q8_1_row_bytes(latent);
    q8_hid_row_ = q8_1_row_bytes(hidden);
    try {
        d_input_ = device_alloc<float>(q_, size_t(latent), device_bytes_);
        d_up_ = device_alloc<float>(q_, size_t(max_hits) * hidden, device_bytes_);
        d_gate_ = device_alloc<float>(q_, size_t(max_hits) * hidden, device_bytes_);
        d_hid_ = device_alloc<float>(q_, size_t(max_hits) * hidden, device_bytes_);
        d_down_ = device_alloc<float>(q_, size_t(max_hits) * latent, device_bytes_);
        d_q8_in_ = device_alloc<char>(q_, q8_in_bytes_, device_bytes_);
        d_q8_hid_ = device_alloc<char>(q_, size_t(max_hits) * q8_hid_row_, device_bytes_);
        d_ids_ = device_alloc<int32_t>(q_, size_t(max_hits), device_bytes_);
        host_input_ = host_alloc<float>(q_, size_t(latent), host_bytes_);
        host_down_ = host_alloc<float>(q_, size_t(max_hits) * latent, host_bytes_);
        host_ids_ = host_alloc<int32_t>(q_, size_t(max_hits), host_bytes_);
    } catch (...) {
        free_all();
        throw;
    }
    std::fprintf(stderr, "[ssd_sycl_engine] format=%s/%s latent=%d hidden=%d input=f32 kernel=mmvq_q8_1_id device_bytes=%zu\n",
        ggml_type_name(ggml_type(up_type_)), ggml_type_name(ggml_type(down_type_)), latent_, hidden_, device_bytes_);
}

decode_engine::~decode_engine() { free_all(); }

void decode_engine::free_all() noexcept {
    try {
        if (q_) { q_->wait(); }
    } catch (...) {}
    for (void * p : { (void *) d_input_, (void *) d_up_, (void *) d_gate_, (void *) d_hid_, (void *) d_down_,
                      d_q8_in_, d_q8_hid_, (void *) d_ids_, (void *) host_input_, (void *) host_down_,
                      (void *) host_ids_ }) {
        if (p) { try { sycl::free(p, *q_); } catch (...) {} }
    }
    d_input_ = d_up_ = d_gate_ = d_hid_ = d_down_ = nullptr;
    d_q8_in_ = d_q8_hid_ = nullptr;
    d_ids_ = host_ids_ = nullptr;
    host_input_ = host_down_ = nullptr;
}

void decode_engine::launch(const expert_ref * experts, int count, const void * input, size_t input_bytes,
        const kimi_vram_activation & activation, sycl::event & start, sycl::event & end) {
    if (!experts || !input || count < 1 || count > max_hits_ || input_bytes != size_t(latent_) * sizeof(float)) {
        throw std::runtime_error("SYCL expert engine input shape");
    }
    if (activation.kind == KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP) {
        if (std::isnan(activation.swiglu_limit) || activation.swiglu_limit <= 1e-6f) {
            throw std::runtime_error("SYCL expert engine invalid SwiGLU clamp");
        }
    } else if (activation.kind == KIMI_VRAM_ACTIVATION_SITU) {
        if (!std::isfinite(activation.situ_beta) || activation.situ_beta <= 0.0f || !std::isfinite(activation.situ_linear_beta)) {
            throw std::runtime_error("SYCL expert engine invalid SiTU parameters");
        }
    } else if (activation.kind != KIMI_VRAM_ACTIVATION_SWIGLU) {
        throw std::runtime_error("SYCL expert engine activation kind");
    }
    for (int i = 0; i < count; ++i) {
        if (!experts[i].base || experts[i].index < 0) { throw std::runtime_error("SYCL expert engine null resident slot"); }
        host_ids_[i] = experts[i].index;
    }
    // Runs of experts in one arena block are one launch each (the kernel addresses base + id * stride).
    struct run { const char * base; int first, n; };
    run runs[16];
    int n_runs = 0;
    for (int i = 0; i < count; ++i) {
        if (n_runs && runs[n_runs - 1].base == experts[i].base) { ++runs[n_runs - 1].n; }
        else { runs[n_runs++] = { experts[i].base, i, 1 }; }
    }
    std::memcpy(host_input_, input, input_bytes);
    start = q_->memcpy(d_input_, host_input_, input_bytes);
    q_->memcpy(d_ids_, host_ids_, size_t(count) * sizeof(int32_t));
    const int latent_padded = int(padded_columns(latent_)), hidden_padded = int(padded_columns(hidden_));
    quantize_row_q8_1_sycl<quantize_q8_1>(d_input_, d_q8_in_, latent_, 1, latent_padded, q_);
    for (int r = 0; r < n_runs; ++r) {
        const run & g = runs[r];
        // up and gate share the quantized input (src1 stride 0); each is `hidden` rows of `latent` columns
        if (!ggml_sycl_mul_mat_vec_q_id(ggml_type(up_type_), g.base, d_q8_in_, d_ids_ + g.first,
                d_up_ + size_t(g.first) * hidden_, latent_, hidden_, g.n, stride_, size_t(hidden_) * sizeof(float), 0, q_) ||
            !ggml_sycl_mul_mat_vec_q_id(ggml_type(up_type_), g.base + role_[0], d_q8_in_, d_ids_ + g.first,
                d_gate_ + size_t(g.first) * hidden_, latent_, hidden_, g.n, stride_, size_t(hidden_) * sizeof(float), 0, q_)) {
            throw std::runtime_error("SYCL expert engine: up/gate kernel unavailable");
        }
    }
    {
        const int total = count * hidden_;
        const int kind = activation.kind;
        const float beta = activation.situ_beta, lin = activation.situ_linear_beta, limit = activation.swiglu_limit;
        const float * up = d_up_, * gate = d_gate_;
        float * out = d_hid_;
        constexpr int wg = 256;
        q_->parallel_for(sycl::nd_range<1>(size_t((total + wg - 1) / wg) * wg, wg), [=](sycl::nd_item<1> it) {
            const int i = int(it.get_global_id(0));
            if (i >= total) { return; }
            const float u0 = up[i], g0 = gate[i];
            float v;
            if (kind == KIMI_VRAM_ACTIVATION_SWIGLU) {
                v = g0 / (1.0f + sycl::exp(-g0)) * u0;
            } else if (kind == KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP) {
                const float g = sycl::fmin(g0, limit);
                const float u = sycl::fmin(sycl::fmax(u0, -limit), limit);
                v = g / (1.0f + sycl::exp(-g)) * u;
            } else {
                const float a = (beta * sycl::tanh(g0 / beta)) / (1.0f + sycl::exp(-g0));
                const float u = lin > 0.0f ? lin * sycl::tanh(u0 / lin) : u0;
                v = a * u;
            }
            out[i] = v;
        });
    }
    quantize_row_q8_1_sycl<quantize_q8_1>(d_hid_, d_q8_hid_, hidden_, count, hidden_padded, q_);
    for (int r = 0; r < n_runs; ++r) {
        const run & g = runs[r];
        if (!ggml_sycl_mul_mat_vec_q_id(ggml_type(down_type_), g.base + role_[0] + role_[1],
                static_cast<const char *>(d_q8_hid_) + size_t(g.first) * q8_hid_row_, d_ids_ + g.first,
                d_down_ + size_t(g.first) * latent_, hidden_, latent_, g.n, stride_,
                size_t(latent_) * sizeof(float), q8_hid_row_, q_)) {
            throw std::runtime_error("SYCL expert engine: down kernel unavailable");
        }
    }
    end = q_->memcpy(host_down_, d_down_, size_t(count) * latent_ * sizeof(float));
}

} // namespace ssd_sycl
