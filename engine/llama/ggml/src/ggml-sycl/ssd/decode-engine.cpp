// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Adapted from ggml-cuda/ssd/generic-compute-adapter.cu (Apache-2.0): the CUDA
// stream, cudaMalloc/cudaMallocHost, cudaMemcpyAsync and kernels become an in-order sycl::queue, USM allocations,
// queue.memcpy and parallel_for; the per-expert matrix-vector products become one launch of ggml-sycl's
// ggml_sycl_mul_mat_vec_q_id per arena block.
#include "decode-engine.h"
#include "../common.hpp"
#include "../mmvq.hpp"
#include "../quantize.hpp"
#include "ggml-ssd/host/pinned-account.h"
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
    ssd::host::pinned_add(count * sizeof(T)); // the host budget (ledger.h) counts it
    return p;
}

} // namespace

// IQ types have no fused MoE kernel in ggml-sycl: their products run per resident expert on the tensor path's kernels.
static bool is_iq(int type) {
    switch (type) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
const char * engine_kernel(int type) {
    return is_iq(type) ? "mmvq_iq_per_expert" : "mmvq_q8_1_id";
}

bool engine_supports(int type) {
    switch (type) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4:
        // AE: Q2_0 (GSQ-RCO Flash-Next down experts, 30 of 48 layers) is in combo's mmvq id path
        // (ggml_sycl_mul_mat_vec_q_id_supports_type); without it the tier refused those layers.
        case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

decode_engine::decode_engine(sycl::queue * queue, int latent, int hidden, int max_hits, int weight_type,
        int down_type, size_t slot_stride, const size_t role_bytes[3], bool multi_row) :
        q_(queue), latent_(latent), hidden_(hidden), max_hits_(max_hits), up_type_(weight_type), down_type_(down_type),
        stride_(slot_stride) {
    for (int i = 0; i < 3; ++i) { role_[i] = role_bytes[i]; }
    if (!engine_supports(weight_type) || !engine_supports(down_type)) {
        throw std::runtime_error(std::string("unsupported format for the SYCL expert tier: ") +
            ggml_type_name(ggml_type(weight_type)) + "/" + ggml_type_name(ggml_type(down_type)));
    }
    auto whole_blocks = [](int columns, int type) { return columns % ggml_blck_size(ggml_type(type)) == 0; };
    if (latent <= 0 || hidden <= 0 || latent > 16384 || hidden > 16384 || max_hits < 1 || max_hits > (multi_row ? 32 : 16) ||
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
        if (multi_row) {
            d_inputs_ = device_alloc<float>(q_, size_t(max_hits) * latent, device_bytes_);
            d_q8_ins_ = device_alloc<char>(q_, size_t(max_hits) * q8_in_bytes_, device_bytes_);
            host_inputs_ = host_alloc<float>(q_, size_t(max_hits) * latent, host_bytes_);
        }
    } catch (...) {
        free_all();
        throw;
    }
    std::fprintf(stderr, "[ssd_sycl_engine] format=%s/%s latent=%d hidden=%d input=f32 up_gate_kernel=%s down_kernel=%s device_bytes=%zu\n",
        ggml_type_name(ggml_type(up_type_)), ggml_type_name(ggml_type(down_type_)), latent_, hidden_, engine_kernel(up_type_),
        engine_kernel(down_type_), device_bytes_);
}

decode_engine::~decode_engine() { free_all(); }

void decode_engine::free_all() noexcept {
    try {
        if (q_) { q_->wait(); }
    } catch (...) {}
    for (void * p : { (void *) d_input_, (void *) d_up_, (void *) d_gate_, (void *) d_hid_, (void *) d_down_,
                      d_q8_in_, d_q8_hid_, (void *) d_ids_, (void *) host_input_, (void *) host_down_,
                      (void *) host_ids_, (void *) d_inputs_, d_q8_ins_, (void *) host_inputs_ }) {
        if (p) { try { sycl::free(p, *q_); } catch (...) {} }
    }
    ssd::host::pinned_sub(host_bytes_);
    host_bytes_ = 0;
    d_input_ = d_up_ = d_gate_ = d_hid_ = d_down_ = nullptr;
    d_q8_in_ = d_q8_hid_ = nullptr;
    d_ids_ = host_ids_ = nullptr;
    host_input_ = host_down_ = nullptr;
    d_inputs_ = host_inputs_ = nullptr;
    d_q8_ins_ = nullptr;
}

// One role of a run of experts of one arena block: out rows [first, first + n) of `out` (rows floats each), each the
// product of the expert's weights (columns -> rows) with its operand (src1_row_stride bytes apart; 0: shared). Fused MoE
// kernel where there is one; the IQ types go expert by expert (the expert's slot index is known on the host).
bool decode_engine::product(int type, const char * base, size_t role_offset, int first, int n, const int32_t * host_ids,
        const void * operand, size_t src1_row_stride, float * out, int columns, int rows) {
    if (!is_iq(type)) {
        return ggml_sycl_mul_mat_vec_q_id(ggml_type(type), base + role_offset,
            static_cast<const char *>(operand) + size_t(first) * src1_row_stride, d_ids_ + first,
            out + size_t(first) * rows, columns, rows, n, stride_, size_t(rows) * sizeof(float), src1_row_stride, q_);
    }
    for (int k = 0; k < n; ++k) {
        const char * x = base + size_t(host_ids[first + k]) * stride_ + role_offset;
        const char * y = static_cast<const char *>(operand) + size_t(first + k) * src1_row_stride;
        if (!ggml_sycl_mul_mat_vec_q_one_iq(ggml_type(type), x, y, out + size_t(first + k) * rows, columns, rows, q_)) { return false; }
    }
    return true;
}

void decode_engine::check_activation(const kimi_vram_activation & activation) const {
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
}

int decode_engine::stage_ids(const expert_ref * experts, int count) {
    for (int i = 0; i < count; ++i) {
        if (!experts[i].base || experts[i].index < 0) { throw std::runtime_error("SYCL expert engine null resident slot"); }
        host_ids_[i] = experts[i].index;
    }
    // Runs of experts in one arena block are one launch each (the kernel addresses base + id * stride).
    n_runs_ = 0;
    for (int i = 0; i < count; ++i) {
        if (n_runs_ && runs_[n_runs_ - 1].base == experts[i].base) { ++runs_[n_runs_ - 1].n; }
        else { runs_[n_runs_++] = { experts[i].base, i, 1 }; }
    }
    return n_runs_;
}

void decode_engine::launch(const expert_ref * experts, int count, const void * input, size_t input_bytes,
        const kimi_vram_activation & activation, sycl::event & start, sycl::event & end) {
    if (!experts || !input || count < 1 || count > std::min(max_hits_, 16) || input_bytes != size_t(latent_) * sizeof(float)) {
        throw std::runtime_error("SYCL expert engine input shape");
    }
    check_activation(activation);
    stage_ids(experts, count);
    std::memcpy(host_input_, input, input_bytes);
    start = q_->memcpy(d_input_, host_input_, input_bytes);
    q_->memcpy(d_ids_, host_ids_, size_t(count) * sizeof(int32_t));
    const int latent_padded = int(padded_columns(latent_));
    quantize_row_q8_1_sycl<quantize_q8_1>(d_input_, d_q8_in_, latent_, 1, latent_padded, q_);
    // up and gate share the quantized input (src1 stride 0)
    compute(count, d_q8_in_, 0, activation, end);
}

void decode_engine::launch_rows(const expert_ref * experts, const int32_t * row_of, int count, const float * rows,
        size_t row_stride, int n_rows, const kimi_vram_activation & activation, sycl::event & start, sycl::event & end) {
    if (!host_inputs_ || !experts || !row_of || !rows || count < 1 || count > max_hits_ || n_rows < 1 ||
            row_stride < size_t(latent_)) {
        throw std::runtime_error("SYCL expert engine multi-row input shape");
    }
    check_activation(activation);
    for (int i = 0; i < count; ++i) {
        if (row_of[i] < 0 || row_of[i] >= n_rows) { throw std::runtime_error("SYCL expert engine hit row out of range"); }
    }
    stage_ids(experts, count);
    // each hit's token row in place on the host: hit i's operand is row i of the quantized block
    for (int i = 0; i < count; ++i) {
        std::memcpy(host_inputs_ + size_t(i) * latent_, rows + size_t(row_of[i]) * row_stride, size_t(latent_) * sizeof(float));
    }
    start = q_->memcpy(d_inputs_, host_inputs_, size_t(count) * latent_ * sizeof(float));
    q_->memcpy(d_ids_, host_ids_, size_t(count) * sizeof(int32_t));
    const int latent_padded = int(padded_columns(latent_));
    quantize_row_q8_1_sycl<quantize_q8_1>(d_inputs_, d_q8_ins_, latent_, count, latent_padded, q_);
    compute(count, d_q8_ins_, q8_in_bytes_, activation, end);
}

void decode_engine::compute(int count, const void * q8_in, size_t in_stride, const kimi_vram_activation & activation,
        sycl::event & end) {
    const int hidden_padded = int(padded_columns(hidden_));
    for (int r = 0; r < n_runs_; ++r) {
        const run & g = runs_[r];
        // up and gate: each `hidden` rows of `latent` columns
        if (!product(up_type_, g.base, 0, g.first, g.n, host_ids_, q8_in, in_stride, d_up_, latent_, hidden_) ||
            !product(up_type_, g.base, role_[0], g.first, g.n, host_ids_, q8_in, in_stride, d_gate_, latent_, hidden_)) {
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
    for (int r = 0; r < n_runs_; ++r) {
        const run & g = runs_[r];
        if (!product(down_type_, g.base, role_[0] + role_[1], g.first, g.n, host_ids_, d_q8_hid_, q8_hid_row_, d_down_,
                hidden_, latent_)) {
            throw std::runtime_error("SYCL expert engine: down kernel unavailable");
        }
    }
    end = q_->memcpy(host_down_, d_down_, size_t(count) * latent_ * sizeof(float));
}

} // namespace ssd_sycl
