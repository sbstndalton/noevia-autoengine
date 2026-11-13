// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Adapted from ggml-cuda/ssd/generic-compute-adapter.cu and vram-compute-api.h
// (decode engine of the VRAM expert tier). The compute runs on ggml-sycl's fused MoE matrix-vector kernel
// (ggml_sycl_mul_mat_vec_q_id) over the tier's slot arena.
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include "ggml-ssd/gpu/vram-tier-api.h"

namespace ssd_sycl {

// One resident expert: a slot of an arena block (block base pointer and the slot's index in that block).
struct expert_ref { const char * base; int32_t index; };

// Whether the decode engine has a matrix-vector kernel for a ggml_type (Q4_0..Q6_K, MXFP4, NVFP4, IQ1_S..IQ4_XS).
bool engine_supports(int type);
// "mmvq_q8_1_id" (fused MoE kernel) or "mmvq_iq_per_expert" (IQ types: one launch per resident expert and role).
const char * engine_kernel(int type);

// Decode engine of one expert format (up/gate type, down type). One call computes the unweighted down rows of up to
// max_hits experts for an f32 input row, queued on the engine's in-order queue: nothing blocks until the caller
// waits on the returned events. Slots of the same arena block must be adjacent in the experts list.
class decode_engine {
  public:
    // slot_stride: bytes between slots of an arena block; role_bytes: the format's padded up, gate and down bytes.
    // multi_row (autoengine, VBATCH.md step 4): also allocate one input row per hit for launch_rows; max_hits <= 32
    // then (16 otherwise).
    decode_engine(sycl::queue * queue, int latent, int hidden, int max_hits, int weight_type, int down_type,
                  size_t slot_stride, const size_t role_bytes[3], bool multi_row = false);
    ~decode_engine();
    decode_engine(const decode_engine &) = delete;
    decode_engine & operator=(const decode_engine &) = delete;
    // Queues a call. start/end bracket it (end is the copy of the rows into host_rows()).
    void launch(const expert_ref * experts, int count, const void * input, size_t input_bytes,
                const kimi_vram_activation & activation, sycl::event & start, sycl::event & end);
    // autoengine (VBATCH.md step 4): a call of `count` (expert, token) pairs, each its own hit: hit i multiplies expert
    // experts[i] with input row rows[row_of[i]] (f32, `row_stride` floats apart, n_rows of them). The rows are staged
    // per hit on the host and quantized in one call; up and gate read them with a per-hit src1 stride. Needs a
    // multi_row engine; count <= max_hits (32).
    void launch_rows(const expert_ref * experts, const int32_t * row_of, int count, const float * rows,
                     size_t row_stride, int n_rows, const kimi_vram_activation & activation, sycl::event & start,
                     sycl::event & end);
    int max_hits() const { return max_hits_; }
    bool multi_row() const { return host_inputs_ != nullptr; }
    const float * host_rows() const { return host_down_; } // [max_hits][latent], complete once `end` has completed
    size_t device_bytes() const { return device_bytes_; }
    size_t host_bytes() const { return host_bytes_; }
  private:
    bool product(int type, const char * base, size_t role_offset, int first, int n, const int32_t * host_ids,
                 const void * operand, size_t src1_row_stride, float * out, int columns, int rows);
    void free_all() noexcept;
    void check_activation(const kimi_vram_activation & activation) const;
    int stage_ids(const expert_ref * experts, int count); // host ids, runs of one arena block; returns the run count
    // up/gate over the quantized operand (src1 stride in_stride: 0 shared, else per hit), activation, down, copy out
    void compute(int count, const void * q8_in, size_t in_stride, const kimi_vram_activation & activation,
                 sycl::event & end);
    struct run { const char * base; int first, n; };
    run runs_[32];
    int n_runs_ = 0;
    sycl::queue * q_;
    int latent_, hidden_, max_hits_, up_type_, down_type_;
    size_t stride_, role_[3];
    size_t q8_in_bytes_ = 0, q8_hid_row_ = 0, device_bytes_ = 0, host_bytes_ = 0;
    float * d_input_ = nullptr, * d_up_ = nullptr, * d_gate_ = nullptr, * d_hid_ = nullptr, * d_down_ = nullptr;
    void * d_q8_in_ = nullptr, * d_q8_hid_ = nullptr;
    int32_t * d_ids_ = nullptr;
    float * host_input_ = nullptr, * host_down_ = nullptr;
    float * d_inputs_ = nullptr, * host_inputs_ = nullptr; // multi_row: [max_hits][latent]
    void * d_q8_ins_ = nullptr;                             // multi_row: [max_hits][q8_in_bytes_]
    int32_t * host_ids_ = nullptr;
};

} // namespace ssd_sycl
