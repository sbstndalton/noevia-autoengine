// Standalone GPU1-only SYCL unit test + microbenchmark for:
//   1. GGML_SYCL_B50LINK_DIRECT_ADD=1 (FP32, BF16, F16, unaligned tail, 256-slot wrap stress)
//      using two separate SYCL contexts (SYCL_ENABLE_DEFAULT_CONTEXTS=0) on a single GPU (GPU1).
//   2. GGML_SYCL_F32_MMV_FAST=1 vs 0 parity (<1e-4) and latency on Qwen3.5/Bonsai GDN shapes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool test_allreduce_f32(
        ggml_backend_t b0, ggml_backend_t b1,
        void * comm_ctx, ggml_backend_comm_allreduce_tensor_t allreduce_fn,
        int64_t nelem, bool expect_bf16, int iters, double * out_us_per_call) {
    struct ggml_init_params p = { 1024 * 1024, nullptr, true };
    ggml_context * c0 = ggml_init(p);
    ggml_context * c1 = ggml_init(p);
    ggml_tensor * t0 = ggml_new_tensor_1d(c0, GGML_TYPE_F32, nelem);
    ggml_tensor * t1 = ggml_new_tensor_1d(c1, GGML_TYPE_F32, nelem);
    ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
    ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);

    std::mt19937 rng((uint32_t)(nelem * 37 + (expect_bf16 ? 1 : 0)));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h0(nelem), h1(nelem), r0(nelem), r1(nelem);
    for (int64_t i = 0; i < nelem; ++i) { h0[i] = dist(rng); h1[i] = dist(rng); }

    ggml_backend_tensor_set(t0, h0.data(), 0, ggml_nbytes(t0));
    ggml_backend_tensor_set(t1, h1.data(), 0, ggml_nbytes(t1));
    ggml_backend_synchronize(b0);
    ggml_backend_synchronize(b1);

    ggml_tensor * pair[2] = { t0, t1 };
    bool ok = allreduce_fn(comm_ctx, pair);
    ggml_backend_synchronize(b0);
    ggml_backend_synchronize(b1);
    if (!ok) {
        std::fprintf(stderr, "FAIL: allreduce_fn returned false for f32 nelem=%lld\n", (long long) nelem);
        return false;
    }

    ggml_backend_tensor_get(t0, r0.data(), 0, ggml_nbytes(t0));
    ggml_backend_tensor_get(t1, r1.data(), 0, ggml_nbytes(t1));

    float max_err = 0.0f;
    for (int64_t i = 0; i < nelem; ++i) {
        float exp0 = expect_bf16 ? (h0[i] + bf16_to_f32(f32_to_bf16_trunc(h1[i]))) : (h0[i] + h1[i]);
        float exp1 = expect_bf16 ? (h1[i] + bf16_to_f32(f32_to_bf16_trunc(h0[i]))) : (h1[i] + h0[i]);
        max_err = std::max(max_err, std::fabs(r0[i] - exp0));
        max_err = std::max(max_err, std::fabs(r1[i] - exp1));
    }

    if (iters > 0 && out_us_per_call) {
        // Warmup
        for (int k = 0; k < 16; ++k) allreduce_fn(comm_ctx, pair);
        ggml_backend_synchronize(b0);
        ggml_backend_synchronize(b1);
        auto t_start = std::chrono::steady_clock::now();
        for (int k = 0; k < iters; ++k) {
            if (!allreduce_fn(comm_ctx, pair)) { ok = false; break; }
        }
        ggml_backend_synchronize(b0);
        ggml_backend_synchronize(b1);
        auto t_end = std::chrono::steady_clock::now();
        *out_us_per_call = std::chrono::duration<double, std::micro>(t_end - t_start).count() / (double) iters;
    }

    ggml_backend_buffer_free(buf0);
    ggml_backend_buffer_free(buf1);
    ggml_free(c0);
    ggml_free(c1);

    if (!ok || max_err > 0.0f) {
        std::fprintf(stderr, "FAIL: f32 nelem=%lld bf16=%d max_err=%.6e\n", (long long) nelem, (int) expect_bf16, max_err);
        return false;
    }
    return true;
}

static bool test_allreduce_f16(
        ggml_backend_t b0, ggml_backend_t b1,
        void * comm_ctx, ggml_backend_comm_allreduce_tensor_t allreduce_fn,
        int64_t nelem) {
    struct ggml_init_params p = { 1024 * 1024, nullptr, true };
    ggml_context * c0 = ggml_init(p);
    ggml_context * c1 = ggml_init(p);
    ggml_tensor * t0 = ggml_new_tensor_1d(c0, GGML_TYPE_F16, nelem);
    ggml_tensor * t1 = ggml_new_tensor_1d(c1, GGML_TYPE_F16, nelem);
    ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
    ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);

    std::mt19937 rng((uint32_t)(nelem * 73));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<ggml_fp16_t> h0(nelem), h1(nelem), r0(nelem), r1(nelem);
    for (int64_t i = 0; i < nelem; ++i) {
        h0[i] = ggml_fp32_to_fp16(dist(rng));
        h1[i] = ggml_fp32_to_fp16(dist(rng));
    }
    ggml_backend_tensor_set(t0, h0.data(), 0, ggml_nbytes(t0));
    ggml_backend_tensor_set(t1, h1.data(), 0, ggml_nbytes(t1));
    ggml_backend_synchronize(b0);
    ggml_backend_synchronize(b1);

    ggml_tensor * pair[2] = { t0, t1 };
    bool ok = allreduce_fn(comm_ctx, pair);
    ggml_backend_synchronize(b0);
    ggml_backend_synchronize(b1);
    ggml_backend_tensor_get(t0, r0.data(), 0, ggml_nbytes(t0));
    ggml_backend_tensor_get(t1, r1.data(), 0, ggml_nbytes(t1));

    float max_err = 0.0f;
    for (int64_t i = 0; i < nelem; ++i) {
        float exp = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ggml_fp16_to_fp32(h0[i]) + ggml_fp16_to_fp32(h1[i])));
        max_err = std::max(max_err, std::fabs(ggml_fp16_to_fp32(r0[i]) - exp));
        max_err = std::max(max_err, std::fabs(ggml_fp16_to_fp32(r1[i]) - exp));
    }
    ggml_backend_buffer_free(buf0);
    ggml_backend_buffer_free(buf1);
    ggml_free(c0);
    ggml_free(c1);

    if (!ok || max_err > 1e-3f) {
        std::fprintf(stderr, "FAIL: f16 nelem=%lld max_err=%.6e\n", (long long) nelem, max_err);
        return false;
    }
    return true;
}

static bool test_f32_mmv(ggml_backend_t b0, int64_t ncols, int64_t nrows, int64_t ncols_dst, double * out_us) {
    struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, ncols_dst);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    std::mt19937 rng((uint32_t)(ncols * 19 + nrows * 7 + ncols_dst));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hw(ncols * nrows), hx(ncols * ncols_dst), hy(nrows * ncols_dst), ref(nrows * ncols_dst, 0.0f);
    for (auto & v : hw) v = dist(rng);
    for (auto & v : hx) v = dist(rng);
    for (int64_t c = 0; c < ncols_dst; ++c) {
        for (int64_t r = 0; r < nrows; ++r) {
            double acc = 0.0;
            for (int64_t k = 0; k < ncols; ++k) acc += (double) hw[r * ncols + k] * (double) hx[c * ncols + k];
            ref[c * nrows + r] = (float) acc;
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b0);
    ggml_backend_tensor_set(w, hw.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_graph_compute(b0, gf);
    ggml_backend_synchronize(b0);
    ggml_backend_tensor_get(y, hy.data(), 0, ggml_nbytes(y));

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(hy[i] - ref[i]));

    for (int k = 0; k < 20; ++k) ggml_backend_graph_compute(b0, gf);
    ggml_backend_synchronize(b0);
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 200;
    for (int k = 0; k < ITERS; ++k) ggml_backend_graph_compute(b0, gf);
    ggml_backend_synchronize(b0);
    auto t1 = std::chrono::steady_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) ITERS;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (max_err > 1e-4f) {
        std::fprintf(stderr, "FAIL: f32 mmv %lldx%lld N=%lld max_err=%.6e\n",
                     (long long) ncols, (long long) nrows, (long long) ncols_dst, max_err);
        return false;
    }
    return true;
}

int main() {
    ggml_backend_reg_t reg = ggml_backend_sycl_reg();
    if (!reg || ggml_backend_reg_dev_count(reg) < 1) {
        std::fprintf(stderr, "No SYCL device available\n");
        return 1;
    }
    // Create TWO separate SYCL backend instances on device 0 (GPU1 inside GPU1-only container)
    // With SYCL_ENABLE_DEFAULT_CONTEXTS=0, each gets its own Level Zero context!
    ggml_backend_t b0 = ggml_backend_sycl_init(0);
    ggml_backend_t b1 = ggml_backend_sycl_init(0);
    if (!b0 || !b1) {
        std::fprintf(stderr, "Failed to init two SYCL backends\n");
        return 1;
    }

    auto comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    auto comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    auto comm_allreduce = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    if (!comm_init || !comm_free || !comm_allreduce) {
        std::fprintf(stderr, "Missing comm procs\n");
        return 1;
    }

    ggml_backend_t backends[2] = { b0, b1 };
    void * comm_ctx = comm_init(backends, 2);
    if (!comm_ctx) {
        std::fprintf(stderr, "comm_init returned null\n");
        return 1;
    }

    const int bf16_min = std::getenv("GGML_SYCL_ALLREDUCE_BF16_MIN") ? std::atoi(std::getenv("GGML_SYCL_ALLREDUCE_BF16_MIN")) : 32768;
    const int direct = std::getenv("GGML_SYCL_B50LINK_DIRECT_ADD") ? std::atoi(std::getenv("GGML_SYCL_B50LINK_DIRECT_ADD")) : 0;
    const int f32_fast = std::getenv("GGML_SYCL_F32_MMV_FAST") ? std::atoi(std::getenv("GGML_SYCL_F32_MMV_FAST")) : 0;
    std::printf("=== test-allreduce-sycl (DIRECT_ADD=%d, BF16_MIN=%d, F32_MMV_FAST=%d) ===\n", direct, bf16_min, f32_fast);

    int passed = 0, total = 0;
    const int64_t shapes[] = { 128, 5120, 5123, 25600, 32768 };
    for (int64_t n : shapes) {
        ++total;
        double us = 0.0;
        const bool expect_bf16 = (n >= bf16_min);
        const int iters = (n == 5120 || n == 25600) ? 256 : 0;
        if (test_allreduce_f32(b0, b1, comm_ctx, comm_allreduce, n, expect_bf16, iters, &us)) {
            ++passed;
            if (iters > 0) {
                std::printf("PASS allreduce f32 nelem=%lld (bf16=%d): %.2f us/call (256-slot wrap OK)\n",
                            (long long) n, (int) expect_bf16, us);
            } else {
                std::printf("PASS allreduce f32 nelem=%lld (bf16=%d)\n", (long long) n, (int) expect_bf16);
            }
        }
    }
    for (int64_t n : { (int64_t) 5120, (int64_t) 25600 }) {
        ++total;
        if (test_allreduce_f16(b0, b1, comm_ctx, comm_allreduce, n)) {
            ++passed;
            std::printf("PASS allreduce f16 nelem=%lld\n", (long long) n);
        }
    }

    const int64_t mmv_cases[][3] = {
        { 5120, 48, 1 }, { 5120, 48, 5 },
        { 5120, 24, 1 }, { 5120, 24, 5 },
        { 4096, 32, 1 }, { 4096, 32, 5 },
    };
    for (auto & c : mmv_cases) {
        ++total;
        double us = 0.0;
        if (test_f32_mmv(b0, c[0], c[1], c[2], &us)) {
            ++passed;
            std::printf("PASS f32_mmv %lldx%lld N=%lld: %.2f us/call\n",
                        (long long) c[0], (long long) c[1], (long long) c[2], us);
        }
    }

    comm_free(comm_ctx);
    ggml_backend_free(b0);
    ggml_backend_free(b1);

    std::printf("RESULT: %d/%d PASS\n", passed, total);
    return (passed == total) ? 0 : 1;
}
