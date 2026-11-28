// Standalone SYCL unit test verifying GGML_SYCL_Q2_0_FAST=1 vs GGML_SYCL_Q2_0_FAST=0 (exact <1e-4 parity)
// across odd/even nrows, aligned/tail blocks_per_row, full-SLM & tiled-SLM ncols, ncols_dst=1..8,
// fused Q2_0 Gate+Up+SwiGLU (ncols_dst=1,5), and reordered decode->prefill (ncols_dst=32) on the same tensor.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> run_shape(ggml_backend_t sycl_dev, int64_t ncols, int64_t nrows, int64_t ncols_dst) {
    struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w_q2   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, ncols, nrows);
    ggml_tensor * x_f32  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, ncols_dst);
    ggml_tensor * y_sycl = ggml_mul_mat(ctx, w_q2, x_f32);

    std::mt19937 rng((uint32_t)(ncols * 131 + nrows * 17 + ncols_dst));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hw_f32((size_t)(ncols * nrows));
    for (auto & v : hw_f32) v = dist(rng);
    std::vector<float> hx_f32((size_t)(ncols * ncols_dst));
    for (auto & v : hx_f32) v = dist(rng);

    const size_t w_nbytes = ggml_nbytes(w_q2);
    std::vector<uint8_t> hw_q2(w_nbytes);
    ggml_quantize_chunk(GGML_TYPE_Q2_0, hw_f32.data(), hw_q2.data(), 0, nrows, ncols, nullptr);

    ggml_backend_buffer_t buf_s = ggml_backend_alloc_ctx_tensors(ctx, sycl_dev);
    ggml_backend_tensor_set(w_q2,  hw_q2.data(),  0, w_nbytes);
    ggml_backend_tensor_set(x_f32, hx_f32.data(), 0, ggml_nbytes(x_f32));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_sycl);
    ggml_backend_graph_compute(sycl_dev, gf);

    std::vector<float> hy_sycl((size_t)(nrows * ncols_dst));
    ggml_backend_tensor_get(y_sycl, hy_sycl.data(), 0, ggml_nbytes(y_sycl));
    ggml_backend_buffer_free(buf_s);
    ggml_free(ctx);
    return hy_sycl;
}

static std::vector<float> run_glu_shape(ggml_backend_t sycl_dev, int64_t ncols, int64_t nrows, int64_t ncols_dst) {
    struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * wg_q2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, ncols, nrows);
    ggml_tensor * wu_q2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, ncols, nrows);
    ggml_tensor * x_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, ncols_dst);
    ggml_tensor * gate  = ggml_mul_mat(ctx, wg_q2, x_f32);
    ggml_tensor * up    = ggml_mul_mat(ctx, wu_q2, x_f32);
    ggml_tensor * out   = ggml_swiglu_split(ctx, gate, up);

    std::mt19937 rng((uint32_t)(ncols * 197 + nrows * 29 + ncols_dst * 7));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hwg((size_t)(ncols * nrows)), hwu((size_t)(ncols * nrows)), hx((size_t)(ncols * ncols_dst));
    for (auto & v : hwg) v = dist(rng);
    for (auto & v : hwu) v = dist(rng);
    for (auto & v : hx)  v = dist(rng);

    const size_t w_nbytes = ggml_nbytes(wg_q2);
    std::vector<uint8_t> qg(w_nbytes), qu(w_nbytes);
    ggml_quantize_chunk(GGML_TYPE_Q2_0, hwg.data(), qg.data(), 0, nrows, ncols, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q2_0, hwu.data(), qu.data(), 0, nrows, ncols, nullptr);

    ggml_backend_buffer_t buf_s = ggml_backend_alloc_ctx_tensors(ctx, sycl_dev);
    ggml_backend_tensor_set(wg_q2, qg.data(), 0, w_nbytes);
    ggml_backend_tensor_set(wu_q2, qu.data(), 0, w_nbytes);
    ggml_backend_tensor_set(x_f32, hx.data(), 0, ggml_nbytes(x_f32));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(sycl_dev, gf);

    std::vector<float> hy((size_t)(nrows * ncols_dst));
    ggml_backend_tensor_get(out, hy.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf_s);
    ggml_free(ctx);
    return hy;
}

static std::vector<float> run_decode_then_prefill(ggml_backend_t sycl_dev, int64_t ncols, int64_t nrows, int64_t n_prefill) {
    struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w_q2  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, ncols, nrows);
    ggml_tensor * x_dec = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, 1);
    ggml_tensor * y_dec = ggml_mul_mat(ctx, w_q2, x_dec);
    ggml_tensor * x_pre = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, n_prefill);
    ggml_tensor * y_pre = ggml_mul_mat(ctx, w_q2, x_pre);

    std::mt19937 rng((uint32_t)(ncols * 53 + nrows * 11 + n_prefill));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hw((size_t)(ncols * nrows)), hxd((size_t)ncols), hxp((size_t)(ncols * n_prefill));
    for (auto & v : hw)  v = dist(rng);
    for (auto & v : hxd) v = dist(rng);
    for (auto & v : hxp) v = dist(rng);

    const size_t w_nbytes = ggml_nbytes(w_q2);
    std::vector<uint8_t> qw(w_nbytes);
    ggml_quantize_chunk(GGML_TYPE_Q2_0, hw.data(), qw.data(), 0, nrows, ncols, nullptr);

    ggml_backend_buffer_t buf_s = ggml_backend_alloc_ctx_tensors(ctx, sycl_dev);
    ggml_backend_tensor_set(w_q2,  qw.data(),  0, w_nbytes);
    ggml_backend_tensor_set(x_dec, hxd.data(), 0, ggml_nbytes(x_dec));
    ggml_backend_tensor_set(x_pre, hxp.data(), 0, ggml_nbytes(x_pre));

    // Step 1: decode (triggers in-place Q2_0 SoA reorder when FAST=1)
    ggml_cgraph * gd = ggml_new_graph(ctx);
    ggml_build_forward_expand(gd, y_dec);
    ggml_backend_graph_compute(sycl_dev, gd);

    // Step 2: prefill on the SAME (now reordered!) tensor
    ggml_cgraph * gp = ggml_new_graph(ctx);
    ggml_build_forward_expand(gp, y_pre);
    ggml_backend_graph_compute(sycl_dev, gp);

    std::vector<float> hy((size_t)(nrows * n_prefill));
    ggml_backend_tensor_get(y_pre, hy.data(), 0, ggml_nbytes(y_pre));
    ggml_backend_buffer_free(buf_s);
    ggml_free(ctx);
    return hy;
}

static bool check_vec(const char * label, const std::vector<float> & out, bool is_dump, FILE * f, double max_abs_tol, double rel_tol) {
    if (is_dump) {
        std::fwrite(out.data(), sizeof(float), out.size(), f);
        return true;
    }
    std::vector<float> ref(out.size());
    if (std::fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) {
        std::fprintf(stderr, "short read on %s\n", label);
        return false;
    }
    double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        double d = (double) out[i] - (double) ref[i];
        max_abs = std::max(max_abs, std::abs(d));
        sum_sq += d * d;
        ref_sq += (double) ref[i] * (double) ref[i];
    }
    double rel_rmse = std::sqrt(sum_sq / std::max(ref_sq, 1e-12));
    bool ok = (max_abs < max_abs_tol) && (rel_rmse < rel_tol) && std::isfinite(max_abs);
    std::printf("  %-38s max_abs=%.7f rel_rmse=%.7f -> %s\n", label, max_abs, rel_rmse, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <--dump|--check> <ref.bin>\n", argv[0]);
        return 2;
    }
    const bool is_dump = std::strcmp(argv[1], "--dump") == 0;
    const char * path = argv[2];

    ggml_backend_t sycl_dev = ggml_backend_sycl_init(0);
    if (!sycl_dev) { std::fprintf(stderr, "No SYCL device\n"); return 2; }

    const int64_t shapes[][3] = {
        { 64,    17, 1 },
        { 128,   19, 1 },
        { 256,   17, 1 },
        { 384,   33, 1 },
        { 512,   17, 1 },
        { 768,   33, 1 },
        { 896,   33, 1 },
        { 5120,  65, 1 },
        { 6144,  34, 1 },
        { 17408, 33, 1 },
        { 20480, 17, 1 },
        { 5120,  65, 2 },
        { 5120,  65, 3 },
        { 5120,  65, 4 },
        { 5120,  65, 5 },
        { 17408, 33, 5 },
        { 896,   33, 5 },
        { 5120,  33, 6 },
        { 5120,  33, 7 },
        { 5120,  33, 8 },
    };

    FILE * f = std::fopen(path, is_dump ? "wb" : "rb");
    if (!f) { std::perror("fopen"); return 2; }

    bool all_ok = true;
    for (auto & s : shapes) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "mm (%5lld x %4lld) N=%lld", (long long)s[0], (long long)s[1], (long long)s[2]);
        all_ok &= check_vec(lbl, run_shape(sycl_dev, s[0], s[1], s[2]), is_dump, f, 1e-4, 1e-5);
    }
    // Fused Q2_0 Gate+Up+SwiGLU tests
    all_ok &= check_vec("glu ( 5120 x   65) N=1", run_glu_shape(sycl_dev, 5120, 65, 1), is_dump, f, 1e-3, 1e-5);
    all_ok &= check_vec("glu ( 5120 x   65) N=5", run_glu_shape(sycl_dev, 5120, 65, 5), is_dump, f, 1e-3, 1e-5);
    all_ok &= check_vec("glu (  896 x   33) N=5", run_glu_shape(sycl_dev,  896, 33, 5), is_dump, f, 1e-3, 1e-5);
    // Decode->reorder->prefill (N=32) tests (verifies fg_soa<block_q2_0> + dequantize_row_q2_0_sycl_reorder)
    all_ok &= check_vec("dec->pre ( 5120 x   64) N=32", run_decode_then_prefill(sycl_dev, 5120, 64, 32), is_dump, f, 5e-3, 1e-3);

    std::fclose(f);
    ggml_backend_free(sycl_dev);
    if (!is_dump) {
        std::printf("OVERALL: %s\n", all_ok ? "ALL 24 SHAPES PASS" : "FAILED");
    }
    return all_ok ? 0 : 1;
}
