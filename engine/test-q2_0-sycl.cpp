// Standalone SYCL unit test verifying GGML_SYCL_Q2_0_FAST=1 vs GGML_SYCL_Q2_0_FAST=0 (exact <1e-4 parity)
// across odd/even nrows, aligned/tail blocks_per_row, full-SLM & tiled-SLM ncols, and ncols_dst=1..8.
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
        { 64,    17, 1 }, // odd blocks_per_row=1 fallback
        { 128,   19, 1 }, // blocks_per_row=2 fallback
        { 256,   17, 1 }, // 4 blocks (rem4 only), odd nrows
        { 384,   33, 1 }, // 6 blocks (rem4 + tail2), odd nrows
        { 512,   17, 1 }, // exact 8 blocks, odd nrows
        { 768,   33, 1 }, // 12 blocks (main8 + rem4), odd nrows
        { 896,   33, 1 }, // 14 blocks (main8 + rem4 + tail2), odd nrows
        { 5120,  65, 1 }, // Bonsai 5120 full-SLM (80 blk), odd nrows
        { 6144,  34, 1 }, // Bonsai 6144 full-SLM (96 blk)
        { 17408, 33, 1 }, // Bonsai 17408 tiled-SLM N=1 (272 blk, 4.6 KB SLM)
        { 20480, 17, 1 }, // >18432 tiled-SLM N=1
        { 5120,  65, 2 },
        { 5120,  65, 3 },
        { 5120,  65, 4 },
        { 5120,  65, 5 }, // Bonsai MTP n-max=4 exact verify batch!
        { 17408, 33, 5 }, // Bonsai MTP 17408 tiled-SLM
        { 896,   33, 5 }, // 14 blocks (main8 + rem4 + tail2) with N=5
        { 5120,  33, 6 },
        { 5120,  33, 7 },
        { 5120,  33, 8 },
    };

    FILE * f = std::fopen(path, is_dump ? "wb" : "rb");
    if (!f) { std::perror("fopen"); return 2; }

    bool all_ok = true;
    for (auto & s : shapes) {
        auto out = run_shape(sycl_dev, s[0], s[1], s[2]);
        if (is_dump) {
            std::fwrite(out.data(), sizeof(float), out.size(), f);
        } else {
            std::vector<float> ref(out.size());
            if (std::fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) {
                std::fprintf(stderr, "short read\n"); return 2;
            }
            double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                double d = (double) out[i] - (double) ref[i];
                max_abs = std::max(max_abs, std::abs(d));
                sum_sq += d * d;
                ref_sq += (double) ref[i] * (double) ref[i];
            }
            double rel_rmse = std::sqrt(sum_sq / std::max(ref_sq, 1e-12));
            bool ok = (max_abs < 1e-4) && (rel_rmse < 1e-5) && std::isfinite(max_abs);
            std::printf("  shape (%5lld x %4lld) ncols_dst=%lld: max_abs=%.7f rel_rmse=%.7f -> %s\n",
                        (long long)s[0], (long long)s[1], (long long)s[2],
                        max_abs, rel_rmse, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }
    }
    std::fclose(f);
    ggml_backend_free(sycl_dev);
    if (!is_dump) {
        std::printf("OVERALL (FAST=1 vs FAST=0): %s (%zu shapes)\n", all_ok ? "PASS" : "FAIL", sizeof(shapes)/sizeof(shapes[0]));
        return all_ok ? 0 : 1;
    }
    std::printf("DUMPED %zu reference shapes to %s\n", sizeof(shapes)/sizeof(shapes[0]), path);
    return 0;
}
