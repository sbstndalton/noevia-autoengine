#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<float> make_data(size_t n, int seed, float scale) {
    std::vector<float> out(n);
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)seed * 0xbf58476d1ce4e5b9ULL;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        float u = (float)((s * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
        out[i] = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

static std::vector<float> run_fa(int kv_rows, int q_rows, int n_threads, bool use_ref, double & elapsed_ms, bool realistic_spikes) {
    constexpr int D = 256, H = 24, HKV = 4;
    auto * cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    ggml_backend_cpu_set_use_ref(cpu, use_ref);

    auto * ctx_d = ggml_init({4 << 20, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx_d, GGML_TYPE_F32, D, q_rows, H);
    auto * k = ggml_new_tensor_2d(ctx_d, GGML_TYPE_Q8_0, D * HKV, kv_rows);
    auto * v = ggml_new_tensor_2d(ctx_d, GGML_TYPE_Q8_0, D * HKV, kv_rows);
    auto * mask = ggml_new_tensor_2d(ctx_d, GGML_TYPE_F16, kv_rows, q_rows);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx_d, cpu);

    auto qd = make_data((size_t)D * q_rows * H, 11, 1.5f);
    auto kd = make_data((size_t)D * HKV * kv_rows, 22, 1.5f);
    auto vd = make_data((size_t)D * HKV * kv_rows, 33, 1.0f);
    if (realistic_spikes) {
        // Put realistic attention sinks at pos 0..3 and a needle around pos kv_rows/2 so softmax peaks realistically.
        for (int h = 0; h < HKV; ++h) {
            for (int pos : {0, 1, 2, kv_rows / 2, kv_rows - 1}) {
                for (int d = 0; d < D; ++d) {
                    kd[(size_t)pos * D * HKV + h * D + d] = qd[(size_t)(h * 6) * q_rows * D + d] * 2.5f;
                }
            }
        }
    }
    ggml_backend_tensor_set(q, qd.data(), 0, qd.size() * sizeof(float));
    std::vector<unsigned char> kb(ggml_nbytes(k)), vb(ggml_nbytes(v));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, kd.data(), kb.data(), 0, kv_rows, D * HKV, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, vd.data(), vb.data(), 0, kv_rows, D * HKV, nullptr);
    ggml_backend_tensor_set(k, kb.data(), 0, kb.size());
    ggml_backend_tensor_set(v, vb.data(), 0, vb.size());

    std::vector<ggml_fp16_t> md((size_t)kv_rows * q_rows);
    for (int t = 0; t < q_rows; ++t) {
        int valid = kv_rows - (q_rows - 1 - t);
        for (int j = 0; j < kv_rows; ++j) {
            md[(size_t)t * kv_rows + j] = ggml_fp32_to_fp16(j < valid ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, md.data(), 0, md.size() * sizeof(ggml_fp16_t));

    auto * ctx_g = ggml_init({4 << 20, nullptr, true});
    auto * kh = ggml_view_3d(ctx_g, k, D, kv_rows, HKV, k->nb[1], ggml_row_size(k->type, D), 0);
    auto * vh = ggml_view_3d(ctx_g, v, D, kv_rows, HKV, v->nb[1], ggml_row_size(v->type, D), 0);
    auto * out = ggml_flash_attn_ext(ctx_g, q, kh, vh, mask, 0.0625f, 0.0f, 0.0f);
    auto * gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backends[] = {cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 1, 256, false, false);
    ggml_backend_sched_alloc_graph(sched, gf);

    // Warmup 1
    ggml_backend_sched_graph_compute(sched, gf);
    auto t0 = std::chrono::steady_clock::now();
    const int reps = (q_rows <= 3 && kv_rows <= 65536) ? 3 : 2;
    for (int r = 0; r < reps; ++r) {
        ggml_backend_sched_graph_compute(sched, gf);
    }
    auto t1 = std::chrono::steady_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

    std::vector<float> res((size_t)D * H * q_rows);
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_d);
    ggml_backend_free(cpu);
    return res;
}

int main(int argc, char ** argv) {
    int kv = argc > 1 ? atoi(argv[1]) : 49152;
    int qr = argc > 2 ? atoi(argv[2]) : 3;
    int nt = argc > 3 ? atoi(argv[3]) : 16;
    bool check_ref = argc > 4 ? atoi(argv[4]) != 0 : false;
    bool spikes = argc > 5 ? atoi(argv[5]) != 0 : true;
    double ms = 0;
    auto out = run_fa(kv, qr, nt, false, ms, spikes);
    double max_err = -1.0;
    if (check_ref) {
        double ref_ms = 0;
        auto ref = run_fa(kv, qr, nt, true, ref_ms, spikes);
        max_err = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (!std::isfinite(out[i])) { std::fprintf(stderr, "NaN/Inf!\n"); return 2; }
            max_err = std::max(max_err, (double)std::abs(out[i] - ref[i]));
        }
        std::printf("kv=%d q=%d thr=%d ms=%.2f ref_ms=%.2f max_err=%.3e\n", kv, qr, nt, ms, ref_ms, max_err);
    } else {
        std::printf("kv=%d q=%d thr=%d ms=%.2f\n", kv, qr, nt, ms);
    }
    return 0;
}
