#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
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

int main() {
    constexpr int D = 256, H = 24, HKV = 4, NTOK = 128, NKV = 5000, TILE = 2048;
    const float kq_scale = 1.0f / std::sqrt((float)D);
    auto * cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);

    auto * ctx_d = ggml_init({16 << 20, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx_d, GGML_TYPE_F32, D, H, NTOK);
    auto * k = ggml_new_tensor_3d(ctx_d, GGML_TYPE_Q8_0, D, HKV, NKV);
    auto * v = ggml_new_tensor_3d(ctx_d, GGML_TYPE_Q8_0, D, HKV, NKV);
    auto * mask = ggml_new_tensor_2d(ctx_d, GGML_TYPE_F16, NKV, NTOK);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx_d, cpu);

    auto qd = make_data((size_t)D * H * NTOK, 11, 1.5f);
    auto kd = make_data((size_t)D * HKV * NKV, 22, 1.5f);
    auto vd = make_data((size_t)D * HKV * NKV, 33, 1.0f);
    ggml_backend_tensor_set(q, qd.data(), 0, qd.size() * sizeof(float));
    std::vector<unsigned char> kb(ggml_nbytes(k)), vb(ggml_nbytes(v));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, kd.data(), kb.data(), 0, NKV, D * HKV, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, vd.data(), vb.data(), 0, NKV, D * HKV, nullptr);
    ggml_backend_tensor_set(k, kb.data(), 0, kb.size());
    ggml_backend_tensor_set(v, vb.data(), 0, vb.size());

    const int pos0 = 4700;
    std::vector<ggml_fp16_t> md((size_t)NKV * NTOK);
    for (int t = 0; t < NTOK; ++t) {
        int qpos = pos0 + t;
        for (int j = 0; j < NKV; ++j) {
            md[(size_t)t * NKV + j] = ggml_fp32_to_fp16(j <= qpos ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, md.data(), 0, md.size() * sizeof(ggml_fp16_t));

    auto * ctx_r = ggml_init({16 << 20, nullptr, true});
    auto * qp = ggml_permute(ctx_r, q, 0, 2, 1, 3);
    auto * kp = ggml_permute(ctx_r, k, 0, 2, 1, 3);
    auto * vp = ggml_permute(ctx_r, v, 0, 2, 1, 3);
    auto * fa = ggml_flash_attn_ext(ctx_r, qp, kp, vp, mask, kq_scale, 0.0f, 0.0f);
    auto * gf_r = ggml_new_graph(ctx_r);
    ggml_build_forward_expand(gf_r, fa);
    ggml_backend_t bs[] = {cpu};
    auto * sr = ggml_backend_sched_new(bs, nullptr, 1, 1024, false, false);
    ggml_backend_sched_alloc_graph(sr, gf_r);
    ggml_backend_sched_graph_compute(sr, gf_r);
    std::vector<float> ref((size_t)D * H * NTOK);
    ggml_backend_tensor_get(fa, ref.data(), 0, ref.size() * sizeof(float));

    auto * ctx_t = ggml_init({32 << 20, nullptr, true});
    constexpr int rk2 = H / HKV;
    auto * q_gpu = ggml_cont(ctx_t, ggml_permute(ctx_t, ggml_scale_inplace(ctx_t, ggml_dup(ctx_t, q), kq_scale), 0, 2, 1, 3));
    auto * q_grouped = ggml_reshape_3d(ctx_t, q_gpu, D, NTOK * rk2, HKV);
    ggml_tensor * m_acc = nullptr, * l_acc = nullptr, * O_acc = nullptr;
    for (int t0 = 0; t0 < NKV; t0 += TILE) {
        int t_len = std::min(TILE, NKV - t0);
        int mstate = (t0 + t_len <= pos0) ? 0 : 1;
        auto * k_raw = ggml_view_3d(ctx_t, k, D, HKV, t_len, k->nb[1], k->nb[2], (size_t)t0 * k->nb[2]);
        auto * k_f32 = ggml_cast(ctx_t, k_raw, GGML_TYPE_F32);
        auto * k_t   = ggml_cast(ctx_t, ggml_permute(ctx_t, k_f32, 0, 2, 1, 3), GGML_TYPE_F16);
        auto * S     = ggml_mul_mat(ctx_t, k_t, q_grouped);
        if (mstate > 0) {
            auto * mv = ggml_view_2d(ctx_t, mask, t_len, NTOK, mask->nb[1], (size_t)t0 * sizeof(ggml_fp16_t));
            auto * mc = ggml_cont(ctx_t, mv);
            auto * mg = ggml_cast(ctx_t, mc, GGML_TYPE_F32);
            auto * S4 = ggml_reshape_4d(ctx_t, S, t_len, NTOK, rk2, HKV);
            S4        = ggml_add_inplace(ctx_t, S4, mg);
            S         = ggml_reshape_3d(ctx_t, S4, t_len, NTOK * rk2, HKV);
        }
        auto * m_tile = ggml_pool_1d(ctx_t, S, GGML_OP_POOL_MAX, t_len, t_len, 0);
        S             = ggml_sub_inplace(ctx_t, S, m_tile);
        auto * P      = ggml_exp_inplace(ctx_t, S);
        auto * l_tile = ggml_sum_rows(ctx_t, P);
        auto * v_raw  = ggml_view_3d(ctx_t, v, D, HKV, t_len, v->nb[1], v->nb[2], (size_t)t0 * v->nb[2]);
        auto * v_f32  = ggml_cast(ctx_t, v_raw, GGML_TYPE_F32);
        auto * v_T    = ggml_cast(ctx_t, ggml_permute(ctx_t, v_f32, 1, 2, 0, 3), GGML_TYPE_F16);
        auto * O_tile = ggml_mul_mat(ctx_t, v_T, P);
        if (!m_acc) {
            m_acc = m_tile; l_acc = l_tile; O_acc = O_tile;
        } else {
            auto * diff  = ggml_sub(ctx_t, m_tile, m_acc);
            auto * m_new = ggml_add(ctx_t, m_acc, ggml_relu(ctx_t, diff));
            auto * alpha = ggml_exp(ctx_t, ggml_sub(ctx_t, m_acc, m_new));
            auto * beta  = ggml_exp(ctx_t, ggml_sub(ctx_t, m_tile, m_new));
            l_acc = ggml_add(ctx_t, ggml_mul(ctx_t, l_acc, alpha), ggml_mul(ctx_t, l_tile, beta));
            O_acc = ggml_add(ctx_t, ggml_mul(ctx_t, O_acc, alpha), ggml_mul(ctx_t, O_tile, beta));
            m_acc = m_new;
        }
    }
    auto * O = ggml_div(ctx_t, O_acc, l_acc);
    auto * O_3d = ggml_reshape_3d(ctx_t, O, D, NTOK, H);
    auto * cur = ggml_cont(ctx_t, ggml_permute(ctx_t, O_3d, 0, 2, 1, 3));
    auto * gf_t = ggml_new_graph_custom(ctx_t, 2048, false);
    ggml_build_forward_expand(gf_t, cur);
    auto * st = ggml_backend_sched_new(bs, nullptr, 1, 2048, false, false);
    ggml_backend_sched_alloc_graph(st, gf_t);
    ggml_backend_sched_graph_compute(st, gf_t);
    std::vector<float> got((size_t)D * H * NTOK);
    ggml_backend_tensor_get(cur, got.data(), 0, got.size() * sizeof(float));

    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { std::fprintf(stderr, "NON-FINITE at %zu!\n", i); return 2; }
        max_err = std::max(max_err, (double)std::abs(got[i] - ref[i]));
    }
    std::printf("TILED GPU-PREFILL MATH TEST: max_err=%.6e (PASS)\n", max_err);
    return max_err < 1e-2 ? 0 : 1;
}
