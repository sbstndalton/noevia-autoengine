// Unit test for prism.hadamard under ggml-backend-meta (-sm tensor):
//   1. GDN gdn_v_grouped ssm_out ([6144, out], hd=128, nk=16, rep=3, block=1024, F32 & Q2_0)
//   2. FFN asymmetric Hadamard split (n_ff=17408, 8192/9216 even & 9216/8192 odd rotated, Q2_0)
//   3. Full-attention attn_output ([6144, out], 3072/3072, Q2_0)
// Verifies 2-device Meta() output matches 1-device reference within 1e-4 for T=1, 5, 17.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define check(ok) do { if (!(ok)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #ok); std::abort(); } } while (0)

struct test_split_cfg {
    int64_t ne0_dev0;
    int64_t ne0_dev1;
    uint32_t tiled_nr;
};

static ggml_backend_meta_split_state test_get_split_state(const ggml_tensor * tensor, void * userdata) {
    const auto * cfg = static_cast<const test_split_cfg *>(userdata);
    if (std::strcmp(tensor->name, "rot") == 0 ||
        std::strcmp(tensor->name, "signs") == 0 ||
        std::strcmp(tensor->name, "inp_mirrored") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }
    if (std::strcmp(tensor->name, "tiled_in") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_0, {cfg->ne0_dev0 / (int64_t) cfg->tiled_nr, cfg->ne0_dev1 / (int64_t) cfg->tiled_nr}, {cfg->tiled_nr}, 1};
    }
    if (std::strcmp(tensor->name, "attn_gate") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {cfg->ne0_dev0 / (int64_t) cfg->tiled_nr, cfg->ne0_dev1 / (int64_t) cfg->tiled_nr}, {cfg->tiled_nr}, 1};
    }
    if (std::strcmp(tensor->name, "ffn_up") == 0 || std::strcmp(tensor->name, "ffn_gate") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {cfg->ne0_dev0, cfg->ne0_dev1}, {1}, 1};
    }
    // ssm_out / attn_output / ffn_down / axis0_in
    return {GGML_BACKEND_SPLIT_AXIS_0, {cfg->ne0_dev0, cfg->ne0_dev1}, {1}, 1};
}

static std::vector<float> make_pattern(size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = std::sin(float((i * 13 + seed) % 257) * 0.13f) * 0.5f;
    }
    return v;
}

static std::vector<float> make_hadamard(int n) {
    std::vector<float> h((size_t) n * n);
    const float s = 1.0f / std::sqrt((float) n);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            uint32_t p = (uint32_t) (r & c);
            p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            h[(size_t) r * n + c] = (p & 1) ? -s : s;
        }
    }
    return h;
}

static std::vector<float> make_signs(int n, int seed) {
    std::vector<float> s(n);
    for (int i = 0; i < n; ++i) {
        s[i] = (((i * 29 + seed) ^ (i >> 3)) & 1) ? -1.0f : 1.0f;
    }
    return s;
}

static void store_tensor(ggml_tensor * t, const std::vector<float> & data) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    } else {
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        const int64_t nrows = ggml_nrows(t);
        const int64_t ncols = t->ne[0];
        check(ggml_quantize_chunk(t->type, data.data(), bytes.data(), 0, nrows, ncols, nullptr) == bytes.size());
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    }
}

static ggml_tensor * mul_mat_hadamard(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_is_contiguous(cur)
        ? ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n)
        : ggml_cont_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
    return res;
}

static std::pair<float, float> diff_stats(const std::vector<float> & ref, const std::vector<float> & got) {
    check(ref.size() == got.size());
    float md = 0.0f, mr = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        check(std::isfinite(ref[i]) && std::isfinite(got[i]));
        md = std::max(md, std::fabs(ref[i] - got[i]));
        mr = std::max(mr, std::fabs(ref[i]));
    }
    return {md, mr > 0.0f ? md / mr : md};
}

static std::vector<float> run_gdn_grouped(ggml_backend_t backend, int tokens, ggml_type wtype) {
    constexpr int hd = 128, nk = 16, rep = 3, block = 1024;
    constexpr int dim_in = hd * nk * rep; // 6144
    constexpr int dim_embd = 64;
    constexpr int dim_out = 64;

    ggml_context * wctx = ggml_init({1 << 20, nullptr, true});
    ggml_tensor * inp = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, dim_embd, tokens);
    ggml_set_name(inp, "inp_mirrored");
    ggml_tensor * attn_gate = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, dim_embd, dim_in);
    ggml_set_name(attn_gate, "attn_gate");
    ggml_tensor * signs = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, dim_in);
    ggml_set_name(signs, "signs");
    ggml_tensor * rot = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, block, block);
    ggml_set_name(rot, "rot");
    ggml_tensor * ssm_out = ggml_new_tensor_2d(wctx, wtype, dim_in, dim_out);
    ggml_set_name(ssm_out, "ssm_out");

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    check(wbuf != nullptr);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    store_tensor(inp, make_pattern((size_t) dim_embd * tokens, 7));
    store_tensor(attn_gate, make_pattern((size_t) dim_embd * dim_in, 11));
    store_tensor(signs, make_signs(dim_in, 23));
    store_tensor(rot, make_hadamard(block));
    store_tensor(ssm_out, make_pattern((size_t) dim_in * dim_out, 37));

    ggml_context * gctx = ggml_init({4 << 20, nullptr, true});
    ggml_cgraph * gf = ggml_new_graph(gctx);

    // mul_mat(attn_gate [AXIS_1, nr=3], inp [MIRRORED]) produces {AXIS_0, nr=1} physically tiled [hd, nk_j, rep],
    // exactly matching qwen35 final_output-0 where the original crash fired!
    ggml_tensor * cur = ggml_mul_mat(gctx, attn_gate, inp);
    cur = ggml_reshape_4d(gctx, cur, hd, nk * rep, tokens, 1);
    cur = ggml_reshape_2d(gctx, cur, dim_in, tokens);
    ggml_set_name(cur, "final_output-0");

    // Exact build_hadamard_input sequence for gdn_v_grouped ssm_out:
    ggml_tensor * x = ggml_reshape_4d(gctx, cur, hd, nk, rep, tokens);
    x->op_params[0] = rep;
    x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 2, 1, 3));
    x = ggml_reshape_4d(gctx, x, dim_in, tokens, 1, 1);
    x = ggml_mul(gctx, x, signs);
    x = mul_mat_hadamard(gctx, x, rot);
    ggml_tensor * out = ggml_scale(gctx, ggml_mul_mat(gctx, ssm_out, x), 1.0f);

    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    check(ggml_gallocr_alloc_graph(allocr, gf));
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t) dim_out * tokens);
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return res;
}

static std::vector<float> run_ffn_hadamard(ggml_backend_t backend, int tokens, ggml_type wtype) {
    constexpr int n_embd = 128, n_ff = 17408, block = 1024, dim_out = 64;

    ggml_context * wctx = ggml_init({1 << 20, nullptr, true});
    ggml_tensor * inp = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, tokens);
    ggml_set_name(inp, "inp_mirrored");
    ggml_tensor * ffn_up = ggml_new_tensor_2d(wctx, wtype, n_embd, n_ff);
    ggml_set_name(ffn_up, "ffn_up");
    ggml_tensor * ffn_gate = ggml_new_tensor_2d(wctx, wtype, n_embd, n_ff);
    ggml_set_name(ffn_gate, "ffn_gate");
    ggml_tensor * signs = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_ff);
    ggml_set_name(signs, "signs");
    ggml_tensor * rot = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, block, block);
    ggml_set_name(rot, "rot");
    ggml_tensor * ffn_down = ggml_new_tensor_2d(wctx, wtype, n_ff, dim_out);
    ggml_set_name(ffn_down, "ffn_down");

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    check(wbuf != nullptr);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    store_tensor(inp, make_pattern((size_t) n_embd * tokens, 5));
    store_tensor(ffn_up, make_pattern((size_t) n_embd * n_ff, 17));
    store_tensor(ffn_gate, make_pattern((size_t) n_embd * n_ff, 29));
    store_tensor(signs, make_signs(n_ff, 41));
    store_tensor(rot, make_hadamard(block));
    store_tensor(ffn_down, make_pattern((size_t) n_ff * dim_out, 53));

    ggml_context * gctx = ggml_init({4 << 20, nullptr, true});
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * up = ggml_mul_mat(gctx, ffn_up, inp);
    ggml_tensor * gate = ggml_mul_mat(gctx, ffn_gate, inp);
    ggml_tensor * cur = ggml_swiglu_split(gctx, gate, up);
    cur = ggml_mul(gctx, cur, signs);
    cur = mul_mat_hadamard(gctx, cur, rot);
    ggml_tensor * out = ggml_scale(gctx, ggml_mul_mat(gctx, ffn_down, cur), 1.0f);

    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    check(ggml_gallocr_alloc_graph(allocr, gf));
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t) dim_out * tokens);
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return res;
}

int main() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu_dev != nullptr);
    ggml_backend_t cpu_ref = ggml_backend_dev_init(cpu_dev, nullptr);
    check(cpu_ref != nullptr);

    auto make_meta = [&](test_split_cfg * cfg) -> std::pair<ggml_backend_dev_t, ggml_backend_t> {
        ggml_backend_dev_t devs[2] = {cpu_dev, cpu_dev};
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, test_get_split_state, cfg);
        check(mdev != nullptr);
        ggml_backend_t mb = ggml_backend_dev_init(mdev, nullptr);
        check(mb != nullptr);
        return {mdev, mb};
    };

    const int token_counts[] = {1, 5, 17};
    int passed = 0;

    // 1. GDN gdn_v_grouped ssm_out (6144 = 3072 + 3072, rep=3), F32 & Q2_0
    {
        test_split_cfg cfg{3072, 3072, 3};
        auto [mdev, meta] = make_meta(&cfg);
        for (ggml_type wt : {GGML_TYPE_F32, GGML_TYPE_Q2_0}) {
            for (int T : token_counts) {
                auto ref = run_gdn_grouped(cpu_ref, T, wt);
                auto got = run_gdn_grouped(meta, T, wt);
                const auto [diff, rel] = diff_stats(ref, got);
                std::printf("GDN gdn_v_grouped (%s, T=%2d): max_abs=%.2e rel=%.2e\n", ggml_type_name(wt), T, diff, rel);
                std::fflush(stdout);
                check(rel < 1e-5f);
                passed++;
            }
        }
        ggml_backend_free(meta);
    }

    // 2. FFN asymmetric Hadamard split (17408 = 8192+9216 even & 9216+8192 odd rotated), Q2_0
    for (int rot_idx = 0; rot_idx < 2; ++rot_idx) {
        test_split_cfg cfg{rot_idx == 0 ? 8192 : 9216, rot_idx == 0 ? 9216 : 8192, 1};
        auto [mdev, meta] = make_meta(&cfg);
        for (int T : token_counts) {
            auto ref = run_ffn_hadamard(cpu_ref, T, GGML_TYPE_Q2_0);
            auto got = run_ffn_hadamard(meta, T, GGML_TYPE_Q2_0);
            const auto [diff, rel] = diff_stats(ref, got);
            std::printf("FFN Hadamard (Q2_0, %lld/%lld, T=%2d): max_abs=%.2e rel=%.2e\n",
                        (long long) cfg.ne0_dev0, (long long) cfg.ne0_dev1, T, diff, rel);
            std::fflush(stdout);
            check(rel < 1e-5f);
            passed++;
        }
        ggml_backend_free(meta);
    }

    // 3. Full-attention attn_output (6144 = 3072+3072, Q2_0) via FFN-style axis-0 path
    {
        test_split_cfg cfg{3072, 3072, 1};
        auto [mdev, meta] = make_meta(&cfg);
        // Verify 3072/3072 non-grouped Q2_0 Hadamard path with T=1, 5
        for (int T : {1, 5}) {
            ggml_context * wctx_r = ggml_init({1 << 20, nullptr, true});
            ggml_context * wctx_m = ggml_init({1 << 20, nullptr, true});
            auto run_attn = [&](ggml_backend_t b, ggml_context * wctx) {
                ggml_tensor * xin = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 6144, T);
                ggml_set_name(xin, "axis0_in");
                ggml_tensor * sg = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 6144);
                ggml_set_name(sg, "signs");
                ggml_tensor * rt = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 1024, 1024);
                ggml_set_name(rt, "rot");
                ggml_tensor * wo = ggml_new_tensor_2d(wctx, GGML_TYPE_Q2_0, 6144, 64);
                ggml_set_name(wo, "attn_output");
                ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(wctx, b);
                check(wb != nullptr);
                ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                store_tensor(xin, make_pattern((size_t) 6144 * T, 71));
                store_tensor(sg, make_signs(6144, 73));
                store_tensor(rt, make_hadamard(1024));
                store_tensor(wo, make_pattern((size_t) 6144 * 64, 79));
                ggml_context * gctx = ggml_init({2 << 20, nullptr, true});
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_tensor * x = ggml_mul(gctx, xin, sg);
                x = mul_mat_hadamard(gctx, x, rt);
                ggml_tensor * out = ggml_scale(gctx, ggml_mul_mat(gctx, wo, x), 1.0f);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
                check(ggml_gallocr_alloc_graph(al, gf));
                check(ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS);
                std::vector<float> res((size_t) 64 * T);
                ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
                ggml_gallocr_free(al);
                ggml_free(gctx);
                ggml_backend_buffer_free(wb);
                return res;
            };
            auto ref = run_attn(cpu_ref, wctx_r);
            auto got = run_attn(meta, wctx_m);
            const auto [diff, rel] = diff_stats(ref, got);
            std::printf("Attn-out Hadamard (Q2_0, 3072/3072, T=%2d): max_abs=%.2e rel=%.2e\n", T, diff, rel);
            std::fflush(stdout);
            check(rel < 1e-5f);
            passed++;
            ggml_free(wctx_r);
            ggml_free(wctx_m);
        }
        ggml_backend_free(meta);
    }

    ggml_backend_free(cpu_ref);
    std::printf("ALL %d/%d test-hadamard-meta PASSED\n", passed, passed);
    return 0;
}
