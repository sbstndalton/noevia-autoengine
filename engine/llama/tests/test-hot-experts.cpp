// autoengine (HOTX.md): model-free checks of the static hot-expert pin.
// 1. The two-pass routed-expert FFN of build_moe_ffn (hot experts from a device copy addressed by slot, cold experts
//    from the full tensor, each pass reading the other's experts as id -1, the remaps done with GET_ROWS on I32 maps,
//    the two results added) equals the single-pass FFN, per projection and after the router weights; on the CPU
//    backend, for several expert types and batch sizes (decode, MTP verify, prefill).
// 2. Expert tiers (research/EXPERT-TIERS.md): three passes (two device tiers + host via the CPU op) == one; the
//    re-rank planner, the cold-ids op body and the main GPU choice.
// 3. The ranking parser, the budget plan and the device map of src/llama-hot-experts-plan.cpp.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include "../src/llama-hot-experts-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { n_failed++; fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// two-pass equivalence

struct ffn_case {
    ggml_type type_gate_up;
    ggml_type type_down;
    int64_t   n_tokens;
    int64_t   n_hot;
};

static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & src, int64_t rows, int64_t cols) {
    std::vector<uint8_t> q(ggml_row_size(type, cols)*rows);
    if (type == GGML_TYPE_F32) {
        memcpy(q.data(), src.data(), q.size());
        return q;
    }
    std::vector<float> im;
    if (ggml_quantize_requires_imatrix(type)) {
        im.assign(cols, 1.0f);
    }
    ggml_quantize_chunk(type, src.data(), q.data(), 0, rows, cols, im.empty() ? nullptr : im.data());
    return q;
}

// the expert slice [first expert e of each slot] of a 3d expert tensor's bytes
static std::vector<uint8_t> gather_experts(const std::vector<uint8_t> & all, size_t expert_size, const std::vector<int32_t> & hot) {
    std::vector<uint8_t> res(expert_size*hot.size());
    for (size_t s = 0; s < hot.size(); ++s) {
        memcpy(res.data() + s*expert_size, all.data() + hot[s]*expert_size, expert_size);
    }
    return res;
}

// weights_buft: where the full expert tensors live (the CPU repack buffer type, as for --n-cpu-moe experts of a
// repackable type, or nullptr for the plain CPU buffer); the hot copies are always plain, as on the device
static bool run_case(ggml_backend_t backend, ggml_backend_buffer_type_t weights_buft, const ffn_case & c, std::mt19937 & rng) {
    const int64_t n_embd   = 256;
    const int64_t n_ff     = 128;
    const int64_t n_expert = 32;
    const int64_t n_used   = 6;
    const int64_t T        = c.n_tokens;

    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto & x : v) {
            x = uni(rng);
        }
        return v;
    };

    // weights (the expert of a 3d tensor is a contiguous [ne0, ne1] block)
    const auto up_q   = quantize(c.type_gate_up, rand_vec(n_embd*n_ff*n_expert), n_ff*n_expert, n_embd);
    const auto gate_q = quantize(c.type_gate_up, rand_vec(n_embd*n_ff*n_expert), n_ff*n_expert, n_embd);
    const auto down_q = quantize(c.type_down,    rand_vec(n_ff*n_embd*n_expert), n_embd*n_expert, n_ff);
    const auto x      = rand_vec(n_embd*T);

    // routing: n_used distinct experts per token, biased so that the hot set is hit often but not always
    std::vector<int32_t> sel(n_used*T);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> perm(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            perm[e] = (int32_t) e;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t k = 0; k < n_used; ++k) {
            sel[t*n_used + k] = perm[k];
        }
    }
    std::vector<float> w(n_used*T);
    for (auto & v : w) {
        v = 0.5f + 0.5f*uni(rng);
    }

    // the hot set: a random subset, in rank order (slot = index)
    std::vector<int32_t> perm(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        perm[e] = (int32_t) e;
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    const std::vector<int32_t> hot(perm.begin(), perm.begin() + c.n_hot);
    std::vector<int32_t> hot_map(n_expert, -1);
    std::vector<int32_t> cold_map(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        cold_map[e] = (int32_t) e;
    }
    for (size_t s = 0; s < hot.size(); ++s) {
        hot_map[hot[s]]  = (int32_t) s;
        cold_map[hot[s]] = -1;
    }

    ggml_init_params params_w = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(params_w);
    ggml_tensor * W_up   = ggml_new_tensor_3d(ctx_w, c.type_gate_up, n_embd, n_ff, n_expert);
    ggml_tensor * W_gate = ggml_new_tensor_3d(ctx_w, c.type_gate_up, n_embd, n_ff, n_expert);
    ggml_tensor * W_down = ggml_new_tensor_3d(ctx_w, c.type_down,    n_ff, n_embd, n_expert);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w,
        weights_buft ? weights_buft : ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(buf_w != nullptr);
    if (weights_buft != nullptr && (W_up->extra == nullptr || W_gate->extra == nullptr || W_down->extra == nullptr)) {
        // no repacked layout for these types on this CPU
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        printf("  %-7s/%-7s T=%3lld hot=%2lld: no CPU_REPACK layout on this CPU, skipped\n",
            ggml_type_name(c.type_gate_up), ggml_type_name(c.type_down), (long long) c.n_tokens, (long long) c.n_hot);
        return true;
    }

    ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * H_up   = ggml_new_tensor_3d(ctx, c.type_gate_up, n_embd, n_ff, c.n_hot);
    ggml_tensor * H_gate = ggml_new_tensor_3d(ctx, c.type_gate_up, n_embd, n_ff, c.n_hot);
    ggml_tensor * H_down = ggml_new_tensor_3d(ctx, c.type_down,    n_ff, n_embd, c.n_hot);
    ggml_tensor * M_hot  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * M_cold = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * X      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, T);
    ggml_tensor * SEL    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
    ggml_tensor * WGT    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, T);

    auto ffn = [&](ggml_tensor * up_w, ggml_tensor * gate_w, ggml_tensor * down_w, ggml_tensor * ids) {
        ggml_tensor * up   = ggml_mul_mat_id(ctx, up_w,   X, ids);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, X, ids);
        ggml_tensor * h    = ggml_swiglu_split(ctx, gate, up);
        return ggml_mul_mat_id(ctx, down_w, h, ids); // [n_embd, n_used, T]
    };

    // single pass, as build_moe_ffn without a pin
    ggml_tensor * ref_up   = ggml_mul_mat_id(ctx, W_up, X, SEL);
    ggml_tensor * ref_down = ffn(W_up, W_gate, W_down, SEL);
    ggml_tensor * ref_out  = ggml_mul(ctx, ref_down, WGT);

    // two passes, as build_moe_ffn with a pin
    ggml_tensor * ids_flat = ggml_reshape_1d(ctx, SEL, n_used*T);
    ggml_tensor * hot_ids  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, M_hot,  ids_flat), n_used, T);
    ggml_tensor * cold_ids = ggml_reshape_2d(ctx, ggml_get_rows(ctx, M_cold, ids_flat), n_used, T);
    ggml_tensor * two_up   = ggml_add(ctx, ggml_mul_mat_id(ctx, H_up, X, hot_ids), ggml_mul_mat_id(ctx, W_up, X, cold_ids));
    ggml_tensor * two_down = ggml_add(ctx, ffn(H_up, H_gate, H_down, hot_ids), ffn(W_up, W_gate, W_down, cold_ids));
    ggml_tensor * two_out  = ggml_mul(ctx, two_down, WGT);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : { ref_up, ref_out, two_up, two_out }) {
        ggml_build_forward_expand(gf, t);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_set(W_up,   up_q.data(),   0, up_q.size());
    ggml_backend_tensor_set(W_gate, gate_q.data(), 0, gate_q.size());
    ggml_backend_tensor_set(W_down, down_q.data(), 0, down_q.size());
    {
        const auto hu = gather_experts(up_q,   W_up->nb[2],   hot);
        const auto hg = gather_experts(gate_q, W_gate->nb[2], hot);
        const auto hd = gather_experts(down_q, W_down->nb[2], hot);
        ggml_backend_tensor_set(H_up,   hu.data(), 0, hu.size());
        ggml_backend_tensor_set(H_gate, hg.data(), 0, hg.size());
        ggml_backend_tensor_set(H_down, hd.data(), 0, hd.size());
    }
    ggml_backend_tensor_set(M_hot,  hot_map.data(),  0, ggml_nbytes(M_hot));
    ggml_backend_tensor_set(M_cold, cold_map.data(), 0, ggml_nbytes(M_cold));
    ggml_backend_tensor_set(X,   x.data(),   0, ggml_nbytes(X));
    ggml_backend_tensor_set(SEL, sel.data(), 0, ggml_nbytes(SEL));
    ggml_backend_tensor_set(WGT, w.data(),   0, ggml_nbytes(WGT));

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    auto get = [](ggml_tensor * t) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        return v;
    };
    bool ok = true;
    int64_t n_hot_routes = 0;
    for (int32_t e : sel) {
        n_hot_routes += hot_map[e] >= 0;
    }
    for (auto pair : { std::make_pair(ref_up, two_up), std::make_pair(ref_out, two_out) }) {
        const auto a = get(pair.first);
        const auto b = get(pair.second);
        double max_err = 0.0;
        double max_ref = 0.0;
        size_t n_diff  = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            max_err = std::max(max_err, (double) std::fabs(a[i] - b[i]));
            max_ref = std::max(max_ref, (double) std::fabs(a[i]));
            n_diff += memcmp(&a[i], &b[i], sizeof(float)) != 0;
        }
        const bool finite = std::all_of(b.begin(), b.end(), [](float v) { return std::isfinite(v); });
        // same weight bytes and activations, so the per-expert dot products are the same: float noise only (a repacked
        // kernel sums in another order than the plain one the hot copy uses)
        const double tol = weights_buft ? 1e-4 : 1e-5;
        const bool pass = finite && max_err <= tol*std::max(1.0, max_ref);
        printf("  %-7s/%-7s%s T=%3lld hot=%2lld (%3lld of %3lld routes hot) %-4s max|ref|=%9.4f max err=%.3g bitwise-diff=%zu %s\n",
            ggml_type_name(c.type_gate_up), ggml_type_name(c.type_down), weights_buft ? " repack" : "", (long long) T, (long long) c.n_hot,
            (long long) n_hot_routes, (long long) sel.size(), pair.first == ref_up ? "up" : "out",
            max_ref, max_err, n_diff, pass ? "ok" : "FAIL");
        ok = ok && pass;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return ok;
}

static void test_two_pass() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(backend != nullptr);
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_n_threads) {
            set_n_threads(backend, 4);
        }
    }
    std::mt19937 rng(1234);

    const std::vector<std::pair<ggml_type, ggml_type>> types = {
        { GGML_TYPE_F32,     GGML_TYPE_F32    },
        { GGML_TYPE_Q8_0,    GGML_TYPE_Q4_0   },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL }, // the Flash-Next GSQ-RCO expert types
        { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL },
    };
    printf("two-pass hot/cold MUL_MAT_ID vs single pass (CPU backend):\n");
    for (const auto & [tg, td] : types) {
        for (int64_t T : { 1, 3, 37 }) {
            for (int64_t n_hot : { 1, 7, 31 }) {
                if (!run_case(backend, nullptr, { tg, td, T, n_hot }, rng)) {
                    n_failed++;
                }
            }
        }
    }

    // the host experts of --n-cpu-moe layers can be in the CPU repack buffer: the cold pass then runs the repacked kernel
    ggml_backend_buffer_type_t repack = nullptr;
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        for (ggml_backend_buffer_type_t * b = get_extra ? get_extra(dev) : nullptr; b && *b; ++b) {
            if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
                repack = *b;
            }
        }
    }
    if (repack == nullptr) {
        printf("two-pass with repacked host experts: no CPU_REPACK buffer type in this build, skipped\n");
    } else {
        printf("two-pass with repacked host experts (CPU_REPACK):\n");
        const std::vector<std::pair<ggml_type, ggml_type>> rtypes = {
            { GGML_TYPE_Q4_0,   GGML_TYPE_Q4_0   },
            { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL },
            { GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0   },
        };
        for (const auto & [tg, td] : rtypes) {
            for (int64_t T : { 1, 3, 37 }) {
                if (!run_case(backend, repack, { tg, td, T, 7 }, rng)) {
                    n_failed++;
                }
            }
        }
    }
    ggml_backend_free(backend);
}

// ---------------------------------------------------------------------------------------------------------------------
// expert tiers (research/EXPERT-TIERS.md): three passes (tier 0 slots, tier 1 slots, host via the CPU custom op) == one

struct xtier_test_op {
    const int32_t * cold_map;
    float         * heat;
    int32_t         n_expert;
};

static void xtier_test_cold_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * d = (const xtier_test_op *) userdata;
    llama_xtier_cold_ids((const int32_t *) a->data, (int32_t *) dst->data, ggml_nelements(a), d->cold_map, d->n_expert,
        d->heat, nullptr, nullptr);
}

static bool run_case_tiers(ggml_backend_t backend, ggml_type tg, ggml_type td, int64_t T, int64_t n0, int64_t n1, std::mt19937 & rng) {
    const int64_t n_embd = 256, n_ff = 128, n_expert = 32, n_used = 6;
    const int64_t slots0 = n0 + 2, slots1 = n1 + 2; // spare slots stay unmapped (and hold garbage)
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    auto rand_vec = [&](size_t n) { std::vector<float> v(n); for (auto & x : v) { x = uni(rng); } return v; };
    const auto up_q   = quantize(tg, rand_vec(n_embd*n_ff*n_expert), n_ff*n_expert, n_embd);
    const auto gate_q = quantize(tg, rand_vec(n_embd*n_ff*n_expert), n_ff*n_expert, n_embd);
    const auto down_q = quantize(td, rand_vec(n_ff*n_embd*n_expert), n_embd*n_expert, n_ff);
    const auto x      = rand_vec(n_embd*T);
    std::vector<int32_t> sel(n_used*T);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> perm(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) { perm[e] = (int32_t) e; }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t k = 0; k < n_used; ++k) { sel[t*n_used + k] = perm[k]; }
    }
    std::vector<float> w(n_used*T);
    for (auto & v : w) { v = 0.5f + 0.5f*uni(rng); }

    // tier 0 holds n0 experts, tier 1 n1 others, each at shuffled slots; the rest on the host
    std::vector<int32_t> perm(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) { perm[e] = (int32_t) e; }
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> map0(n_expert, -1), map1(n_expert, -1), cold(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) { cold[e] = (int32_t) e; }
    std::vector<int32_t> s0(slots0), s1(slots1);
    for (int64_t s = 0; s < slots0; ++s) { s0[s] = (int32_t) s; }
    for (int64_t s = 0; s < slots1; ++s) { s1[s] = (int32_t) s; }
    std::shuffle(s0.begin(), s0.end(), rng);
    std::shuffle(s1.begin(), s1.end(), rng);
    for (int64_t i = 0; i < n0; ++i) { map0[perm[i]] = s0[i]; cold[perm[i]] = -1; }
    for (int64_t i = 0; i < n1; ++i) { map1[perm[n0 + i]] = s1[i]; cold[perm[n0 + i]] = -1; }

    ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * W_up   = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, n_expert);
    ggml_tensor * W_gate = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, n_expert);
    ggml_tensor * W_down = ggml_new_tensor_3d(ctx, td, n_ff, n_embd, n_expert);
    ggml_tensor * A_up   = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, slots0);
    ggml_tensor * A_gate = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, slots0);
    ggml_tensor * A_down = ggml_new_tensor_3d(ctx, td, n_ff, n_embd, slots0);
    ggml_tensor * B_up   = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, slots1);
    ggml_tensor * B_gate = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, slots1);
    ggml_tensor * B_down = ggml_new_tensor_3d(ctx, td, n_ff, n_embd, slots1);
    ggml_tensor * M0     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * M1     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * X      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, T);
    ggml_tensor * SEL    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
    ggml_tensor * WGT    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, T);
    auto ffn = [&](ggml_tensor * u, ggml_tensor * g, ggml_tensor * d, ggml_tensor * ids) {
        ggml_tensor * up   = ggml_mul_mat_id(ctx, u, X, ids);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, g, X, ids);
        return ggml_mul_mat_id(ctx, d, ggml_swiglu_split(ctx, gate, up), ids);
    };
    ggml_tensor * ref_out = ggml_mul(ctx, ffn(W_up, W_gate, W_down, SEL), WGT);
    std::vector<float> heat(n_expert, 0.0f);
    xtier_test_op op = { cold.data(), heat.data(), (int32_t) n_expert };
    ggml_tensor * flat = ggml_reshape_1d(ctx, SEL, n_used*T);
    ggml_tensor * i0 = ggml_reshape_2d(ctx, ggml_get_rows(ctx, M0, flat), n_used, T);
    ggml_tensor * i1 = ggml_reshape_2d(ctx, ggml_get_rows(ctx, M1, flat), n_used, T);
    ggml_tensor * ic = ggml_reshape_2d(ctx, ggml_map_custom1(ctx, flat, xtier_test_cold_op, 1, &op), n_used, T);
    ggml_tensor * sum = ggml_add(ctx, ggml_add(ctx, ffn(A_up, A_gate, A_down, i0), ffn(B_up, B_gate, B_down, i1)), ffn(W_up, W_gate, W_down, ic));
    ggml_tensor * out = ggml_mul(ctx, sum, WGT);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref_out);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_buffer_clear(buf, 0x7f); // garbage in the spare slots
    ggml_backend_tensor_set(W_up, up_q.data(), 0, up_q.size());
    ggml_backend_tensor_set(W_gate, gate_q.data(), 0, gate_q.size());
    ggml_backend_tensor_set(W_down, down_q.data(), 0, down_q.size());
    auto place = [&](ggml_tensor * H, const std::vector<uint8_t> & all, const ggml_tensor * W, const std::vector<int32_t> & map) {
        for (int64_t e = 0; e < n_expert; ++e) {
            if (map[e] >= 0) {
                ggml_backend_tensor_set(H, all.data() + e*W->nb[2], (size_t) map[e]*H->nb[2], W->nb[2]);
            }
        }
    };
    place(A_up, up_q, W_up, map0); place(A_gate, gate_q, W_gate, map0); place(A_down, down_q, W_down, map0);
    place(B_up, up_q, W_up, map1); place(B_gate, gate_q, W_gate, map1); place(B_down, down_q, W_down, map1);
    ggml_backend_tensor_set(M0, map0.data(), 0, ggml_nbytes(M0));
    ggml_backend_tensor_set(M1, map1.data(), 0, ggml_nbytes(M1));
    ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));
    ggml_backend_tensor_set(SEL, sel.data(), 0, ggml_nbytes(SEL));
    ggml_backend_tensor_set(WGT, w.data(), 0, ggml_nbytes(WGT));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> a(ggml_nelements(ref_out)), b(ggml_nelements(out));
    ggml_backend_tensor_get(ref_out, a.data(), 0, ggml_nbytes(ref_out));
    ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_err = std::max(max_err, (double) std::fabs(a[i] - b[i]));
        max_ref = std::max(max_ref, (double) std::fabs(a[i]));
    }
    // the heat counted every route once
    double heat_sum = 0.0;
    for (float h : heat) { heat_sum += h; }
    const bool pass = std::all_of(b.begin(), b.end(), [](float v) { return std::isfinite(v); }) &&
        max_err <= 1e-5*std::max(1.0, max_ref) && heat_sum == (double) (n_used*T);
    printf("  %-7s/%-7s T=%3lld tier0=%2lld tier1=%2lld host=%2lld max|ref|=%9.4f max err=%.3g heat=%.0f %s\n",
        ggml_type_name(tg), ggml_type_name(td), (long long) T, (long long) n0, (long long) n1, (long long) (n_expert - n0 - n1),
        max_ref, max_err, heat_sum, pass ? "ok" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return pass;
}

static void test_three_pass() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(backend != nullptr);
    std::mt19937 rng(4321);
    printf("three-pass tier0/tier1/host MUL_MAT_ID vs single pass (CPU backend):\n");
    const std::vector<std::pair<ggml_type, ggml_type>> types = {
        { GGML_TYPE_F32, GGML_TYPE_F32 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL },
    };
    for (const auto & [tg, td] : types) {
        for (int64_t T : { 1, 3, 37 }) {
            for (auto [n0, n1] : { std::make_pair(4, 9), std::make_pair(1, 30), std::make_pair(31, 1), std::make_pair(16, 16) }) {
                if (!run_case_tiers(backend, tg, td, T, n0, n1, rng)) {
                    n_failed++;
                }
            }
        }
    }
    ggml_backend_free(backend);
}

// the re-rank planner: fills, swaps with hysteresis, promotions between the tiers, capacities and slots
static void test_rerank() {
    llama_xtier_layer_state st;
    st.init(8, 2, 3, 3, 4); // tier 0: 2 resident + 1 spare slot, tier 1: 3 + 1
    std::vector<float> heat = { 0, 5, 1, 9, 0, 7, 3, 2 };
    // empty tiers: fills only, tier 0 = {3, 5}, tier 1 = {1, 6, 7}
    auto mv = llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f);
    CHECK(mv.size() == 5, "%zu moves, want 5 fills", mv.size());
    for (const auto & m : mv) {
        CHECK(m.victim < 0, "a fill with a victim");
        CHECK((m.to == 0) == (m.expert == 3 || m.expert == 5), "expert %d to tier %d", m.expert, m.to);
    }
    // a second rerank while they are in flight plans nothing
    CHECK(llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f).empty(), "re-planned pending moves");
    for (const auto & m : mv) {
        llama_xtier_apply(st, m);
    }
    CHECK(st.n_resident[0] == 2 && st.n_resident[1] == 3, "resident %d %d", st.n_resident[0], st.n_resident[1]);
    CHECK(st.free_slots[0] == 1 && st.free_slots[1] == 1, "free %d %d", st.free_slots[0], st.free_slots[1]);
    // stable heat: nothing moves
    CHECK(llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f).empty(), "moves at stable heat");
    // expert 2 heats up a little (within hysteresis of tier 1's coldest, expert 7 at 2): no swap
    heat[2] = 2.3f;
    CHECK(llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f).empty(), "swap inside the hysteresis");
    // expert 2 becomes the hottest: tier 0 swap, victim 5 (the colder of 3 and 5); 5 is pending as a victim, so
    // tier 1 does not take it yet
    heat[2] = 20.0f;
    mv = llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f);
    CHECK(mv.size() == 1 && mv[0].expert == 2 && mv[0].to == 0 && mv[0].victim == 5, "swap into tier 0");
    CHECK(st.free_slots[0] == 0 && st.free_slots[1] == 1, "slots %d %d", st.free_slots[0], st.free_slots[1]);
    llama_xtier_apply(st, mv[0]);
    CHECK(st.tier[2] == 0 && st.tier[3] == 0 && st.tier[5] == -1 && st.free_slots[0] == 1, "after landing");
    // next rerank: 5 (heat 7) goes back to tier 1 in place of its coldest, 7 (heat 2)
    mv = llama_xtier_rerank(heat.data(), st, 100, 100, 0.25f);
    CHECK(mv.size() == 1 && mv[0].expert == 5 && mv[0].to == 1 && mv[0].victim == 7, "demoted expert back into tier 1");
    if (!mv.empty()) {
        llama_xtier_apply(st, mv[0]);
    }
    CHECK(st.tier[5] == 1 && st.tier[7] == -1, "tiers after landing");
    CHECK(st.n_resident[0] == 2 && st.n_resident[1] == 3 && st.free_slots[0] == 1 && st.free_slots[1] == 1, "counts after landing");
    // caps on the planner: max_swap 0 plans no swap
    heat[0] = 100.0f;
    CHECK(llama_xtier_rerank(heat.data(), st, 100, 0, 0.25f).empty(), "a swap past max_swap");
    // a promotion from tier 1 to tier 0 frees the tier 1 slot when it lands; a cancel returns everything
    {
        llama_xtier_layer_state s2;
        s2.init(4, 1, 2, 2, 3);
        std::vector<float> h = { 3, 2, 1, 0 };
        for (const auto & m : llama_xtier_rerank(h.data(), s2, 100, 100, 0.0f)) {
            llama_xtier_apply(s2, m);
        }
        h[1] = 10.0f; // expert 1 (tier 1) becomes the hottest
        auto m2 = llama_xtier_rerank(h.data(), s2, 100, 100, 0.0f);
        CHECK(!m2.empty() && m2[0].expert == 1 && m2[0].to == 0 && m2[0].victim == 0, "promotion");
        const int fs1 = s2.free_slots[1];
        const int8_t from = llama_xtier_apply(s2, m2[0]);
        CHECK(from == 1 && s2.free_slots[1] == fs1 + 1 && s2.tier[0] == -1, "promotion landing");
        CHECK(m2.size() == 1, "%zu moves", m2.size());
        h[0] = 50.0f;
        auto m3 = llama_xtier_rerank(h.data(), s2, 100, 100, 0.0f);
        CHECK(m3.size() == 1 && m3[0].expert == 0 && m3[0].victim == 1, "swap back");
        const int fs0 = s2.free_slots[0];
        for (const auto & m : m3) {
            llama_xtier_cancel(s2, m);
        }
        CHECK(s2.free_slots[0] == fs0 + 1 && s2.pending[0] == 0 && s2.pending[1] == 0, "cancel");
        CHECK(s2.n_pending[0] == 0 && s2.n_pending[1] == 0 && s2.n_victim[0] == 0 && s2.n_victim[1] == 0, "cancel counts");
    }
    // the cold ids op body
    {
        const int32_t ids[5] = { 0, 3, 1, 3, 7 };
        const int32_t cm[4] = { 0, -1, 2, 3 };
        const int8_t tier_of[4] = { -1, 0, -1, -1 };
        int32_t out[5];
        float h[4] = { 0, 0, 0, 0 };
        uint64_t routes[3] = { 0, 0, 0 };
        llama_xtier_cold_ids(ids, out, 5, cm, 4, h, tier_of, routes);
        CHECK(out[0] == 0 && out[1] == 3 && out[2] == -1 && out[3] == 3 && out[4] == -1, "cold ids");
        CHECK(h[3] == 2.0f && h[1] == 1.0f && routes[0] == 1 && routes[2] == 3, "heat/routes");
    }
    // the main GPU choice
    {
        std::string why;
        CHECK(llama_xtier_pick_main("auto", { 26.6, 6.9 }, { 4u << 30, 14u << 30 }, &why) == 1, "auto picks the slow link");
        CHECK(llama_xtier_pick_main("auto", { 6.9, 26.6 }, { 14u << 30, 4u << 30 }, &why) == 0, "auto picks the slow link (2)");
        CHECK(llama_xtier_pick_main("auto", {}, { 4u << 30, 14u << 30 }, &why) == 1, "auto without bandwidths: largest budget");
        CHECK(llama_xtier_pick_main("0", { 26.6, 6.9 }, { 4u << 30, 14u << 30 }, &why) == 0, "fixed 0");
        bool threw = false;
        try { llama_xtier_pick_main("2", {}, { 1, 1 }, &why); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "bad AE_EXPERT_MAIN_GPU accepted");
        CHECK(llama_xtier_parse_list("26.6,6.9").size() == 2 && llama_xtier_parse_list("").empty(), "parse list");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ranking, plan, device map

static void test_parse() {
    const auto r = llama_hot_experts_parse(
        "# hot-experts ranking\n"
        "\n"
        "3\t17\t120\t0.20\n"
        "  0 5 99\n"
        "1 2\r\n"
        "2\t511\t1e3\n");
    CHECK(r.size() == 4, "got %zu entries", r.size());
    if (r.size() == 4) {
        CHECK(r[0].layer == 3 && r[0].expert == 17 && r[0].count == 120.0, "entry 0");
        CHECK(r[1].layer == 0 && r[1].expert == 5 && r[1].count == 99.0, "entry 1");
        CHECK(r[2].layer == 1 && r[2].expert == 2 && r[2].count == 0.0, "entry 2 (no count)");
        CHECK(r[3].layer == 2 && r[3].expert == 511 && r[3].count == 1000.0, "entry 3");
    }
    for (const char * bad : { "3\n", "a 1\n", "1 -2\n", "1 2 x\n", "1.5 2\n", "1 2 -4\n" }) {
        bool threw = false;
        try {
            llama_hot_experts_parse(std::string("0 1\n") + bad);
        } catch (const std::runtime_error & e) {
            threw = std::string(e.what()).find("line 2") != std::string::npos;
        }
        CHECK(threw, "malformed line \"%s\" not rejected with its line number", bad);
    }
}

static void test_plan() {
    // 4 layers: 0 and 1 on device 0, 2 on device 1, 3 not pinnable
    std::vector<llama_hot_plan_layer> layers(4);
    for (int il = 0; il < 4; ++il) {
        layers[il].eligible     = il != 3;
        layers[il].n_expert     = 8;
        layers[il].device       = il == 2 ? 1 : 0;
        layers[il].expert_bytes = 100;
        layers[il].overhead     = 10;
    }
    const std::vector<llama_hot_rank_entry> ranking = {
        { 0, 1, 9 }, { 1, 4, 8 }, { 3, 0, 8 }, { 0, 1, 7 } /* repeat */, { 0, 9, 7 } /* expert out of range */,
        { 7, 0, 7 } /* layer out of range */, { 2, 3, 6 }, { 0, 2, 5 }, { 0, 3, 5 }, { 1, 5, 4 }, { 2, 6, 3 },
    };
    {
        // device 0: 330 bytes = layer 0 (110) + layer 1 (110) + one more expert (100); device 1: 110 = one expert
        const auto p = llama_hot_experts_plan(ranking, layers, { 330, 110 }, 0, 1);
        CHECK(p.hot[0] == std::vector<int32_t>({ 1, 2 }), "layer 0 hot");
        CHECK(p.hot[1] == std::vector<int32_t>({ 4 }), "layer 1 hot");
        CHECK(p.hot[2] == std::vector<int32_t>({ 3 }), "layer 2 hot");
        CHECK(p.hot[3].empty(), "layer 3 not pinnable");
        CHECK(p.used[0] == 320 && p.used[1] == 110, "used %zu %zu", p.used[0], p.used[1]);
        CHECK(p.n_invalid == 3 && p.n_ineligible == 1 && p.n_over_budget == 3, "counters %zu %zu %zu",
            p.n_invalid, p.n_ineligible, p.n_over_budget);
    }
    {
        // per-layer cap 1, ample budget
        const auto p = llama_hot_experts_plan(ranking, layers, { 100000, 100000 }, 1, 1);
        CHECK(p.hot[0] == std::vector<int32_t>({ 1 }) && p.hot[1] == std::vector<int32_t>({ 4 }) &&
              p.hot[2] == std::vector<int32_t>({ 3 }), "k_max = 1");
        CHECK(p.n_over_k == 4, "over k %zu", p.n_over_k);
    }
    {
        // k_min 2 drops the layers with one hot expert and returns their bytes
        const auto p = llama_hot_experts_plan(ranking, layers, { 100000, 100000 }, 0, 2);
        CHECK(p.hot[0] == std::vector<int32_t>({ 1, 2, 3 }), "layer 0 kept");
        CHECK(p.hot[1] == std::vector<int32_t>({ 4, 5 }), "layer 1 kept");
        CHECK(p.hot[2] == std::vector<int32_t>({ 3, 6 }), "layer 2 kept");
        const auto q = llama_hot_experts_plan({ { 0, 1, 1 }, { 1, 1, 1 }, { 1, 2, 1 } }, layers, { 100000, 100000 }, 0, 2);
        CHECK(q.hot[0].empty() && q.hot[1].size() == 2 && q.used[0] == 210 && q.n_dropped_min_k == 1, "k_min drop");
    }
    {
        // no budget: nothing pinned
        const auto p = llama_hot_experts_plan(ranking, layers, { 0, 0 }, 0, 1);
        CHECK(std::all_of(p.hot.begin(), p.hot.end(), [](const std::vector<int32_t> & h) { return h.empty(); }), "zero budget");
    }
}

static void test_device_map() {
    auto m = llama_hot_experts_parse_device_map("", 4, 0, 2);
    CHECK(m == std::vector<int32_t>({ 0, 0, 0, 0 }), "empty map");
    m = llama_hot_experts_parse_device_map("1-2:1, 3:0", 4, -1, 2);
    CHECK(m == std::vector<int32_t>({ -1, 1, 1, 0 }), "ranges");
    m = llama_hot_experts_parse_device_map("2-40:1", 4, 0, 2);
    CHECK(m == std::vector<int32_t>({ 0, 0, 1, 1 }), "range past the last layer");
    for (const char * bad : { "1", "1:2", "a:0", "3-1:0", "1-x:0", "1:" }) {
        bool threw = false;
        try {
            llama_hot_experts_parse_device_map(bad, 4, 0, 2);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "bad device map \"%s\" accepted", bad);
    }
}

int main() {
    test_parse();
    test_plan();
    test_device_map();
    test_rerank();
    test_two_pass();
    test_three_pass();
    if (n_failed > 0) {
        fprintf(stderr, "test-hot-experts: %d failure(s)\n", n_failed);
        return 1;
    }
    printf("test-hot-experts: all checks passed\n");
    return 0;
}
