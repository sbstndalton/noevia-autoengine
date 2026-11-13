// SPDX-License-Identifier: Apache-2.0
// autoengine, 2026: model-free check of the SYCL VRAM expert tier's decode engine (ggml-sycl/ssd/decode-engine.cpp).
// For every format engine_supports() accepts, random up/gate/down experts are quantized on the host (synthetic data
// only), placed in device arena slots as the tier places them (roles at 0, role_bytes[0], role_bytes[0]+role_bytes[1],
// each padded to 4 KiB; slot = block + index * stride; two blocks; padding and unused bytes 0xFF so a read outside
// the payload shows), and
// the engine's down rows are compared with the host float reference of SSD_SYCL_TIER_VERIFY (sycl-tier.cpp
// verify_hits: dequantized weights, activations rounded through Q8_0, double accumulation). That reference is a member
// of the tier class, so its few lines are replicated here (reference_rows).
//   test-ae-tier-iq-decode [--shape NAME:LATENT:HIDDEN]... [--type TYPE]... [--threads N] [--max-rel X] [--max-rel-q81 X]
// (--type: only formats whose up/gate and down types are both listed)
// Prints one RESULT line per (shape, format, device, stride, case) and a SUMMARY line per format; exit 1 on any FAIL.
// Formats with a q8_1 sum term (Q2_0, Q4_0: see sum_coeff) are judged against a q8_1-emulating reference as well.
#include "ggml.h"
#include "ggml-sycl/ssd/decode-engine.h"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <thread>
#include <vector>

namespace {

struct shape { std::string name; int latent, hidden; };
struct format { ggml_type up, down; };

constexpr int n_experts = 4, n_rows = 3;
double g_max_rel = 1e-2;
int g_threads = 8;

size_t round4k(size_t b) { return (b + 4095) & ~size_t(4095); }

bool is_iq(ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
        default: return false;
    }
}

// rows x cols floats -> `type` at dst, rows split over threads (ggml_quantize_chunk takes whole rows; its `start`
// is an element offset: first row * cols)
void quantize(ggml_type type, const float * src, char * dst, int64_t rows, int64_t cols, const float * imatrix) {
    ggml_quantize_init(type);
    const int nth = std::max<int>(1, std::min<int64_t>(g_threads, rows));
    std::vector<std::thread> th;
    const int64_t per = (rows + nth - 1) / nth;
    for (int t = 0; t < nth; ++t) {
        const int64_t r0 = t * per, n = std::min(per, rows - r0);
        if (n <= 0) { break; }
        th.emplace_back([=] { ggml_quantize_chunk(type, src, dst, r0 * cols, n, cols, imatrix); });
    }
    for (auto & x : th) { x.join(); }
}

// sycl-tier.cpp activate_ref
float activate_ref(float u, float g, const kimi_vram_activation & a) {
    if (a.kind == KIMI_VRAM_ACTIVATION_SWIGLU) { return g / (1.0f + std::exp(-g)) * u; }
    if (a.kind == KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP) {
        const float gc = std::min(g, a.swiglu_limit), uc = std::max(std::min(u, a.swiglu_limit), -a.swiglu_limit);
        return gc / (1.0f + std::exp(-gc)) * uc;
    }
    const float act = (a.situ_beta * std::tanh(g / a.situ_beta)) / (1.0f + std::exp(-g));
    const float uu = a.situ_linear_beta > 0.0f ? a.situ_linear_beta * std::tanh(u / a.situ_linear_beta) : u;
    return act * uu;
}

void q8_0_round(const float * x, float * out, int n) {
    const auto * tq = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<char> q8(ggml_row_size(GGML_TYPE_Q8_0, n));
    tq->from_float_ref(x, q8.data(), n);
    tq->to_float(q8.data(), out, n);
}

// Zero-point formats whose ggml-sycl vec_dot (vecdotq.hpp) takes the activation term from the q8_1 block's ds.y: the
// fp16 sum of the block's RAW floats (quantize.hpp quantize_q8_1_impl), not of the rounded values. Weight w = d*q - c
// per 32 activations; the kernel returns exact + c * (sum(xq) - fp16(sum(x))) per 32-block. Q2_0: w = d*(q-1), c = d
// (one d per 64); Q4_0: w = d*(q-8), c = 8d. The K and IQ kernels use only the q8 integers (no such term).
float sum_coeff(ggml_type t, const char * row, int b32) {
    if (t == GGML_TYPE_Q2_0) { return ggml_fp16_to_fp32(*(const ggml_fp16_t *) (row + size_t(b32 / 2) * ggml_type_size(t))); }
    if (t == GGML_TYPE_Q4_0) { return 8.0f * ggml_fp16_to_fp32(*(const ggml_fp16_t *) (row + size_t(b32) * ggml_type_size(t))); }
    return 0.0f;
}
bool has_sum_term(ggml_type t) { return t == GGML_TYPE_Q2_0 || t == GGML_TYPE_Q4_0; }
// what the q8_1 path adds to one row's exact product with the rounded activations xq of the raw activations x
double q81_correction(ggml_type t, const char * row, const float * x, const float * xq, int n) {
    if (!has_sum_term(t)) { return 0.0; }
    double corr = 0;
    for (int b = 0; b < n / 32; ++b) {
        float sx = 0, sq = 0;
        for (int k = 0; k < 32; ++k) { sx += x[b * 32 + k]; sq += xq[b * 32 + k]; }
        corr += double(sum_coeff(t, row, b)) * (double(sq) - double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(sx))));
    }
    return corr;
}

// One expert's slot image (role padding 0xFF, see run_format) and its up/gate products per input row.
struct expert {
    std::vector<char> slot;
    std::vector<float> u, g;   // [n_rows][hidden]: of the Q8_0-rounded rows (the SSD_SYCL_TIER_VERIFY reference)
    std::vector<float> u1, g1; // the same with the q8_1 sum term of the kernel (q81_correction; == u, g if none)
};

// The verify_hits reference (sycl-tier.cpp) for every input row of one expert: [n_rows][latent].
// q81: the q8_1-emulating variant (up/gate from u1/g1, down with q81_correction).
std::vector<float> reference_rows(const expert & e, const shape & s, const format & f, const size_t role[3],
                                  const kimi_vram_activation & a, bool q81 = false) {
    const auto * td = ggml_get_type_traits(f.down);
    const size_t row_dn = ggml_row_size(f.down, s.hidden);
    const char * down_b = e.slot.data() + role[0] + role[1];
    std::vector<float> act(size_t(n_rows) * s.hidden), actq(act.size()), tmp(size_t(s.hidden)), out(size_t(n_rows) * s.latent);
    for (int r = 0; r < n_rows; ++r) {
        for (int j = 0; j < s.hidden; ++j) {
            const size_t k = size_t(r) * s.hidden + j;
            act[k] = q81 ? activate_ref(e.u1[k], e.g1[k], a) : activate_ref(e.u[k], e.g[k], a);
        }
        q8_0_round(act.data() + size_t(r) * s.hidden, actq.data() + size_t(r) * s.hidden, s.hidden);
    }
    for (int i = 0; i < s.latent; ++i) {
        td->to_float(down_b + size_t(i) * row_dn, tmp.data(), s.hidden);
        for (int r = 0; r < n_rows; ++r) {
            const float * aq = actq.data() + size_t(r) * s.hidden;
            double v = 0;
            for (int k = 0; k < s.hidden; ++k) { v += double(tmp[size_t(k)]) * aq[k]; }
            if (q81) { v += q81_correction(f.down, down_b + size_t(i) * row_dn, act.data() + size_t(r) * s.hidden, aq, s.hidden); }
            out[size_t(r) * s.latent + i] = float(v);
        }
    }
    return out;
}

struct stats { double rel = 0, max_abs = 0, rel_q81 = 0; bool finite = true; };
stats compare(const float * gpu, const float * ref, int n) {
    stats st;
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(gpu[i])) { st.finite = false; }
        const double d = double(gpu[i]) - double(ref[i]);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        err2 += d * d;
        ref2 += double(ref[i]) * ref[i];
    }
    st.rel = ref2 > 1e-30 ? std::sqrt(err2 / ref2) : std::sqrt(err2); // a ~zero reference: absolute L2
    if (!st.finite || std::isnan(st.rel)) { st.rel = INFINITY; }
    return st;
}

// Tolerances. Plain (rel vs the verify reference): g_max_rel. A format with a q8_1 sum term in a role (has_sum_term)
// differs from the rounded-activation reference by the kernel's raw-sum approximation itself (0042-0419: Q2_0 2-5e-2
// with every IQ path at ~1e-7), so it is judged against the q8_1-emulating reference (rel_q81 <= g_max_rel_q81) and
// only capped on the plain one (rel <= g_sum_cap).
double g_max_rel_q81 = 1e-3, g_sum_cap = 1e-1;
int g_fail = 0, g_ok = 0, g_skip = 0;
std::vector<int> g_tested; // types that were up/gate or down of a format that ran

// One (shape, format): quantize the experts once, then every device and stride runs every case.
void run_format(const shape & s, const format & f, const std::vector<sycl::device> & devices) {
    const std::string fname = std::string(ggml_type_name(f.up)) + "/" + ggml_type_name(f.down);
    const auto * tw = ggml_get_type_traits(f.up);
    const auto * td = ggml_get_type_traits(f.down);
    if (!ssd_sycl::engine_supports(f.up) || !ssd_sycl::engine_supports(f.down) || !tw->to_float || !td->to_float ||
            s.latent % ggml_blck_size(f.up) || s.hidden % ggml_blck_size(f.down)) {
        std::printf("SKIP shape=%s fmt=%s reason=unsupported_or_geometry\n", s.name.c_str(), fname.c_str());
        ++g_skip;
        return;
    }
    g_tested.push_back(f.up);
    g_tested.push_back(f.down);
    size_t role[3];
    role[0] = role[1] = round4k(ggml_row_size(f.up, s.latent) * size_t(s.hidden));
    role[2] = round4k(ggml_row_size(f.down, s.hidden) * size_t(s.latent));
    const size_t bytes = role[0] + role[1] + role[2];

    // synthetic data: fixed seed per (shape, format)
    std::mt19937 rng(uint32_t(1234567u + 7919u * f.up + 104729u * f.down + 31u * s.latent + s.hidden));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    std::vector<float> imat_up(size_t(s.latent)), imat_dn(size_t(s.hidden));
    for (auto & v : imat_up) { v = ud(rng); }
    for (auto & v : imat_dn) { v = ud(rng); }
    std::vector<float> rows(size_t(n_rows) * s.latent), rows_q(rows.size());
    for (auto & v : rows) { v = nd(rng); }
    for (int r = 0; r < n_rows; ++r) { q8_0_round(rows.data() + size_t(r) * s.latent, rows_q.data() + size_t(r) * s.latent, s.latent); }

    std::vector<expert> ex(n_experts);
    {
        std::vector<float> w(size_t(s.latent) * s.hidden);
        const float su = 1.0f / std::sqrt(float(s.latent)), sd = 1.0f / std::sqrt(float(s.hidden));
        std::vector<float> tmp(size_t(std::max(s.latent, s.hidden)));
        const size_t row_up = ggml_row_size(f.up, s.latent);
        for (auto & e : ex) {
            // 0xFF padding: the tier uploads only each role's payload (sycl-tier.cpp upload_roles), so a slot's padding
            // holds stale bytes; a kernel that reads past rows x row size shows up as a FAIL here.
            e.slot.assign(bytes, char(0xFF));
            for (int role_i = 0; role_i < 3; ++role_i) {
                const bool dn = role_i == 2;
                for (auto & v : w) { v = nd(rng) * (dn ? sd : su); }
                const size_t off = role_i == 0 ? 0 : role_i == 1 ? role[0] : role[0] + role[1];
                if (dn) { quantize(f.down, w.data(), e.slot.data() + off, s.latent, s.hidden, imat_dn.data()); }
                else    { quantize(f.up, w.data(), e.slot.data() + off, s.hidden, s.latent, imat_up.data()); }
            }
            // up/gate products of the rounded rows (sycl-tier.cpp verify_hits, first half)
            e.u.assign(size_t(n_rows) * s.hidden, 0.0f);
            e.g.assign(size_t(n_rows) * s.hidden, 0.0f);
            e.u1 = e.u; e.g1 = e.g;
            for (int which = 0; which < 2; ++which) {
                const char * base = e.slot.data() + (which ? role[0] : 0);
                std::vector<float> & dst = which ? e.g : e.u;
                std::vector<float> & dst1 = which ? e.g1 : e.u1;
                for (int j = 0; j < s.hidden; ++j) {
                    tw->to_float(base + size_t(j) * row_up, tmp.data(), s.latent);
                    for (int r = 0; r < n_rows; ++r) {
                        const float * xq = rows_q.data() + size_t(r) * s.latent;
                        double acc = 0;
                        for (int k = 0; k < s.latent; ++k) { acc += double(tmp[size_t(k)]) * xq[k]; }
                        dst[size_t(r) * s.hidden + j] = float(acc);
                        dst1[size_t(r) * s.hidden + j] = float(acc + q81_correction(f.up, base + size_t(j) * row_up,
                            rows.data() + size_t(r) * s.latent, xq, s.latent));
                    }
                }
            }
        }
    }
    const kimi_vram_activation swiglu{ KIMI_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
    const kimi_vram_activation clamp{ KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP, 0.0f, 0.0f, 1.5f };
    std::vector<std::vector<float>> ref_sw(n_experts), ref_cl(n_experts), ref1_sw(n_experts), ref1_cl(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        ref_sw[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, swiglu);
        ref_cl[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, clamp);
        ref1_sw[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, swiglu, true);
        ref1_cl[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, clamp, true);
    }
    const bool sum_term = has_sum_term(f.up) || has_sum_term(f.down);
    // one hit: worst of plain and q8_1-emulated errors into st
    auto fold = [&](stats & st, const float * gpu, const float * r0, const float * r1) {
        const stats a = compare(gpu, r0, s.latent), b = compare(gpu, r1, s.latent);
        if (a.rel > st.rel || !std::isfinite(a.rel)) { st.rel = a.rel; }
        if (b.rel > st.rel_q81 || !std::isfinite(b.rel)) { st.rel_q81 = b.rel; }
        st.max_abs = std::max(st.max_abs, a.max_abs);
    };

    // placement: expert -> (block, index); block 0 has 5 slots, block 1 has 3
    const int blk_slots[2] = { 5, 3 };
    const int place_blk[n_experts] = { 0, 0, 1, 1 }, place_idx[n_experts] = { 3, 1, 2, 0 };
    double worst = 0, worst_q81 = 0;
    bool any_fail = false;
    for (size_t di = 0; di < devices.size(); ++di) {
        for (int mixed = 0; mixed < 2; ++mixed) {
            // exact: one format (stride = its bytes); mixed: a larger format of another layer sets the stride
            const size_t stride = mixed ? bytes + 15 * 4096 : bytes;
            const char * sname = mixed ? "mixed" : "exact";
            std::string async_error;
            sycl::queue q(devices[di], [&](sycl::exception_list l) {
                for (auto & x : l) { try { std::rethrow_exception(x); } catch (const std::exception & e) { async_error += e.what(); } }
            }, sycl::property_list{ sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() });
            char * blk[2] = { nullptr, nullptr };
            auto report = [&](const char * cname, const stats & st, const std::string & err) {
                const bool ok = err.empty() && (sum_term ? st.rel_q81 <= g_max_rel_q81 && st.rel <= g_sum_cap : st.rel <= g_max_rel);
                std::printf("RESULT shape=%s latent=%d hidden=%d fmt=%s kernel=%s/%s dev=%zu stride=%s case=%s rel=%.3e rel_q81=%.3e max_abs=%.3e tol=%s status=%s%s%s\n",
                    s.name.c_str(), s.latent, s.hidden, fname.c_str(), ssd_sycl::engine_kernel(f.up), ssd_sycl::engine_kernel(f.down),
                    di, sname, cname, st.rel, st.rel_q81, st.max_abs, sum_term ? "q81" : "plain", ok ? "OK" : "FAIL",
                    err.empty() ? "" : " error=", err.c_str());
                std::fflush(stdout);
                // worst_* are measured errors (an error case has none: it counts as a failure only)
                if (err.empty()) { worst = std::max(worst, st.rel); worst_q81 = std::max(worst_q81, st.rel_q81); }
                if (ok) { ++g_ok; } else { ++g_fail; any_fail = true; }
            };
            try {
                for (int b = 0; b < 2; ++b) {
                    blk[b] = sycl::malloc_device<char>(stride * size_t(blk_slots[b]), q);
                    if (!blk[b]) { throw std::runtime_error("device block allocation failed"); }
                    q.memset(blk[b], 0xFF, stride * size_t(blk_slots[b]));
                }
                for (int e = 0; e < n_experts; ++e) {
                    q.memcpy(blk[place_blk[e]] + size_t(place_idx[e]) * stride, ex[size_t(e)].slot.data(), bytes);
                }
                q.wait_and_throw();
                auto ref = [&](int e) { return ssd_sycl::expert_ref{ blk[place_blk[e]], place_idx[e] }; };

                ssd_sycl::decode_engine eng(&q, s.latent, s.hidden, 16, f.up, f.down, stride, role);
                struct single_case { const char * name; std::vector<int> experts; bool clamp; };
                const single_case cases[] = {
                    { "hits1", { 0 }, false }, { "hits2", { 0, 1 }, false }, { "hits3", { 1, 0, 2 }, false },
                    { "hits4", { 0, 1, 2, 3 }, false }, { "hits4_interleaved", { 0, 2, 1, 3 }, false },
                    { "hits4_clamp", { 3, 2, 1, 0 }, true },
                };
                for (const auto & c : cases) {
                    std::string err;
                    stats st;
                    try {
                        std::vector<ssd_sycl::expert_ref> refs;
                        for (int e : c.experts) { refs.push_back(ref(e)); }
                        sycl::event start, end;
                        eng.launch(refs.data(), int(refs.size()), rows.data(), size_t(s.latent) * sizeof(float),
                                   c.clamp ? clamp : swiglu, start, end);
                        end.wait();
                        q.wait_and_throw();
                        if (!async_error.empty()) { throw std::runtime_error("async: " + async_error); }
                        for (size_t h = 0; h < c.experts.size(); ++h) {
                            const auto & R = c.clamp ? ref_cl : ref_sw;
                            const auto & R1 = c.clamp ? ref1_cl : ref1_sw;
                            fold(st, eng.host_rows() + h * s.latent, R[size_t(c.experts[h])].data(), R1[size_t(c.experts[h])].data());
                        }
                    } catch (const std::exception & x) { err = x.what(); }
                    report(c.name, st, err);
                }

                // VBATCH.md step 4/5: the multi-row lane (launch_rows), each hit its own token row
                std::string err;
                stats st;
                try {
                    ssd_sycl::decode_engine meng(&q, s.latent, s.hidden, 32, f.up, f.down, stride, role, true);
                    const int pe[] = { 0, 1, 2, 3, 0, 2 }, pr[] = { 0, 0, 1, 2, 2, 0 };
                    const int count = 6;
                    std::vector<ssd_sycl::expert_ref> refs;
                    std::vector<int32_t> row_of;
                    for (int i = 0; i < count; ++i) { refs.push_back(ref(pe[i])); row_of.push_back(pr[i]); }
                    sycl::event start, end;
                    meng.launch_rows(refs.data(), row_of.data(), count, rows.data(), size_t(s.latent), n_rows, swiglu, start, end);
                    end.wait();
                    q.wait_and_throw();
                    if (!async_error.empty()) { throw std::runtime_error("async: " + async_error); }
                    for (int i = 0; i < count; ++i) {
                        fold(st, meng.host_rows() + size_t(i) * s.latent, ref_sw[size_t(pe[i])].data() + size_t(pr[i]) * s.latent,
                             ref1_sw[size_t(pe[i])].data() + size_t(pr[i]) * s.latent);
                    }
                } catch (const std::exception & x) { err = x.what(); }
                report("rows6", st, err);
            } catch (const std::exception & x) {
                report("setup", stats{}, x.what());
            }
            try { q.wait(); } catch (...) {}
            for (char * b : blk) { if (b) { sycl::free(b, q); } }
        }
    }
    std::printf("SUMMARY shape=%s fmt=%s up_gate_kernel=%s down_kernel=%s worst_rel=%.3e worst_rel_q81=%.3e tol=%s status=%s\n",
        s.name.c_str(), fname.c_str(), ssd_sycl::engine_kernel(f.up), ssd_sycl::engine_kernel(f.down), worst, worst_q81,
        sum_term ? "q81" : "plain", any_fail ? "FAIL" : "OK");
    std::fflush(stdout);
}

// formats of a shape: every engine format as up/gate, down the same type where `hidden` takes its blocks, else the
// 32-wide fallback llama.cpp's quantizer picks (IQ4_NL for IQ, Q5_1 otherwise, as in the Qwen3.8-Flash-Next GGUFs);
// plus mixed pairs seen in IQ/UD quants.
std::vector<format> formats_for(const shape & s, const std::vector<ggml_type> & only) {
    std::vector<format> out;
    auto add = [&](ggml_type u, ggml_type d) {
        // --type: both roles' types must be listed
        if (!only.empty() && (std::find(only.begin(), only.end(), u) == only.end() ||
                std::find(only.begin(), only.end(), d) == only.end())) { return; }
        for (const auto & x : out) { if (x.up == u && x.down == d) { return; } }
        out.push_back({ u, d });
    };
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const ggml_type u = ggml_type(t);
        if (!ssd_sycl::engine_supports(t) || ggml_blck_size(u) <= 0 || s.latent % ggml_blck_size(u)) { continue; }
        if (s.hidden % ggml_blck_size(u) == 0) { add(u, u); }
        else { add(u, is_iq(u) ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q5_1); }
    }
    const format extra[] = {
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS }, { GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K }, { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL }, { GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL }, { GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL },
        { GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL }, { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_1 },
        { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, { GGML_TYPE_IQ3_XXS, GGML_TYPE_Q8_0 },
        // Flash-Next GSQ-RCO IQ3_XXS: Q2_0 down experts in 30 of 48 layers
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0 }, { GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0 }, { GGML_TYPE_IQ2_XS, GGML_TYPE_Q2_0 },
        { GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0 }, { GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_0 },
    };
    for (const auto & x : extra) {
        if (s.latent % ggml_blck_size(x.up) == 0 && s.hidden % ggml_blck_size(x.down) == 0) { add(x.up, x.down); }
    }
    return out;
}

ggml_type type_by_name(const std::string & n) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name(ggml_type(t));
        if (name && strcasecmp(name, n.c_str()) == 0) { return ggml_type(t); }
    }
    throw std::runtime_error("unknown type " + n);
}

} // namespace

int main(int argc, char ** argv) {
    std::vector<shape> shapes;
    std::vector<ggml_type> only;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (i + 1 >= argc) { throw std::runtime_error("missing value for " + a); }
            const std::string v = argv[++i];
            if (a == "--shape") {
                const size_t p1 = v.find(':'), p2 = v.find(':', p1 + 1);
                if (p1 == std::string::npos || p2 == std::string::npos) { throw std::runtime_error("--shape NAME:LATENT:HIDDEN"); }
                shapes.push_back({ v.substr(0, p1), std::stoi(v.substr(p1 + 1, p2 - p1 - 1)), std::stoi(v.substr(p2 + 1)) });
            } else if (a == "--type") { only.push_back(type_by_name(v)); }
            else if (a == "--threads") { g_threads = std::max(1, std::stoi(v)); }
            else if (a == "--max-rel") { g_max_rel = std::stod(v); }
            else if (a == "--max-rel-q81") { g_max_rel_q81 = std::stod(v); }
            else { throw std::runtime_error("unknown option " + a); }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-ae-tier-iq-decode: %s\n", e.what());
        return 2;
    }
    if (shapes.empty()) { shapes = { { "qwen3.8-flash-next", 2560, 640 }, { "deepseek-v4-flash-like", 4096, 2048 } }; }
    std::vector<sycl::device> devices;
    for (const auto & d : sycl::device::get_devices(sycl::info::device_type::gpu)) { devices.push_back(d); }
    if (devices.empty()) { std::fprintf(stderr, "test-ae-tier-iq-decode: no SYCL GPU\n"); return 77; }
    for (size_t i = 0; i < devices.size(); ++i) {
        std::printf("DEVICE %zu %s backend=%d\n", i, devices[i].get_info<sycl::info::device::name>().c_str(),
            int(devices[i].get_backend()));
    }
    for (const auto & s : shapes) {
        for (const auto & f : formats_for(s, only)) { run_format(s, f, devices); }
    }
    // a requested type that no format ran (or a skipped format under --type) is a failure, not a pass
    int missing = 0;
    for (ggml_type t : only) {
        if (std::find(g_tested.begin(), g_tested.end(), int(t)) == g_tested.end()) {
            std::printf("MISSING type=%s (no format ran)\n", ggml_type_name(t));
            ++missing;
        }
    }
    std::printf("TOTAL ok=%d fail=%d skip=%d missing=%d max_rel=%.1e max_rel_q81=%.1e sum_cap=%.1e\n", g_ok, g_fail, g_skip,
        missing, g_max_rel, g_max_rel_q81, g_sum_cap);
    return g_fail || missing || (!only.empty() && g_skip) ? 1 : 0;
}
