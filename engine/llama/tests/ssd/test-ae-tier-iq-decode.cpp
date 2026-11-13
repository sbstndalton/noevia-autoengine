// SPDX-License-Identifier: Apache-2.0
// autoengine, 2026: model-free check of the SYCL VRAM expert tier's decode engine (ggml-sycl/ssd/decode-engine.cpp).
// For every format engine_supports() accepts, random up/gate/down experts are quantized on the host (synthetic data
// only), placed in device arena slots as the tier places them (roles at 0, role_bytes[0], role_bytes[0]+role_bytes[1],
// each padded to 4 KiB; slot = block + index * stride; two blocks; unused bytes 0xFF so a misaddressed read shows), and
// the engine's down rows are compared with the host float reference of SSD_SYCL_TIER_VERIFY (sycl-tier.cpp
// verify_hits: dequantized weights, activations rounded through Q8_0, double accumulation). That reference is a member
// of the tier class, so its few lines are replicated here (reference_rows).
//   test-ae-tier-iq-decode [--shape NAME:LATENT:HIDDEN]... [--type TYPE]... [--threads N] [--max-rel X]
// (--type: only formats whose up/gate and down types are both listed)
// Prints one RESULT line per (shape, format, device, stride, case) and a SUMMARY line per format; exit 1 on any FAIL.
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

// One expert's slot image (role_bytes padding zeroed, as the pack pads) and its reference down rows per input row.
struct expert {
    std::vector<char> slot;
    std::vector<float> u, g; // [n_rows][hidden]: up and gate products of the Q8_0-rounded rows
};

// The verify_hits reference (sycl-tier.cpp) for every input row of one expert: [n_rows][latent].
std::vector<float> reference_rows(const expert & e, const shape & s, const format & f, const size_t role[3],
                                  const kimi_vram_activation & a) {
    const auto * td = ggml_get_type_traits(f.down);
    const size_t row_dn = ggml_row_size(f.down, s.hidden);
    const char * down_b = e.slot.data() + role[0] + role[1];
    std::vector<float> act(size_t(n_rows) * s.hidden), actq(act.size()), tmp(size_t(s.hidden)), out(size_t(n_rows) * s.latent);
    for (int r = 0; r < n_rows; ++r) {
        for (int j = 0; j < s.hidden; ++j) {
            const size_t k = size_t(r) * s.hidden + j;
            act[k] = activate_ref(e.u[k], e.g[k], a);
        }
        q8_0_round(act.data() + size_t(r) * s.hidden, actq.data() + size_t(r) * s.hidden, s.hidden);
    }
    for (int i = 0; i < s.latent; ++i) {
        td->to_float(down_b + size_t(i) * row_dn, tmp.data(), s.hidden);
        for (int r = 0; r < n_rows; ++r) {
            const float * aq = actq.data() + size_t(r) * s.hidden;
            double v = 0;
            for (int k = 0; k < s.hidden; ++k) { v += double(tmp[size_t(k)]) * aq[k]; }
            out[size_t(r) * s.latent + i] = float(v);
        }
    }
    return out;
}

struct stats { double rel = 0, max_abs = 0; bool finite = true; };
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
    st.rel = ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    if (!st.finite || std::isnan(st.rel)) { st.rel = INFINITY; }
    return st;
}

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
            e.slot.assign(bytes, 0);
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
            for (int which = 0; which < 2; ++which) {
                const char * base = e.slot.data() + (which ? role[0] : 0);
                std::vector<float> & dst = which ? e.g : e.u;
                for (int j = 0; j < s.hidden; ++j) {
                    tw->to_float(base + size_t(j) * row_up, tmp.data(), s.latent);
                    for (int r = 0; r < n_rows; ++r) {
                        const float * xq = rows_q.data() + size_t(r) * s.latent;
                        double acc = 0;
                        for (int k = 0; k < s.latent; ++k) { acc += double(tmp[size_t(k)]) * xq[k]; }
                        dst[size_t(r) * s.hidden + j] = float(acc);
                    }
                }
            }
        }
    }
    const kimi_vram_activation swiglu{ KIMI_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
    const kimi_vram_activation clamp{ KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP, 0.0f, 0.0f, 1.5f };
    std::vector<std::vector<float>> ref_sw(n_experts), ref_cl(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        ref_sw[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, swiglu);
        ref_cl[size_t(e)] = reference_rows(ex[size_t(e)], s, f, role, clamp);
    }

    // placement: expert -> (block, index); block 0 has 5 slots, block 1 has 3
    const int blk_slots[2] = { 5, 3 };
    const int place_blk[n_experts] = { 0, 0, 1, 1 }, place_idx[n_experts] = { 3, 1, 2, 0 };
    double worst = 0;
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
                const bool ok = err.empty() && st.rel <= g_max_rel;
                std::printf("RESULT shape=%s latent=%d hidden=%d fmt=%s kernel=%s/%s dev=%zu stride=%s case=%s rel=%.3e max_abs=%.3e status=%s%s%s\n",
                    s.name.c_str(), s.latent, s.hidden, fname.c_str(), ssd_sycl::engine_kernel(f.up), ssd_sycl::engine_kernel(f.down),
                    di, sname, cname, st.rel, st.max_abs, ok ? "OK" : "FAIL", err.empty() ? "" : " error=", err.c_str());
                std::fflush(stdout);
                if (ok) { ++g_ok; worst = std::max(worst, st.rel); } else { ++g_fail; any_fail = true; worst = INFINITY; }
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
                            const stats one = compare(eng.host_rows() + h * s.latent, R[size_t(c.experts[h])].data(), s.latent);
                            if (one.rel > st.rel || !std::isfinite(one.rel)) { st.rel = one.rel; }
                            st.max_abs = std::max(st.max_abs, one.max_abs);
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
                        const stats one = compare(meng.host_rows() + size_t(i) * s.latent,
                                                  ref_sw[size_t(pe[i])].data() + size_t(pr[i]) * s.latent, s.latent);
                        if (one.rel > st.rel || !std::isfinite(one.rel)) { st.rel = one.rel; }
                        st.max_abs = std::max(st.max_abs, one.max_abs);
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
    std::printf("SUMMARY shape=%s fmt=%s up_gate_kernel=%s down_kernel=%s worst_rel=%.3e status=%s\n", s.name.c_str(),
        fname.c_str(), ssd_sycl::engine_kernel(f.up), ssd_sycl::engine_kernel(f.down), worst, any_fail ? "FAIL" : "OK");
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
    std::printf("TOTAL ok=%d fail=%d skip=%d missing=%d max_rel=%.1e\n", g_ok, g_fail, g_skip, missing, g_max_rel);
    return g_fail || missing || (!only.empty() && g_skip) ? 1 : 0;
}
