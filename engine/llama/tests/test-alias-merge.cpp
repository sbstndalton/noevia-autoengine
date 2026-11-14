// autoengine (r2-fnalias): LLAMA_ALIAS_MERGE reads two weights that lie back to back in the file as one [a | b]
// weight, so qwen4exp runs one MUL_MAT where it ran two. This checks, per device, that the rows of the merged product
// equal the two separate products bit for bit, on the same input, for the two Flash-Next pairs:
//   hc down + inject: BF16, k 10240, 320 + 4 rows;  ssm alpha + beta: BF16, k 2560, 48 + 48 rows.
// n = 1 (decode) must be bitwise equal; n = 2, 3 (MTP verify) are reported, the head-on gate is the A/A floor.
//   usage: test-alias-merge [-b DEVICE]...   (default: every non-CPU device, else the CPU)

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct pair_case {
    const char * name;
    ggml_type    type;
    int64_t      k;
    int64_t      m_a;
    int64_t      m_b;
};

struct run_result {
    bool   bitwise;
    double max_abs;
};

static run_result run_case(ggml_backend_t backend, const pair_case & c, int64_t n, uint32_t seed) {
    const int64_t m = c.m_a + c.m_b;

    ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * w   = ggml_new_tensor_2d(ctx, c.type, c.k, m);
    ggml_tensor * w_a = ggml_new_tensor_2d(ctx, c.type, c.k, c.m_a);
    ggml_tensor * w_b = ggml_new_tensor_2d(ctx, c.type, c.k, c.m_b);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, n);

    ggml_tensor * y   = ggml_mul_mat(ctx, w,   x);
    ggml_tensor * y_a = ggml_mul_mat(ctx, w_a, x);
    ggml_tensor * y_b = ggml_mul_mat(ctx, w_b, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    // the same bytes in both layouts: w = [w_a rows | w_b rows], as in the file
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> wf(c.k * m);
    for (auto & v : wf) { v = dist(rng); }
    std::vector<uint8_t> wq(ggml_row_size(c.type, c.k) * m);
    ggml_quantize_chunk(c.type, wf.data(), wq.data(), 0, m, c.k, nullptr);
    const size_t bytes_a = ggml_row_size(c.type, c.k) * c.m_a;
    ggml_backend_tensor_set(w,   wq.data(),           0, wq.size());
    ggml_backend_tensor_set(w_a, wq.data(),           0, bytes_a);
    ggml_backend_tensor_set(w_b, wq.data() + bytes_a, 0, wq.size() - bytes_a);

    std::vector<float> xf(c.k * n);
    for (auto & v : xf) { v = dist(rng) * 20.0f; }
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    // separate graphs, as the model's merged and separate paths are separate graphs
    ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, y);
    ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, y_a);
    ggml_build_forward_expand(g2, y_b);
    if (ggml_backend_graph_compute(backend, g1) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(backend, g2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(1);
    }

    std::vector<float> r(m * n), r_a(c.m_a * n), r_b(c.m_b * n);
    ggml_backend_tensor_get(y,   r.data(),   0, r.size()   * sizeof(float));
    ggml_backend_tensor_get(y_a, r_a.data(), 0, r_a.size() * sizeof(float));
    ggml_backend_tensor_get(y_b, r_b.data(), 0, r_b.size() * sizeof(float));

    run_result res = { true, 0.0 };
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            const float merged = r[j * m + i];
            const float sep    = i < c.m_a ? r_a[j * c.m_a + i] : r_b[j * c.m_b + (i - c.m_a)];
            if (memcmp(&merged, &sep, sizeof(float)) != 0) {
                res.bitwise = false;
            }
            res.max_abs = std::max(res.max_abs, (double) std::fabs(merged - sep));
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main(int argc, char ** argv) {
    std::vector<std::string> wanted;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            wanted.push_back(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [-b DEVICE]...\n", argv[0]);
            return 2;
        }
    }

    ggml_backend_load_all();

    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const std::string name = ggml_backend_dev_name(dev);
        if (wanted.empty() ? ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU
                           : std::find(wanted.begin(), wanted.end(), name) != wanted.end()) {
            devs.push_back(dev);
        }
    }
    if (devs.empty() && wanted.empty()) {
        devs.push_back(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    }
    if (devs.empty()) {
        fprintf(stderr, "no matching device\n");
        return 2;
    }

    const pair_case cases[] = {
        { "hc_down+inject", GGML_TYPE_BF16, 10240, 320, 4  },
        { "ssm_alpha+beta", GGML_TYPE_BF16, 2560,  48,  48 },
    };

    int n_failed = 0;
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "%s: init failed\n", ggml_backend_dev_name(dev));
            return 1;
        }
        for (const auto & c : cases) {
            for (int64_t n = 1; n <= 3; ++n) {
                for (uint32_t seed = 1; seed <= 3; ++seed) {
                    const run_result r = run_case(backend, c, n, seed);
                    const bool gated = n == 1;
                    const bool ok = !gated || r.bitwise;
                    n_failed += ok ? 0 : 1;
                    printf("%s %s m=%lld vs %lld+%lld k=%lld n=%lld seed=%u: %s max_abs=%.3g%s\n",
                            ggml_backend_dev_name(dev), c.name, (long long) (c.m_a + c.m_b), (long long) c.m_a,
                            (long long) c.m_b, (long long) c.k, (long long) n, seed,
                            r.bitwise ? "BITWISE" : "DIFFERS", r.max_abs, gated ? (ok ? " OK" : " FAIL") : " (report)");
                }
            }
        }
        ggml_backend_free(backend);
    }

    printf("%s\n", n_failed == 0 ? "ALL OK" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
