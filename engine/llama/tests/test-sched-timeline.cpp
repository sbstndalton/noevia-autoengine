// GGML_SCHED_TIMELINE (ggml-backend.cpp): a CPU graph split between the CPU backend and a fake device (the CPU backend
// behind a non-host buffer type, so the scheduler copies every hand-off). Checks that the summary line's categories sum to
// the pass wall within 2 %, that the rows buckets and the per-split medians are printed, and that the outputs are bitwise
// equal with the switch at 0 and at 1.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

// fake device: host memory the CPU backend does not accept as its own, computed by an inner CPU backend

static ggml_backend_t g_inner = NULL;

static void   fake_buf_free(ggml_backend_buffer_t buf)             { free(buf->context); }
static void * fake_buf_base(ggml_backend_buffer_t buf)             { return buf->context; }
static void   fake_buf_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t size) { memset((char *) t->data + off, v, size); }
static void   fake_buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t size) { memcpy((char *) t->data + off, data, size); }
static void   fake_buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t size) { memcpy(data, (const char *) t->data + off, size); }
static void   fake_buf_clear(ggml_backend_buffer_t buf, uint8_t v) { memset(buf->context, v, buf->size); }

static const char * fake_buft_name(ggml_backend_buffer_type_t) { return "FAKE"; }
static size_t fake_buft_align(ggml_backend_buffer_type_t)      { return 64; }
static size_t fake_buft_max(ggml_backend_buffer_type_t)        { return SIZE_MAX; }
static bool   fake_buft_is_host(ggml_backend_buffer_type_t)    { return false; }
static ggml_backend_buffer_t fake_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = fake_buf_free;
    iface.get_base      = fake_buf_base;
    iface.memset_tensor = fake_buf_memset;
    iface.set_tensor    = fake_buf_set;
    iface.get_tensor    = fake_buf_get;
    iface.clear         = fake_buf_clear;
    void * data = aligned_alloc(64, ((size + 63)/64)*64 + 64);
    return ggml_backend_buffer_init(buft, iface, data, size);
}

static ggml_backend_device        g_fake_dev;
static ggml_backend_buffer_type   g_fake_buft;
static ggml_backend               g_fake_backend;

static const char * fake_dev_name(ggml_backend_dev_t)                          { return "FAKE"; }
static enum ggml_backend_dev_type fake_dev_type(ggml_backend_dev_t)            { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static bool fake_dev_supports_op(ggml_backend_dev_t, const ggml_tensor *)      { return true; }
static bool fake_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &g_fake_buft; }
static ggml_backend_buffer_type_t fake_dev_buft(ggml_backend_dev_t)            { return &g_fake_buft; }
static const char * fake_backend_name(ggml_backend_t)                          { return "FAKE"; }
static enum ggml_status fake_backend_compute(ggml_backend_t, ggml_cgraph * gf) { return ggml_backend_graph_compute(g_inner, gf); }

static ggml_backend_t fake_backend_init(void) {
    g_inner = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g_inner, 2);
    g_fake_dev = {};
    g_fake_dev.iface.get_name        = fake_dev_name;
    g_fake_dev.iface.get_description = fake_dev_name;
    g_fake_dev.iface.get_type        = fake_dev_type;
    g_fake_dev.iface.get_buffer_type = fake_dev_buft;
    g_fake_dev.iface.supports_op     = fake_dev_supports_op;
    g_fake_dev.iface.supports_buft   = fake_dev_supports_buft;
    g_fake_buft = {};
    g_fake_buft.iface.get_name      = fake_buft_name;
    g_fake_buft.iface.alloc_buffer  = fake_buft_alloc;
    g_fake_buft.iface.get_alignment = fake_buft_align;
    g_fake_buft.iface.get_max_size  = fake_buft_max;
    g_fake_buft.iface.is_host       = fake_buft_is_host;
    g_fake_buft.device = &g_fake_dev;
    g_fake_backend = {};
    g_fake_backend.iface.get_name      = fake_backend_name;
    g_fake_backend.iface.graph_compute = fake_backend_compute;
    g_fake_backend.device = &g_fake_dev;
    return &g_fake_backend;
}

// log capture

static std::vector<std::string> g_lines;

static void log_cb(enum ggml_log_level, const char * text, void *) {
    if (strncmp(text, "sched_timeline", 14) == 0) {
        g_lines.emplace_back(text);
    }
}

static std::map<std::string, double> parse_kv(const std::string & line) {
    std::map<std::string, double> kv;
    size_t pos = line.find(' ');
    while (pos != std::string::npos) {
        const size_t start = pos + 1;
        const size_t eq = line.find('=', start);
        pos = line.find(' ', start);
        if (eq == std::string::npos || (pos != std::string::npos && eq > pos)) {
            continue;
        }
        kv[line.substr(start, eq - start)] = atof(line.c_str() + eq + 1);
    }
    return kv;
}

// model: n_layer mat-muls, the even layers' weights on the fake device, the odd ones in host memory (CPU splits)

static const int N_EMBD  = 2048;
static const int N_LAYER = 8;
static const int TL_N_PRINTED = 11; // printed categories, each rounded to 0.1 us

struct model {
    ggml_context * ctx_w = NULL;
    ggml_backend_buffer_t buf_fake = NULL;
    ggml_backend_buffer_t buf_cpu  = NULL;
    std::vector<ggml_tensor *> w;
    ggml_tensor * x = NULL; // host weight-like leaf, the graph's input
};

static void model_init(model & m, ggml_backend_t cpu) {
    ggml_init_params ip = { ggml_tensor_overhead()*(N_LAYER + 1) + 1024, NULL, true };
    m.ctx_w = ggml_init(ip);
    ggml_context * ctx_cpu = ggml_init(ip);
    for (int il = 0; il < N_LAYER; il++) {
        ggml_tensor * t = ggml_new_tensor_2d(il % 2 == 0 ? m.ctx_w : ctx_cpu, GGML_TYPE_F32, N_EMBD, N_EMBD);
        ggml_format_name(t, "w-%d", il);
        m.w.push_back(t);
    }
    m.x = ggml_new_tensor_2d(ctx_cpu, GGML_TYPE_F32, N_EMBD, 3);
    ggml_set_name(m.x, "x");
    m.buf_fake = ggml_backend_alloc_ctx_tensors_from_buft(m.ctx_w, &g_fake_buft);
    m.buf_cpu  = ggml_backend_alloc_ctx_tensors(ctx_cpu, cpu);
    ggml_backend_buffer_set_usage(m.buf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    uint32_t seed = 12345;
    std::vector<float> v(N_EMBD*N_EMBD);
    for (int il = 0; il < N_LAYER; il++) {
        for (auto & f : v) { seed = seed*1664525u + 1013904223u; f = ((seed >> 8)/16777216.0f - 0.5f)*0.06f; }
        ggml_backend_tensor_set(m.w[il], v.data(), 0, ggml_nbytes(m.w[il]));
    }
    for (int i = 0; i < N_EMBD*3; i++) { seed = seed*1664525u + 1013904223u; v[i] = (seed >> 8)/16777216.0f - 0.5f; }
    ggml_backend_tensor_set(m.x, v.data(), 0, ggml_nbytes(m.x));
}

// runs n_pass passes of `rows` rows on a new scheduler, returns the output of the last pass
static std::vector<float> run(model & m, ggml_backend_t fake, ggml_backend_t cpu, int rows, int n_pass) {
    ggml_backend_t backends[2] = { fake, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, NULL, 2, 2048, false, false);

    ggml_init_params ip = { ggml_tensor_overhead()*256 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * cur = ggml_view_2d(ctx, m.x, N_EMBD, rows, m.x->nb[1], 0);
    std::vector<ggml_tensor *> nodes;
    for (int il = 0; il < N_LAYER; il++) {
        cur = ggml_mul_mat(ctx, m.w[il], cur);
        ggml_format_name(cur, "mm-%d", il);
        nodes.push_back(cur);
        cur = ggml_tanh(ctx, cur);
        ggml_format_name(cur, "act-%d", il);
        nodes.push_back(cur);
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    std::vector<float> out(ggml_nelements(cur));
    // split once and reuse the allocated graph, as llama's graph reuse does (a re-split would rewrite the srcs)
    ggml_backend_sched_reset(sched);
    for (size_t i = 0; i < nodes.size(); i++) {
        ggml_backend_sched_set_tensor_backend(sched, nodes[i], (i/2) % 2 == 0 ? fake : cpu);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
    ggml_backend_sched_set_timeline_rows(sched, rows);
    for (int p = 0; p < n_pass; p++) {
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(cur, out.data(), 0, ggml_nbytes(cur));
    }
    CHECK(ggml_backend_sched_get_n_splits(sched) == N_LAYER, "splits %d, expected %d", ggml_backend_sched_get_n_splits(sched), N_LAYER);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return out;
}

int main(void) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    ggml_backend_t fake = fake_backend_init();
    model m;
    model_init(m, cpu);
    ggml_log_set(log_cb, NULL);

    for (int rows : { 1, 3 }) {
        unsetenv("GGML_SCHED_TIMELINE");
        g_lines.clear();
        const std::vector<float> off = run(m, fake, cpu, rows, 3);
        CHECK(g_lines.empty(), "rows %d: %zu timeline lines with the switch off", rows, g_lines.size());

        setenv("GGML_SCHED_TIMELINE", "10", 1);
        g_lines.clear();
        const std::vector<float> on = run(m, fake, cpu, rows, 23);
        CHECK(off.size() == on.size() && memcmp(off.data(), on.data(), off.size()*sizeof(float)) == 0,
            "rows %d: outputs differ between switch 0 and 1", rows);

        // two full lines of 10 passes and one final line of 3, each followed by its splits line
        int n_sum = 0, n_splits = 0;
        for (const std::string & line : g_lines) {
            printf("%s", line.c_str());
            if (line.rfind("sched_timeline_splits:", 0) == 0) {
                n_splits++;
                CHECK(line.find(" 1@L1:") != std::string::npos && line.find(" 7@L7:") != std::string::npos,
                    "rows %d: CPU split medians missing: %s", rows, line.c_str());
                continue;
            }
            n_sum++;
            auto kv = parse_kv(line);
            CHECK((int) kv["rows"] == rows, "rows %d: line has rows=%d", rows, (int) kv["rows"]);
            CHECK((int) kv["unsynced"] == 0, "rows %d: unsynced passes", rows);
            CHECK((int) kv["cpu_splits"] == N_LAYER/2, "rows %d: cpu_splits=%d", rows, (int) kv["cpu_splits"]);
            const double wall = kv["wall"];
            double sum = 0;
            for (const char * c : { "gpu_wait", "d2h", "h2d", "d2d", "cpu", "launch", "upload", "pf_wait", "pf_issue", "host_gap", "tail_wait" }) {
                CHECK(kv.count(c) == 1, "rows %d: no %s", rows, c);
                sum += kv[c];
            }
            CHECK(wall > 0 && std::fabs(wall - sum) <= 0.02*wall, "rows %d: categories sum %.1f us, wall %.1f us", rows, sum, wall);
            CHECK(std::fabs(kv["other"] - (wall - sum)) <= 0.05*(TL_N_PRINTED + 1), "rows %d: other=%.1f, wall - sum = %.1f", rows, kv["other"], wall - sum);
            CHECK(kv["cpu"] > 0 && kv["launch"] > 0, "rows %d: no compute time", rows);
            // each CPU split reads one device tensor (d2h), each device split after the first reads one host tensor (h2d), plus x
            CHECK(kv["n_d2h"] == N_LAYER/2 && kv["n_h2d"] == N_LAYER/2, "rows %d: n_d2h=%.1f n_h2d=%.1f", rows, kv["n_d2h"], kv["n_h2d"]);
        }
        CHECK(n_sum == 3 && n_splits == 3, "rows %d: %d summary and %d split lines, expected 3 + 3", rows, n_sum, n_splits);
    }

    ggml_log_set(NULL, NULL);
    ggml_backend_buffer_free(m.buf_fake);
    ggml_backend_buffer_free(m.buf_cpu);
    ggml_backend_free(cpu);
    ggml_backend_free(g_inner);
    if (g_fail) {
        printf("%d failure(s)\n", g_fail);
        return 1;
    }
    printf("OK test-sched-timeline\n");
    return 0;
}
