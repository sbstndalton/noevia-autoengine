// CPU MoE layer microbenchmark (council r4 item 6 step 0, also feeds item 9): one Flash-Next layer as a CPU graph
// (gate, up MUL_MAT_ID -> swiglu -> down MUL_MAT_ID), synthetic weights of the real types and shapes, routing ids from
// a decode trace. Times per window (one layer pass) and prints one JSON line per arm.
//
//   test-moe-cpu-bench --ids FILE [--gate iq2_xxs] [--down q2_0] [-t 16] [--rows 1,2,3] [--windows 200]
//                      [--graphs full,gu,down] [--modes cold,hot] [--prefetch 8,16,24] [--idle-us 600]
//                      [--huge 0|1] [--label X]
//
// --ids: int32 file, per window R x n_used expert ids, header {int32 R, int32 n_win, int32 n_used} per block, blocks
//        for any R (agents/r4-cpumoe-runs/ids.py writes it from an AECT0001 trace).
// cold:  the window's used expert slices are clflushed before the pass (their bytes come from DRAM, as in a real decode
//        where the other 41 layers stream through the caches in between); hot: the same window run again at once.
// prefetch MiB: cold, then 15 helper threads prefetch the window's own experts (an oracle prediction) in compute order
//        (gate, up, down) for at most --idle-us, then the pass. Hints T1 and T2.
// --huge 1: weights in MADV_HUGEPAGE anonymous memory (default: MADV_NOHUGEPAGE, 4 KiB pages like the page-cache mmap).
// The multi-row switch is the engine's own env (GGML_CPU_MMID_MULTIROW), read once per process.

#include "ggml.h"
#include "ggml-cpu.h"

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int N_EMBD   = 2560;
static constexpr int N_FF     = 640;
static constexpr int N_EXPERT = 512;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

static ggml_type type_from_name(const std::string & n) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn && n == tn) return (ggml_type) t;
    }
    fprintf(stderr, "unknown type %s\n", n.c_str());
    exit(2);
}

struct weights {
    ggml_type type;
    int64_t   ne0, ne1;   // per expert: ne0 inputs, ne1 output rows
    size_t    expert_bytes;
    uint8_t * data;
};

// random quant bytes; every block's leading fp16 scale set to a sane value (all used types start with ggml_half d)
static weights make_weights(ggml_type type, int64_t ne0, int64_t ne1, bool huge, std::mt19937_64 & rng) {
    weights w { type, ne0, ne1, ggml_row_size(type, ne0) * ne1, nullptr };
    const size_t bytes = w.expert_bytes * N_EXPERT;
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    madvise(p, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    w.data = (uint8_t *) p;
    uint64_t * q = (uint64_t *) p;
    for (size_t i = 0; i < bytes / 8; ++i) q[i] = rng();
    const size_t bsz = ggml_type_size(type);
    const ggml_fp16_t d = ggml_fp32_to_fp16(0.01f);
    for (size_t off = 0; off + bsz <= bytes; off += bsz) memcpy(w.data + off, &d, sizeof(d));
    return w;
}

static void flush_range(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i += 64) _mm_clflush(p + i);
}

struct ids_block { int R, n_win, n_used; std::vector<int32_t> ids; };

static std::map<int, ids_block> read_ids(const char * path) {
    std::map<int, ids_block> out;
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    int32_t h[3];
    while (fread(h, sizeof(h), 1, f) == 1) {
        ids_block b { h[0], h[1], h[2], std::vector<int32_t>((size_t) h[0] * h[1] * h[2]) };
        if (fread(b.ids.data(), sizeof(int32_t), b.ids.size(), f) != b.ids.size()) { fprintf(stderr, "short ids\n"); exit(1); }
        out[b.R] = std::move(b);
    }
    fclose(f);
    return out;
}

// helper threads for the prefetch arm
struct prefetcher {
    int n;
    std::vector<std::thread> th;
    std::atomic<int> gen{0}, done{0};
    std::atomic<bool> quit{false};
    std::vector<std::pair<const uint8_t *, size_t>> ranges; // compute order
    size_t budget = 0;
    double deadline = 0;
    int hint = 1;

    explicit prefetcher(int n) : n(n) {
        for (int i = 0; i < n; ++i) th.emplace_back([this, i] { run(i); });
    }
    ~prefetcher() { quit = true; gen++; for (auto & t : th) t.join(); }

    void run(int i) {
        int seen = 0;
        while (true) {
            while (gen.load(std::memory_order_acquire) == seen) _mm_pause();
            seen = gen.load();
            if (quit) return;
            // contiguous byte ranges in compute order, cut into 4 KiB steps dealt round robin
            size_t pos = 0, step = 0;
            for (auto & r : ranges) {
                for (size_t o = 0; o < r.second && pos < budget; o += 4096, pos += 4096, ++step) {
                    if ((int) (step % n) != i) continue;
                    if (now_us() > deadline) goto out;
                    const uint8_t * p = r.first + o;
                    const size_t len = std::min<size_t>(4096, r.second - o);
                    for (size_t k = 0; k < len; k += 64) {
                        if (hint == 1) _mm_prefetch((const char *) p + k, _MM_HINT_T1);
                        else           _mm_prefetch((const char *) p + k, _MM_HINT_T2);
                    }
                }
            }
        out:
            done.fetch_add(1);
        }
    }

    void go(size_t mib, int h, double idle_us) {
        budget = mib << 20; hint = h; done = 0;
        deadline = now_us() + idle_us;
        gen.fetch_add(1, std::memory_order_release);
        while (now_us() < deadline && done.load() < n) _mm_pause();
        while (done.load() < n) _mm_pause(); // helpers stop at the deadline
    }
};

int main(int argc, char ** argv) {
    const char * ids_path = nullptr;
    std::string gate_t = "iq2_xxs", down_t = "q2_0", rows_s = "1,2,3", graphs_s = "full,gu,down", modes_s = "cold,hot";
    std::string pf_s, label = "";
    int n_threads = 16, n_windows = 200, huge = 0;
    double idle_us = 600;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return std::string(argv[++i]); };
        if (a == "--ids") ids_path = argv[++i];
        else if (a == "--gate") gate_t = next();
        else if (a == "--down") down_t = next();
        else if (a == "-t") n_threads = std::stoi(next());
        else if (a == "--rows") rows_s = next();
        else if (a == "--windows") n_windows = std::stoi(next());
        else if (a == "--graphs") graphs_s = next();
        else if (a == "--modes") modes_s = next();
        else if (a == "--prefetch") pf_s = next();
        else if (a == "--idle-us") idle_us = std::stod(next());
        else if (a == "--huge") huge = std::stoi(next());
        else if (a == "--label") label = next();
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (!ids_path) { fprintf(stderr, "--ids required\n"); return 2; }
    auto ids_all = read_ids(ids_path);
    const char * mr_env = getenv("GGML_CPU_MMID_MULTIROW");
    const char * tf_env = getenv("GGML_CPU_TILED_MM_FORCE");

    std::mt19937_64 rng(42);
    weights wg = make_weights(type_from_name(gate_t), N_EMBD, N_FF, huge, rng);
    weights wu = make_weights(type_from_name(gate_t), N_EMBD, N_FF, huge, rng);
    weights wd = make_weights(type_from_name(down_t), N_FF, N_EMBD, huge, rng);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    prefetcher pf(std::max(1, n_threads - 1));
    std::vector<uint8_t> work;

    for (const auto & rs : split(rows_s)) {
        const int R = std::stoi(rs);
        if (!ids_all.count(R)) { fprintf(stderr, "no ids for R=%d\n", R); return 1; }
        const ids_block & ib = ids_all[R];
        const int n_used = ib.n_used;
        const int nw = std::min(n_windows, ib.n_win);

        ggml_init_params ipw { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ipw);
        ggml_tensor * tg = ggml_new_tensor_3d(ctx_w, wg.type, N_EMBD, N_FF, N_EXPERT);
        ggml_tensor * tu = ggml_new_tensor_3d(ctx_w, wu.type, N_EMBD, N_FF, N_EXPERT);
        ggml_tensor * td = ggml_new_tensor_3d(ctx_w, wd.type, N_FF, N_EMBD, N_EXPERT);
        tg->data = wg.data; tu->data = wu.data; td->data = wd.data;
        ggml_init_params ip { 64u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, 1, R);
        ggml_tensor * hin = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_FF, n_used, R);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, R);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t i = 0; i < ggml_nelements(x); ++i)   ((float *) x->data)[i] = nd(rng);
        for (int64_t i = 0; i < ggml_nelements(hin); ++i) ((float *) hin->data)[i] = nd(rng) * 0.1f;

        ggml_tensor * g = ggml_mul_mat_id(ctx, tg, x, ids);
        ggml_tensor * u = ggml_mul_mat_id(ctx, tu, x, ids);
        ggml_tensor * h = ggml_swiglu_split(ctx, g, u);
        ggml_tensor * full = ggml_mul_mat_id(ctx, td, h, ids);
        ggml_tensor * donly = ggml_mul_mat_id(ctx, td, hin, ids);

        std::map<std::string, ggml_cgraph *> graphs;
        graphs["full"] = ggml_new_graph(ctx); ggml_build_forward_expand(graphs["full"], full);
        graphs["gu"]   = ggml_new_graph(ctx); ggml_build_forward_expand(graphs["gu"], h);
        graphs["down"] = ggml_new_graph(ctx); ggml_build_forward_expand(graphs["down"], donly);

        auto set_window = [&](int w) {
            memcpy(ids->data, ib.ids.data() + (size_t) w * R * n_used, sizeof(int32_t) * R * n_used);
        };
        auto used_experts = [&](int w) {
            std::vector<int> e(ib.ids.begin() + (size_t) w * R * n_used, ib.ids.begin() + (size_t) (w + 1) * R * n_used);
            std::sort(e.begin(), e.end());
            e.erase(std::unique(e.begin(), e.end()), e.end());
            return e;
        };
        auto flush_window = [&](int w, bool gu, bool down) {
            for (int e : used_experts(w)) {
                if (gu)   { flush_range(wg.data + e * wg.expert_bytes, wg.expert_bytes); flush_range(wu.data + e * wu.expert_bytes, wu.expert_bytes); }
                if (down) { flush_range(wd.data + e * wd.expert_bytes, wd.expert_bytes); }
            }
            _mm_sfence();
        };
        auto run = [&](ggml_cgraph * gr) {
            ggml_cplan cp = ggml_graph_plan(gr, n_threads, tp);
            if (work.size() < cp.work_size) work.resize(cp.work_size);
            cp.work_data = work.data();
            const double t0 = now_us();
            ggml_graph_compute(gr, &cp);
            return now_us() - t0;
        };

        double union_sum = 0;
        for (int w = 0; w < nw; ++w) union_sum += used_experts(w).size();

        struct arm { std::string graph, mode; size_t pf_mib; int hint; };
        std::vector<arm> arms;
        for (const auto & gname : split(graphs_s))
            for (const auto & m : split(modes_s)) arms.push_back({gname, m, 0, 0});
        for (const auto & mib : split(pf_s))
            for (int hint : {1, 2}) arms.push_back({"full", "prefetch", (size_t) std::stoul(mib), hint});

        // warm-up: page in, build tables, start the pool
        for (int w = 0; w < std::min(nw, 8); ++w) { set_window(w); run(graphs["full"]); }

        for (const auto & a : arms) {
            const bool gu = a.graph != "down", dn = a.graph != "gu";
            std::vector<double> t;
            t.reserve(nw);
            for (int w = 0; w < nw; ++w) {
                set_window(w);
                if (a.mode == "hot") {
                    run(graphs[a.graph]);
                    t.push_back(run(graphs[a.graph]));
                } else {
                    flush_window(w, gu, dn);
                    if (a.mode == "prefetch") {
                        pf.ranges.clear();
                        auto e = used_experts(w);
                        for (int k : e) pf.ranges.push_back({wg.data + k * wg.expert_bytes, wg.expert_bytes});
                        for (int k : e) pf.ranges.push_back({wu.data + k * wu.expert_bytes, wu.expert_bytes});
                        for (int k : e) pf.ranges.push_back({wd.data + k * wd.expert_bytes, wd.expert_bytes});
                        pf.go(a.pf_mib, a.hint, idle_us);
                    }
                    t.push_back(run(graphs[a.graph]));
                }
            }
            std::vector<double> s = t;
            std::sort(s.begin(), s.end());
            double mean = 0;
            for (double v : t) mean += v;
            mean /= t.size();
            printf("{\"label\":\"%s\",\"gate\":\"%s\",\"down\":\"%s\",\"rows\":%d,\"graph\":\"%s\",\"mode\":\"%s\",\"pf_mib\":%zu,"
                   "\"hint\":%d,\"huge\":%d,\"mr\":\"%s\",\"tiled_force\":\"%s\",\"threads\":%d,\"windows\":%d,\"union\":%.2f,"
                   "\"mean_us\":%.1f,\"p10_us\":%.1f,\"p50_us\":%.1f,\"p90_us\":%.1f}\n",
                   label.c_str(), gate_t.c_str(), down_t.c_str(), R, a.graph.c_str(), a.mode.c_str(), a.pf_mib, a.hint, huge,
                   mr_env ? mr_env : "", tf_env ? tf_env : "", n_threads, nw, union_sum / nw, mean,
                   s[s.size() / 10], s[s.size() / 2], s[s.size() * 9 / 10]);
            fflush(stdout);
        }
        ggml_free(ctx);
        ggml_free(ctx_w);
    }
    ggml_threadpool_free(tp);
    return 0;
}
