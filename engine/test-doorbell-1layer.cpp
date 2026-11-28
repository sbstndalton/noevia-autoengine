#include <sycl/sycl.hpp>
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;

using uncached_read_t = decltype(syclexp::properties{
    intelexp::read_hint<intelexp::cache_control<
        intelexp::cache_mode::uncached,
        intelexp::cache_level::L1,
        intelexp::cache_level::L3>>});

using uncached_write_t = decltype(syclexp::properties{
    intelexp::write_hint<intelexp::cache_control<
        intelexp::cache_mode::uncached,
        intelexp::cache_level::L1,
        intelexp::cache_level::L3>>});

static inline uint32_t sys_load_u32(const uint32_t * p) {
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    syclexp::annotated_ptr<const uint32_t, uncached_read_t> ap(p);
    return *ap;
}

static inline void sys_store_u32(uint32_t * p, uint32_t v) {
    syclexp::annotated_ptr<uint32_t, uncached_write_t> ap(p);
    *ap = v;
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
}

static inline void sys_store_f32(float * p, float v) {
    syclexp::annotated_ptr<float, uncached_write_t> ap(p);
    *ap = v;
}

struct MissPool {
    static constexpr int MAX_WORKERS = 16;
    std::atomic<uint64_t> work_word{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop{false};
    void (*fn)(int task_id, void * ctx) = nullptr;
    void * fn_ctx = nullptr;
    std::vector<std::thread> workers;
    int n_threads = 0;

    static inline uint64_t pack(uint32_t ep, uint32_t cnt, uint32_t nxt) {
        return ((uint64_t)ep << 40) | ((uint64_t)cnt << 20) | (uint64_t)nxt;
    }

    void init(int nt) {
        n_threads = std::min(nt, MAX_WORKERS);
        for (int i = 1; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    void worker_loop() {
        uint32_t my_ep = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t w = work_word.load(std::memory_order_acquire);
            uint32_t ep = (uint32_t)(w >> 40);
            uint32_t cnt = (uint32_t)((w >> 20) & 0xFFFFFu);
            uint32_t nxt = (uint32_t)(w & 0xFFFFFu);
            if (ep == my_ep || nxt >= cnt) {
                __builtin_ia32_pause();
                continue;
            }
            if (work_word.compare_exchange_weak(w, pack(ep, cnt, nxt + 1),
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                fn((int)nxt, fn_ctx);
                if (done_cnt.fetch_add(1, std::memory_order_release) + 1 == (int)cnt) {
                    my_ep = ep;
                }
            }
        }
    }

    uint32_t cur_ep = 0;
    void run(int count, void (*f)(int, void *), void * ctx) {
        if (count <= 0) return;
        fn = f;
        fn_ctx = ctx;
        done_cnt.store(0, std::memory_order_relaxed);
        cur_ep = (cur_ep + 1) & 0xFFFFFFu;
        if (cur_ep == 0) cur_ep = 1;
        work_word.store(pack(cur_ep, (uint32_t)count, 0), std::memory_order_release);
        while (true) {
            uint64_t w = work_word.load(std::memory_order_acquire);
            uint32_t ep = (uint32_t)(w >> 40);
            uint32_t cnt = (uint32_t)((w >> 20) & 0xFFFFFu);
            uint32_t nxt = (uint32_t)(w & 0xFFFFFu);
            if (ep != cur_ep || nxt >= cnt) break;
            if (work_word.compare_exchange_weak(w, pack(ep, cnt, nxt + 1),
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                fn((int)nxt, fn_ctx);
                done_cnt.fetch_add(1, std::memory_order_release);
            }
        }
        while (done_cnt.load(std::memory_order_acquire) < count) {
            __builtin_ia32_pause();
        }
    }

    ~MissPool() {
        stop.store(true, std::memory_order_release);
        for (auto & t : workers) t.join();
    }
};

struct LayerCtx {
    int n_embd, n_ff, n_miss;
    const int32_t * miss_tok;
    const int32_t * miss_exp;
    const float * x_pub;
    float * y_back;
    std::vector<uint8_t> x_q8k;
    std::vector<float> h_buf;
    std::vector<uint8_t> h_q8k;
    const uint8_t * w_gate;
    const uint8_t * w_up;
    const uint8_t * w_down;
    size_t row_bytes_embd, row_bytes_ff;
    size_t exp_bytes_gu, exp_bytes_dn;
    ggml_vec_dot_t dot_fn;
    ggml_from_float_t quant_fn;
};

static inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

static void run_gu_task(int tid, void * p) {
    auto * c = (LayerCtx *) p;
    constexpr int R_BLK = 64;
    int n_rblk = (c->n_ff + R_BLK - 1) / R_BLK;
    int m = tid / n_rblk;
    int rb = tid % n_rblk;
    int r0 = rb * R_BLK;
    int r1 = std::min(r0 + R_BLK, c->n_ff);
    int tok = c->miss_tok[m];
    int exp = c->miss_exp[m];
    const void * xq = c->x_q8k.data() + (size_t)tok * ggml_row_size(GGML_TYPE_Q8_K, c->n_embd);
    const uint8_t * wg = c->w_gate + (size_t)exp * c->exp_bytes_gu;
    const uint8_t * wu = c->w_up   + (size_t)exp * c->exp_bytes_gu;
    float * h = c->h_buf.data() + (size_t)m * c->n_ff;
    for (int r = r0; r < r1; ++r) {
        float g = 0.0f, u = 0.0f;
        c->dot_fn(c->n_embd, &g, 0, wg + (size_t)r * c->row_bytes_embd, 0, xq, 0, 1);
        c->dot_fn(c->n_embd, &u, 0, wu + (size_t)r * c->row_bytes_embd, 0, xq, 0, 1);
        h[r] = silu_f32(g) * u;
    }
}

static void run_dn_task(int tid, void * p) {
    auto * c = (LayerCtx *) p;
    constexpr int R_BLK = 128;
    int n_rblk = (c->n_embd + R_BLK - 1) / R_BLK;
    int m = tid / n_rblk;
    int rb = tid % n_rblk;
    int r0 = rb * R_BLK;
    int r1 = std::min(r0 + R_BLK, c->n_embd);
    int exp = c->miss_exp[m];
    const void * hq = c->h_q8k.data() + (size_t)m * ggml_row_size(GGML_TYPE_Q8_K, c->n_ff);
    const uint8_t * wd = c->w_down + (size_t)exp * c->exp_bytes_dn;
    float * y = c->y_back + (size_t)m * c->n_embd;
    for (int r = r0; r < r1; ++r) {
        float v = 0.0f;
        c->dot_fn(c->n_ff, &v, 0, wd + (size_t)r * c->row_bytes_ff, 0, hq, 0, 1);
        y[r] = v;
    }
}

int main(int argc, char ** argv) {
    int n_miss = argc > 1 ? std::atoi(argv[1]) : 10;
    int n_threads = argc > 2 ? std::atoi(argv[2]) : 8;
    int n_iters = argc > 3 ? std::atoi(argv[3]) : 100;
    const int n_rows = 5;
    const int n_embd = 2560;
    const int n_ff_q = 768;
    const int n_exp  = 32;

    ggml_cpu_init();
    const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_IQ3_XXS);
    const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if (!traits || !traits->vec_dot || !q8_traits || !q8_traits->from_float) {
        std::fprintf(stderr, "missing IQ3_XXS / Q8_K traits\n");
        return 1;
    }

    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("1-layer Doorbell Fused CPU-Miss Test: dev=%s rows=%d n_embd=%d n_ff=%d n_miss=%d threads=%d iters=%d\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                n_rows, n_embd, n_ff_q, n_miss, n_threads, n_iters);

    size_t row_bytes_embd = ggml_row_size(GGML_TYPE_IQ3_XXS, n_embd);
    size_t row_bytes_ff   = ggml_row_size(GGML_TYPE_IQ3_XXS, n_ff_q);
    size_t exp_bytes_gu   = row_bytes_embd * n_ff_q;
    size_t exp_bytes_dn   = row_bytes_ff * n_embd;
    std::vector<uint8_t> w_gate(n_exp * exp_bytes_gu, 0x11);
    std::vector<uint8_t> w_up(n_exp * exp_bytes_gu, 0x22);
    std::vector<uint8_t> w_down(n_exp * exp_bytes_dn, 0x33);

    uint32_t * flags = sycl::malloc_host<uint32_t>(64, q);
    float * x_pub    = sycl::malloc_host<float>(n_rows * n_embd, q);
    float * y_back   = sycl::malloc_host<float>(n_miss * n_embd, q);
    float * x_dev    = sycl::malloc_device<float>(n_rows * n_embd, q);
    float * y_dev    = sycl::malloc_device<float>(n_miss * n_embd, q);
    std::memset(flags, 0, 64 * sizeof(uint32_t));
    std::vector<float> x_init(n_rows * n_embd);
    for (size_t i = 0; i < x_init.size(); ++i) x_init[i] = 0.01f * (float)((i % 17) - 8);
    q.memcpy(x_dev, x_init.data(), x_init.size() * sizeof(float)).wait();

    std::vector<int32_t> miss_tok(n_miss), miss_exp(n_miss);
    for (int m = 0; m < n_miss; ++m) {
        miss_tok[m] = m % n_rows;
        miss_exp[m] = (m * 3 + 1) % n_exp;
    }

    LayerCtx lctx;
    lctx.n_embd = n_embd; lctx.n_ff = n_ff_q; lctx.n_miss = n_miss;
    lctx.miss_tok = miss_tok.data(); lctx.miss_exp = miss_exp.data();
    lctx.x_pub = x_pub; lctx.y_back = y_back;
    lctx.x_q8k.resize((size_t)n_rows * ggml_row_size(GGML_TYPE_Q8_K, n_embd));
    lctx.h_buf.resize((size_t)n_miss * n_ff_q);
    lctx.h_q8k.resize((size_t)n_miss * ggml_row_size(GGML_TYPE_Q8_K, n_ff_q));
    lctx.w_gate = w_gate.data(); lctx.w_up = w_up.data(); lctx.w_down = w_down.data();
    lctx.row_bytes_embd = row_bytes_embd; lctx.row_bytes_ff = row_bytes_ff;
    lctx.exp_bytes_gu = exp_bytes_gu; lctx.exp_bytes_dn = exp_bytes_dn;
    lctx.dot_fn = traits->vec_dot;
    lctx.quant_fn = q8_traits->from_float;

    std::memcpy(x_pub, x_init.data(), x_init.size() * sizeof(float));
    for (int t = 0; t < n_rows; ++t)
        lctx.quant_fn(x_pub + t * n_embd, lctx.x_q8k.data() + t * ggml_row_size(GGML_TYPE_Q8_K, n_embd), n_embd);
    int n_gu_tasks = n_miss * ((n_ff_q + 63) / 64);
    int n_dn_tasks = n_miss * ((n_embd + 127) / 128);
    for (int i = 0; i < n_gu_tasks; ++i) run_gu_task(i, &lctx);
    for (int m = 0; m < n_miss; ++m)
        lctx.quant_fn(lctx.h_buf.data() + m * n_ff_q, lctx.h_q8k.data() + m * ggml_row_size(GGML_TYPE_Q8_K, n_ff_q), n_ff_q);
    for (int i = 0; i < n_dn_tasks; ++i) run_dn_task(i, &lctx);
    std::vector<float> y_ref(y_back, y_back + n_miss * n_embd);
    std::memset(y_back, 0, n_miss * n_embd * sizeof(float));

    MissPool pool;
    pool.init(n_threads);

    uint32_t * pub_seq  = flags + 0;
    uint32_t * ack_seq  = flags + 16;
    uint32_t * timeouts = flags + 32;
    int warmup = 10;
    int total = warmup + n_iters;

    std::thread coord([&]() {
        for (int i = 1; i <= total; ++i) {
            uint32_t want = (uint32_t) i;
            while (std::atomic_ref<uint32_t>(*pub_seq).load(std::memory_order_acquire) < want) {
                __builtin_ia32_pause();
            }
            for (int t = 0; t < n_rows; ++t)
                lctx.quant_fn(x_pub + t * n_embd, lctx.x_q8k.data() + t * ggml_row_size(GGML_TYPE_Q8_K, n_embd), n_embd);
            pool.run(n_gu_tasks, run_gu_task, &lctx);
            for (int m = 0; m < n_miss; ++m)
                lctx.quant_fn(lctx.h_buf.data() + m * n_ff_q, lctx.h_q8k.data() + m * ggml_row_size(GGML_TYPE_Q8_K, n_ff_q), n_ff_q);
            pool.run(n_dn_tasks, run_dn_task, &lctx);
            std::atomic_ref<uint32_t>(*ack_seq).store(want, std::memory_order_release);
        }
    });

    std::vector<double> ms_list;
    ms_list.reserve(n_iters);
    const uint32_t spin_max = 200000;

    for (int i = 1; i <= total; ++i) {
        uint32_t seq = (uint32_t) i;
        auto t0 = std::chrono::steady_clock::now();
        q.parallel_for(sycl::range<1>(n_rows * n_embd), [=](sycl::id<1> idx) {
            sys_store_f32(x_pub + idx[0], x_dev[idx[0]]);
        });
        q.single_task([=]() {
            sys_store_u32(pub_seq, seq);
        });
        q.single_task([=]() {
            uint32_t spins = 0;
            while (sys_load_u32(ack_seq) < seq) {
                if (++spins >= spin_max) {
                    sys_store_u32(timeouts, sys_load_u32(timeouts) + 1);
                    break;
                }
            }
        });
        q.parallel_for(sycl::range<1>(n_miss * n_embd), [=](sycl::id<1> idx) {
            y_dev[idx[0]] = y_back[idx[0]];
        }).wait();
        auto t1 = std::chrono::steady_clock::now();
        if (i > warmup) {
            ms_list.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    coord.join();

    std::vector<float> y_got(n_miss * n_embd);
    q.memcpy(y_got.data(), y_dev, y_got.size() * sizeof(float)).wait();
    float max_err = 0.0f;
    for (size_t i = 0; i < y_got.size(); ++i) max_err = std::max(max_err, std::fabs(y_got[i] - y_ref[i]));

    std::sort(ms_list.begin(), ms_list.end());
    std::printf("1-LAYER DOORBELL+FUSED-CPU: med=%.3f ms p95=%.3f ms min=%.3f ms max=%.3f ms timeouts=%u max_err=%.3e (%s)\n",
                ms_list[ms_list.size()/2], ms_list[(ms_list.size()*95)/100], ms_list.front(), ms_list.back(),
                *timeouts, max_err, (ms_list[ms_list.size()/2] < 0.7 && *timeouts == 0 && max_err < 1e-4f) ? "PASS" : "FAIL");

    sycl::free(flags, q); sycl::free(x_pub, q); sycl::free(y_back, q);
    sycl::free(x_dev, q); sycl::free(y_dev, q);
    return (*timeouts == 0 && max_err < 1e-4f) ? 0 : 2;
}
