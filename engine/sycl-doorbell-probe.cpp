#include <sycl/sycl.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static void print_stats(const char * label, std::vector<double> & us, uint32_t timeouts) {
    std::sort(us.begin(), us.end());
    size_t n = us.size();
    double med = us[n / 2];
    double p95 = us[(n * 95) / 100];
    double mx  = us.back();
    double mn  = us.front();
    std::printf("%s: n=%zu min=%.2f us med=%.2f us p95=%.2f us max=%.2f us timeouts=%u\n",
                label, n, mn, med, p95, mx, timeouts);
}

int main(int argc, char ** argv) {
    int n_iters = argc > 1 ? std::atoi(argv[1]) : 200;
    uint32_t spin_max = argc > 2 ? (uint32_t) std::atoi(argv[2]) : 20000;
    int warmup = 10;

    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("Device: %s (iters=%d warmup=%d spin_max=%u)\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                n_iters, warmup, spin_max);

    uint32_t * buf = sycl::malloc_host<uint32_t>(64, q);
    if (!buf) {
        std::fprintf(stderr, "malloc_host failed\n");
        return 1;
    }
    std::fill(buf, buf + 64, 0u);
    uint32_t * pub_seq  = buf + 0;
    uint32_t * ack_seq  = buf + 16;
    uint32_t * timeouts = buf + 32;

    // Test 1: In-kernel ping-pong (pure host<->device doorbell RTT, HotRod style)
    {
        *pub_seq = 0; *ack_seq = 0; *timeouts = 0;
        std::vector<double> rtt_us;
        rtt_us.reserve(n_iters);
        std::atomic<bool> host_done{false};

        std::thread host_thr([&]() {
            auto prev = std::chrono::steady_clock::now();
            for (int i = 1; i <= warmup + n_iters; ++i) {
                uint32_t want = (uint32_t) i;
                auto t0 = std::chrono::steady_clock::now();
                while (std::atomic_ref<uint32_t>(*pub_seq).load(std::memory_order_acquire) < want) {
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 2.0) {
                        std::fprintf(stderr, "host timeout waiting for pub_seq=%u\n", want);
                        host_done.store(true);
                        return;
                    }
                }
                auto now = std::chrono::steady_clock::now();
                if (i > warmup + 1) {
                    rtt_us.push_back(std::chrono::duration<double, std::micro>(now - prev).count());
                }
                prev = now;
                std::atomic_ref<uint32_t>(*ack_seq).store(want, std::memory_order_release);
            }
            host_done.store(true);
        });

        int total = warmup + n_iters;
        q.single_task([=]() {
            uint32_t to = 0;
            for (int i = 1; i <= total; ++i) {
                uint32_t seq = (uint32_t) i;
                sys_store_u32(pub_seq, seq);
                uint32_t spins = 0;
                while (sys_load_u32(ack_seq) < seq) {
                    if (++spins >= spin_max) {
                        to++;
                        break;
                    }
                }
            }
            sys_store_u32(timeouts, to);
        }).wait();

        host_thr.join();
        if (!rtt_us.empty()) {
            print_stats("IN-KERNEL PING-PONG", rtt_us, *timeouts);
        } else {
            std::printf("IN-KERNEL PING-PONG: FAILED (no samples, timeouts=%u)\n", *timeouts);
        }
    }

    // Test 2: Separate publish + wait kernel pair (arcint M1 per-layer style)
    {
        *pub_seq = 0; *ack_seq = 0; *timeouts = 0;
        std::vector<double> pair_us;
        pair_us.reserve(n_iters);
        int total = warmup + n_iters;

        std::thread host_thr([&]() {
            for (int i = 1; i <= total; ++i) {
                uint32_t want = (uint32_t) i;
                auto t0 = std::chrono::steady_clock::now();
                while (std::atomic_ref<uint32_t>(*pub_seq).load(std::memory_order_acquire) < want) {
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 2.0) {
                        std::fprintf(stderr, "host timeout (pair) pub_seq=%u\n", want);
                        return;
                    }
                }
                std::atomic_ref<uint32_t>(*ack_seq).store(want, std::memory_order_release);
            }
        });

        for (int i = 1; i <= total; ++i) {
            uint32_t seq = (uint32_t) i;
            auto t0 = std::chrono::steady_clock::now();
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
            }).wait();
            auto t1 = std::chrono::steady_clock::now();
            if (i > warmup) {
                pair_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        host_thr.join();
        if (!pair_us.empty()) {
            print_stats("SEPARATE PUB+WAIT PAIR", pair_us, *timeouts);
        }
    }

    sycl::free(buf, q);
    return 0;
}
