// r2-audits item 12(a) microbenchmark (no model): host cost per kernel launch on an in-order queue, the way
// ggml-sycl launches (queue::parallel_for, returned event dropped) vs the enqueue free function
// sycl_ex::nd_launch (no event is returned, so the runtime may skip making a native one), plus the worst case
// of keeping every event. Prints one JSON line per device and mode.
//   icpx -fsycl -O2 launchbench.cpp -o launchbench && ./launchbench [N]
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace sx = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;

struct k_tiny {
    int * p;
    void operator()(sycl::nd_item<1> it) const { if (it.get_global_linear_id() == 0) { p[0] += 1; } }
};

static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

int main(int argc, char ** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 20000;
    const sycl::nd_range<1> r{ sycl::range<1>(64), sycl::range<1>(64) };
    int di = 0;
    for (auto & d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        sycl::queue q(d, sycl::property::queue::in_order());
        int * p = sycl::malloc_device<int>(1, q);
        q.memset(p, 0, sizeof(int)).wait();
        for (int i = 0; i < 2000; ++i) { q.parallel_for(r, k_tiny{ p }); }  // warm-up (JIT, pools)
        q.wait();
        for (int rep = 0; rep < 2; ++rep) {
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<sycl::event> keep;
                if (mode == 2) { keep.reserve(n); }
                const auto t0 = clk::now();
                for (int i = 0; i < n; ++i) {
                    if (mode == 0) {
                        q.parallel_for(r, k_tiny{ p });             // ggml-sycl today: event returned, dropped
                    } else if (mode == 1) {
                        sx::nd_launch(q, r, k_tiny{ p });           // free function: no event
                    } else {
                        keep.push_back(q.parallel_for(r, k_tiny{ p }));  // every event kept alive
                    }
                }
                const auto t1 = clk::now();
                q.wait();
                const auto t2 = clk::now();
                static const char * names[] = { "parallel_for_dropped", "nd_launch_no_event", "parallel_for_kept" };
                std::printf("{\"dev\":%d,\"name\":\"%s\",\"rep\":%d,\"mode\":\"%s\",\"n\":%d,\"submit_us_per_launch\":%.3f,"
                            "\"wall_us_per_launch\":%.3f}\n",
                            di, d.get_info<sycl::info::device::name>().c_str(), rep, names[mode], n, us(t0, t1) / n,
                            us(t0, t2) / n);
                std::fflush(stdout);
            }
        }
        sycl::free(p, q);
        ++di;
    }
    return 0;
}
