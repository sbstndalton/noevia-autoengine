// pciebw: PCIe copy bandwidth of the two B50s (owner task li95). No model, a few seconds per test.
// Per card (own context and in-order queue, like ggml-sycl): host->device and device->host from pinned host memory
// (sycl::malloc_host of that card's context) at 1/4/16/256 MiB; both cards' H2D (and D2H) at the same time;
// the card-to-card path the tensor-split exchange uses (D2H on card i into its pinned buffer, host memcpy into card
// j's pinned buffer, H2D on card j), sequential and chunk-pipelined; and a direct USM copy between the cards in one
// shared context (reported as unsupported if the runtime refuses it). One JSON object per line on stdout.
// Build: icpx -fsycl -O2 pciebw.cpp -o pciebw (inside the oneAPI build image).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Card {
    sycl::device dev;
    sycl::context ctx;
    sycl::queue q;
    explicit Card(const sycl::device & d) : dev(d), ctx(d), q(ctx, d, sycl::property::queue::in_order()) {}
};

static int reps_for(size_t bytes) { return bytes >= (64u << 20) ? 6 : 30; }

// median GB/s of one copy direction on one card
static double copy_gbs(Card & c, void * dst, const void * src, size_t bytes) {
    c.q.memcpy(dst, src, bytes).wait();  // warm-up
    std::vector<double> gbs;
    for (int i = 0; i < reps_for(bytes); i++) {
        auto t0 = clk::now();
        c.q.memcpy(dst, src, bytes).wait();
        gbs.push_back(bytes / secs(t0, clk::now()) / 1e9);
    }
    return median(gbs);
}

int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devs.size() < 2) {
        std::printf("{\"error\":\"need 2 GPUs, found %zu\"}\n", devs.size());
        return 1;
    }
    std::vector<Card> cards;
    for (int i = 0; i < 2; i++) {
        cards.emplace_back(devs[i]);
        auto name = devs[i].get_info<sycl::info::device::name>();
        std::printf("{\"card\":%d,\"name\":\"%s\"}\n", i, name.c_str());
    }
    const size_t sizes[] = { 1u << 20, 4u << 20, 16u << 20, 256u << 20 };
    const size_t maxb = 256u << 20;
    void * host[2];
    void * devb[2];
    for (int i = 0; i < 2; i++) {
        host[i] = sycl::malloc_host(maxb, cards[i].q);
        devb[i] = sycl::malloc_device(maxb, cards[i].q);
        std::memset(host[i], 1 + i, maxb);
        cards[i].q.memset(devb[i], 0, maxb).wait();
    }

    // 1. per card, one direction at a time
    for (int i = 0; i < 2; i++) {
        for (size_t b : sizes) {
            double h2d = copy_gbs(cards[i], devb[i], host[i], b);
            double d2h = copy_gbs(cards[i], host[i], devb[i], b);
            std::printf("{\"test\":\"per-card\",\"card\":%d,\"mib\":%zu,\"h2d_gbs\":%.2f,\"d2h_gbs\":%.2f}\n", i, b >> 20,
                        h2d, d2h);
        }
    }

    // 2. both cards at once (shared CPU root complex / memory): 256 MiB, H2D then D2H
    for (int dir = 0; dir < 2; dir++) {
        double r[2] = { 0, 0 };
        auto run = [&](int i) {
            void * dst = dir == 0 ? devb[i] : host[i];
            void * src = dir == 0 ? host[i] : devb[i];
            cards[i].q.memcpy(dst, src, maxb).wait();
            std::vector<double> gbs;
            for (int k = 0; k < 6; k++) {
                auto t0 = clk::now();
                cards[i].q.memcpy(dst, src, maxb).wait();
                gbs.push_back(maxb / secs(t0, clk::now()) / 1e9);
            }
            r[i] = median(gbs);
        };
        std::thread t0(run, 0), t1(run, 1);
        t0.join();
        t1.join();
        std::printf("{\"test\":\"both-cards\",\"dir\":\"%s\",\"mib\":256,\"card0_gbs\":%.2f,\"card1_gbs\":%.2f}\n",
                    dir == 0 ? "h2d" : "d2h", r[0], r[1]);
    }

    // 3. card-to-card as the exchange does it: D2H(i) -> host memcpy -> H2D(j)
    for (int src = 0; src < 2; src++) {
        int dst = 1 - src;
        for (size_t b : sizes) {
            std::vector<double> seq, d2h_s, cpy_s, h2d_s;
            for (int k = 0; k < reps_for(b) + 1; k++) {
                auto t0 = clk::now();
                cards[src].q.memcpy(host[src], devb[src], b).wait();
                auto t1 = clk::now();
                std::memcpy(host[dst], host[src], b);
                auto t2 = clk::now();
                cards[dst].q.memcpy(devb[dst], host[dst], b).wait();
                auto t3 = clk::now();
                if (k == 0) continue;  // warm-up
                seq.push_back(b / secs(t0, t3) / 1e9);
                d2h_s.push_back(secs(t0, t1) * 1e3);
                cpy_s.push_back(secs(t1, t2) * 1e3);
                h2d_s.push_back(secs(t2, t3) * 1e3);
            }
            std::printf("{\"test\":\"card-to-card-staged\",\"from\":%d,\"to\":%d,\"mib\":%zu,\"gbs\":%.2f,"
                        "\"d2h_ms\":%.3f,\"host_copy_ms\":%.3f,\"h2d_ms\":%.3f}\n",
                        src, dst, b >> 20, median(seq), median(d2h_s), median(cpy_s), median(h2d_s));
        }
        // chunk-pipelined (4 MiB chunks over 256 MiB): D2H of chunk k+1 overlaps the H2D of chunk k
        const size_t ch = 4u << 20, n = maxb / ch;
        std::vector<double> pipe;
        for (int k = 0; k < 4; k++) {
            auto t0 = clk::now();
            std::vector<sycl::event> h2d;
            sycl::event d = cards[src].q.memcpy(host[src], devb[src], ch);
            for (size_t c = 0; c < n; c++) {
                d.wait();
                sycl::event dn;
                if (c + 1 < n) {
                    dn = cards[src].q.memcpy((char *) host[src] + (c + 1) * ch, (char *) devb[src] + (c + 1) * ch, ch);
                }
                std::memcpy((char *) host[dst] + c * ch, (char *) host[src] + c * ch, ch);
                h2d.push_back(cards[dst].q.memcpy((char *) devb[dst] + c * ch, (char *) host[dst] + c * ch, ch));
                d = dn;
            }
            for (auto & e : h2d) e.wait();
            if (k > 0) pipe.push_back(maxb / secs(t0, clk::now()) / 1e9);
        }
        std::printf("{\"test\":\"card-to-card-pipelined\",\"from\":%d,\"to\":%d,\"mib\":256,\"chunk_mib\":4,\"gbs\":%.2f}\n",
                    src, dst, median(pipe));
    }

    // 4. direct USM copy between the cards in one shared context (peer path, if the runtime offers one)
    try {
        sycl::context shared({ devs[0], devs[1] });
        sycl::queue q0(shared, devs[0], sycl::property::queue::in_order());
        sycl::queue q1(shared, devs[1], sycl::property::queue::in_order());
        void * a = sycl::malloc_device(maxb, q0);
        void * b = sycl::malloc_device(maxb, q1);
        for (int dir = 0; dir < 2; dir++) {
            sycl::queue & q = dir == 0 ? q0 : q1;
            void * dst = dir == 0 ? b : a;
            void * src = dir == 0 ? a : b;
            q.memcpy(dst, src, maxb).wait();
            std::vector<double> gbs;
            for (int k = 0; k < 6; k++) {
                auto t0 = clk::now();
                q.memcpy(dst, src, maxb).wait();
                gbs.push_back(maxb / secs(t0, clk::now()) / 1e9);
            }
            std::printf("{\"test\":\"card-to-card-direct\",\"from\":%d,\"to\":%d,\"mib\":256,\"gbs\":%.2f,"
                        "\"p2p_query\":%d}\n", dir, 1 - dir, median(gbs),
                        (int) devs[dir].ext_oneapi_can_access_peer(devs[1 - dir]));
        }
        sycl::free(a, shared);
        sycl::free(b, shared);
    } catch (const std::exception & e) {
        std::printf("{\"test\":\"card-to-card-direct\",\"error\":\"%s\"}\n", e.what());
    }
    for (int i = 0; i < 2; i++) {
        sycl::free(host[i], cards[i].q);
        sycl::free(devb[i], cards[i].q);
    }
    return 0;
}
