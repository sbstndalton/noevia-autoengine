// b50-link step 0 (li57 relaunch): can the two B50s signal and exchange through memory with NO host waits?
// One section per process (argv[1]) so a GPU fault in one cannot hide the others' results. Prints KEY=VALUE lines.
//   info        L0 peer access / P2P props / memory-access caps / PCI order
//   shared      one SYCL context with both cards: host-USM flag ping-pong (in-kernel hops), LL-word exchange
//               (2-kernel and fused), host-waited legacy exchange for comparison
//   p2p         shared context, peer VRAM: push ping-pong + LL exchange into the peer's VRAM, D2D memcpy
//   sep-legacy  separate contexts (the 27B config): today's slow-path exchange (D2H, wait, host memcpy, H2D)
//   sep-bridge  separate contexts, ring buffers allocated in a third context holding both cards
//   sep-import  separate contexts, one malloc'd buffer imported into both (prepare_for_device_copy)
//   sep-ipc     separate contexts, dev1 VRAM opened in ctx0 through an L0 IPC handle
// Transport and scheduling only; the only arithmetic is the add the allreduce already does.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using u64 = unsigned long long;
using u32 = unsigned int;
namespace ze1 = sycl::ext::oneapi::level_zero;
template <class T>
using sys_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>;
template <class T>
using dev_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;

static constexpr u32 SPIN_LIM = 1u << 24;  // loads before a wait gives up and sets the error bit
static constexpr int NSLOT    = 4;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void watchdog(int secs, const char * what) {
    std::thread([secs, what] {
        std::this_thread::sleep_for(std::chrono::seconds(secs));
        std::printf("TIMEOUT section=%s after=%ds\n", what, secs);
        std::fflush(stdout);
        _exit(9);
    }).detach();
}
#define KV(fmt, ...) do { std::printf(fmt "\n", __VA_ARGS__); std::fflush(stdout); } while (0)

static std::vector<sycl::device> gpus() {
    std::vector<sycl::device> v;
    for (auto & p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto & d : p.get_devices(sycl::info::device_type::gpu)) v.push_back(d);
    }
    return v;
}
static ze_device_handle_t zdev(const sycl::device & d) {
    return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d);
}

// ---- kernels ---------------------------------------------------------------------------------------------
// flag ping-pong, K round trips inside one launch per card. a: written by q0, b: written by q1.
static void pingpong(sycl::queue & q0, sycl::queue & q1, u64 * a, u64 * b, u32 * err0, u32 * err1, int K,
                     bool use_volatile, double & per_rt_us, u32 & e0, u32 & e1) {
    sycl::event k0 = q0.single_task([=] {
        for (int i = 1; i <= K; ++i) {
            sys_ref<u64>(*a).store((u64) i);
            u32 n = 0;
            if (use_volatile) { while (*(volatile u64 *) b != (u64) i && ++n < SPIN_LIM) {} }
            else              { while (sys_ref<u64>(*b).load() != (u64) i && ++n < SPIN_LIM) {} }
            if (n >= SPIN_LIM) { dev_ref<u32>(*err0).fetch_or(1u); return; }
        }
    });
    sycl::event k1 = q1.single_task([=] {
        for (int i = 1; i <= K; ++i) {
            u32 n = 0;
            if (use_volatile) { while (*(volatile u64 *) a != (u64) i && ++n < SPIN_LIM) {} }
            else              { while (sys_ref<u64>(*a).load() != (u64) i && ++n < SPIN_LIM) {} }
            if (n >= SPIN_LIM) { dev_ref<u32>(*err1).fetch_or(1u); return; }
            sys_ref<u64>(*b).store((u64) i);
        }
    });
    const double t0 = now_s();
    k0.wait(); k1.wait();
    per_rt_us = (now_s() - t0) * 1e6 / K;
    q0.memcpy(&e0, err0, 4).wait();
    q1.memcpy(&e1, err1, 4).wait();
}

// LL words: low 32 bits = fp32 payload, high 32 bits = tag (the call number). mine[d] = card d's mailbox
// (written by d, read by the peer); slot = tag % NSLOT, nw words a slot. No resets: tags only grow.
struct LL {
    u64 * box[2] = {};        // box[d] = NSLOT * nw words
    float * src[2] = {};      // each card's partial
    float * dst[2] = {};      // each card's result
    u32 * err[2] = {};
    int nw = 0;
};
static inline u64 ll_word(float v, u32 tag) { return ((u64) tag << 32) | (u64) sycl::bit_cast<u32>(v); }

static void ll_put(sycl::queue & q, const LL & L, int d, u32 tag) {
    u64 * box = L.box[d] + (size_t) (tag % NSLOT) * L.nw;
    const float * s = L.src[d];
    const float c = (float) tag;
    q.parallel_for(sycl::range<1>(L.nw), [=](sycl::id<1> i) { sys_ref<u64>(box[i]).store(ll_word(s[i] + c, tag)); });
}
static void ll_take(sycl::queue & q, const LL & L, int d, u32 tag) {
    const u64 * box = L.box[1 - d] + (size_t) (tag % NSLOT) * L.nw;
    const float * s = L.src[d];
    float * o = L.dst[d];
    u32 * err = L.err[d];
    const float c = (float) tag;
    q.parallel_for(sycl::range<1>(L.nw), [=](sycl::id<1> i) {
        u64 w; u32 n = 0;
        while ((u32) ((w = sys_ref<u64>(*const_cast<u64 *>(box + i)).load()) >> 32) != tag && ++n < SPIN_LIM) {}
        if (n >= SPIN_LIM) { dev_ref<u32>(*err).fetch_or(1u); return; }
        o[i] = (s[i] + c) + sycl::bit_cast<float>((u32) w);
    });
}
// one launch: every work-item puts its words then takes the peer's. One work-group of 1024 only (no
// cross-group residency assumption), so nw is covered by a stride loop.
static void ll_fused(sycl::queue & q, const LL & L, int d, u32 tag) {
    u64 * mine = L.box[d] + (size_t) (tag % NSLOT) * L.nw;
    const u64 * peer = L.box[1 - d] + (size_t) (tag % NSLOT) * L.nw;
    const float * s = L.src[d];
    float * o = L.dst[d];
    u32 * err = L.err[d];
    const int nw = L.nw;
    const float c = (float) tag;
    q.parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
        const int t = it.get_local_id(0);
        for (int i = t; i < nw; i += 1024) sys_ref<u64>(mine[i]).store(ll_word(s[i] + c, tag));
        for (int i = t; i < nw; i += 1024) {
            u64 w; u32 n = 0;
            while ((u32) ((w = sys_ref<u64>(*const_cast<u64 *>(peer + i)).load()) >> 32) != tag && ++n < SPIN_LIM) {}
            if (n >= SPIN_LIM) { dev_ref<u32>(*err).fetch_or(1u); return; }
            o[i] = (s[i] + c) + sycl::bit_cast<float>((u32) w);
        }
    });
}

// run `calls` exchanges with no host wait until the end; check the last call's result on both cards
static void ll_bench(const char * name, sycl::queue & q0, sycl::queue & q1, LL & L, int calls, bool fused, u32 tag0) {
    std::vector<float> h0(L.nw), h1(L.nw), r0(L.nw), r1(L.nw);
    for (int i = 0; i < L.nw; ++i) { h0[i] = 0.25f * (i % 977); h1[i] = 1.0f + 0.5f * (i % 613); }
    q0.memcpy(L.src[0], h0.data(), L.nw * 4).wait();
    q1.memcpy(L.src[1], h1.data(), L.nw * 4).wait();
    q0.memset(L.err[0], 0, 4).wait();
    q1.memset(L.err[1], 0, 4).wait();
    // warm (JIT/first-touch), then the timed run
    for (int pass = 0; pass < 2; ++pass) {
        const int n = pass == 0 ? 8 : calls;
        const u32 base = tag0 + (pass == 0 ? 0 : 8);
        const double t0 = now_s();
        for (int c = 1; c <= n; ++c) {
            const u32 tag = base + (u32) c;
            if (fused) { ll_fused(q0, L, 0, tag); ll_fused(q1, L, 1, tag); }
            else { ll_put(q0, L, 0, tag); ll_put(q1, L, 1, tag); ll_take(q0, L, 0, tag); ll_take(q1, L, 1, tag); }
        }
        const double t_enq = now_s() - t0;
        q0.wait(); q1.wait();
        const double t = now_s() - t0;
        if (pass == 1) {
            u32 e0 = 0, e1 = 0;
            q0.memcpy(&e0, L.err[0], 4).wait();
            q1.memcpy(&e1, L.err[1], 4).wait();
            q0.memcpy(r0.data(), L.dst[0], L.nw * 4).wait();
            q1.memcpy(r1.data(), L.dst[1], L.nw * 4).wait();
            const float c = (float) (base + (u32) n);
            int bad = 0;
            for (int i = 0; i < L.nw; ++i) {
                const float want = (h0[i] + c) + (h1[i] + c), want1 = (h1[i] + c) + (h0[i] + c);
                if (r0[i] != want || r1[i] != want1) ++bad;
            }
            KV("%s nbytes=%d calls=%d per_call_us=%.2f enqueue_us_per_call=%.2f err0=%u err1=%u bad=%d", name,
               L.nw * 4, n, t * 1e6 / n, t_enq * 1e6 / n, e0, e1, bad);
        }
    }
}

// today's fast-path shape in a shared context: D2H both, host wait both, H2D crossed, add; host waits every call
static void legacy_shared(sycl::queue & q0, sycl::queue & q1, sycl::context & ctx, int nw, int calls) {
    float * s0 = sycl::malloc_device<float>(nw, q0), * s1 = sycl::malloc_device<float>(nw, q1);
    float * t0d = sycl::malloc_device<float>(nw, q0), * t1d = sycl::malloc_device<float>(nw, q1);
    float * h0 = sycl::malloc_host<float>(nw, ctx), * h1 = sycl::malloc_host<float>(nw, ctx);
    q0.memset(s0, 0, nw * 4).wait(); q1.memset(s1, 0, nw * 4).wait();
    const double t = now_s();
    for (int c = 0; c < calls; ++c) {
        auto e0 = q0.memcpy(h0, s0, nw * 4);
        auto e1 = q1.memcpy(h1, s1, nw * 4);
        e0.wait(); e1.wait();
        q0.memcpy(t0d, h1, nw * 4);
        q1.memcpy(t1d, h0, nw * 4);
        q0.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { s0[i] += t0d[i]; });
        q1.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { s1[i] += t1d[i]; });
    }
    q0.wait(); q1.wait();
    KV("legacy_shared nbytes=%d calls=%d per_call_us=%.2f", nw * 4, calls, (now_s() - t) * 1e6 / calls);
    sycl::free(s0, q0); sycl::free(s1, q1); sycl::free(t0d, q0); sycl::free(t1d, q1);
    sycl::free(h0, ctx); sycl::free(h1, ctx);
}

static const int SIZES[] = { 5120, 15360, 61440 };  // floats: 1 row of a 5120-wide model, 3 rows (MTP n=2 verify), 12

static void ll_suite(const char * tag, sycl::queue & q0, sycl::queue & q1, u64 * box0, u64 * box1, int calls) {
    LL L;
    L.box[0] = box0; L.box[1] = box1;
    L.src[0] = sycl::malloc_device<float>(61440, q0); L.src[1] = sycl::malloc_device<float>(61440, q1);
    L.dst[0] = sycl::malloc_device<float>(61440, q0); L.dst[1] = sycl::malloc_device<float>(61440, q1);
    L.err[0] = sycl::malloc_device<u32>(1, q0); L.err[1] = sycl::malloc_device<u32>(1, q1);
    u32 tag0 = 1000;
    for (int nw : SIZES) {
        L.nw = nw;
        std::string a = std::string(tag) + "_ll2k", b = std::string(tag) + "_llfused";
        ll_bench(a.c_str(), q0, q1, L, calls, false, tag0); tag0 += calls + 16;
        ll_bench(b.c_str(), q0, q1, L, calls, true, tag0);  tag0 += calls + 16;
    }
    sycl::free(L.src[0], q0); sycl::free(L.src[1], q1); sycl::free(L.dst[0], q0); sycl::free(L.dst[1], q1);
    sycl::free(L.err[0], q0); sycl::free(L.err[1], q1);
}

// a / b reset through their owner queue (nullptr = host memory, std::memset)
static void pp_suite(const char * tag, sycl::queue & q0, sycl::queue & q1, u64 * a, sycl::queue * qa, u64 * b,
                     sycl::queue * qb, bool try_volatile) {
    u32 * e0 = sycl::malloc_device<u32>(1, q0), * e1 = sycl::malloc_device<u32>(1, q1);
    for (int v = 0; v < (try_volatile ? 2 : 1); ++v) {
        for (int K : { 128, 4096 }) {
            q0.memset(e0, 0, 4).wait(); q1.memset(e1, 0, 4).wait();
            if (qa) qa->memset(a, 0, 8).wait(); else std::memset(a, 0, 8);
            if (qb) qb->memset(b, 0, 8).wait(); else std::memset(b, 0, 8);
            double rt = 0; u32 r0 = 0, r1 = 0;
            pingpong(q0, q1, a, b, e0, e1, K, v == 1, rt, r0, r1);
            KV("%s_pingpong mode=%s hops=%d rt_us=%.3f oneway_us=%.3f err0=%u err1=%u", tag, v ? "volatile" : "atomic_sys",
               K, rt, rt / 2, r0, r1);
        }
    }
    sycl::free(e0, q0); sycl::free(e1, q1);
}

static void empty_launch(sycl::queue & q0, sycl::queue & q1) {
    for (int w = 0; w < 2; ++w) {
        const double t = now_s();
        for (int i = 0; i < 512; ++i) { q0.single_task([] {}); q1.single_task([] {}); }
        q0.wait(); q1.wait();
        if (w) KV("empty_kernel_pair per_us=%.2f", (now_s() - t) * 1e6 / 512);
    }
}

// ---- sections --------------------------------------------------------------------------------------------
static int sec_info(std::vector<sycl::device> & g) {
    for (size_t i = 0; i < g.size(); ++i) {
        ze_pci_ext_properties_t pci = { ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES };
        zeDevicePciGetPropertiesExt(zdev(g[i]), &pci);
        ze_device_memory_access_properties_t m = { ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES };
        zeDeviceGetMemoryAccessProperties(zdev(g[i]), &m);
        KV("dev%zu name=\"%s\" pci=%04x:%02x:%02x.%x host_caps=0x%x device_caps=0x%x shared_single=0x%x "
           "shared_cross=0x%x shared_system=0x%x", i, g[i].get_info<sycl::info::device::name>().c_str(),
           pci.address.domain, pci.address.bus, pci.address.device, pci.address.function, m.hostAllocCapabilities,
           m.deviceAllocCapabilities, m.sharedSingleDeviceAllocCapabilities, m.sharedCrossDeviceAllocCapabilities,
           m.sharedSystemAllocCapabilities);
    }
    for (int i = 0; i < 2; ++i) {
        const int j = 1 - i;
        ze_bool_t can = 0;
        ze_result_t r = zeDeviceCanAccessPeer(zdev(g[i]), zdev(g[j]), &can);
        ze_device_p2p_properties_t pp = { ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES };
        ze_result_t r2 = zeDeviceGetP2PProperties(zdev(g[i]), zdev(g[j]), &pp);
        KV("peer %d->%d can_access=%d rc=0x%x p2p_flags=0x%x rc2=0x%x", i, j, (int) can, (unsigned) r, pp.flags,
           (unsigned) r2);
        KV("sycl_peer %d->%d access=%d atomics=%d", i, j,
           (int) g[i].ext_oneapi_can_access_peer(g[j], sycl::ext::oneapi::peer_access::access_supported),
           (int) g[i].ext_oneapi_can_access_peer(g[j], sycl::ext::oneapi::peer_access::atomics_supported));
    }
    return 0;
}

static int sec_shared(std::vector<sycl::device> & g, int calls) {
    sycl::context ctx({ g[0], g[1] });
    sycl::queue q0(ctx, g[0], sycl::property::queue::in_order{}), q1(ctx, g[1], sycl::property::queue::in_order{});
    empty_launch(q0, q1);
    u64 * flags = sycl::malloc_host<u64>(64, ctx);   // a = flags[0], b = flags[16] (separate 128-B lines)
    std::memset(flags, 0, 64 * 8);
    pp_suite("shared_host", q0, q1, flags, nullptr, flags + 16, nullptr, true);
    const size_t words = (size_t) NSLOT * 61440;
    u64 * box0 = sycl::malloc_host<u64>(words, ctx), * box1 = sycl::malloc_host<u64>(words, ctx);
    std::memset(box0, 0, words * 8); std::memset(box1, 0, words * 8);
    ll_suite("shared_host", q0, q1, box0, box1, calls);
    for (int nw : SIZES) legacy_shared(q0, q1, ctx, nw, calls);
    return 0;
}

static int sec_p2p(std::vector<sycl::device> & g, int calls) {
    if (!g[0].ext_oneapi_can_access_peer(g[1]) || !g[1].ext_oneapi_can_access_peer(g[0])) {
        KV("p2p skipped=%d reason=%s", 1, "ext_oneapi_can_access_peer=0");
        return 0;
    }
    try { g[0].ext_oneapi_enable_peer_access(g[1]); g[1].ext_oneapi_enable_peer_access(g[0]); }
    catch (const sycl::exception & e) { KV("p2p enable_peer_access_error=\"%s\"", e.what()); return 0; }
    sycl::context ctx({ g[0], g[1] });
    sycl::queue q0(ctx, g[0], sycl::property::queue::in_order{}), q1(ctx, g[1], sycl::property::queue::in_order{});
    // push model: the flag a card waits on lives in its OWN VRAM; the peer writes it across PCIe
    u64 * f0 = sycl::malloc_device<u64>(16, q0), * f1 = sycl::malloc_device<u64>(16, q1);
    // pingpong(a, b): q0 stores a and spins on b; q1 spins on a, stores b -> a in dev1 VRAM, b in dev0 VRAM
    pp_suite("p2p_push", q0, q1, f1, &q1, f0, &q0, false);
    const size_t words = (size_t) NSLOT * 61440;
    // LL push: card d writes its words into box[d], which the peer reads -> put box[d] in the PEER's VRAM
    u64 * box0 = sycl::malloc_device<u64>(words, q1), * box1 = sycl::malloc_device<u64>(words, q0);
    q1.memset(box0, 0, words * 8).wait(); q0.memset(box1, 0, words * 8).wait();
    ll_suite("p2p_push", q0, q1, box0, box1, calls);
    // copy engine peer copy
    for (int nw : SIZES) {
        float * a = sycl::malloc_device<float>(nw, q0), * b = sycl::malloc_device<float>(nw, q1);
        q0.memcpy(b, a, nw * 4).wait();
        const double t = now_s();
        for (int c = 0; c < calls; ++c) q0.memcpy(b, a, nw * 4);
        q0.wait();
        KV("p2p_d2d_memcpy nbytes=%d per_call_us=%.2f GBps=%.2f", nw * 4, (now_s() - t) * 1e6 / calls,
           (double) nw * 4 * calls / (now_s() - t) / 1e9);
        sycl::free(a, q0); sycl::free(b, q1);
    }
    return 0;
}

struct Sep {
    sycl::context c0, c1;
    sycl::queue q0, q1;
    Sep(std::vector<sycl::device> & g)
        : c0(g[0]), c1(g[1]), q0(c0, g[0], sycl::property::queue::in_order{}),
          q1(c1, g[1], sycl::property::queue::in_order{}) {}
};

static int sec_sep_legacy(std::vector<sycl::device> & g, int calls) {
    Sep s(g);
    empty_launch(s.q0, s.q1);
    for (int nw : SIZES) {
        float * s0 = sycl::malloc_device<float>(nw, s.q0), * s1 = sycl::malloc_device<float>(nw, s.q1);
        float * t0 = sycl::malloc_device<float>(nw, s.q0), * t1 = sycl::malloc_device<float>(nw, s.q1);
        float * o0 = sycl::malloc_host<float>(nw, s.c0), * o1 = sycl::malloc_host<float>(nw, s.c1);
        float * i0 = sycl::malloc_host<float>(nw, s.c0), * i1 = sycl::malloc_host<float>(nw, s.c1);
        s.q0.memset(s0, 0, nw * 4).wait(); s.q1.memset(s1, 0, nw * 4).wait();
        double wait_s = 0;
        const double t = now_s();
        for (int c = 0; c < calls; ++c) {
            auto e0 = s.q0.memcpy(o0, s0, nw * 4);
            auto e1 = s.q1.memcpy(o1, s1, nw * 4);
            const double w = now_s();
            e0.wait(); e1.wait();
            wait_s += now_s() - w;
            std::memcpy(i0, o1, nw * 4); std::memcpy(i1, o0, nw * 4);
            s.q0.memcpy(t0, i0, nw * 4); s.q1.memcpy(t1, i1, nw * 4);
            s.q0.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { s0[i] += t0[i]; });
            s.q1.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { s1[i] += t1[i]; });
        }
        s.q0.wait(); s.q1.wait();
        KV("sep_legacy nbytes=%d calls=%d per_call_us=%.2f host_wait_us_per_call=%.2f", nw * 4, calls,
           (now_s() - t) * 1e6 / calls, wait_s * 1e6 / calls);
        sycl::free(s0, s.q0); sycl::free(s1, s.q1); sycl::free(t0, s.q0); sycl::free(t1, s.q1);
        sycl::free(o0, s.c0); sycl::free(o1, s.c1); sycl::free(i0, s.c0); sycl::free(i1, s.c1);
    }
    return 0;
}

static int sec_sep_bridge(std::vector<sycl::device> & g, int calls) {
    Sep s(g);
    sycl::context cb({ g[0], g[1] });
    u64 * flags = sycl::malloc_host<u64>(64, cb);
    std::memset(flags, 0, 64 * 8);
    pp_suite("sep_bridge", s.q0, s.q1, flags, nullptr, flags + 16, nullptr, false);
    const size_t words = (size_t) NSLOT * 61440;
    u64 * box0 = sycl::malloc_host<u64>(words, cb), * box1 = sycl::malloc_host<u64>(words, cb);
    std::memset(box0, 0, words * 8); std::memset(box1, 0, words * 8);
    ll_suite("sep_bridge", s.q0, s.q1, box0, box1, calls);
    return 0;
}

static int sec_sep_import(std::vector<sycl::device> & g, int calls) {
    Sep s(g);
    const size_t words = (size_t) NSLOT * 61440, bytes = (2 * words + 64) * 8;
    const size_t al = (bytes + 2 * 1024 * 1024 - 1) & ~(size_t) (2 * 1024 * 1024 - 1);
    u64 * mem = (u64 *) std::aligned_alloc(2 * 1024 * 1024, al);
    std::memset(mem, 0, al);
    sycl::ext::oneapi::experimental::prepare_for_device_copy(mem, al, s.c0);
    sycl::ext::oneapi::experimental::prepare_for_device_copy(mem, al, s.c1);
    KV("sep_import imported_bytes=%zu", al);
    pp_suite("sep_import", s.q0, s.q1, mem, nullptr, mem + 16, nullptr, false);
    ll_suite("sep_import", s.q0, s.q1, mem + 64, mem + 64 + words, calls);
    return 0;
}

static int sec_sep_ipc(std::vector<sycl::device> & g, int calls) {
    Sep s(g);
    ze_context_handle_t z0 = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(s.c0);
    ze_context_handle_t z1 = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(s.c1);
    // box for card 0's words lives in dev1 VRAM (push), opened in ctx0 by IPC; flags likewise
    const size_t words = (size_t) NSLOT * 61440;
    u64 * box0_d1 = sycl::malloc_device<u64>(words + 64, s.q1);   // [0..63] flags, then the box
    s.q1.memset(box0_d1, 0, (words + 64) * 8).wait();
    ze_ipc_mem_handle_t h;
    ze_result_t r = zeMemGetIpcHandle(z1, box0_d1, &h);
    void * p0 = nullptr;
    ze_result_t r2 = r == ZE_RESULT_SUCCESS ? zeMemOpenIpcHandle(z0, zdev(g[0]), h, 0, &p0) : r;
    KV("sep_ipc get_rc=0x%x open_rc=0x%x ptr=%p", (unsigned) r, (unsigned) r2, p0);
    if (r2 != ZE_RESULT_SUCCESS || !p0) return 0;
    // the reverse direction: card 1's box in dev0 VRAM, opened in ctx1
    u64 * box1_d0 = sycl::malloc_device<u64>(words + 64, s.q0);
    s.q0.memset(box1_d0, 0, (words + 64) * 8).wait();
    ze_ipc_mem_handle_t h1;
    void * p1 = nullptr;
    ze_result_t r3 = zeMemGetIpcHandle(z0, box1_d0, &h1);
    ze_result_t r4 = r3 == ZE_RESULT_SUCCESS ? zeMemOpenIpcHandle(z1, zdev(g[1]), h1, 0, &p1) : r3;
    KV("sep_ipc rev_get_rc=0x%x rev_open_rc=0x%x ptr=%p", (unsigned) r3, (unsigned) r4, p1);
    if (r4 != ZE_RESULT_SUCCESS || !p1) return 0;
    // pingpong(a, b): q0 stores a (remote: dev1 VRAM via p0), q1 stores b (remote: dev0 VRAM via p1).
    // q0 spins on b -> it must read b locally = box1_d0; q1 spins on a locally = box0_d1. Use split pointers:
    // the kernel writes through the IPC pointer and reads through the local one.
    {
        u64 * a_w = (u64 *) p0, * a_r = box0_d1, * b_w = (u64 *) p1, * b_r = box1_d0;
        u32 * e0 = sycl::malloc_device<u32>(1, s.q0), * e1 = sycl::malloc_device<u32>(1, s.q1);
        for (int K : { 128, 4096 }) {
            s.q0.memset(e0, 0, 4).wait(); s.q1.memset(e1, 0, 4).wait();
            s.q0.memset(box1_d0, 0, 8).wait(); s.q1.memset(box0_d1, 0, 8).wait();
            auto k0 = s.q0.single_task([=] {
                for (int i = 1; i <= K; ++i) {
                    sys_ref<u64>(*a_w).store((u64) i);
                    u32 n = 0;
                    while (sys_ref<u64>(*b_r).load() != (u64) i && ++n < SPIN_LIM) {}
                    if (n >= SPIN_LIM) { dev_ref<u32>(*e0).fetch_or(1u); return; }
                }
            });
            auto k1 = s.q1.single_task([=] {
                for (int i = 1; i <= K; ++i) {
                    u32 n = 0;
                    while (sys_ref<u64>(*a_r).load() != (u64) i && ++n < SPIN_LIM) {}
                    if (n >= SPIN_LIM) { dev_ref<u32>(*e1).fetch_or(1u); return; }
                    sys_ref<u64>(*b_w).store((u64) i);
                }
            });
            const double t = now_s();
            k0.wait(); k1.wait();
            const double rt = (now_s() - t) * 1e6 / K;
            u32 r0 = 0, r1 = 0;
            s.q0.memcpy(&r0, e0, 4).wait(); s.q1.memcpy(&r1, e1, 4).wait();
            KV("sep_ipc_pingpong hops=%d rt_us=%.3f oneway_us=%.3f err0=%u err1=%u", K, rt, rt / 2, r0, r1);
        }
    }
    (void) calls;
    zeMemCloseIpcHandle(z0, p0);
    zeMemCloseIpcHandle(z1, p1);
    return 0;
}


// ---- v2: visibility matrix. Host memory from zeMemAllocHost with an allocation bias, writer variants ----------
enum Wr { W_RELAXED = 0, W_RELEASE, W_FENCE, W_XCHG, W_N };
static const char * wr_name[W_N] = { "relaxed", "release", "relaxed+fence_sys", "xchg" };
static inline void wr_store(u64 * p, u64 v, int w) {
    if (w == W_RELAXED) sys_ref<u64>(*p).store(v);
    else if (w == W_RELEASE) sys_ref<u64>(*p).store(v, sycl::memory_order::release);
    else if (w == W_FENCE) { sys_ref<u64>(*p).store(v); sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system); }
    else sys_ref<u64>(*p).exchange(v);
}
static void pingpong_w(sycl::queue & q0, sycl::queue & q1, u64 * a, u64 * b, u32 * e0, u32 * e1, int K, int w, u32 lim,
                       double & rt_us, u32 & r0, u32 & r1) {
    q0.memset(e0, 0, 4).wait(); q1.memset(e1, 0, 4).wait();
    *(volatile u64 *) a = 0; *(volatile u64 *) b = 0;
    auto k0 = q0.single_task([=] {
        for (int i = 1; i <= K; ++i) {
            wr_store(a, (u64) i, w);
            u32 n = 0;
            while (sys_ref<u64>(*b).load() != (u64) i && ++n < lim) {}
            if (n >= lim) { dev_ref<u32>(*e0).fetch_or(1u); return; }
        }
    });
    auto k1 = q1.single_task([=] {
        for (int i = 1; i <= K; ++i) {
            u32 n = 0;
            while (sys_ref<u64>(*a).load() != (u64) i && ++n < lim) {}
            if (n >= lim) { dev_ref<u32>(*e1).fetch_or(1u); return; }
            wr_store(b, (u64) i, w);
        }
    });
    const double t = now_s();
    k0.wait(); k1.wait();
    rt_us = (now_s() - t) * 1e6 / K;
    q0.memcpy(&r0, e0, 4).wait(); q1.memcpy(&r1, e1, 4).wait();
}
// LL with a writer variant (the put side), reader = relaxed system load
static void ll_bench_w(const char * name, sycl::queue & q0, sycl::queue & q1, u64 * box0, u64 * box1, int nw, int calls,
                       int w, bool fusedk, u32 lim, u32 & tag) {
    float * s0 = sycl::malloc_device<float>(nw, q0), * s1 = sycl::malloc_device<float>(nw, q1);
    u32 * e0 = sycl::malloc_device<u32>(1, q0), * e1 = sycl::malloc_device<u32>(1, q1);
    std::vector<float> h0(nw), h1(nw), r0(nw), r1(nw);
    for (int i = 0; i < nw; ++i) { h0[i] = 0.25f * (i % 977); h1[i] = 1.0f + 0.5f * (i % 613); }
    q0.memset(e0, 0, 4).wait(); q1.memset(e1, 0, 4).wait();
    // each call: out_d += peer, starting from h_d: after C calls out = 2^C-scaled... keep it exact: reset each call
    // is a host op, so instead put (s + c) and take into a separate dst (no in-place growth), as in v1
    float * d0 = sycl::malloc_device<float>(nw, q0), * d1 = sycl::malloc_device<float>(nw, q1);
    q0.memcpy(s0, h0.data(), nw * 4).wait(); q1.memcpy(s1, h1.data(), nw * 4).wait();
    auto one = [&](sycl::queue & q, int d, u32 t) {
        u64 * mine = (d == 0 ? box0 : box1) + (size_t) (t % NSLOT) * nw;
        const u64 * peer = (d == 0 ? box1 : box0) + (size_t) (t % NSLOT) * nw;
        float * s = d == 0 ? s0 : s1; float * o = d == 0 ? d0 : d1; u32 * err = d == 0 ? e0 : e1;
        const float c = (float) t;
        if (fusedk) {
            const int wg = nw >= 1024 ? 1024 : ((nw + 31) / 32) * 32;
            q.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
                const int x = it.get_local_id(0);
                for (int i = x; i < nw; i += wg) wr_store(mine + i, ll_word(s[i] + c, t), w);
                for (int i = x; i < nw; i += wg) {
                    u64 v; u32 n = 0;
                    while ((u32) ((v = sys_ref<u64>(*const_cast<u64 *>(peer + i)).load()) >> 32) != t && ++n < lim) {}
                    if (n >= lim) { dev_ref<u32>(*err).fetch_or(1u); return; }
                    o[i] = (s[i] + c) + sycl::bit_cast<float>((u32) v);
                }
            });
        } else {
            q.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { wr_store(mine + i, ll_word(s[i] + c, t), w); });
        }
    };
    auto take = [&](sycl::queue & q, int d, u32 t) {
        const u64 * peer = (d == 0 ? box1 : box0) + (size_t) (t % NSLOT) * nw;
        float * s = d == 0 ? s0 : s1; float * o = d == 0 ? d0 : d1; u32 * err = d == 0 ? e0 : e1;
        const float c = (float) t;
        q.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) {
            u64 v; u32 n = 0;
            while ((u32) ((v = sys_ref<u64>(*const_cast<u64 *>(peer + i)).load()) >> 32) != t && ++n < lim) {}
            if (n >= lim) { dev_ref<u32>(*err).fetch_or(1u); return; }
            o[i] = (s[i] + c) + sycl::bit_cast<float>((u32) v);
        });
    };
    for (int pass = 0; pass < 2; ++pass) {
        const int n = pass == 0 ? 4 : calls;
        const double t0 = now_s();
        for (int c = 0; c < n; ++c) {
            const u32 t = ++tag;
            one(q0, 0, t); one(q1, 1, t);
            if (!fusedk) { take(q0, 0, t); take(q1, 1, t); }
        }
        const double te = now_s() - t0;
        q0.wait(); q1.wait();
        const double tt = now_s() - t0;
        u32 x0 = 0, x1 = 0;
        q0.memcpy(&x0, e0, 4).wait(); q1.memcpy(&x1, e1, 4).wait();
        if (pass == 0 && (x0 || x1)) { KV("%s writer=%s nbytes=%d warm_err0=%u warm_err1=%u", name, wr_name[w], nw * 4, x0, x1); break; }
        if (pass == 1) {
            q0.memcpy(r0.data(), d0, nw * 4).wait(); q1.memcpy(r1.data(), d1, nw * 4).wait();
            const float c = (float) tag; int bad = 0;
            for (int i = 0; i < nw; ++i) if (r0[i] != (h0[i] + c) + (h1[i] + c) || r1[i] != (h1[i] + c) + (h0[i] + c)) ++bad;
            KV("%s writer=%s kernels=%s nbytes=%d calls=%d per_call_us=%.2f enqueue_us=%.2f err0=%u err1=%u bad=%d", name,
               wr_name[w], fusedk ? "fused" : "2k", nw * 4, n, tt * 1e6 / n, te * 1e6 / n, x0, x1, bad);
        }
    }
    sycl::free(s0, q0); sycl::free(s1, q1); sycl::free(d0, q0); sycl::free(d1, q1); sycl::free(e0, q0); sycl::free(e1, q1);
}

// zeMemAllocHost in a Level Zero context with the given flags (0, 2 = BIAS_UNCACHED, 4 = BIAS_WRITE_COMBINED)
static void * ze_host(ze_context_handle_t zc, size_t bytes, u32 flags) {
    ze_host_mem_alloc_desc_t d = { ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, flags };
    void * p = nullptr;
    ze_result_t r = zeMemAllocHost(zc, &d, bytes, 4096, &p);
    if (r != ZE_RESULT_SUCCESS) { KV("zeMemAllocHost flags=0x%x rc=0x%x", flags, (unsigned) r); return nullptr; }
    std::memset(p, 0, bytes);
    return p;
}

// vis / vis-sep: the matrix. sep = separate SYCL contexts per card + a bridge L0 context for the memory.
static int sec_vis(std::vector<sycl::device> & g, int calls, bool sep) {
    sycl::context cs({ g[0], g[1] });
    sycl::context c0 = sep ? sycl::context(g[0]) : cs, c1 = sep ? sycl::context(g[1]) : cs;
    sycl::queue q0(c0, g[0], sycl::property::queue::in_order{}), q1(c1, g[1], sycl::property::queue::in_order{});
    ze_context_handle_t zc = nullptr;
    if (sep) {
        ze_driver_handle_t drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(g[0].get_platform());
        ze_device_handle_t devs[2] = { zdev(g[0]), zdev(g[1]) };
        ze_context_desc_t cd = { ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0 };
        ze_result_t r = zeContextCreateEx(drv, &cd, 2, devs, &zc);
        KV("bridge zeContextCreateEx rc=0x%x", (unsigned) r);
        if (r != ZE_RESULT_SUCCESS) return 0;
    } else {
        zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(cs);
    }
    const char * tag = sep ? "vis_sep" : "vis_shared";
    u32 * e0 = sycl::malloc_device<u32>(1, q0), * e1 = sycl::malloc_device<u32>(1, q1);
    const u32 lim = 1u << 20;   // ~2 s at PCIe read latency: enough to call a variant invisible
    std::vector<std::pair<u32, int>> good;
    for (u32 fl : { 0u, 2u, 4u }) {
        u64 * f = (u64 *) ze_host(zc, 4096, fl);
        if (!f) continue;
        for (int w = 0; w < W_N; ++w) {
            double rt = 0; u32 r0 = 0, r1 = 0;
            pingpong_w(q0, q1, f, f + 16, e0, e1, 128, w, lim, rt, r0, r1);
            const bool ok = !r0 && !r1;
            if (ok) { pingpong_w(q0, q1, f, f + 16, e0, e1, 2048, w, lim, rt, r0, r1); }
            KV("%s_pingpong alloc_flags=0x%x writer=%s visible=%d rt_us=%.3f oneway_us=%.3f err0=%u err1=%u", tag, fl,
               wr_name[w], (int) (ok && !r0 && !r1), ok ? rt : -1.0, ok ? rt / 2 : -1.0, r0, r1);
            if (ok && !r0 && !r1) good.emplace_back(fl, w);
        }
        zeMemFree(zc, f);
    }
    // LL exchange for every visible combination (sizes: 1 row, 3 rows, 12 rows of 5120)
    u32 tagc = 0;
    for (auto [fl, w] : good) {
        const size_t words = (size_t) NSLOT * 61440;
        u64 * box = (u64 *) ze_host(zc, 2 * words * 8, fl);
        if (!box) continue;
        char nm[64];
        std::snprintf(nm, sizeof nm, "%s_ll alloc_flags=0x%x", tag, fl);
        for (int nw : SIZES) {
            ll_bench_w(nm, q0, q1, box, box + words, nw, calls, w, false, lim, tagc);
            ll_bench_w(nm, q0, q1, box, box + words, nw, calls, w, true, lim, tagc);
        }
        zeMemFree(zc, box);
    }
    if (sep) zeContextDestroy(zc);
    return 0;
}

// ---- v3: single-shot, time-bounded visibility tests with the CPU as the oracle ---------------------------------
// T1 writer: a GPU kernel stores flag=1 (writer variant), then stays alive spinning on a device-local counter for
//    ~`hold` loads; the CPU polls the flag and records when it sees it relative to the kernel's end.
// T2 reader: a GPU kernel spins on flag (reader variant) up to lim loads; the CPU stores flag=1 after 20 ms;
//    the kernel records the load count when it saw it (lim = never).
enum Rd { R_RELAXED = 0, R_ACQUIRE, R_FENCE, R_VOLATILE, R_N };
static const char * rd_name[R_N] = { "relaxed", "acquire", "fence_acq_sys+relaxed", "volatile" };
static inline u64 rd_load(u64 * p, int r) {
    if (r == R_RELAXED) return sys_ref<u64>(*p).load();
    if (r == R_ACQUIRE) return sys_ref<u64>(*p).load(sycl::memory_order::acquire);
    if (r == R_FENCE) { sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system); return sys_ref<u64>(*p).load(); }
    return *(volatile u64 *) p;
}
static int sec_vis3(std::vector<sycl::device> & g) {
    sycl::context cs({ g[0], g[1] });
    sycl::queue q0(cs, g[0], sycl::property::queue::in_order{}), q1(cs, g[1], sycl::property::queue::in_order{});
    ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(cs);
    u32 * dcnt = sycl::malloc_device<u32>(4, q0);
    u32 * rcnt = sycl::malloc_device<u32>(4, q1);
    for (u32 fl : { 0u, 2u, 4u }) {
        for (int src = 0; src < 2; ++src) {   // memory from zeMemAllocHost(flags) or sycl::malloc_host (src 1, flags n/a)
            if (src == 1 && fl != 0) continue;
            u64 * f = src == 0 ? (u64 *) ze_host(zc, 4096, fl) : sycl::malloc_host<u64>(512, cs);
            if (!f) continue;
            const char * sname = src == 0 ? "zeMemAllocHost" : "sycl_malloc_host";
            // T1: writer variants, on card 0 and card 1
            for (int card = 0; card < 2; ++card) {
                sycl::queue & q = card == 0 ? q0 : q1;
                u32 * cnt = card == 0 ? dcnt : rcnt;
                for (int w = 0; w < W_N; ++w) {
                    *(volatile u64 *) f = 0;
                    q.memset(cnt, 0, 16).wait();
                    const u32 hold = 1u << 20;
                    const int ww = w;
                    const double t0 = now_s();
                    sycl::event e = q.single_task([=] {
                        wr_store(f, 1ull, ww);
                        u32 k = 0;
                        for (u32 i = 0; i < hold; ++i) k += dev_ref<u32>(cnt[0]).load() + 1;
                        cnt[1] = k;
                    });
                    double seen = -1;
                    while (now_s() - t0 < 20.0) {
                        if (*(volatile u64 *) f == 1) { seen = now_s() - t0; break; }
                        if (e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) {
                            // kernel over: one last look
                            if (*(volatile u64 *) f == 1) seen = now_s() - t0;
                            break;
                        }
                    }
                    e.wait();
                    const double tend = now_s() - t0;
                    const double seen2 = (*(volatile u64 *) f == 1) ? tend : -1;
                    KV("T1 mem=%s flags=0x%x card=%d writer=%s cpu_saw_during_kernel=%d seen_ms=%.3f kernel_ms=%.3f visible_after_end=%d",
                       sname, fl, card, wr_name[w], (int) (seen >= 0 && seen < tend - 1e-4), seen * 1e3, tend * 1e3, (int) (seen2 >= 0));
                }
            }
            // T2: reader variants on card 0 and 1, CPU writes after 20 ms
            for (int card = 0; card < 2; ++card) {
                sycl::queue & q = card == 0 ? q0 : q1;
                u32 * cnt = card == 0 ? dcnt : rcnt;
                for (int r = 0; r < R_N; ++r) {
                    *(volatile u64 *) f = 0;
                    q.memset(cnt, 0, 16).wait();
                    const u32 lim = 1u << 19;   // < 1 s at ~1.7 us a load: a stuck spin cannot hold the card
                    const int rr = r;
                    const double t0 = now_s();
                    sycl::event e = q.single_task([=] {
                        u32 n = 0;
                        while (rd_load(f, rr) != 1ull && ++n < lim) {}
                        cnt[0] = n;
                    });
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    *(volatile u64 *) f = 1;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    const double tw = now_s() - t0;
                    e.wait();
                    const double tend = now_s() - t0;
                    u32 n = 0;
                    q.memcpy(&n, cnt, 4).wait();
                    KV("T2 mem=%s flags=0x%x card=%d reader=%s saw=%d loads=%u kernel_ms=%.3f cpu_wrote_at_ms=%.3f ns_per_load=%.1f",
                       sname, fl, card, rd_name[r], (int) (n < lim), n, tend * 1e3, tw * 1e3, n ? tend * 1e9 / n : 0.0);
                }
            }
            if (src == 0) zeMemFree(zc, f); else sycl::free(f, cs);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    const std::string sec = argc > 1 ? argv[1] : "info";
    const int calls = argc > 2 ? std::atoi(argv[2]) : 512;
    watchdog(argc > 3 ? std::atoi(argv[3]) : 90, argv[1] ? argv[1] : "info");
    auto g = gpus();
    KV("section=%s gpus=%zu calls=%d", sec.c_str(), g.size(), calls);
    if (g.size() < 2) { KV("error=%s", "need two level_zero gpus"); return 2; }
    try {
        if (sec == "info") return sec_info(g);
        if (sec == "vis") return sec_vis(g, calls, false);
        if (sec == "vis3") return sec_vis3(g);
        if (sec == "vis-sep") return sec_vis(g, calls, true);
        if (sec == "shared") return sec_shared(g, calls);
        if (sec == "p2p") return sec_p2p(g, calls);
        if (sec == "sep-legacy") return sec_sep_legacy(g, calls);
        if (sec == "sep-bridge") return sec_sep_bridge(g, calls);
        if (sec == "sep-import") return sec_sep_import(g, calls);
        if (sec == "sep-ipc") return sec_sep_ipc(g, calls);
    } catch (const sycl::exception & e) {
        KV("section=%s sycl_exception=\"%s\"", sec.c_str(), e.what());
        return 3;
    }
    KV("error=unknown_section %s", sec.c_str());
    return 2;
}
