// b50-link device ring wiring (see b50link.hpp). The tag/slot/size policy, error fallback, counters and the
// bridge allocation live in Rust (libb50link.so, b50l_devring_*); here are only the two SYCL kernels and the glue.
#include "b50link.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <thread>
#include <vector>

namespace {

struct devring_call {   // = rust DevringCall
    uint64_t *       put[2];
    const uint64_t * take[2];
    uint32_t         tag;
    uint32_t         mode;   // 0 legacy, 1 two kernels, 2 fused
};

struct devring_api {
    void * (*new_)(void *, size_t, uint32_t, uint32_t, uint32_t);
    size_t (*bytes)(uint32_t, uint32_t);
    uint32_t (*next)(const void *, uint32_t, devring_call *);
    uint32_t * (*err_word)(const void *, uint32_t);
    void (*disable)(const void *);
    void (*free_)(void *);
    void * (*alloc_bridge)(void *, void *, void *, size_t, void **);
    void (*free_bridge)(void *, void *);
};

using u64 = uint64_t;
using u32 = uint32_t;
template <class T>
using sys_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>;

inline u64 ll_word(float v, u32 tag) { return ((u64) tag << 32) | (u64) sycl::bit_cast<u32>(v); }

// card side of one exchange: words out, then the peer's words in (spin on the tag), out += peer
void put(sycl::queue * q, float * out, u64 * box, u32 tag, int64_t n) {
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { sys_ref<u64>(box[i]).store(ll_word(out[i], tag)); });
}
void take(sycl::queue * q, float * out, const u64 * box, u32 tag, int64_t n, u32 * err, u32 lim) {
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        u64 w; u32 k = 0;
        while ((u32) ((w = sys_ref<u64>(*const_cast<u64 *>(box + i)).load()) >> 32) != tag && ++k < lim) {}
        if (k >= lim) { sys_ref<u32>(*err).store(1u); }
        out[i] += sycl::bit_cast<float>((u32) w);
    });
}
// one launch, one work-group (no cross-group residency assumption): each item puts then takes its own indices
void fused(sycl::queue * q, float * out, u64 * mine, const u64 * peer, u32 tag, int64_t n, u32 * err, u32 lim) {
    const int64_t wg = n >= 1024 ? 1024 : ((n + 31) / 32) * 32;
    q->parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_local_id(0);
        for (int64_t i = t; i < n; i += wg) sys_ref<u64>(mine[i]).store(ll_word(out[i], tag));
        for (int64_t i = t; i < n; i += wg) {
            u64 w; u32 k = 0;
            while ((u32) ((w = sys_ref<u64>(*const_cast<u64 *>(peer + i)).load()) >> 32) != tag && ++k < lim) {}
            if (k >= lim) { sys_ref<u32>(*err).store(1u); }
            out[i] += sycl::bit_cast<float>((u32) w);
        }
    });
}

u32 env_u32(const char * name, u32 def) {
    const char * e = std::getenv(name);
    return (e && *e) ? (u32) std::strtoul(e, nullptr, 0) : def;
}

}  // namespace

struct ggml_sycl_b50link_devring {
    devring_api api{};
    void *      lib = nullptr;
    void *      ring = nullptr;
    void *      mem = nullptr;
    void *      bridge_ctx = nullptr;   // ze context when the memory came from b50l_devring_alloc_bridge
    sycl::context shared_ctx;           // when both queues share one SYCL context (sycl::malloc_host there)
    bool        shared = false;
    u32 *       err[2] = {};
    u32         spin_lim = 0;
};

static bool devring_enqueue(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1, float * out0,
                            float * out1, int64_t nelem) {
    devring_call c;
    if (r->api.next(r->ring, (uint32_t) nelem, &c) == 0) {
        return false;
    }
    if (c.mode == 2) {
        fused(q0, out0, c.put[0], c.take[0], c.tag, nelem, r->err[0], r->spin_lim);
        fused(q1, out1, c.put[1], c.take[1], c.tag, nelem, r->err[1], r->spin_lim);
    } else {
        // both puts before either take: no host wait sits between a card's take and the peer's put
        put(q0, out0, c.put[0], c.tag, nelem);
        put(q1, out1, c.put[1], c.tag, nelem);
        take(q0, out0, c.take[0], c.tag, nelem, r->err[0], r->spin_lim);
        take(q1, out1, c.take[1], c.tag, nelem, r->err[1], r->spin_lim);
    }
    return true;
}

// wait for an event with a deadline (init only). false on timeout.
static bool wait_deadline(sycl::event & e, double secs) {
    const auto t0 = std::chrono::steady_clock::now();
    while (e.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > secs) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

static void devring_release(ggml_sycl_b50link_devring * r) {
    if (r->ring) r->api.free_(r->ring);
    if (r->mem) {
        if (r->shared) sycl::free(r->mem, r->shared_ctx);
        else if (r->api.free_bridge) r->api.free_bridge(r->bridge_ctx, r->mem);
    }
    r->ring = r->mem = r->bridge_ctx = nullptr;
}

// one exchange per mode on known data, both queues, deadline-bounded; true when both cards hold the exact sums
static bool devring_self_test(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1, u32 fused_max,
                              std::string & why) {
    for (int64_t n : { (int64_t) 4096, (int64_t) (fused_max ? fused_max : 64) }) {
        std::vector<float> a(n), b(n), r0(n), r1(n);
        for (int64_t i = 0; i < n; ++i) { a[i] = 0.25f * (float) (i % 977); b[i] = 1.0f + 0.5f * (float) (i % 613); }
        float * d0 = sycl::malloc_device<float>(n, *q0);
        float * d1 = sycl::malloc_device<float>(n, *q1);
        q0->memcpy(d0, a.data(), n * 4).wait();
        q1->memcpy(d1, b.data(), n * 4).wait();
        const bool ok_enq = devring_enqueue(r, q0, q1, d0, d1, n);
        sycl::event e0 = q0->ext_oneapi_submit_barrier();
        sycl::event e1 = q1->ext_oneapi_submit_barrier();
        const bool done = ok_enq && wait_deadline(e0, 20.0) && wait_deadline(e1, 20.0);
        bool exact = false;
        if (done) {
            q0->memcpy(r0.data(), d0, n * 4).wait();
            q1->memcpy(r1.data(), d1, n * 4).wait();
            exact = *r->err[0] == 0 && *r->err[1] == 0;
            for (int64_t i = 0; exact && i < n; ++i) exact = r0[i] == a[i] + b[i] && r1[i] == b[i] + a[i];
        }
        if (!done) {
            // a stuck spin ends at the spin limit; give it that long before freeing anything it may touch
            why = ok_enq ? "self-test timed out" : "ring refused the self-test size";
            q0->wait(); q1->wait();
        }
        sycl::free(d0, *q0);
        sycl::free(d1, *q1);
        if (!done) return false;
        if (!exact) { why = "self-test sums wrong (err " + std::to_string(*r->err[0]) + "/" + std::to_string(*r->err[1]) + ")"; return false; }
    }
    return true;
}

ggml_sycl_b50link_devring * ggml_sycl_b50link_devring_init(sycl::queue * q0, sycl::queue * q1) {
    const char * on = std::getenv("GGML_SYCL_B50LINK");
    if (!on || std::strcmp(on, "1") != 0) return nullptr;
    auto * r = new ggml_sycl_b50link_devring;
    std::string why;
    do {
        const char * env = std::getenv("B50LINK_LIB");
        std::string path = (env && *env) ? env : "/app/libb50link.so";
        r->lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!r->lib && !(env && *env)) r->lib = dlopen("libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!r->lib) { const char * e = dlerror(); why = std::string("dlopen: ") + (e ? e : "?"); break; }
        bool miss = false;
        auto sym = [&](const char * n) { void * p = dlsym(r->lib, n); if (!p) { why = std::string("missing ") + n; miss = true; } return p; };
        r->api.new_         = (decltype(r->api.new_)) sym("b50l_devring_new");
        r->api.bytes        = (decltype(r->api.bytes)) sym("b50l_devring_bytes");
        r->api.next         = (decltype(r->api.next)) sym("b50l_devring_next");
        r->api.err_word     = (decltype(r->api.err_word)) sym("b50l_devring_err_word");
        r->api.disable      = (decltype(r->api.disable)) sym("b50l_devring_disable");
        r->api.free_        = (decltype(r->api.free_)) sym("b50l_devring_free");
        r->api.alloc_bridge = (decltype(r->api.alloc_bridge)) sym("b50l_devring_alloc_bridge");
        r->api.free_bridge  = (decltype(r->api.free_bridge)) sym("b50l_devring_free_bridge");
        if (miss) break;

        // F32 small path only (the caller routes < 32768 elements here; bigger ones stay on the BF16 exchange)
        const u32 max_words = env_u32("GGML_SYCL_B50LINK_MAX_WORDS", 32768);
        const u32 n_slot    = env_u32("GGML_SYCL_B50LINK_SLOTS", 4);
        const u32 fused_max = env_u32("GGML_SYCL_B50LINK_FUSED_MAX", 0);
        r->spin_lim         = env_u32("GGML_SYCL_B50LINK_SPIN", 1u << 26);
        const size_t bytes  = r->api.bytes(max_words, n_slot);

        r->shared = q0->get_context() == q1->get_context();
        if (r->shared) {
            r->shared_ctx = q0->get_context();
            r->mem = sycl::malloc_host(bytes, r->shared_ctx);
        } else {
            // separate SYCL contexts (the 27B config): host memory in a Level Zero context over both cards
            namespace s = sycl;
            auto drv = s::get_native<s::backend::ext_oneapi_level_zero>(q0->get_device().get_platform());
            auto z0  = s::get_native<s::backend::ext_oneapi_level_zero>(q0->get_device());
            auto z1  = s::get_native<s::backend::ext_oneapi_level_zero>(q1->get_device());
            r->mem = r->api.alloc_bridge((void *) drv, (void *) z0, (void *) z1, bytes, &r->bridge_ctx);
        }
        if (!r->mem) { why = "ring memory allocation failed"; break; }
        r->ring = r->api.new_(r->mem, bytes, max_words, n_slot, fused_max);
        if (!r->ring) { why = "b50l_devring_new failed"; break; }
        r->err[0] = r->api.err_word(r->ring, 0);
        r->err[1] = r->api.err_word(r->ring, 1);
        if (!devring_self_test(r, q0, q1, fused_max, why)) {
            r->api.disable(r->ring);
            break;
        }
        std::fprintf(stderr, "b50link devring: active (%s memory, %u words max, %u slots, fused <= %u words, spin %u)\n",
                     r->shared ? "shared-context host" : "bridge-context host", max_words, n_slot, fused_max, r->spin_lim);
        return r;
    } while (false);
    std::fprintf(stderr, "b50link devring: OFF, legacy exchange (%s)\n", why.c_str());
    devring_release(r);
    if (r->lib) dlclose(r->lib);
    delete r;
    return nullptr;
}

bool ggml_sycl_b50link_devring_allreduce(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1,
                                         float * out0, float * out1, int64_t nelem) {
    return r && devring_enqueue(r, q0, q1, out0, out1, nelem);
}

void ggml_sycl_b50link_devring_free(ggml_sycl_b50link_devring * r) {
    if (!r) return;
    devring_release(r);   // prints the ring report
    // keep libb50link.so loaded: process exit is near, and its report already ran
    delete r;
}
