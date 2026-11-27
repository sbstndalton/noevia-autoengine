// b50-link device ring wiring (see b50link.hpp). The tag/slot/size policy, error fallback, counters and the
// bridge allocation live in Rust (libb50link.so, b50l_devring_*); here are only the two SYCL kernels and the glue.
#include "b50link.hpp"
#include "ggml-impl.h"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <memory>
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
    void * (*alloc_bridge)(void *, void *, void *, size_t, uint32_t, void **);
    void (*free_bridge)(void *, void *);
};

using u64 = uint64_t;
using u32 = uint32_t;
template <class T>
using dev_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;
template <class T>
using sys_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>;

inline u64 ll_word(float v, u32 tag) { return ((u64) tag << 32) | (u64) sycl::bit_cast<u32>(v); }

// card side of one exchange: words out, then the peer's words in (spin on the tag), out += peer
void put(sycl::queue * q, float * out, u64 * box, u32 tag, int64_t n) {
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { sys_ref<u64>(box[i]).store(ll_word(out[i], tag)); });
}
// The wait: spin on the word's tag; every 64 loads also look at the card's sticky abort word (device memory). On the
// spin limit (~1.8 s at 2^20 PCIe loads) the item sets abort + the ring's error word and gives up; every later take on
// that card then exits at once, so a broken ring cannot hold a card for long. The host sees the error word on the next
// allreduce and switches to the legacy exchange for good (the sums of the timed-out call are wrong).
inline bool spin_word(const u64 * p, u32 tag, u32 lim, u32 * abort, u32 * err, u64 & w) {
    u32 k = 0;
    while ((u32) ((w = sys_ref<u64>(*const_cast<u64 *>(p)).load()) >> 32) != tag) {
        if ((++k & 63) == 0 && (k >= lim || dev_ref<u32>(*abort).load() != 0)) {
            dev_ref<u32>(*abort).store(1u);
            sys_ref<u32>(*err).store(1u);
            return false;
        }
    }
    return true;
}
void take(sycl::queue * q, float * out, const u64 * box, u32 tag, int64_t n, u32 * abort, u32 * err, u32 lim) {
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        if (dev_ref<u32>(*abort).load() != 0) return;
        u64 w;
        if (spin_word(box + i, tag, lim, abort, err, w)) out[i] += sycl::bit_cast<float>((u32) w);
    });
}
// one launch, one work-group (no cross-group residency assumption): each item puts then takes its own indices
void fused(sycl::queue * q, float * out, u64 * mine, const u64 * peer, u32 tag, int64_t n, u32 * abort, u32 * err,
           u32 lim) {
    const int64_t wg = n >= 1024 ? 1024 : ((n + 31) / 32) * 32;
    q->parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_local_id(0);
        for (int64_t i = t; i < n; i += wg) sys_ref<u64>(mine[i]).store(ll_word(out[i], tag));
        if (dev_ref<u32>(*abort).load() != 0) return;
        for (int64_t i = t; i < n; i += wg) {
            u64 w;
            if (!spin_word(peer + i, tag, lim, abort, err, w)) return;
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
    u32         flags = 0;
    u32 *       err[2] = {};
    u32 *       abort_[2] = {};   // per-card sticky abort word, device memory of that card
    sycl::queue * q[2] = {};
    u32         spin_lim = 0;
};

static bool devring_enqueue(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1, float * out0,
                            float * out1, int64_t nelem) {
    devring_call c;
    if (r->api.next(r->ring, (uint32_t) nelem, &c) == 0) {
        return false;
    }
    if (c.mode == 2) {
        fused(q0, out0, c.put[0], c.take[0], c.tag, nelem, r->abort_[0], r->err[0], r->spin_lim);
        fused(q1, out1, c.put[1], c.take[1], c.tag, nelem, r->abort_[1], r->err[1], r->spin_lim);
    } else {
        // both puts before either take: no host wait sits between a card's take and the peer's put
        put(q0, out0, c.put[0], c.tag, nelem);
        put(q1, out1, c.put[1], c.tag, nelem);
        take(q0, out0, c.take[0], c.tag, nelem, r->abort_[0], r->err[0], r->spin_lim);
        take(q1, out1, c.take[1], c.tag, nelem, r->abort_[1], r->err[1], r->spin_lim);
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
    for (int d = 0; d < 2; ++d) {
        if (r->abort_[d]) sycl::free(r->abort_[d], *r->q[d]);
        r->abort_[d] = nullptr;
    }
    if (r->mem) {
        if (r->api.free_bridge) r->api.free_bridge(r->bridge_ctx, r->mem);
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
        r->spin_lim         = env_u32("GGML_SYCL_B50LINK_SPIN", 1u << 20);
        const size_t bytes  = r->api.bytes(max_words, n_slot);

        // host memory in a Level Zero context over both cards: reachable from both cards' kernels whether the engine
        // shares one SYCL context or keeps one per card (the 27B config). The allocation bias decides whether a
        // card's stores reach memory while its kernel still runs (probe s0 vis3): 2 = BIAS_UNCACHED.
        const u32 flags = r->flags = env_u32("GGML_SYCL_B50LINK_ALLOC_FLAGS", 2);
        {
            namespace s = sycl;
            auto drv = s::get_native<s::backend::ext_oneapi_level_zero>(q0->get_device().get_platform());
            auto z0  = s::get_native<s::backend::ext_oneapi_level_zero>(q0->get_device());
            auto z1  = s::get_native<s::backend::ext_oneapi_level_zero>(q1->get_device());
            r->mem = r->api.alloc_bridge((void *) drv, (void *) z0, (void *) z1, bytes, flags, &r->bridge_ctx);
        }
        if (!r->mem) { why = "ring memory allocation failed"; break; }
        r->ring = r->api.new_(r->mem, bytes, max_words, n_slot, fused_max);
        if (!r->ring) { why = "b50l_devring_new failed"; break; }
        r->err[0] = r->api.err_word(r->ring, 0);
        r->err[1] = r->api.err_word(r->ring, 1);
        r->q[0] = q0;
        r->q[1] = q1;
        r->abort_[0] = sycl::malloc_device<u32>(1, *q0);
        r->abort_[1] = sycl::malloc_device<u32>(1, *q1);
        if (!r->abort_[0] || !r->abort_[1]) { why = "abort word allocation failed"; break; }
        q0->memset(r->abort_[0], 0, 4).wait();
        q1->memset(r->abort_[1], 0, 4).wait();
        if (!devring_self_test(r, q0, q1, fused_max, why)) {
            r->api.disable(r->ring);
            break;
        }
        std::fprintf(stderr, "b50link devring: active (bridge host memory, alloc flags 0x%x, %u words max, %u slots, "
                     "fused <= %u words, spin %u)\n", r->flags, max_words, n_slot, fused_max, r->spin_lim);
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

// ---- per-op profile glue -----------------------------------------------------------------------------------------
#include "ggml.h"

namespace {
struct prof_api {
    bool on = false;
    int max_rows = 0;
    void (*add)(const char *, uint64_t, uint64_t) = nullptr;
    void (*dump)() = nullptr;
};
const prof_api & prof() {
    static const prof_api p = [] {
        prof_api a;
        const char * e = std::getenv("GGML_SYCL_OP_PROFILE");
        if (!e || std::strcmp(e, "1") != 0) return a;
        if (const char * mr = std::getenv("GGML_SYCL_OP_PROFILE_MAX_ROWS")) {
            a.max_rows = std::atoi(mr);
        }
        const char * env = std::getenv("B50LINK_LIB");
        void * h = dlopen((env && *env) ? env : "/app/libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libb50link.so", RTLD_NOW | RTLD_LOCAL);
        a.add  = h ? (void (*)(const char *, uint64_t, uint64_t)) dlsym(h, "b50l_prof_add") : nullptr;
        a.dump = h ? (void (*)()) dlsym(h, "b50l_prof_dump") : nullptr;
        a.on = a.add != nullptr;
        std::fprintf(stderr, "b50link op profile: %s (max_rows=%d)\n",
                     a.on ? "ON (queue synced after every op: timings only)" : "requested but libb50link.so/b50l_prof_add missing",
                     a.max_rows);
        return a;
    }();
    return p;
}
static inline long long prof_node_rows(const ggml_tensor * node) {
    if (!node) return 0;
    if (node->op == GGML_OP_MUL_MAT_ID && node->src[1]) return node->src[1]->ne[2];
    if (node->op == GGML_OP_MUL_MAT && node->src[1]) return node->src[1]->ne[1];
    if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[0]) return node->src[0]->ne[1];
    return node->ne[1];
}
}  // namespace

bool ggml_sycl_b50link_prof_on() { return prof().on; }

bool ggml_sycl_b50link_prof_node_on(const ggml_tensor * node) {
    const auto & p = prof();
    if (!p.on) return false;
    if (p.max_rows > 0 && node && prof_node_rows(node) > p.max_rows) return false;
    return true;
}

void ggml_sycl_b50link_prof_record(const char * op, const ggml_tensor * node, int fused, int dev, uint64_t ns, uint64_t over_ns) {
    const auto & p = prof();
    if (!p.on) return;
    char key[256];
    if (op) {   // caller-labelled span (the allreduce)
        std::snprintf(key, sizeof key, "%s|dev%d|rows%lld|%lldB", op, dev, node ? (long long) node->ne[1] : 0LL,
                      node ? (long long) ggml_nbytes(node) : 0LL);
    } else {
        long long rows = prof_node_rows(node);
        char detail[96] = "";
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && node->src[1]) {
            std::snprintf(detail, sizeof detail, "%s %lldx%lld", ggml_type_name(node->src[0]->type),
                          (long long) node->src[0]->ne[0], (long long) node->src[0]->ne[1]);
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[0]) {
            std::snprintf(detail, sizeof detail, "kv%lld", node->src[1] ? (long long) node->src[1]->ne[1] : 0LL);
        }
        char fz[16] = "";
        if (fused) std::snprintf(fz, sizeof fz, "+fused%d", fused);
        std::snprintf(key, sizeof key, "%s%s|dev%d|rows%lld|%s", ggml_op_name(node->op), fz, dev, rows, detail);
    }
    p.add(key, ns, over_ns);
    static std::atomic<uint64_t> rec_cnt{0};
    if (p.dump && (rec_cnt.fetch_add(1, std::memory_order_relaxed) & 255u) == 255u) {
        p.dump();
    }
}

// ---- S2.1 event-ordered exchange glue ------------------------------------------------------------------------------
namespace {
struct xchg_slot_c {   // = rust XchgSlot
    void * out[2];
    void * inp[2];
    void * go[2];
};
struct xchg_api {
    void * (*new_)(void *, void *, uint32_t, size_t);
    uint32_t (*next_slot)(const void *);
    uint32_t (*arm)(void *, size_t, xchg_slot_c *);
    void (*post)(const void *, uint32_t, size_t, void *, void *);
    uint32_t (*err)(const void *);
    void (*cancel)(const void *, uint32_t);
    uint64_t (*timeouts)(const void *);
    uint64_t (*take_failure)(const void *);
    void (*free_)(void *);
};
}  // namespace

struct ggml_sycl_b50link_xchg {
    xchg_api api{};
    void * lib = nullptr;
    void * x = nullptr;
    uint32_t slots = 0;
    sycl::context ctx[2];
    std::unique_ptr<sycl::queue> upload[2];
    sycl::event last_consume[2];
    bool has_consumer = false;
    std::vector<sycl::event> d2h[2], h2d[2];   // per slot: keeps the D2H native events alive; H2D = reuse guard
    std::vector<bool> used[2];
    uint64_t guard_waits = 0;
    std::atomic<bool> disabled{ false };
    // the slot ring and the vectors above assume one compute thread: `owner` is the thread of the first exchange
    // after the self-test, `busy` catches concurrent calls; a violation logs an ERROR and goes legacy for good
    std::atomic<bool> busy{ false };
    std::thread::id owner;
    ggml_sycl_b50link_xchg(const sycl::context & a, const sycl::context & b) : ctx{ a, b } {}
};

namespace {
void xchg_disable(ggml_sycl_b50link_xchg * x, const char * why) {
    if (!x->disabled.exchange(true)) {
        GGML_LOG_ERROR("b50link xchg: %s: legacy exchange from now on\n", why);
    }
}

// a native Level Zero event of a SYCL event, or null (discarded or non-L0 events)
void * native_event(const sycl::event & e) {
    try {
        return (void *) sycl::get_native<sycl::backend::ext_oneapi_level_zero>(e);
    } catch (...) {
        return nullptr;
    }
}
}  // namespace

bool ggml_sycl_b50link_xchg_take_failure(ggml_sycl_b50link_xchg * x) {
    if (!x || !x->x) return false;
    const uint64_t n = x->api.take_failure(x->x);   // each relay failure once (Rust: Xchg::take_failure)
    if (n == 0) return false;
    x->disabled = true;
    GGML_LOG_ERROR("b50link xchg: %llu exchange(s) delivered no data (relay failure): failing this compute so the "
                   "request fails instead of using invalid numbers; legacy exchange from now on\n",
                   (unsigned long long) n);
    return true;
}

bool ggml_sycl_b50link_xchg_exchange(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1, void * dst0,
                                     const void * src1, void * dst1, const void * src0, size_t nbytes, sycl::event out[2]) {
    if (!x || x->disabled) return false;
    if (const uint32_t e = x->api.err(x->x); e != 0) {
        const std::string why = "relay error " + std::to_string(e);
        xchg_disable(x, why.c_str());
        return false;
    }
    if (x->busy.exchange(true, std::memory_order_acquire)) {
        xchg_disable(x, "concurrent exchange calls (one compute thread per context is required)");
        return false;
    }
    struct busy_release {
        std::atomic<bool> & b;
        ~busy_release() { b.store(false, std::memory_order_release); }
    } release{ x->busy };
    const std::thread::id self = std::this_thread::get_id();
    if (x->owner == std::thread::id()) {
        x->owner = self;
    } else if (x->owner != self) {
        xchg_disable(x, "exchange from a second compute thread (one compute thread per context is required)");
        return false;
    }
    // reuse guard: this slot's previous H2D copies must be done (then the relay and both GPUs are done with it)
    const uint32_t s = x->api.next_slot(x->x);
    for (int d = 0; d < 2; ++d) {
        if (x->used[d][s] && x->h2d[d][s].get_info<sycl::info::event::command_execution_status>() !=
                                 sycl::info::event_command_status::complete) {
            ++x->guard_waits;
            x->h2d[d][s].wait();
        }
    }
    xchg_slot_c sl;
    if (x->api.arm(x->x, nbytes, &sl) == 0) return false;
    sycl::event e0 = q0->memcpy(sl.out[0], src0, nbytes);
    sycl::event e1 = q1->memcpy(sl.out[1], src1, nbytes);
    namespace s1 = sycl;
    void * n0 = native_event(e0);
    void * n1 = native_event(e1);
    if (!n0 || !n1) {
        // nothing for the relay to poll: give the slot back (its uploads were never enqueued) and go legacy;
        // the two D2H copies into the slot's staging just complete unused
        x->api.cancel(x->x, s);
        xchg_disable(x, "the D2H copies have no native Level Zero events");
        return false;
    }
    x->d2h[0][s] = e0;
    x->d2h[1][s] = e1;
    x->api.post(x->x, s, nbytes, n0, n1);
    using s1::ext::oneapi::level_zero::ownership;
    sycl::event g0 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[0], ownership::keep }, x->ctx[0]);
    sycl::event g1 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[1], ownership::keep }, x->ctx[1]);
    // The peer upload waits for the last consumer of the shared scratch buffer, while
    // the current producer can still run. The caller depends on the new upload event.
    auto enqueue_upload = [&](int card, sycl::queue * compute, const sycl::event & signal, void * dst) {
        sycl::queue * queue = x->upload[card] ? x->upload[card].get() : compute;
        return queue->submit([&](sycl::handler & h) {
            h.depends_on(signal);
            if (x->has_consumer) h.depends_on(x->last_consume[card]);
            h.memcpy(dst, sl.inp[card], nbytes);
        });
    };
    sycl::event h0 = enqueue_upload(0, q0, g0, dst0);
    sycl::event h1 = enqueue_upload(1, q1, g1, dst1);
    x->h2d[0][s] = h0; x->h2d[1][s] = h1;
    x->used[0][s] = x->used[1][s] = true;
    out[0] = h0;
    out[1] = h1;
    return true;
}

bool ggml_sycl_b50link_xchg_allreduce_f32(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1,
                                          float * out0, float * out1, int64_t nelem, bool use_bf16) {
    if (!x || x->disabled || nelem <= 0) return false;
    if (const uint32_t e = x->api.err(x->x); e != 0) {
        const std::string why = "relay error " + std::to_string(e);
        xchg_disable(x, why.c_str());
        return false;
    }
    if (x->busy.exchange(true, std::memory_order_acquire)) {
        xchg_disable(x, "concurrent exchange calls (one compute thread per context is required)");
        return false;
    }
    struct busy_release {
        std::atomic<bool> & b;
        ~busy_release() { b.store(false, std::memory_order_release); }
    } release{ x->busy };
    const std::thread::id self = std::this_thread::get_id();
    if (x->owner == std::thread::id()) {
        x->owner = self;
    } else if (x->owner != self) {
        xchg_disable(x, "exchange from a second compute thread (one compute thread per context is required)");
        return false;
    }
    const size_t wire_bytes = (size_t) nelem * (use_bf16 ? sizeof(uint16_t) : sizeof(float));
    const uint32_t s = x->api.next_slot(x->x);
    for (int d = 0; d < 2; ++d) {
        if (x->used[d][s] && x->h2d[d][s].get_info<sycl::info::event::command_execution_status>() !=
                                 sycl::info::event_command_status::complete) {
            ++x->guard_waits;
            x->h2d[d][s].wait();
        }
    }
    xchg_slot_c sl;
    if (x->api.arm(x->x, wire_bytes, &sl) == 0) return false;

    sycl::event e0, e1;
    if (!use_bf16) {
        e0 = q0->memcpy(sl.out[0], out0, wire_bytes);
        e1 = q1->memcpy(sl.out[1], out1, wire_bytes);
    } else {
        auto submit_pack_bf16 = [&](sycl::queue * q, const float * src, void * host_out) {
            const bool vec4 = (((uintptr_t) src & 15u) == 0u) && (((uintptr_t) host_out & 7u) == 0u) && ((nelem & 3) == 0);
            return q->submit([&](sycl::handler & h) {
                if (vec4) {
                    const size_t n4 = (size_t) (nelem >> 2);
                    const sycl::float4 * src4 = reinterpret_cast<const sycl::float4 *>(src);
                    sycl::ushort4 *      dst4 = reinterpret_cast<sycl::ushort4 *>(host_out);
                    h.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
                        const sycl::float4 v = src4[i];
                        dst4[i] = sycl::ushort4(
                            (uint16_t)(sycl::bit_cast<uint32_t>(v.x()) >> 16),
                            (uint16_t)(sycl::bit_cast<uint32_t>(v.y()) >> 16),
                            (uint16_t)(sycl::bit_cast<uint32_t>(v.z()) >> 16),
                            (uint16_t)(sycl::bit_cast<uint32_t>(v.w()) >> 16));
                    });
                } else {
                    uint16_t * dst = reinterpret_cast<uint16_t *>(host_out);
                    h.parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> i) {
                        dst[i] = (uint16_t)(sycl::bit_cast<uint32_t>(src[i]) >> 16);
                    });
                }
            });
        };
        e0 = submit_pack_bf16(q0, out0, sl.out[0]);
        e1 = submit_pack_bf16(q1, out1, sl.out[1]);
    }

    void * n0 = native_event(e0);
    void * n1 = native_event(e1);
    if (!n0 || !n1) {
        x->api.cancel(x->x, s);
        xchg_disable(x, "the D2H copies have no native Level Zero events");
        return false;
    }
    x->d2h[0][s] = e0;
    x->d2h[1][s] = e1;
    x->api.post(x->x, s, wire_bytes, n0, n1);

    namespace s1 = sycl;
    using s1::ext::oneapi::level_zero::ownership;
    sycl::event g0 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[0], ownership::keep }, x->ctx[0]);
    sycl::event g1 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[1], ownership::keep }, x->ctx[1]);

    sycl::event c0, c1;
    if (!use_bf16) {
        auto submit_add_f32 = [&](sycl::queue * q, const sycl::event & go, float * dst, const void * host_inp) {
            const bool vec4 = (((uintptr_t) dst & 15u) == 0u) && (((uintptr_t) host_inp & 15u) == 0u) && ((nelem & 3) == 0);
            return q->submit([&](sycl::handler & h) {
                h.depends_on(go);
                if (vec4) {
                    const size_t n4 = (size_t) (nelem >> 2);
                    sycl::float4 *       dst4 = reinterpret_cast<sycl::float4 *>(dst);
                    const sycl::float4 * src4 = reinterpret_cast<const sycl::float4 *>(host_inp);
                    h.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
                        dst4[i] += src4[i];
                    });
                } else {
                    const float * src = reinterpret_cast<const float *>(host_inp);
                    h.parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> i) {
                        dst[i] += src[i];
                    });
                }
            });
        };
        c0 = submit_add_f32(q0, g0, out0, sl.inp[0]);
        c1 = submit_add_f32(q1, g1, out1, sl.inp[1]);
    } else {
        auto submit_add_bf16 = [&](sycl::queue * q, const sycl::event & go, float * dst, const void * host_inp) {
            const bool vec4 = (((uintptr_t) dst & 15u) == 0u) && (((uintptr_t) host_inp & 7u) == 0u) && ((nelem & 3) == 0);
            return q->submit([&](sycl::handler & h) {
                h.depends_on(go);
                if (vec4) {
                    const size_t n4 = (size_t) (nelem >> 2);
                    sycl::float4 *        dst4 = reinterpret_cast<sycl::float4 *>(dst);
                    const sycl::ushort4 * src4 = reinterpret_cast<const sycl::ushort4 *>(host_inp);
                    h.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
                        const sycl::ushort4 p = src4[i];
                        const sycl::float4  v(
                            sycl::bit_cast<float>((uint32_t) p.x() << 16),
                            sycl::bit_cast<float>((uint32_t) p.y() << 16),
                            sycl::bit_cast<float>((uint32_t) p.z() << 16),
                            sycl::bit_cast<float>((uint32_t) p.w() << 16));
                        dst4[i] += v;
                    });
                } else {
                    const uint16_t * src = reinterpret_cast<const uint16_t *>(host_inp);
                    h.parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> i) {
                        dst[i] += sycl::bit_cast<float>((uint32_t) src[i] << 16);
                    });
                }
            });
        };
        c0 = submit_add_bf16(q0, g0, out0, sl.inp[0]);
        c1 = submit_add_bf16(q1, g1, out1, sl.inp[1]);
    }
    x->h2d[0][s] = c0;
    x->h2d[1][s] = c1;
    x->used[0][s] = x->used[1][s] = true;
    return true;
}

bool ggml_sycl_b50link_xchg_allreduce_f16(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1,
                                          sycl::half * out0, sycl::half * out1, int64_t nelem) {
    if (!x || x->disabled || nelem <= 0) return false;
    if (const uint32_t e = x->api.err(x->x); e != 0) {
        const std::string why = "relay error " + std::to_string(e);
        xchg_disable(x, why.c_str());
        return false;
    }
    if (x->busy.exchange(true, std::memory_order_acquire)) {
        xchg_disable(x, "concurrent exchange calls (one compute thread per context is required)");
        return false;
    }
    struct busy_release {
        std::atomic<bool> & b;
        ~busy_release() { b.store(false, std::memory_order_release); }
    } release{ x->busy };
    const std::thread::id self = std::this_thread::get_id();
    if (x->owner == std::thread::id()) {
        x->owner = self;
    } else if (x->owner != self) {
        xchg_disable(x, "exchange from a second compute thread (one compute thread per context is required)");
        return false;
    }
    const size_t wire_bytes = (size_t) nelem * sizeof(sycl::half);
    const uint32_t s = x->api.next_slot(x->x);
    for (int d = 0; d < 2; ++d) {
        if (x->used[d][s] && x->h2d[d][s].get_info<sycl::info::event::command_execution_status>() !=
                                 sycl::info::event_command_status::complete) {
            ++x->guard_waits;
            x->h2d[d][s].wait();
        }
    }
    xchg_slot_c sl;
    if (x->api.arm(x->x, wire_bytes, &sl) == 0) return false;

    sycl::event e0 = q0->memcpy(sl.out[0], out0, wire_bytes);
    sycl::event e1 = q1->memcpy(sl.out[1], out1, wire_bytes);
    void * n0 = native_event(e0);
    void * n1 = native_event(e1);
    if (!n0 || !n1) {
        x->api.cancel(x->x, s);
        xchg_disable(x, "the D2H copies have no native Level Zero events");
        return false;
    }
    x->d2h[0][s] = e0;
    x->d2h[1][s] = e1;
    x->api.post(x->x, s, wire_bytes, n0, n1);

    namespace s1 = sycl;
    using s1::ext::oneapi::level_zero::ownership;
    sycl::event g0 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[0], ownership::keep }, x->ctx[0]);
    sycl::event g1 = s1::make_event<s1::backend::ext_oneapi_level_zero>({ (ze_event_handle_t) sl.go[1], ownership::keep }, x->ctx[1]);

    auto submit_add_f16 = [&](sycl::queue * q, const sycl::event & go, sycl::half * dst, const void * host_inp) {
        const bool vec4 = (((uintptr_t) dst & 7u) == 0u) && (((uintptr_t) host_inp & 7u) == 0u) && ((nelem & 3) == 0);
        return q->submit([&](sycl::handler & h) {
            h.depends_on(go);
            if (vec4) {
                const size_t n4 = (size_t) (nelem >> 2);
                sycl::half4 *       dst4 = reinterpret_cast<sycl::half4 *>(dst);
                const sycl::half4 * src4 = reinterpret_cast<const sycl::half4 *>(host_inp);
                h.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
                    const sycl::float4 a = dst4[i].convert<float, sycl::rounding_mode::automatic>();
                    const sycl::float4 b = src4[i].convert<float, sycl::rounding_mode::automatic>();
                    dst4[i] = (a + b).convert<sycl::half, sycl::rounding_mode::automatic>();
                });
            } else {
                const sycl::half * src = reinterpret_cast<const sycl::half *>(host_inp);
                h.parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> i) {
                    dst[i] = (sycl::half)((float) dst[i] + (float) src[i]);
                });
            }
        });
    };
    sycl::event c0 = submit_add_f16(q0, g0, out0, sl.inp[0]);
    sycl::event c1 = submit_add_f16(q1, g1, out1, sl.inp[1]);
    x->h2d[0][s] = c0;
    x->h2d[1][s] = c1;
    x->used[0][s] = x->used[1][s] = true;
    return true;
}

ggml_sycl_b50link_xchg * ggml_sycl_b50link_xchg_init(sycl::queue * q0, sycl::queue * q1) {
    const char * on = std::getenv("GGML_SYCL_B50LINK");
    const bool overlap = on && std::strcmp(on, "3") == 0;
    if (!overlap && (!on || std::strcmp(on, "2") != 0)) return nullptr;
    std::string why;
    auto * x = new ggml_sycl_b50link_xchg(q0->get_context(), q1->get_context());
    do {
        if (q0->get_context() == q1->get_context()) { why = "queues share one SYCL context (this mode is for separate contexts)"; break; }
        const char * env = std::getenv("B50LINK_LIB");
        x->lib = dlopen((env && *env) ? env : "/app/libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!x->lib && !(env && *env)) x->lib = dlopen("libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!x->lib) { const char * e = dlerror(); why = std::string("dlopen: ") + (e ? e : "?"); break; }
        bool miss = false;
        auto sym = [&](const char * n) { void * p = dlsym(x->lib, n); if (!p) { why = std::string("missing ") + n; miss = true; } return p; };
        x->api.new_      = (decltype(x->api.new_)) sym("b50l_xchg_new");
        x->api.next_slot = (decltype(x->api.next_slot)) sym("b50l_xchg_next_slot");
        x->api.arm       = (decltype(x->api.arm)) sym("b50l_xchg_arm");
        x->api.post      = (decltype(x->api.post)) sym("b50l_xchg_post");
        x->api.err       = (decltype(x->api.err)) sym("b50l_xchg_err");
        x->api.cancel    = (decltype(x->api.cancel)) sym("b50l_xchg_cancel");
        x->api.timeouts  = (decltype(x->api.timeouts)) sym("b50l_xchg_timeouts");
        x->api.take_failure = (decltype(x->api.take_failure)) sym("b50l_xchg_take_failure");
        x->api.free_     = (decltype(x->api.free_)) sym("b50l_xchg_free");
        if (miss) break;
        if (overlap) {
            try {
                sycl::queue * queues[] = { q0, q1 };
                for (int card = 0; card < 2; ++card) {
                    x->upload[card] = std::make_unique<sycl::queue>(
                        queues[card]->get_context(), queues[card]->get_device(),
                        sycl::property_list{ sycl::property::queue::in_order() });
                }
            } catch (const sycl::exception & e) {
                why = std::string("overlap upload queue: ") + e.what();
                break;
            }
        }
        x->slots = env_u32("GGML_SYCL_B50LINK_SLOTS", 192);
        const size_t bytes = env_u32("GGML_SYCL_B50LINK_SLOT_BYTES", 128 * 1024);
        namespace s1 = sycl;
        void * c0 = (void *) s1::get_native<s1::backend::ext_oneapi_level_zero>(q0->get_context());
        void * c1 = (void *) s1::get_native<s1::backend::ext_oneapi_level_zero>(q1->get_context());
        x->x = x->api.new_(c0, c1, x->slots, bytes);
        if (!x->x) { why = "b50l_xchg_new failed"; break; }
        for (int d = 0; d < 2; ++d) { x->d2h[d].resize(x->slots); x->h2d[d].resize(x->slots); x->used[d].assign(x->slots, false); }
        // self-test: a few exchanges of known data, deadline-bounded, then exact compare
        const int64_t n = 4096;
        std::vector<float> a(n), b(n), r0(n), r1(n);
        for (int64_t i = 0; i < n; ++i) { a[i] = 0.25f * (float) (i % 977); b[i] = 1.0f + 0.5f * (float) (i % 613); }
        float * s0 = sycl::malloc_device<float>(n, *q0), * s1d = sycl::malloc_device<float>(n, *q1);
        float * d0 = sycl::malloc_device<float>(n, *q0), * d1 = sycl::malloc_device<float>(n, *q1);
        q0->memcpy(s0, a.data(), n * 4).wait();
        q1->memcpy(s1d, b.data(), n * 4).wait();
        bool ok = true;
        for (int k = 0; k < 3 && ok; ++k) {
            sycl::event ev[2];
            ok = ggml_sycl_b50link_xchg_exchange(x, q0, q1, d0, s1d, d1, s0, n * 4, ev) &&
                 wait_deadline(ev[0], 10.0) && wait_deadline(ev[1], 10.0);
        }
        // test hook (li72 start-up test): GGML_SYCL_B50LINK_SELFTEST_FAIL=1 makes the compare fail
        const char * force_fail = std::getenv("GGML_SYCL_B50LINK_SELFTEST_FAIL");
        if (force_fail && std::strcmp(force_fail, "1") == 0) b[0] += 1.0f;
        if (ok) {
            q0->memcpy(r0.data(), d0, n * 4).wait();
            q1->memcpy(r1.data(), d1, n * 4).wait();
            for (int64_t i = 0; ok && i < n; ++i) ok = r0[i] == b[i] && r1[i] == a[i];
            if (!ok) why = force_fail && std::strcmp(force_fail, "1") == 0
                               ? "self-test data wrong (forced by GGML_SYCL_B50LINK_SELFTEST_FAIL=1)" : "self-test data wrong";
        } else if (why.empty()) {
            why = "self-test did not complete (relay error " + std::to_string(x->api.err(x->x)) + ")";
        }
        q0->wait(); q1->wait();
        for (const auto & upload : x->upload) {
            if (upload) upload->wait();
        }
        sycl::free(s0, *q0); sycl::free(s1d, *q1); sycl::free(d0, *q0); sycl::free(d1, *q1);
        if (!ok) break;
        if (x->api.timeouts(x->x) != 0 || x->api.err(x->x) != 0) { why = "relay error during the self-test"; break; }
        x->owner = std::thread::id();   // the compute thread claims the exchange at its first call
        std::fprintf(stderr, "b50link xchg: active (%s, %u slots x %zu bytes, self-test passed)\n",
                     overlap ? "overlapped upload queues" : "event-ordered exchange", x->slots, bytes);
        return x;
    } while (false);
    std::fprintf(stderr, "b50link xchg: OFF, legacy exchange (%s)\n", why.c_str());
    if (x->x) { q0->wait(); q1->wait(); x->api.free_(x->x); }
    delete x;
    return nullptr;
}

void ggml_sycl_b50link_xchg_note_consumer(ggml_sycl_b50link_xchg * x, const sycl::event & consume0,
                                          const sycl::event & consume1) {
    if (x && x->upload[0]) {
        x->last_consume[0] = consume0;
        x->last_consume[1] = consume1;
        x->has_consumer = true;
    }
}

void ggml_sycl_b50link_xchg_abort_overlap(ggml_sycl_b50link_xchg * x) {
    if (!x || !x->upload[0]) return;
    xchg_disable(x, "overlap submission failed");
    for (const auto & upload : x->upload) {
        try {
            upload->wait();
        } catch (const sycl::exception &) {
            // The compute path reports the submission failure.
        }
    }
}

void ggml_sycl_b50link_xchg_free(ggml_sycl_b50link_xchg * x) {
    if (!x) return;
    std::fprintf(stderr, "b50link xchg: guard_waits=%llu\n", (unsigned long long) x->guard_waits);
    for (const auto & upload : x->upload) {
        if (upload) upload->wait();
    }
    if (x->x) x->api.free_(x->x);
    delete x;
}

// ---- council r1 item 5: chunked large-message exchange glue (GGML_SYCL_XCHG_CHUNKS; rust/b50-link src/xpipe.rs) ----
// The chunk plan, the order of the steps, the host copies (two threads) and the fallback policy live in Rust; here
// are only the second queue per card and the three callbacks (enqueue a D2H chunk, host-wait it, enqueue an H2D chunk).
namespace {
struct xpipe_bufs_c {   // = rust xpipe::Bufs
    uint8_t * out[2];
    uint8_t * inp[2];
};
struct xpipe_ops_c {    // = rust xpipe::XpipeOps
    void * ctx;
    int (*d2h)(void *, u32, u32, size_t, size_t);
    int (*wait_d2h)(void *, u32, u32);
    int (*h2d)(void *, u32, u32, size_t, size_t);
};
struct xpipe_api {
    void * (*new_)();
    int32_t (*run)(const void *, size_t, const xpipe_bufs_c *, const xpipe_ops_c *);
    uint64_t (*verify)(const void *, const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, size_t);
    void (*free_)(void *);
};
}  // namespace

struct ggml_sycl_b50link_xpipe {
    xpipe_api api{};
    void * lib = nullptr;
    void * p = nullptr;
    sycl::queue * cq[2] = {};          // card i's second in-order queue (same context and device): the H2D chunks
    std::vector<sycl::event> d2h[2];   // per chunk of the call in progress
    sycl::event last[2];               // card i's last H2D of the call in progress
    // check mode GGML_SYCL_XCHG_VERIFY=1: host read-back of dst_i and src_i (card i's context) after each exchange
    bool verify = false;
    size_t chk_bytes = 0;
    uint8_t * chk_dst[2] = {};
    uint8_t * chk_src[2] = {};
    // the call in progress
    sycl::queue * q[2] = {};
    const uint8_t * src[2] = {};
    uint8_t * dst[2] = {};
    xpipe_bufs_c bufs{};
};

namespace {
int xpipe_d2h(void * c, u32 card, u32 chunk, size_t off, size_t len) {
    auto * x = (ggml_sycl_b50link_xpipe *) c;
    try {
        if (x->d2h[card].size() <= chunk) x->d2h[card].resize(chunk + 1);
        x->d2h[card][chunk] = x->q[card]->memcpy(x->bufs.out[card] + off, x->src[card] + off, len);
        return 0;
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("b50link xpipe: card %u D2H chunk %u: %s\n", card, chunk, e.what());
        return 1;
    }
}
int xpipe_wait_d2h(void * c, u32 card, u32 chunk) {
    auto * x = (ggml_sycl_b50link_xpipe *) c;
    try {
        x->d2h[card][chunk].wait();
        return 0;
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("b50link xpipe: card %u D2H chunk %u wait: %s\n", card, chunk, e.what());
        return 1;
    }
}
int xpipe_h2d(void * c, u32 card, u32 chunk, size_t off, size_t len) {
    auto * x = (ggml_sycl_b50link_xpipe *) c;
    try {
        x->last[card] = x->cq[card]->memcpy(x->dst[card] + off, x->bufs.inp[card] + off, len);
        return 0;
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("b50link xpipe: card %u H2D chunk %u: %s\n", card, chunk, e.what());
        return 1;
    }
}
}  // namespace

ggml_sycl_b50link_xpipe * ggml_sycl_b50link_xpipe_init(sycl::queue * q0, sycl::queue * q1) {
    const char * on = std::getenv("GGML_SYCL_XCHG_CHUNKS");
    if (!on || !*on || std::strtoul(on, nullptr, 10) == 0) return nullptr;
    std::string why;
    auto * x = new ggml_sycl_b50link_xpipe;
    do {
        const char * env = std::getenv("B50LINK_LIB");
        x->lib = dlopen((env && *env) ? env : "/app/libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!x->lib && !(env && *env)) x->lib = dlopen("libb50link.so", RTLD_NOW | RTLD_LOCAL);
        if (!x->lib) { const char * e = dlerror(); why = std::string("dlopen: ") + (e ? e : "?"); break; }
        bool miss = false;
        auto sym = [&](const char * n) { void * p = dlsym(x->lib, n); if (!p) { why = std::string("missing ") + n; miss = true; } return p; };
        x->api.new_  = (decltype(x->api.new_)) sym("b50l_xpipe_new_from_env");
        x->api.run   = (decltype(x->api.run)) sym("b50l_xpipe_run");
        x->api.verify = (decltype(x->api.verify)) sym("b50l_xpipe_verify");
        x->api.free_ = (decltype(x->api.free_)) sym("b50l_xpipe_free");
        if (miss) break;
        try {
            sycl::queue * q[2] = { q0, q1 };
            for (int d = 0; d < 2; ++d) {
                x->cq[d] = new sycl::queue(q[d]->get_context(), q[d]->get_device(), sycl::property_list{ sycl::property::queue::in_order() });
            }
        } catch (const sycl::exception & e) {
            why = std::string("second queue: ") + e.what();
            break;
        }
        x->p = x->api.new_();   // logs its own reason when it fails (incl. the GGML_SYCL_XCHG_FAIL_INIT test hook)
        if (!x->p) { why = "b50l_xpipe_new_from_env failed"; break; }
        const char * v = std::getenv("GGML_SYCL_XCHG_VERIFY");
        x->verify = v && std::strcmp(v, "1") == 0;
        if (x->verify) std::fprintf(stderr, "b50link xpipe: CHECK MODE (GGML_SYCL_XCHG_VERIFY=1): every chunked exchange read back and compared (slow)\n");
        return x;
    } while (false);
    std::fprintf(stderr, "b50link xpipe: OFF, today's exchange (%s)\n", why.c_str());
    for (auto * c : x->cq) delete c;
    delete x;
    return nullptr;
}

namespace {
// check mode: wait for the uploads, read dst_i and src_i back on card i's main queue (nothing after the exchange is
// enqueued yet, so both are as the exchange left them) and let Rust compare dst_0 == src_1, dst_1 == src_0
void xpipe_check(ggml_sycl_b50link_xpipe * x, size_t nbytes) {
    try {
        for (int d = 0; d < 2; ++d) x->last[d].wait();
        if (x->chk_bytes < nbytes) {
            for (int d = 0; d < 2; ++d) {
                const sycl::context c = x->q[d]->get_context();
                if (x->chk_dst[d]) sycl::free(x->chk_dst[d], c);
                if (x->chk_src[d]) sycl::free(x->chk_src[d], c);
                x->chk_dst[d] = sycl::malloc_host<uint8_t>(nbytes, c);
                x->chk_src[d] = sycl::malloc_host<uint8_t>(nbytes, c);
            }
            x->chk_bytes = nbytes;
        }
        for (int d = 0; d < 2; ++d) {
            x->q[d]->memcpy(x->chk_dst[d], x->dst[d], nbytes);
            x->q[d]->memcpy(x->chk_src[d], x->src[d], nbytes);
        }
        x->q[0]->wait();
        x->q[1]->wait();
        x->api.verify(x->p, x->chk_dst[0], x->chk_dst[1], x->chk_src[0], x->chk_src[1], nbytes);   // logs a mismatch
    } catch (const sycl::exception & e) {
        GGML_LOG_ERROR("b50link xpipe: verify: %s\n", e.what());
    }
}
}  // namespace

bool ggml_sycl_b50link_xpipe_exchange(ggml_sycl_b50link_xpipe * x, sycl::queue * q0, sycl::queue * q1, void * dst0,
                                      const void * src1, void * dst1, const void * src0, size_t nbytes, void * out0,
                                      void * out1, void * in0, void * in1, sycl::event ev[2]) {
    if (!x || !x->p) return false;
    x->q[0] = q0; x->q[1] = q1;
    x->src[0] = (const uint8_t *) src0; x->src[1] = (const uint8_t *) src1;
    x->dst[0] = (uint8_t *) dst0; x->dst[1] = (uint8_t *) dst1;
    x->bufs = { { (uint8_t *) out0, (uint8_t *) out1 }, { (uint8_t *) in0, (uint8_t *) in1 } };
    const xpipe_ops_c ops{ x, xpipe_d2h, xpipe_wait_d2h, xpipe_h2d };
    const int32_t n = x->api.run(x->p, nbytes, &x->bufs, &ops);
    if (n > 0) {
        ev[0] = x->last[0];
        ev[1] = x->last[1];
        if (x->verify) xpipe_check(x, nbytes);
        return true;
    }
    if (n < 0) {
        // failed part way: H2D chunks may still read the staging; the caller's fallback rewrites it
        ggml_sycl_b50link_xpipe_drain(x);
    }
    return false;
}

void ggml_sycl_b50link_xpipe_drain(ggml_sycl_b50link_xpipe * x) {
    if (!x) return;
    for (auto * c : x->cq) {
        if (!c) continue;
        try { c->wait(); } catch (...) { /* the main queue's own wait reports it */ }
    }
}

void ggml_sycl_b50link_xpipe_free(ggml_sycl_b50link_xpipe * x) {
    if (!x) return;
    ggml_sycl_b50link_xpipe_drain(x);
    for (int d = 0; d < 2; ++d) {
        if (!x->q[d]) continue;
        const sycl::context c = x->q[d]->get_context();
        if (x->chk_dst[d]) sycl::free(x->chk_dst[d], c);
        if (x->chk_src[d]) sycl::free(x->chk_src[d], c);
    }
    if (x->p) x->api.free_(x->p);   // prints the report
    for (auto * c : x->cq) delete c;
    // keep libb50link.so loaded (as the devring does)
    delete x;
}
