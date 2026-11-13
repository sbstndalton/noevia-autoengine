// b50link ggml-sycl wiring. See b50link.hpp. Logic is in libb50link.so (Rust); this is submits + calls only.
//
// No native-command / interop_handle: on this toolchain interop_handle::get_native_queue<level_zero> fails
// to compile for the device pass (variant return vs its `return 0` device stub). Instead a SYCL host_task
// (runs off the enqueue thread when the D2H completes) reports to the relay, and the H2D waits on the relay's
// host-signalled go event wrapped with make_event<level_zero>.
#include "b50link.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <dlfcn.h>
#include <thread>
#include <vector>

namespace {

struct b50l_slot {
    void *go0, *go1, *out0, *out1, *in0, *in1;
};
struct b50l_api {
    void *  (*link_new)(void *, void *, void *, void *);
    void    (*link_free)(void *);
    int32_t (*reserve)(void *, size_t);
    int32_t (*slot)(void *, size_t, b50l_slot *);
    void    (*arm)(void *, int32_t, size_t);
    void    (*d2h_done)(void *, int32_t, uint32_t);
};

// Wrap a b50-link-owned L0 event as a sycl::event (ownership kept by b50-link) for a depends_on.
inline sycl::event wrap_event(void * ze_event, const sycl::context & ctx) {
    sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::event> bi;
    bi.NativeHandle = reinterpret_cast<ze_event_handle_t>(ze_event);
    bi.Ownership = sycl::ext::oneapi::level_zero::ownership::keep;
    return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(bi, ctx);
}

} // namespace

struct b50link_state {
    void *  dl   = nullptr;
    void *  link = nullptr;
    b50l_api api{};
};

// Poll a sycl::event to completion with a wall-clock deadline (sycl::event has no timed wait). Returns false
// if it is still not complete after `secs` -- so a hung relay fails closed instead of blocking forever.
static bool wait_deadline(sycl::event & e, double secs) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        if (e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) {
            return true;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > secs) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

static bool exchange(b50link_state * st, sycl::queue * q0, sycl::queue * q1,
                     void * dst0, const void * src1, void * dst1, const void * src0,
                     size_t nbytes, sycl::event * e0, sycl::event * e1) {
    b50l_slot s{};
    int32_t slot = st->api.slot(st->link, nbytes, &s);
    if (slot < 0) {
        return false;
    }
    st->api.arm(st->link, slot, nbytes);
    void * link = st->link;
    // D2H into each card's own staging; a host_task (off the enqueue thread) reports completion to the relay.
    q0->memcpy(s.out0, src0, nbytes);
    q0->submit([&](sycl::handler & h) { h.host_task([st, link, slot]() { st->api.d2h_done(link, slot, 0); }); });
    q1->memcpy(s.out1, src1, nbytes);
    q1->submit([&](sycl::handler & h) { h.host_task([st, link, slot]() { st->api.d2h_done(link, slot, 1); }); });
    // H2D waits for the relay's go signal (own-context event), then uploads the crossed data.
    sycl::event go0 = wrap_event(s.go0, q0->get_context());
    *e0 = q0->submit([&](sycl::handler & h) {
        h.depends_on(go0);
        h.memcpy(dst0, s.in0, nbytes);
    });
    sycl::event go1 = wrap_event(s.go1, q1->get_context());
    *e1 = q1->submit([&](sycl::handler & h) {
        h.depends_on(go1);
        h.memcpy(dst1, s.in1, nbytes);
    });
    return true;
}

// One real exchange with known data; verify each card received the other's bytes. Fails closed.
static bool self_test(b50link_state * st, sycl::queue * q0, sycl::queue * q1) {
    const size_t n = 256, bytes = n * sizeof(float);
    if (st->api.reserve(st->link, bytes) != 0) {
        return false;
    }
    float * a0 = sycl::malloc_device<float>(n, *q0);
    float * b0 = sycl::malloc_device<float>(n, *q0);
    float * a1 = sycl::malloc_device<float>(n, *q1);
    float * b1 = sycl::malloc_device<float>(n, *q1);
    std::vector<float> h0(n), h1(n), r0(n), r1(n);
    for (size_t i = 0; i < n; i++) { h0[i] = 1.0f + i; h1[i] = -1.0f - (float) i; }
    bool ok = a0 && b0 && a1 && b1;
    if (ok) {
        q0->memcpy(a0, h0.data(), bytes).wait();
        q1->memcpy(a1, h1.data(), bytes).wait();
        sycl::event e0, e1;
        ok = exchange(st, q0, q1, b0, a1, b1, a0, bytes, &e0, &e1);
        if (ok) {
            // Hard deadline: a hung relay (e.g. a go event that never signals) must fail the self-test and
            // fall back to the legacy exchange, not block model load forever (0417 sat ~19 min unhealthy).
            ok = wait_deadline(e0, 10.0) && wait_deadline(e1, 10.0);
            if (!ok) {
                fprintf(stderr, "b50link: self-test exchange did not complete within 10 s\n");
            }
        }
        if (ok) {
            q0->memcpy(r0.data(), b0, bytes).wait(); // b0 must equal a1 (= h1)
            q1->memcpy(r1.data(), b1, bytes).wait(); // b1 must equal a0 (= h0)
            for (size_t i = 0; i < n && ok; i++) {
                ok = r0[i] == h1[i] && r1[i] == h0[i];
            }
        }
    }
    if (a0) sycl::free(a0, *q0);
    if (b0) sycl::free(b0, *q0);
    if (a1) sycl::free(a1, *q1);
    if (b1) sycl::free(b1, *q1);
    return ok;
}

b50link_state * b50link_try_init(void * ze_ctx0, void * ze_dev0, void * ze_ctx1, void * ze_dev1,
                                 void * q0, void * q1) {
    const char * path = std::getenv("B50LINK_LIB");
    void * dl = dlopen(path && *path ? path : "libb50link.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "b50link: dlopen failed: %s\n", dlerror());
        return nullptr;
    }
    auto * st = new b50link_state;
    st->dl = dl;
    auto sym = [&](const char * n) { return dlsym(dl, n); };
    st->api.link_new  = reinterpret_cast<void *(*)(void *, void *, void *, void *)>(sym("b50l_link_new"));
    st->api.link_free = reinterpret_cast<void (*)(void *)>(sym("b50l_link_free"));
    st->api.reserve   = reinterpret_cast<int32_t (*)(void *, size_t)>(sym("b50l_link_reserve"));
    st->api.slot      = reinterpret_cast<int32_t (*)(void *, size_t, b50l_slot *)>(sym("b50l_xchg_slot"));
    st->api.arm       = reinterpret_cast<void (*)(void *, int32_t, size_t)>(sym("b50l_xchg_arm"));
    st->api.d2h_done  = reinterpret_cast<void (*)(void *, int32_t, uint32_t)>(sym("b50l_d2h_done"));
    bool have = st->api.link_new && st->api.link_free && st->api.reserve && st->api.slot && st->api.arm && st->api.d2h_done;
    if (!have) {
        fprintf(stderr, "b50link: missing symbols in libb50link.so\n");
        b50link_free(st);
        return nullptr;
    }
    st->link = st->api.link_new(ze_ctx0, ze_dev0, ze_ctx1, ze_dev1);
    if (!st->link) {
        b50link_free(st);
        return nullptr;
    }
    if (!self_test(st, static_cast<sycl::queue *>(q0), static_cast<sycl::queue *>(q1))) {
        fprintf(stderr, "b50link: self-test FAILED; falling back to the legacy exchange\n");
        b50link_free(st);
        return nullptr;
    }
    fprintf(stderr, "b50link: active (self-test passed)\n");
    return st;
}

bool b50link_exchange(b50link_state * st, void * q0, void * q1,
                      void * dst0, const void * src1, void * dst1, const void * src0,
                      std::size_t nbytes, void * out_ev0, void * out_ev1) {
    return exchange(st, static_cast<sycl::queue *>(q0), static_cast<sycl::queue *>(q1),
                    dst0, src1, dst1, src0, nbytes,
                    static_cast<sycl::event *>(out_ev0), static_cast<sycl::event *>(out_ev1));
}

void b50link_free(b50link_state * st) {
    if (!st) {
        return;
    }
    if (st->link) {
        st->api.link_free(st->link);
    }
    if (st->dl) {
        dlclose(st->dl);
    }
    delete st;
}
