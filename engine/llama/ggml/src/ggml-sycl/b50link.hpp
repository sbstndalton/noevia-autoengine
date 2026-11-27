// b50-link device-side tagged ring for the N=2 tensor-split allreduce (li57; rust/b50-link src/devring.rs).
// Opt-in: GGML_SYCL_B50LINK=1. The cards exchange their partial sums through tagged 64-bit words in host memory
// both can reach, spinning on the tag device-side: no host wait per allreduce. Any failure -> the legacy exchange.
#pragma once

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>

struct ggml_sycl_b50link_devring;

// null when off (flag unset), when libb50link.so / the memory / the self-test fails (reason logged)
ggml_sycl_b50link_devring * ggml_sycl_b50link_devring_init(sycl::queue * q0, sycl::queue * q1);
// true: the sum is enqueued on both queues (in place, out_d += peer); false: caller uses the legacy exchange
bool ggml_sycl_b50link_devring_allreduce(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1,
                                         float * out0, float * out1, int64_t nelem);
// caller has drained both queues
void ggml_sycl_b50link_devring_free(ggml_sycl_b50link_devring * r);

// ---- per-op GPU time profile (li67 step 0; GGML_SYCL_OP_PROFILE=1, slow: syncs after every op) ---------------------
// Accumulation + report in Rust (libb50link.so b50l_prof_*, $B50LINK_OUT/prof-<pid>.tsv). The scope times one graph
// node (plus the nodes a fusion consumed): wait for the queue at scope end, then once more on the empty queue to
// measure the sync overhead the report subtracts.
struct ggml_tensor;
bool ggml_sycl_b50link_prof_on();
bool ggml_sycl_b50link_prof_node_on(const ggml_tensor * node);
void ggml_sycl_b50link_prof_record(const char * op, const ggml_tensor * node, int fused, int dev, uint64_t ns, uint64_t over_ns);

struct ggml_sycl_op_prof_scope {
    const bool            on;
    sycl::queue *         q;
    const ggml_tensor *   node;
    const int             start;
    const int &           i;
    const int             dev;
    std::chrono::steady_clock::time_point t0;
    ggml_sycl_op_prof_scope(sycl::queue * q_, const ggml_tensor * node_, const int & i_, int dev_)
        : on(ggml_sycl_b50link_prof_node_on(node_)), q(q_), node(node_), start(i_), i(i_), dev(dev_) {
        if (on) t0 = std::chrono::steady_clock::now();
    }
    ~ggml_sycl_op_prof_scope() {
        if (!on) return;
        q->wait();
        const auto t1 = std::chrono::steady_clock::now();
        q->wait();
        const auto t2 = std::chrono::steady_clock::now();
        ggml_sycl_b50link_prof_record(nullptr, node, i - start, dev,
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
    }
};

// the cross-card allreduce as one span (both queues drained before and after)
struct ggml_sycl_xchg_prof_scope {
    const bool          on;
    sycl::queue *       q0;
    sycl::queue *       q1;
    const ggml_tensor * t;
    std::chrono::steady_clock::time_point t0;
    ggml_sycl_xchg_prof_scope(sycl::queue * a, sycl::queue * b, const ggml_tensor * t_)
        : on(ggml_sycl_b50link_prof_on()), q0(a), q1(b), t(t_) {
        if (!on) return;
        q0->wait();
        q1->wait();
        t0 = std::chrono::steady_clock::now();
    }
    ~ggml_sycl_xchg_prof_scope() {
        if (!on) return;
        q0->wait();
        q1->wait();
        const auto t1 = std::chrono::steady_clock::now();
        q0->wait();
        q1->wait();
        const auto t2 = std::chrono::steady_clock::now();
        ggml_sycl_b50link_prof_record("ALLREDUCE", t, 0, 2,
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
    }
};

// ---- S2.1: event-ordered exchange for separate SYCL contexts (GGML_SYCL_B50LINK=2; rust/b50-link src/xchg.rs) ------
// dst0 <- src1 and dst1 <- src0 through pinned host staging with no host wait on the enqueue thread: a Rust relay
// thread polls the D2H events, cross-copies and host-signals each card's own-context go event that its H2D waits on.
struct ggml_sycl_b50link_xchg;
ggml_sycl_b50link_xchg * ggml_sycl_b50link_xchg_init(sycl::queue * q0, sycl::queue * q1);
// true: both H2D copies enqueued, completion events in out[0], out[1]; false: use the legacy exchange
bool ggml_sycl_b50link_xchg_exchange(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1, void * dst0,
                                     const void * src1, void * dst1, const void * src0, size_t nbytes, sycl::event out[2]);
// Zero-copy direct-host-read allreduce (GGML_SYCL_B50LINK_DIRECT_ADD=1): skips upload queue + H2D memcpy + VRAM scratch.
bool ggml_sycl_b50link_xchg_allreduce_f32(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1,
                                          float * out0, float * out1, int64_t nelem, bool use_bf16);
bool ggml_sycl_b50link_xchg_allreduce_f16(ggml_sycl_b50link_xchg * x, sycl::queue * q0, sycl::queue * q1,
                                          sycl::half * out0, sycl::half * out1, int64_t nelem);
// true once per new relay failure (an exchange whose uploads carried zeros instead of data; the relay waits out
// stalls and fails only at its hang limit, 30 s by default): the caller fails, so the request fails rather than
// continuing on invalid numbers; x is legacy-only afterwards. Two callers: the backend's async status right after a
// synchronize (ggml_backend_take_async_status -> llama_synchronize_status: the pass that used the exchange fails
// before its output is read) and the start of the next graph compute (a backstop).
bool ggml_sycl_b50link_xchg_take_failure(ggml_sycl_b50link_xchg * x);
// caller has drained both queues
// In overlap mode every user of the shared scratch buffer publishes its final read.
void ggml_sycl_b50link_xchg_note_consumer(ggml_sycl_b50link_xchg * x, const sycl::event & consume0,
                                          const sycl::event & consume1);
void ggml_sycl_b50link_xchg_abort_overlap(ggml_sycl_b50link_xchg * x);
void ggml_sycl_b50link_xchg_free(ggml_sycl_b50link_xchg * x);

// ---- council r1 item 5: chunked large-message exchange (GGML_SYCL_XCHG_CHUNKS=N, default off; rust/b50-link xpipe.rs) --
// For today's separate-context exchange: a message of at least GGML_SYCL_XCHG_MIN_BYTES (1 MiB) goes in N chunks, the
// host waits per D2H chunk, copies both directions at once and uploads each chunk on a second in-order queue per card,
// so D2H, host copies and H2D overlap. Same bytes as today, so the output is bit-identical.
struct ggml_sycl_b50link_xpipe;
// null when off, or when libb50link.so, the second queues or the Rust init fail (reason logged)
ggml_sycl_b50link_xpipe * ggml_sycl_b50link_xpipe_init(sycl::queue * q0, sycl::queue * q1);
// dst0 <- src1 and dst1 <- src0 through the staging (card i: D2H src_i -> out_i on q_i, H2D in_i -> dst_i on card i's
// second queue; every staging buffer at least nbytes, in card i's context). true: enqueued, ev[i] = card i's last H2D:
// the caller's adds MUST depend on it (that also orders the staging reuse); false: not taken and nothing pending,
// the caller uses today's exchange
bool ggml_sycl_b50link_xpipe_exchange(ggml_sycl_b50link_xpipe * x, sycl::queue * q0, sycl::queue * q1, void * dst0,
                                      const void * src1, void * dst1, const void * src0, size_t nbytes, void * out0,
                                      void * out1, void * in0, void * in1, sycl::event ev[2]);
// Check mode GGML_SYCL_XCHG_VERIFY=1 (slow, tests only): after each chunked exchange both cards' dst and src are read
// back and compared byte for byte in Rust (ERROR line + report counters verified/bad).
// waits both second queues (before the staging is freed or reallocated)
void ggml_sycl_b50link_xpipe_drain(ggml_sycl_b50link_xpipe * x);
void ggml_sycl_b50link_xpipe_free(ggml_sycl_b50link_xpipe * x);
