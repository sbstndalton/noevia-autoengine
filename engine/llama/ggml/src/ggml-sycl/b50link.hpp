// b50link: thin ggml-sycl wiring for the b50-link event-ordered allreduce relay (GGML_SYCL_B50LINK=1).
//
// All logic lives in libb50link.so (Rust); this header only (a) dlopens it and resolves the b50l_* C ABI,
// (b) injects the relay's L0 signal/wait/reset into the two in-order SYCL queues via native commands, and
// (c) runs a one-exchange self-test at init so a runtime that mishandles host-signalled events or the
// native command falls back to the legacy host-staged exchange instead of corrupting results.
//
// Not a general dependency: the symbols are resolved only when the env flag is set, so a build without
// libb50link.so present still runs (flag off).
#pragma once

#include <cstddef>
#include <cstdint>

// Opaque to callers.
struct b50link_state;

// Try to bring up the relay over the two backend queues' native L0 handles and self-test it.
// Returns a non-null state on success (caller then routes exchanges through b50link_exchange), or null
// (caller keeps the legacy exchange). ze_ctx*/ze_dev* are the native handles already available in comm_init.
b50link_state * b50link_try_init(void * ze_ctx0, void * ze_dev0, void * ze_ctx1, void * ze_dev1,
                                 void * q0, void * q1);

// One exchange: dst0 <- src1 and dst1 <- src0, nbytes each, through the relay. The caller's add kernels
// depend on the returned per-device H2D sycl events (same contract as ggml_sycl_comm_exchange_fast's
// x.e[0]/x.e[1] with fast=1). q0/q1 are sycl::queue*. Writes the two events into out_ev (void* = sycl::event*).
// Returns true on success; false means the caller must fall back for this call (should not happen after init).
bool b50link_exchange(b50link_state * st, void * q0, void * q1,
                      void * dst0, const void * src1, void * dst1, const void * src0,
                      std::size_t nbytes, void * out_ev0, void * out_ev1);

void b50link_free(b50link_state * st);
