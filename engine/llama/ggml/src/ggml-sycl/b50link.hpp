// b50-link device-side tagged ring for the N=2 tensor-split allreduce (li57; rust/b50-link src/devring.rs).
// Opt-in: GGML_SYCL_B50LINK=1. The cards exchange their partial sums through tagged 64-bit words in host memory
// both can reach, spinning on the tag device-side: no host wait per allreduce. Any failure -> the legacy exchange.
#pragma once

#include <sycl/sycl.hpp>

struct ggml_sycl_b50link_devring;

// null when off (flag unset), when libb50link.so / the memory / the self-test fails (reason logged)
ggml_sycl_b50link_devring * ggml_sycl_b50link_devring_init(sycl::queue * q0, sycl::queue * q1);
// true: the sum is enqueued on both queues (in place, out_d += peer); false: caller uses the legacy exchange
bool ggml_sycl_b50link_devring_allreduce(ggml_sycl_b50link_devring * r, sycl::queue * q0, sycl::queue * q1,
                                         float * out0, float * out1, int64_t nelem);
// caller has drained both queues
void ggml_sycl_b50link_devring_free(ggml_sycl_b50link_devring * r);
