// sycl/src/qwen35/q36_cuda_compat.hpp - the SYCL port of strata-q36 (src/qwen35/q36_engine.cu): the small CUDA
// surface that engine uses, mapped onto SYCL, so the engine's kernels and host code translate nearly line for line.
//
//   * device side: threadIdx / blockIdx / blockDim / gridDim through the free-function queries (x = dimension 2, as
//     dpct maps them), __syncthreads -> group_barrier, __shfl_xor_sync -> permute_group_by_xor over a 32-lane
//     sub-group (every launch requires sub-group size 32, as the CUDA kernels assume 32-lane warps), atomicAdd ->
//     atomic_ref, __shared__ arrays -> group_local_memory_for_overwrite (rewritten by sycl/tools/q36_port.py);
//   * launches: `k<<<g, b, 0, s>>>(args)` -> Q36_LAUNCH(s, g, b, (k), args): the arguments are evaluated on the host
//     and passed by value, the kernel is a plain function called inside one parallel_for;
//   * host side: streams are in-order sycl::queue*, cudaMalloc / cudaMemcpy* / cudaMemset* / events / pinned memory on
//     the CURRENT device (q36s::set_device), cuBLAS's two products on oneMKL, CUDA graphs absent (the engine runs
//     eagerly: --no-graph is forced).
#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <oneapi/mkl.hpp>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

// ------------------------------------------------------------------------------------------------ device side
namespace q36s {
struct U3 {
    unsigned x, y, z;
};
inline sycl::nd_item<3> it() { return sycl::ext::oneapi::this_work_item::get_nd_item<3>(); }
inline U3 tid_() {
    const auto i = it();
    return {(unsigned) i.get_local_id(2), (unsigned) i.get_local_id(1), (unsigned) i.get_local_id(0)};
}
inline U3 bid_() {
    const auto i = it();
    return {(unsigned) i.get_group(2), (unsigned) i.get_group(1), (unsigned) i.get_group(0)};
}
inline U3 bdim_() {
    const auto i = it();
    return {(unsigned) i.get_local_range(2), (unsigned) i.get_local_range(1), (unsigned) i.get_local_range(0)};
}
inline U3 gdim_() {
    const auto i = it();
    return {(unsigned) i.get_group_range(2), (unsigned) i.get_group_range(1), (unsigned) i.get_group_range(0)};
}
inline void sync() { sycl::group_barrier(it().get_group()); }
template <class T> inline T shfl_xor(T v, int m) { return sycl::permute_group_by_xor(it().get_sub_group(), v, (unsigned) m); }
template <class T> inline T shfl(T v, int src) { return sycl::select_from_group(it().get_sub_group(), v, (unsigned) src); }
template <class T> inline T atomic_add(T* p, T v) {
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::generic_space> a(*p);
    return a.fetch_add(v);
}
template <class A, class B> inline auto mn(A a, B b) { return a < b ? a : b; }
template <class A, class B> inline auto mx(A a, B b) { return a < b ? b : a; }
}  // namespace q36s

#define threadIdx (::q36s::tid_())
#define blockIdx (::q36s::bid_())
#define blockDim (::q36s::bdim_())
#define gridDim (::q36s::gdim_())
#define __syncthreads() ::q36s::sync()
#define __syncwarp(...) sycl::group_barrier(::q36s::it().get_sub_group())
#define __shfl_xor_sync(mask, v, m, ...) ::q36s::shfl_xor((v), (m))
#define __shfl_sync(mask, v, src, ...) ::q36s::shfl((v), (src))
#define atomicAdd(p, v) ::q36s::atomic_add((p), (v))
#define __global__ __attribute__((always_inline)) inline
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __ldg(p) (*(p))
#define Q36_SHARED(T, name) auto& name = *sycl::ext::oneapi::group_local_memory_for_overwrite<T>(::q36s::it().get_group())

using __half = sycl::half;
using half = sycl::half;
inline float rsqrtf(float v) { return sycl::rsqrt(v); }
inline float __expf(float v) { return sycl::exp(v); }
inline void sincosf(float v, float* s, float* c) {
    *s = sycl::sin(v);
    *c = sycl::cos(v);
}
inline sycl::half __float2half(float v) { return sycl::half(v); }
inline float __half2float(sycl::half v) { return (float) v; }
inline sycl::half __ushort_as_half(unsigned short v) { return sycl::bit_cast<sycl::half>(v); }
inline unsigned short __half_as_ushort(sycl::half v) { return sycl::bit_cast<unsigned short>(v); }
inline float __int_as_float(int v) { return sycl::bit_cast<float>(v); }
inline int __float_as_int(float v) { return sycl::bit_cast<int>(v); }

struct alignas(16) float4 {
    float x, y, z, w;
};
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

// ------------------------------------------------------------------------------------------------ devices / launches
namespace q36s {
// devices are dpct's (the order of ONEAPI_DEVICE_SELECTOR, level_zero:0 first), so every USM pointer is in the context
// the migrated kernel libraries use (they enqueue on strata::q_of(stream) and allocate on dpct's queues)
inline int n_devices() { return (int) dpct::dev_mgr::instance().device_count(); }
inline int& cur_dev() {
    static int c = 0;
    return c;
}
inline std::vector<size_t>& used_bytes() {
    static std::vector<size_t> v(64, 0);
    return v;
}
inline void set_device(int i) {
    cur_dev() = i;
    dpct::select_device((unsigned) i);
}
inline sycl::queue& dq() { return dpct::get_in_order_queue(); }
inline std::vector<sycl::queue*>& all_queues() {
    static std::vector<sycl::queue*> v;
    return v;
}
inline std::mutex& qmu() {
    static std::mutex m;
    return m;
}

template <class F, class... A> inline void launch(sycl::queue* q, dim3 g, dim3 b, F f, A... a) {
    if (g.x == 0 || g.y == 0 || g.z == 0) return;
    const sycl::range<3> loc(b.z, b.y, b.x), glob((size_t) g.z * b.z, (size_t) g.y * b.y, (size_t) g.x * b.x);
    q->parallel_for(sycl::nd_range<3>(glob, loc), [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { f(a...); });
}
}  // namespace q36s
#define Q36_LAUNCH(st, g, b, K, ...) ::q36s::launch((st), dim3(g), dim3(b), [](auto... q36a) { K(q36a...); }, ##__VA_ARGS__)

// ------------------------------------------------------------------------------------------------ host runtime
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorNotReady = 600;
constexpr int cudaErrorMemoryAllocation = 2;
inline const char* cudaGetErrorString(int e) { return e == 2 ? "out of device memory" : "SYCL runtime error"; }
inline int cudaGetLastError() { return 0; }
using cudaStream_t = sycl::queue*;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
constexpr unsigned cudaStreamNonBlocking = 1, cudaHostAllocDefault = 0, cudaEventDisableTiming = 2;

template <class T> inline int cudaMalloc(T** p, size_t n) {
    *p = (T*) sycl::malloc_device(n ? n : 1, q36s::dq());
    if (!*p) return cudaErrorMemoryAllocation;
    q36s::used_bytes()[(size_t) q36s::cur_dev()] += n;
    return 0;
}
inline int cudaFree(void* p) {
    if (p) sycl::free(p, q36s::dq());
    return 0;
}
template <class T> inline int cudaHostAlloc(T** p, size_t n, unsigned) {
    *p = (T*) sycl::malloc_host(n ? n : 1, q36s::dq());
    return *p ? 0 : cudaErrorMemoryAllocation;
}
inline int cudaFreeHost(void* p) {
    if (p) sycl::free(p, q36s::dq());
    return 0;
}
inline int cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    if (n) q36s::dq().memcpy(d, s, n).wait();
    return 0;
}
inline int cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, sycl::queue* q) {
    if (n) (q ? *q : q36s::dq()).memcpy(d, s, n);
    return 0;
}
inline int cudaMemset(void* p, int v, size_t n) {
    if (n) q36s::dq().memset(p, v, n).wait();
    return 0;
}
inline int cudaMemsetAsync(void* p, int v, size_t n, sycl::queue* q) {
    if (n) (q ? *q : q36s::dq()).memset(p, v, n);
    return 0;
}
inline int cudaStreamSynchronize(sycl::queue* q) {
    (q ? *q : q36s::dq()).wait_and_throw();
    return 0;
}
inline int cudaDeviceSynchronize() {
    for (int i = 0; i < q36s::n_devices(); ++i) dpct::dev_mgr::instance().get_device((unsigned) i).queues_wait_and_throw();
    std::lock_guard<std::mutex> lk(q36s::qmu());
    for (auto* q : q36s::all_queues()) q->wait_and_throw();
    return 0;
}
inline int cudaStreamCreateWithFlags(sycl::queue** q, unsigned) {
    *q = dpct::get_current_device().create_in_order_queue();
    std::lock_guard<std::mutex> lk(q36s::qmu());
    q36s::all_queues().push_back(*q);
    return 0;
}
/// free = the device's memory minus what this process allocated and a margin for the runtime (the xe driver gives no
/// over-commit error: an allocation past the card spills into host memory, so the estimate must be conservative).
inline int cudaMemGetInfo(size_t* fr, size_t* tot) {
    const size_t total = q36s::dq().get_device().get_info<sycl::info::device::global_mem_size>();
    const size_t margin = (size_t) 512 << 20, used = q36s::used_bytes()[(size_t) q36s::cur_dev()];
    *tot = total;
    *fr = total > used + margin ? total - used - margin : 0;
    return 0;
}

using cudaEvent_t = sycl::event*;
inline int cudaEventCreateWithFlags(sycl::event** e, unsigned) {
    *e = new sycl::event();
    return 0;
}
inline int cudaEventCreate(sycl::event** e) { return cudaEventCreateWithFlags(e, 0); }
inline int cudaEventRecord(sycl::event* e, sycl::queue* q) {
    *e = (q ? *q : q36s::dq()).ext_oneapi_submit_barrier();
    return 0;
}
inline int cudaStreamWaitEvent(sycl::queue* q, sycl::event* e, unsigned = 0) {
    (q ? *q : q36s::dq()).ext_oneapi_submit_barrier({*e});
    return 0;
}
inline int cudaEventQuery(sycl::event* e) {
    return e->get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete
               ? 0
               : cudaErrorNotReady;
}
inline int cudaEventSynchronize(sycl::event* e) {
    e->wait();
    return 0;
}
inline int cudaEventDestroy(sycl::event* e) {
    delete e;
    return 0;
}

// CUDA graphs: not in this port (the engine runs eagerly; use_graph is forced off)
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
enum { cudaStreamCaptureModeThreadLocal = 0 };
inline int cudaStreamBeginCapture(sycl::queue*, int) { return 1; }
inline int cudaStreamEndCapture(sycl::queue*, cudaGraph_t*) { return 1; }
inline int cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, int) { return 1; }
inline int cudaGraphDestroy(cudaGraph_t) { return 0; }
inline int cudaGraphExecDestroy(cudaGraphExec_t) { return 0; }
inline int cudaGraphLaunch(cudaGraphExec_t, sycl::queue*) { return 1; }

// cuBLAS: the handle is the queue it runs on; the two products the engine calls, on oneMKL (column major as cuBLAS)
using cublasHandle_t = sycl::queue*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_EXECUTION_FAILED = 13 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum { CUDA_R_16F = 2, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT = -1 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
    *h = &q36s::dq();
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t& h, sycl::queue* q) {
    h = q;
    return CUBLAS_STATUS_SUCCESS;
}
inline oneapi::mkl::transpose q36_op(cublasOperation_t o) {
    return o == CUBLAS_OP_T ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
}
inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                  const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta,
                                  float* C, int ldc) {
    try {
        oneapi::mkl::blas::column_major::gemm(*h, q36_op(ta), q36_op(tb), m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: oneMKL gemm: %s\n", e.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}
/// The prompt attention's FP16 x FP16 -> FP32 strided batch (the only form the engine calls).
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                                 int k, const float* alpha, const void* A, int, int lda, long long sa,
                                                 const void* B, int, int ldb, long long sb, const float* beta, void* C, int,
                                                 int ldc, long long sc, int batch, int, int) {
    try {
        if (sc >= (long long) ldc * n) {
            oneapi::mkl::blas::column_major::gemm_batch(*h, q36_op(ta), q36_op(tb), m, n, k, *alpha, (const sycl::half*) A, lda,
                                                        sa, (const sycl::half*) B, ldb, sb, *beta, (float*) C, ldc, sc, batch);
        } else {   // interleaved outputs (the attention values: heads side by side in a row): oneMKL refuses them as a batch
            for (int b = 0; b < batch; ++b)
                oneapi::mkl::blas::column_major::gemm(*h, q36_op(ta), q36_op(tb), m, n, k, *alpha, (const sycl::half*) A + b * sa,
                                                      lda, (const sycl::half*) B + b * sb, ldb, *beta, (float*) C + b * sc, ldc);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: oneMKL gemm_batch: %s\n", e.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// CUDA's min / max overloads for the kernels (mixed int widths)
template <class A, class B> inline auto min(A a, B b) -> decltype(a + b) { return a < b ? a : b; }
template <class A, class B> inline auto max(A a, B b) -> decltype(a + b) { return a < b ? b : a; }
using half2 = sycl::half2;
inline float __low2float(sycl::half2 v) { return (float) v[0]; }
inline float __high2float(sycl::half2 v) { return (float) v[1]; }
inline int cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind, sycl::queue* q) {
    for (size_t r = 0; r < h; ++r) (q ? *q : q36s::dq()).memcpy((char*) d + r * dp, (const char*) s + r * sp, w);
    return 0;
}
#define __isnanf(v) ((bool) sycl::isnan(v))
inline float __fdividef(float a, float b) { return a / b; }
// the IEEE single operations without contraction (a function-call boundary: -ffp-contract=on contracts only within one expression)
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
