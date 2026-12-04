#include <atomic>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-dpas.hpp"

// GGML_SYCL_SUPPORT_XMX=OFF builds skip the DPAS below, as do spir64_gen builds for sub-group 8
// targets (Xe-HPG) or mixed target lists, which cannot compile it
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_DPAS_BUILD 0
#else
#define GGML_SYCL_FA_DPAS_BUILD 1
#endif

#if GGML_SYCL_FA_DPAS_BUILD
static constexpr int   FA_DPAS_WG    = 256;      // work-group size
static constexpr int   FA_DPAS_NSG   = 16;       // sub-groups of 16 lanes
static constexpr int   FA_DPAS_MAX_Q = 31;       // larger batches go to the prefill kernels
static constexpr int   FA_DPAS_MAX_G = 32;       // query heads per KV head
static constexpr float FA_DPAS_MINF  = -1.0e30f; // finite start value of the running max

static bool fattn_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

// head sizes with a compiled kernel (multiples of the 32-dim q4_0 / q8_0 block)
static bool fattn_dpas_head_ok(int64_t d) {
    return d == 64 || d == 96 || d == 128 || d == 256 || d == 512;
}
#endif // GGML_SYCL_FA_DPAS_BUILD

bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_BUILD
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    if (!g_ggml_sycl_fa_dpas || !fattn_dpas_support_arch(ggml_sycl_info().devices[device].hw_info.arch)) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    static const bool enable_dpas_f16 = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16", 0) != 0;
    const bool is_f16_kv = (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16);
    if (Q->type != GGML_TYPE_F32 ||
        (K->type != GGML_TYPE_Q4_0 && K->type != GGML_TYPE_Q8_0 && !(enable_dpas_f16 && is_f16_kv)) ||
        V->type != K->type ||
        (sinks && sinks->type != GGML_TYPE_F32)) {
        return false;
    }
    if (is_f16_kv) {
        if ((K->ne[0] != 256 && K->ne[0] != 128) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
            return false;
        }
        for (const ggml_tensor * t : { K, V }) {
            if (t->nb[0] != sizeof(sycl::half) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0 ||
                (uintptr_t) t->data % 16 != 0) {
                return false;
            }
        }
    } else if (!fattn_dpas_head_ok(K->ne[0]) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return false;
    }
    if (Q->ne[1] < 1 || (!ggml_flash_attn_ext_get_return_lse(dst) && Q->ne[1] > FA_DPAS_MAX_Q) || K->ne[1] < 1) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > FA_DPAS_MAX_G) {
        return false;
    }
    if (Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3]) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(sycl::half) ||
                 mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    if (sinks && (sinks->nb[0] != sizeof(float) || sinks->ne[0] < Q->ne[2])) {
        return false;
    }
    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    // q4_0 / q8_0 rows are read as dwords from the dword at or before the row start: rows must start on 2-byte bounds
    // (head sizes with an odd block count, e.g. 96, put every other head 2 bytes into a dword)
    // so a row's first/last dword may hold 2 bytes outside it; aligned dwords never cross the 128-byte buffer alignment
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 2 != 0 || t->nb[2] % 2 != 0 || t->nb[3] % 2 != 0 ||
            (uintptr_t) t->data % 2 != 0) {
            return false;
        }
    }
    return true;
#endif
}

#if GGML_SYCL_FA_DPAS_BUILD

typedef short fa_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   fa_dpas_int4   __attribute__((ext_vector_type(4)));
typedef int   fa_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float fa_dpas_float8 __attribute__((ext_vector_type(8)));

// Xe2 DPAS (SIMD16, systolic depth 8, repeat count 8) as inline vISA: joint_matrix has no s4 type.
// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s4, 16 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s4(const fa_dpas_short8 & a, const fa_dpas_int4 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=64 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s4.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s8, 32 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s8(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s8.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// acc += a x b. a: 8 rows x 16 f16, one per lane per row. b: 16 x 16 f16 as pairs, 8 dwords per lane, one column per lane.
static inline void fa_dpas_f16(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_float8 & acc) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 DB.0 DA(0,0)\n"
            "}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(acc);
#endif
}

// Block b of a row = f16 scale + NQ dwords of quants (q4_0: 18 bytes, NQ 4; q8_0: 34 bytes, NQ 8), at byte (2 + 4 NQ) b.
// w = the NQ + 1 dwords from that byte / 4. An odd block starts 2 bytes into w[0].
template <int NQ> static inline void fa_dpas_split_block(const uint32_t * w, bool odd, uint32_t & sc, uint32_t * q) {
    if (!odd) {
        sc = w[0] & 0xFFFFu;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = (w[i] >> 16) | (w[i + 1] << 16);
        }
    } else {
        sc = w[0] >> 16;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = w[i + 1];
        }
    }
}

struct fa_dpas_params {
    const char *   Q;
    const char *   K;
    const char *   V;
    const char *   mask;
    float *        dst;
    float *        parts;  // per-split partial results, nsplit > 1 only
    sycl::float2 * meta;   // per-split (max, sum), nsplit > 1 only
    float           scale;
    const float *   sinks;        // per query head softmax sink logit, or null
    const float *   bias_table;   // indexed bias F32 [n_bins, ne02, ne01*ne03], or null
    const int32_t * bias_indices; // indexed bias I32 [n_kv, ne01*ne03], or null
    int             bias_nbins;
    int             bias_nkv;
    int            G;      // query heads per KV head
    int            nq;     // query tokens per work-group
    int            nqc;    // token chunks
    int            ne01;
    int            ne02;
    int            ne11;
    int            ne33;
    int            nsplit;
    int            chunk;  // keys per split
    int            dst_stride;
    int            return_lse;
    int64_t        nb01, nb02, nb03;
    int64_t        nb11, nb12, nb13;
    int64_t        nb21, nb22, nb23;
    int64_t        nb31, nb33;
    const int32_t * d_kv_limit;
};

// One work-group = one KV head x nq query tokens x one slice of the keys: S = Q K^T by s8 x s4 / s8 x s8 DPAS on the
// raw K blocks, online softmax, O^T += V^T P^T by f16 DPAS. ST: stage K/V tiles in SLM (1: 16-byte, 2: dword loads).
// LG: 256-register file (no spills at 32 rows, same occupancy). Q8: K/V are q8_0, else q4_0.
template <int D, int NR16, int KG, int TC, int ST, bool LG, bool Q8,
          bool SHARE_SP = false, bool SPLIT_NB = false, bool OVERLAP_V = false, bool HALF_V = false>
static void fattn_dpas_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX  = 16 * NR16;
    constexpr int RTMAX = RMAX / 8;                         // 8-row tiles in Q.K
    constexpr int TK    = 16 * KG;                          // keys per tile
    static_assert(QK4_0 == QK8_0, "q4_0 and q8_0 blocks hold the same number of dims");
    constexpr int BB    = Q8 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0); // bytes per block
    constexpr int NQ    = (BB - 2) / 4;                     // quant dwords per block
    constexpr int NB    = D / QK4_0;                        // blocks per row
    constexpr int DPS   = D <= 128 ? 8 : D <= 256 ? 16 : 32; // head dims per sub-group in P.V, inside one 32-dim block
    constexpr int NPV   = D / DPS;                          // sub-groups doing P.V, the rest only reach its barrier
    constexpr bool ALLPV = NPV == FA_DPAS_NSG;              // every sub-group does P.V: no runtime check in the loops
    constexpr int XT    = DPS / 8;                          // 8-dim tiles per sub-group in P.V
    constexpr int S_STRIDE = SHARE_SP ? (TK + 8) : TK;       // float row stride of S
    constexpr int PS       = SHARE_SP ? (2 * S_STRIDE) : (TK + 16); // f16 row stride of P (odd 32B chunks)
    constexpr int RW    = NB * BB / 4;                      // dwords per row
    constexpr bool ODD  = (NB * BB) % 4 != 0;               // odd block count: rows may start 2 bytes into a dword
    constexpr int SW    = RW + 1;                           // odd SLM row stride: no bank conflicts for lane = key
    static_assert(D % QK4_0 == 0 && D % DPS == 0 && NPV <= FA_DPAS_NSG && QK4_0 % DPS == 0, "unsupported head size");
    static_assert(ST != 1 || RW % 4 == 0, "16-byte staging needs rows of 16-byte multiples");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ8(sycl::range<1>(RTMAX * NB * 16), cgh); // Q s8 [tile][block][lane]
        sycl::local_accessor<fa_dpas_float8, 1> sDQ(sycl::range<1>(RTMAX * NB), cgh);      // Q scales [tile][block]
        sycl::local_accessor<float, 1>          sS(sycl::range<1>(SHARE_SP ? 1 : RMAX * TK), cgh); // S [row][key]
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);           // P f16 (or shared S/P)
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(ST ? TK * SW : 1), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid   = it.get_local_id(2);
                const int split = it.get_group(2);
                const int kvh   = it.get_group(1);
                const int seq   = it.get_group(0) / p.nqc;
                const int c0    = (it.get_group(0) % p.nqc) * p.nq;
                const int G     = p.G;
                const int R     = p.nq * G;
                const int RT    = (R + 7) / 8;
                auto      sg    = it.get_sub_group();
                const int w     = tid / 16;
                const int lane  = tid % 16;
                short *   sQs   = (short *) &sQ8[0];
                short *   sPs   = (short *) &sP[0];
                float *   sSf   = SHARE_SP ? (float *) &sP[0] : &sS[0];

                // Q -> s8, one scale per row and block. Lane l holds the 2 dims of K column elements 2 l, 2 l + 1:
                // q4_0 packs dims l and l + 16 into byte l, q8_0 stores dims in order
                for (int e = tid; e < RT * 8 * NB; e += FA_DPAS_WG) {
                    const int  r    = e / NB;
                    const int  b    = e % NB;
                    const int  c    = c0 + r / G;
                    const bool real = r < R && c < p.ne01;
                    const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                        (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * QK4_0;
                    float x[QK4_0];
                    float amax = 0.0f;
#pragma unroll
                    for (int i = 0; i < QK4_0; ++i) {
                        x[i] = real ? qr[i] * p.scale : 0.0f;
                        amax = sycl::fmax(amax, sycl::fabs(x[i]));
                    }
                    const float dq = amax / 127.0f;
                    const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
                    const int   t  = r / 8;
                    const int   m  = r % 8;
                    ((float *) &sDQ[0])[(t * NB + b) * 8 + m] = dq;
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const int lo = (int) sycl::rint(x[Q8 ? 2 * l : l] * iq);
                        const int hi = (int) sycl::rint(x[Q8 ? 2 * l + 1 : l + 16] * iq);
                        sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) ((lo & 0xFF) | ((hi & 0xFF) << 8));
                    }
                }
                // rows without a query keep P = 0
                for (int e = tid; e < RMAX * PS; e += FA_DPAS_WG) {
                    sPs[e] = 0;
                }
                if (tid < RMAX) {
                    // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
                    const bool sink = p.sinks && split == 0 && tid < R;
                    sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                    sL[tid] = sink ? 1.0f : 0.0f;
                    sA[tid] = 1.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);

                const int    kv_lim  = p.d_kv_limit ? sycl::min(*p.d_kv_limit, p.ne11) : p.ne11;
                const int    chunk   = p.d_kv_limit ? (((((kv_lim + TK - 1) / TK) + p.nsplit - 1) / p.nsplit) * TK) : p.chunk;
                const int    k_begin = split * chunk;
                const int    k_end   = sycl::min(k_begin + chunk, kv_lim);
                const char * Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
                const char * Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
                const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

                // O^T: lane = query row, element m = head dim
                fa_dpas_float8 o[NR16][XT];
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        o[t][x] = 0.0f;
                    }
                }
                // the dims of this sub-group lie in one V block
                const int vb  = (DPS * w) / QK4_0;
                const int vd0 = (DPS * w) % QK4_0;

                // keys past k_end repeat key k_begin, their scores are -inf
                auto stage = [&](const char * base, int64_t nb, int t0) {
                    if constexpr (ST == 2) {
                        for (int e = tid; e < TK * RW; e += FA_DPAS_WG) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            const int j   = t0 + key < k_end ? t0 + key : k_begin;
                            sKV[key * SW + q] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                        return;
                    }
                    constexpr int RV  = ST == 1 ? RW / 4 : 1;
                    constexpr int NV  = TK * RV;
                    constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v[PER];
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int j   = t0 + key < k_end ? t0 + key : k_begin;
                            v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                        }
                    }
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int o   = key * SW + 4 * q;
                            sKV[o + 0] = v[i][0];
                            sKV[o + 1] = v[i][1];
                            sKV[o + 2] = v[i][2];
                            sKV[o + 3] = v[i][3];
                        }
                    }
                };

                // the NQ + 1 dwords of block b: of tile key kk in SLM, or of a row that starts 2 ph bytes into dword row[0]
                auto load_block = [&](const uint32_t * row, int ph, int kk, int b, uint32_t * wv) {
                    const int wd = (2 * ph + BB * b) / 4;
                    if constexpr (ST) {
                        GGML_UNUSED(row);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = sKV[kk * SW + wd + i];
                        }
                    } else {
                        GGML_UNUSED(kk);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = row[wd + i];
                        }
                    }
                };

                // start loading the rows of keys t0 .. t0 + TK - 1 into L1 while the current phase computes
                auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                    constexpr int NL = RW * 4 / 64 + 1; // cache lines per row
                    for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                        const int j = t0 + e / NL;
                        if (j < k_end) {
                            char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                            sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                        }
                    }
                };

                for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                    if constexpr (ST) {
                        stage(Kh, p.nb11, t0);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    prefetch_rows(Vh, p.nb21, t0);

                    // S = Q K^T, job = (key group, TC row tiles) or split-NB across 2 sub-groups per key group
                    if constexpr (SPLIT_NB) {
                        static_assert(KG == 8 && FA_DPAS_NSG == 16 && NB % 2 == 0, "SPLIT_NB requires KG=8, 16 sub-groups, even NB");
                        const int  kg   = w % KG;
                        const int  part = w / KG;
                        const int  b0   = part * (NB / 2);
                        const int  b1   = b0 + (NB / 2);
                        const int  j    = t0 + kg * 16 + lane;
                        const bool jv   = j < k_end;
                        const char *     kb = Kh + (int64_t) (jv ? j : k_begin) * p.nb11;
                        const int        kp = (ST || !ODD) ? 0 : (int) (((uintptr_t) kb >> 1) & 1);
                        const uint32_t * kr = (const uint32_t *) (kb - 2 * kp);
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
#pragma unroll
                        for (int b = b0; b < b1; ++b) {
                            uint32_t wv[NQ + 1];
                            uint32_t sc;
                            uint32_t q[NQ];
                            load_block(kr, kp, kg * 16 + lane, b, wv);
                            fa_dpas_split_block<NQ>(wv, (b + kp) % 2 != 0, sc, q);
                            const float dk = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                if (tt < RT) {
                                    fa_dpas_int8 ia;
                                    if constexpr (Q8) {
                                        const fa_dpas_int8 bv = { (int) q[0], (int) q[1], (int) q[2], (int) q[3],
                                                                  (int) q[4], (int) q[5], (int) q[6], (int) q[7] };
                                        fa_dpas_s8_s8(sQ8[(tt * NB + b) * 16 + lane], bv, ia);
                                    } else {
                                        const fa_dpas_int4 bv = { (int) (q[0] ^ 0x88888888u), (int) (q[1] ^ 0x88888888u),
                                                                  (int) (q[2] ^ 0x88888888u), (int) (q[3] ^ 0x88888888u) };
                                        fa_dpas_s8_s4(sQ8[(tt * NB + b) * 16 + lane], bv, ia);
                                    }
                                    const fa_dpas_float8 ds = sDQ[tt * NB + b] * dk;
                                    s[tt] += __builtin_convertvector(ia, fa_dpas_float8) * ds;
                                }
                            }
                        }
                        if (part == 0) {
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                if (tt < RT) {
#pragma unroll
                                    for (int m = 0; m < 8; ++m) {
                                        const int r = tt * 8 + m;
                                        if (r < R) {
                                            sSf[r * S_STRIDE + kg * 16 + lane] = s[tt][m];
                                        }
                                    }
                                }
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        if (part == 1) {
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                if (tt < RT) {
#pragma unroll
                                    for (int m = 0; m < 8; ++m) {
                                        const int r = tt * 8 + m;
                                        const int c = c0 + r / G;
                                        if (r < R) {
                                            const bool  ok = jv && c < p.ne01;
                                            float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                            if (ok && p.bias_table) {
                                                const int     h   = kvh * G + r % G;
                                                const int64_t qf  = (int64_t) seq * p.ne01 + c;
                                                const int32_t bin = p.bias_indices[qf * p.bias_nkv + j];
                                                mv += p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                                            }
                                            const float s0 = sSf[r * S_STRIDE + kg * 16 + lane];
                                            sSf[r * S_STRIDE + kg * 16 + lane] = ok ? (s0 + s[tt][m]) + mv : -INFINITY;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        const int nch = (RT + TC - 1) / TC;
                        for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                            const int  kg = job % KG;
                            const int  ch = job / KG;
                            const int  j  = t0 + kg * 16 + lane;
                            const bool jv = j < k_end;
                            const char *     kb = Kh + (int64_t) (jv ? j : k_begin) * p.nb11;
                            const int        kp = (ST || !ODD) ? 0 : (int) (((uintptr_t) kb >> 1) & 1); // row starts 2 bytes into a dword
                            const uint32_t * kr = (const uint32_t *) (kb - 2 * kp);
                            fa_dpas_float8 s[TC];
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                s[tt] = 0.0f;
                            }
#pragma unroll
                            for (int b = 0; b < NB; ++b) {
                                uint32_t wv[NQ + 1];
                                uint32_t sc;
                                uint32_t q[NQ];
                                load_block(kr, kp, kg * 16 + lane, b, wv);
                                fa_dpas_split_block<NQ>(wv, (b + kp) % 2 != 0, sc, q);
                                const float dk = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
#pragma unroll
                                for (int tt = 0; tt < TC; ++tt) {
                                    const int t = ch * TC + tt;
                                    if (t < RT) {
                                        fa_dpas_int8 ia;
                                        if constexpr (Q8) {
                                            const fa_dpas_int8 bv = { (int) q[0], (int) q[1], (int) q[2], (int) q[3],
                                                                      (int) q[4], (int) q[5], (int) q[6], (int) q[7] };
                                            fa_dpas_s8_s8(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                        } else {
                                            // u4 (n + 8) -> s4 n
                                            const fa_dpas_int4 bv = { (int) (q[0] ^ 0x88888888u), (int) (q[1] ^ 0x88888888u),
                                                                      (int) (q[2] ^ 0x88888888u), (int) (q[3] ^ 0x88888888u) };
                                            fa_dpas_s8_s4(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                        }
                                        const fa_dpas_float8 ds = sDQ[t * NB + b] * dk;
                                        s[tt] += __builtin_convertvector(ia, fa_dpas_float8) * ds;
                                    }
                                }
                            }
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
#pragma unroll
                                    for (int m = 0; m < 8; ++m) {
                                        const int r = t * 8 + m;
                                        const int c = c0 + r / G;
                                        if (r < R) {
                                            const bool ok = jv && c < p.ne01;
                                            float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                            if (ok && p.bias_table) {
                                                const int     h   = kvh * G + r % G;
                                                const int64_t qf  = (int64_t) seq * p.ne01 + c;
                                                const int32_t bin = p.bias_indices[qf * p.bias_nkv + j];
                                                mv += p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                                            }
                                            sSf[r * S_STRIDE + kg * 16 + lane] = ok ? s[tt][m] + mv : -INFINITY;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    constexpr int V_RV  = ST == 1 ? RW / 4 : 1;
                    constexpr int V_NV  = TK * V_RV;
                    constexpr int V_PER = (V_NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v_stage[(OVERLAP_V && ST == 1) ? V_PER : 1];
                    if constexpr (ST) {
                        if constexpr (OVERLAP_V && ST == 1) {
#pragma unroll
                            for (int i = 0; i < V_PER; ++i) {
                                const int e = tid + i * FA_DPAS_WG;
                                if (e < V_NV) {
                                    const int key = e / V_RV;
                                    const int q   = e - key * V_RV;
                                    const int j   = t0 + key < k_end ? t0 + key : k_begin;
                                    v_stage[i] = ((const sycl::uint4 *) (Vh + (int64_t) j * p.nb21))[q];
                                }
                            }
                        } else {
                            stage(Vh, p.nb21, t0); // the softmax does not use sKV
                        }
                    }

                    // online softmax per row -> P (in-place over S when SHARE_SP; reduce_over_group syncs sg reads before writes)
                    for (int r = w; r < R; r += FA_DPAS_NSG) {
                        float sv[KG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            sv[i] = sSf[r * S_STRIDE + i * 16 + lane];
                            mt    = sycl::fmax(mt, sv[i]);
                        }
                        mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = sM[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        float       lt    = 0.0f;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            const float pv = sycl::native::exp(sv[i] - m_new);
                            sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                            lt += pv;
                        }
                        lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                        if (lane == 0) {
                            const float a = sycl::native::exp(m_old - m_new);
                            sA[r] = a;
                            sL[r] = sL[r] * a + lt;
                            sM[r] = m_new;
                        }
                    }
                    if constexpr (OVERLAP_V && ST == 1) {
#pragma unroll
                        for (int i = 0; i < V_PER; ++i) {
                            const int e = tid + i * FA_DPAS_WG;
                            if (e < V_NV) {
                                const int key = e / V_RV;
                                const int q   = e - key * V_RV;
                                const int o   = key * SW + 4 * q;
                                sKV[o + 0] = v_stage[i][0];
                                sKV[o + 1] = v_stage[i][1];
                                sKV[o + 2] = v_stage[i][2];
                                sKV[o + 3] = v_stage[i][3];
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    prefetch_rows(Kh, p.nb11, t0 + TK);

                    // O^T = diag(alpha) O^T + V^T P^T. A = V^T (8 dims x 16 keys, lane = key), B = P^T (16 keys x 16 rows)
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const float a = sA[t * 16 + lane];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
                            o[t][x] *= a;
                        }
                    }
#pragma unroll 1
                    for (int kg = 0; kg < ((ALLPV || w < NPV) ? KG : 0); ++kg) {
                        const int  j  = t0 + kg * 16 + lane;
                        const bool jv = j < k_end;
                        fa_dpas_short8 va[XT];
                        if constexpr (HALF_V && Q8 && ST && DPS == 16) {
                            const int kk   = kg * 16 + lane;
                            const int base = kk * SW + (BB * vb) / 4;
                            uint32_t  sc;
                            uint32_t  qh[4];
                            if ((vb & 1) == 0) {
                                const uint32_t w0 = sKV[base];
                                sc = w0 & 0xFFFFu;
                                if (vd0 == 0) {
                                    uint32_t prev = w0;
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const uint32_t next = sKV[base + i + 1];
                                        qh[i] = (prev >> 16) | (next << 16);
                                        prev = next;
                                    }
                                } else {
                                    uint32_t prev = sKV[base + 4];
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const uint32_t next = sKV[base + 5 + i];
                                        qh[i] = (prev >> 16) | (next << 16);
                                        prev = next;
                                    }
                                }
                            } else {
                                sc = sKV[base] >> 16;
                                const int qoff = (vd0 == 0) ? 1 : 5;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    qh[i] = sKV[base + qoff + i];
                                }
                            }
                            const float dv = jv ? static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc)) : 0.0f;
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int dl = x * 8 + m;
                                    const int v  = (int8_t) ((qh[dl / 4] >> (8 * (dl % 4))) & 0xFF);
                                    va[x][m] = (short) sycl::bit_cast<uint16_t>(sycl::half((float) v * dv));
                                }
                            }
                        } else {
                            const char *     vbp = Vh + (int64_t) (jv ? j : k_begin) * p.nb21;
                            const int        vp  = (ST || !ODD) ? 0 : (int) (((uintptr_t) vbp >> 1) & 1);
                            const uint32_t * vr  = (const uint32_t *) (vbp - 2 * vp);
                            uint32_t wv[NQ + 1];
                            uint32_t sc;
                            uint32_t q[NQ];
                            load_block(vr, vp, kg * 16 + lane, vb, wv);
                            fa_dpas_split_block<NQ>(wv, (vb + vp) % 2 != 0, sc, q);
                            const float dv = jv ? static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc)) : 0.0f;
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int d = vd0 + x * 8 + m;
                                    int       v;
                                    if constexpr (Q8) {
                                        v = (int8_t) ((q[d / 4] >> (8 * (d % 4))) & 0xFF);
                                    } else {
                                        const int byte = d % 16;
                                        v = (int) ((q[byte / 4] >> (8 * (byte % 4) + 4 * (d / 16))) & 0xF) - 8;
                                    }
                                    va[x][m] = (short) sycl::bit_cast<uint16_t>(sycl::half((float) v * dv));
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                fa_dpas_f16(va[x], pb, o[t][x]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const int r = t * 16 + lane;
                    const int c = c0 + r / G;
                    if ((ALLPV || w < NPV) && r < R && c < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                        const float   l   = sL[r];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = w * DPS + x * 8 + m;
                                if (p.nsplit == 1) {
                                    p.dst[jdu * p.dst_stride + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                    if (p.return_lse && w == 0 && x == 0 && m == 0) {
                                        p.dst[jdu * p.dst_stride + D]     = l > 0.0f ? (sM[r] + sycl::log(l)) : -1.0e30f;
                                        p.dst[jdu * p.dst_stride + D + 1] = 0.0f;
                                    }
                                } else {
                                    p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                                }
                            }
                        }
                    }
                }
                if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                    p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
                }
            };
        if constexpr (LG) {
            cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern);
        } else {
            cgh.parallel_for(ndr, kern);
        }
    });
}

template <int D, int NR16, int KG, int TC, int ST, bool Q8,
          bool SHARE_SP = false, bool SPLIT_NB = false, bool OVERLAP_V = false, bool HALF_V = false>
static void fattn_dpas_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                            bool single_query_tiles = false, int wave_div = 1,
                            const int32_t * d_kv_limit = nullptr) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int ne01 = Q->ne[1];
    const int ne11 = K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q    = (const char *) Q->data;
    p.K    = (const char *) K->data;
    p.V    = (const char *) V->data;
    p.mask = mask ? (const char *) mask->data : nullptr;
    p.sinks = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    const bool has_ib = ggml_flash_attn_ext_bias_is_indexed(dst);
    p.bias_table   = has_ib ? (const float *)   dst->src[6]->data : nullptr;
    p.bias_indices = has_ib ? (const int32_t *) dst->src[7]->data : nullptr;
    p.bias_nbins   = has_ib ? (int) dst->src[6]->ne[0] : 0;
    p.bias_nkv     = has_ib ? (int) dst->src[7]->ne[0] : 0;
    p.dst  = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G    = Q->ne[2] / K->ne[2];
    p.nq   = single_query_tiles ? 1 : std::max(1, std::min(ne01, 16 * NR16 / p.G));
    p.nqc  = (ne01 + p.nq - 1) / p.nq;
    p.ne01 = ne01;
    p.ne02 = Q->ne[2];
    p.ne11 = ne11;
    p.ne33 = mask ? mask->ne[3] : 1;
    p.nb01 = Q->nb[1];
    p.nb02 = Q->nb[2];
    p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1];
    p.nb12 = K->nb[2];
    p.nb13 = K->nb[3];
    p.nb21 = V->nb[1];
    p.nb22 = V->nb[2];
    p.nb23 = V->nb[3];
    p.nb31 = mask ? mask->nb[1] : 0;
    p.nb33 = mask ? mask->nb[3] : 0;
    p.d_kv_limit = d_kv_limit;

    // split the keys so that all work-groups run in one wave
    // SLM fits about 4 work-groups per Xe2 core with 16 rows, 2 with 32. Xe2 core = 8 EUs, nsm = EUs / 16.
    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    const int wave     = std::max(1, (xe_cores * (NR16 == 1 ? 4 : 2)) / wave_div);
    const int ntiles   = (ne11 + TK - 1) / TK;
    const int query_tiles_per_wave = single_query_tiles ? 1 : p.nqc;
    int nsplit = std::max(1, std::min(wave / (nkvh * ne03 * query_tiles_per_wave), ntiles));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;
    p.return_lse = ggml_flash_attn_ext_get_return_lse(dst) ? 1 : 0;
    p.dst_stride = p.return_lse ? (D + 2) : D;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nrows(dst) * D);
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    // the large register file pays off for 32-row launches from about 4K keys
    if constexpr (SHARE_SP) {
        fattn_dpas_kernel<D, NR16, KG, TC, ST, true, Q8, SHARE_SP, SPLIT_NB, OVERLAP_V, HALF_V>(p, nkvh, ne03, stream);
    } else if (NR16 == 2 && ne11 >= 4096) {
        fattn_dpas_kernel<D, NR16, KG, TC, ST, true, Q8, SHARE_SP, SPLIT_NB, OVERLAP_V, HALF_V>(p, nkvh, ne03, stream);
    } else {
        fattn_dpas_kernel<D, NR16, KG, TC, ST, false, Q8, SHARE_SP, SPLIT_NB, OVERLAP_V, HALF_V>(p, nkvh, ne03, stream);
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    const bool ret_lse = p.return_lse != 0;
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get(), ret_lse);
                });
        });
    }
}

template <bool Q8> static void fattn_dpas_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit = nullptr) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int D    = K->ne[0];
    const int G    = Q->ne[2] / K->ne[2];
    const int ne01 = Q->ne[1];

    bool aligned16 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned16 = aligned16 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0 &&
                    (uintptr_t) t->data % 16 == 0;
    }


    // Shared-KV staged DPAS path for multi-row verify (and optionally single-row decode for
    // identical plain==MTP geometry). Aliases S and P in SLM so NR16=2 with ST=1 (16-byte
    // coalesced K/V staging) fits under 64 KiB SLM (2 WGs per Xe2 core).
    static const int shared_kv = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_SHARED_KV", 0);
    static const int shared_kv_min_q = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_SHARED_KV_MIN_Q", 1);
    if (shared_kv > 0) {
        static std::atomic<bool> logged_cfg{ false };
        if (!logged_cfg.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[fattn-dpas] shared-kv configured mode=%d min_q=%d\n", shared_kv, shared_kv_min_q);
        }
    }
    if (shared_kv > 0 && Q8 && D == 256 && aligned16 &&
        ne01 >= shared_kv_min_q && ne01 * G <= 32 && K->ne[1] >= 4096) {
        static std::atomic<bool> logged_active{ false };
        if (!logged_active.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[fattn-dpas] shared-kv active mode=%d D=%d G=%d ne01=%d ne11=%lld nkvh=%lld\n",
                          shared_kv, D, G, ne01, (long long) K->ne[1], (long long) K->ne[2]);
        }
        const int wave_div = (shared_kv == 4 || shared_kv == 5) ? 2 : 1;
        if ((shared_kv == 3 || shared_kv == 5) && ne01 * G <= 24) {
            fattn_dpas_case<256, 2, 8, 3, 1, Q8, true, true, true, true>(ctx, dst, false, wave_div, d_kv_limit);
            return;
        }
        if (shared_kv == 2) {
            fattn_dpas_case<256, 2, 8, 3, 1, Q8, true, false, true, true>(ctx, dst, false, 1, d_kv_limit);
            return;
        }
        fattn_dpas_case<256, 2, 8, 2, 1, Q8, true, false, true, true>(ctx, dst, false, wave_div, d_kv_limit);
        return;
    }

    // Use one launch plan for small decode and verification batches. With six queries per KV
    // head the three tokens occupy three score tiles. A three-tile job loads each K block
    // once and shares it across those score tiles, while V is already shared by the kernel.
    static const int verify_plan = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_VERIFY_PLAN", 0);
    if (Q8 && D == 256 && G == 6 && ne01 <= 3 && K->ne[1] >= 49152) {
        if (verify_plan == 1) {
            fattn_dpas_case<256, 2, 8, 2, 0, Q8>(ctx, dst, false, 1, d_kv_limit);
            return;
        }
        if (verify_plan == 2) {
            fattn_dpas_case<256, 2, 8, 3, 0, Q8>(ctx, dst, false, 1, d_kv_limit);
            return;
        }
        if (verify_plan == 3) {
            // Keep each row's split-K reduction identical to a single-query launch.
            if (aligned16) {
                fattn_dpas_case<256, 1, 8, 1, 1, Q8>(ctx, dst, true, 1, d_kv_limit);
            } else {
                fattn_dpas_case<256, 1, 16, 1, 0, Q8>(ctx, dst, true, 1, d_kv_limit);
            }
            return;
        }
    }

    // single token decode: staged K/V tiles are faster at long context
    if (D == 256 && ne01 == 1 && G <= 16 && aligned16) {
        fattn_dpas_case<256, 1, 8, 1, 1, Q8>(ctx, dst, false, 1, d_kv_limit);
        return;
    }
    const bool rows16 = ne01 * G <= 16;
    // 256-key tiles for one row tile; 128 at head size 512 so S and the Q copy stay in SLM for the planned waves
#define FATTN_DPAS_D(D_, KG16_)                                                                        \
    case D_:                                                                                           \
        if (rows16) {                                                                                  \
            fattn_dpas_case<D_, 1, KG16_, 1, 0, Q8>(ctx, dst, false, 1, d_kv_limit);                                     \
        } else {                                                                                       \
            fattn_dpas_case<D_, 2, 8, 2, 0, Q8>(ctx, dst, false, 1, d_kv_limit);                                         \
        }                                                                                              \
        break;
    // q8_0 at head size 128: its 136-byte rows gather poorly per lane, stage them in SLM by coalesced dword loads
    bool aligned4 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned4 = aligned4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0 && (uintptr_t) t->data % 4 == 0;
    }
    if (Q8 && D == 128 && aligned4) {
        if (rows16) {
            fattn_dpas_case<128, 1, 16, 1, 2, Q8>(ctx, dst, false, 1, d_kv_limit);
        } else {
            fattn_dpas_case<128, 2, 8, 2, 2, Q8>(ctx, dst, false, 1, d_kv_limit);
        }
        return;
    }
    switch (D) {
        FATTN_DPAS_D( 64, 16)
        FATTN_DPAS_D( 96, 16)
        FATTN_DPAS_D(128, 16)
        FATTN_DPAS_D(256, 16)
        FATTN_DPAS_D(512, 8)
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
#undef FATTN_DPAS_D
}


// Native Xe2 FP16 KV decode kernel using dpas.hf.hf.8.8 for both S = Q K^T and O^T += V^T P^T.
// Stages 16-byte coalesced K/V rows in SLM (SW = D/2 + 1 avoids bank conflicts) and aliases S/P
// so D=256 (KG=4, TK=64, 57.6 KiB SLM) and D=128 (KG=8, TK=128, 57.6 KiB SLM) fit 2 WGs per Xe2 core.
template <int D, int NR16, int KG, int TC, bool SPLIT_NB>
static void fattn_dpas_f16_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX     = 16 * NR16;
    constexpr int RTMAX    = RMAX / 8;
    constexpr int TK       = 16 * KG;
    constexpr int NB       = D / 16;                    // 16-f16 blocks along head dim
    constexpr int DPS      = D / FA_DPAS_NSG;           // head dims per sub-group in P.V (16 for D=256, 8 for D=128)
    constexpr int XT       = DPS / 8;                   // 8-dim tiles per sub-group in P.V
    constexpr int S_STRIDE = TK + 8;                    // float row stride of S
    constexpr int PS       = 2 * S_STRIDE;              // f16 row stride of P (shared with S)
    constexpr int RW       = D / 2;                     // dwords per f16 row (128 for D=256, 64 for D=128)
    constexpr int SW       = RW + 1;                    // odd SLM stride: bank-conflict free
    constexpr int RV       = RW / 4;                    // uint4s per row
    constexpr int NV       = TK * RV;
    constexpr int PER      = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
    static_assert(D % 16 == 0 && RW % 4 == 0 && D % FA_DPAS_NSG == 0 && DPS % 8 == 0, "fattn-dpas-f16 shape");
    static_assert(!SPLIT_NB || (KG == 4 && NB % 2 == 0), "SPLIT_NB requires KG=4 and even NB");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ(sycl::range<1>(RTMAX * NB * 16), cgh);
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(TK * SW), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid  = it.get_local_id(2);
            const int split = it.get_group(2);
            const int kvh  = it.get_group(1);
            const int seq  = it.get_group(0) / p.nqc;
            const int c0   = (it.get_group(0) % p.nqc) * p.nq;
            const int G    = p.G;
            const int R    = p.nq * G;
            const int RT   = (R + 7) / 8;
            auto      sg   = it.get_sub_group();
            const int w    = tid / 16;
            const int lane = tid % 16;
            short *   sQs  = (short *) &sQ[0];
            short *   sPs  = (short *) &sP[0];
            float *   sSf  = (float *) &sP[0];

            // Pack scaled Q directly to f16 in SLM: lane l holds dim b*16 + l for 8 rows t*8 + m
            for (int e = tid; e < RT * 8 * NB; e += FA_DPAS_WG) {
                const int  r    = e / NB;
                const int  b    = e % NB;
                const int  c    = c0 + r / G;
                const bool real = r < R && c < p.ne01;
                const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                    (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * 16;
                const int t = r / 8;
                const int m = r % 8;
#pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const float val = real ? qr[l] * p.scale : 0.0f;
                    sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(val));
                }
            }
            for (int e = tid; e < RMAX * PS; e += FA_DPAS_WG) {
                sPs[e] = 0;
            }
            if (tid < RMAX) {
                const bool sink = p.sinks && split == 0 && tid < R;
                sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                sL[tid] = sink ? 1.0f : 0.0f;
                sA[tid] = 1.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);

            const int          kv_lim  = p.d_kv_limit ? sycl::min(*p.d_kv_limit, p.ne11) : p.ne11;
            const int          chunk   = p.d_kv_limit ? (((((kv_lim + TK - 1) / TK) + p.nsplit - 1) / p.nsplit) * TK) : p.chunk;
            const int          k_begin = split * chunk;
            const int          k_end   = sycl::min(k_begin + chunk, kv_lim);
            const char *       Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
            const char *       Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
            const sycl::half * mrow    = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

            fa_dpas_float8 o[NR16][XT];
#pragma unroll
            for (int t = 0; t < NR16; ++t) {
#pragma unroll
                for (int x = 0; x < XT; ++x) {
                    o[t][x] = 0.0f;
                }
            }

            auto stage = [&](const char * base, int64_t nb, int t0) {
                sycl::uint4 v[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e = tid + i * FA_DPAS_WG;
                    if (e < NV) {
                        const int key = e / RV;
                        const int q   = e - key * RV;
                        const int j   = t0 + key < k_end ? t0 + key : k_begin;
                        v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                    }
                }
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e = tid + i * FA_DPAS_WG;
                    if (e < NV) {
                        const int key = e / RV;
                        const int q   = e - key * RV;
                        const int off = key * SW + 4 * q;
                        sKV[off + 0] = v[i][0];
                        sKV[off + 1] = v[i][1];
                        sKV[off + 2] = v[i][2];
                        sKV[off + 3] = v[i][3];
                    }
                }
            };

            auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                constexpr int NL = RW * 4 / 64;
                for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                    const int j = t0 + e / NL;
                    if (j < k_end) {
                        char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                        sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                    }
                }
            };

            for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                stage(Kh, p.nb11, t0);
                it.barrier(sycl::access::fence_space::local_space);
                prefetch_rows(Vh, p.nb21, t0);

                // S = Q K^T via native f16 DPAS
                if constexpr (SPLIT_NB) {
                    // KG=4, 16 sub-groups: kg = w % 4, part = (w / 4) % 2, ch = w / 8 (handles RT <= 4)
                    const int  nch  = (RT + TC - 1) / TC;
                    const int  kg   = w % KG;
                    const int  part = (w / KG) % 2;
                    const int  ch   = w / (KG * 2);
                    const int  b0   = part * (NB / 2);
                    const int  b1   = b0 + (NB / 2);
                    const int  kk   = kg * 16 + lane;
                    const int  j    = t0 + kk;
                    const bool jv   = j < k_end;
                    fa_dpas_float8 s[TC];
#pragma unroll
                    for (int tt = 0; tt < TC; ++tt) {
                        s[tt] = 0.0f;
                    }
                    if (ch < nch) {
#pragma unroll
                        for (int b = b0; b < b1; ++b) {
                            const int kbase = kk * SW + b * 8;
                            const fa_dpas_int8 bv = {
                                (int) sKV[kbase + 0], (int) sKV[kbase + 1], (int) sKV[kbase + 2], (int) sKV[kbase + 3],
                                (int) sKV[kbase + 4], (int) sKV[kbase + 5], (int) sKV[kbase + 6], (int) sKV[kbase + 7]
                            };
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_f16(sQ[(t * NB + b) * 16 + lane], bv, s[tt]);
                                }
                            }
                        }
                        if (part == 0) {
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
#pragma unroll
                                    for (int m = 0; m < 8; ++m) {
                                        const int r = t * 8 + m;
                                        if (r < R) {
                                            sSf[r * S_STRIDE + kk] = s[tt][m];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (ch < nch && part == 1) {
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + r / G;
                                    if (r < R) {
                                        const bool ok = jv && c < p.ne01;
                                        float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                        if (ok && p.bias_table) {
                                            const int     h   = kvh * G + r % G;
                                            const int64_t qf  = (int64_t) seq * p.ne01 + c;
                                            const int32_t bin = p.bias_indices[qf * p.bias_nkv + j];
                                            mv += p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                                        }
                                        const float s0 = sSf[r * S_STRIDE + kk];
                                        sSf[r * S_STRIDE + kk] = ok ? (s0 + s[tt][m]) + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const int nch = (RT + TC - 1) / TC;
                    for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                        const int  kg = job % KG;
                        const int  ch = job / KG;
                        const int  kk = kg * 16 + lane;
                        const int  j  = t0 + kk;
                        const bool jv = j < k_end;
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            const int kbase = kk * SW + b * 8;
                            const fa_dpas_int8 bv = {
                                (int) sKV[kbase + 0], (int) sKV[kbase + 1], (int) sKV[kbase + 2], (int) sKV[kbase + 3],
                                (int) sKV[kbase + 4], (int) sKV[kbase + 5], (int) sKV[kbase + 6], (int) sKV[kbase + 7]
                            };
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_f16(sQ[(t * NB + b) * 16 + lane], bv, s[tt]);
                                }
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + r / G;
                                    if (r < R) {
                                        const bool ok = jv && c < p.ne01;
                                        float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                        if (ok && p.bias_table) {
                                            const int     h   = kvh * G + r % G;
                                            const int64_t qf  = (int64_t) seq * p.ne01 + c;
                                            const int32_t bin = p.bias_indices[qf * p.bias_nkv + j];
                                            mv += p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                                        }
                                        sSf[r * S_STRIDE + kk] = ok ? s[tt][m] + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // Overlap V global loads with online softmax
                sycl::uint4 v_stage[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e = tid + i * FA_DPAS_WG;
                    if (e < NV) {
                        const int key = e / RV;
                        const int q   = e - key * RV;
                        const int j   = t0 + key < k_end ? t0 + key : k_begin;
                        v_stage[i] = ((const sycl::uint4 *) (Vh + (int64_t) j * p.nb21))[q];
                    }
                }

                // Online softmax per row -> P (in-place over S)
                for (int r = w; r < R; r += FA_DPAS_NSG) {
                    float sv[KG];
                    float mt = -INFINITY;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        sv[i] = sSf[r * S_STRIDE + i * 16 + lane];
                        mt    = sycl::fmax(mt, sv[i]);
                    }
                    mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                    const float m_old = sM[r];
                    const float m_new = sycl::fmax(m_old, mt);
                    float       lt    = 0.0f;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        const float pv = sycl::native::exp(sv[i] - m_new);
                        sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                        lt += pv;
                    }
                    lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                    if (lane == 0) {
                        const float a = sycl::native::exp(m_old - m_new);
                        sA[r] = a;
                        sL[r] = sL[r] * a + lt;
                        sM[r] = m_new;
                    }
                }

#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e = tid + i * FA_DPAS_WG;
                    if (e < NV) {
                        const int key = e / RV;
                        const int q   = e - key * RV;
                        const int off = key * SW + 4 * q;
                        sKV[off + 0] = v_stage[i][0];
                        sKV[off + 1] = v_stage[i][1];
                        sKV[off + 2] = v_stage[i][2];
                        sKV[off + 3] = v_stage[i][3];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                prefetch_rows(Kh, p.nb11, t0 + TK);

                // O^T = diag(alpha) O^T + V^T P^T
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const float a = sA[t * 16 + lane];
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        o[t][x] *= a;
                    }
                }
#pragma unroll 1
                for (int kg = 0; kg < KG; ++kg) {
                    const int  kk = kg * 16 + lane;
                    const int  j  = t0 + kk;
                    const bool jv = j < k_end;
                    fa_dpas_short8 va[XT];
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        if (jv) {
                            const int vbase = kk * SW + (w * DPS + x * 8) / 2;
                            const uint32_t w0 = sKV[vbase + 0];
                            const uint32_t w1 = sKV[vbase + 1];
                            const uint32_t w2 = sKV[vbase + 2];
                            const uint32_t w3 = sKV[vbase + 3];
                            va[x] = {
                                (short) (w0 & 0xFFFFu), (short) (w0 >> 16),
                                (short) (w1 & 0xFFFFu), (short) (w1 >> 16),
                                (short) (w2 & 0xFFFFu), (short) (w2 >> 16),
                                (short) (w3 & 0xFFFFu), (short) (w3 >> 16)
                            };
                        } else {
                            va[x] = 0;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
                            fa_dpas_f16(va[x], pb, o[t][x]);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }

#pragma unroll
            for (int t = 0; t < NR16; ++t) {
                const int r = t * 16 + lane;
                const int c = c0 + r / G;
                if (r < R && c < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                    const float   l   = sL[r];
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const int d = w * DPS + x * 8 + m;
                            if (p.nsplit == 1) {
                                p.dst[jdu * p.dst_stride + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                if (p.return_lse && w == 0 && x == 0 && m == 0) {
                                    p.dst[jdu * p.dst_stride + D]     = l > 0.0f ? (sM[r] + sycl::log(l)) : -1.0e30f;
                                    p.dst[jdu * p.dst_stride + D + 1] = 0.0f;
                                }
                            } else {
                                p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                            }
                        }
                    }
                }
            }
            if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
            }
        };
        cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern);
    });
}

template <int D, int NR16, int KG, int TC, bool SPLIT_NB>
static void fattn_dpas_f16_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit = nullptr) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int ne01 = Q->ne[1];
    const int ne11 = K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    static std::atomic<bool> logged_f16{ false };
    if (!logged_f16.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[fattn-dpas-f16] Xe2 DPAS FP16 KV decode active (D=%d, G=%d, ne01=%d, ne11=%d, nkvh=%d, TK=%d)\n",
                      D, (int)(Q->ne[2] / nkvh), ne01, ne11, nkvh, TK);
    }

    fa_dpas_params p;
    p.Q     = (const char *) Q->data;
    p.K     = (const char *) K->data;
    p.V     = (const char *) V->data;
    p.mask  = mask ? (const char *) mask->data : nullptr;
    p.sinks = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    const bool has_ib = ggml_flash_attn_ext_bias_is_indexed(dst);
    p.bias_table   = has_ib ? (const float *)   dst->src[6]->data : nullptr;
    p.bias_indices = has_ib ? (const int32_t *) dst->src[7]->data : nullptr;
    p.bias_nbins   = has_ib ? (int) dst->src[6]->ne[0] : 0;
    p.bias_nkv     = has_ib ? (int) dst->src[7]->ne[0] : 0;
    p.dst   = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G     = Q->ne[2] / K->ne[2];
    p.nq    = std::max(1, std::min(ne01, 16 * NR16 / p.G));
    p.nqc   = (ne01 + p.nq - 1) / p.nq;
    p.ne01  = ne01;
    p.ne02  = Q->ne[2];
    p.ne11  = ne11;
    p.ne33  = mask ? mask->ne[3] : 1;
    p.nb01  = Q->nb[1];
    p.nb02  = Q->nb[2];
    p.nb03  = Q->nb[3];
    p.nb11  = K->nb[1];
    p.nb12  = K->nb[2];
    p.nb13  = K->nb[3];
    p.nb21  = V->nb[1];
    p.nb22  = V->nb[2];
    p.nb23  = V->nb[3];
    p.nb31  = mask ? mask->nb[1] : 0;
    p.nb33  = mask ? mask->nb[3] : 0;
    p.d_kv_limit = d_kv_limit;

    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    const int wave     = std::max(1, xe_cores * 2);
    const int ntiles   = (ne11 + TK - 1) / TK;
    int nsplit = std::max(1, std::min(wave / (nkvh * ne03 * p.nqc), ntiles));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;
    p.return_lse = ggml_flash_attn_ext_get_return_lse(dst) ? 1 : 0;
    p.dst_stride = p.return_lse ? (D + 2) : D;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nrows(dst) * D);
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    fattn_dpas_f16_kernel<D, NR16, KG, TC, SPLIT_NB>(p, nkvh, ne03, stream);

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    const bool ret_lse = p.return_lse != 0;
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get(), ret_lse);
                });
        });
    }
}

// Wave-balanced KH=32 (TK=32, NR16=1, NSG=8, grf_size<128>) FP16 DPAS Flash Attention for D=128, R<=16.
// Inspired by Basalt #730: higher wave occupancy on Xe2 + SLM bias_table preload + single bias_indices load per key.
static void fattn_dpas_f16_wave32_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int D        = 128;
    constexpr int RMAX     = 16;
    constexpr int RTMAX    = 2;
    constexpr int KG       = 2;
    constexpr int TK       = 32;       // KH = 32 keys per tile
    constexpr int NB       = D / 16;   // 8
    constexpr int NSG      = 8;
    constexpr int WG       = NSG * 16; // 128 threads
    constexpr int DPS      = D / NSG;  // 16 head dims per sub-group in P.V
    constexpr int XT       = DPS / 8;  // 2
    constexpr int S_STRIDE = TK + 8;   // 40 floats
    constexpr int PS       = 2 * S_STRIDE; // 80 f16s (5 fa_dpas_int8s)
    constexpr int RW       = D / 2;    // 64 dwords per f16 row
    constexpr int SW       = RW + 1;   // 65 dwords (bank-conflict free)
    constexpr int RV       = RW / 4;   // 16 uint4s per row
    constexpr int NV       = TK * RV;  // 512 uint4s
    constexpr int PER      = NV / WG;  // 4 uint4s per thread
    constexpr int BIAS_SLM_CAP = 2048;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ(sycl::range<1>(RTMAX * NB * 16), cgh);
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);
        sycl::local_accessor<float, 1>          sPart(sycl::range<1>(4 * RMAX * S_STRIDE), cgh);
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(TK * SW), cgh);
        sycl::local_accessor<float, 1>          sBias(sycl::range<1>(BIAS_SLM_CAP), cgh);

        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * WG),
                                    sycl::range<3>(1, 1, WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid   = it.get_local_id(2);
            const int split = it.get_group(2);
            const int kvh   = it.get_group(1);
            const int seq   = it.get_group(0) / p.nqc;
            const int c0    = (it.get_group(0) % p.nqc) * p.nq;
            const int G     = p.G;
            const int R     = p.nq * G;
            const int RT    = (R + 7) / 8;
            auto      sg    = it.get_sub_group();
            const int w     = tid / 16;
            const int lane  = tid % 16;
            short *   sQs   = (short *) &sQ[0];
            short *   sPs   = (short *) &sP[0];
            float *   sSf   = (float *) &sP[0];

            // Pack scaled Q to f16 in SLM
            for (int e = tid; e < RT * 8 * NB; e += WG) {
                const int  r    = e / NB;
                const int  b    = e % NB;
                const int  c    = c0 + r / G;
                const bool real = r < R && c < p.ne01;
                const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                    (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * 16;
                const int t = r / 8;
                const int m = r % 8;
#pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const float val = real ? qr[l] * p.scale : 0.0f;
                    sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(val));
                }
            }
            for (int e = tid; e < RMAX * PS; e += WG) {
                sPs[e] = 0;
            }
            if (tid < RMAX) {
                const bool sink = p.sinks && split == 0 && tid < R;
                sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                sL[tid] = sink ? 1.0f : 0.0f;
                sA[tid] = 1.0f;
            }

            // Preload indexed bias table into SLM once per WG (768 B for Inkling 2)
            const bool use_slm_bias = (p.bias_table != nullptr) && (R * p.bias_nbins <= BIAS_SLM_CAP);
            if (use_slm_bias) {
                const int total_bias = R * p.bias_nbins;
                for (int e = tid; e < total_bias; e += WG) {
                    const int r   = e / p.bias_nbins;
                    const int bin = e % p.bias_nbins;
                    const int c   = c0 + r / G;
                    if (c < p.ne01) {
                        const int h = kvh * G + r % G;
                        const int64_t qf = (int64_t) seq * p.ne01 + c;
                        sBias[e] = p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                    } else {
                        sBias[e] = 0.0f;
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            const int          kv_lim  = p.d_kv_limit ? sycl::min(*p.d_kv_limit, p.ne11) : p.ne11;
            const int          chunk   = p.d_kv_limit ? (((((kv_lim + TK - 1) / TK) + p.nsplit - 1) / p.nsplit) * TK) : p.chunk;
            const int          k_begin = split * chunk;
            const int          k_end   = sycl::min(k_begin + chunk, kv_lim);
            const char *       Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
            const char *       Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
            const sycl::half * mrow    = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

            fa_dpas_float8 o[XT];
#pragma unroll
            for (int x = 0; x < XT; ++x) {
                o[x] = 0.0f;
            }

            auto stage = [&](const char * base, int64_t nb, int t0) {
                sycl::uint4 v[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int j   = t0 + key < k_end ? t0 + key : k_begin;
                    v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                }
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int off = key * SW + 4 * q;
                    sKV[off + 0] = v[i][0];
                    sKV[off + 1] = v[i][1];
                    sKV[off + 2] = v[i][2];
                    sKV[off + 3] = v[i][3];
                }
            };

            auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                constexpr int NL = RW * 4 / 64;
                for (int e = tid; e < TK * NL; e += WG) {
                    const int j = t0 + e / NL;
                    if (j < k_end) {
                        char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                        sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                    }
                }
            };

            const int kg_q = w & 1;   // 0..1 (16 keys each)
            const int part = w >> 1;  // 0..3 (2 blocks of 16 dims each = 32 dims)
            const int b0   = part * 2;
            const int kk_q = kg_q * 16 + lane;

            for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                stage(Kh, p.nb11, t0);
                it.barrier(sycl::access::fence_space::local_space);
                prefetch_rows(Vh, p.nb21, t0);

                // S = Q K^T across all 8 subgroups (KG=2 x 4 NB-parts)
                fa_dpas_float8 s[RTMAX];
#pragma unroll
                for (int t = 0; t < RTMAX; ++t) {
                    s[t] = 0.0f;
                }
#pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    const int b = b0 + bi;
                    const int kbase = kk_q * SW + b * 8;
                    const fa_dpas_int8 bv = {
                        (int) sKV[kbase + 0], (int) sKV[kbase + 1], (int) sKV[kbase + 2], (int) sKV[kbase + 3],
                        (int) sKV[kbase + 4], (int) sKV[kbase + 5], (int) sKV[kbase + 6], (int) sKV[kbase + 7]
                    };
#pragma unroll
                    for (int t = 0; t < RTMAX; ++t) {
                        if (t < RT) {
                            fa_dpas_f16(sQ[(t * NB + b) * 16 + lane], bv, s[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < RTMAX; ++t) {
                    if (t < RT) {
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const int r = t * 8 + m;
                            if (r < R) {
                                sPart[(part * RMAX + r) * S_STRIDE + kk_q] = s[t][m];
                            }
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // Reduce 4 NB-parts + add mask + indexed bias (bias_indices loaded ONCE per (c, j))
                if (part == 0) {
                    const int  j  = t0 + kk_q;
                    const bool jv = j < k_end;
                    for (int cl = 0; cl < p.nq; ++cl) {
                        const int  c  = c0 + cl;
                        const bool ok = jv && c < p.ne01;
                        const float mv_mask = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                        int32_t bin = 0;
                        const int64_t qf = (int64_t) seq * p.ne01 + c;
                        if (ok && p.bias_table) {
                            bin = p.bias_indices[qf * p.bias_nkv + j];
                        }
                        for (int g = 0; g < G; ++g) {
                            const int r = cl * G + g;
                            if (r < R) {
                                const float sum =
                                    sPart[(0 * RMAX + r) * S_STRIDE + kk_q] +
                                    sPart[(1 * RMAX + r) * S_STRIDE + kk_q] +
                                    sPart[(2 * RMAX + r) * S_STRIDE + kk_q] +
                                    sPart[(3 * RMAX + r) * S_STRIDE + kk_q];
                                float mv = mv_mask;
                                if (ok && p.bias_table) {
                                    mv += use_slm_bias ? sBias[r * p.bias_nbins + bin]
                                                       : p.bias_table[(qf * p.ne02 + (kvh * G + g)) * p.bias_nbins + bin];
                                }
                                sSf[r * S_STRIDE + kk_q] = ok ? (sum + mv) : -INFINITY;
                            }
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // Overlap V global loads with online softmax
                sycl::uint4 v_stage[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int j   = t0 + key < k_end ? t0 + key : k_begin;
                    v_stage[i] = ((const sycl::uint4 *) (Vh + (int64_t) j * p.nb21))[q];
                }

                // Online softmax per row -> P (in-place over S)
                for (int r = w; r < R; r += NSG) {
                    float sv[KG];
                    float mt = -INFINITY;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        sv[i] = sSf[r * S_STRIDE + i * 16 + lane];
                        mt    = sycl::fmax(mt, sv[i]);
                    }
                    mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                    const float m_old = sM[r];
                    const float m_new = sycl::fmax(m_old, mt);
                    float       lt    = 0.0f;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        const float pv = sycl::native::exp(sv[i] - m_new);
                        sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                        lt += pv;
                    }
                    lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                    if (lane == 0) {
                        const float a = sycl::native::exp(m_old - m_new);
                        sA[r] = a;
                        sL[r] = sL[r] * a + lt;
                        sM[r] = m_new;
                    }
                }

#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int off = key * SW + 4 * q;
                    sKV[off + 0] = v_stage[i][0];
                    sKV[off + 1] = v_stage[i][1];
                    sKV[off + 2] = v_stage[i][2];
                    sKV[off + 3] = v_stage[i][3];
                }
                it.barrier(sycl::access::fence_space::local_space);
                prefetch_rows(Kh, p.nb11, t0 + TK);

                // O^T = diag(alpha) O^T + V^T P^T (NR16 = 1, all 8 subgroups active on DPS=16)
                const float a = sA[lane];
#pragma unroll
                for (int x = 0; x < XT; ++x) {
                    o[x] *= a;
                }
#pragma unroll
                for (int kg = 0; kg < KG; ++kg) {
                    const int  kk = kg * 16 + lane;
                    const int  j  = t0 + kk;
                    const bool jv = j < k_end;
                    fa_dpas_short8 va[XT];
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        if (jv) {
                            const int vbase = kk * SW + (w * DPS + x * 8) / 2;
                            const uint32_t w0 = sKV[vbase + 0];
                            const uint32_t w1 = sKV[vbase + 1];
                            const uint32_t w2 = sKV[vbase + 2];
                            const uint32_t w3 = sKV[vbase + 3];
                            va[x] = {
                                (short) (w0 & 0xFFFFu), (short) (w0 >> 16),
                                (short) (w1 & 0xFFFFu), (short) (w1 >> 16),
                                (short) (w2 & 0xFFFFu), (short) (w2 >> 16),
                                (short) (w3 & 0xFFFFu), (short) (w3 >> 16)
                            };
                        } else {
                            va[x] = 0;
                        }
                    }
                    const fa_dpas_int8 pb = sP[(lane * PS + kg * 16) / 16];
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        fa_dpas_f16(va[x], pb, o[x]);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }

            const int r = lane;
            const int c = c0 + r / G;
            if (r < R && c < p.ne01) {
                const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                const float   l   = sL[r];
#pragma unroll
                for (int x = 0; x < XT; ++x) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int d = w * DPS + x * 8 + m;
                        if (p.nsplit == 1) {
                            p.dst[jdu * p.dst_stride + d] = l > 0.0f ? o[x][m] / l : 0.0f;
                            if (p.return_lse && w == 0 && x == 0 && m == 0) {
                                p.dst[jdu * p.dst_stride + D]     = l > 0.0f ? (sM[r] + sycl::log(l)) : -1.0e30f;
                                p.dst[jdu * p.dst_stride + D + 1] = 0.0f;
                            }
                        } else {
                            p.parts[(jdu * p.nsplit + split) * D + d] = o[x][m];
                        }
                    }
                }
            }
            if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
            }
        };
        cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }, kern);
    });
}

// Deep full-attention FP16 DPAS kernel (D=128, NR16=1, KG=8, TK=128, NSG=16, grf_size<128>):
// Keeps TK=128 minimal barrier rate (3/128 keys) while halving RMAX to 16 (2x Xe2 occupancy),
// preloading indexed bias_table into SLM (768 B), loading bias_indices once per (c, j),
// and wave-balancing nsplit across all Xe2 cores at 49K+.
static void fattn_dpas_f16_deep128_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int D        = 128;
    constexpr int RMAX     = 16;
    constexpr int RTMAX    = 2;
    constexpr int KG       = 8;
    constexpr int TK       = 128;
    constexpr int NB       = D / 16;           // 8
    constexpr int NSG      = FA_DPAS_NSG;      // 16
    constexpr int WG       = FA_DPAS_WG;       // 256
    constexpr int DPS      = D / NSG;          // 8
    constexpr int S_STRIDE = TK + 8;           // 136 floats
    constexpr int PS       = 2 * S_STRIDE;     // 272 f16s (17 fa_dpas_int8s)
    constexpr int RW       = D / 2;            // 64 dwords per f16 row
    constexpr int SW       = RW + 1;           // 65 dwords
    constexpr int RV       = RW / 4;           // 16 uint4s per row
    constexpr int NV       = TK * RV;          // 2048 uint4s
    constexpr int PER      = NV / WG;          // 8 uint4s per thread
    constexpr int BIAS_SLM_CAP = 2048;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ(sycl::range<1>(RTMAX * NB * 16), cgh);
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(TK * SW), cgh);
        sycl::local_accessor<float, 1>          sBias(sycl::range<1>(BIAS_SLM_CAP), cgh);

        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * WG),
                                    sycl::range<3>(1, 1, WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid   = it.get_local_id(2);
            const int split = it.get_group(2);
            const int kvh   = it.get_group(1);
            const int seq   = it.get_group(0) / p.nqc;
            const int c0    = (it.get_group(0) % p.nqc) * p.nq;
            const int G     = p.G;
            const int R     = p.nq * G;
            const int RT    = (R + 7) / 8;
            auto      sg    = it.get_sub_group();
            const int w     = tid / 16;
            const int lane  = tid % 16;
            short *   sQs   = (short *) &sQ[0];
            short *   sPs   = (short *) &sP[0];
            float *   sSf   = (float *) &sP[0];

            for (int e = tid; e < RT * 8 * NB; e += WG) {
                const int  r    = e / NB;
                const int  b    = e % NB;
                const int  c    = c0 + r / G;
                const bool real = r < R && c < p.ne01;
                const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                    (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * 16;
                const int t = r / 8;
                const int m = r % 8;
#pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const float val = real ? qr[l] * p.scale : 0.0f;
                    sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(val));
                }
            }
            for (int e = tid; e < RMAX * PS; e += WG) {
                sPs[e] = 0;
            }
            if (tid < RMAX) {
                const bool sink = p.sinks && split == 0 && tid < R;
                sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                sL[tid] = sink ? 1.0f : 0.0f;
                sA[tid] = 1.0f;
            }
            const bool use_slm_bias = (p.bias_table != nullptr) && (R * p.bias_nbins <= BIAS_SLM_CAP);
            if (use_slm_bias) {
                const int total_bias = R * p.bias_nbins;
                for (int e = tid; e < total_bias; e += WG) {
                    const int r   = e / p.bias_nbins;
                    const int bin = e % p.bias_nbins;
                    const int c   = c0 + r / G;
                    if (c < p.ne01) {
                        const int h = kvh * G + r % G;
                        const int64_t qf = (int64_t) seq * p.ne01 + c;
                        sBias[e] = p.bias_table[(qf * p.ne02 + h) * p.bias_nbins + bin];
                    } else {
                        sBias[e] = 0.0f;
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            const int          kv_lim  = p.d_kv_limit ? sycl::min(*p.d_kv_limit, p.ne11) : p.ne11;
            const int          chunk   = p.d_kv_limit ? (((((kv_lim + TK - 1) / TK) + p.nsplit - 1) / p.nsplit) * TK) : p.chunk;
            const int          k_begin = split * chunk;
            const int          k_end   = sycl::min(k_begin + chunk, kv_lim);
            const char *       Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
            const char *       Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
            const sycl::half * mrow    = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

            fa_dpas_float8 o = 0.0f;

            auto stage = [&](const char * base, int64_t nb, int t0) {
                sycl::uint4 v[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int j   = t0 + key < k_end ? t0 + key : k_begin;
                    v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                }
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int off = key * SW + 4 * q;
                    sKV[off + 0] = v[i][0];
                    sKV[off + 1] = v[i][1];
                    sKV[off + 2] = v[i][2];
                    sKV[off + 3] = v[i][3];
                }
            };

            auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                constexpr int NL = RW * 4 / 64;
                for (int e = tid; e < TK * NL; e += WG) {
                    const int j = t0 + e / NL;
                    if (j < k_end) {
                        char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                        sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                    }
                }
            };

            for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                stage(Kh, p.nb11, t0);
                it.barrier(sycl::access::fence_space::local_space);
                prefetch_rows(Vh, p.nb21, t0);

                if (w < KG * RT) {
                    const int  kg = w % KG;
                    const int  t  = w / KG;
                    const int  kk = kg * 16 + lane;
                    const int  j  = t0 + kk;
                    const bool jv = j < k_end;
                    fa_dpas_float8 s = 0.0f;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const int kbase = kk * SW + b * 8;
                        const fa_dpas_int8 bv = {
                            (int) sKV[kbase + 0], (int) sKV[kbase + 1], (int) sKV[kbase + 2], (int) sKV[kbase + 3],
                            (int) sKV[kbase + 4], (int) sKV[kbase + 5], (int) sKV[kbase + 6], (int) sKV[kbase + 7]
                        };
                        fa_dpas_f16(sQ[(t * NB + b) * 16 + lane], bv, s);
                    }
                    int     last_c      = -1;
                    float   cached_mask = 0.0f;
                    int32_t cached_bin  = 0;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int r = t * 8 + m;
                        if (r < R) {
                            const int  c  = c0 + r / G;
                            const bool ok = jv && c < p.ne01;
                            if (c != last_c) {
                                last_c = c;
                                cached_mask = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                if (ok && p.bias_table) {
                                    const int64_t qf = (int64_t) seq * p.ne01 + c;
                                    cached_bin = p.bias_indices[qf * p.bias_nkv + j];
                                }
                            }
                            float mv = cached_mask;
                            if (ok && p.bias_table) {
                                if (use_slm_bias) {
                                    mv += sBias[r * p.bias_nbins + cached_bin];
                                } else {
                                    const int64_t qf = (int64_t) seq * p.ne01 + c;
                                    mv += p.bias_table[(qf * p.ne02 + (kvh * G + r % G)) * p.bias_nbins + cached_bin];
                                }
                            }
                            sSf[r * S_STRIDE + kk] = ok ? (s[m] + mv) : -INFINITY;
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                sycl::uint4 v_stage[PER];
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int j   = t0 + key < k_end ? t0 + key : k_begin;
                    v_stage[i] = ((const sycl::uint4 *) (Vh + (int64_t) j * p.nb21))[q];
                }

                if (w < R) {
                    const int r = w;
                    float sv[KG];
                    float mt = -INFINITY;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        sv[i] = sSf[r * S_STRIDE + i * 16 + lane];
                        mt    = sycl::fmax(mt, sv[i]);
                    }
                    mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                    const float m_old = sM[r];
                    const float m_new = sycl::fmax(m_old, mt);
                    float       lt    = 0.0f;
#pragma unroll
                    for (int i = 0; i < KG; ++i) {
                        const float pv = sycl::native::exp(sv[i] - m_new);
                        sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                        lt += pv;
                    }
                    lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                    if (lane == 0) {
                        const float a = sycl::native::exp(m_old - m_new);
                        sA[r] = a;
                        sL[r] = sL[r] * a + lt;
                        sM[r] = m_new;
                    }
                }

#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    const int e   = tid + i * WG;
                    const int key = e / RV;
                    const int q   = e - key * RV;
                    const int off = key * SW + 4 * q;
                    sKV[off + 0] = v_stage[i][0];
                    sKV[off + 1] = v_stage[i][1];
                    sKV[off + 2] = v_stage[i][2];
                    sKV[off + 3] = v_stage[i][3];
                }
                it.barrier(sycl::access::fence_space::local_space);
                prefetch_rows(Kh, p.nb11, t0 + TK);

                o *= sA[lane];
#pragma unroll 1
                for (int kg = 0; kg < KG; ++kg) {
                    const int  kk = kg * 16 + lane;
                    const int  j  = t0 + kk;
                    const bool jv = j < k_end;
                    fa_dpas_short8 va;
                    if (jv) {
                        const int vbase = kk * SW + (w * DPS) / 2;
                        const uint32_t w0 = sKV[vbase + 0];
                        const uint32_t w1 = sKV[vbase + 1];
                        const uint32_t w2 = sKV[vbase + 2];
                        const uint32_t w3 = sKV[vbase + 3];
                        va = {
                            (short) (w0 & 0xFFFFu), (short) (w0 >> 16),
                            (short) (w1 & 0xFFFFu), (short) (w1 >> 16),
                            (short) (w2 & 0xFFFFu), (short) (w2 >> 16),
                            (short) (w3 & 0xFFFFu), (short) (w3 >> 16)
                        };
                    } else {
                        va = 0;
                    }
                    const fa_dpas_int8 pb = sP[(lane * PS + kg * 16) / 16];
                    fa_dpas_f16(va, pb, o);
                }
                it.barrier(sycl::access::fence_space::local_space);
            }

            const int r = lane;
            const int c = c0 + r / G;
            if (r < R && c < p.ne01) {
                const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                const float   l   = sL[r];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int d = w * DPS + m;
                    if (p.nsplit == 1) {
                        p.dst[jdu * p.dst_stride + d] = l > 0.0f ? o[m] / l : 0.0f;
                        if (p.return_lse && w == 0 && m == 0) {
                            p.dst[jdu * p.dst_stride + D]     = l > 0.0f ? (sM[r] + sycl::log(l)) : -1.0e30f;
                            p.dst[jdu * p.dst_stride + D + 1] = 0.0f;
                        }
                    } else {
                        p.parts[(jdu * p.nsplit + split) * D + d] = o[m];
                    }
                }
            }
            if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
            }
        };
        cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> }, kern);
    });
}

static void fattn_dpas_f16_deep128_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit, int wave_mult) {
    constexpr int D  = 128;
    constexpr int TK = 128;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int ne01 = Q->ne[1];
    const int ne11 = K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q     = (const char *) Q->data;
    p.K     = (const char *) K->data;
    p.V     = (const char *) V->data;
    p.mask  = mask ? (const char *) mask->data : nullptr;
    p.sinks = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    const bool has_ib = ggml_flash_attn_ext_bias_is_indexed(dst);
    p.bias_table   = has_ib ? (const float *)   dst->src[6]->data : nullptr;
    p.bias_indices = has_ib ? (const int32_t *) dst->src[7]->data : nullptr;
    p.bias_nbins   = has_ib ? (int) dst->src[6]->ne[0] : 0;
    p.bias_nkv     = has_ib ? (int) dst->src[7]->ne[0] : 0;
    p.dst   = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G     = Q->ne[2] / K->ne[2];
    p.nq    = std::max(1, std::min(ne01, 16 / p.G));
    p.nqc   = (ne01 + p.nq - 1) / p.nq;
    p.ne01  = ne01;
    p.ne02  = Q->ne[2];
    p.ne11  = ne11;
    p.ne33  = mask ? mask->ne[3] : 1;
    p.nb01  = Q->nb[1];
    p.nb02  = Q->nb[2];
    p.nb03  = Q->nb[3];
    p.nb11  = K->nb[1];
    p.nb12  = K->nb[2];
    p.nb13  = K->nb[3];
    p.nb21  = V->nb[1];
    p.nb22  = V->nb[2];
    p.nb23  = V->nb[3];
    p.nb31  = mask ? mask->nb[1] : 0;
    p.nb33  = mask ? mask->nb[3] : 0;
    p.d_kv_limit = d_kv_limit;

    const int nsm        = std::max(1, ggml_sycl_info().devices[ctx.device].nsm);
    const int xe_cores   = nsm * 2;
    const int target_wgs = std::max(1, xe_cores * wave_mult);
    const int base_wgs   = std::max(1, nkvh * ne03 * p.nqc);
    const int ntiles     = (ne11 + TK - 1) / TK;
    const int max_splits = std::min(64, std::max(1, ntiles / 2));
    int nsplit = std::max(1, std::min(target_wgs / base_wgs, max_splits));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;
    p.return_lse = ggml_flash_attn_ext_get_return_lse(dst) ? 1 : 0;
    p.dst_stride = p.return_lse ? (D + 2) : D;

    static std::atomic<bool> logged_d128{ false };
    if (!logged_d128.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[fattn-dpas-f16-deep128] active (wave_mult=%d, D=128, G=%d, ne01=%d, ne11=%d, nkvh=%d, nsm=%d, nsplit=%d, TK=128, slm_bias=%d)\n",
                      wave_mult, p.G, ne01, ne11, nkvh, nsm, nsplit, (has_ib && p.nq * p.G * p.bias_nbins <= 2048) ? 1 : 0);
    }

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nrows(dst) * D);
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    fattn_dpas_f16_deep128_kernel(p, nkvh, ne03, stream);

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    const bool ret_lse = p.return_lse != 0;
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get(), ret_lse);
                });
        });
    }
}

static void fattn_dpas_f16_wave32_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit, int wave_mode) {
    constexpr int D  = 128;
    constexpr int TK = 32;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int ne01 = Q->ne[1];
    const int ne11 = K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q     = (const char *) Q->data;
    p.K     = (const char *) K->data;
    p.V     = (const char *) V->data;
    p.mask  = mask ? (const char *) mask->data : nullptr;
    p.sinks = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    const bool has_ib = ggml_flash_attn_ext_bias_is_indexed(dst);
    p.bias_table   = has_ib ? (const float *)   dst->src[6]->data : nullptr;
    p.bias_indices = has_ib ? (const int32_t *) dst->src[7]->data : nullptr;
    p.bias_nbins   = has_ib ? (int) dst->src[6]->ne[0] : 0;
    p.bias_nkv     = has_ib ? (int) dst->src[7]->ne[0] : 0;
    p.dst   = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G     = Q->ne[2] / K->ne[2];
    p.nq    = std::max(1, std::min(ne01, 16 / p.G));
    p.nqc   = (ne01 + p.nq - 1) / p.nq;
    p.ne01  = ne01;
    p.ne02  = Q->ne[2];
    p.ne11  = ne11;
    p.ne33  = mask ? mask->ne[3] : 1;
    p.nb01  = Q->nb[1];
    p.nb02  = Q->nb[2];
    p.nb03  = Q->nb[3];
    p.nb11  = K->nb[1];
    p.nb12  = K->nb[2];
    p.nb13  = K->nb[3];
    p.nb21  = V->nb[1];
    p.nb22  = V->nb[2];
    p.nb23  = V->nb[3];
    p.nb31  = mask ? mask->nb[1] : 0;
    p.nb33  = mask ? mask->nb[3] : 0;
    p.d_kv_limit = d_kv_limit;

    // Wave-balanced split count (Basalt #730): keep every Xe-core full across deep KV without tail waves
    const int nsm        = std::max(1, ggml_sycl_info().devices[ctx.device].nsm);
    const int xe_cores   = nsm * 2;
    const int wave_mult  = (wave_mode == 2) ? 8 : (wave_mode == 3) ? 2 : 4;
    const int target_wgs = std::max(1, xe_cores * wave_mult);
    const int base_wgs   = std::max(1, nkvh * ne03 * p.nqc);
    const int ntiles     = (ne11 + TK - 1) / TK;
    const int max_splits = std::min(64, std::max(1, ntiles / 4));
    int nsplit = std::max(1, std::min(target_wgs / base_wgs, max_splits));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;
    p.return_lse = ggml_flash_attn_ext_get_return_lse(dst) ? 1 : 0;
    p.dst_stride = p.return_lse ? (D + 2) : D;

    static std::atomic<bool> logged_w32{ false };
    if (!logged_w32.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[fattn-dpas-f16-wave32] active (mode=%d, D=128, G=%d, ne01=%d, ne11=%d, nkvh=%d, nsm=%d, nsplit=%d, TK=32, slm_bias=%d)\n",
                      wave_mode, p.G, ne01, ne11, nkvh, nsm, nsplit, (has_ib && p.nq * p.G * p.bias_nbins <= 2048) ? 1 : 0);
    }

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nrows(dst) * D);
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    fattn_dpas_f16_wave32_kernel(p, nkvh, ne03, stream);

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    const bool ret_lse = p.return_lse != 0;
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get(), ret_lse);
                });
        });
    }
}

static void fattn_dpas_f16_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit = nullptr) {
    const int D = dst->src[1]->ne[0];
    if (D == 256) {
        fattn_dpas_f16_case<256, 2, 4, 2, true>(ctx, dst, d_kv_limit);
        return;
    }
    if (D == 128) {
        static const int wave32_mode = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16_WAVE32", 0);
        if (wave32_mode > 0) {
            const int G    = (int) (dst->src[0]->ne[2] / dst->src[1]->ne[2]);
            const int ne11 = (int) dst->src[1]->ne[1];
            if (G <= 16) {
                if (wave32_mode >= 8) {
                    if (ne11 >= 4096) {
                        const int wm = (wave32_mode == 8) ? 4 : (wave32_mode == 9) ? 8 : 2;
                        fattn_dpas_f16_deep128_case(ctx, dst, d_kv_limit, wm);
                        return;
                    } else if (ne11 >= 256) {
                        fattn_dpas_f16_wave32_case(ctx, dst, d_kv_limit, 1);
                        return;
                    }
                } else {
                    const int min_kv = (wave32_mode >= 4) ? 256 : 2048;
                    if (ne11 >= min_kv) {
                        fattn_dpas_f16_wave32_case(ctx, dst, d_kv_limit, wave32_mode & 3);
                        return;
                    }
                }
            }
        }
        fattn_dpas_f16_case<128, 2, 8, 2, false>(ctx, dst, d_kv_limit);
        return;
    }
    GGML_ABORT("fattn-dpas-f16: unsupported head size %d", D);
}

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit) {
    if (dst->src[1]->type == GGML_TYPE_F16) {
        fattn_dpas_f16_dispatch(ctx, dst, d_kv_limit);
    } else if (dst->src[1]->type == GGML_TYPE_Q8_0) {
        fattn_dpas_dispatch<true>(ctx, dst, d_kv_limit);
    } else {
        fattn_dpas_dispatch<false>(ctx, dst, d_kv_limit);
    }
}

#else

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int32_t * d_kv_limit) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(d_kv_limit);
    GGML_ABORT("fattn-dpas: not built for this target");
}

#endif // GGML_SYCL_FA_DPAS_BUILD
