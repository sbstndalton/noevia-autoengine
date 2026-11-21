#include <limits>
#include "lightning-indexer.hpp"
#include "dequantize.hpp"

static void lightning_indexer_f32_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;

    const int64_t n_rows = n_batch * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_batch  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;

            // load K row slice into registers (row is contiguous, nbk0 == type size)
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
            const float * w_base = (const float *) (w + i_batch*nbw1 + i_stream*nbw3);

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h*nbq1);
                float dot = 0.0f;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    const int64_t i = lane*ELEMS_PER_LANE + j;
                    if (i < n_embd) {
                        dot += q_row[i] * k_local[j];
                    }
                }
                dot = sycl::reduce_over_group(item.get_sub_group(), dot, sycl::plus<float>());
                if (lane == 0) {
                    score += sycl::max(dot, 0.0f) * w_base[h];
                }
            }

            if (lane == 0) {
                const sycl::half * m_base = (const sycl::half *) (m + i_batch*nbm1 + (i_stream % nem3)*nbm3);
                // flat-index store: storing through a strided base pointer
                // hangs/misroutes writes on this stack when n_batch*n_stream > 1
                const int64_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + i_stream*(nb3/sizeof(float));
                dst[dst_idx] = score + static_cast<float>(m_base[i_kv]);
            }
        });
}

// Batch-tiled + causal-mask-skipping Lightning Indexer (GGML_SYCL_INDEXER_TILED=1).
// Each subgroup processes up to BQ=16 query batch tokens for one (i_stream, i_kv),
// reading and dequantizing K[i_kv] ONCE (16x less K VRAM traffic in prefill, 5x less in MTP d=4)
// and short-circuiting entirely when all BQ tokens in the tile are masked out (-inf).
// Bitwise identical to lightning_indexer_f32_sycl.
static void lightning_indexer_f32_tiled_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;
    constexpr int64_t BQ = 16;

    const int64_t n_btiles = (n_batch + BQ - 1) / BQ;
    const int64_t n_rows = n_btiles * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const sycl::sub_group sg = item.get_sub_group();
            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_btile  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;
            const int64_t b0       = i_btile * BQ;
            const int64_t b_cnt    = sycl::min<int64_t>(BQ, n_batch - b0);
            const int64_t dst_s1   = nb1 / sizeof(float);
            const int64_t dst_s3   = nb3 / sizeof(float);

            // Step 1: check causal mask across the BQ query tokens before touching K or Q
            float mv_lane = 0.0f;
            bool  fin_lane = false;
            if (lane < b_cnt) {
                const sycl::half * m_row = (const sycl::half *) (m + (b0 + lane)*nbm1 + (i_stream % nem3)*nbm3);
                mv_lane  = static_cast<float>(m_row[i_kv]);
                fin_lane = sycl::isfinite(mv_lane);
            }
            if (!sycl::any_of_group(sg, fin_lane)) {
                if (lane < b_cnt) {
                    const int64_t dst_idx = i_kv + (b0 + lane)*dst_s1 + i_stream*dst_s3;
                    dst[dst_idx] = mv_lane;
                }
                return;
            }

            // Step 2: load & dequantize K[i_kv] ONCE for all active tokens in this tile
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            // Step 3: score each active batch token against cached k_local[8]
            for (int64_t b = 0; b < b_cnt; ++b) {
                const float mv = sycl::select_from_group(sg, mv_lane, static_cast<uint32_t>(b));
                const int64_t i_batch = b0 + b;
                const int64_t dst_idx = i_kv + i_batch*dst_s1 + i_stream*dst_s3;
                if (!sycl::isfinite(mv)) {
                    if (lane == 0) {
                        dst[dst_idx] = mv;
                    }
                    continue;
                }

                const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
                const float * w_base = (const float *) (w + i_batch*nbw1 + i_stream*nbw3);

                float score = 0.0f;
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_row = (const float *) (q_base + h*nbq1);
                    float dot = 0.0f;
#pragma unroll
                    for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                        const int64_t i = lane*ELEMS_PER_LANE + j;
                        if (i < n_embd) {
                            dot += q_row[i] * k_local[j];
                        }
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (lane == 0) {
                        score += sycl::max(dot, 0.0f) * w_base[h];
                    }
                }
                if (lane == 0) {
                    dst[dst_idx] = score + mv;
                }
            }
        });
}


#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_IDX_DPAS_BUILD 0
#else
#define GGML_SYCL_IDX_DPAS_BUILD 1
#endif

#if GGML_SYCL_IDX_DPAS_BUILD
typedef short idx_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   idx_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float idx_dpas_float8 __attribute__((ext_vector_type(8)));

static bool idx_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

static inline void idx_dpas_s8_s8(const idx_dpas_short8 & a, const idx_dpas_int8 & b, idx_dpas_int8 & d) {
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

// Xe2 XMX DPAS s8 x s8 Lightning Indexer for Q8_0 K, n_embd=128, n_head=4 (GGML_SYCL_INDEXER_DPAS=1).
// Each 128-thread workgroup (8 sub-groups x 16 lanes) owns 128 contiguous KV rows:
//   Phase 1: cooperatively stages 128 x 136B K rows via coalesced dword loads into SLM, unpacks 4 Q8_0 blocks/lane into GRFs.
//   Phase 2: loops over query batch tiles of BQ=16 tokens (skipping fully -inf masked tiles with coalesced stores),
//            quantizes Q[16, 4, 128] once into SLM, runs 4 dpas.s8.s8.8.8 per 2 tokens, and stores coalesced scores.
// Reads each K row from DRAM ONCE per ubatch when n_kv >= 8192 (32x less K traffic than BQ=16 tiled, 512x less than ref),
// and also accelerates n_batch=1..5 decode/MTP passes via coalesced K loads + SLM Q reuse + coalesced stores.
static void lightning_indexer_q8_0_dpas_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_batch, int64_t n_stream, int64_t n_kv, int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        queue_ptr stream) {

    constexpr int NSG = 8;
    constexpr int WG  = NSG * 16;  // 128 threads
    constexpr int TK  = WG;        // 128 KV rows per workgroup
    constexpr int NB  = 4;         // 128 / 32 Q8_0 blocks per K row
    constexpr int RW  = 34;        // 4 * 34 bytes / 4 = 34 dwords per K row
    constexpr int SW  = 35;        // odd SLM stride avoids 2-way bank conflicts
    constexpr int BQ  = 16;        // query tokens per inner tile (16 * 4 = 64 rows = 8 DPAS tiles)

    const int64_t n_ktiles  = (n_kv + TK - 1) / TK;
    const int64_t b_chunk   = (n_ktiles < 64 && n_batch >= 64) ? 64 : n_batch;
    const int64_t n_bchunks = (n_batch + b_chunk - 1) / b_chunk;
    const int64_t n_wgs     = n_ktiles * n_bchunks * n_stream;

    const int64_t dst_s1 = nb1 / (int64_t) sizeof(float);
    const int64_t dst_s3 = nb3 / (int64_t) sizeof(float);

    stream->submit([&](sycl::handler & cgh) {
        // Shared SLM union: Phase 1 sK[128 * 35] = 4480 u32 (17920 B);
        // Phase 2 sQ8[0..2047] (8192 B) + sDQ[2048..2303] (1024 B) + sW[2304..2367] (256 B) + sFlag[2368..2375] (32 B).
        sycl::local_accessor<idx_dpas_float8, 1> sMem(sycl::range<1>((TK * SW * sizeof(uint32_t) + sizeof(idx_dpas_float8) - 1) / sizeof(idx_dpas_float8)), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) (n_wgs * WG)), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int     tid      = (int) it.get_local_id(0);
                const int     sg_id    = tid >> 4;
                const int     lane     = tid & 15;
                const int64_t wg_id    = (int64_t) it.get_group(0);
                const int64_t i_ktile  = wg_id % n_ktiles;
                const int64_t tmp      = wg_id / n_ktiles;
                const int64_t i_bchunk = tmp % n_bchunks;
                const int64_t i_stream = tmp / n_bchunks;

                const int64_t kv0     = i_ktile * TK;
                const int64_t j       = kv0 + tid;
                const int64_t b_start = i_bchunk * b_chunk;
                const int64_t b_end   = sycl::min<int64_t>(n_batch, b_start + b_chunk);

                const sycl::sub_group sg = it.get_sub_group();
                uint32_t * sK = (uint32_t *) &sMem[0];

                // Phase 1: coalesced dword stage of 128 KV rows into SLM, then unpack 4 Q8_0 blocks/lane into GRFs
                const char * k_stream = k + i_stream * nbk3;
                for (int e = tid; e < TK * RW; e += WG) {
                    const int kr = e / RW;
                    const int kw = e - kr * RW;
                    const int64_t j_load = (kv0 + kr < n_kv) ? (kv0 + kr) : (n_kv - 1);
                    sK[kr * SW + kw] = ((const uint32_t *) (k_stream + j_load * nbk2))[kw];
                }
                it.barrier(sycl::access::fence_space::local_space);

                idx_dpas_int8 kb[NB];
                float         dk[NB];
#pragma unroll
                for (int blk = 0; blk < NB; ++blk) {
                    const int        wd  = (34 * blk) / 4; // 0, 8, 17, 25
                    const uint32_t * wv  = &sK[tid * SW + wd];
                    uint32_t         sc;
                    uint32_t         qv[8];
                    if ((blk & 1) == 0) {
                        sc = wv[0] & 0xFFFFu;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            qv[i] = (wv[i] >> 16) | (wv[i + 1] << 16);
                        }
                    } else {
                        sc = wv[0] >> 16;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            qv[i] = wv[i + 1];
                        }
                    }
                    dk[blk] = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
                    kb[blk] = { (int) qv[0], (int) qv[1], (int) qv[2], (int) qv[3],
                                (int) qv[4], (int) qv[5], (int) qv[6], (int) qv[7] };
                }
                it.barrier(sycl::access::fence_space::local_space);

                // Phase 2: reuse SLM for Q8 / DQ / W / Flag across query tiles of BQ=16 tokens
                idx_dpas_short8 * sQ8   = (idx_dpas_short8 *) sK;
                short *           sQs   = (short *) sK;
                idx_dpas_float8 * sDQ   = (idx_dpas_float8 *) (sK + 2048);
                float *           sDQf  = (float *) (sK + 2048);
                float *           sW    = (float *) (sK + 2304);
                int *             sFlag = (int *) (sK + 2368);

                const char * m_stream = m + (i_stream % nem3) * nbm3;
                const char * q_stream = q + i_stream * nbq3;
                const char * w_stream = w + i_stream * nbw3;

                for (int64_t b0 = b_start; b0 < b_end; b0 += BQ) {
                    const int b_cnt = (int) sycl::min<int64_t>(BQ, b_end - b0);
                    float mv[BQ];
                    bool  any_fin_lane = false;
                    for (int b = 0; b < b_cnt; ++b) {
                        if (j < n_kv) {
                            const sycl::half * m_row = (const sycl::half *) (m_stream + (b0 + b) * nbm1);
                            mv[b] = static_cast<float>(m_row[j]);
                            any_fin_lane = any_fin_lane || sycl::isfinite(mv[b]);
                        } else {
                            mv[b] = -std::numeric_limits<float>::infinity();
                        }
                    }
                    const int sg_fin = sycl::any_of_group(sg, any_fin_lane) ? 1 : 0;
                    if (lane == 0) {
                        sFlag[sg_id] = sg_fin;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    const int any_fin = sFlag[0] | sFlag[1] | sFlag[2] | sFlag[3] |
                                        sFlag[4] | sFlag[5] | sFlag[6] | sFlag[7];
                    if (!any_fin) {
                        if (j < n_kv) {
                            for (int b = 0; b < b_cnt; ++b) {
                                dst[j + (b0 + b) * dst_s1 + i_stream * dst_s3] = mv[b];
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        continue;
                    }

                    const int RT = (b_cnt + 1) / 2; // 1..8 DPAS tiles (each tile = 2 tokens x 4 heads = 8 rows)
                    for (int e = tid; e < RT * 8 * NB; e += WG) {
                        const int  r    = e / NB;
                        const int  blk  = e - r * NB;
                        const int  bt   = r >> 2;
                        const int  h    = r & 3;
                        const bool real = bt < b_cnt;
                        const float * qr = (const float *) (q_stream + (b0 + (real ? bt : 0)) * nbq2 + h * nbq1) + blk * 32;
                        float x[32];
                        float amax = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            x[i] = real ? qr[i] : 0.0f;
                            amax = sycl::fmax(amax, sycl::fabs(x[i]));
                        }
                        const float dq = amax / 127.0f;
                        const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
                        const int   t  = r >> 3;
                        const int   m0 = r & 7;
                        sDQf[(t * NB + blk) * 8 + m0] = dq;
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            const int lo = (int) sycl::rint(x[2 * l] * iq);
                            const int hi = (int) sycl::rint(x[2 * l + 1] * iq);
                            sQs[((t * NB + blk) * 16 + l) * 8 + m0] = (short) ((lo & 0xFF) | ((hi & 0xFF) << 8));
                        }
                    }
                    if (tid < b_cnt * 4) {
                        const int bt = tid >> 2;
                        const int h  = tid & 3;
                        sW[tid] = ((const float *) (w_stream + (b0 + bt) * nbw1))[h];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int tt = 0; tt < RT; ++tt) {
                        idx_dpas_float8 s = 0.0f;
#pragma unroll
                        for (int blk = 0; blk < NB; ++blk) {
                            idx_dpas_int8 ia;
                            idx_dpas_s8_s8(sQ8[(tt * NB + blk) * 16 + lane], kb[blk], ia);
                            s += __builtin_convertvector(ia, idx_dpas_float8) * (sDQ[tt * NB + blk] * dk[blk]);
                        }
                        if (j < n_kv) {
                            const int b_even = 2 * tt;
                            const int64_t idx0 = j + (b0 + b_even) * dst_s1 + i_stream * dst_s3;
                            if (!sycl::isfinite(mv[b_even])) {
                                dst[idx0] = mv[b_even];
                            } else {
                                const float sc0 =
                                    sycl::fmax(s[0], 0.0f) * sW[b_even * 4 + 0] +
                                    sycl::fmax(s[1], 0.0f) * sW[b_even * 4 + 1] +
                                    sycl::fmax(s[2], 0.0f) * sW[b_even * 4 + 2] +
                                    sycl::fmax(s[3], 0.0f) * sW[b_even * 4 + 3];
                                dst[idx0] = sc0 + mv[b_even];
                            }
                            const int b_odd = 2 * tt + 1;
                            if (b_odd < b_cnt) {
                                const int64_t idx1 = j + (b0 + b_odd) * dst_s1 + i_stream * dst_s3;
                                if (!sycl::isfinite(mv[b_odd])) {
                                    dst[idx1] = mv[b_odd];
                                } else {
                                    const float sc1 =
                                        sycl::fmax(s[4], 0.0f) * sW[b_odd * 4 + 0] +
                                        sycl::fmax(s[5], 0.0f) * sW[b_odd * 4 + 1] +
                                        sycl::fmax(s[6], 0.0f) * sW[b_odd * 4 + 2] +
                                        sycl::fmax(s[7], 0.0f) * sW[b_odd * 4 + 3];
                                    dst[idx1] = sc1 + mv[b_odd];
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}
#endif // GGML_SYCL_IDX_DPAS_BUILD

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb);
    GGML_TENSOR_LOCALS(size_t,  nbw, w, nb);
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    // input rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = nek2;

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

#if GGML_SYCL_IDX_DPAS_BUILD
    if (g_ggml_sycl_indexer_dpas > 0 &&
        k->type == GGML_TYPE_Q8_0 && n_embd == 128 && n_head == 4 && n_kv > 0 && n_batch > 0 &&
        idx_dpas_support_arch(ggml_sycl_info().devices[ctx.device].hw_info.arch) &&
        nbk2 % 4 == 0 && nbk3 % 4 == 0 && ((uintptr_t) k->data % 4) == 0) {
        static bool logged_dpas = false;
        if (!logged_dpas) {
            logged_dpas = true;
            GGML_LOG_INFO("[sycl-indexer-dpas] Xe2 DPAS s8xs8 Q8_0 lightning_indexer active (n_embd=%lld, n_head=%lld, n_batch=%lld, n_kv=%lld)\n",
                          (long long) n_embd, (long long) n_head, (long long) n_batch, (long long) n_kv);
        }
        lightning_indexer_q8_0_dpas_sycl(
                (const char *) q->data, (const char *) k->data,
                (const char *) w->data, (const char *) m->data, (float *) dst->data,
                n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                nbm1, nbm3,
                nb1, nb3,
                ctx.stream());
        return;
    }
#endif
    if (g_ggml_sycl_indexer_tiled > 0 && n_batch >= 2) {
        lightning_indexer_f32_tiled_sycl(
                (const char *) q->data, (const char *) k->data,
                (const char *) w->data, (const char *) m->data, (float *) dst->data,
                n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                nbm1, nbm3,
                nb1, nb3,
                k->type,
                ctx.stream());
        return;
    }
    lightning_indexer_f32_sycl(
            (const char *) q->data, (const char *) k->data,
            (const char *) w->data, (const char *) m->data, (float *) dst->data,
            n_embd, n_head, n_batch, n_stream, n_kv, nem3,
            nbq1, nbq2, nbq3,
            nbk2, nbk3,
            nbw1, nbw3,
            nbm1, nbm3,
            nb1, nb3,
            k->type,
            ctx.stream());
}
