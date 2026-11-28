#include "fattn.hpp"
#include "fattn-sparse.hpp"
#include "fattn-dpas.hpp"
#include <cstdlib>

#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;
extern int g_ggml_sycl_sparse_fa_max_rows;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// GGML_SYCL_SPARSE_FA_MAX_ROWS: 0 (unset) = single-token decode only with the atomic compaction below (unchanged).
// N > 0 = up to N query rows (MTP verify), with the ordered compaction: a cell finite in any row, in index order.
static int sparse_fa_max_rows(void) {
    return g_ggml_sycl_sparse_fa_max_rows;
}

// GGML_SYCL_SPARSE_FA_FAST=1: fused uint4 K+V gather skipping padding + dynamic d_kv_limit in fattn-dpas
static int sparse_fa_fast(void) {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_SPARSE_FA_FAST");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

static void sparse_fa_gather_kv_vec4(sycl::queue * stream,
                                     const uint8_t * __restrict__ src_k,
                                     const uint8_t * __restrict__ src_v,
                                     uint8_t * __restrict__ dst_k,
                                     uint8_t * __restrict__ dst_v,
                                     const int32_t * __restrict__ indices,
                                     const int32_t * __restrict__ count,
                                     const size_t row_size,
                                     const size_t k_nb1, const size_t k_nb2,
                                     const size_t v_nb1, const size_t v_nb2,
                                     const int64_t n_kv_g,
                                     const int64_t n_head) {
    const size_t vecs = row_size / sizeof(sycl::uint4);
    const size_t wg_v = vecs <= 64 ? vecs : 64;
    const size_t wg_s = 256 / wg_v;
    const size_t n_s_pad = (size_t) GGML_PAD(n_kv_g, (int64_t) wg_s);
    const size_t n_v_pad = (size_t) GGML_PAD((int64_t) vecs, (int64_t) wg_v);

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_head, n_s_pad, n_v_pad),
                          sycl::range<3>(1, wg_s, wg_v)),
        [=](sycl::nd_item<3> it) {
            const int64_t h    = (int64_t) it.get_global_id(0);
            const int64_t slot = (int64_t) it.get_global_id(1);
            const size_t  w    = it.get_global_id(2);
            if (slot >= n_kv_g || w >= vecs) {
                return;
            }
            if (slot >= (int64_t) *count) {
                return;
            }
            const int32_t idx = indices[slot];
            const size_t dst_off = ((size_t) (h * n_kv_g + slot)) * row_size;
            const sycl::uint4 * sk = (const sycl::uint4 *) (src_k + (size_t) idx * k_nb1 + (size_t) h * k_nb2);
            const sycl::uint4 * sv = (const sycl::uint4 *) (src_v + (size_t) idx * v_nb1 + (size_t) h * v_nb2);
            ((sycl::uint4 *) (dst_k + dst_off))[w] = sk[w];
            ((sycl::uint4 *) (dst_v + dst_off))[w] = sv[w];
        });
}

static void sparse_fa_gather_mask_active(sycl::queue * stream,
                                         const sycl::half * __restrict__ mask,
                                         sycl::half * __restrict__ mask_g,
                                         const int32_t * __restrict__ indices,
                                         const int32_t * __restrict__ count,
                                         const int64_t n_kv_g,
                                         const int64_t n_rows,
                                         const size_t mask_s1) {
    constexpr size_t WG = 256;
    const size_t n_s_pad = (size_t) GGML_PAD(n_kv_g, (int64_t) WG);
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_rows, n_s_pad), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) {
            const int64_t r    = (int64_t) it.get_global_id(0);
            const int64_t slot = (int64_t) it.get_global_id(1);
            if (slot >= n_kv_g || slot >= (int64_t) *count) {
                return;
            }
            mask_g[(size_t) r * n_kv_g + slot] = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
        });
}

// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_kv || !sycl::isfinite((float) mask[i])) {
                return;
            }

            sycl::atomic_ref<int32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*count);

            const int32_t pos = ctr.fetch_add(1);
            if (pos < (int32_t) n_kv_g) {
                indices[pos] = (int32_t) i;
            }
        });
}

static constexpr int     SPARSE_FA_SCAN_WG  = 256;
static constexpr int     SPARSE_FA_SCAN_PER = 4;                                    // cells per work-item
static constexpr int64_t SPARSE_FA_SCAN_BLK = SPARSE_FA_SCAN_WG * SPARSE_FA_SCAN_PER;

// Ordered compaction over the first n_q mask rows: keeps cell i if it is finite in any row, writes the kept cells in
// increasing index order (deterministic K/V order, so the result does not depend on atomic arrival). Two passes:
// kept cells per block of SPARSE_FA_SCAN_BLK, then each block adds the counts of the blocks before it and an in-group
// exclusive scan places its cells. *count = total kept (may exceed n_kv_g; slots beyond n_kv_g are not written).
static void sparse_fa_compact_mask_ordered(sycl::queue * stream,
                                           const sycl::half * __restrict__ mask,
                                           int32_t * __restrict__ indices,
                                           int32_t * __restrict__ count,
                                           int32_t * __restrict__ block_cnt,
                                           const int64_t n_kv,
                                           const int64_t n_kv_g,
                                           const int64_t n_q,
                                           const size_t  mask_s1) {
    const int64_t n_blk = (n_kv + SPARSE_FA_SCAN_BLK - 1) / SPARSE_FA_SCAN_BLK;
    const sycl::nd_range<1> range(sycl::range<1>((size_t) n_blk * SPARSE_FA_SCAN_WG), sycl::range<1>(SPARSE_FA_SCAN_WG));

    auto keep = [=](int64_t i) -> int {
        if (i >= n_kv) {
            return 0;
        }
        for (int64_t r = 0; r < n_q; ++r) {
            if (sycl::isfinite((float) mask[(size_t) r * mask_s1 + (size_t) i])) {
                return 1;
            }
        }
        return 0;
    };

    stream->parallel_for(range, [=](sycl::nd_item<1> item) {
        const int64_t base = (int64_t) item.get_group(0) * SPARSE_FA_SCAN_BLK + (int64_t) item.get_local_id(0) * SPARSE_FA_SCAN_PER;
        int c = 0;
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            c += keep(base + j);
        }
        c = sycl::reduce_over_group(item.get_group(), c, sycl::plus<int>());
        if (item.get_local_id(0) == 0) {
            block_cnt[item.get_group(0)] = c;
        }
    });

    stream->parallel_for(range, [=](sycl::nd_item<1> item) {
        const int64_t g   = (int64_t) item.get_group(0);
        const int64_t lid = (int64_t) item.get_local_id(0);
        int off = 0;
        for (int64_t b = lid; b < g; b += SPARSE_FA_SCAN_WG) {
            off += block_cnt[b];
        }
        off = sycl::reduce_over_group(item.get_group(), off, sycl::plus<int>());

        const int64_t base = g * SPARSE_FA_SCAN_BLK + lid * SPARSE_FA_SCAN_PER;
        int flags[SPARSE_FA_SCAN_PER];
        int c = 0;
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            flags[j] = keep(base + j);
            c += flags[j];
        }
        int pos = off + sycl::exclusive_scan_over_group(item.get_group(), c, sycl::plus<int>());
        for (int j = 0; j < SPARSE_FA_SCAN_PER; ++j) {
            if (flags[j]) {
                if (pos < (int) n_kv_g) {
                    indices[pos] = (int32_t) (base + j);
                }
                ++pos;
            }
        }
        if (g == n_blk - 1 && lid == SPARSE_FA_SCAN_WG - 1) {
            *count = pos;
        }
    });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // single-token decode, or up to GGML_SYCL_SPARSE_FA_MAX_ROWS rows (MTP verify); prefill amortises the scan already
    const int64_t n_q      = Q->ne[1];
    const int64_t row_cap  = sparse_fa_max_rows() > 0 ? sparse_fa_max_rows() : 1;
    if (n_q < 1 || n_q > row_cap || mask->ne[1] < n_q) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 || ggml_flash_attn_ext_has_indexed_bias(dst)) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    // n_kv_max bounds every row, so the union of n_q rows holds at most n_q * n_kv_max cells
    const int64_t n_kv_g = GGML_PAD(n_q * (int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    int64_t n_kv_g = 0;
    if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g)) {
        return false;
    }

    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    const int64_t n_q     = dst->src[0]->ne[1];
    const size_t  mask_s1 = mask->nb[1] / sizeof(sycl::half);

    ggml_sycl_pool_alloc<int32_t> blk_alloc;
    if (sparse_fa_max_rows() > 0) {
        blk_alloc.alloc(ctx.pool(), (size_t) ((n_kv + SPARSE_FA_SCAN_BLK - 1) / SPARSE_FA_SCAN_BLK));
        sparse_fa_compact_mask_ordered(stream, (const sycl::half *) mask->data,
                                       d_idx, d_cnt, blk_alloc.get(), n_kv, n_kv_g, n_q, mask_s1);
    } else {
        // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
        stream->single_task([=]() { *d_cnt = 0; });

        sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                               d_idx, d_cnt, n_kv, n_kv_g);
    }

    // shallow copies retargeted at the gathered buffers
    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    const bool use_fast_dpas = sparse_fa_fast() > 0 &&
                               ggml_sycl_flash_attn_ext_dpas_supported(ctx.device, &dst_g);
    const bool vec4_kv_ok = use_fast_dpas && k_row == v_row && (k_row % 16 == 0) &&
                            ((uintptr_t) K->data % 16 == 0) && ((uintptr_t) V->data % 16 == 0) &&
                            ((uintptr_t) d_K % 16 == 0) && ((uintptr_t) d_V % 16 == 0) &&
                            (K->nb[1] % 16 == 0) && (K->nb[2] % 16 == 0) &&
                            (V->nb[1] % 16 == 0) && (V->nb[2] % 16 == 0);

    if (vec4_kv_ok) {
        sparse_fa_gather_kv_vec4(stream, (const uint8_t *) K->data, (const uint8_t *) V->data,
                                 d_K, d_V, d_idx, d_cnt, k_row,
                                 K->nb[1], K->nb[2], V->nb[1], V->nb[2], n_kv_g, n_head_k);
        sparse_fa_gather_mask_active(stream, (const sycl::half *) mask->data, d_mask,
                                     d_idx, d_cnt, n_kv_g, n_rows_m, mask_s1);
    } else {
        sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                              k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);
        sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                              v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);
        sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                              d_idx, d_cnt, n_kv_g, n_rows_m, mask_s1);
    }

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[FA-SPARSE] n_q=%lld n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d fast=%d%s\n",
                (long long) n_q, (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_cnt, (int) use_fast_dpas,
                h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
    }

    if (use_fast_dpas) {
        ggml_sycl_flash_attn_ext_dpas(ctx, &dst_g, d_cnt);
    } else {
        ggml_sycl_flash_attn_ext(ctx, &dst_g);
    }

    return true;
}
