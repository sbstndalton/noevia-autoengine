// SYCL port of ggml-cuda/top-k-mask.cu (MIT)

#include "top-k-mask.hpp"

#define SYCL_TOP_K_MASK_BLOCK_SIZE 512

// one work-group per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec, const sycl::nd_item<1> & item) {
    const int64_t ir = item.get_group(0);
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const int64_t tid = item.get_local_id(0);
    const int64_t nth = item.get_local_range(0);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    const T ninf = T(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(sycl::int4)/sizeof(T);
        sycl::vec<T, nv> fill(ninf);
        const sycl::int4 fill4 = fill.template as<sycl::int4>();
        for (int64_t i = tid; i < n_kv/nv; i += nth) {
            ((sycl::int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = tid; i < n_kv; i += nth) {
            dst_row[i] = ninf;
        }
    }

    sycl::group_barrier(item.get_group());

    // one work-item per pick or extra cell; cells kept twice get the same value
    for (int64_t i = tid; i < n_top + n_extra; i += nth) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(sycl::int4) == 0 &&
        dst->nb[1] % sizeof(sycl::int4) == 0 && dst->nb[2] % sizeof(sycl::int4) == 0 && dst->nb[3] % sizeof(sycl::int4) == 0 &&
        (uintptr_t) dst->data % sizeof(sycl::int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const T       * mask_d   = (const T *) mask->data;
    const int32_t * top_k_d  = (const int32_t *) top_k->data;
    const float   * score_d  = score  ? (const float   *) score->data  : nullptr;
    const int32_t * blocks_d = blocks ? (const int32_t *) blocks->data : nullptr;
    const int32_t * extra_d  = extra  ? (const int32_t *) extra->data  : nullptr;
    T             * dst_d    = (T *) dst->data;

    const int64_t ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t m1 = mask->ne[1], m2 = mask->ne[2], m3 = mask->ne[3];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const int64_t sm1 = mask->nb[1]/sizeof(T), sm2 = mask->nb[2]/sizeof(T), sm3 = mask->nb[3]/sizeof(T);
    const int64_t sd1 = dst->nb[1]/sizeof(T),  sd2 = dst->nb[2]/sizeof(T),  sd3 = dst->nb[3]/sizeof(T);
    const int64_t sk0 = top_k->nb[0]/si, sk1 = top_k->nb[1]/si, sk2 = top_k->nb[2]/si, sk3 = top_k->nb[3]/si;
    const int64_t ss0 = score ? score->nb[0]/sf : 0, ss1 = score ? score->nb[1]/sf : 0;
    const int64_t ss2 = score ? score->nb[2]/sf : 0, ss3 = score ? score->nb[3]/sf : 0;
    const int64_t sb0 = blocks ? blocks->nb[0]/si : 0, sb1 = blocks ? blocks->nb[1]/si : 0;
    const int64_t se0 = extra ? extra->nb[0]/si : 0, se1 = extra ? extra->nb[1]/si : 0;
    const int64_t se2 = extra ? extra->nb[2]/si : 0, se3 = extra ? extra->nb[3]/si : 0;

    const int64_t nrows = ggml_nrows(dst);

    dpct::queue_ptr stream = ctx.stream();
    stream->parallel_for(
        sycl::nd_range<1>(nrows*SYCL_TOP_K_MASK_BLOCK_SIZE, SYCL_TOP_K_MASK_BLOCK_SIZE),
        [=](sycl::nd_item<1> item) {
            top_k_mask_kernel<T>(mask_d, top_k_d, score_d, blocks_d, extra_d, dst_d,
                n_kv, ne1, ne2, m1, m2, m3, n_top, n_pick, n_blk, n_extra,
                sm1, sm2, sm3, sd1, sd2, sd3, sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3,
                sb0, sb1, se0, se1, se2, se3, vec, item);
        });
}

bool ggml_sycl_top_k_mask_supported(const ggml_tensor * op) {
    return g_ggml_sycl_top_k_mask && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
