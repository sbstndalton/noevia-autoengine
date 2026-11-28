#include "mmvq.hpp"

#include "ggml.h"
#include "common.hpp"
#include "element_wise.hpp"
#include "quants.hpp"
#include "vecdotq.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#ifdef GGML_SYCL_MMVQ_HAS_XMX
#    include "esimd.hpp"
#endif // GGML_SYCL_MMVQ_HAS_XMX

// vec_dot_q_sycl_t adapters for the IQ vec_dots that take their codebook tables as extra
// arguments: bind the constant tables here (as vec_dot_iq2_s_q8_1 / vec_dot_iq1_m_q8_1 already do
// internally) so they can be used as template arguments of mul_mat_vec_q_moe.
static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq2_xxs_q8_1(vbq, bq8_1, iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
}

static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, iq2xs_grid);
}

static __dpct_inline__ float vec_dot_iq3_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq3_xxs_q8_1(vbq, bq8_1, iqs, iq3xxs_grid);
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

static __dpct_inline__ float vec_dot_iq1_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq1_s_q8_1(vbq, bq8_1, iqs, iq1s_grid_gpu);
}

// Minimum weight-row count at which the Q4_K multi-column MMVQ kernel handles two output rows per
// subgroup (rows_per_sg == 2) instead of one, when ncols_dst == 2.
//
// Pairing rows lets a subgroup load each activation block once and apply it to two rows, at the cost
// of halving the number of subgroups in the launch. With only two destination columns there is too
// little work per row to hide that loss of parallelism, so pairing only pays off once there are
// enough rows to keep the device occupied. This is a measured performance crossover, not a
// correctness or hardware limit - both variants compute the same result for any nrows.
//
// Derived on Intel Arc Pro B70 with `test-backend-ops perf -o MUL_MAT` (Q4_K, ncols_dst == 2),
// sweeping nrows over 5120..6912 at ncols 17408 and 19968: one row per subgroup was up to 9% faster
// below the crossover, two rows per subgroup 8-15% faster above it, and the crossover fell inside
// (6144, 6272] for both ncols with no measurable ncols dependence. A later 32-row granularity sweep
// narrowed it to (6144, 6176], so 6272 is a conservative gate rather than the exact crossover.
// ncols_dst >= 3 amortizes the activation loads over more columns and is faster with two rows at
// every row count, so it does not consult this threshold.
static constexpr int Q4_K_MMVQ_ROW_PAIR_MIN_NROWS = 6272;

template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_reorder(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                  const int ncols, const int nrows, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row          = workgroup_id * sg_range + sg_id;

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const auto         bx_offset      = block_type::get_block_offset(ibx, nblocks);
        const auto         d_offset       = block_type::get_d_offset(nrows, ncols, ibx);
        // Y block index that aligns with ibx
        const int iby = i * block_type::block_to_q8_1_ratio();
        const int8_t* q8_1_quant_ptr = (const int8_t*)vy + iby * QK8_1;
        const sycl::half2* q8_1_ds_ptr = (const sycl::half2*)((const char*)vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            // x block quant index when casting the quants to int
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
        }
    }

    auto sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum, std::plus<>());

    if (sg.leader()) {
        dst[row] = sum;
    }
}

// With has_fusion, `vgate` is a second weight matrix sharing vx's shape, stride and reorder
// layout: one pass computes both row dot products and the epilogue writes glu(gate, up).
template <typename reorder_vec_dot_q_sycl, int ncols_dst, bool has_fusion = false, int rows_per_sg = 1,
          bool shared_weights = reorder_vec_dot_shared_weights<reorder_vec_dot_q_sycl::gtype>::value>
static void mul_mat_vec_q_reorder_ncols(const void * __restrict__ vx, const void * __restrict__ vgate,
                                        const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                        const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                        const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row0         = (workgroup_id * sg_range + sg_id) * rows_per_sg;

    // row is sub-group uniform, so this retires whole sub-groups and the collectives below
    // stay convergent
    if (row0 >= nrows) {
        return;
    }

    static_assert(rows_per_sg == 1 ||
                  reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value);

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum[ncols_dst][rows_per_sg] = {};
    // sized 1 rather than 0 when unused: zero-length arrays are not standard C++, and the
    // array is dead and eliminated in that case
    [[maybe_unused]] float partial_gate[has_fusion ? ncols_dst : 1][has_fusion ? rows_per_sg : 1] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int  iby       = i * block_type::block_to_q8_1_ratio();

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            if constexpr (rows_per_sg > 1) {
                typename reorder_vec_dot_q_sycl::weights wx[rows_per_sg];
                [[maybe_unused]] typename reorder_vec_dot_q_sycl::weights wg[rows_per_sg];
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = sycl::min(row0 + r, nrows - 1);
                    const int ibx = row * blocks_per_row + i;
                    const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                    const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                    wx[r] = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                    if constexpr (has_fusion) {
                        wg[r] = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));
                    const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);
#pragma unroll
                    for (int r = 0; r < rows_per_sg; ++r) {
                        partial_sum[j][r] += reorder_vec_dot_q_sycl::apply(wx[r], a);
                        if constexpr (has_fusion) {
                            partial_gate[j][r] += reorder_vec_dot_q_sycl::apply(wg[r], a);
                        }
                    }
                }
            } else if constexpr (shared_weights) {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                const auto wx = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                if constexpr (has_fusion) {
                    const auto wg = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        // up and gate share the activation, so load it once and apply it twice
                        const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::apply(wx, a);
                        partial_gate[j][0] += reorder_vec_dot_q_sycl::apply(wg, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::dot(wx, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            } else {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                    partial_sum[j][0] +=
                        reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                    if constexpr (has_fusion) {
                        partial_gate[j][0] +=
                            reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            float sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum[j][r], std::plus<>());

            if constexpr (has_fusion) {
                const float gate = sycl::reduce_over_group(nd_item.get_sub_group(), partial_gate[j][r], std::plus<>());

                // uniform across the launch; the launcher only instantiates SWIGLU and GEGLU
                sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
            }

            if (sg.leader() && row0 + r < nrows) {
                dst[j * stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                          const int ncols, const int nrows, const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;  // Ensuring blocks_per_warp > 0

    assert(blocks_per_warp > 0);

    // partial sum for each thread
    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const int iby = i * (qk / QK8_1);          // y block index that aligns with ibx

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) %
                                          (qi / vdr));  // x block quant index when casting the quants to int

            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_sycl_t vec_dot_q_sycl, int ncols_dst>
static void mul_mat_vec_q_ncols(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int stride_col_y,
        const int stride_col_dst,
        const sycl::nd_item<3> & item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1)
                  + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    // partial sums: one per output column
    float tmp[ncols_dst] = {0.0f};

    const block_q_t  * x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr);
         i < blocks_per_row;
         i += blocks_per_warp) {

        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        // read weight block once, dot against all columns
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmp[j] += vec_dot_q_sycl(&x[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }

    // reduce within subgroup
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmp[j] += dpct::permute_sub_group_by_xor(
                item_ct1.get_sub_group(), tmp[j], mask);
        }
    }

    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[j * stride_col_dst + row] = tmp[j];
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl, int assert_qk>
static void launch_mul_mat_vec_q(const void * vx, const void * vy, float * dst,
                                 const int ncols, const int nrows, const int ncols_dst,
                                 const int stride_col_y, const int stride_col_dst,
                                 dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % assert_qk == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    const auto launch = [&](auto ncols_tag) {
        constexpr int N = decltype(ncols_tag)::value;
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 if constexpr (N == 1) {
                                     mul_mat_vec_q<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                                         vx, vy, dst, ncols, nrows, item_ct1);
                                 } else {
                                     mul_mat_vec_q_ncols<qk, qi, block_q_t, vdr, vec_dot_q_sycl, N>(
                                         vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                                 }
                             });
        });
    };

    switch (ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported ncols_dst=%d", ncols_dst);
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);

// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xxs_q8_1(&x[ibx], &y[iby], iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xs_q8_1(&x[ibx], &y[iby], iqs, iq2xs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_s_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, iq3xxs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_adapter(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_s_q8_1(&x[ibx], &y[iby], iqs, iq3s_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_s_q8_1(&x[ibx], &y[iby], iqs, iq1s_grid_gpu);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_m_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_m_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_nl_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_nl_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}


template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_xs_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_0 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for MXFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for NVFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q8_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (g_ggml_sycl_mmvq_wide) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q_reorder<reorder_vec_dot_q8_0_wide>(vx, vy, dst, ncols, nrows, nd_item);
                             });
        });
        return;
    }

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q8_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q8_0 reorder multi-col MMVQ", ncols_dst);
    }
}

// MXFP4 reorder GEMV. Only MoE expert slices are reordered (opt_for_reorder_id); these dense entry
// points serve per-expert ggml_sycl_mul_mat calls from multi-token MUL_MAT_ID after that reorder.
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(vx, vy, dst, ncols, nrows,
                                                                                            nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_mxfp4_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for MXFP4 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q8_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q8_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q1_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


// GGML_SYCL_Q2_0_FAST bitmask (default 0):
//   bit 0 (1): Dedicated SIMD16 2-row dense Q2_0 MMVQ kernel with full SLM block_q8_1 cache
//              (<=576 blocks = 20.7 KB covering ncols up to 18432), prefetched coalesced 32-bit
//              weight loads (4 blocks = 72B = 18 uint32_t) + subgroup shuffle, zero-carry SWAR
//              2-bit unpack, and tiled-SLM unpack-once multi-column (ncols_dst=1..8).
static int ggml_sycl_q2_0_fast_mask() {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_Q2_0_FAST");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

static __dpct_inline__ int ggml_sycl_unpack_q2_u8(const uint32_t q) {
    // Spread 4 x 2-bit unsigned values [d1d0 c1c0 b1b0 a1a0] into 4 byte lanes [0..3] (zero-carry SWAR).
    const uint32_t t = (q | (q << 12)) & 0x000F000Fu;
    return (int) ((t | (t << 6)) & 0x03030303u);
}

static __dpct_inline__ void ggml_sycl_load_q2_0_4blk(
        const uint32_t * __restrict__ p32,
        const sycl::sub_group & sg,
        const int lane,
        const int blk,
        const uint32_t idx_a,
        const uint32_t idx_b,
        const uint32_t idx_d,
        uint32_t & v_out,
        float & d_out) {
    const uint32_t w_lo = p32[lane];
    const uint32_t w_hi = (lane >= 14) ? p32[lane + 2] : 0u;
    const uint32_t wa_s = sycl::select_from_group(sg, w_lo, idx_a);
    const uint32_t wb   = sycl::select_from_group(sg, w_lo, idx_b);
    const uint32_t wd   = sycl::select_from_group(sg, w_lo, idx_d);
    const uint32_t wa   = (lane >= 14) ? w_hi : wa_s;
    v_out = (blk & 1) ? wa : ((wa >> 16) | (wb << 16));
    const uint16_t dh = (uint16_t) ((blk & 1) ? (wd >> 16) : (wd & 0xFFFFu));
    d_out = (float) sycl::bit_cast<sycl::half>(dh);
}

template <int N>
static void launch_mul_mat_vec_q2_0_fast_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    static_assert(sizeof(block_q2_0) == 18, "block_q2_0 must be 18 bytes");
    static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

    constexpr int SG = 16;
    static const int s_mmv_y = std::max(2, std::min(16, ggml_sycl_get_env("GGML_SYCL_Q2_0_Y", 8)));
    const int MMV_Y = s_mmv_y;
    const int rows_per_wg = MMV_Y * 2;
    const int block_num_y = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int blocks_per_row = ncols / QK2_0;
    const int n_q8 = ncols / QK8_1;
    const sycl::range<3> block_nums(1, 1, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);

    static bool logged_q2_0 = false;
    if (!logged_q2_0) {
        logged_q2_0 = true;
        GGML_LOG_INFO("[sycl-q2_0-fast] active (mask=%d, MMV_Y=%d, ncols=%d, nrows=%d, ncols_dst=%d)\n",
                      ggml_sycl_q2_0_fast_mask(), MMV_Y, ncols, nrows, N);
    }

    if constexpr (N == 1) {
        if (n_q8 <= 576) {
            // Single-token full-SLM path (<= 20.7 KB SLM, covers ncols up to 18432 including 5120/6144/17408).
            stream->submit([&](sycl::handler & cgh) {
                sycl::local_accessor<uint32_t, 1> sY_u32(sycl::range<1>((size_t) n_q8 * 9u), cgh);
                cgh.parallel_for(
                    sycl::nd_range<3>(block_nums * block_dims, block_dims),
                    [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
                        const int lane       = (int) item.get_local_id(2);
                        const int sg_id      = (int) item.get_local_id(1);
                        const int tid        = sg_id * SG + lane;
                        const int wg_threads = MMV_Y * SG;

                        const uint32_t * y_u32 = (const uint32_t *) vy;
                        uint32_t * sy_ptr      = sY_u32.get_multi_ptr<sycl::access::decorated::no>().get();
                        const int total_u32    = n_q8 * 9;
                        for (int k = tid; k < total_u32; k += wg_threads) {
                            sy_ptr[k] = y_u32[k];
                        }
                        item.barrier(sycl::access::fence_space::local_space);

                        const int row0 = ((int) item.get_group(2) * MMV_Y + sg_id) * 2;
                        if (row0 >= nrows) {
                            return;
                        }
                        const bool has_row1 = (row0 + 1) < nrows;
                        const block_q8_1 * sY = (const block_q8_1 *) sy_ptr;
                        const block_q2_0 * x  = (const block_q2_0 *) vx;
                        const block_q2_0 * r0 = x + (size_t) row0 * blocks_per_row;
                        const block_q2_0 * r1 = r0 + blocks_per_row;

                        const int blk      = lane >> 2; // 0..3
                        const int sub      = lane & 3;  // 0..3
                        const int half_idx = sub >> 1;  // 0 or 1
                        const int i8       = (sub & 1) << 2;
                        const uint32_t idx_a = (lane >= 14) ? 0u : (uint32_t) ((blk >> 1) * 9 + (blk & 1) * 5 + sub);
                        const uint32_t idx_b = (uint32_t) ((blk >> 1) * 9 + sub + 1);
                        const uint32_t idx_d = (uint32_t) ((blk >> 1) * 9 + (blk & 1) * 4);
                        auto sg = item.get_sub_group();

                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        const int ib_main = blocks_per_row & ~3;
                        const uint32_t * p0 = (const uint32_t *) r0;
                        const uint32_t * p1 = (const uint32_t *) r1;

                        for (int ib = 0; ib < ib_main; ib += 4, p0 += 18, p1 += 18) {
                            const block_q8_1 & yblk = sY[2 * (ib + blk) + half_idx];
                            const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                            const int32_t u0 = q8[0];
                            const int32_t u1 = q8[1];
                            const int32_t u2 = q8[2];
                            const int32_t u3 = q8[3];
                            const sycl::float2 ds8f = yblk.ds.convert<float, sycl::rounding_mode::automatic>();
                            const float half_y = 0.5f * ds8f.y();

                            // Issue both rows global loads before unpack/dp4a to hide memory latency
                            const uint32_t w0_lo = p0[lane];
                            const uint32_t w0_hi = (lane >= 14) ? p0[lane + 2] : 0u;
                            uint32_t w1_lo = 0u;
                            uint32_t w1_hi = 0u;
                            if (has_row1) {
                                w1_lo = p1[lane];
                                w1_hi = (lane >= 14) ? p1[lane + 2] : 0u;
                            }

                            {
                                const uint32_t wa_s = sycl::select_from_group(sg, w0_lo, idx_a);
                                const uint32_t wb   = sycl::select_from_group(sg, w0_lo, idx_b);
                                const uint32_t wd   = sycl::select_from_group(sg, w0_lo, idx_d);
                                const uint32_t wa   = (lane >= 14) ? w0_hi : wa_s;
                                const uint32_t v0   = (blk & 1) ? wa : ((wa >> 16) | (wb << 16));
                                const uint16_t dh0  = (uint16_t) ((blk & 1) ? (wd >> 16) : (wd & 0xFFFFu));
                                const float    d0   = (float) sycl::bit_cast<sycl::half>(dh0);
                                int sumi = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v0 & 0xFFu), u0, 0);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v0 >> 8) & 0xFFu), u1, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v0 >> 16) & 0xFFu), u2, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v0 >> 24), u3, sumi);
                                acc0 += d0 * (sumi * ds8f.x() - half_y);
                            }
                            if (has_row1) {
                                const uint32_t wa_s = sycl::select_from_group(sg, w1_lo, idx_a);
                                const uint32_t wb   = sycl::select_from_group(sg, w1_lo, idx_b);
                                const uint32_t wd   = sycl::select_from_group(sg, w1_lo, idx_d);
                                const uint32_t wa   = (lane >= 14) ? w1_hi : wa_s;
                                const uint32_t v1   = (blk & 1) ? wa : ((wa >> 16) | (wb << 16));
                                const uint16_t dh1  = (uint16_t) ((blk & 1) ? (wd >> 16) : (wd & 0xFFFFu));
                                const float    d1   = (float) sycl::bit_cast<sycl::half>(dh1);
                                int sumi = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v1 & 0xFFu), u0, 0);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v1 >> 8) & 0xFFu), u1, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v1 >> 16) & 0xFFu), u2, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v1 >> 24), u3, sumi);
                                acc1 += d1 * (sumi * ds8f.x() - half_y);
                            }
                        }

                        if (ib_main < blocks_per_row && (ib_main + blk) < blocks_per_row) {
                            const int ib = ib_main + blk;
                            const block_q8_1 & yblk = sY[2 * ib + half_idx];
                            const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                            const int32_t u0 = q8[0];
                            const int32_t u1 = q8[1];
                            const int32_t u2 = q8[2];
                            const int32_t u3 = q8[3];
                            const sycl::float2 ds8f = yblk.ds.convert<float, sycl::rounding_mode::automatic>();
                            const float half_y = 0.5f * ds8f.y();
                            {
                                const block_q2_0 * b0 = &r0[ib];
                                const uint16_t * qs16 = (const uint16_t *) b0->qs + 2 * sub;
                                const uint32_t v0 = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
                                int sumi = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v0 & 0xFFu), u0, 0);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v0 >> 8) & 0xFFu), u1, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v0 >> 16) & 0xFFu), u2, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v0 >> 24), u3, sumi);
                                acc0 += (float) b0->d * (sumi * ds8f.x() - half_y);
                            }
                            if (has_row1) {
                                const block_q2_0 * b1 = &r1[ib];
                                const uint16_t * qs16 = (const uint16_t *) b1->qs + 2 * sub;
                                const uint32_t v1 = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
                                int sumi = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v1 & 0xFFu), u0, 0);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v1 >> 8) & 0xFFu), u1, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v1 >> 16) & 0xFFu), u2, sumi);
                                sumi     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v1 >> 24), u3, sumi);
                                acc1 += (float) b1->d * (sumi * ds8f.x() - half_y);
                            }
                        }

                        const float sum0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                        const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) : 0.0f;
                        if (lane == 0) {
                            dst[row0] = sum0;
                            if (has_row1) {
                                dst[row0 + 1] = sum1;
                            }
                        }
                    });
            });
            return;
        }
    }

    // Tiled-SLM unpack-once path: handles multi-column N=2..8 (MTP verify) and huge N=1 (ncols > 18432).
    constexpr int TILE_BLK = 32;
    constexpr int TILE_Q8  = 2 * TILE_BLK; // 64 block_q8_1 = 2304 B per column (11.25 KB for N=5, 18 KB for N=8)
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> sY_u32(sycl::range<1>((size_t) N * TILE_Q8 * 9u), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
                const int lane       = (int) item.get_local_id(2);
                const int sg_id      = (int) item.get_local_id(1);
                const int tid        = sg_id * SG + lane;
                const int wg_threads = MMV_Y * SG;

                const int row0      = ((int) item.get_group(2) * MMV_Y + sg_id) * 2;
                const bool has_row0 = row0 < nrows;
                const bool has_row1 = (row0 + 1) < nrows;

                const block_q8_1 * y_base = (const block_q8_1 *) vy;
                uint32_t * sy_ptr         = sY_u32.get_multi_ptr<sycl::access::decorated::no>().get();
                const block_q8_1 * sY     = (const block_q8_1 *) sy_ptr;
                const block_q2_0 * x      = (const block_q2_0 *) vx;
                const block_q2_0 * r0     = has_row0 ? (x + (size_t) row0 * blocks_per_row) : x;
                const block_q2_0 * r1     = has_row1 ? (r0 + blocks_per_row) : r0;

                const int blk      = lane >> 2;
                const int sub      = lane & 3;
                const int half_idx = sub >> 1;
                const int i8       = (sub & 1) << 2;
                const uint32_t idx_a = (lane >= 14) ? 0u : (uint32_t) ((blk >> 1) * 9 + (blk & 1) * 5 + sub);
                const uint32_t idx_b = (uint32_t) ((blk >> 1) * 9 + sub + 1);
                const uint32_t idx_d = (uint32_t) ((blk >> 1) * 9 + (blk & 1) * 4);
                auto sg = item.get_sub_group();

                float acc0[N] = { 0.0f };
                float acc1[N] = { 0.0f };

                for (int ib_tile = 0; ib_tile < blocks_per_row; ib_tile += TILE_BLK) {
                    const int tile_blk = sycl::min(TILE_BLK, blocks_per_row - ib_tile);
                    const int col_u32  = (2 * tile_blk) * 9;

#pragma unroll
                    for (int c = 0; c < N; ++c) {
                        const uint32_t * yc = (const uint32_t *) (y_base + (size_t) c * stride_col_y + (size_t) (2 * ib_tile));
                        uint32_t * dst_c    = sy_ptr + (size_t) c * (TILE_Q8 * 9);
                        for (int k = tid; k < col_u32; k += wg_threads) {
                            dst_c[k] = yc[k];
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (has_row0) {
                        const int tile_main = tile_blk & ~3;
                        const uint32_t * p0 = (const uint32_t *) (r0 + ib_tile);
                        const uint32_t * p1 = (const uint32_t *) (r1 + ib_tile);

                        for (int ib_r = 0; ib_r < tile_main; ib_r += 4, p0 += 18, p1 += 18) {
                            uint32_t v0 = 0u;
                            float d0 = 0.0f;
                            ggml_sycl_load_q2_0_4blk(p0, sg, lane, blk, idx_a, idx_b, idx_d, v0, d0);
                            const int q0_0 = ggml_sycl_unpack_q2_u8(v0 & 0xFFu);
                            const int q0_1 = ggml_sycl_unpack_q2_u8((v0 >> 8) & 0xFFu);
                            const int q0_2 = ggml_sycl_unpack_q2_u8((v0 >> 16) & 0xFFu);
                            const int q0_3 = ggml_sycl_unpack_q2_u8(v0 >> 24);

                            int q1_0 = 0, q1_1 = 0, q1_2 = 0, q1_3 = 0;
                            float d1 = 0.0f;
                            if (has_row1) {
                                uint32_t v1 = 0u;
                                ggml_sycl_load_q2_0_4blk(p1, sg, lane, blk, idx_a, idx_b, idx_d, v1, d1);
                                q1_0 = ggml_sycl_unpack_q2_u8(v1 & 0xFFu);
                                q1_1 = ggml_sycl_unpack_q2_u8((v1 >> 8) & 0xFFu);
                                q1_2 = ggml_sycl_unpack_q2_u8((v1 >> 16) & 0xFFu);
                                q1_3 = ggml_sycl_unpack_q2_u8(v1 >> 24);
                            }

                            const int y_off = 2 * (ib_r + blk) + half_idx;
#pragma unroll
                            for (int c = 0; c < N; ++c) {
                                const block_q8_1 & yblk = sY[c * TILE_Q8 + y_off];
                                const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                                const int32_t u0 = q8[0];
                                const int32_t u1 = q8[1];
                                const int32_t u2 = q8[2];
                                const int32_t u3 = q8[3];
                                const sycl::float2 ds8f = yblk.ds.convert<float, sycl::rounding_mode::automatic>();
                                const float half_y = 0.5f * ds8f.y();

                                int s0 = ggml_sycl_dp4a(q0_0, u0, 0);
                                s0     = ggml_sycl_dp4a(q0_1, u1, s0);
                                s0     = ggml_sycl_dp4a(q0_2, u2, s0);
                                s0     = ggml_sycl_dp4a(q0_3, u3, s0);
                                acc0[c] += d0 * (s0 * ds8f.x() - half_y);

                                if (has_row1) {
                                    int s1 = ggml_sycl_dp4a(q1_0, u0, 0);
                                    s1     = ggml_sycl_dp4a(q1_1, u1, s1);
                                    s1     = ggml_sycl_dp4a(q1_2, u2, s1);
                                    s1     = ggml_sycl_dp4a(q1_3, u3, s1);
                                    acc1[c] += d1 * (s1 * ds8f.x() - half_y);
                                }
                            }
                        }

                        if (tile_main < tile_blk && (tile_main + blk) < tile_blk) {
                            const int ib_r = tile_main + blk;
                            const int ib   = ib_tile + ib_r;
                            const block_q2_0 * b0 = &r0[ib];
                            const uint16_t * qs16_0 = (const uint16_t *) b0->qs + 2 * sub;
                            const uint32_t v0 = (uint32_t) qs16_0[0] | ((uint32_t) qs16_0[1] << 16);
                            const int q0_0 = ggml_sycl_unpack_q2_u8(v0 & 0xFFu);
                            const int q0_1 = ggml_sycl_unpack_q2_u8((v0 >> 8) & 0xFFu);
                            const int q0_2 = ggml_sycl_unpack_q2_u8((v0 >> 16) & 0xFFu);
                            const int q0_3 = ggml_sycl_unpack_q2_u8(v0 >> 24);
                            const float d0 = (float) b0->d;

                            int q1_0 = 0, q1_1 = 0, q1_2 = 0, q1_3 = 0;
                            float d1 = 0.0f;
                            if (has_row1) {
                                const block_q2_0 * b1 = &r1[ib];
                                const uint16_t * qs16_1 = (const uint16_t *) b1->qs + 2 * sub;
                                const uint32_t v1 = (uint32_t) qs16_1[0] | ((uint32_t) qs16_1[1] << 16);
                                q1_0 = ggml_sycl_unpack_q2_u8(v1 & 0xFFu);
                                q1_1 = ggml_sycl_unpack_q2_u8((v1 >> 8) & 0xFFu);
                                q1_2 = ggml_sycl_unpack_q2_u8((v1 >> 16) & 0xFFu);
                                q1_3 = ggml_sycl_unpack_q2_u8(v1 >> 24);
                                d1   = (float) b1->d;
                            }

                            const int y_off = 2 * ib_r + half_idx;
#pragma unroll
                            for (int c = 0; c < N; ++c) {
                                const block_q8_1 & yblk = sY[c * TILE_Q8 + y_off];
                                const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                                const int32_t u0 = q8[0];
                                const int32_t u1 = q8[1];
                                const int32_t u2 = q8[2];
                                const int32_t u3 = q8[3];
                                const sycl::float2 ds8f = yblk.ds.convert<float, sycl::rounding_mode::automatic>();
                                const float half_y = 0.5f * ds8f.y();

                                int s0 = ggml_sycl_dp4a(q0_0, u0, 0);
                                s0     = ggml_sycl_dp4a(q0_1, u1, s0);
                                s0     = ggml_sycl_dp4a(q0_2, u2, s0);
                                s0     = ggml_sycl_dp4a(q0_3, u3, s0);
                                acc0[c] += d0 * (s0 * ds8f.x() - half_y);

                                if (has_row1) {
                                    int s1 = ggml_sycl_dp4a(q1_0, u0, 0);
                                    s1     = ggml_sycl_dp4a(q1_1, u1, s1);
                                    s1     = ggml_sycl_dp4a(q1_2, u2, s1);
                                    s1     = ggml_sycl_dp4a(q1_3, u3, s1);
                                    acc1[c] += d1 * (s1 * ds8f.x() - half_y);
                                }
                            }
                        }
                    }

                    item.barrier(sycl::access::fence_space::local_space);
                }

                if (has_row0) {
#pragma unroll
                    for (int c = 0; c < N; ++c) {
                        const float sum0 = sycl::reduce_over_group(sg, acc0[c], sycl::plus<float>());
                        const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1[c], sycl::plus<float>()) : 0.0f;
                        if (lane == 0) {
                            dst[(size_t) c * stride_col_dst + row0] = sum0;
                            if (has_row1) {
                                dst[(size_t) c * stride_col_dst + row0 + 1] = sum1;
                            }
                        }
                    }
                }
            });
    });
}

static bool can_use_q2_0_fast(const void * vx, const int ncols) {
    if ((ggml_sycl_q2_0_fast_mask() & 1) == 0) {
        return false;
    }
    const int blocks_per_row = ncols / QK2_0;
    // Coalesced 32-bit loads require 4-byte aligned row starts (vx 4B-aligned and even blocks_per_row).
    return ((((uintptr_t) vx) & 3u) == 0u) && ((blocks_per_row & 1) == 0) && (blocks_per_row >= 4);
}

static void mul_mat_vec_q2_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    if (can_use_q2_0_fast(vx, ncols)) {
        launch_mul_mat_vec_q2_0_fast_ncols<1>(vx, vy, dst, ncols, nrows, 0, 0, stream);
        return;
    }
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_0 multi-col MMVQ", ncols_dst);
    }
    if (can_use_q2_0_fast(vx, ncols)) {
        switch (ncols_dst) {
            case 1: launch_mul_mat_vec_q2_0_fast_ncols<1>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 2: launch_mul_mat_vec_q2_0_fast_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 3: launch_mul_mat_vec_q2_0_fast_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 4: launch_mul_mat_vec_q2_0_fast_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 5: launch_mul_mat_vec_q2_0_fast_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 6: launch_mul_mat_vec_q2_0_fast_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 7: launch_mul_mat_vec_q2_0_fast_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            case 8: launch_mul_mat_vec_q2_0_fast_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); return;
            default: break;
        }
    }
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



// ---------------------------------------------------------------------------
// Reordered SoA Q2_0 SYCL MMVQ + Fused Gate+Up+GLU kernels (zero SLM, zero shuffles)
// Layout produced by reorder_qw_q2_0:
//   [qs: nblocks * 16 bytes (16B aligned)] [d: nblocks * sizeof(half)]
// Activations vy: quantize_and_reorder_q8_1_soa (per-column SoA).
// Tunables (all gated behind GGML_SYCL_Q2_0_FAST=1, default 0/OFF):
//   GGML_SYCL_Q2_0_MODE   : 0 = dword-per-lane 64B unit-stride (default), 1 = block-per-lane 256B uint4
//   GGML_SYCL_Q2_0_RPSG   : rows per SG for N=1 unfused (1, 2, 4; default 2)
//   GGML_SYCL_Q2_0_RPSG_N : rows per SG for N>1 unfused (1, 2; default 2)
//   GGML_SYCL_Q2_0_RPSG_G : rows per SG for fused GLU (1, 2; default 1)
//   GGML_SYCL_Q2_0_GRF    : 0 = compiler default, 128 = grf_size<128> (default 128)
//   GGML_SYCL_Q2_0_Y      : subgroups per workgroup (2..32; default 8)
// ---------------------------------------------------------------------------
template <int GRF, typename Fn>
struct q2_0_grf_functor {
    Fn fn;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<3> item) const {
        fn(item);
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>
        };
    }
};

template <int GRF, typename Fn>
static inline void q2_0_submit_nd(sycl::handler & cgh, sycl::nd_range<3> ndr, Fn fn) {
    if constexpr (GRF > 0) {
        cgh.parallel_for(ndr, q2_0_grf_functor<GRF, Fn>{ fn });
    } else {
        cgh.parallel_for(ndr, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
            fn(item);
        });
    }
}

template <int N, int R, bool FUSED_GLU, int GRF>
static void launch_reorder_q2_0_dword(
        const void * vup, const void * vgate, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        const ggml_glu_op glu_op, const int MMV_Y, dpct::queue_ptr stream) {
    constexpr int SG = 16;
    const int rows_per_wg    = MMV_Y * R;
    const int block_num_y    = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int blocks_per_row = ncols / QK2_0;
    const int ib_main        = blocks_per_row & ~3;
    const size_t nblocks     = (size_t) nrows * (size_t) blocks_per_row;
    const sycl::range<3> block_nums(1, 1, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);

    const uint32_t *   qs_up = (const uint32_t *) vup;
    const sycl::half * d_up  = (const sycl::half *) ((const uint8_t *) vup + nblocks * 16u);
    const uint32_t *   qs_gt = FUSED_GLU ? (const uint32_t *) vgate : nullptr;
    const sycl::half * d_gt  = FUSED_GLU ? (const sycl::half *) ((const uint8_t *) vgate + nblocks * 16u) : nullptr;
    const char *       vy_b  = (const char *) vy;

    stream->submit([&](sycl::handler & cgh) {
        q2_0_submit_nd<GRF>(cgh, sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item) {
            const int lane  = (int) item.get_local_id(2);
            const int sg_id = (int) item.get_local_id(1);
            const int row0  = ((int) item.get_group(2) * MMV_Y + sg_id) * R;
            if (row0 >= nrows) {
                return;
            }
            const int blk      = lane >> 2;
            const int half_idx = (lane >> 1) & 1;
            const int i4       = lane & 1;
            auto      sg       = item.get_sub_group();

            float acc_u[N][R] = {};
            [[maybe_unused]] float acc_g[FUSED_GLU ? N : 1][FUSED_GLU ? R : 1] = {};

            for (int ib = 0; ib < ib_main; ib += 4) {
                uint32_t wu[R];
                float    du[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int    rr     = sycl::min(row0 + r, nrows - 1);
                    const size_t b_base = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                    wu[r] = qs_up[b_base * 4u + (size_t) lane];
                    du[r] = (float) d_up[b_base + (size_t) blk];
                }
                [[maybe_unused]] uint32_t wg[FUSED_GLU ? R : 1];
                [[maybe_unused]] float    dg[FUSED_GLU ? R : 1];
                if constexpr (FUSED_GLU) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int    rr     = sycl::min(row0 + r, nrows - 1);
                        const size_t b_base = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                        wg[r] = qs_gt[b_base * 4u + (size_t) lane];
                        dg[r] = (float) d_gt[b_base + (size_t) blk];
                    }
                }

                const int y_q8_idx  = 2 * (ib + blk) + half_idx;
                const int y_qs_byte = y_q8_idx * 32 + i4 * 16;

                if constexpr (N == 1) {
                    const sycl::int4   u    = *reinterpret_cast<const sycl::int4 *>(vy_b + y_qs_byte);
                    const sycl::half2  ds8  = reinterpret_cast<const sycl::half2 *>(vy_b + ncols)[y_q8_idx];
                    const sycl::float2 ds8f = ds8.convert<float, sycl::rounding_mode::automatic>();
                    const float        hy   = 0.5f * ds8f.y();
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t v = wu[r];
                        int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v & 0xFFu), u.x(), 0);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu), u.y(), s);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu), u.z(), s);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v >> 24), u.w(), s);
                        acc_u[0][r] += du[r] * (s * ds8f.x() - hy);
                    }
                    if constexpr (FUSED_GLU) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t v = wg[r];
                            int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v & 0xFFu), u.x(), 0);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu), u.y(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu), u.z(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v >> 24), u.w(), s);
                            acc_g[0][r] += dg[r] * (s * ds8f.x() - hy);
                        }
                    }
                } else {
                    int qu[R][4];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t v = wu[r];
                        qu[r][0] = ggml_sycl_unpack_q2_u8(v & 0xFFu);
                        qu[r][1] = ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu);
                        qu[r][2] = ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu);
                        qu[r][3] = ggml_sycl_unpack_q2_u8(v >> 24);
                    }
                    [[maybe_unused]] int qg[FUSED_GLU ? R : 1][4];
                    if constexpr (FUSED_GLU) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t v = wg[r];
                            qg[r][0] = ggml_sycl_unpack_q2_u8(v & 0xFFu);
                            qg[r][1] = ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu);
                            qg[r][2] = ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu);
                            qg[r][3] = ggml_sycl_unpack_q2_u8(v >> 24);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < N; ++c) {
                        const char *       vy_c = vy_b + (size_t) c * (size_t) stride_col_y_bytes;
                        const sycl::int4   u    = *reinterpret_cast<const sycl::int4 *>(vy_c + y_qs_byte);
                        const sycl::half2  ds8  = reinterpret_cast<const sycl::half2 *>(vy_c + ncols)[y_q8_idx];
                        const sycl::float2 ds8f = ds8.convert<float, sycl::rounding_mode::automatic>();
                        const float        hy   = 0.5f * ds8f.y();
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int s = ggml_sycl_dp4a(qu[r][0], u.x(), 0);
                            s     = ggml_sycl_dp4a(qu[r][1], u.y(), s);
                            s     = ggml_sycl_dp4a(qu[r][2], u.z(), s);
                            s     = ggml_sycl_dp4a(qu[r][3], u.w(), s);
                            acc_u[c][r] += du[r] * (s * ds8f.x() - hy);
                        }
                        if constexpr (FUSED_GLU) {
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                int s = ggml_sycl_dp4a(qg[r][0], u.x(), 0);
                                s     = ggml_sycl_dp4a(qg[r][1], u.y(), s);
                                s     = ggml_sycl_dp4a(qg[r][2], u.z(), s);
                                s     = ggml_sycl_dp4a(qg[r][3], u.w(), s);
                                acc_g[c][r] += dg[r] * (s * ds8f.x() - hy);
                            }
                        }
                    }
                }
            }

            if (ib_main < blocks_per_row && (ib_main + blk) < blocks_per_row) {
                const int ib       = ib_main;
                const int y_q8_idx = 2 * (ib + blk) + half_idx;
                const int y_qs_byte = y_q8_idx * 32 + i4 * 16;
                uint32_t wu[R];
                float    du[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int    rr     = sycl::min(row0 + r, nrows - 1);
                    const size_t b_base = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                    wu[r] = qs_up[b_base * 4u + (size_t) lane];
                    du[r] = (float) d_up[b_base + (size_t) blk];
                }
                [[maybe_unused]] uint32_t wg[FUSED_GLU ? R : 1];
                [[maybe_unused]] float    dg[FUSED_GLU ? R : 1];
                if constexpr (FUSED_GLU) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int    rr     = sycl::min(row0 + r, nrows - 1);
                        const size_t b_base = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                        wg[r] = qs_gt[b_base * 4u + (size_t) lane];
                        dg[r] = (float) d_gt[b_base + (size_t) blk];
                    }
                }
#pragma unroll
                for (int c = 0; c < N; ++c) {
                    const char *       vy_c = (N == 1) ? vy_b : (vy_b + (size_t) c * (size_t) stride_col_y_bytes);
                    const sycl::int4   u    = *reinterpret_cast<const sycl::int4 *>(vy_c + y_qs_byte);
                    const sycl::half2  ds8  = reinterpret_cast<const sycl::half2 *>(vy_c + ncols)[y_q8_idx];
                    const sycl::float2 ds8f = ds8.convert<float, sycl::rounding_mode::automatic>();
                    const float        hy   = 0.5f * ds8f.y();
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t v = wu[r];
                        int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v & 0xFFu), u.x(), 0);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu), u.y(), s);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu), u.z(), s);
                        s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v >> 24), u.w(), s);
                        acc_u[c][r] += du[r] * (s * ds8f.x() - hy);
                    }
                    if constexpr (FUSED_GLU) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t v = wg[r];
                            int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v & 0xFFu), u.x(), 0);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 8) & 0xFFu), u.y(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((v >> 16) & 0xFFu), u.z(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(v >> 24), u.w(), s);
                            acc_g[c][r] += dg[r] * (s * ds8f.x() - hy);
                        }
                    }
                }
            }

#pragma unroll
            for (int c = 0; c < N; ++c) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float su = sycl::reduce_over_group(sg, acc_u[c][r], sycl::plus<float>());
                    if constexpr (FUSED_GLU) {
                        const float sg_val = sycl::reduce_over_group(sg, acc_g[c][r], sycl::plus<float>());
                        su *= (glu_op == GGML_GLU_OP_SWIGLU) ? op_silu(sg_val) : op_gelu(sg_val);
                    }
                    if (lane == 0 && (row0 + r) < nrows) {
                        dst[(size_t) c * (size_t) stride_col_dst + (size_t) (row0 + r)] = su;
                    }
                }
            }
        });
    });
}

template <int N, int R, bool FUSED_GLU, int GRF>
static void launch_reorder_q2_0_block(
        const void * vup, const void * vgate, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        const ggml_glu_op glu_op, const int MMV_Y, dpct::queue_ptr stream) {
    constexpr int SG = 16;
    const int rows_per_wg    = MMV_Y * R;
    const int block_num_y    = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int blocks_per_row = ncols / QK2_0;
    const size_t nblocks     = (size_t) nrows * (size_t) blocks_per_row;
    const sycl::range<3> block_nums(1, 1, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);

    const sycl::uint4 * qs4_up = (const sycl::uint4 *) vup;
    const sycl::half *  d_up   = (const sycl::half *) ((const uint8_t *) vup + nblocks * 16u);
    const sycl::uint4 * qs4_gt = FUSED_GLU ? (const sycl::uint4 *) vgate : nullptr;
    const sycl::half *  d_gt   = FUSED_GLU ? (const sycl::half *) ((const uint8_t *) vgate + nblocks * 16u) : nullptr;
    const char *        vy_b   = (const char *) vy;

    stream->submit([&](sycl::handler & cgh) {
        q2_0_submit_nd<GRF>(cgh, sycl::nd_range<3>(block_nums * block_dims, block_dims), [=](sycl::nd_item<3> item) {
            const int lane  = (int) item.get_local_id(2);
            const int sg_id = (int) item.get_local_id(1);
            const int row0  = ((int) item.get_group(2) * MMV_Y + sg_id) * R;
            if (row0 >= nrows) {
                return;
            }
            auto sg = item.get_sub_group();

            float acc_u[N][R] = {};
            [[maybe_unused]] float acc_g[FUSED_GLU ? N : 1][FUSED_GLU ? R : 1] = {};

            for (int ib = lane; ib < blocks_per_row; ib += SG) {
                sycl::uint4 wu[R];
                float       du[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int    rr  = sycl::min(row0 + r, nrows - 1);
                    const size_t idx = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                    wu[r] = qs4_up[idx];
                    du[r] = (float) d_up[idx];
                }
                [[maybe_unused]] sycl::uint4 wg[FUSED_GLU ? R : 1];
                [[maybe_unused]] float       dg[FUSED_GLU ? R : 1];
                if constexpr (FUSED_GLU) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int    rr  = sycl::min(row0 + r, nrows - 1);
                        const size_t idx = (size_t) rr * (size_t) blocks_per_row + (size_t) ib;
                        wg[r] = qs4_gt[idx];
                        dg[r] = (float) d_gt[idx];
                    }
                }

                // Half 0 (q8_1 block 2*ib) then Half 1 (q8_1 block 2*ib+1) to keep live regs tiny.
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int iby = 2 * ib + h;
                    if constexpr (N == 1) {
                        const sycl::int4 * q8p  = reinterpret_cast<const sycl::int4 *>(vy_b + iby * 32);
                        const sycl::int4   ua   = q8p[0];
                        const sycl::int4   ub   = q8p[1];
                        const sycl::half2  ds8  = reinterpret_cast<const sycl::half2 *>(vy_b + ncols)[iby];
                        const sycl::float2 ds8f = ds8.convert<float, sycl::rounding_mode::automatic>();
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t va = (h == 0) ? wu[r].x() : wu[r].z();
                            const uint32_t vb = (h == 0) ? wu[r].y() : wu[r].w();
                            int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(va & 0xFFu), ua.x(), 0);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((va >> 8) & 0xFFu), ua.y(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((va >> 16) & 0xFFu), ua.z(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(va >> 24), ua.w(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(vb & 0xFFu), ub.x(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((vb >> 8) & 0xFFu), ub.y(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((vb >> 16) & 0xFFu), ub.z(), s);
                            s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(vb >> 24), ub.w(), s);
                            acc_u[0][r] += du[r] * (s * ds8f.x() - ds8f.y());
                        }
                        if constexpr (FUSED_GLU) {
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const uint32_t va = (h == 0) ? wg[r].x() : wg[r].z();
                                const uint32_t vb = (h == 0) ? wg[r].y() : wg[r].w();
                                int s = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(va & 0xFFu), ua.x(), 0);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((va >> 8) & 0xFFu), ua.y(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((va >> 16) & 0xFFu), ua.z(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(va >> 24), ua.w(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(vb & 0xFFu), ub.x(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((vb >> 8) & 0xFFu), ub.y(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8((vb >> 16) & 0xFFu), ub.z(), s);
                                s     = ggml_sycl_dp4a(ggml_sycl_unpack_q2_u8(vb >> 24), ub.w(), s);
                                acc_g[0][r] += dg[r] * (s * ds8f.x() - ds8f.y());
                            }
                        }
                    } else {
                        int qu[R][8];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t va = (h == 0) ? wu[r].x() : wu[r].z();
                            const uint32_t vb = (h == 0) ? wu[r].y() : wu[r].w();
                            qu[r][0] = ggml_sycl_unpack_q2_u8(va & 0xFFu);
                            qu[r][1] = ggml_sycl_unpack_q2_u8((va >> 8) & 0xFFu);
                            qu[r][2] = ggml_sycl_unpack_q2_u8((va >> 16) & 0xFFu);
                            qu[r][3] = ggml_sycl_unpack_q2_u8(va >> 24);
                            qu[r][4] = ggml_sycl_unpack_q2_u8(vb & 0xFFu);
                            qu[r][5] = ggml_sycl_unpack_q2_u8((vb >> 8) & 0xFFu);
                            qu[r][6] = ggml_sycl_unpack_q2_u8((vb >> 16) & 0xFFu);
                            qu[r][7] = ggml_sycl_unpack_q2_u8(vb >> 24);
                        }
                        [[maybe_unused]] int qg[FUSED_GLU ? R : 1][8];
                        if constexpr (FUSED_GLU) {
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const uint32_t va = (h == 0) ? wg[r].x() : wg[r].z();
                                const uint32_t vb = (h == 0) ? wg[r].y() : wg[r].w();
                                qg[r][0] = ggml_sycl_unpack_q2_u8(va & 0xFFu);
                                qg[r][1] = ggml_sycl_unpack_q2_u8((va >> 8) & 0xFFu);
                                qg[r][2] = ggml_sycl_unpack_q2_u8((va >> 16) & 0xFFu);
                                qg[r][3] = ggml_sycl_unpack_q2_u8(va >> 24);
                                qg[r][4] = ggml_sycl_unpack_q2_u8(vb & 0xFFu);
                                qg[r][5] = ggml_sycl_unpack_q2_u8((vb >> 8) & 0xFFu);
                                qg[r][6] = ggml_sycl_unpack_q2_u8((vb >> 16) & 0xFFu);
                                qg[r][7] = ggml_sycl_unpack_q2_u8(vb >> 24);
                            }
                        }
#pragma unroll
                        for (int c = 0; c < N; ++c) {
                            const char *       vy_c = vy_b + (size_t) c * (size_t) stride_col_y_bytes;
                            const sycl::int4 * q8p  = reinterpret_cast<const sycl::int4 *>(vy_c + iby * 32);
                            const sycl::int4   ua   = q8p[0];
                            const sycl::int4   ub   = q8p[1];
                            const sycl::half2  ds8  = reinterpret_cast<const sycl::half2 *>(vy_c + ncols)[iby];
                            const sycl::float2 ds8f = ds8.convert<float, sycl::rounding_mode::automatic>();
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                int s = ggml_sycl_dp4a(qu[r][0], ua.x(), 0);
                                s     = ggml_sycl_dp4a(qu[r][1], ua.y(), s);
                                s     = ggml_sycl_dp4a(qu[r][2], ua.z(), s);
                                s     = ggml_sycl_dp4a(qu[r][3], ua.w(), s);
                                s     = ggml_sycl_dp4a(qu[r][4], ub.x(), s);
                                s     = ggml_sycl_dp4a(qu[r][5], ub.y(), s);
                                s     = ggml_sycl_dp4a(qu[r][6], ub.z(), s);
                                s     = ggml_sycl_dp4a(qu[r][7], ub.w(), s);
                                acc_u[c][r] += du[r] * (s * ds8f.x() - ds8f.y());
                            }
                            if constexpr (FUSED_GLU) {
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    int s = ggml_sycl_dp4a(qg[r][0], ua.x(), 0);
                                    s     = ggml_sycl_dp4a(qg[r][1], ua.y(), s);
                                    s     = ggml_sycl_dp4a(qg[r][2], ua.z(), s);
                                    s     = ggml_sycl_dp4a(qg[r][3], ua.w(), s);
                                    s     = ggml_sycl_dp4a(qg[r][4], ub.x(), s);
                                    s     = ggml_sycl_dp4a(qg[r][5], ub.y(), s);
                                    s     = ggml_sycl_dp4a(qg[r][6], ub.z(), s);
                                    s     = ggml_sycl_dp4a(qg[r][7], ub.w(), s);
                                    acc_g[c][r] += dg[r] * (s * ds8f.x() - ds8f.y());
                                }
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (int c = 0; c < N; ++c) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float su = sycl::reduce_over_group(sg, acc_u[c][r], sycl::plus<float>());
                    if constexpr (FUSED_GLU) {
                        const float sg_val = sycl::reduce_over_group(sg, acc_g[c][r], sycl::plus<float>());
                        su *= (glu_op == GGML_GLU_OP_SWIGLU) ? op_silu(sg_val) : op_gelu(sg_val);
                    }
                    if (lane == 0 && (row0 + r) < nrows) {
                        dst[(size_t) c * (size_t) stride_col_dst + (size_t) (row0 + r)] = su;
                    }
                }
            }
        });
    });
}

template <int N, bool FUSED_GLU>
static void dispatch_reorder_q2_0_ncols(
        const void * vup, const void * vgate, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    // Hybrid default (mode=-1): Mode 1 (block-per-lane uint4) for N=1 (190-200 GB/s),
    // Mode 0 (dword-per-lane 64B unit-stride) for N>1 (MTP verify, zero spills at grf_size<128>).
    static const int s_mode   = ggml_sycl_get_env("GGML_SYCL_Q2_0_MODE", -1);
    static const int s_y      = std::max(2, std::min(32, ggml_sycl_get_env("GGML_SYCL_Q2_0_Y", 8)));
    static const int s_grf    = ggml_sycl_get_env("GGML_SYCL_Q2_0_GRF", 128);
    static const int s_rpsg   = ggml_sycl_get_env("GGML_SYCL_Q2_0_RPSG", 2);
    static const int s_rpsg_n = ggml_sycl_get_env("GGML_SYCL_Q2_0_RPSG_N", 4);
    static const int s_rpsg_g = ggml_sycl_get_env("GGML_SYCL_Q2_0_RPSG_G", 2);

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[sycl-q2_0-reorder] active (mode=%d, Y=%d, grf=%d, rpsg=%d/%d/%d, glu=%d, N=%d, %dx%d)\n",
                      s_mode, s_y, s_grf, s_rpsg, s_rpsg_n, s_rpsg_g, FUSED_GLU ? 1 : 0, N, ncols, nrows);
    }

    const bool use_grf128 = (s_grf == 128);
    if constexpr (FUSED_GLU) {
        if constexpr (N == 1) {
            const bool use_block = (s_mode != 0);
            if (use_block) {
                if (s_rpsg_g == 1) launch_reorder_q2_0_block<1, 1, true, 128>(vup, vgate, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
                else               launch_reorder_q2_0_block<1, 2, true, 128>(vup, vgate, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
            } else {
                if (s_rpsg_g == 1) launch_reorder_q2_0_dword<1, 1, true, 128>(vup, vgate, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
                else               launch_reorder_q2_0_dword<1, 2, true, 128>(vup, vgate, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
            }
        } else if constexpr (N <= 5) {
            if (s_rpsg_g == 1) {
                launch_reorder_q2_0_dword<N, 1, true, 128>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
            } else {
                if (use_grf128) launch_reorder_q2_0_dword<N, 2, true, 128>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
                else            launch_reorder_q2_0_dword<N, 2, true, 0>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
            }
        } else {
            launch_reorder_q2_0_dword<N, 1, true, 128>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
        }
    } else if constexpr (N == 1) {
        const bool use_block = (s_mode != 0);
        if (use_block) {
            if (s_rpsg == 4)      launch_reorder_q2_0_block<1, 4, false, 128>(vup, nullptr, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
            else if (s_rpsg == 1) launch_reorder_q2_0_block<1, 1, false, 128>(vup, nullptr, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
            else                  launch_reorder_q2_0_block<1, 2, false, 128>(vup, nullptr, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
        } else {
            if (s_rpsg == 4)      launch_reorder_q2_0_dword<1, 4, false, 128>(vup, nullptr, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
            else                  launch_reorder_q2_0_dword<1, 2, false, 128>(vup, nullptr, vy, dst, ncols, nrows, 0, 0, glu_op, s_y, stream);
        }
    } else if constexpr (N <= 5) {
        if (s_rpsg_n == 4) {
            if (use_grf128) launch_reorder_q2_0_dword<N, 4, false, 128>(vup, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
            else            launch_reorder_q2_0_dword<N, 4, false, 0>(vup, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
        } else {
            if (use_grf128) launch_reorder_q2_0_dword<N, 2, false, 128>(vup, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
            else            launch_reorder_q2_0_dword<N, 2, false, 0>(vup, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
        }
    } else {
        launch_reorder_q2_0_dword<N, 2, false, 128>(vup, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, s_y, stream);
    }
}

static void reorder_mul_mat_vec_q2_0_q8_1_sycl(const void * vx, const void * vy, float * dst,
                                               const int ncols, const int nrows, dpct::queue_ptr stream) {
    dispatch_reorder_q2_0_ncols<1, false>(vx, nullptr, vy, dst, ncols, nrows, 0, 0, GGML_GLU_OP_SWIGLU, stream);
}

static void reorder_mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst, dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: dispatch_reorder_q2_0_ncols<1, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 2: dispatch_reorder_q2_0_ncols<2, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 3: dispatch_reorder_q2_0_ncols<3, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 4: dispatch_reorder_q2_0_ncols<4, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 5: dispatch_reorder_q2_0_ncols<5, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 6: dispatch_reorder_q2_0_ncols<6, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 7: dispatch_reorder_q2_0_ncols<7, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        case 8: dispatch_reorder_q2_0_ncols<8, false>(vx, nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, GGML_GLU_OP_SWIGLU, stream); return;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q2_0 reorder multi-col MMVQ", ncols_dst);
    }
}

static bool reorder_mul_mat_vec_q2_0_glu_sycl_switch_ncols(
        const ggml_glu_op glu_op, const void * vup, const void * vgate, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst, dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: dispatch_reorder_q2_0_ncols<1, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 2: dispatch_reorder_q2_0_ncols<2, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 3: dispatch_reorder_q2_0_ncols<3, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 4: dispatch_reorder_q2_0_ncols<4, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 5: dispatch_reorder_q2_0_ncols<5, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 6: dispatch_reorder_q2_0_ncols<6, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 7: dispatch_reorder_q2_0_ncols<7, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 8: dispatch_reorder_q2_0_ncols<8, true>(vup, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        default: return false;
    }
}

static void mul_mat_vec_q2_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q2_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q2_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q2_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void reorder_mul_mat_vec_q3_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q3_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q3_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q3_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_q4_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q4_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

static int ggml_sycl_quant_reuse_v2_mask() {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_QUANT_REUSE_V2");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

template <int ncols_dst, int rows_per_sg>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    const size_t num_subgroups = (ggml_sycl_quant_reuse_v2_mask() & 4) ? 4 : WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    constexpr int rows_per_sg = ncols_dst >= 3 && ncols_dst <= 4 ? 2 : 1;
    reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2:
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q5_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q5_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

template <int ncols_dst, int rows_per_sg, bool shared_weights>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    const size_t num_subgroups = (ggml_sycl_quant_reuse_v2_mask() & 4) ? 4 : WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg, shared_weights>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_q5_k_mmvq_reuse(ggml_sycl_get_device())) {
        constexpr int rows_per_sg = ncols_dst >= 3 ? 2 : 1;
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg, true>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else {
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, 1, false>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    }
}

static void reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q5_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q5_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);


    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

// Bitmask env GGML_SYCL_QUANT_REUSE (default 0):
//   bit 0 (1): Q6_K shared_weights + rows_per_sg=2 (ncols>=3)
//   bit 1 (2): IQ3_S shared_weights
//   bit 2 (4): IQ4_XS/IQ4_NL rows_per_sg=2 (ncols>=3)
//   bit 3 (8): IQ3_S rows_per_sg=2 (ncols>=3)
static inline int ggml_sycl_quant_reuse_mask() {
    static const int mask = []() {
        const char * env = std::getenv("GGML_SYCL_QUANT_REUSE");
        return env ? std::atoi(env) : 0;
    }();
    return mask;
}

template <int ncols_dst, int rows_per_sg, bool shared_weights>
static void reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t num_subgroups = (ggml_sycl_quant_reuse_v2_mask() & 4) ? 4 : WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>, ncols_dst,
                                                         /*has_fusion=*/ false, rows_per_sg, shared_weights>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_quant_reuse_mask() & 1) {
        constexpr int rows_per_sg = ncols_dst >= 3 ? 2 : 1;
        reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg, true>(
            vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else {
        reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols_impl<ncols_dst, 1, false>(
            vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q6_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q6_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q6_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q6_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_iq2_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xxs_q8_1<QK_K, QI2_XXS/2, block_iq2_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_xs_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xs_q8_1<QK_K, QI2_XS/2, block_iq2_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_s_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_s_q8_1<QK_K, QI2_S/2, block_iq2_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq3_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_xxs_q8_1<QK_K, QI3_XXS/2, block_iq3_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                             const int nrows, dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<type>>(
                                 vx, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

template <ggml_type type, int ncols_dst, int rows_per_sg, bool shared_weights>
static void reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    const size_t num_subgroups = (ggml_sycl_quant_reuse_v2_mask() & 4) ? 4 : WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<type>, ncols_dst,
                                                         /*has_fusion=*/ false, rows_per_sg, shared_weights>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <ggml_type type, int ncols_dst>
static void reorder_mul_mat_vec_iq_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS);
    const int mask = ggml_sycl_quant_reuse_mask();
    if constexpr (type == GGML_TYPE_IQ3_S) {
        if ((mask & 8) && ncols_dst >= 3) {
            reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 2, true>(
                vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            return;
        }
        if (mask & 2) {
            reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 1, true>(
                vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            return;
        }
        reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 1, false>(
            vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else if constexpr (type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS) {
        if ((mask & 4) && ncols_dst >= 3) {
            reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 2, true>(
                vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            return;
        }
        reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 1, true>(
            vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else {
        reorder_mul_mat_vec_iq_q8_1_sycl_ncols_impl<type, ncols_dst, 1, false>(
            vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    }
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_iq_q8_1_sycl<type>(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for reordered IQ multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq3_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_s_q8_1<QK_K, QI3_S/2, block_iq3_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq3_s_q8_1_sycl_ncols(const void *    vx,
                                              const void *    vy,
                                              float *         dst,
                                              const int       ncols,
                                              const int       nrows,
                                              const int       stride_col_y,
                                              const int       stride_col_dst,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_ncols<QK_K, QI3_S / 2, block_iq3_s, 1, vec_dot_iq3_s_q8_1_moe, ncols_dst>(
                                 vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                         });
    });
}

static void mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(const void *    vx,
                                                     const void *    vy,
                                                     float *         dst,
                                                     const int       ncols,
                                                     const int       nrows,
                                                     const int       ncols_dst,
                                                     const int       stride_col_y,
                                                     const int       stride_col_dst,
                                                     dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1:
            mul_mat_vec_iq3_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);
            break;
        case 2:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 3:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 4:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 5:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 6:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 7:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 8:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported ncols_dst=%d for IQ3_S multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq1_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_s_q8_1<QK_K, QI1_S, block_iq1_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq1_m_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_m_q8_1<QK_K, QI1_S, block_iq1_m, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_nl_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_NL == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_nl_q8_1<QK4_NL, QI4_NL, block_iq4_nl, 2>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq4_nl_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_NL == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_ncols<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ,
                                        vec_dot_iq4_nl_q8_1, ncols_dst>(
                        vx, vy, dst, ncols, nrows,
                        stride_col_y, stride_col_dst, item_ct1);
                });
    });
}

static void mul_mat_vec_iq4_nl_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 2: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq4_nl_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ4_NL multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq4_xs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_xs_q8_1<QK_K, QI4_XS/4, block_iq4_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq4_xs_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_ncols<QK_K, QI4_XS/4, block_iq4_xs,
                                        1,
                                        vec_dot_iq4_xs_q8_1,
                                        ncols_dst>(
                        vx, vy, dst, ncols, nrows,
                        stride_col_y, stride_col_dst, item_ct1);
                });
    });
}

static void mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_iq4_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ4_XS multi-col MMVQ", ncols_dst);
    }
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// vgate is the gate weight of the fused gate and up kernel, nullptr for a plain mat-vec
template <template <bool> class Traits>
static void ggml_sycl_mul_mat_vec_q_xmx_run(bool            short_rows,
                                            const void *    vx,
                                            const void *    vgate,
                                            const char *    vy,
                                            float *         dst,
                                            int             ne00,
                                            int64_t         nrows,
                                            int64_t         ncols_dst,
                                            int             stride_y_bytes,
                                            int             ldd,
                                            int             glu_op,
                                            dpct::queue_ptr stream) {
    namespace esimd = ggml_sycl_esimd;
    if (vgate) {
        if (short_rows) {
            esimd::xmx_mul_mat_ncols<Traits<true>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                         ldd, glu_op, stream);
        } else {
            esimd::xmx_mul_mat_ncols<Traits<false>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                          ldd, glu_op, stream);
        }
    } else if (short_rows) {
        esimd::xmx_mul_mat_ncols<Traits<true>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                               stream);
    } else {
        esimd::xmx_mul_mat_ncols<Traits<false>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                                stream);
    }
}

static bool ggml_sycl_mul_mat_vec_q_xmx_type(ggml_type       type,
                                             bool            short_rows,
                                             const void *    vx,
                                             const void *    vgate,
                                             const char *    vy,
                                             float *         dst,
                                             int             ne00,
                                             int64_t         nrows,
                                             int64_t         ncols_dst,
                                             int             stride_y_bytes,
                                             int             ldd,
                                             int             glu_op,
                                             dpct::queue_ptr stream) {
#    define XMX_RUN(TRAITS)                                                                                       \
        ggml_sycl_mul_mat_vec_q_xmx_run<ggml_sycl_esimd::TRAITS>(short_rows, vx, vgate, vy, dst, ne00, nrows,     \
                                                                 ncols_dst, stride_y_bytes, ldd, glu_op, stream); \
        return true
    switch (type) {
        case GGML_TYPE_Q2_K:
            XMX_RUN(xmx_traits_q2_k);
        case GGML_TYPE_Q3_K:
            XMX_RUN(xmx_traits_q3_k);
        case GGML_TYPE_Q4_K:
            XMX_RUN(xmx_traits_q4_k);
        case GGML_TYPE_Q5_K:
            XMX_RUN(xmx_traits_q5_k);
        case GGML_TYPE_Q6_K:
            XMX_RUN(xmx_traits_q6_k);
        case GGML_TYPE_Q8_0:
            XMX_RUN(xmx_traits_q8_0);
        default:
            return false;
    }
#    undef XMX_RUN
}

// multi-column XMX path for reordered weights, returns false when it does not apply
static bool ggml_sycl_mul_mat_vec_q_xmx(int                 device,
                                        const ggml_tensor * src0,
                                        const ggml_tensor * dst,
                                        const char *        src0_dd_i,
                                        const char *        src1_ddq_i,
                                        float *             dst_dd_i,
                                        int64_t             row_diff,
                                        int64_t             src1_ncols,
                                        int64_t             src1_padded_col_size,
                                        dpct::queue_ptr     stream) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0->type) || !extra ||
        !extra->optimized_feature.reorder) {
        return false;
    }
    if (src1_ncols < ggml_sycl_xmx_min_cols(src0->type) || src1_ncols > g_ggml_sycl_xmx_max_cols) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ldd  = dst->ne[0];
    if (!ggml_sycl_esimd::xmx_supported(src0_dd_i, ne00)) {
        return false;
    }

    // rows under 64 bytes use the variant without 2D block loads, it is not built for the widest tile
    const bool short_rows = ne00 < 4 * QK_K;
    if (short_rows && src1_ncols > 8) {
        return false;
    }

    const int stride_y_bytes = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;
    // the 2D block loads of the activations need a 64 byte aligned base and a pitch of 16 bytes
    if ((uintptr_t) src1_ddq_i % 64 != 0 || stride_y_bytes % 16 != 0) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0->type, short_rows, src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, ne00,
                                            row_diff, src1_ncols, stride_y_bytes, ldd, 0, stream);
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

bool ggml_sycl_mul_mat_vec_q_glu_xmx(int              device,
                                     enum ggml_type   src0_type,
                                     enum ggml_glu_op glu_op,
                                     const void *     vx,
                                     const void *     vgate,
                                     const void *     vy,
                                     float *          dst,
                                     int              ncols,
                                     int              nrows,
                                     int              ncols_dst,
                                     int              stride_col_y_bytes,
                                     int              stride_col_dst,
                                     dpct::queue_ptr  stream) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0_type)) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols_dst < ggml_sycl_xmx_min_cols(src0_type) || ncols_dst > g_ggml_sycl_xmx_glu_max_cols) {
        return false;
    }
    if (!ggml_sycl_esimd::xmx_supported(vx, ncols) || !ggml_sycl_esimd::xmx_supported(vgate, ncols) ||
        (uintptr_t) vy % 64 != 0 || stride_col_y_bytes % 16 != 0) {
        return false;
    }
    // rows under 64 bytes use the variant without 2D block loads, it is not built for the wide tiles
    const bool short_rows = ncols < 4 * QK_K;
    if (short_rows && ncols_dst > 8) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0_type, short_rows, vx, vgate, (const char *) vy, dst, ncols, nrows,
                                            ncols_dst, stride_col_y_bytes, stride_col_dst, (int) glu_op, stream);
#else
    GGML_UNUSED_VARS(device, src0_type, glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                     stride_col_dst, stream);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low,
                                const int64_t row_high, const int64_t src1_ncols, const int64_t src1_padded_col_size,
                                const dpct::queue_ptr & stream) {
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne00     = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (ggml_sycl_mul_mat_vec_q_xmx(ctx.device, src0, dst, src0_dd_i, src1_ddq_i, dst_dd_i, row_diff, src1_ncols,
                                    src1_padded_col_size, stream)) {
        return;
    }
#endif // GGML_SYCL_MMVQ_HAS_XMX

    int id;
    SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;
    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into

    for (int i = 0; i < src1_ncols; i++) {
        const size_t src1_ddq_i_offset = i * src1_padded_col_size * q8_1_ts / q8_1_bs;
        const char * src1_ddq_i_bs     = src1_ddq_i + src1_ddq_i_offset;
        float *      dst_dd_i_bs       = dst_dd_i + i * dst->ne[0];
        switch (src0->type) {
            case GGML_TYPE_Q4_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl\n");
                    mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q4_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q8_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl\n");
                    mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q1_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl\n");
                    mul_mat_vec_q1_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q2_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl\n");
                    mul_mat_vec_q2_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q2_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl\n");
                    mul_mat_vec_q2_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q3_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q3_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl\n");
                    mul_mat_vec_q3_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl\n");
                    mul_mat_vec_q4_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q5_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl\n");
                    mul_mat_vec_q5_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q6_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q6_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_k_q8_1_sycl\n");
                    mul_mat_vec_q6_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ1_S:
                mul_mat_vec_iq1_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ1_M:
                mul_mat_vec_iq1_m_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XXS:
                mul_mat_vec_iq2_xxs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XS:
                mul_mat_vec_iq2_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_S:
                mul_mat_vec_iq2_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ3_XXS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq3_xxs_q8_1_sycl(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_S:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols ncols=%d\n", (int) src1_ncols);
                    mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq3_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_NL:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    }
                    GGML_SYCL_DEBUG("Calling reordered IQ4_NL MMVQ\n");
                    reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_NL>(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    break;
                }
                if (g_ggml_sycl_iq4nl_ncols && i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq4_nl_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_iq4_nl_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                }
                mul_mat_vec_iq4_nl_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ4_XS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    }
                    GGML_SYCL_DEBUG("Calling reordered IQ4_XS MMVQ\n");
                    reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_XS>(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    break;
                }
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq4_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_MXFP4:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl\n");
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_NVFP4:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_nvfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            default:
                GGML_ABORT("fatal error: unsupport src0 data type %s\n", ggml_type_name(src0->type));
        }
    }
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddf_i);
    GGML_UNUSED(ctx);
}

constexpr int MMID_GROUP_MAX_TOK = 8;

// Zero-host-sync multi-token expert deduplication helper:
// Every thread in the workgroup sees the same (tok_idx, expert_idx, my_exp) and ids_dev, so the
// scan is 100% uniform. Returns true if this workgroup is the leader for my_exp (and populates
// m_tok[0..cnt-1], m_slot[0..cnt-1]), or false if an earlier (t, e) already owns my_exp.
static inline bool mmid_group_collect(
    const int32_t * __restrict__ ids_dev,
    const int n_tokens, const int n_experts_used,
    const size_t ids_token_stride,
    const int tok_idx, const int expert_idx, const int my_exp,
    uint8_t m_tok[MMID_GROUP_MAX_TOK], uint8_t m_slot[MMID_GROUP_MAX_TOK], int & cnt) {
    const int my_pair = tok_idx * n_experts_used + expert_idx;
    bool has_earlier = false;
    int total_occ = 0;
    cnt = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t * row_ids = (const int32_t *) ((const char *) ids_dev + (size_t) t * ids_token_stride);
        for (int e = 0; e < n_experts_used; ++e) {
            if (row_ids[e] == my_exp) {
                const int p = t * n_experts_used + e;
                if (p < my_pair) {
                    has_earlier = true;
                }
                if (cnt < MMID_GROUP_MAX_TOK) {
                    m_tok[cnt]  = (uint8_t) t;
                    m_slot[cnt] = (uint8_t) e;
                    cnt++;
                }
                total_occ++;
            }
        }
    }
    if (total_occ > MMID_GROUP_MAX_TOK) {
        m_tok[0]  = (uint8_t) tok_idx;
        m_slot[0] = (uint8_t) expert_idx;
        cnt = 1;
        return true;
    }
    return !has_earlier;
}

// src1_row_stride: 0 for shared src1 (gate/up proj), else per-expert stride (down proj).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q_moe(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const int n_tokens, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    const size_t ids_token_stride, const size_t dst_token_stride,
    const size_t src1_token_stride,
    const bool grouped,
    const sycl::nd_item<3> & item_ct1) {

    const int tok_idx    = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    if (i02 == -1) { // skipped slot
        if (item_ct1.get_local_id(2) == 0) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = 0.0f;
        }
        return;
    }

    uint8_t m_tok[MMID_GROUP_MAX_TOK];
    uint8_t m_slot[MMID_GROUP_MAX_TOK];
    int cnt = 1;
    m_tok[0]  = (uint8_t) tok_idx;
    m_slot[0] = (uint8_t) expert_idx;

    if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
        if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
            return;
        }
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;
    const block_q_t * x = (const block_q_t *) vx;

    if (cnt == 1) {
        const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
        float tmp = 0.0f;
        for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
            const int ibx = row * blocks_per_row + i;
            const int iby = i * (qk / QK8_1);
            for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
        }
        if (item_ct1.get_local_id(2) == 0) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = tmp;
        }
        return;
    }

    float tmp[MMID_GROUP_MAX_TOK] = {};
    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);
        const block_q_t * xb = &x[ibx];
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
            for (int c = 0; c < cnt; ++c) {
                const block_q8_1 * yc = (const block_q8_1 *) ((const char *) vy_base +
                    (size_t) m_tok[c] * src1_token_stride + (size_t) m_slot[c] * src1_row_stride);
                tmp[c] += vec_dot_q_sycl(xb, &yc[iby], iqs);
            }
        }
    }
    for (int c = 0; c < cnt; ++c) {
        float s = tmp[c];
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            s += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), s, mask);
        }
        if (item_ct1.get_local_id(2) == 0) {
            float * dst_c = (float *) ((char *) dst_base +
                (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
            dst_c[row] = s;
        }
    }
}

// Specialized IQ3_XXS MoE MMVQ kernel:
// 1. Loads iq3xxs_grid[256] (1 KB) into work-group SLM once per work-group (zero global LUT traffic).
// 2. Uses 4 warps/work-group (MMV_Y=4) to amortize SLM fill and raise Xe2 occupancy.
// 3. When grouped (cnt > 1), decodes each IQ3_XXS sub-block ONCE and accumulates dp4a across all cnt tokens.

// GGML_SYCL_MOE_FAST_V2 bitmask (default 0):
//   bit 0 (1): IQ2/IQ3 SLM early-out on i02==-1 before SLM fill/barrier + ungrouped specialization (no grouped GRF arrays)
//   bit 1 (2): IQ4_NL SIMD16 + register-shuffle kvalues_iq4nl LUT + 2-row activation reuse
//   bit 2 (4): Q2_0 SIMD16 (4 lanes/block) + 2-row activation reuse + uint16 loads
static int ggml_sycl_moe_fast_v2_mask() {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_MOE_FAST_V2");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

// GGML_SYCL_MOE_NVFP4_FAST bitmask (default 0):
//   bit 0 (1): Dedicated SIMD16 2-row NVFP4 MoE kernel with SLM block_q8_1 cache & aligned 32-bit loads
//   bit 1 (2): Multi-token grouped unpack-once path (unpacks NVFP4 weights/scales once across co-active tokens)
static int ggml_sycl_moe_nvfp4_fast_mask() {
    static const int v = []() {
        const char * e = std::getenv("GGML_SYCL_MOE_NVFP4_FAST");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

static void launch_mul_mat_vec_q_moe_nvfp4_fast(
    const void * vx_base, const void * vy_base, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride,
    const bool grouped) {
    constexpr int SG = 16;
    static const int s_mmv_y = std::max(2, std::min(16, ggml_sycl_get_env("GGML_SYCL_MOE_NVFP4_Y", 8)));
    const int MMV_Y = s_mmv_y;
    const int rows_per_wg = MMV_Y * 2;
    const int block_num_y = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int blocks_per_row = ncols / QK_NVFP4;
    const int n_q8 = ncols / QK8_1;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);

    static bool logged_nvfp4 = false;
    if (!logged_nvfp4) {
        logged_nvfp4 = true;
        GGML_LOG_INFO("[sycl-moe-nvfp4-fast] active (mask=%d, MMV_Y=%d, ncols=%d, nrows=%d, grouped=%d)\n",
                      ggml_sycl_moe_nvfp4_fast_mask(), MMV_Y, ncols, nrows, grouped ? 1 : 0);
    }

    const bool use_grouped = grouped && ((ggml_sycl_moe_nvfp4_fast_mask() & 2) != 0) &&
                             n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16;

    if (!use_grouped && n_q8 <= 256) {
        // Single-token / ungrouped SLM-cached activation + 2-row SIMD16 path
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<block_q8_1, 1> sY(sycl::range<1>((size_t) n_q8), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
                    const int tok_idx    = item.get_group(0);
                    const int expert_idx = item.get_group(1);
                    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
                    const int row0       = (item.get_group(2) * MMV_Y + item.get_local_id(1)) * 2;
                    const bool has_row0  = row0 < nrows;
                    const bool has_row1  = (row0 + 1) < nrows;
                    const int lane       = item.get_local_id(2);

                    // Uniform across WG: early-out skipped expert slot before SLM fill/barrier
                    if (i02 == -1) {
                        if (lane == 0 && has_row0) {
                            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                            dst[row0] = 0.0f;
                            if (has_row1) {
                                dst[row0 + 1] = 0.0f;
                            }
                        }
                        return;
                    }

                    const block_q8_1 * y_glob = (const block_q8_1 *) ((const char *) vy_base +
                        (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    const int tid = item.get_local_id(1) * SG + lane;
                    const int wg_threads = MMV_Y * SG;
                    for (int idx = tid; idx < n_q8; idx += wg_threads) {
                        sY[idx] = y_glob[idx];
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (!has_row0) {
                        return;
                    }

                    const block_nvfp4 * x = (const block_nvfp4 *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
                    const int blk_in_sg = lane >> 2;      // 0..3 (4 NVFP4 blocks = 256 weights/step)
                    const int sub       = lane & 3;       // 0..3 (16 weights per lane)
                    const int is_hi     = sub >> 1;       // 0 or 1 (which block_q8_1 of pair)
                    const int i8        = (sub & 1) << 2; // 0 or 4 ints inside block_q8_1::qs

                    float acc0 = 0.0f;
                    float acc1 = 0.0f;
                    const block_nvfp4 * row0_ptr = x + (size_t) row0 * blocks_per_row;
                    const block_nvfp4 * row1_ptr = row0_ptr + blocks_per_row;
                    auto sg = item.get_sub_group();
                    const int d_src_lane = lane & ~3;

                    for (int ib = blk_in_sg; ib < blocks_per_row; ib += 4) {
                        const block_q8_1 & yblk = sY[2 * ib + is_hi];
                        const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                        const int32_t u0 = q8[0];
                        const int32_t u1 = q8[1];
                        const int32_t u2 = q8[2];
                        const int32_t u3 = q8[3];
                        const float   yd = (float) yblk.ds[0];

                        {
                            const block_nvfp4 * b0 = &row0_ptr[ib];
                            const uint32_t d4_0 = (sub == 0) ? *(const uint32_t *) b0->d : 0u;
                            const uint32_t d4_b = sycl::select_from_group(sg, d4_0, d_src_lane);
                            const int32_t * qs32 = (const int32_t *) b0->qs;
                            const sycl::int2 v0 = get_int_from_mxfp4(qs32[2 * sub + 0]);
                            const sycl::int2 v1 = get_int_from_mxfp4(qs32[2 * sub + 1]);
                            int sumi = ggml_sycl_dp4a(v0.x(), u0, 0);
                            sumi     = ggml_sycl_dp4a(v0.y(), u2, sumi);
                            sumi     = ggml_sycl_dp4a(v1.x(), u1, sumi);
                            sumi     = ggml_sycl_dp4a(v1.y(), u3, sumi);
                            const float d = ggml_sycl_ue4m3_to_fp32((uint8_t) ((d4_b >> (sub * 8)) & 0xFFu)) * yd;
                            acc0 += d * (float) sumi;
                        }
                        if (has_row1) {
                            const block_nvfp4 * b1 = &row1_ptr[ib];
                            const uint32_t d4_1 = (sub == 0) ? *(const uint32_t *) b1->d : 0u;
                            const uint32_t d4_b = sycl::select_from_group(sg, d4_1, d_src_lane);
                            const int32_t * qs32 = (const int32_t *) b1->qs;
                            const sycl::int2 v0 = get_int_from_mxfp4(qs32[2 * sub + 0]);
                            const sycl::int2 v1 = get_int_from_mxfp4(qs32[2 * sub + 1]);
                            int sumi = ggml_sycl_dp4a(v0.x(), u0, 0);
                            sumi     = ggml_sycl_dp4a(v0.y(), u2, sumi);
                            sumi     = ggml_sycl_dp4a(v1.x(), u1, sumi);
                            sumi     = ggml_sycl_dp4a(v1.y(), u3, sumi);
                            const float d = ggml_sycl_ue4m3_to_fp32((uint8_t) ((d4_b >> (sub * 8)) & 0xFFu)) * yd;
                            acc1 += d * (float) sumi;
                        }
                    }
                    const float sum0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) : 0.0f;
                    if (lane == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row0] = sum0;
                        if (has_row1) {
                            dst[row0 + 1] = sum1;
                        }
                    }
                });
        });
        return;
    }

    // Grouped multi-token unpack-once (or large ncols > 8192) SIMD16 2-row path
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
            const int tok_idx    = item.get_group(0);
            const int expert_idx = item.get_group(1);
            const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
            const int row0       = (item.get_group(2) * MMV_Y + item.get_local_id(1)) * 2;
            if (row0 >= nrows) {
                return;
            }
            const bool has_row1 = (row0 + 1) < nrows;
            const int lane = item.get_local_id(2);

            if (i02 == -1) {
                if (lane == 0) {
                    float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                    dst[row0] = 0.0f;
                    if (has_row1) {
                        dst[row0 + 1] = 0.0f;
                    }
                }
                return;
            }

            uint8_t m_tok[MMID_GROUP_MAX_TOK];
            uint8_t m_slot[MMID_GROUP_MAX_TOK];
            int cnt = 1;
            m_tok[0]  = (uint8_t) tok_idx;
            m_slot[0] = (uint8_t) expert_idx;
            if (use_grouped) {
                if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                        tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
                    return;
                }
            }

            const block_nvfp4 * x = (const block_nvfp4 *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
            const block_nvfp4 * row0_ptr = x + (size_t) row0 * blocks_per_row;
            const block_nvfp4 * row1_ptr = row0_ptr + blocks_per_row;
            const int blk_in_sg = lane >> 2;
            const int sub       = lane & 3;
            const int is_hi     = sub >> 1;
            const int i8        = (sub & 1) << 2;

            float acc0[MMID_GROUP_MAX_TOK] = {};
            float acc1[MMID_GROUP_MAX_TOK] = {};

            for (int ib = blk_in_sg; ib < blocks_per_row; ib += 4) {
                // Unpack NVFP4 weights & UE4M3 scale ONCE across all cnt co-active tokens
                const block_nvfp4 * b0 = &row0_ptr[ib];
                const int32_t * qs32_0 = (const int32_t *) b0->qs;
                const sycl::int2 v0_0 = get_int_from_mxfp4(qs32_0[2 * sub + 0]);
                const sycl::int2 v1_0 = get_int_from_mxfp4(qs32_0[2 * sub + 1]);
                const float dw0 = ggml_sycl_ue4m3_to_fp32(b0->d[sub]);

                sycl::int2 v0_1{0, 0}, v1_1{0, 0};
                float dw1 = 0.0f;
                if (has_row1) {
                    const block_nvfp4 * b1 = &row1_ptr[ib];
                    const int32_t * qs32_1 = (const int32_t *) b1->qs;
                    v0_1 = get_int_from_mxfp4(qs32_1[2 * sub + 0]);
                    v1_1 = get_int_from_mxfp4(qs32_1[2 * sub + 1]);
                    dw1  = ggml_sycl_ue4m3_to_fp32(b1->d[sub]);
                }

                for (int c = 0; c < cnt; ++c) {
                    const block_q8_1 * yc = (const block_q8_1 *) ((const char *) vy_base +
                        (size_t) m_tok[c] * src1_token_stride + (size_t) m_slot[c] * src1_row_stride);
                    const block_q8_1 & yblk = yc[2 * ib + is_hi];
                    const int32_t * q8 = (const int32_t *) yblk.qs + i8;
                    const int32_t u0 = q8[0];
                    const int32_t u1 = q8[1];
                    const int32_t u2 = q8[2];
                    const int32_t u3 = q8[3];
                    const float   yd = (float) yblk.ds[0];

                    int s0 = ggml_sycl_dp4a(v0_0.x(), u0, 0);
                    s0     = ggml_sycl_dp4a(v0_0.y(), u2, s0);
                    s0     = ggml_sycl_dp4a(v1_0.x(), u1, s0);
                    s0     = ggml_sycl_dp4a(v1_0.y(), u3, s0);
                    acc0[c] += (dw0 * yd) * (float) s0;

                    if (has_row1) {
                        int s1 = ggml_sycl_dp4a(v0_1.x(), u0, 0);
                        s1     = ggml_sycl_dp4a(v0_1.y(), u2, s1);
                        s1     = ggml_sycl_dp4a(v1_1.x(), u1, s1);
                        s1     = ggml_sycl_dp4a(v1_1.y(), u3, s1);
                        acc1[c] += (dw1 * yd) * (float) s1;
                    }
                }
            }

            auto sg = item.get_sub_group();
            for (int c = 0; c < cnt; ++c) {
                const float sum0 = sycl::reduce_over_group(sg, acc0[c], sycl::plus<float>());
                const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1[c], sycl::plus<float>()) : 0.0f;
                if (lane == 0) {
                    float * dst_c = (float *) ((char *) dst_base +
                        (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
                    dst_c[row0] = sum0;
                    if (has_row1) {
                        dst_c[row0 + 1] = sum1;
                    }
                }
            }
        });
}

static void launch_mul_mat_vec_q_moe_iq4_nl_fast(
    const void * vx_base, const void * vy_base, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride) {
    constexpr int SG = 16;
    constexpr int MMV_Y = 4; // 4 SIMD16 subgroups * 2 rows = 8 rows/WG
    const int rows_per_wg = MMV_Y * 2;
    const int block_num_y = (nrows + rows_per_wg - 1) / rows_per_wg;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);
    const int blocks_per_row = ncols / QK4_NL;

    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
            const int tok_idx    = item.get_group(0);
            const int expert_idx = item.get_group(1);
            const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
            const int row0       = (item.get_group(2) * MMV_Y + item.get_local_id(1)) * 2;
            if (row0 >= nrows) {
                return;
            }
            const bool has_row1 = (row0 + 1) < nrows;
            const int lane = item.get_local_id(2);

            if (i02 == -1) {
                if (lane == 0) {
                    float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                    dst[row0] = 0.0f;
                    if (has_row1) {
                        dst[row0 + 1] = 0.0f;
                    }
                }
                return;
            }

            auto sg = item.get_sub_group();
            const uint32_t lut_lane = (uint32_t) (uint8_t) kvalues_iq4nl[lane];
            auto lut4 = [&](uint32_t nibs) -> int {
                const uint32_t b0 = sycl::select_from_group(sg, lut_lane, (nibs >>  0) & 0xfu);
                const uint32_t b1 = sycl::select_from_group(sg, lut_lane, (nibs >>  8) & 0xfu);
                const uint32_t b2 = sycl::select_from_group(sg, lut_lane, (nibs >> 16) & 0xfu);
                const uint32_t b3 = sycl::select_from_group(sg, lut_lane, (nibs >> 24) & 0xfu);
                return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            };

            const block_iq4_nl * x = (const block_iq4_nl *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
            const block_q8_1 *   y = (const block_q8_1 *)   ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);

            const int blk_in_sg = lane >> 2; // 0..3
            const int iqs       = lane & 3;  // 0..3

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int i = blk_in_sg; i < blocks_per_row; i += 4) {
                const int32_t * q8 = (const int32_t *) y[i].qs + iqs;
                const int32_t y_lo = q8[0];
                const int32_t y_hi = q8[4];
                const float   yd   = (float) y[i].ds[0];

                {
                    const block_iq4_nl * b0 = &x[row0 * blocks_per_row + i];
                    const uint16_t * q4 = (const uint16_t *) b0->qs + 2 * iqs;
                    const uint32_t aux = (uint32_t) q4[0] | ((uint32_t) q4[1] << 16);
                    int s = dpct::dp4a(lut4(aux), y_lo, 0);
                    s = dpct::dp4a(lut4(aux >> 4), y_hi, s);
                    acc0 += ((float) b0->d * yd) * (float) s;
                }
                if (has_row1) {
                    const block_iq4_nl * b1 = &x[(row0 + 1) * blocks_per_row + i];
                    const uint16_t * q4 = (const uint16_t *) b1->qs + 2 * iqs;
                    const uint32_t aux = (uint32_t) q4[0] | ((uint32_t) q4[1] << 16);
                    int s = dpct::dp4a(lut4(aux), y_lo, 0);
                    s = dpct::dp4a(lut4(aux >> 4), y_hi, s);
                    acc1 += ((float) b1->d * yd) * (float) s;
                }
            }

            const float sum0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) : 0.0f;
            if (lane == 0) {
                float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                dst[row0] = sum0;
                if (has_row1) {
                    dst[row0 + 1] = sum1;
                }
            }
        });
}

static void launch_mul_mat_vec_q_moe_q2_0_fast(
    const void * vx_base, const void * vy_base, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride) {
    constexpr int SG = 16;
    constexpr int MMV_Y = 4; // 4 SIMD16 subgroups * 2 rows = 8 rows/WG
    const int rows_per_wg = MMV_Y * 2;
    const int block_num_y = (nrows + rows_per_wg - 1) / rows_per_wg;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y, SG);
    const int blocks_per_row = ncols / QK2_0;

    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
            const int tok_idx    = item.get_group(0);
            const int expert_idx = item.get_group(1);
            const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
            const int row0       = (item.get_group(2) * MMV_Y + item.get_local_id(1)) * 2;
            if (row0 >= nrows) {
                return;
            }
            const bool has_row1 = (row0 + 1) < nrows;
            const int lane = item.get_local_id(2);

            if (i02 == -1) {
                if (lane == 0) {
                    float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                    dst[row0] = 0.0f;
                    if (has_row1) {
                        dst[row0 + 1] = 0.0f;
                    }
                }
                return;
            }

            auto unpack_q2 = [](uint32_t q) -> int {
                return (int) ((q & 3u) | (((q >> 2) & 3u) << 8) | (((q >> 4) & 3u) << 16) | (((q >> 6) & 3u) << 24));
            };

            const block_q2_0 * x = (const block_q2_0 *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
            const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);

            const int blk_in_sg = lane >> 2; // 0..3
            const int sub       = lane & 3;  // 0..3
            const int half_idx  = sub >> 1;  // 0 or 1
            const int iqs       = sub & 1;   // 0 or 1

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int i = blk_in_sg; i < blocks_per_row; i += 4) {
                const block_q8_1 & yblk = y[i * 2 + half_idx];
                const int32_t * q8 = (const int32_t *) yblk.qs + 4 * iqs;
                const int32_t u0 = q8[0];
                const int32_t u1 = q8[1];
                const int32_t u2 = q8[2];
                const int32_t u3 = q8[3];
                const sycl::float2 ds8f = yblk.ds.convert<float, sycl::rounding_mode::automatic>();
                const float half_y = 0.5f * ds8f.y();

                {
                    const block_q2_0 * b0 = &x[row0 * blocks_per_row + i];
                    const uint16_t * qs16 = (const uint16_t *) b0->qs + 2 * sub;
                    const uint32_t v = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
                    int sumi = dpct::dp4a(unpack_q2(v >> 0), u0, 0);
                    sumi = dpct::dp4a(unpack_q2(v >> 8), u1, sumi);
                    sumi = dpct::dp4a(unpack_q2(v >> 16), u2, sumi);
                    sumi = dpct::dp4a(unpack_q2(v >> 24), u3, sumi);
                    acc0 += (float) b0->d * (sumi * ds8f.x() - half_y);
                }
                if (has_row1) {
                    const block_q2_0 * b1 = &x[(row0 + 1) * blocks_per_row + i];
                    const uint16_t * qs16 = (const uint16_t *) b1->qs + 2 * sub;
                    const uint32_t v = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
                    int sumi = dpct::dp4a(unpack_q2(v >> 0), u0, 0);
                    sumi = dpct::dp4a(unpack_q2(v >> 8), u1, sumi);
                    sumi = dpct::dp4a(unpack_q2(v >> 16), u2, sumi);
                    sumi = dpct::dp4a(unpack_q2(v >> 24), u3, sumi);
                    acc1 += (float) b1->d * (sumi * ds8f.x() - half_y);
                }
            }

            auto sg = item.get_sub_group();
            const float sum0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float sum1 = has_row1 ? sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) : 0.0f;
            if (lane == 0) {
                float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                dst[row0] = sum0;
                if (has_row1) {
                    dst[row0 + 1] = sum1;
                }
            }
        });
}

static void launch_mul_mat_vec_q_moe_iq3_xxs_slm(
    const void * vx_base, const void * vy_base, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride,
    const bool grouped) {
    static const int s_mmv_y_iq3 = std::max(1, std::min(32, ggml_sycl_get_env("GGML_SYCL_MOE_IQ_SLM_Y", 4)));
    const int MMV_Y_IQ3 = s_mmv_y_iq3;
    const int block_num_y = (nrows + MMV_Y_IQ3 - 1) / MMV_Y_IQ3;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y_IQ3, WARP_SIZE);
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[sycl-moe-iq3-slm] IQ3_XXS SLM codebook MoE MMVQ active (mmv_y=%d, warp=%d, grouped=%d)\n",
            MMV_Y_IQ3, WARP_SIZE, grouped ? 1 : 0);
    }
    static const int s_iq_simd16 = []() {
        const char * e = std::getenv("GGML_SYCL_MOE_IQ_SIMD16");
        return e ? std::atoi(e) : 0;
    }();
    if (!grouped && (s_iq_simd16 & 3) != 0) {
        constexpr int SG = 16;
        constexpr int MMV_Y = 8;
        const bool two_row = (s_iq_simd16 & 2) != 0;
        const int rows_per_wg = two_row ? (MMV_Y * 2) : MMV_Y;
        const int bny = (nrows + rows_per_wg - 1) / rows_per_wg;
        const sycl::range<3> bn((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) bny);
        const sycl::range<3> bd(1, (unsigned) MMV_Y, SG);
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint32_t, 1> grid_slm(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(bn * bd, bd),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(SG)]] {
                    const int tok_idx    = item_ct1.get_group(0);
                    const int expert_idx = item_ct1.get_group(1);
                    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
                    const int sg_id      = item_ct1.get_local_id(1);
                    const int lane       = item_ct1.get_local_id(2);
                    const int row0       = two_row ? (item_ct1.get_group(2) * MMV_Y + sg_id) * 2
                                                   : (item_ct1.get_group(2) * MMV_Y + sg_id);
                    if (i02 == -1) {
                        if (lane == 0 && row0 < nrows) {
                            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                            dst[row0] = 0.0f;
                            if (two_row && (row0 + 1) < nrows) {
                                dst[row0 + 1] = 0.0f;
                            }
                        }
                        return;
                    }
                    const int lid = sg_id * SG + lane;
                    for (int k = lid; k < 256; k += MMV_Y * SG) {
                        grid_slm[k] = iq3xxs_grid[k];
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    if (row0 >= nrows) {
                        return;
                    }
                    const bool has_row1 = two_row && (row0 + 1) < nrows;
                    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                    const int blocks_per_row = ncols / QK_K;
                    constexpr int qi = QI3_XXS / 2;
                    constexpr int vdr = VDR_IQ3_XXS_Q8_1_MMVQ;
                    constexpr int lanes_per_blk = qi / vdr;
                    constexpr int blocks_per_sg = SG / lanes_per_blk;
                    const block_iq3_xxs * x = (const block_iq3_xxs *) vx;
                    const uint32_t * slm_ptr = grid_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    const int blk_in_sg = lane / lanes_per_blk;
                    const int iqs       = vdr * (lane % lanes_per_blk);
                    float tmp0 = 0.0f;
                    float tmp1 = 0.0f;
                    for (int i = blk_in_sg; i < blocks_per_row; i += blocks_per_sg) {
                        const int iby = i * (QK_K / QK8_1);
                        tmp0 += vec_dot_iq3_xxs_q8_1(&x[row0 * blocks_per_row + i], &y[iby], iqs, slm_ptr);
                        if (has_row1) {
                            tmp1 += vec_dot_iq3_xxs_q8_1(&x[(row0 + 1) * blocks_per_row + i], &y[iby], iqs, slm_ptr);
                        }
                    }
                    auto sg = item_ct1.get_sub_group();
                    tmp0 = sycl::reduce_over_group(sg, tmp0, sycl::plus<float>());
                    if (has_row1) {
                        tmp1 = sycl::reduce_over_group(sg, tmp1, sycl::plus<float>());
                    }
                    if (lane == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row0] = tmp0;
                        if (has_row1) {
                            dst[row0 + 1] = tmp1;
                        }
                    }
                });
        });
        return;
    }
    if (!grouped && (ggml_sycl_moe_fast_v2_mask() & 1) != 0) {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint32_t, 1> grid_slm(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int tok_idx    = item_ct1.get_group(0);
                    const int expert_idx = item_ct1.get_group(1);
                    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
                    if (i02 == -1) {
                        const int row = item_ct1.get_group(2) * MMV_Y_IQ3 + item_ct1.get_local_id(1);
                        if (row < nrows && item_ct1.get_local_id(2) == 0) {
                            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                            dst[row] = 0.0f;
                        }
                        return;
                    }
                    const int lid = (int) (item_ct1.get_local_id(1) * WARP_SIZE + item_ct1.get_local_id(2));
                    const int lsize = MMV_Y_IQ3 * WARP_SIZE;
                    for (int k = lid; k < 256; k += lsize) {
                        grid_slm[k] = iq3xxs_grid[k];
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    const int row = item_ct1.get_group(2) * MMV_Y_IQ3 + item_ct1.get_local_id(1);
                    if (row >= nrows) {
                        return;
                    }
                    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                    const int blocks_per_row = ncols / QK_K;
                    constexpr int qi = QI3_XXS / 2;
                    constexpr int vdr = VDR_IQ3_XXS_Q8_1_MMVQ;
                    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;
                    const block_iq3_xxs * x = (const block_iq3_xxs *) vx;
                    const uint32_t * slm_ptr = grid_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    float tmp = 0.0f;
                    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                        const int ibx = row * blocks_per_row + i;
                        const int iby = i * (QK_K / QK8_1);
                        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                            tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, slm_ptr);
                        }
                    }
                    tmp = sycl::reduce_over_group(item_ct1.get_sub_group(), tmp, sycl::plus<float>());
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = tmp;
                    }
                });
        });
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> grid_slm(sycl::range<1>(256), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                // Cooperatively fill 256-entry iq3xxs_grid into SLM BEFORE any early return (no barrier divergence)
                const int lid = (int) (item_ct1.get_local_id(1) * WARP_SIZE + item_ct1.get_local_id(2));
                const int lsize = MMV_Y_IQ3 * WARP_SIZE;
                for (int k = lid; k < 256; k += lsize) {
                    grid_slm[k] = iq3xxs_grid[k];
                }
                item_ct1.barrier(sycl::access::fence_space::local_space);

                const int tok_idx    = item_ct1.get_group(0);
                const int expert_idx = item_ct1.get_group(1);
                const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

                const int row = item_ct1.get_group(2) * MMV_Y_IQ3 + item_ct1.get_local_id(1);
                if (row >= nrows) {
                    return;
                }

                if (i02 == -1) {
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = 0.0f;
                    }
                    return;
                }

                uint8_t m_tok[MMID_GROUP_MAX_TOK];
                uint8_t m_slot[MMID_GROUP_MAX_TOK];
                int cnt = 1;
                m_tok[0]  = (uint8_t) tok_idx;
                m_slot[0] = (uint8_t) expert_idx;

                if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
                    if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                            tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
                        return;
                    }
                }

                const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                const int blocks_per_row = ncols / QK_K;
                constexpr int qi = QI3_XXS / 2;
                constexpr int vdr = VDR_IQ3_XXS_Q8_1_MMVQ;
                constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;
                const block_iq3_xxs * x = (const block_iq3_xxs *) vx;
                const uint32_t * slm_ptr = grid_slm.get_multi_ptr<sycl::access::decorated::no>().get();

                if (cnt == 1) {
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    float tmp = 0.0f;
                    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                        const int ibx = row * blocks_per_row + i;
                        const int iby = i * (QK_K / QK8_1);
                        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                            tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, slm_ptr);
                        }
                    }
#pragma unroll
                    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
                    }
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = tmp;
                    }
                    return;
                }

                // Multi-token grouped path: decode IQ3_XXS weight sub-block ONCE from SLM and dot against all cnt tokens
                float tmp[MMID_GROUP_MAX_TOK] = {};
                for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                    const int ibx = row * blocks_per_row + i;
                    const int iby = i * (QK_K / QK8_1);
                    const block_iq3_xxs * bq2 = &x[ibx];
                    const float bd = (float) bq2->d;
                    for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                        const int ib32 = (int) (elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr)));
                        const uint8_t  * q3  = bq2->qs + 8 * ib32;
                        const uint16_t * gas = (const uint16_t *) (bq2->qs + QK_K / 4) + 2 * ib32;
                        uint32_t aux32 = gas[0] | (gas[1] << 16);
                        int gl[4], gh[4];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t grid1 = slm_ptr[q3[2 * l + 0]];
                            const uint32_t grid2 = slm_ptr[q3[2 * l + 1]];
                            const uint32_t sign_bits = iq_sign_bits(aux32);
                            const uint32_t signs0 = iq_sign_mask(sign_bits);
                            const uint32_t signs1 = iq_sign_mask(sign_bits >> 4);
                            gl[l] = (int) ((grid1 ^ signs0) + (signs0 & 0x01010101));
                            gh[l] = (int) ((grid2 ^ signs1) + (signs1 & 0x01010101));
                            aux32 >>= 7;
                        }
                        const float d_base = bd * (0.5f + aux32) * 0.5f;
                        for (int c = 0; c < cnt; ++c) {
                            const block_q8_1 * yc = (const block_q8_1 *) ((const char *) vy_base +
                                (size_t) m_tok[c] * src1_token_stride + (size_t) m_slot[c] * src1_row_stride);
                            const int8_t * q8 = yc[iby + ib32].qs;
                            int sumi = 0;
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi = dpct::dp4a(gl[l], *((const int *) q8 + 2 * l + 0), sumi);
                                sumi = dpct::dp4a(gh[l], *((const int *) q8 + 2 * l + 1), sumi);
                            }
                            tmp[c] += (d_base * yc[iby + ib32].ds[0]) * sumi;
                        }
                    }
                }
                for (int c = 0; c < cnt; ++c) {
                    float s = tmp[c];
#pragma unroll
                    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                        s += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), s, mask);
                    }
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst_c = (float *) ((char *) dst_base +
                            (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
                        dst_c[row] = s;
                    }
                }
            });
    });
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens = 1, const size_t ids_token_stride = 0,
    const size_t dst_token_stride = 0, const size_t src1_token_stride = 0,
    const bool grouped = false) {
    static const int moe_mmv_y = std::max(1, std::min(32, ggml_sycl_get_env("GGML_SYCL_MOE_MMV_Y", GGML_SYCL_MMV_Y)));
    static bool logged_mmv_y = false;
    if (!logged_mmv_y && moe_mmv_y != GGML_SYCL_MMV_Y) {
        logged_mmv_y = true;
        GGML_LOG_INFO("[sycl-moe-mmvy] MoE MMVQ active (mmv_y=%d, warp=%d)\n", moe_mmv_y, WARP_SIZE);
    }
    const int            block_num_y = (nrows + moe_mmv_y - 1) / moe_mmv_y;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) moe_mmv_y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    n_tokens, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride,
                    ids_token_stride, dst_token_stride, src1_token_stride, grouped, item);
            });
    });
}

static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_slm(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs, const uint64_t * slm) {
    return vec_dot_iq2_xxs_q8_1(vbq, bq8_1, iqs, slm, nullptr, nullptr);
}
static __dpct_inline__ float vec_dot_iq2_xs_q8_1_slm(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs, const uint64_t * slm) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, slm);
}
static __dpct_inline__ float vec_dot_iq2_s_q8_1_slm(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs, const uint64_t * slm) {
    return vec_dot_iq2_s_q8_1_grid(vbq, bq8_1, iqs, slm);
}
static __dpct_inline__ float vec_dot_iq3_s_q8_1_slm(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs, const uint32_t * slm) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, slm);
}

// Generic SLM codebook MoE MMVQ kernel for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S:
// Cooperatively loads the LUT into work-group SLM (2..8 KiB) with MMV_Y=4 warps/WG to raise Xe2 occupancy
// and eliminate global LUT traffic on all 96 Flash-Next gate/up expert tensors.
struct iq2xxs_grid_loader { static inline uint64_t load(int k) { return iq2xxs_grid[k]; } };
struct iq2xs_grid_loader  { static inline uint64_t load(int k) { return iq2xs_grid[k]; } };
struct iq2s_grid_loader   { static inline uint64_t load(int k) { return iq2s_grid[k]; } };
struct iq3s_grid_loader   { static inline uint32_t load(int k) { return iq3s_grid[k]; } };

template <typename GridLoader, typename GridT, int GridN, int qi, typename block_q_t, int vdr,
          float (*vec_dot_slm)(const void * __restrict__, const block_q8_1 * __restrict__, const int &, const GridT *)>
static void launch_mul_mat_vec_q_moe_iq_slm(
    const void * vx_base, const void * vy_base, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride,
    const bool grouped) {
    static const int s_mmv_y_iq = std::max(1, std::min(32, ggml_sycl_get_env("GGML_SYCL_MOE_IQ_SLM_Y", 4)));
    const int MMV_Y_IQ = s_mmv_y_iq;
    const int block_num_y = (nrows + MMV_Y_IQ - 1) / MMV_Y_IQ;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) MMV_Y_IQ, WARP_SIZE);
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[sycl-moe-iq-slm] IQ2/IQ3 SLM codebook MoE MMVQ active (mmv_y=%d, warp=%d, grid_bytes=%zu)\n",
            MMV_Y_IQ, WARP_SIZE, (size_t) GridN * sizeof(GridT));
    }
    static const int s_iq_simd16 = []() {
        const char * e = std::getenv("GGML_SYCL_MOE_IQ_SIMD16");
        return e ? std::atoi(e) : 0;
    }();
    if (!grouped && (s_iq_simd16 & 3) != 0) {
        constexpr int SG = 16;
        constexpr int MMV_Y = 8;
        const bool two_row = (s_iq_simd16 & 2) != 0;
        const int rows_per_wg = two_row ? (MMV_Y * 2) : MMV_Y;
        const int bny = (nrows + rows_per_wg - 1) / rows_per_wg;
        const sycl::range<3> bn((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) bny);
        const sycl::range<3> bd(1, (unsigned) MMV_Y, SG);
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<GridT, 1> grid_slm(sycl::range<1>(GridN), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(bn * bd, bd),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(SG)]] {
                    const int tok_idx    = item_ct1.get_group(0);
                    const int expert_idx = item_ct1.get_group(1);
                    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
                    const int sg_id      = item_ct1.get_local_id(1);
                    const int lane       = item_ct1.get_local_id(2);
                    const int row0       = two_row ? (item_ct1.get_group(2) * MMV_Y + sg_id) * 2
                                                   : (item_ct1.get_group(2) * MMV_Y + sg_id);
                    if (i02 == -1) {
                        if (lane == 0 && row0 < nrows) {
                            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                            dst[row0] = 0.0f;
                            if (two_row && (row0 + 1) < nrows) {
                                dst[row0 + 1] = 0.0f;
                            }
                        }
                        return;
                    }
                    const int lid = sg_id * SG + lane;
                    for (int k = lid; k < GridN; k += MMV_Y * SG) {
                        grid_slm[k] = GridLoader::load(k);
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    if (row0 >= nrows) {
                        return;
                    }
                    const bool has_row1 = two_row && (row0 + 1) < nrows;
                    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                    const int blocks_per_row = ncols / QK_K;
                    constexpr int lanes_per_blk = qi / vdr;
                    constexpr int blocks_per_sg = SG / lanes_per_blk;
                    const block_q_t * x = (const block_q_t *) vx;
                    const GridT * slm_ptr = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    const int blk_in_sg = lane / lanes_per_blk;
                    const int iqs       = vdr * (lane % lanes_per_blk);
                    float tmp0 = 0.0f;
                    float tmp1 = 0.0f;
                    for (int i = blk_in_sg; i < blocks_per_row; i += blocks_per_sg) {
                        const int iby = i * (QK_K / QK8_1);
                        tmp0 += vec_dot_slm(&x[row0 * blocks_per_row + i], &y[iby], iqs, slm_ptr);
                        if (has_row1) {
                            tmp1 += vec_dot_slm(&x[(row0 + 1) * blocks_per_row + i], &y[iby], iqs, slm_ptr);
                        }
                    }
                    auto sg = item_ct1.get_sub_group();
                    tmp0 = sycl::reduce_over_group(sg, tmp0, sycl::plus<float>());
                    if (has_row1) {
                        tmp1 = sycl::reduce_over_group(sg, tmp1, sycl::plus<float>());
                    }
                    if (lane == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row0] = tmp0;
                        if (has_row1) {
                            dst[row0 + 1] = tmp1;
                        }
                    }
                });
        });
        return;
    }
    if (!grouped && (ggml_sycl_moe_fast_v2_mask() & 1) != 0) {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<GridT, 1> grid_slm(sycl::range<1>(GridN), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int tok_idx    = item_ct1.get_group(0);
                    const int expert_idx = item_ct1.get_group(1);
                    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));
                    if (i02 == -1) {
                        const int row = item_ct1.get_group(2) * MMV_Y_IQ + item_ct1.get_local_id(1);
                        if (row < nrows && item_ct1.get_local_id(2) == 0) {
                            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                            dst[row] = 0.0f;
                        }
                        return;
                    }
                    const int lid = (int) (item_ct1.get_local_id(1) * WARP_SIZE + item_ct1.get_local_id(2));
                    const int lsize = MMV_Y_IQ * WARP_SIZE;
                    for (int k = lid; k < GridN; k += lsize) {
                        grid_slm[k] = GridLoader::load(k);
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    const int row = item_ct1.get_group(2) * MMV_Y_IQ + item_ct1.get_local_id(1);
                    if (row >= nrows) {
                        return;
                    }
                    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                    const int blocks_per_row = ncols / QK_K;
                    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;
                    const block_q_t * x = (const block_q_t *) vx;
                    const GridT * slm_ptr = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    float tmp = 0.0f;
                    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                        const int ibx = row * blocks_per_row + i;
                        const int iby = i * (QK_K / QK8_1);
                        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                            tmp += vec_dot_slm(&x[ibx], &y[iby], iqs, slm_ptr);
                        }
                    }
                    tmp = sycl::reduce_over_group(item_ct1.get_sub_group(), tmp, sycl::plus<float>());
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = tmp;
                    }
                });
        });
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<GridT, 1> grid_slm(sycl::range<1>(GridN), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int lid = (int) (item_ct1.get_local_id(1) * WARP_SIZE + item_ct1.get_local_id(2));
                const int lsize = MMV_Y_IQ * WARP_SIZE;
                for (int k = lid; k < GridN; k += lsize) {
                    grid_slm[k] = GridLoader::load(k);
                }
                item_ct1.barrier(sycl::access::fence_space::local_space);

                const int tok_idx    = item_ct1.get_group(0);
                const int expert_idx = item_ct1.get_group(1);
                const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

                const int row = item_ct1.get_group(2) * MMV_Y_IQ + item_ct1.get_local_id(1);
                if (row >= nrows) {
                    return;
                }
                if (i02 == -1) {
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = 0.0f;
                    }
                    return;
                }

                uint8_t m_tok[MMID_GROUP_MAX_TOK];
                uint8_t m_slot[MMID_GROUP_MAX_TOK];
                int cnt = 1;
                m_tok[0]  = (uint8_t) tok_idx;
                m_slot[0] = (uint8_t) expert_idx;
                if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
                    if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                            tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
                        return;
                    }
                }

                const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                const int blocks_per_row = ncols / QK_K;
                constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;
                const block_q_t * x = (const block_q_t *) vx;
                const GridT * slm_ptr = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (cnt == 1) {
                    const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride);
                    float tmp = 0.0f;
                    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                        const int ibx = row * blocks_per_row + i;
                        const int iby = i * (QK_K / QK8_1);
                        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                            tmp += vec_dot_slm(&x[ibx], &y[iby], iqs, slm_ptr);
                        }
                    }
#pragma unroll
                    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
                    }
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
                        dst[row] = tmp;
                    }
                    return;
                }

                float tmp[MMID_GROUP_MAX_TOK] = {};
                for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
                    const int ibx = row * blocks_per_row + i;
                    const int iby = i * (QK_K / QK8_1);
                    const block_q_t * xb = &x[ibx];
                    for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                        const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                        for (int c = 0; c < cnt; ++c) {
                            const block_q8_1 * yc = (const block_q8_1 *) ((const char *) vy_base +
                                (size_t) m_tok[c] * src1_token_stride + (size_t) m_slot[c] * src1_row_stride);
                            tmp[c] += vec_dot_slm(xb, &yc[iby], iqs, slm_ptr);
                        }
                    }
                }
                for (int c = 0; c < cnt; ++c) {
                    float s = tmp[c];
#pragma unroll
                    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                        s += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), s, mask);
                    }
                    if (item_ct1.get_local_id(2) == 0) {
                        float * dst_c = (float *) ((char *) dst_base +
                            (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
                        dst_c[row] = s;
                    }
                }
            });
    });
}

static bool ggml_sycl_moe_iq_slm_enabled() {
    static const bool on = []() {
        if (const char * v = std::getenv("GGML_SYCL_MOE_IQ_SLM")) {
            return std::atoi(v) != 0;
        }
        if (const char * v = std::getenv("GGML_SYCL_MOE_IQ3_SLM")) {
            return std::atoi(v) != 0;
        }
        return false;
    }();
    return on;
}

bool ggml_sycl_mul_mat_vec_q_id_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:  // only ever reordered when GGML_SYCL_MOE_Q4_0_REORDER=1
        case GGML_TYPE_IQ3_S:    // only ever reordered when GGML_SYCL_MOE_IQ_REORDER=1
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             src1_row_stride,
    dpct::queue_ptr    stream,
    int                n_tokens,
    size_t             ids_token_stride,
    size_t             dst_token_stride,
    size_t             src1_token_stride,
    bool               grouped) {
    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
            launch_mul_mat_vec_q_moe<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q4_1:
            launch_mul_mat_vec_q_moe<QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_0:
            launch_mul_mat_vec_q_moe<QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_1:
            launch_mul_mat_vec_q_moe<QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q2_0:
            if (!grouped && (ggml_sycl_moe_fast_v2_mask() & 4) != 0) {
                launch_mul_mat_vec_q_moe_q2_0_fast(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride);
            } else {
                launch_mul_mat_vec_q_moe<QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe<QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe<QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_NVFP4:
            if ((ggml_sycl_moe_nvfp4_fast_mask() & 1) != 0) {
                launch_mul_mat_vec_q_moe_nvfp4_fast(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ2_XXS:
            if (ggml_sycl_moe_iq_slm_enabled()) {
                launch_mul_mat_vec_q_moe_iq_slm<iq2xxs_grid_loader, uint64_t, 256, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_slm>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ2_XS:
            if (ggml_sycl_moe_iq_slm_enabled()) {
                launch_mul_mat_vec_q_moe_iq_slm<iq2xs_grid_loader, uint64_t, 512, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_slm>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ2_S:
            if (ggml_sycl_moe_iq_slm_enabled()) {
                launch_mul_mat_vec_q_moe_iq_slm<iq2s_grid_loader, uint64_t, 1024, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1_slm>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ3_XXS: {
            static const bool use_slm = ggml_sycl_moe_iq_slm_enabled();
            if (use_slm) {
                launch_mul_mat_vec_q_moe_iq3_xxs_slm(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI3_XXS/2, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1_moe>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        }
        case GGML_TYPE_IQ3_S:
            if (ggml_sycl_moe_iq_slm_enabled()) {
                launch_mul_mat_vec_q_moe_iq_slm<iq3s_grid_loader, uint32_t, 512, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_slm>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            } else {
                launch_mul_mat_vec_q_moe<QK_K, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_adapter>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ1_S:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ1_M:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ4_NL:
            if (!grouped && (ggml_sycl_moe_fast_v2_mask() & 2) != 0) {
                launch_mul_mat_vec_q_moe_iq4_nl_fast(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride);
            } else {
                launch_mul_mat_vec_q_moe<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            }
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI4_XS/4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        default:
            return false;
    }
}

// Reorder (SoA) MoE expert GEMV with optional zero-host-sync multi-token expert grouping.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_reorder(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const int n_tokens, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    const size_t ids_token_stride, const size_t dst_token_stride,
    const size_t src1_token_stride,
    const bool grouped,
    const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int tok_idx    = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) { // skipped slot
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = 0.0f;
        }
        return;
    }

    uint8_t m_tok[MMID_GROUP_MAX_TOK];
    uint8_t m_slot[MMID_GROUP_MAX_TOK];
    int cnt = 1;
    m_tok[0]  = (uint8_t) tok_idx;
    m_slot[0] = (uint8_t) expert_idx;

    if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
        if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
            return;
        }
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    if (cnt == 1) {
        const char * vy  = (const char *) vy_base + (size_t) tok_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
        float partial_sum = 0.0f;
        for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
            const int ibx = row * blocks_per_row + i;
            const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
            const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
            const int           iby            = i * block_type::block_to_q8_1_ratio();
            const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
            const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));
#pragma unroll
            for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
                const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
                if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                    partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                } else {
                    partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                }
            }
        }
        float sum = partial_sum;
        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
            }
        } else {
            sum = sycl::reduce_over_group(sg, partial_sum, std::plus<>());
        }
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = sum;
        }
        return;
    }

    float partial_sum[MMID_GROUP_MAX_TOK] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;
        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        const int  iby       = i * block_type::block_to_q8_1_ratio();
#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            for (int c = 0; c < cnt; ++c) {
                const char * vy_c = (const char *) vy_base +
                    (size_t) m_tok[c] * src1_token_stride + (size_t) m_slot[c] * src1_row_stride;
                const int8_t *      q8_1_quant_ptr = (const int8_t *) vy_c + iby * QK8_1;
                const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) (vy_c + ncols + iby * sizeof(sycl::half2));
                if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                    partial_sum[c] += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                } else {
                    partial_sum[c] += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                }
            }
        }
    }
    for (int c = 0; c < cnt; ++c) {
        float sum = partial_sum[c];
        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
            }
        } else {
            sum = sycl::reduce_over_group(sg, sum, std::plus<>());
        }
        if (sg.leader()) {
            float * dst_c = (float *) ((char *) dst_base +
                (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
            dst_c[row] = sum;
        }
    }
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream,
    const int n_tokens = 1, const size_t ids_token_stride = 0,
    const size_t dst_token_stride = 0, const size_t src1_token_stride = 0,
    const bool grouped = false) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    n_tokens, n_experts_used,
                    expert_weight_stride, dst_row_stride, src1_row_stride,
                    ids_token_stride, dst_token_stride, src1_token_stride, grouped, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_reorder(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             src1_row_stride,
    dpct::queue_ptr    stream,
    int                n_tokens,
    size_t             ids_token_stride,
    size_t             dst_token_stride,
    size_t             src1_token_stride,
    bool               grouped) {
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q4_0:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        default:
            return false;
    }
}


// Fused MoE Gate+Up+SwiGLU/GeGLU kernel (plain layout) with optional zero-host-sync multi-token grouping.
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q_moe_glu(
    const void * __restrict__ vxg_base, const void * __restrict__ vxu_base,
    const void * __restrict__ vy_base, float * __restrict__ dst_base,
    const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const int n_tokens, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t ids_token_stride, const size_t dst_token_stride,
    const size_t src1_token_stride,
    const ggml_glu_op glu_op, const bool grouped,
    const sycl::nd_item<3> & item_ct1) {

    const int tok_idx    = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    if (i02 == -1) {
        if (item_ct1.get_local_id(2) == 0) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = 0.0f;
        }
        return;
    }

    uint8_t m_tok[MMID_GROUP_MAX_TOK];
    uint8_t m_slot[MMID_GROUP_MAX_TOK];
    int cnt = 1;
    m_tok[0]  = (uint8_t) tok_idx;
    m_slot[0] = (uint8_t) expert_idx;

    if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
        if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
            return;
        }
    }

    const block_q_t * xg = (const block_q_t *) ((const char *) vxg_base + (size_t) i02 * expert_weight_stride);
    const block_q_t * xu = (const block_q_t *) ((const char *) vxu_base + (size_t) i02 * expert_weight_stride);
    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    if (cnt == 1) {
        const block_q8_1 * y = (const block_q8_1 *) ((const char *) vy_base + (size_t) tok_idx * src1_token_stride);
        float tmpg = 0.0f;
        float tmpu = 0.0f;
        for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
            const int ibx = row * blocks_per_row + i;
            const int iby = i * (qk / QK8_1);
            for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
                const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
                tmpg += vec_dot_q_sycl(&xg[ibx], &y[iby], iqs);
                tmpu += vec_dot_q_sycl(&xu[ibx], &y[iby], iqs);
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmpg += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpg, mask);
            tmpu += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpu, mask);
        }
        if (item_ct1.get_local_id(2) == 0) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(tmpg) : op_gelu(tmpg);
            dst[row] = gate * tmpu;
        }
        return;
    }

    float tmpg[MMID_GROUP_MAX_TOK] = {};
    float tmpu[MMID_GROUP_MAX_TOK] = {};
    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);
        const block_q_t * xbg = &xg[ibx];
        const block_q_t * xbu = &xu[ibx];
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
            for (int c = 0; c < cnt; ++c) {
                const block_q8_1 * yc = (const block_q8_1 *) ((const char *) vy_base + (size_t) m_tok[c] * src1_token_stride);
                tmpg[c] += vec_dot_q_sycl(xbg, &yc[iby], iqs);
                tmpu[c] += vec_dot_q_sycl(xbu, &yc[iby], iqs);
            }
        }
    }
    for (int c = 0; c < cnt; ++c) {
        float sg_v = tmpg[c];
        float su_v = tmpu[c];
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            sg_v += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), sg_v, mask);
            su_v += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), su_v, mask);
        }
        if (item_ct1.get_local_id(2) == 0) {
            float * dst_c = (float *) ((char *) dst_base +
                (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(sg_v) : op_gelu(sg_v);
            dst_c[row] = gate * su_v;
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_glu(
    const void * vxg_base, const void * vxu_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const ggml_glu_op glu_op, dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride,
    const bool grouped) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_glu<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                    vxg_base, vxu_base, vy, dst_base, ids_dev, ncols, nrows,
                    n_tokens, n_experts_used,
                    expert_weight_stride, dst_row_stride,
                    ids_token_stride, dst_token_stride, src1_token_stride,
                    glu_op, grouped, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_glu_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_glu(
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    const void *       vxg_base,
    const void *       vxu_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    dpct::queue_ptr    stream,
    int                n_tokens,
    size_t             ids_token_stride,
    size_t             dst_token_stride,
    size_t             src1_token_stride,
    bool               grouped) {
    if (!ggml_sycl_mul_mat_vec_q_id_glu_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI3_XXS/2, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1_moe>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_adapter>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_vec_q_moe_glu<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI4_XS/4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q2_0:
            launch_mul_mat_vec_q_moe_glu<QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_glu<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_glu<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        default:
            return false;
    }
}

// Fused MoE Gate+Up+SwiGLU/GeGLU kernel (reordered SoA layout) with optional multi-token grouping.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_glu_reorder(
    const void * __restrict__ vxg_base, const void * __restrict__ vxu_base,
    const void * __restrict__ vy_base, float * __restrict__ dst_base,
    const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const int n_tokens, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t ids_token_stride, const size_t dst_token_stride,
    const size_t src1_token_stride,
    const ggml_glu_op glu_op, const bool grouped,
    const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int tok_idx    = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int i02        = *(const int32_t *) ((const char *) ids_dev + (size_t) tok_idx * ids_token_stride + (size_t) expert_idx * sizeof(int32_t));

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) {
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            dst[row] = 0.0f;
        }
        return;
    }

    uint8_t m_tok[MMID_GROUP_MAX_TOK];
    uint8_t m_slot[MMID_GROUP_MAX_TOK];
    int cnt = 1;
    m_tok[0]  = (uint8_t) tok_idx;
    m_slot[0] = (uint8_t) expert_idx;

    if (grouped && n_tokens > 1 && n_tokens <= MMID_GROUP_MAX_TOK && n_experts_used <= 16) {
        if (!mmid_group_collect(ids_dev, n_tokens, n_experts_used, ids_token_stride,
                                tok_idx, expert_idx, i02, m_tok, m_slot, cnt)) {
            return;
        }
    }

    const char * vxg = (const char *) vxg_base + (size_t) i02 * expert_weight_stride;
    const char * vxu = (const char *) vxu_base + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    if (cnt == 1) {
        const char * vy = (const char *) vy_base + (size_t) tok_idx * src1_token_stride;
        float pg = 0.0f, pu = 0.0f;
        for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
            const int ibx = row * blocks_per_row + i;
            const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
            const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
            const int           iby            = i * block_type::block_to_q8_1_ratio();
            const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
            const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) (vy + ncols + iby * sizeof(sycl::half2));
#pragma unroll
            for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
                const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
                if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                    pg += reorder_vec_dot_q_sycl()(vxg, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                    pu += reorder_vec_dot_q_sycl()(vxu, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                } else {
                    pg += reorder_vec_dot_q_sycl()(vxg, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    pu += reorder_vec_dot_q_sycl()(vxu, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                }
            }
        }
        float sumg = pg, sumu = pu;
        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                sumg += dpct::permute_sub_group_by_xor(sg, sumg, mask);
                sumu += dpct::permute_sub_group_by_xor(sg, sumu, mask);
            }
        } else {
            sumg = sycl::reduce_over_group(sg, pg, std::plus<>());
            sumu = sycl::reduce_over_group(sg, pu, std::plus<>());
        }
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) tok_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(sumg) : op_gelu(sumg);
            dst[row] = gate * sumu;
        }
        return;
    }

    float pg[MMID_GROUP_MAX_TOK] = {};
    float pu[MMID_GROUP_MAX_TOK] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;
        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        const int  iby       = i * block_type::block_to_q8_1_ratio();
#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            for (int c = 0; c < cnt; ++c) {
                const char *        vy_c           = (const char *) vy_base + (size_t) m_tok[c] * src1_token_stride;
                const int8_t *      q8_1_quant_ptr = (const int8_t *) vy_c + iby * QK8_1;
                const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) (vy_c + ncols + iby * sizeof(sycl::half2));
                if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                    pg[c] += reorder_vec_dot_q_sycl()(vxg, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                    pu[c] += reorder_vec_dot_q_sycl()(vxu, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                } else {
                    pg[c] += reorder_vec_dot_q_sycl()(vxg, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    pu[c] += reorder_vec_dot_q_sycl()(vxu, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                }
            }
        }
    }
    for (int c = 0; c < cnt; ++c) {
        float sumg = pg[c], sumu = pu[c];
        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                sumg += dpct::permute_sub_group_by_xor(sg, sumg, mask);
                sumu += dpct::permute_sub_group_by_xor(sg, sumu, mask);
            }
        } else {
            sumg = sycl::reduce_over_group(sg, sumg, std::plus<>());
            sumu = sycl::reduce_over_group(sg, sumu, std::plus<>());
        }
        if (sg.leader()) {
            float * dst_c = (float *) ((char *) dst_base +
                (size_t) m_tok[c] * dst_token_stride + (size_t) m_slot[c] * dst_row_stride);
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(sumg) : op_gelu(sumg);
            dst_c[row] = gate * sumu;
        }
    }
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_glu_reorder(
    const void * vxg_base, const void * vxu_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const ggml_glu_op glu_op, dpct::queue_ptr stream,
    const int n_tokens, const size_t ids_token_stride,
    const size_t dst_token_stride, const size_t src1_token_stride,
    const bool grouped) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl>(
                    vxg_base, vxu_base, vy, dst_base, ids_dev, ncols, nrows,
                    n_tokens, n_experts_used,
                    expert_weight_stride, dst_row_stride,
                    ids_token_stride, dst_token_stride, src1_token_stride,
                    glu_op, grouped, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_glu_reorder_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_glu_reorder(
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    const void *       vxg_base,
    const void *       vxu_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    dpct::queue_ptr    stream,
    int                n_tokens,
    size_t             ids_token_stride,
    size_t             dst_token_stride,
    size_t             src1_token_stride,
    bool               grouped) {
    if (!ggml_sycl_mul_mat_vec_q_id_glu_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vxg_base, vxu_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, glu_op, stream, n_tokens, ids_token_stride, dst_token_stride, src1_token_stride, grouped);
            return true;
        default:
            return false;
    }
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst, int rows_per_sg>
static void launch_mul_mat_vec_q_reorder_glu_impl(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;

    const int            block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl, ncols_dst, /*has_fusion=*/ true,
                                                        rows_per_sg>(
                                 vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op,
                                 nd_item);
                         });
    });
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst>
static void launch_mul_mat_vec_q_reorder_glu(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    // q4_K pairs rows for 3..4 columns, q5_K for 3..5
    constexpr int row_pair_max = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q5_K ? 5 : 4;
    constexpr int rows_per_sg =
        reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value && ncols_dst >= 3 &&
                ncols_dst <= row_pair_max
            ? 2
            : 1;
    launch_mul_mat_vec_q_reorder_glu_impl<reorder_vec_dot_q_sycl, ncols_dst, rows_per_sg>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
}

// ---------------------------------------------------------------------------
// Fused dense-FFN GEMV + GLU over the standard (non-reorder) weight layout.
//
// Unlike the reorder variant below, the two weights may carry different block
// types (e.g. an unsloth UD mix with an iq4_xs gate and a q5_K up), as long as
// both quantize in QK_K-sized super-blocks so that one q8_1 activation
// quantization serves both dots. Per-operand accumulation order matches
// mul_mat_vec_q exactly, so results are bit-identical to running the three
// nodes separately.
// ---------------------------------------------------------------------------
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst, bool masked>
static void mul_mat_vec_q_glu(const void * __restrict__ vxg, const void * __restrict__ vxu,
                              const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                              const int nrows, const int stride_col_y, const int stride_col_dst, const int active_cols,
                              const ggml_glu_op glu_op, const sycl::nd_item<3> & item_ct1) {
    static_assert(QK_K % QK8_1 == 0);
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }
    const int     blocks_per_row  = ncols / QK_K;
    constexpr int blocks_per_warp_g = (vdr_g * WARP_SIZE + qi_g - 1) / qi_g;
    constexpr int blocks_per_warp_u = (vdr_u * WARP_SIZE + qi_u - 1) / qi_u;
    // one partial sum per output column, per operand
    float tmpg[ncols_dst] = {0.0f};
    float tmpu[ncols_dst] = {0.0f};
    const block_g_t  * xg = (const block_g_t *) vxg;
    const block_u_t  * xu = (const block_u_t *) vxu;
    const block_q8_1 * y  = (const block_q8_1 *) vy;
    for (int i = item_ct1.get_local_id(2) / (qi_g / vdr_g); i < blocks_per_row; i += blocks_per_warp_g) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_g / vdr_g; elem += WARP_SIZE) {
            const int iqs = elem + vdr_g * (item_ct1.get_local_id(2) % (qi_g / vdr_g));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (masked && j >= active_cols) {
                    continue;
                }
                tmpg[j] += vec_dot_g(&xg[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    for (int i = item_ct1.get_local_id(2) / (qi_u / vdr_u); i < blocks_per_row; i += blocks_per_warp_u) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_u / vdr_u; elem += WARP_SIZE) {
            const int iqs = elem + vdr_u * (item_ct1.get_local_id(2) % (qi_u / vdr_u));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (masked && j >= active_cols) {
                    continue;
                }
                tmpu[j] += vec_dot_u(&xu[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    // sum up partial sums and write back the activated product
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmpg[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpg[j], mask);
            tmpu[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpu[j], mask);
        }
    }
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if (masked && j >= active_cols) {
                continue;
            }
            // uniform across the launch; the dispatcher only accepts SWIGLU and GEGLU
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(tmpg[j]) : op_gelu(tmpg[j]);
            dst[j * stride_col_dst + row] = gate * tmpu[j];
        }
    }
}

template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst, bool masked = false>
static void launch_mul_mat_vec_q_glu(const void * vxg, const void * vxu, const void * vy, float * dst,
                                     const int ncols, const int nrows, const int stride_col_y,
                                     const int stride_col_dst, const ggml_glu_op glu_op,
                                     dpct::queue_ptr stream, const int active_cols = ncols_dst) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                               qi_u, block_u_t, vdr_u, vec_dot_u, ncols_dst, masked>(
                                 vxg, vxu, vy, dst, ncols, nrows, stride_col_y, stride_col_dst,
                                 active_cols, glu_op, nd_item);
                         });
    });
}

// Dispatch the plain-layout fused GLU GEMV over the activation batch: ncols_dst
// selects the kernel's per-column template parameter. Returns false when the
// batch exceeds the instantiated range; the caller falls back to unfused nodes.
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u>
static bool dispatch_mul_mat_vec_q_glu_plain(const void * vgate, const void * vup, const void * vy,
                                             float * dst, const int ncols, const int nrows,
                                             const int stride_col_y, const int stride_col_dst,
                                             const ggml_glu_op glu_op, dpct::queue_ptr stream,
                                             const int ncols_dst) {
    static const bool align_plain_glu = ggml_sycl_get_env("GGML_SYCL_ALIGN_PLAIN_GLU", 0) == 1;
    if (align_plain_glu && ncols_dst >= 1 && ncols_dst <= 3) {
        launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                 qi_u, block_u_t, vdr_u, vec_dot_u, 3, true>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
        return true;
    }
    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 1>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 2:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 2>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 3:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 3>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 4:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 4>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 5:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 5>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 6:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 6>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 7:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 7>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 8:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 8>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        default:
            return false;
    }
}

// Fused dense-FFN GEMV + GLU for weight pairs the reorder kernel does not cover.
// vgate/vup must be in the standard block layout; vy must be quantized with plain
// quantize_q8_1 (padded rows). stride_col_y is in block_q8_1 units.
// Returns false if the type pair or batch is unhandled; caller should fall back.
bool ggml_sycl_mul_mat_vec_q_glu_plain(enum ggml_type gate_type, enum ggml_type up_type,
                                       enum ggml_glu_op glu_op, const void * vgate, const void * vup,
                                       const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                       int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols % QK_K != 0) {
        return false;
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    return false;
}

template <ggml_type type, int... Ns>
static bool mul_mat_vec_q_glu_reorder_ncols(enum ggml_glu_op glu_op, const void * vx, const void * vgate,
                                            const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                            int stride_col_y_bytes, int stride_col_dst, dpct::queue_ptr stream) {
    using vec_dot = reorder_vec_dot_q_sycl<type>;

    auto launch = [&](auto I) -> bool {
        constexpr int n = decltype(I)::value;
        if (ncols_dst != n) {
            return false;
        }
        if constexpr (type == GGML_TYPE_Q4_K && n == 2) {
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                launch_mul_mat_vec_q_reorder_glu_impl<vec_dot, 2, 2>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
                return true;
            }
        }
        launch_mul_mat_vec_q_reorder_glu<vec_dot, n>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                     stride_col_dst, glu_op, stream);
        return true;
    };

    // unary fold over launch
    return (launch(std::integral_constant<int, Ns>{}) || ...);
}

bool ggml_sycl_mul_mat_vec_q_glu_reorder(enum ggml_type src0_type, enum ggml_glu_op glu_op, const void * vx,
                                         const void * vgate, const void * vy, float * dst, int ncols, int nrows,
                                         int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                         dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q4_K, 1, 2, 3, 4, 5, 6, 7, 8>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q5_K:
            // fusion declines q5_K past 5 columns
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q5_K, 1, 2, 3, 4, 5>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q2_0:
            return reorder_mul_mat_vec_q2_0_glu_sycl_switch_ncols(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_IQ4_XS:
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_IQ4_XS, 1, 2, 3, 4, 5, 6, 7, 8>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        default:
            return false;
    }
}

// InferSSD port (SSD-PORT.md), SYCL port for autoengine, 2026: one expert's matrix-vector product for the IQ types, which have no MoE (_id) kernel.
// Same kernels as the tensor path (the static mul_mat_vec_iq*_q8_1_sycl above); the SSD tier's decode engine launches it
// once per resident expert and role. Standard block layout; ncols a multiple of the type's block size.
bool ggml_sycl_mul_mat_vec_q_one_iq(
    enum ggml_type     src0_type,
    const void *       vx,
    const void *       vy,
    float *            dst,
    int                ncols,
    int                nrows,
    dpct::queue_ptr    stream) {
    switch (src0_type) {
        case GGML_TYPE_IQ1_S:   if (ncols % QK_K) return false;   mul_mat_vec_iq1_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);   return true;
        case GGML_TYPE_IQ1_M:   if (ncols % QK_K) return false;   mul_mat_vec_iq1_m_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);   return true;
        case GGML_TYPE_IQ2_XXS: if (ncols % QK_K) return false;   mul_mat_vec_iq2_xxs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); return true;
        case GGML_TYPE_IQ2_XS:  if (ncols % QK_K) return false;   mul_mat_vec_iq2_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);  return true;
        case GGML_TYPE_IQ2_S:   if (ncols % QK_K) return false;   mul_mat_vec_iq2_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);   return true;
        case GGML_TYPE_IQ3_XXS: if (ncols % QK_K) return false;   mul_mat_vec_iq3_xxs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); return true;
        case GGML_TYPE_IQ3_S:   if (ncols % QK_K) return false;   mul_mat_vec_iq3_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);   return true;
        case GGML_TYPE_IQ4_XS:  if (ncols % QK_K) return false;   mul_mat_vec_iq4_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);  return true;
        case GGML_TYPE_IQ4_NL:  if (ncols % QK4_NL) return false; mul_mat_vec_iq4_nl_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);  return true;
        default: return false;
    }
}
