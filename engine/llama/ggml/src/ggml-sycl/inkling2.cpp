#include "inkling2.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <initializer_list>

// Bitmask env var (default 0 = OFF):
// 1=situ, 2=l2_clip, 4=depth_mix, 8=short_conv, 16=loop_ctrl, 31=all
static int ggml_sycl_inkling2_fuse_mask() {
    static const int mask = ggml_sycl_get_env("GGML_SYCL_INKLING2_FUSE", 0);
    return mask;
}

static bool ggml_sycl_inkling2_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->buffer || !b->buffer) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

static bool ggml_sycl_inkling2_check_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count,
                                                   const int * out_nodes, int out_count) {
    for (int oi = 0; oi < out_count; ++oi) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[oi]];
        for (int j = node_idx; j < node_idx + node_count; ++j) {
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];
                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }
                if (ggml_sycl_inkling2_tensors_overlap(dst, src)) {
                    bool found = false;
                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static bool ggml_sycl_inkling2_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 1. SITU: (s1*tanh(s0*g + b0) + b1) * sigmoid(g) * (s3*tanh(s2*u + b2) + b3)
// ============================================================================
struct sycl_situ_params {
    float s0, s1, s2, s3;
    float b0, b1, b2, b3;
};

static void ggml_sycl_op_situ(ggml_backend_sycl_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                              const float * s, const float * b, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return;
    }
    GGML_ASSERT(n <= INT32_MAX);

    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) dst->ne[1];
    const uint32_t ne2 = (uint32_t) dst->ne[2];
    const size_t   gs1 = gate->nb[1] / sizeof(float);
    const size_t   gs2 = gate->nb[2] / sizeof(float);
    const size_t   gs3 = gate->nb[3] / sizeof(float);
    const size_t   us1 = up->nb[1] / sizeof(float);
    const size_t   us2 = up->nb[2] / sizeof(float);
    const size_t   us3 = up->nb[3] / sizeof(float);

    const float * g_ptr = (const float *) gate->data;
    const float * u_ptr = (const float *) up->data;
    float *       d_ptr = (float *) dst->data;

    const sycl_situ_params p = { s[0], s[1], s[2], s[3], b[0], b[1], b[2], b[3] };
    const uint32_t         k = (uint32_t) n;
    constexpr size_t       wg = 256;
    const size_t           global = ((size_t) k + wg - 1) / wg * wg;

    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> item) {
            const uint32_t i = (uint32_t) item.get_global_id(0);
            if (i >= k) {
                return;
            }
            const uint32_t i0 = i % ne0;
            uint32_t       t  = i / ne0;
            const uint32_t i1 = t % ne1;
            t /= ne1;
            const uint32_t i2 = t % ne2;
            const uint32_t i3 = t / ne2;

            const size_t ig = i0 + (size_t) i1 * gs1 + (size_t) i2 * gs2 + (size_t) i3 * gs3;
            const size_t iu = i0 + (size_t) i1 * us1 + (size_t) i2 * us2 + (size_t) i3 * us3;

            const float g   = g_ptr[ig];
            const float u   = u_ptr[iu];
            const float sig = 1.0f / (1.0f + sycl::exp(-g));
            const float g_a = (p.s1 * sycl::tanh(p.s0 * g + p.b0) + p.b1) * sig;
            const float u_a = p.s3 * sycl::tanh(p.s2 * u + p.b2) + p.b3;
            d_ptr[i]        = g_a * u_a;
        });
}

// ============================================================================
// 2. L2_CLIP: [MUL(w)] -> L2_NORM -> SCALE [-> MUL(f)]
// ============================================================================
template <int block_size, bool has_w, bool has_f>
static void launch_l2_clip_f32(
        dpct::queue_ptr stream,
        const float * x, const float * w, const float * f, float * dst,
        int ncols, int nrows, int nchannels, int nsamples,
        int64_t stride_row, int64_t stride_channel, int64_t stride_sample,
        int64_t w_stride_row, int64_t w_stride_channel, int64_t w_stride_sample,
        int64_t f_stride_channel, int64_t f_stride_sample,
        float eps, float scale, float bias) {
    const size_t gs = (size_t) std::min(nsamples, 65535);
    const size_t gc = (size_t) std::min(nchannels, 65535);
    const size_t gr = (size_t) nrows;

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(gs, gc, gr * block_size), sycl::range<3>(1, 1, block_size)),
        [=](sycl::nd_item<3> item) {
            const int row = (int) item.get_group(2);
            const int tid = (int) item.get_local_id(2);
            const int g_c = (int) item.get_group(1);
            const int g_s = (int) item.get_group(0);
            const int n_gc = (int) item.get_group_range(1);
            const int n_gs = (int) item.get_group_range(0);

            for (int sample = g_s; sample < nsamples; sample += n_gs) {
                for (int channel = g_c; channel < nchannels; channel += n_gc) {
                    const float * xc   = x + (int64_t) sample * stride_sample + (int64_t) channel * stride_channel + (int64_t) row * stride_row;
                    const float * wc   = has_w ? (w + (int64_t) sample * w_stride_sample + (int64_t) channel * w_stride_channel + (int64_t) row * w_stride_row) : nullptr;
                    float *       dstc = dst + (((int64_t) sample * nchannels + channel) * nrows + row) * ncols;

                    float tmp = 0.0f;
                    for (int col = tid; col < ncols; col += block_size) {
                        const float xi = has_w ? xc[col] * wc[col] : xc[col];
                        tmp += xi * xi;
                    }
                    tmp = sycl::reduce_over_group(item.get_group(), tmp, sycl::plus<float>());

                    const float l2 = sycl::rsqrt(sycl::fmax(tmp, eps * eps));
                    const float fc = has_f ? f[(int64_t) sample * f_stride_sample + (int64_t) channel * f_stride_channel] : 1.0f;

                    for (int col = tid; col < ncols; col += block_size) {
                        const float xi = has_w ? xc[col] * wc[col] : xc[col];
                        const float yi = scale * (l2 * xi) + bias;
                        dstc[col] = has_f ? yi * fc : yi;
                    }
                }
            }
        });
}

static void ggml_sycl_op_l2_clip(ggml_backend_sycl_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                 const ggml_tensor * l2, const ggml_tensor * sc, const ggml_tensor * f, ggml_tensor * dst) {
    const int ncols     = (int) x->ne[0];
    const int nrows     = (int) x->ne[1];
    const int nchannels = (int) x->ne[2];
    const int nsamples  = (int) x->ne[3];

    const int64_t s_row = x->nb[1] / sizeof(float);
    const int64_t s_ch  = x->nb[2] / sizeof(float);
    const int64_t s_smp = x->nb[3] / sizeof(float);

    const int64_t ws_row = (w && w->ne[1] > 1) ? w->nb[1] / sizeof(float) : 0;
    const int64_t ws_ch  = (w && w->ne[2] > 1) ? w->nb[2] / sizeof(float) : 0;
    const int64_t ws_smp = (w && w->ne[3] > 1) ? w->nb[3] / sizeof(float) : 0;

    const int64_t fs_ch  = (f && f->ne[2] > 1) ? f->nb[2] / sizeof(float) : 0;
    const int64_t fs_smp = (f && f->ne[3] > 1) ? f->nb[3] / sizeof(float) : 0;

    const float eps   = ggml_get_op_params_f32(l2, 0);
    const float scale = ggml_get_op_params_f32(sc, 0);
    const float bias  = ggml_get_op_params_f32(sc, 1);

    const float * xp = (const float *) x->data;
    const float * wp = w ? (const float *) w->data : nullptr;
    const float * fp = f ? (const float *) f->data : nullptr;
    float *       dp = (float *) dst->data;
    dpct::queue_ptr stream = ctx.stream();

    auto dispatch = [&](auto bw_tag) {
        constexpr int BS = decltype(bw_tag)::value;
        if (w) {
            if (f) {
                launch_l2_clip_f32<BS, true, true>(stream, xp, wp, fp, dp, ncols, nrows, nchannels, nsamples,
                    s_row, s_ch, s_smp, ws_row, ws_ch, ws_smp, fs_ch, fs_smp, eps, scale, bias);
            } else {
                launch_l2_clip_f32<BS, true, false>(stream, xp, wp, fp, dp, ncols, nrows, nchannels, nsamples,
                    s_row, s_ch, s_smp, ws_row, ws_ch, ws_smp, fs_ch, fs_smp, eps, scale, bias);
            }
        } else {
            if (f) {
                launch_l2_clip_f32<BS, false, true>(stream, xp, wp, fp, dp, ncols, nrows, nchannels, nsamples,
                    s_row, s_ch, s_smp, ws_row, ws_ch, ws_smp, fs_ch, fs_smp, eps, scale, bias);
            } else {
                launch_l2_clip_f32<BS, false, false>(stream, xp, wp, fp, dp, ncols, nrows, nchannels, nsamples,
                    s_row, s_ch, s_smp, ws_row, ws_ch, ws_smp, fs_ch, fs_smp, eps, scale, bias);
            }
        }
    };

    if (ncols < 1024) {
        dispatch(std::integral_constant<int, 32>{});
    } else {
        dispatch(std::integral_constant<int, 256>{});
    }
}

// ============================================================================
// 3. DEPTH_MIX: states=[stack; rms_norm(cur)], p=softmax(scale*(states.q)), dst=p.states
// ============================================================================
static void ggml_sycl_op_depth_mix(ggml_backend_sycl_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
                                   bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int n = (int) cur->ne[0];
    const int B = (int) stack->ne[1];
    const int T = (int) cur->ne[2];
    const int Q = (int) query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_SYCL_DEPTH_MIX_MAX_ROWS);

    const float * st_p = (const float *) stack->data;
    const float * cu_p = (const float *) cur->data;
    const float * qu_p = (const float *) query->data;
    float *       ds_p = (float *) dst->data;

    const int64_t stack_s1 = stack->nb[1] / sizeof(float);
    const int64_t stack_s2 = stack->nb[2] / sizeof(float);
    const int64_t cur_s1   = cur->nb[2] / sizeof(float);
    const int64_t query_s1 = query->nb[1] / sizeof(float);

    constexpr int block_size = 256;
    constexpr int MAX        = GGML_SYCL_DEPTH_MIX_MAX_ROWS;

    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) Q * block_size), sycl::range<2>(1, block_size)),
        [=](sycl::nd_item<2> item) {
            const int t   = (int) item.get_group(0);
            const int q   = (int) item.get_group(1);
            const int tid = (int) item.get_local_id(1);

            const float * qv = qu_p + (int64_t) q * query_s1;
            const float * st = st_p + (int64_t) t * stack_s2;
            const float * xc = cu_p + (int64_t) t * cur_s1;

            float acc[MAX + 2];
#pragma unroll
            for (int r = 0; r < MAX + 2; ++r) {
                acc[r] = 0.0f;
            }

            for (int i = tid; i < n; i += block_size) {
                const float qi = qv[i];
#pragma unroll
                for (int r = 0; r < MAX; ++r) {
                    if (r < B) {
                        acc[r] += st[(int64_t) r * stack_s1 + i] * qi;
                    }
                }
                const float xi = xc[i];
                acc[MAX]     += xi * qi;
                acc[MAX + 1] += xi * xi;
            }

            auto grp = item.get_group();
#pragma unroll
            for (int r = 0; r < MAX + 2; ++r) {
                if (r < B || r >= MAX) {
                    acc[r] = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>());
                }
            }

            const float sc = norm_cur ? sycl::rsqrt(acc[MAX + 1] / (float) n + eps) : 1.0f;

            float mx = scale * (sc * acc[MAX]);
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                if (r < B) {
                    acc[r] = scale * acc[r];
                    mx = sycl::fmax(mx, acc[r]);
                }
            }

            float p_cur = sycl::exp(scale * (sc * acc[MAX]) - mx);
            float sum   = p_cur;
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                if (r < B) {
                    acc[r] = sycl::exp(acc[r] - mx);
                    sum += acc[r];
                }
            }

            const float inv = 1.0f / sum;
#pragma unroll
            for (int r = 0; r < MAX; ++r) {
                acc[r] *= inv;
            }
            p_cur *= inv * sc;

            for (int i = tid; i < n; i += block_size) {
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < MAX; ++r) {
                    if (r < B) {
                        o += acc[r] * st[(int64_t) r * stack_s1 + i];
                    }
                }
                o += p_cur * xc[i];
                ds_p[((int64_t) t * n + i) * Q + q] = o;
            }
        });
}

// ============================================================================
// 4. SHORT_CONV: causal short conv + optional dynamic taps + state update + scale + optional residual
// ============================================================================
struct sycl_short_conv_args {
    const float * past;
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;
    const float * w;
    const float * dyn;
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;
    float *       dst;
    float *       state;
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
    // false: state aliases past (in-place recurrent cache) and past is read by more than one run, so the new state
    // is stored by launch_short_conv_store_state after the main kernel instead of in it
    bool          store_state;
};

template <bool has_dyn, bool has_res>
static void launch_short_conv_f32(dpct::queue_ptr stream, const sycl_short_conv_args a) {
    constexpr int block_size = 128;
    const int     n_runs     = (a.Ts + a.run - 1) / a.run;
    const size_t  gx         = (size_t) ((a.C + block_size - 1) / block_size) * block_size;
    const size_t  gy         = (size_t) std::min(a.S * n_runs, 65535);

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(gy, gx), sycl::range<2>(1, block_size)),
        [=](sycl::nd_item<2> item) {
            constexpr int M  = GGML_SYCL_SHORT_CONV_MAX_K;
            const int     K  = a.K;
            const int     K1 = K - 1;
            const int     c  = (int) item.get_global_id(1);
            if (c >= a.C) {
                return;
            }

            float w[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                w[m] = m >= M - K ? a.w[(int64_t) c * K + m - (M - K)] : 0.0f;
            }

            const int total_runs = a.S * n_runs;
            const int g_y        = (int) item.get_group(0);
            const int n_gy       = (int) item.get_group_range(0);

            for (int r = g_y; r < total_runs; r += n_gy) {
                const int s  = r / n_runs;
                const int t0 = (r - s * n_runs) * a.run;
                const int t1 = sycl::min(t0 + a.run, a.Ts);

                const float * pc = a.past + (int64_t) c * a.past_s1 + (int64_t) s * a.past_s2;
                const float * xc = a.cur + (int64_t) s * a.Ts * a.C + c;

                float x[M];
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    const int j = t0 + m - (M - K);
                    x[m] = j < 0 ? 0.0f : (j < K1 ? pc[j] : xc[(int64_t) (j - K1) * a.C]);
                }

                for (int ts = t0; ts < t1; ++ts) {
                    const int64_t t = (int64_t) s * a.Ts + ts;
                    x[M - 1] = xc[(int64_t) ts * a.C];

                    float y = 0.0f;
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        y += x[m] * w[m];
                    }

                    if constexpr (has_dyn) {
                        const float * d = a.dyn + t * a.dyn_s1 + (c / (a.C / a.n_heads)) * K;
#pragma unroll
                        for (int lag = 0; lag < M; ++lag) {
                            if (lag < K) {
                                y += x[M - 1 - lag] * d[lag];
                            }
                        }
                    }

                    float o = a.scale * (x[M - 1] + y) + a.bias;
                    if constexpr (has_res) {
                        o = a.res[t * a.C + c] + o;
                    }
                    a.dst[t * a.C + c] = o;

#pragma unroll
                    for (int m = 0; m < M - 1; ++m) {
                        x[m] = x[m + 1];
                    }

                    if (a.store_state && ts >= a.Ts - a.kw) {
                        float * st = a.state + (int64_t) (a.Ts - 1 - ts) * a.state_slot_s +
                                     (int64_t) c * a.state_ch_s + (int64_t) s * a.state_seq_s;
#pragma unroll
                        for (int m = 0; m < M - 1; ++m) {
                            if (m >= M - K) {
                                st[m - (M - K)] = x[m];
                            }
                        }
                    }
                }
            }
        });
}

// The new state (one slot, kw == 1) is the last K-1 inputs; with Ts >= K-1 all of them come from cur, so this kernel
// never reads past and can run after the main kernel has read it (same in-order queue).
static void launch_short_conv_store_state(dpct::queue_ptr stream, const sycl_short_conv_args a) {
    const int     K1 = a.K - 1;
    const int64_t n  = (int64_t) a.S * a.C * K1;
    if (n == 0) {
        return;
    }
    constexpr int64_t block = 256;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) (((n + block - 1) / block) * block)), sycl::range<1>(block)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n) {
                return;
            }
            const int64_t m = i % K1;
            const int64_t c = (i / K1) % a.C;
            const int64_t s = i / ((int64_t) K1 * a.C);
            a.state[c * a.state_ch_s + s * a.state_seq_s + m] = a.cur[(s * a.Ts + a.Ts - K1 + m) * a.C + c];
        });
}

static void ggml_sycl_op_short_conv(ggml_backend_sycl_context & ctx, const sycl_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_SYCL_SHORT_CONV_MAX_K);
    GGML_ASSERT(a.store_state || (a.kw == 1 && a.Ts >= a.K - 1));
    dpct::queue_ptr stream = ctx.stream();
    if (a.dyn) {
        if (a.res) {
            launch_short_conv_f32<true, true>(stream, a);
        } else {
            launch_short_conv_f32<true, false>(stream, a);
        }
    } else {
        if (a.res) {
            launch_short_conv_f32<false, true>(stream, a);
        } else {
            launch_short_conv_f32<false, false>(stream, a);
        }
    }
    if (!a.store_state) {
        launch_short_conv_store_state(stream, a);
    }
}

// ============================================================================
// 5. LOOP_CTRL: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_f.g)*cur + tanh(w_g.g)*msg
// ============================================================================
static void ggml_sycl_op_loop_ctrl(ggml_backend_sycl_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
                                   const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget,
                                   ggml_tensor * gate, ggml_tensor * dst) {
    const int n    = (int) cur->ne[0];
    const int T    = (int) cur->ne[1];
    const int rank = (int) w_down->ne[1];

    const float * cur_p  = (const float *) cur->data;
    const float * msg_p  = (const float *) msg->data;
    const float * wd_p   = (const float *) w_down->data;
    const float * wg_p   = (const float *) w_gain->data;
    const float * wf_p   = (const float *) w_forget->data;
    float *       gate_p = (float *) gate->data;
    float *       dst_p  = (float *) dst->data;

    const int64_t cur_s1  = cur->nb[1] / sizeof(float);
    const int64_t msg_s1  = msg->nb[1] / sizeof(float);
    const int64_t wd_s1   = w_down->nb[1] / sizeof(float);
    const int64_t gate_s1 = gate->nb[1] / sizeof(float);
    const int64_t wg_s1   = w_gain->nb[1] / sizeof(float);
    const int64_t wf_s1   = w_forget->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);

    dpct::queue_ptr stream = ctx.stream();

    {
        constexpr int block_size = 256;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) rank * block_size), sycl::range<2>(1, block_size)),
            [=](sycl::nd_item<2> item) {
                const int t   = (int) item.get_group(0);
                const int r   = (int) item.get_group(1);
                const int tid = (int) item.get_local_id(1);

                const float * xc = cur_p + (int64_t) t * cur_s1;
                const float * xm = msg_p + (int64_t) t * msg_s1;
                const float * wr = wd_p  + (int64_t) r * wd_s1;

                float ssx = 0.0f, ssy = 0.0f, ddx = 0.0f, ddy = 0.0f;
                for (int i = tid; i < n; i += block_size) {
                    const float c = xc[i];
                    const float m = xm[i];
                    ssx += c * c;
                    ssy += m * m;
                    ddx += wr[i] * c;
                    ddy += wr[n + i] * m;
                }
                auto grp = item.get_group();
                ssx = sycl::reduce_over_group(grp, ssx, sycl::plus<float>());
                ssy = sycl::reduce_over_group(grp, ssy, sycl::plus<float>());
                ddx = sycl::reduce_over_group(grp, ddx, sycl::plus<float>());
                ddy = sycl::reduce_over_group(grp, ddy, sycl::plus<float>());

                if (tid == 0) {
                    gate_p[(int64_t) t * gate_s1 + r] =
                        sycl::rsqrt(ssx / (float) n + eps) * ddx + sycl::rsqrt(ssy / (float) n + eps) * ddy;
                }
            });
    }
    {
        constexpr int rows_per_block = 8;
        constexpr int sg_size        = 16;
        const size_t  nb_i           = (size_t) ((n + rows_per_block - 1) / rows_per_block);
        stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>((size_t) T, nb_i * rows_per_block, sg_size),
                              sycl::range<3>(1, rows_per_block, sg_size)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(sg_size)]] {
                const int t    = (int) item.get_group(0);
                const int i    = (int) item.get_global_id(1);
                const int lane = (int) item.get_local_id(2);
                if (i >= n) {
                    return;
                }
                const float * gt = gate_p + (int64_t) t * gate_s1;

                float g = 0.0f, f = 0.0f;
                for (int k = lane; k < rank; k += sg_size) {
                    const float x = gt[k];
                    g += wg_p[(int64_t) i * wg_s1 + k] * x;
                    f += wf_p[(int64_t) i * wf_s1 + k] * x;
                }
                auto sg = item.get_sub_group();
                g = sycl::reduce_over_group(sg, g, sycl::plus<float>());
                f = sycl::reduce_over_group(sg, f, sycl::plus<float>());

                if (lane == 0) {
                    const float c = cur_p[(int64_t) t * cur_s1 + i];
                    const float m = msg_p[(int64_t) t * msg_s1 + i];
                    const float a = c - sycl::tanh(f) * c;
                    dst_p[(int64_t) t * dst_s1 + i] = a + sycl::tanh(g) * m;
                }
            });
    }
}

// ============================================================================
// Graph pattern matchers (exact match to upstream PR #33060)
// ============================================================================
static int try_fuse_l2_clip(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_sycl_inkling2_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 ||
                !ggml_sycl_inkling2_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_sycl_inkling2_tensors_overlap(x, dst)) ||
            (w && ggml_sycl_inkling2_tensors_overlap(w, dst)) ||
            (f && ggml_sycl_inkling2_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_sycl_op_l2_clip(ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

static int try_fuse_situ(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = (int) (sizeof(ops) / sizeof(ops[0]));

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor **      nd   = cgraph->nodes + i;
    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    const int     idxs[]    = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) ||
        !ggml_sycl_inkling2_check_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0),
        ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1),
        ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_sycl_op_situ(ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

static int try_fuse_depth_mix(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    if (ggml_sycl_has_weight_scale(cgraph->nodes[i + n - 5]) || ggml_sycl_has_weight_scale(cgraph->nodes[i + n - 1])) {
        return 0;
    }
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_SYCL_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) ||
        !ggml_sycl_inkling2_check_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_sycl_op_depth_mix(ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

static int try_fuse_loop_ctrl(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = (int) (sizeof(ops) / sizeof(ops[0]));

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor **      nd = cgraph->nodes + i;
    if (ggml_sycl_has_weight_scale(nd[3]) || ggml_sycl_has_weight_scale(nd[4]) || ggml_sycl_has_weight_scale(nd[8])) {
        return 0;
    }
    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_SYCL_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2 * ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) ||
        !ggml_sycl_inkling2_check_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_sycl_inkling2_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_sycl_op_loop_ctrl(ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

static int try_fuse_short_conv(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    constexpr int MAX_NODES = 8 + 7 * GGML_SYCL_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_SYCL_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C * Ts * S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto add_node = [&](int idx) {
        idxs[n_sub] = idx;
        ops[n_sub]  = cgraph->nodes[idx]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    const ggml_tensor * cell   = nullptr;
    int                 st_idx = -1;
    int64_t             kw     = 1;
    int64_t             slot_s = 0;
    int64_t             ch_s   = K1;
    int64_t             seq_s  = 0;

    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw) * sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1)) * sizeof(float)) {
            return 0;
        }
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1] / sizeof(float);
        ch_s   = sl->nb[2] / sizeof(float);
        seq_s  = sl->nb[3] / sizeof(float);
        add_node(k);
        add_node(k + 6);
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts * sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1 * C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1] / sizeof(float);
        add_node(k);
        add_node(k + 2);
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts * S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag) * sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts * S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K * n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1;
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag * sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0] * K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C / n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    const bool cur_in_place = cur->data == dst->data;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_sycl_inkling2_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_sycl_inkling2_tensors_overlap(resid, dst)) ||
        ggml_sycl_inkling2_tensors_overlap(cell, dst) || (resid && ggml_sycl_inkling2_tensors_overlap(resid, cell))) {
        return 0;
    }
    // Upstream v1.1.1 reads recurrent states in place from the cache (llm_graph_context::build_rs), so the new state
    // is stored over the very past it was read from. Allowed only when both describe the same elements (one slot):
    // each work item then reads its past before it stores; with several runs per row the store moves to a second
    // kernel (store_state = false). Any other overlap still declines.
    const bool state_in_place = kw == 1 && cell->data == past->data &&
                                ch_s == (int64_t) (past->nb[1] / sizeof(float)) &&
                                (S == 1 || seq_s == (int64_t) (past->nb[2] / sizeof(float)));
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && state_in_place) {
                continue;
            }
            if (src && ggml_sycl_inkling2_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_sycl_inkling2_tensors_overlap(cell, cur)) {
        return 0;
    }

    sycl_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1] / sizeof(float);
    args.past_s2      = past->nb[2] / sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1] / sizeof(float) : 0;
    args.n_heads      = (int) n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = (int) kw;
    args.run          = (cur_in_place || Ts <= 8) ? (int) Ts : 1;
    args.C            = (int) C;
    args.K            = (int) K;
    args.Ts           = (int) Ts;
    args.S            = (int) S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);
    args.store_state  = !(state_in_place && args.run < args.Ts);
    if (!args.store_state && Ts < K - 1) {
        return 0;  // the separate store reads the state from cur only (unreachable: run < Ts needs Ts > 8)
    }

    ggml_sycl_op_short_conv(ctx, args);
    return n - 1;
}

static void ggml_sycl_op_moe_weighted_sum(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * experts,
        const ggml_tensor * weights,
        ggml_tensor * dst) {
    const int64_t n_embd   = experts->ne[0];
    const int64_t n_exp    = experts->ne[1];
    const int64_t n_tokens = experts->ne[2];
    const float * exp_p    = (const float *) experts->data;
    const float * w_p      = (const float *) weights->data;
    float *       dst_p    = (float *) dst->data;

    const int64_t exp_s1 = experts->nb[1] / sizeof(float);
    const int64_t exp_s2 = experts->nb[2] / sizeof(float);
    const int64_t w_s1   = weights->nb[1] / sizeof(float);
    const int64_t w_s2   = weights->nb[2] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);

    constexpr int WG = 256;
    const size_t n_groups_d = (size_t) ((n_embd + WG - 1) / WG);
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, n_groups_d * WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
            const int64_t t = (int64_t) item.get_group(0);
            const int64_t d = (int64_t) item.get_group(1) * WG + (int64_t) item.get_local_id(1);
            if (d >= n_embd) {
                return;
            }
            const float * et = exp_p + t * exp_s2 + d;
            const float * wt = w_p   + t * w_s2;
            float acc = 0.0f;
            for (int64_t e = 0; e < n_exp; ++e) {
                acc += et[e * exp_s1] * wt[e * w_s1];
            }
            dst_p[t * dst_s1 + d] = acc;
        });
}

static int try_fuse_moe_weighted_sum(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * mul = cgraph->nodes[i];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return 0;
    }
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    if (!experts || !weights || experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32) {
        return 0;
    }
    if (experts->nb[0] != sizeof(float) || weights->nb[0] != sizeof(float)) {
        return 0;
    }
    if (weights->ne[0] != 1 || experts->ne[1] != weights->ne[1] || experts->ne[2] != weights->ne[2] ||
        experts->ne[3] != 1 || weights->ne[3] != 1) {
        return 0;
    }
    const int64_t n_embd   = experts->ne[0];
    const int64_t n_exp    = experts->ne[1];
    const int64_t n_tokens = experts->ne[2];
    if (n_exp < 2 || n_exp > 16 || mul->ne[0] != n_embd || mul->ne[1] != n_exp || mul->ne[2] != n_tokens || mul->ne[3] != 1) {
        return 0;
    }
    const int n_total = (int) (2 * n_exp);
    if (i + n_total > cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor ** nd = cgraph->nodes + i;
    for (int e = 0; e < n_exp; ++e) {
        const ggml_tensor * v = nd[1 + e];
        if (v->op != GGML_OP_VIEW || v->view_src != mul || v->type != GGML_TYPE_F32 ||
            v->ne[0] != n_embd || v->ne[1] != n_tokens || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != mul->nb[2] ||
            v->view_offs != (size_t) e * mul->nb[1]) {
            return 0;
        }
    }
    auto is_pair = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };
    const ggml_tensor * prev = nd[1];
    for (int e = 1; e < n_exp; ++e) {
        const ggml_tensor * add = nd[n_exp + e];
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 ||
            add->ne[0] != n_embd || add->ne[1] != n_tokens || add->ne[2] != 1 || add->ne[3] != 1 ||
            add->nb[0] != sizeof(float) || !is_pair(add, prev, nd[1 + e])) {
            return 0;
        }
        prev = add;
    }

    ggml_tensor * dst = nd[n_total - 1];
    if (!ggml_is_contiguous(dst)) {
        return 0;
    }

    ggml_op ops[32];
    ops[0] = GGML_OP_MUL;
    for (int e = 0; e < n_exp; ++e) {
        ops[1 + e] = GGML_OP_VIEW;
    }
    for (int e = 1; e < n_exp; ++e) {
        ops[n_exp + e] = GGML_OP_ADD;
    }
    const int out = i + n_total - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n_total, ops, &out, 1) ||
        !ggml_sycl_inkling2_check_memory_ranges(cgraph, i, n_total, &out, 1)) {
        return 0;
    }

    static bool logged_wsum = false;
    if (!logged_wsum) {
        logged_wsum = true;
        GGML_LOG_INFO("[sycl-inkling2-fuse] MoE weighted-sum reduction active (n_embd=%lld, n_exp=%lld)\n",
                      (long long) n_embd, (long long) n_exp);
    }
    ggml_sycl_op_moe_weighted_sum(ctx, experts, weights, dst);
    return n_total - 1;
}

int ggml_sycl_try_fuse_inkling2(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int mask = ggml_sycl_inkling2_fuse_mask();
    if (mask == 0) {
        return 0;
    }

    static std::atomic<bool> logged{ false };
    int skip = 0;

    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if ((mask & 8) && (skip = try_fuse_short_conv(ctx, cgraph, i))) {
                break;
            }
            if ((mask & 16) && (skip = try_fuse_loop_ctrl(ctx, cgraph, i))) {
                break;
            }
            if (mask & 4) {
                skip = try_fuse_depth_mix(ctx, cgraph, i);
            }
            break;
        case GGML_OP_RMS_NORM:
            if (mask & 4) {
                skip = try_fuse_depth_mix(ctx, cgraph, i);
            }
            break;
        case GGML_OP_MUL:
            if ((mask & 32) && (skip = try_fuse_moe_weighted_sum(ctx, cgraph, i))) {
                break;
            }
            if (mask & 2) {
                skip = try_fuse_l2_clip(ctx, cgraph, i);
            }
            break;
        case GGML_OP_L2_NORM:
            if (mask & 2) {
                skip = try_fuse_l2_clip(ctx, cgraph, i);
            }
            break;
        case GGML_OP_SCALE:
            if (mask & 1) {
                skip = try_fuse_situ(ctx, cgraph, i);
            }
            break;
        default:
            return 0;
    }

    if (skip > 0 && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sycl-inkling2-fuse] active (GGML_SYCL_INKLING2_FUSE=%d)\n", mask);
    }
    return skip;
}
