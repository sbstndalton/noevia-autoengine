// Project Maya (mw00/project-maya v1.1.73) bit-exact AVX2/AVX-VNNI tile-level CPU MoE kernels
// Included by ggml-cpu/arch/x86/quants.c under #if defined(__AVX2__)
// Covers all 7 Flash-Next expert quant types: Q2_0, IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
// Every kernel is verified byte-for-byte identical to ggml_vec_dot_* by test-moe-cpu-mr.

#ifndef MAYA_MOE_CPU_AVX2_H
#define MAYA_MOE_CPU_AVX2_H

#if defined(__AVX2__)

static inline uint32_t maya_u32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline __m256i maya_bd(const void * p) {
    return _mm256_castps_si256(_mm256_broadcast_ss((const float *) p));
}

static inline __m256i maya_bq(const void * p) {
    return _mm256_castpd_si256(_mm256_broadcast_sd((const double *) p));
}

static inline __m256i maya_tab4(const uint64_t * t, unsigned a, unsigned b, unsigned c, unsigned d) {
    return _mm256_blend_epi32(
        _mm256_blend_epi32(maya_bq(t + a), maya_bq(t + b), 0x0C),
        _mm256_blend_epi32(maya_bq(t + c), maya_bq(t + d), 0xC0),
        0xF0);
}

static inline __m256i maya_tab8s(const uint32_t * t, const uint8_t * q) {
    const uint32_t lo = maya_u32(q), hi = maya_u32(q + 4);
    const __m256i a = _mm256_blend_epi32(maya_bd(t + (lo & 255u)),        maya_bd(t + ((lo >>  8) & 255u)), 0x02);
    const __m256i b = _mm256_blend_epi32(maya_bd(t + ((lo >> 16) & 255u)), maya_bd(t + (lo >> 24)),          0x08);
    const __m256i c = _mm256_blend_epi32(maya_bd(t + (hi & 255u)),        maya_bd(t + ((hi >>  8) & 255u)), 0x20);
    const __m256i e = _mm256_blend_epi32(maya_bd(t + ((hi >> 16) & 255u)), maya_bd(t + (hi >> 24)),          0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, e, 0xC0), 0xF0);
}

static inline __m256i maya_tab8_iq3s(const uint32_t * t, const uint8_t * q, uint32_t h) {
    const __m256i a = _mm256_blend_epi32(maya_bd(t + (q[0] | ((h & 0x01u) << 8))), maya_bd(t + (q[1] | ((h & 0x02u) << 7))), 0x02);
    const __m256i b = _mm256_blend_epi32(maya_bd(t + (q[2] | ((h & 0x04u) << 6))), maya_bd(t + (q[3] | ((h & 0x08u) << 5))), 0x08);
    const __m256i c = _mm256_blend_epi32(maya_bd(t + (q[4] | ((h & 0x10u) << 4))), maya_bd(t + (q[5] | ((h & 0x20u) << 3))), 0x20);
    const __m256i e = _mm256_blend_epi32(maya_bd(t + (q[6] | ((h & 0x40u) << 2))), maya_bd(t + (q[7] | ((h & 0x80u) << 1))), 0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, e, 0xC0), 0xF0);
}

static const uint8_t maya_ctrl3[8][32] __attribute__((aligned(32))) = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,  0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1},
    { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,  4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5},
    { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,  8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9},
    {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11, 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13, 12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
    {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15, 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
};

// kPos = {0, 1, 4, 5, 2, 3, 6, 7} -> ctrl2[c] = ctrl3[kPos[c]]
static const int maya_kpos[8] = { 0, 1, 4, 5, 2, 3, 6, 7 };

static const uint8_t maya_wctl[8][32] __attribute__((aligned(32))) = {
    { 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1},
    { 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3},
    { 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5},
    { 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7},
    { 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9},
    {10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11},
    {12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13},
    {14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15},
};

// ---- 1. IQ3_XXS tile-level multi-row (Maya rows3b: block-ahead SIMD parity+scales, tab8s, dual vpdpwssd accumulators)
static inline __m256i maya_prep3(const uint8_t * gas, uint32_t * sc,
        const __m256i keep0, const __m256i m1, const __m256i keep1, const __m256i m2,
        const __m256i k0f, const __m256i pt, const __m256i tsh, const __m256i one) {
    const __m256i W = _mm256_loadu_si256((const __m256i *) gas);
    const __m256i v = _mm256_or_si256(_mm256_and_si256(W, keep0), _mm256_slli_epi32(_mm256_and_si256(W, m1), 2));
    const __m256i f = _mm256_or_si256(_mm256_and_si256(v, keep1), _mm256_slli_epi32(_mm256_and_si256(v, m2), 1));
    const __m256i s = _mm256_or_si256(f, _mm256_shuffle_epi8(pt, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
    __m256i c = _mm256_or_si256(_mm256_srli_epi32(W, 27), one);
    c = _mm256_or_si256(c, _mm256_slli_epi32(c, 16));
    _mm256_store_si256((__m256i *) sc, c);
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, tsh), 0xD8);
}

static inline __attribute__((always_inline)) void maya_rows_iq3_xxs_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK_K;
    const long long nbt = (long long) nrows * nb;
    if (nbt <= 0) return;
    const block_q8_K * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_K *) vy[r];

    const __m256i keep0  = _mm256_set1_epi32(0x00003FFF);
    const __m256i m1     = _mm256_set1_epi32(0x0FFFC000);
    const __m256i keep1  = _mm256_set1_epi32(0x007F007F);
    const __m256i m2     = _mm256_set1_epi32(0x3F803F80);
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i pt     = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i tsh    = _mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15, 0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m256i one    = _mm256_set1_epi32(1);

    uint32_t sc2[2][8] __attribute__((aligned(32)));
    const uint8_t * blk = (const uint8_t *) vx0;
    const size_t BB = sizeof(block_iq3_xxs);
    const int contig = (bx == (size_t) nb * BB);

    __m256i nT = maya_prep3(blk + 2 + QK_K/4, sc2[0], keep0, m1, keep1, m2, k0f, pt, tsh, one);
    __m256 accf[4];
    for (int r = 0; r < nr; ++r) accf[r] = _mm256_setzero_ps();

    int i = 0, row = 0;
    for (long long b = 0; b < nbt; ++b) {
        const __m256i T = nT;
        const uint32_t * sc = sc2[b & 1];
        const uint8_t * qs = blk + 2;
        const uint8_t * next_blk;
        if (b + 1 < nbt) {
            if (contig || i + 1 < nb) {
                next_blk = blk + BB;
            } else {
                next_blk = (const uint8_t *) vx0 + (size_t) (row + 1) * bx;
            }
        } else {
            next_blk = blk;
        }
        nT = maya_prep3(next_blk + 2 + QK_K/4, sc2[(b + 1) & 1], keep0, m1, keep1, m2, k0f, pt, tsh, one);
        __asm__ volatile("" ::: "memory");

        __m256i sumi[8];
        for (int r = 0; r < 2 * nr; ++r) sumi[r] = _mm256_setzero_si256();

        #define MAYA_CH3(C) do { \
            const __m256i g = maya_tab8s(iq3xxs_grid, qs + 8*(C)); \
            const __m256i S = _mm256_shuffle_epi8(T, _mm256_load_si256((const __m256i *) maya_ctrl3[C])); \
            const __m256i x = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f); \
            const __m256i cv = maya_bd(&sc[C]); \
            for (int r = 0; r < nr; ++r) { \
                const __m256i d = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32*(C))), x)); \
                sumi[2*r + ((C) & 1)] = ggml_madd_add_i16_avx2(sumi[2*r + ((C) & 1)], d, cv); \
            } \
        } while (0)

        MAYA_CH3(0); MAYA_CH3(1); MAYA_CH3(2); MAYA_CH3(3);
        MAYA_CH3(4); MAYA_CH3(5); MAYA_CH3(6); MAYA_CH3(7);
        #undef MAYA_CH3

        const float dx = GGML_CPU_FP16_TO_FP32(((const block_iq3_xxs *) blk)->d);
        for (int r = 0; r < nr; ++r) {
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[r][i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2*r], sumi[2*r + 1])), accf[r]);
        }
        blk = next_blk;
        if (++i == nb) {
            for (int r = 0; r < nr; ++r) {
                out16[r*16 + row] = 0.25f * hsum_float_8(accf[r]);
                accf[r] = _mm256_setzero_ps();
            }
            i = 0;
            ++row;
        }
    }
}

// ---- 2. IQ2_XXS tile-level multi-row (Maya rows2: block-ahead SIMD parity+scales, tab4, dual vpdpwssd)
static inline __m256i maya_prep2(const uint8_t * qs, uint32_t * sc,
        const __m256i keep0, const __m256i m1, const __m256i keep1, const __m256i m2,
        const __m256i k0f, const __m256i pt, const __m256i tsh, const __m256i one) {
    const __m256i A = _mm256_loadu_si256((const __m256i *) qs);
    const __m256i B = _mm256_loadu_si256((const __m256i *) (qs + 32));
    const __m256i W = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(A), _mm256_castsi256_ps(B), 0xDD));
    const __m256i v = _mm256_or_si256(_mm256_and_si256(W, keep0), _mm256_slli_epi32(_mm256_and_si256(W, m1), 2));
    const __m256i f = _mm256_or_si256(_mm256_and_si256(v, keep1), _mm256_slli_epi32(_mm256_and_si256(v, m2), 1));
    const __m256i s = _mm256_or_si256(f, _mm256_shuffle_epi8(pt, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
    __m256i c = _mm256_or_si256(_mm256_srli_epi32(W, 27), one);
    c = _mm256_or_si256(c, _mm256_slli_epi32(c, 16));
    _mm256_store_si256((__m256i *) sc, c);
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, tsh), 0xD8);
}

static inline __attribute__((always_inline)) void maya_rows_iq2_xxs_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK_K;
    const long long nbt = (long long) nrows * nb;
    if (nbt <= 0) return;
    const block_q8_K * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_K *) vy[r];

    const __m256i keep0  = _mm256_set1_epi32(0x00003FFF);
    const __m256i m1     = _mm256_set1_epi32(0x0FFFC000);
    const __m256i keep1  = _mm256_set1_epi32(0x007F007F);
    const __m256i m2     = _mm256_set1_epi32(0x3F803F80);
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i pt     = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i tsh    = _mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15, 0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m256i one    = _mm256_set1_epi32(1);

    uint32_t sc2[2][8] __attribute__((aligned(32)));
    const uint8_t * blk = (const uint8_t *) vx0;
    const size_t BB = sizeof(block_iq2_xxs);
    const int contig = (bx == (size_t) nb * BB);

    __m256i nT = maya_prep2(blk + 2, sc2[0], keep0, m1, keep1, m2, k0f, pt, tsh, one);
    __m256 accf[4];
    for (int r = 0; r < nr; ++r) accf[r] = _mm256_setzero_ps();

    int i = 0, row = 0;
    for (long long b = 0; b < nbt; ++b) {
        const __m256i T = nT;
        const uint32_t * sc = sc2[b & 1];
        const uint8_t * qs = blk + 2;
        const uint8_t * next_blk;
        if (b + 1 < nbt) {
            next_blk = (contig || i + 1 < nb) ? (blk + BB) : ((const uint8_t *) vx0 + (size_t) (row + 1) * bx);
        } else {
            next_blk = blk;
        }
        nT = maya_prep2(next_blk + 2, sc2[(b + 1) & 1], keep0, m1, keep1, m2, k0f, pt, tsh, one);
        __asm__ volatile("" ::: "memory");

        __m256i sumi[8];
        for (int r = 0; r < 2 * nr; ++r) sumi[r] = _mm256_setzero_si256();

        #define MAYA_CH2(C, P) do { \
            const uint8_t * q = qs + 8*(C); \
            const __m256i g = maya_tab4(iq2xxs_grid, q[0], q[1], q[2], q[3]); \
            const __m256i S = _mm256_shuffle_epi8(T, _mm256_load_si256((const __m256i *) maya_ctrl3[P])); \
            const __m256i x = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f); \
            const __m256i cv = maya_bd(&sc[P]); \
            for (int r = 0; r < nr; ++r) { \
                const __m256i d = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32*(C))), x)); \
                sumi[2*r + ((C) & 1)] = ggml_madd_add_i16_avx2(sumi[2*r + ((C) & 1)], d, cv); \
            } \
        } while (0)

        MAYA_CH2(0, 0); MAYA_CH2(1, 1); MAYA_CH2(2, 4); MAYA_CH2(3, 5);
        MAYA_CH2(4, 2); MAYA_CH2(5, 3); MAYA_CH2(6, 6); MAYA_CH2(7, 7);
        #undef MAYA_CH2

        const float dx = GGML_CPU_FP16_TO_FP32(((const block_iq2_xxs *) blk)->d);
        for (int r = 0; r < nr; ++r) {
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[r][i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2*r], sumi[2*r + 1])), accf[r]);
        }
        blk = next_blk;
        if (++i == nb) {
            for (int r = 0; r < nr; ++r) {
                out16[r*16 + row] = 0.125f * hsum_float_8(accf[r]);
                accf[r] = _mm256_setzero_ps();
            }
            i = 0;
            ++row;
        }
    }
}

// ---- 3. IQ2_S tile-level multi-row (Maya rows2s: block-ahead 10-bit index + scale prep, tab4, dual vpdpwssd)
static inline __m256i maya_prep2s(const uint8_t * blk, uint16_t * ix,
        const __m256i qhx, const __m256i qhm, const __m256i mulk,
        const __m128i k0f128, const __m128i one8) {
    const __m256i z = _mm256_setzero_si256();
    const __m256i QS = _mm256_loadu_si256((const __m256i *) (blk + 2));
    const __m256i QH = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *) (blk + 2 + QK_K/4))), qhx);
    const __m256i H  = _mm256_and_si256(QH, qhm);
    const __m256i ia = _mm256_or_si256(_mm256_unpacklo_epi8(QS, z), _mm256_mullo_epi16(_mm256_unpacklo_epi8(H, z), mulk));
    const __m256i ib = _mm256_or_si256(_mm256_unpackhi_epi8(QS, z), _mm256_mullo_epi16(_mm256_unpackhi_epi8(H, z), mulk));
    _mm256_store_si256((__m256i *) ix,        ia);
    _mm256_store_si256((__m256i *) (ix + 16), ib);
    const __m128i s8 = _mm_loadl_epi64((const __m128i *) (blk + 2 + QK_K/4 + QK_K/32));
    const __m128i lo = _mm_and_si128(s8, k0f128);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(s8, 4), k0f128);
    __m128i lh = _mm_unpacklo_epi64(lo, hi);
    lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8);
    return _mm256_cvtepu8_epi16(lh);
}

static inline __attribute__((always_inline)) void maya_rows_iq2_s_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK_K;
    const long long nbt = (long long) nrows * nb;
    if (nbt <= 0) return;
    const block_q8_K * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_K *) vy[r];

    const __m256i qhx    = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
    const __m256i qhm    = _mm256_set1_epi32((int) 0xC0300C03U);
    const __m256i mulk   = _mm256_setr_epi16(256,64,16,4,256,64,16,4, 256,64,16,4,256,64,16,4);
    const __m256i smask  = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m128i k0f128 = _mm_set1_epi8(0x0F);
    const __m128i one8   = _mm_set1_epi8(1);

    uint16_t ix2[2][32] __attribute__((aligned(32)));
    const uint8_t * blk = (const uint8_t *) vx0;
    const size_t BB = sizeof(block_iq2_s);
    const int contig = (bx == (size_t) nb * BB);

    __m256i nZ = maya_prep2s(blk, ix2[0], qhx, qhm, mulk, k0f128, one8);
    __m256 accf[4];
    for (int r = 0; r < nr; ++r) accf[r] = _mm256_setzero_ps();

    int i = 0, row = 0;
    for (long long b = 0; b < nbt; ++b) {
        const __m256i Z = nZ;
        const uint16_t * ix = ix2[b & 1];
        const uint8_t * next_blk;
        if (b + 1 < nbt) {
            next_blk = (contig || i + 1 < nb) ? (blk + BB) : ((const uint8_t *) vx0 + (size_t) (row + 1) * bx);
        } else {
            next_blk = blk;
        }
        nZ = maya_prep2s(next_blk, ix2[(b + 1) & 1], qhx, qhm, mulk, k0f128, one8);
        __asm__ volatile("" ::: "memory");

        __m256i sumi[8];
        for (int r = 0; r < 2 * nr; ++r) sumi[r] = _mm256_setzero_si256();

        #define MAYA_CH2S(C, P) do { \
            const uint16_t * xi = ix + 4*(P); \
            const __m256i g  = maya_tab4(iq2s_grid, xi[0], xi[1], xi[2], xi[3]); \
            const __m256i S  = _mm256_shuffle_epi8(maya_bd(blk + 2 + QK_K/8 + 4*(C)), smask); \
            const __m256i x  = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f); \
            const __m256i cv = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i *) maya_wctl[C])); \
            for (int r = 0; r < nr; ++r) { \
                const __m256i d = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32*(C))), x)); \
                sumi[2*r + ((C) & 1)] = ggml_madd_add_i16_avx2(sumi[2*r + ((C) & 1)], d, cv); \
            } \
        } while (0)

        MAYA_CH2S(0, 0); MAYA_CH2S(1, 1); MAYA_CH2S(2, 4); MAYA_CH2S(3, 5);
        MAYA_CH2S(4, 2); MAYA_CH2S(5, 3); MAYA_CH2S(6, 6); MAYA_CH2S(7, 7);
        #undef MAYA_CH2S

        const float dx = GGML_CPU_FP16_TO_FP32(((const block_iq2_s *) blk)->d);
        for (int r = 0; r < nr; ++r) {
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[r][i].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2*r], sumi[2*r + 1])), accf[r]);
        }
        blk = next_blk;
        if (++i == nb) {
            for (int r = 0; r < nr; ++r) {
                out16[r*16 + row] = 0.125f * hsum_float_8(accf[r]);
                accf[r] = _mm256_setzero_ps();
            }
            i = 0;
            ++row;
        }
    }
}

// ---- 4. IQ2_XS tile-level multi-row (tab4 + SIMD parity + wctl scales + dual vpdpwssd)
static inline __attribute__((always_inline)) void maya_rows_iq2_xs_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK_K;
    if (nrows <= 0 || nb <= 0) return;
    const block_q8_K * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_K *) vy[r];

    const __m256i m511   = _mm256_set1_epi16(511);
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i pt     = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i sh1    = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2, 4,4,4,4,4,4,4,4, 6,6,6,6,6,6,6,6);
    const __m256i sh2    = _mm256_setr_epi8(8,8,8,8,8,8,8,8, 10,10,10,10,10,10,10,10, 12,12,12,12,12,12,12,12, 14,14,14,14,14,14,14,14);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m128i k0f128 = _mm_set1_epi8(0x0F);
    const __m128i one8   = _mm_set1_epi8(1);

    uint16_t gi[16] __attribute__((aligned(32)));

    for (int row = 0; row < nrows; ++row) {
        const block_iq2_xs * x = (const block_iq2_xs *) ((const uint8_t *) vx0 + (size_t) row * bx);
        __m256 accf[4];
        for (int r = 0; r < nr; ++r) accf[r] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
            const uint16_t * q2 = x[i].qs;
            const __m128i s8 = _mm_loadl_epi64((const __m128i *) x[i].scales);
            const __m128i lo = _mm_and_si128(s8, k0f128);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(s8, 4), k0f128);
            __m128i lh = _mm_unpacklo_epi64(lo, hi);
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8);
            const __m256i Z = _mm256_cvtepu8_epi16(lh);

            __m256i sumi[8];
            for (int r = 0; r < 2 * nr; ++r) sumi[r] = _mm256_setzero_si256();

            for (int ib32 = 0; ib32 < QK_K/32; ib32 += 4) {
                const __m256i raw = _mm256_loadu_si256((const __m256i *) q2); q2 += 16;
                _mm256_store_si256((__m256i *) gi, _mm256_and_si256(raw, m511));
                __m256i si = _mm256_srli_epi16(raw, 9);
                si = _mm256_or_si256(si, _mm256_shuffle_epi8(pt, _mm256_and_si256(_mm256_xor_si256(si, _mm256_srli_epi16(si, 4)), k0f)));
                const __m256i slo = _mm256_permute2x128_si256(si, si, 0x00);
                const __m256i shi = _mm256_permute2x128_si256(si, si, 0x11);

                #define MAYA_CH2XS(K, SREG, SHF) do { \
                    const __m256i g  = maya_tab4(iq2xs_grid, gi[4*(K)+0], gi[4*(K)+1], gi[4*(K)+2], gi[4*(K)+3]); \
                    const __m256i S  = _mm256_shuffle_epi8(SREG, SHF); \
                    const __m256i xv = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f); \
                    const __m256i cv = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i *) maya_wctl[ib32 + (K)])); \
                    for (int r = 0; r < nr; ++r) { \
                        const __m256i d = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32*(ib32 + (K)))), xv)); \
                        sumi[2*r + ((K) & 1)] = ggml_madd_add_i16_avx2(sumi[2*r + ((K) & 1)], d, cv); \
                    } \
                } while (0)

                MAYA_CH2XS(0, slo, sh1);
                MAYA_CH2XS(1, slo, sh2);
                MAYA_CH2XS(2, shi, sh1);
                MAYA_CH2XS(3, shi, sh2);
                #undef MAYA_CH2XS
            }
            for (int r = 0; r < nr; ++r) {
                accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[r][i].d),
                    _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2*r], sumi[2*r + 1])), accf[r]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            out16[r*16 + row] = 0.125f * hsum_float_8(accf[r]);
        }
    }
}

// ---- 5. IQ3_S tile-level multi-row (tab8_iq3s + vpshufb/+0x7F sign + dual vpdpwssd)
static inline __attribute__((always_inline)) void maya_rows_iq3_s_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK_K;
    if (nrows <= 0 || nb <= 0) return;
    const block_q8_K * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_K *) vy[r];

    const __m256i smask  = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);

    for (int row = 0; row < nrows; ++row) {
        const block_iq3_s * x = (const block_iq3_s *) ((const uint8_t *) vx0 + (size_t) row * bx);
        __m256 accf[4];
        for (int r = 0; r < nr; ++r) accf[r] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
            const uint8_t * qs    = x[i].qs;
            const uint8_t * qh    = x[i].qh;
            const uint8_t * signs = x[i].signs;
            __m256i sumi[8];
            for (int r = 0; r < 2 * nr; ++r) sumi[r] = _mm256_setzero_si256();

            #define MAYA_CH3S(C) do { \
                const __m256i g = maya_tab8_iq3s(iq3s_grid, qs + 8*(C), qh[C]); \
                const __m256i S = _mm256_shuffle_epi8(maya_bd(signs + 4*(C)), smask); \
                const __m256i xv = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f); \
                const uint16_t ls = ((C) & 1) ? (x[i].scales[(C)/2] >> 4) : (x[i].scales[(C)/2] & 0xF); \
                const __m256i cv = _mm256_set1_epi16((short) (2*ls + 1)); \
                for (int r = 0; r < nr; ++r) { \
                    const __m256i d = _mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(y[r][i].qs + 32*(C))), xv)); \
                    sumi[2*r + ((C) & 1)] = ggml_madd_add_i16_avx2(sumi[2*r + ((C) & 1)], d, cv); \
                } \
            } while (0)

            MAYA_CH3S(0); MAYA_CH3S(1); MAYA_CH3S(2); MAYA_CH3S(3);
            MAYA_CH3S(4); MAYA_CH3S(5); MAYA_CH3S(6); MAYA_CH3S(7);
            #undef MAYA_CH3S

            for (int r = 0; r < nr; ++r) {
                accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[r][i].d),
                    _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2*r], sumi[2*r + 1])), accf[r]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            out16[r*16 + row] = hsum_float_8(accf[r]);
        }
    }
}

// ---- 6. Q2_0 tile-level multi-row (tile-precomputed ysum + yd halves vpdpbusd & fp16->fp32 on 30/48 FN down layers!)
static inline __attribute__((always_inline)) void maya_rows_q2_0_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK2_0;
    if (nrows <= 0 || nb <= 0) return;
    if (nb > 64) {
        float s[4];
        for (int row = 0; row < nrows; ++row) {
            ggml_vec_dot_q2_0_q8_0_mr_n(n, s, (const uint8_t *) vx0 + (size_t) row * bx, vy, nr);
            for (int r = 0; r < nr; ++r) out16[r*16 + row] = s[r];
        }
        return;
    }
    const block_q8_0 * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_0 *) vy[r];

    const __m256i ones8 = _mm256_set1_epi8(1);
    float   yd[4][128];
    __m256i ysum[4][128];
    for (int r = 0; r < nr; ++r) {
        for (int k = 0; k < 2 * nb; ++k) {
            yd[r][k]   = GGML_CPU_FP16_TO_FP32(y[r][k].d);
            ysum[r][k] = ggml_dot_u8_s8_i32_avx2(ones8, _mm256_loadu_si256((const __m256i *) y[r][k].qs));
        }
    }

    for (int row = 0; row < nrows; ++row) {
        const block_q2_0 * x = (const block_q2_0 *) ((const uint8_t *) vx0 + (size_t) row * bx);
        __m256 acc0[4], acc1[4];
        for (int r = 0; r < nr; ++r) {
            acc0[r] = _mm256_setzero_ps();
            acc1[r] = _mm256_setzero_ps();
        }
        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const float   dx0 = GGML_CPU_FP16_TO_FP32(x[i + 0].d);
            const __m256i v00 = q2_0_unpack_32_avx2(x[i + 0].qs + 0);
            const __m256i v01 = q2_0_unpack_32_avx2(x[i + 0].qs + 8);
            const float   dx1 = GGML_CPU_FP16_TO_FP32(x[i + 1].d);
            const __m256i v10 = q2_0_unpack_32_avx2(x[i + 1].qs + 0);
            const __m256i v11 = q2_0_unpack_32_avx2(x[i + 1].qs + 8);
            for (int r = 0; r < nr; ++r) {
                const block_q8_0 * yr0 = y[r] + 2*i;
                const __m256 d00 = _mm256_set1_ps(dx0 * yd[r][2*i + 0]);
                const __m256 d01 = _mm256_set1_ps(dx0 * yd[r][2*i + 1]);
                const __m256 p00 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v00, _mm256_loadu_si256((const __m256i *) yr0[0].qs)), ysum[r][2*i + 0]));
                const __m256 p01 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v01, _mm256_loadu_si256((const __m256i *) yr0[1].qs)), ysum[r][2*i + 1]));
                acc0[r] = _mm256_fmadd_ps(d00, p00, acc0[r]);
                acc0[r] = _mm256_fmadd_ps(d01, p01, acc0[r]);

                const __m256 d10 = _mm256_set1_ps(dx1 * yd[r][2*i + 2]);
                const __m256 d11 = _mm256_set1_ps(dx1 * yd[r][2*i + 3]);
                const __m256 p10 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v10, _mm256_loadu_si256((const __m256i *) yr0[2].qs)), ysum[r][2*i + 2]));
                const __m256 p11 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v11, _mm256_loadu_si256((const __m256i *) yr0[3].qs)), ysum[r][2*i + 3]));
                acc1[r] = _mm256_fmadd_ps(d10, p10, acc1[r]);
                acc1[r] = _mm256_fmadd_ps(d11, p11, acc1[r]);
            }
        }
        if (i < nb) {
            const float   dx0 = GGML_CPU_FP16_TO_FP32(x[i].d);
            const __m256i v00 = q2_0_unpack_32_avx2(x[i].qs + 0);
            const __m256i v01 = q2_0_unpack_32_avx2(x[i].qs + 8);
            for (int r = 0; r < nr; ++r) {
                const block_q8_0 * yr0 = y[r] + 2*i;
                const __m256 d00 = _mm256_set1_ps(dx0 * yd[r][2*i + 0]);
                const __m256 d01 = _mm256_set1_ps(dx0 * yd[r][2*i + 1]);
                const __m256 p00 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v00, _mm256_loadu_si256((const __m256i *) yr0[0].qs)), ysum[r][2*i + 0]));
                const __m256 p01 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ggml_dot_u8_s8_i32_avx2(v01, _mm256_loadu_si256((const __m256i *) yr0[1].qs)), ysum[r][2*i + 1]));
                acc0[r] = _mm256_fmadd_ps(d00, p00, acc0[r]);
                acc0[r] = _mm256_fmadd_ps(d01, p01, acc0[r]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            out16[r*16 + row] = hsum_float_8(_mm256_add_ps(acc0[r], acc1[r]));
        }
    }
}

// ---- 7. IQ4_NL tile-level multi-row (hoisted vpabsb + 256-bit vpshufb + precomputed yd)
static inline __attribute__((always_inline)) void maya_rows_iq4_nl_mr_n(
        int n, int nrows, size_t bx, float * GGML_RESTRICT out16,
        const void * GGML_RESTRICT vx0, const void * const * vy, const int nr) {
    const int nb = n / QK4_NL;
    if (nrows <= 0 || nb <= 0) return;
    if (nb > 128 || (nb & 1) != 0) {
        float s[4];
        for (int row = 0; row < nrows; ++row) {
            ggml_vec_dot_iq4_nl_q8_0_mr_n(n, s, (const uint8_t *) vx0 + (size_t) row * bx, vy, nr);
            for (int r = 0; r < nr; ++r) out16[r*16 + row] = s[r];
        }
        return;
    }
    const block_q8_0 * y[4];
    for (int r = 0; r < nr; ++r) y[r] = (const block_q8_0 *) vy[r];

    float yd[4][128];
    for (int r = 0; r < nr; ++r) {
        for (int ib = 0; ib < nb; ++ib) {
            yd[r][ib] = GGML_CPU_FP16_TO_FP32(y[r][ib].d);
        }
    }

    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq4nl));
    const __m256i m4b256 = _mm256_set1_epi8(0x0F);
    const __m256i sh4    = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);

    for (int row = 0; row < nrows; ++row) {
        const block_iq4_nl * x = (const block_iq4_nl *) ((const uint8_t *) vx0 + (size_t) row * bx);
        __m256 accum1[4], accum2[4];
        for (int r = 0; r < nr; ++r) {
            accum1[r] = _mm256_setzero_ps();
            accum2[r] = _mm256_setzero_ps();
        }
        for (int ib = 0; ib < nb; ib += 2) {
            const __m256i raw1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x[ib + 0].qs));
            const __m256i raw2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x[ib + 1].qs));
            const __m256i q4b1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srlv_epi32(raw1, sh4), m4b256));
            const __m256i q4b2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srlv_epi32(raw2, sh4), m4b256));
            const __m256i ax1  = _mm256_abs_epi8(q4b1);
            const __m256i ax2  = _mm256_abs_epi8(q4b2);
            const float dx0 = GGML_CPU_FP16_TO_FP32(x[ib + 0].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(x[ib + 1].d);
            for (int r = 0; r < nr; ++r) {
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) y[r][ib + 0].qs);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) y[r][ib + 1].qs);
                accum1[r] = _mm256_fmadd_ps(_mm256_set1_ps(yd[r][ib + 0] * dx0), mul_sum_us8_pairs_float(ax1, _mm256_sign_epi8(q8_1, q4b1)), accum1[r]);
                accum2[r] = _mm256_fmadd_ps(_mm256_set1_ps(yd[r][ib + 1] * dx1), mul_sum_us8_pairs_float(ax2, _mm256_sign_epi8(q8_2, q4b2)), accum2[r]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            out16[r*16 + row] = hsum_float_8(_mm256_add_ps(accum1[r], accum2[r]));
        }
    }
}

#define MAYA_ROWS_DISPATCH(NAME, FN) \
void NAME(int n, int nrows, size_t bx, float * GGML_RESTRICT out16, \
          const void * GGML_RESTRICT vx0, const void * const * vy, int nr) { \
    switch (nr) { \
        case 1: FN(n, nrows, bx, out16, vx0, vy, 1); break; \
        case 2: FN(n, nrows, bx, out16, vx0, vy, 2); break; \
        case 3: FN(n, nrows, bx, out16, vx0, vy, 3); break; \
        case 4: FN(n, nrows, bx, out16, vx0, vy, 4); break; \
        default: GGML_ABORT("maya_rows_mr: unexpected nr=%d", nr); \
    } \
}

MAYA_ROWS_DISPATCH(ggml_vec_dot_iq3_xxs_q8_K_rows_mr, maya_rows_iq3_xxs_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_iq2_xxs_q8_K_rows_mr, maya_rows_iq2_xxs_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_iq2_s_q8_K_rows_mr,   maya_rows_iq2_s_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_iq2_xs_q8_K_rows_mr,  maya_rows_iq2_xs_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_iq3_s_q8_K_rows_mr,   maya_rows_iq3_s_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_q2_0_q8_0_rows_mr,    maya_rows_q2_0_mr_n)
MAYA_ROWS_DISPATCH(ggml_vec_dot_iq4_nl_q8_0_rows_mr,  maya_rows_iq4_nl_mr_n)

#undef MAYA_ROWS_DISPATCH

#endif // __AVX2__
#endif // MAYA_MOE_CPU_AVX2_H
