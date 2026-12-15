/* fused_avx.h - fused quantized matvec for AVX (no AVX2, no FMA).
 *
 * AVX has 256-bit float math but only 128-bit integer math, so bytes are
 * widened with SSE2 unpacks and the multiply/add runs 8 floats wide. This is
 * source compiled into the avx backend only, with that backend's flags. */
#ifndef MH_SIMD_FUSED_AVX_H
#define MH_SIMD_FUSED_AVX_H

#include <immintrin.h>

#include "simd/common.h"

static inline float mh_avx_hsum(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* 8 unsigned bytes -> 8 floats */
static inline __m256 mh_avx_widen8(const __m128i b)
{
    __m128i z = _mm_setzero_si128();
    __m128i w = _mm_unpacklo_epi8(b, z);
    __m128i lo = _mm_unpacklo_epi16(w, z);
    __m128i hi = _mm_unpackhi_epi16(w, z);
    return _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
}

/* 8 signed bytes -> 8 floats */
static inline __m256 mh_avx_widen8s(const __m128i b)
{
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(), b);
    __m128i w = _mm_unpacklo_epi8(b, sign);
    __m128i s16 = _mm_srai_epi16(w, 15);
    __m128i lo = _mm_unpacklo_epi16(w, s16);
    __m128i hi = _mm_unpackhi_epi16(w, s16);
    return _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
}

/* 16 codes times 16 floats, one scale, split over two accumulators so the
 * dependent add chain stays two deep */
static inline void mh_avx_acc16(__m128i codes, const float *x, __m256 *a, __m256 *b, __m256 scale)
{
    __m256 f0 = _mm256_mul_ps(mh_avx_widen8(codes), scale);
    __m256 f1 = _mm256_mul_ps(mh_avx_widen8(_mm_srli_si128(codes, 8)), scale);
    *a = _mm256_add_ps(*a, _mm256_mul_ps(f0, _mm256_loadu_ps(x)));
    *b = _mm256_add_ps(*b, _mm256_mul_ps(f1, _mm256_loadu_ps(x + 8)));
}

static inline void mh_avx_acc16s(__m128i codes, const float *x, __m256 *a, __m256 *b, __m256 scale)
{
    __m256 f0 = _mm256_mul_ps(mh_avx_widen8s(codes), scale);
    __m256 f1 = _mm256_mul_ps(mh_avx_widen8s(_mm_srli_si128(codes, 8)), scale);
    *a = _mm256_add_ps(*a, _mm256_mul_ps(f0, _mm256_loadu_ps(x)));
    *b = _mm256_add_ps(*b, _mm256_mul_ps(f1, _mm256_loadu_ps(x + 8)));
}

/* F16: 8 halves to 8 floats, 256-bit result. Same bit moves as the SSE path. */
static inline __m256 mh_avx_half8(const __m128i h)
{
    const __m128i m7fff = _mm_set1_epi32(0x7FFF);
    const __m128i m8000 = _mm_set1_epi32(0x8000);
    const __m128i m1c = _mm_set1_epi32(0x1C000);
    __m128i lo = _mm_unpacklo_epi16(h, _mm_setzero_si128());
    __m128i hi = _mm_unpackhi_epi16(h, _mm_setzero_si128());
    __m128i sl = _mm_slli_epi32(_mm_and_si128(lo, m8000), 16);
    __m128i sh = _mm_slli_epi32(_mm_and_si128(hi, m8000), 16);
    __m128i bl = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(lo, m7fff), m1c), 13);
    __m128i bh = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(hi, m7fff), m1c), 13);
    return _mm256_castsi256_ps(_mm256_set_m128i(_mm_or_si128(bh, sh), _mm_or_si128(bl, sl)));
}

static inline int mh_avx_half8_plain(const __m128i h)
{
    __m128i e = _mm_and_si128(h, _mm_set1_epi16(0x7C00));
    __m128i bad = _mm_or_si128(_mm_cmpeq_epi16(e, _mm_setzero_si128()),
                               _mm_cmpeq_epi16(e, _mm_set1_epi16(0x7C00)));
    return _mm_movemask_epi8(bad) == 0;
}

static inline void mh_avx_mv_f16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(row + i + 8));
            __m256 f0, f1;
            if (mh_avx_half8_plain(h0) && mh_avx_half8_plain(h1)) {
                f0 = mh_avx_half8(h0);
                f1 = mh_avx_half8(h1);
            } else {
                float tmp[16];
                for (int k = 0; k < 16; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f0 = _mm256_loadu_ps(tmp);
                f1 = _mm256_loadu_ps(tmp + 8);
            }
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_loadu_ps(x + i)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(f1, _mm256_loadu_ps(x + i + 8)));
        }
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m256 f;
            if (mh_avx_half8_plain(h)) f = mh_avx_half8(h);
            else {
                float tmp[8];
                for (int k = 0; k < 8; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f = _mm256_loadu_ps(tmp);
            }
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f, _mm256_loadu_ps(x + i)));
        }
        float acc = mh_avx_hsum(_mm256_add_ps(a0, a1));
        for (; i < n_in; i++) acc += mh_f16_to_f32(row[i]) * x[i];
        y[r] = acc;
    }
}

static inline void mh_avx_mv_f16_2(float *y0, float *y1, const void *W,
                                   const float *x0, const float *x1, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(row + i + 8));
            __m256 f0, f1;
            if (mh_avx_half8_plain(h0) && mh_avx_half8_plain(h1)) {
                f0 = mh_avx_half8(h0);
                f1 = mh_avx_half8(h1);
            } else {
                float tmp[16];
                for (int k = 0; k < 16; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f0 = _mm256_loadu_ps(tmp);
                f1 = _mm256_loadu_ps(tmp + 8);
            }
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_loadu_ps(x0 + i)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(f0, _mm256_loadu_ps(x1 + i)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(f1, _mm256_loadu_ps(x0 + i + 8)));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(f1, _mm256_loadu_ps(x1 + i + 8)));
        }
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m256 f;
            if (mh_avx_half8_plain(h)) f = mh_avx_half8(h);
            else {
                float tmp[8];
                for (int k = 0; k < 8; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f = _mm256_loadu_ps(tmp);
            }
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f, _mm256_loadu_ps(x0 + i)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(f, _mm256_loadu_ps(x1 + i)));
        }
        float s0 = mh_avx_hsum(_mm256_add_ps(a0, a1));
        float s1 = mh_avx_hsum(_mm256_add_ps(b0, b1));
        for (; i < n_in; i++) {
            float f = mh_f16_to_f32(row[i]);
            s0 += f * x0[i];
            s1 += f * x1[i];
        }
        y0[r] = s0;
        y1[r] = s1;
    }
}

/* BF16 is the top 16 bits of a float */
static inline void mh_avx_mv_bf16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i z = _mm_setzero_si128();
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(row + i + 8));
            __m256 f0 = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h0, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h0, z), 16)));
            __m256 f1 = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h1, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h1, z), 16)));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_loadu_ps(x + i)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(f1, _mm256_loadu_ps(x + i + 8)));
        }
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m256 f = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h, z), 16)));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f, _mm256_loadu_ps(x + i)));
        }
        float acc = mh_avx_hsum(_mm256_add_ps(a0, a1));
        for (; i < n_in; i++) acc += mh_bf16_to_f32(row[i]) * x[i];
        y[r] = acc;
    }
}

static inline void mh_avx_mv_bf16_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i z = _mm_setzero_si128();
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m128i h0 = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i h1 = _mm_loadu_si128((const __m128i *)(row + i + 8));
            __m256 f0 = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h0, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h0, z), 16)));
            __m256 f1 = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h1, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h1, z), 16)));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_loadu_ps(x0 + i)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(f0, _mm256_loadu_ps(x1 + i)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(f1, _mm256_loadu_ps(x0 + i + 8)));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(f1, _mm256_loadu_ps(x1 + i + 8)));
        }
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m256 f = _mm256_castsi256_ps(_mm256_set_m128i(
                _mm_slli_epi32(_mm_unpackhi_epi16(h, z), 16), _mm_slli_epi32(_mm_unpacklo_epi16(h, z), 16)));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f, _mm256_loadu_ps(x0 + i)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(f, _mm256_loadu_ps(x1 + i)));
        }
        float s0 = mh_avx_hsum(_mm256_add_ps(a0, a1));
        float s1 = mh_avx_hsum(_mm256_add_ps(b0, b1));
        for (; i < n_in; i++) {
            float f = mh_bf16_to_f32(row[i]);
            s0 += f * x0[i];
            s1 += f * x1[i];
        }
        y0[r] = s0;
        y1[r] = s1;
    }
}

/* Q4_0: nibbles around a centre of 8, taken off as signed bytes so one pass
 * gives the exact sum with no row-sum correction. */
static inline void mh_avx_mv_q4_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i off8 = _mm_set1_epi8(8);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[b].qs);
            float d = mh_f16_to_f32(row[b].d);
            __m256 vd = _mm256_set1_ps(d);
            mh_avx_acc16s(_mm_sub_epi8(_mm_and_si128(qs, m0f), off8), xp, &a0, &a1, vd);
            mh_avx_acc16s(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), off8), xp + 16, &a1, &a0, vd);
        }
        y[r] = mh_avx_hsum(_mm256_add_ps(a0, a1));
    }
}

static inline void mh_avx_mv_q4_0_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i off8 = _mm_set1_epi8(8);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        for (int blk = 0; blk < nb; blk++) {
            const float *p0 = x0 + (size_t)blk * MH_QK;
            const float *p1 = x1 + (size_t)blk * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[blk].qs);
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[blk].d));
            __m128i lo = _mm_sub_epi8(_mm_and_si128(qs, m0f), off8);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), off8);
            mh_avx_acc16s(lo, p0, &a0, &a1, vd);
            mh_avx_acc16s(lo, p1, &b0, &b1, vd);
            mh_avx_acc16s(hi, p0 + 16, &a1, &a0, vd);
            mh_avx_acc16s(hi, p1 + 16, &b1, &b0, vd);
        }
        y0[r] = mh_avx_hsum(_mm256_add_ps(a0, a1));
        y1[r] = mh_avx_hsum(_mm256_add_ps(b0, b1));
    }
}

/* Q4_K */
static inline void mh_avx_mv_q4_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 32);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *qs = row[b].qs;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            const float *xsb = xs + (size_t)b * 8;
            int is = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, m0, sc1, m1;
                mh_q4_k_scale_min(is + 0, row[b].scales, &sc0, &m0);
                mh_q4_k_scale_min(is + 1, row[b].scales, &sc1, &m1);
                __m128i qa = _mm_loadu_si128((const __m128i *)qs);
                __m128i qb = _mm_loadu_si128((const __m128i *)(qs + 16));
                __m256 v0 = _mm256_set1_ps(d * (float)sc0);
                __m256 v1 = _mm256_set1_ps(d * (float)sc1);
                const float *x0 = xp + (size_t)j * 64;
                mh_avx_acc16(_mm_and_si128(qa, m0f), x0, &a0, &a1, v0);
                mh_avx_acc16(_mm_and_si128(qb, m0f), x0 + 16, &a1, &a0, v0);
                mh_avx_acc16(_mm_and_si128(_mm_srli_epi16(qa, 4), m0f), x0 + 32, &a0, &a1, v1);
                mh_avx_acc16(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f), x0 + 48, &a1, &a0, v1);
                mins += (dm * (float)m0) * xsb[j * 2 + 0];
                mins += (dm * (float)m1) * xsb[j * 2 + 1];
                qs += 32;
                is += 2;
            }
        }
        y[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - mins;
    }
}

/* Q6_K */
static inline void mh_avx_mv_q6_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 16);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *ql = row[b].ql;
            const uint8_t *qh = row[b].qh;
            const int8_t  *sc = row[b].scales;
            float d = mh_f16_to_f32(row[b].d);
            const float *xsb = xs + (size_t)b * 16;
            for (int half = 0; half < 2; half++) {
                const float *xh = xp + (size_t)half * 128;
                __m128i ql01 = _mm_loadu_si128((const __m128i *)ql);
                __m128i ql23 = _mm_loadu_si128((const __m128i *)(ql + 16));
                __m128i ql45 = _mm_loadu_si128((const __m128i *)(ql + 32));
                __m128i ql67 = _mm_loadu_si128((const __m128i *)(ql + 48));
                __m128i h0 = _mm_loadu_si128((const __m128i *)qh);
                __m128i h1 = _mm_loadu_si128((const __m128i *)(qh + 16));
                __m128i lo01 = _mm_and_si128(ql01, m0f);
                __m128i lo23 = _mm_and_si128(ql23, m0f);
                __m128i lo45 = _mm_and_si128(ql45, m0f);
                __m128i lo67 = _mm_and_si128(ql67, m0f);
                __m128i hi01 = _mm_and_si128(_mm_srli_epi16(ql01, 4), m0f);
                __m128i hi23 = _mm_and_si128(_mm_srli_epi16(ql23, 4), m0f);
                __m128i hi45 = _mm_and_si128(_mm_srli_epi16(ql45, 4), m0f);
                __m128i hi67 = _mm_and_si128(_mm_srli_epi16(ql67, 4), m0f);
                __m128i c0a = _mm_or_si128(lo01, _mm_slli_epi16(_mm_and_si128(h0, m03), 4));
                __m128i c0b = _mm_or_si128(lo23, _mm_slli_epi16(_mm_and_si128(h1, m03), 4));
                __m128i c1a = _mm_or_si128(lo45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 2), m03), 4));
                __m128i c1b = _mm_or_si128(lo67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 2), m03), 4));
                __m128i c2a = _mm_or_si128(hi01, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 4), m03), 4));
                __m128i c2b = _mm_or_si128(hi23, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 4), m03), 4));
                __m128i c3a = _mm_or_si128(hi45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 6), m03), 4));
                __m128i c3b = _mm_or_si128(hi67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 6), m03), 4));
                for (int set = 0; set < 4; set++) {
                    const float *xv = xh + (size_t)set * 32;
                    int sub = half * 8 + set * 2;
                    float ds0 = d * (float)sc[sub];
                    float ds1 = d * (float)sc[sub + 1];
                    __m128i ca, cb;
                    switch (set) {
                    case 0: ca = c0a; cb = c0b; break;
                    case 1: ca = c1a; cb = c1b; break;
                    case 2: ca = c2a; cb = c2b; break;
                    default: ca = c3a; cb = c3b; break;
                    }
                    mh_avx_acc16(ca, xv, &a0, &a1, _mm256_set1_ps(ds0));
                    mh_avx_acc16(cb, xv + 16, &a1, &a0, _mm256_set1_ps(ds1));
                    /* q is stored around a centre of 32 */
                    bias += 32.0f * (ds0 * xsb[sub] + ds1 * xsb[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - bias;
    }
}

/* --- two tokens, one decode ------------------------------------------------ */

static inline void mh_avx_mv_q4_k_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 32);
    mh_fused_xs(xs1, x1, n_in, 32);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        float mins0 = 0.0f, mins1 = 0.0f;
        for (int blk = 0; blk < nb; blk++) {
            const uint8_t *qs = row[blk].qs;
            float d = mh_f16_to_f32(row[blk].d);
            float dm = mh_f16_to_f32(row[blk].dmin);
            const float *sb0 = xs0 + (size_t)blk * 8;
            const float *sb1 = xs1 + (size_t)blk * 8;
            const float *p0 = x0 + (size_t)blk * MH_QK_K;
            const float *p1 = x1 + (size_t)blk * MH_QK_K;
            int is = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, mn0, sc1, mn1;
                mh_q4_k_scale_min(is + 0, row[blk].scales, &sc0, &mn0);
                mh_q4_k_scale_min(is + 1, row[blk].scales, &sc1, &mn1);
                __m128i qa = _mm_loadu_si128((const __m128i *)qs);
                __m128i qb = _mm_loadu_si128((const __m128i *)(qs + 16));
                __m128i la = _mm_and_si128(qa, m0f);
                __m128i lb = _mm_and_si128(qb, m0f);
                __m128i ha = _mm_and_si128(_mm_srli_epi16(qa, 4), m0f);
                __m128i hb = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
                __m256 v0 = _mm256_set1_ps(d * (float)sc0);
                __m256 v1 = _mm256_set1_ps(d * (float)sc1);
                mh_avx_acc16(la, p0, &a0, &a1, v0);
                mh_avx_acc16(la, p1, &b0, &b1, v0);
                mh_avx_acc16(lb, p0 + 16, &a1, &a0, v0);
                mh_avx_acc16(lb, p1 + 16, &b1, &b0, v0);
                mh_avx_acc16(ha, p0 + 32, &a0, &a1, v1);
                mh_avx_acc16(ha, p1 + 32, &b0, &b1, v1);
                mh_avx_acc16(hb, p0 + 48, &a1, &a0, v1);
                mh_avx_acc16(hb, p1 + 48, &b1, &b0, v1);
                mins0 += dm * ((float)mn0 * sb0[j * 2] + (float)mn1 * sb0[j * 2 + 1]);
                mins1 += dm * ((float)mn0 * sb1[j * 2] + (float)mn1 * sb1[j * 2 + 1]);
                qs += 32;
                is += 2;
                p0 += 64;
                p1 += 64;
            }
        }
        y0[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - mins0;
        y1[r] = mh_avx_hsum(_mm256_add_ps(b0, b1)) - mins1;
    }
}

static inline void mh_avx_mv_q6_k_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 16);
    mh_fused_xs(xs1, x1, n_in, 16);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        float bias0 = 0.0f, bias1 = 0.0f;
        for (int blk = 0; blk < nb; blk++) {
            const uint8_t *ql = row[blk].ql;
            const uint8_t *qh = row[blk].qh;
            const int8_t  *sc = row[blk].scales;
            float d = mh_f16_to_f32(row[blk].d);
            const float *sb0 = xs0 + (size_t)blk * 16;
            const float *sb1 = xs1 + (size_t)blk * 16;
            const float *base0 = x0 + (size_t)blk * MH_QK_K;
            const float *base1 = x1 + (size_t)blk * MH_QK_K;
            for (int half = 0; half < 2; half++) {
                const float *xh0 = base0 + (size_t)half * 128;
                const float *xh1 = base1 + (size_t)half * 128;
                __m128i ql01 = _mm_loadu_si128((const __m128i *)ql);
                __m128i ql23 = _mm_loadu_si128((const __m128i *)(ql + 16));
                __m128i ql45 = _mm_loadu_si128((const __m128i *)(ql + 32));
                __m128i ql67 = _mm_loadu_si128((const __m128i *)(ql + 48));
                __m128i h0 = _mm_loadu_si128((const __m128i *)qh);
                __m128i h1 = _mm_loadu_si128((const __m128i *)(qh + 16));
                __m128i lo01 = _mm_and_si128(ql01, m0f);
                __m128i lo23 = _mm_and_si128(ql23, m0f);
                __m128i lo45 = _mm_and_si128(ql45, m0f);
                __m128i lo67 = _mm_and_si128(ql67, m0f);
                __m128i hi01 = _mm_and_si128(_mm_srli_epi16(ql01, 4), m0f);
                __m128i hi23 = _mm_and_si128(_mm_srli_epi16(ql23, 4), m0f);
                __m128i hi45 = _mm_and_si128(_mm_srli_epi16(ql45, 4), m0f);
                __m128i hi67 = _mm_and_si128(_mm_srli_epi16(ql67, 4), m0f);
                __m128i c0a = _mm_or_si128(lo01, _mm_slli_epi16(_mm_and_si128(h0, m03), 4));
                __m128i c0b = _mm_or_si128(lo23, _mm_slli_epi16(_mm_and_si128(h1, m03), 4));
                __m128i c1a = _mm_or_si128(lo45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 2), m03), 4));
                __m128i c1b = _mm_or_si128(lo67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 2), m03), 4));
                __m128i c2a = _mm_or_si128(hi01, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 4), m03), 4));
                __m128i c2b = _mm_or_si128(hi23, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 4), m03), 4));
                __m128i c3a = _mm_or_si128(hi45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 6), m03), 4));
                __m128i c3b = _mm_or_si128(hi67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 6), m03), 4));
                for (int set = 0; set < 4; set++) {
                    const float *v0p = xh0 + (size_t)set * 32;
                    const float *v1p = xh1 + (size_t)set * 32;
                    int sub = half * 8 + set * 2;
                    float ds0 = d * (float)sc[sub];
                    float ds1 = d * (float)sc[sub + 1];
                    __m128i ca, cb;
                    switch (set) {
                    case 0: ca = c0a; cb = c0b; break;
                    case 1: ca = c1a; cb = c1b; break;
                    case 2: ca = c2a; cb = c2b; break;
                    default: ca = c3a; cb = c3b; break;
                    }
                    __m256 s0 = _mm256_set1_ps(ds0), s1 = _mm256_set1_ps(ds1);
                    mh_avx_acc16(ca, v0p, &a0, &a1, s0);
                    mh_avx_acc16(ca, v1p, &b0, &b1, s0);
                    mh_avx_acc16(cb, v0p + 16, &a1, &a0, s1);
                    mh_avx_acc16(cb, v1p + 16, &b1, &b0, s1);
                    bias0 += 32.0f * (ds0 * sb0[sub] + ds1 * sb0[sub + 1]);
                    bias1 += 32.0f * (ds0 * sb1[sub] + ds1 * sb1[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y0[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - bias0;
        y1[r] = mh_avx_hsum(_mm256_add_ps(b0, b1)) - bias1;
    }
}

static inline void mh_avx_mv_q8_0_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q8_0 *w = (const mh_block_q8_0 *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q8_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        for (int blk = 0; blk < nb; blk++) {
            const float *p0 = x0 + (size_t)blk * MH_QK;
            const float *p1 = x1 + (size_t)blk * MH_QK;
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[blk].d));
            __m128i q = _mm_loadu_si128((const __m128i *)row[blk].qs);
            __m128i q2 = _mm_loadu_si128((const __m128i *)(row[blk].qs + 16));
            mh_avx_acc16s(q, p0, &a0, &a1, vd);
            mh_avx_acc16s(q, p1, &b0, &b1, vd);
            mh_avx_acc16s(q2, p0 + 16, &a1, &a0, vd);
            mh_avx_acc16s(q2, p1 + 16, &b1, &b0, vd);
        }
        y0[r] = mh_avx_hsum(_mm256_add_ps(a0, a1));
        y1[r] = mh_avx_hsum(_mm256_add_ps(b0, b1));
    }
}

/* Q8_0 */
static inline void mh_avx_mv_q8_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q8_0 *w = (const mh_block_q8_0 *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q8_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[b].d));
            __m128i q = _mm_loadu_si128((const __m128i *)row[b].qs);
            __m128i q2 = _mm_loadu_si128((const __m128i *)(row[b].qs + 16));
            mh_avx_acc16s(q, xp, &a0, &a1, vd);
            mh_avx_acc16s(q2, xp + 16, &a1, &a0, vd);
        }
        y[r] = mh_avx_hsum(_mm256_add_ps(a0, a1));
    }
}

/* Q5_0 */
static inline const uint8_t *mh_avx_bit_table(void)
{
    static uint8_t tab[256][8];
    static int ready;
    if (!ready) {
        for (int b = 0; b < 256; b++)
            for (int i = 0; i < 8; i++)
                tab[b][i] = ((b >> i) & 1) ? 0x10 : 0x00;
        ready = 1;
    }
    return &tab[0][0];
}

static inline void mh_avx_mv_q5_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    const uint8_t *bt = mh_avx_bit_table();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[b].qs);
            __m128i lo = _mm_and_si128(qs, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m0f);
            const uint8_t *qh = row[b].qh;
            __m128i b0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[0] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[1] * 8)));
            __m128i b1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[2] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[3] * 8)));
            float d = mh_f16_to_f32(row[b].d);
            __m256 vd = _mm256_set1_ps(d);
            mh_avx_acc16(_mm_or_si128(lo, b0), xp, &a0, &a1, vd);
            mh_avx_acc16(_mm_or_si128(hi, b1), xp + 16, &a1, &a0, vd);
            bias += 16.0f * d * xs[b];
        }
        y[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - bias;
    }
}

static inline void mh_avx_mv_q5_0_2(float *y0, float *y1, const void *W,
                                    const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, MH_QK);
    mh_fused_xs(xs1, x1, n_in, MH_QK);
    const uint8_t *bt = mh_avx_bit_table();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        float bias0 = 0.0f, bias1 = 0.0f;
        for (int blk = 0; blk < nb; blk++) {
            const float *p0 = x0 + (size_t)blk * MH_QK;
            const float *p1 = x1 + (size_t)blk * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[blk].qs);
            __m128i lo = _mm_and_si128(qs, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m0f);
            const uint8_t *qh = row[blk].qh;
            __m128i bit0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[0] * 8)),
                                              _mm_loadl_epi64((const __m128i *)(bt + qh[1] * 8)));
            __m128i bit1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[2] * 8)),
                                              _mm_loadl_epi64((const __m128i *)(bt + qh[3] * 8)));
            float d = mh_f16_to_f32(row[blk].d);
            __m256 vd = _mm256_set1_ps(d);
            __m128i clo = _mm_or_si128(lo, bit0);
            __m128i chi = _mm_or_si128(hi, bit1);
            mh_avx_acc16(clo, p0, &a0, &a1, vd);
            mh_avx_acc16(clo, p1, &b0, &b1, vd);
            mh_avx_acc16(chi, p0 + 16, &a1, &a0, vd);
            mh_avx_acc16(chi, p1 + 16, &b1, &b0, vd);
            bias0 += 16.0f * d * xs0[blk];
            bias1 += 16.0f * d * xs1[blk];
        }
        y0[r] = mh_avx_hsum(_mm256_add_ps(a0, a1)) - bias0;
        y1[r] = mh_avx_hsum(_mm256_add_ps(b0, b1)) - bias1;
    }
}

#endif
