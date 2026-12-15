/* AVX2 + FMA backend. The dot product is hand-written assembly in dot_f32_avx2.S. */
#include <immintrin.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"

float mh_dot_f32_avx2(const float *a, const float *b, int n); /* dot_f32_avx2.S */

static float x_dot(const float *a, const float *b, int n) { return mh_dot_f32_avx2(a, b, n); }

/* dequant with 256-bit integer widening: q8_0 blocks of 32 */
static void x_dec_q8_0(float *dst, const void *src, int n)
{
    const mh_block_q8_0 *blk = (const mh_block_q8_0 *)src;
    int nb = n / MH_QK;
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(blk[i].d);
        __m256 vd = _mm256_set1_ps(d);
        for (int j = 0; j < MH_QK; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(blk[i].qs + j));
            __m256i w32 = _mm256_cvtepi8_epi32(q8);
            __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(w32), vd);
            _mm256_storeu_ps(dst + (size_t)i * MH_QK + j, v);
        }
    }
}

/* dequant with 256-bit float NEGATIVE/ADD sequence for q4_0 nibbles */
static void x_dec_q4_0(float *dst, const void *src, int n)
{
    const mh_block_q4_0 *blk = (const mh_block_q4_0 *)src;
    int nb = n / MH_QK;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(blk[i].d);
        __m256 vd = _mm256_set1_ps(d);
        __m128i q = _mm_loadu_si128((const __m128i *)blk[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mask), off);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), off);
        __m256i lo32 = _mm256_cvtepi8_epi32(lo);
        __m256i hi32 = _mm256_cvtepi8_epi32(hi);
        float *row = dst + (size_t)i * MH_QK;
        _mm256_storeu_ps(row, _mm256_mul_ps(_mm256_cvtepi32_ps(lo32), vd));
        _mm256_storeu_ps(row + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd));
        _mm256_storeu_ps(row + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(hi32), vd));
        _mm256_storeu_ps(row + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd));
    }
}

static void x_dequant(float *dst, const void *src, int n, int type)
{
    if (type == MH_T_Q8_0) { x_dec_q8_0(dst, src, n); return; }
    if (type == MH_T_Q4_0) { x_dec_q4_0(dst, src, n); return; }
    mh_dec_any(dst, src, n, type);
}

static void x_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(2, 3, 0, 1)));
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / __builtin_sqrtf(sum / (float)n + eps);
    __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vs);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * scale * w[i];
}

static inline float hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* 32 four-bit codes: scale*q folded in, multiplied by x, added to acc.
 * The scale is applied before the sum, so one horizontal per row is enough. */
static inline __m256 q4_fma(__m256i q4, const float *xp, __m256 acc,
                           __m256 s_lo, __m256 s_hi)
{
    __m128i a = _mm256_castsi256_si128(q4);
    __m128i b = _mm256_extracti128_si256(q4, 1);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a)), s_lo),
                          _mm256_loadu_ps(xp), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a, 8))), s_lo),
                          _mm256_loadu_ps(xp + 8), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), s_hi),
                          _mm256_loadu_ps(xp + 16), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8))), s_hi),
                          _mm256_loadu_ps(xp + 24), acc);
    return acc;
}

/* Same work split over two accumulators. One chain of four dependent adds
 * costs four times the add latency per 32 weights; two chains halve that. */
static inline void q4_fma2(__m256i q4, const float *xp, __m256 *a, __m256 *b,
                           __m256 s_lo, __m256 s_hi)
{
    __m128i lo = _mm256_castsi256_si128(q4);
    __m128i hi = _mm256_extracti128_si256(q4, 1);
    *a = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), s_lo),
                         _mm256_loadu_ps(xp), *a);
    *b = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), s_lo),
                         _mm256_loadu_ps(xp + 8), *b);
    *a = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), s_hi),
                         _mm256_loadu_ps(xp + 16), *a);
    *b = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), s_hi),
                         _mm256_loadu_ps(xp + 24), *b);
}



/* Q4_K: 256 weights per block, sub-block scales and mins, nibbles in bytes */
static void x_mv_q4_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 32);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        /* four accumulation chains, not two: one chain cannot fill the FMA
         * pipeline on its own, because each add waits four cycles for the
         * one before it. Two blocks are unrolled so the chains get work. */
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *qs = row[b].qs;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            const float *xsb = xs + (size_t)b * 8;
            for (int j = 0; j < 4; j += 2) {
                uint8_t sc0, m0, sc1, m1, sc2, m2, sc3, m3;
                mh_q4_k_scale_min(j * 2 + 0, row[b].scales, &sc0, &m0);
                mh_q4_k_scale_min(j * 2 + 1, row[b].scales, &sc1, &m1);
                mh_q4_k_scale_min(j * 2 + 2, row[b].scales, &sc2, &m2);
                mh_q4_k_scale_min(j * 2 + 3, row[b].scales, &sc3, &m3);
                __m256i qa = _mm256_loadu_si256((const __m256i *)qs);
                __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32));
                const float *x0 = xp + (size_t)j * 64;
                q4_fma2(_mm256_and_si256(qa, m0f), x0, &a0, &a1,
                        _mm256_set1_ps(d * (float)sc0), _mm256_set1_ps(d * (float)sc0));
                q4_fma2(_mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f), x0 + 32, &a2, &a3,
                        _mm256_set1_ps(d * (float)sc1), _mm256_set1_ps(d * (float)sc1));
                q4_fma2(_mm256_and_si256(qb, m0f), x0 + 64, &a2, &a3,
                        _mm256_set1_ps(d * (float)sc2), _mm256_set1_ps(d * (float)sc2));
                q4_fma2(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), x0 + 96, &a0, &a1,
                        _mm256_set1_ps(d * (float)sc3), _mm256_set1_ps(d * (float)sc3));
                mins += (dm * (float)m0) * xsb[j * 2 + 0];
                mins += (dm * (float)m1) * xsb[j * 2 + 1];
                mins += (dm * (float)m2) * xsb[j * 2 + 2];
                mins += (dm * (float)m3) * xsb[j * 2 + 3];
                qs += 64;
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) - mins;
    }
}

/* Q6_K: 16 weights per sub-block; 4 low bits in ql, 2 high bits in qh */
static void x_mv_q6_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 16);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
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
                __m256i ql01 = _mm256_loadu_si256((const __m256i *)ql);
                __m256i q23 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                __m256i h32 = _mm256_loadu_si256((const __m256i *)qh);
                __m256i lo01 = _mm256_and_si256(ql01, m0f);
                __m256i lo23 = _mm256_and_si256(q23, m0f);
                __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(ql01, 4), m0f);
                __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), m0f);
                __m256i c0 = _mm256_or_si256(lo01, _mm256_slli_epi16(_mm256_and_si256(h32, m03), 4));
                __m256i c1 = _mm256_or_si256(lo23, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 2), m03), 4));
                __m256i c2 = _mm256_or_si256(hi01, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 4), m03), 4));
                __m256i c3 = _mm256_or_si256(hi23, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 6), m03), 4));
                const __m256i codes[4] = { c0, c1, c2, c3 };
                for (int set = 0; set < 4; set++) {
                    int sub = half * 8 + set * 2;
                    float ds0 = d * (float)sc[sub];
                    float ds1 = d * (float)sc[sub + 1];
                    q4_fma2(codes[set], xh + (size_t)set * 32, &a0, &a1,
                            _mm256_set1_ps(ds0), _mm256_set1_ps(ds1));
                    /* q is stored around a centre of 32 */
                    bias += 32.0f * (ds0 * xsb[sub] + ds1 * xsb[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1)) - bias;
    }
}

/* --- two tokens, one decode ------------------------------------------------ */
/* The codes and the sub-block scales are unpacked once and multiplied by
 * both x vectors, so the second token pays for the multiplies only. */

static void x2_mv_q4_k(float *y0, float *y1, const void *W,
                       const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 32);
    mh_fused_xs(xs1, x1, n_in, 32);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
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
                __m256i q = _mm256_loadu_si256((const __m256i *)qs);
                __m256i lo = _mm256_and_si256(q, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m256 v0 = _mm256_set1_ps(d * (float)sc0);
                __m256 v1 = _mm256_set1_ps(d * (float)sc1);
                q4_fma2(lo, p0, &a0, &a1, v0, v0);
                q4_fma2(lo, p1, &b0, &b1, v0, v0);
                q4_fma2(hi, p0 + 32, &a1, &a0, v1, v1);
                q4_fma2(hi, p1 + 32, &b1, &b0, v1, v1);
                mins0 += dm * ((float)mn0 * sb0[j * 2] + (float)mn1 * sb0[j * 2 + 1]);
                mins1 += dm * ((float)mn0 * sb1[j * 2] + (float)mn1 * sb1[j * 2 + 1]);
                qs += 32;
                is += 2;
                p0 += 64;
                p1 += 64;
            }
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1)) - mins0;
        y1[r] = hsum256(_mm256_add_ps(b0, b1)) - mins1;
    }
}

/* Q4_K, four tokens: the codes are unpacked once and feed four x vectors.
 * Eight accumulator registers stay live at once, so this variant shows whether
 * the weight read or the register file is now the limit. */
static void x4_mv_q4_k(float *y0, float *y1, float *y2, float *y3, const void *W,
                       const float *x0, const float *x1, const float *x2, const float *x3,
                       int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) {
        mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out);
        mh_mv_zero(y2, n_out); mh_mv_zero(y3, n_out);
        return;
    }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    float xs2[MH_FUSED_XS_MAX], xs3[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 32);
    mh_fused_xs(xs1, x1, n_in, 32);
    mh_fused_xs(xs2, x2, n_in, 32);
    mh_fused_xs(xs3, x3, n_in, 32);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        float mins0 = 0.0f, mins1 = 0.0f, mins2 = 0.0f, mins3 = 0.0f;
        for (int blk = 0; blk < nb; blk++) {
            const uint8_t *qs = row[blk].qs;
            float d = mh_f16_to_f32(row[blk].d);
            float dm = mh_f16_to_f32(row[blk].dmin);
            const float *sb0 = xs0 + (size_t)blk * 8;
            const float *sb1 = xs1 + (size_t)blk * 8;
            const float *sb2 = xs2 + (size_t)blk * 8;
            const float *sb3 = xs3 + (size_t)blk * 8;
            const float *p0 = x0 + (size_t)blk * MH_QK_K;
            const float *p1 = x1 + (size_t)blk * MH_QK_K;
            const float *p2 = x2 + (size_t)blk * MH_QK_K;
            const float *p3 = x3 + (size_t)blk * MH_QK_K;
            int is = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, mn0, sc1, mn1;
                mh_q4_k_scale_min(is + 0, row[blk].scales, &sc0, &mn0);
                mh_q4_k_scale_min(is + 1, row[blk].scales, &sc1, &mn1);
                __m256i q = _mm256_loadu_si256((const __m256i *)qs);
                __m256i lo = _mm256_and_si256(q, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m256 v0 = _mm256_set1_ps(d * (float)sc0);
                __m256 v1 = _mm256_set1_ps(d * (float)sc1);
                q4_fma2(lo, p0, &a0, &a1, v0, v0);
                q4_fma2(lo, p1, &b0, &b1, v0, v0);
                q4_fma2(lo, p2, &c0, &c1, v0, v0);
                q4_fma2(lo, p3, &d0, &d1, v0, v0);
                q4_fma2(hi, p0 + 32, &a1, &a0, v1, v1);
                q4_fma2(hi, p1 + 32, &b1, &b0, v1, v1);
                q4_fma2(hi, p2 + 32, &c1, &c0, v1, v1);
                q4_fma2(hi, p3 + 32, &d1, &d0, v1, v1);
                mins0 += dm * ((float)mn0 * sb0[j * 2] + (float)mn1 * sb0[j * 2 + 1]);
                mins1 += dm * ((float)mn0 * sb1[j * 2] + (float)mn1 * sb1[j * 2 + 1]);
                mins2 += dm * ((float)mn0 * sb2[j * 2] + (float)mn1 * sb2[j * 2 + 1]);
                mins3 += dm * ((float)mn0 * sb3[j * 2] + (float)mn1 * sb3[j * 2 + 1]);
                qs += 32;
                is += 2;
                p0 += 64;
                p1 += 64;
                p2 += 64;
                p3 += 64;
            }
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1)) - mins0;
        y1[r] = hsum256(_mm256_add_ps(b0, b1)) - mins1;
        y2[r] = hsum256(_mm256_add_ps(c0, c1)) - mins2;
        y3[r] = hsum256(_mm256_add_ps(d0, d1)) - mins3;
    }
}

/* --- batched prompt: one weight block against eight tokens -----------------
 *
 * The 4-bit code is widened to float once and used by eight token vectors, so
 * the widening (two converts and a scale multiply per 8 weights) is paid once
 * per eight tokens instead of once per token. Eight accumulators stay live, one
 * per token, which is what fits next to the code register. */
#define MH_BATCH_TILE 8

#define MH_Q4K_TILE_FMA(CV, XOFF)                                                  \
    do {                                                                           \
        acc0 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[0] + (XOFF)), acc0);          \
        acc1 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[1] + (XOFF)), acc1);          \
        acc2 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[2] + (XOFF)), acc2);          \
        acc3 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[3] + (XOFF)), acc3);          \
        acc4 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[4] + (XOFF)), acc4);          \
        acc5 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[5] + (XOFF)), acc5);          \
        acc6 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[6] + (XOFF)), acc6);          \
        acc7 = _mm256_fmadd_ps(CV, _mm256_loadu_ps(xv[7] + (XOFF)), acc7);          \
    } while (0)

static void xb_mv_q4_k8(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || n_tok <= 0) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 8;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;

    /* sum of x over each 32-value group, one row per token: the min term of a
     * Q4_K value is dmin*m*sum(x), and these sums do not depend on the row */
    float *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float *sfl = mh_alloc(sizeof(float) * (size_t)ng);   /* per row: d*scale */
    float *mfl = mh_alloc(sizeof(float) * (size_t)ng);   /* per row: dmin*min */
    if (!xs || !sfl || !mfl) {
        mh_free(xs); mh_free(sfl); mh_free(mfl);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++)
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 32);

    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        /* the scales and mins of this row, as floats, once for every token */
        for (int b = 0; b < nb; b++) {
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            for (int g = 0; g < 8; g++) {
                uint8_t s, m;
                mh_q4_k_scale_min(g, row[b].scales, &s, &m);
                sfl[b * 8 + g] = d * (float)s;
                mfl[b * 8 + g] = dm * (float)m;
            }
        }
        for (int t0 = 0; t0 < n_tok; t0 += MH_BATCH_TILE) {
            const int nt = MH_MIN(MH_BATCH_TILE, n_tok - t0);
            /* the tail reuses the last token's vector: its results are not
             * stored, so the tile can always run eight wide */
            const float *xv[MH_BATCH_TILE];
            for (int k = 0; k < MH_BATCH_TILE; k++)
                xv[k] = x[t0 + (k < nt ? k : nt - 1)];
            float mins[MH_BATCH_TILE];
            for (int k = 0; k < MH_BATCH_TILE; k++) {
                const float *sx = xs + (size_t)(t0 + (k < nt ? k : nt - 1)) * ng;
                __m256 nv = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++)
                    nv = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + b * 8),
                                         _mm256_loadu_ps(sx + b * 8), nv);
                mins[k] = hsum256(nv);
            }

            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
            __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs = row[b].qs;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *qp = qs + (size_t)(g / 2) * 32;
                    const int high = g & 1;
                    const __m256 vscale = _mm256_set1_ps(sfl[b * 8 + g]);
                    for (int c = 0; c < 4; c++) {
                        __m128i bytes = _mm_loadl_epi64((const __m128i *)(qp + c * 8));
                        bytes = high ? _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f128)
                                     : _mm_and_si128(bytes, m0f128);
                        __m256 cv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
                                                  vscale);
                        MH_Q4K_TILE_FMA(cv, (size_t)b * MH_QK_K + (size_t)g * 32 + (size_t)c * 8);
                    }
                }
            }
            const __m256 sums[MH_BATCH_TILE] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
            for (int k = 0; k < nt; k++)
                y[t0 + k][r] = hsum256(sums[k]) - mins[k];
        }
    }
    mh_free(xs); mh_free(sfl); mh_free(mfl);
}


/* --- batched prompt: three weight rows live, four tokens ------------------
 *
 * One x vector feeds three multiplies, one per weight row, so per 8 weights
 * and per token the kernel does a third of an x load and one FMA where the
 * single-row tile does a whole one. Twelve accumulators, three code vectors
 * and the x vector fill the sixteen ymm registers, so the tile is four
 * tokens: the code is widened once per four tokens instead of once per eight,
 * and a 44-token slice takes eleven tiles. */
#define MH_TILE3 4

#define MH_Q4K_3ROW(ACC_A, ACC_B, ACC_C, XK)                                     \
    do {                                                                         \
        const __m256 xv = _mm256_loadu_ps(xv3[XK] + off);                        \
        ACC_A = _mm256_fmadd_ps(cv0, xv, ACC_A);                                 \
        ACC_B = _mm256_fmadd_ps(cv1, xv, ACC_B);                                 \
        ACC_C = _mm256_fmadd_ps(cv2, xv, ACC_C);                                 \
    } while (0)

static void xb_mv_q4_k3(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || n_tok <= 0) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 8;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;

    /* sum of x over each 32-value group, one row per token: the min term of a
     * Q4_K value is dmin*m*sum(x), and these sums do not depend on the row */
    float *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float *sfl = mh_alloc(sizeof(float) * (size_t)ng * 3);  /* three rows */
    float *mfl = mh_alloc(sizeof(float) * (size_t)ng * 3);
    if (!xs || !sfl || !mfl) {
        mh_free(xs); mh_free(sfl); mh_free(mfl);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++)
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 32);

    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r += 3) {
        /* a row count that is not a multiple of three leaves the last group
         * short: the extra sets are computed and thrown away, never stored */
        const int nrows = MH_MIN(3, n_out - r);
        const mh_block_q4_k *row[3];
        for (int ri = 0; ri < 3; ri++)
            row[ri] = w + (size_t)(r + (ri < nrows ? ri : nrows - 1)) * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            for (int ri = 0; ri < 3; ri++) {
                const mh_block_q4_k *blk = &row[ri][b];
                const float d = mh_f16_to_f32(blk->d);
                const float dm = mh_f16_to_f32(blk->dmin);
                for (int g = 0; g < 8; g++) {
                    uint8_t s, m;
                    mh_q4_k_scale_min(g, blk->scales, &s, &m);
                    sfl[(size_t)ri * ng + b * 8 + g] = d * (float)s;
                    mfl[(size_t)ri * ng + b * 8 + g] = dm * (float)m;
                }
            }
        }
        for (int t0 = 0; t0 < n_tok; t0 += MH_TILE3) {
            const int nt = MH_MIN(MH_TILE3, n_tok - t0);
            /* the tail reuses the last token's vector: its results are not
             * stored, so the tile can always run four wide */
            const float *xv3[MH_TILE3];
            for (int k = 0; k < MH_TILE3; k++)
                xv3[k] = x[t0 + (k < nt ? k : nt - 1)];
            float mins0[MH_TILE3], mins1[MH_TILE3], mins2[MH_TILE3];
            for (int k = 0; k < MH_TILE3; k++) {
                const float *sx = xs + (size_t)(t0 + (k < nt ? k : nt - 1)) * ng;
                __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
                __m256 n2 = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++) {
                    const __m256 xsb = _mm256_loadu_ps(sx + b * 8);
                    n0 = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + b * 8), xsb, n0);
                    n1 = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + ng + b * 8), xsb, n1);
                    n2 = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + 2 * ng + b * 8), xsb, n2);
                }
                mins0[k] = hsum256(n0);
                mins1[k] = hsum256(n1);
                mins2[k] = hsum256(n2);
            }

            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs0 = row[0][b].qs;
                const uint8_t *qs1 = row[1][b].qs;
                const uint8_t *qs2 = row[2][b].qs;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *qp0 = qs0 + (size_t)(g / 2) * 32;
                    const uint8_t *qp1 = qs1 + (size_t)(g / 2) * 32;
                    const uint8_t *qp2 = qs2 + (size_t)(g / 2) * 32;
                    const int high = g & 1;
                    const __m256 vs0 = _mm256_set1_ps(sfl[b * 8 + g]);
                    const __m256 vs1 = _mm256_set1_ps(sfl[ng + b * 8 + g]);
                    const __m256 vs2 = _mm256_set1_ps(sfl[2 * ng + b * 8 + g]);
                    for (int c = 0; c < 4; c++) {
                        __m128i p0 = _mm_loadl_epi64((const __m128i *)(qp0 + c * 8));
                        __m128i p1 = _mm_loadl_epi64((const __m128i *)(qp1 + c * 8));
                        __m128i p2 = _mm_loadl_epi64((const __m128i *)(qp2 + c * 8));
                        p0 = high ? _mm_and_si128(_mm_srli_epi16(p0, 4), m0f128)
                                  : _mm_and_si128(p0, m0f128);
                        p1 = high ? _mm_and_si128(_mm_srli_epi16(p1, 4), m0f128)
                                  : _mm_and_si128(p1, m0f128);
                        p2 = high ? _mm_and_si128(_mm_srli_epi16(p2, 4), m0f128)
                                  : _mm_and_si128(p2, m0f128);
                        const __m256 cv0 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(p0)), vs0);
                        const __m256 cv1 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(p1)), vs1);
                        const __m256 cv2 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(p2)), vs2);
                        const size_t off = (size_t)b * MH_QK_K + (size_t)g * 32 +
                                           (size_t)c * 8;
                        MH_Q4K_3ROW(a0, b0, c0, 0);
                        MH_Q4K_3ROW(a1, b1, c1, 1);
                        MH_Q4K_3ROW(a2, b2, c2, 2);
                        MH_Q4K_3ROW(a3, b3, c3, 3);
                    }
                }
            }
            const __m256 as[MH_TILE3] = { a0, a1, a2, a3 };
            const __m256 bs[MH_TILE3] = { b0, b1, b2, b3 };
            const __m256 cs[MH_TILE3] = { c0, c1, c2, c3 };
            for (int k = 0; k < nt; k++) {
                y[t0 + k][r] = hsum256(as[k]) - mins0[k];
                if (nrows > 1) y[t0 + k][r + 1] = hsum256(bs[k]) - mins1[k];
                if (nrows > 2) y[t0 + k][r + 2] = hsum256(cs[k]) - mins2[k];
            }
        }
    }
    mh_free(xs); mh_free(sfl); mh_free(mfl);
}

/* --- batched prompt, Q6_K: one weight block against eight tokens ------------
 *
 * Q6_K stores 6 bits per weight: 4 low bits in ql, 2 high bits in qh, one
 * scale per 16 weights, and the code sits around a centre of 32, so a token
 * also needs 32 * d * scale * sum(x over its 16 values). The codes are widened
 * once per block and used by eight tokens, the same shape as the Q4_K tile. */
#define MH_Q6_8(ACC_K, XK)                                                        \
    do {                                                                          \
        const float *p = xv[XK] + off;                                            \
        ACC_K = _mm256_fmadd_ps(cv0, _mm256_loadu_ps(p), ACC_K);                  \
        ACC_K = _mm256_fmadd_ps(cv1, _mm256_loadu_ps(p + 8), ACC_K);              \
        ACC_K = _mm256_fmadd_ps(cv2, _mm256_loadu_ps(p + 16), ACC_K);             \
        ACC_K = _mm256_fmadd_ps(cv3, _mm256_loadu_ps(p + 24), ACC_K);             \
    } while (0)

static void xb_mv_q6_k(float *const *y, const void *W, const float *const *x,
                       int n_tok, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || n_tok <= 0) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 16;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;

    float *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float *sfl = mh_alloc(sizeof(float) * (size_t)ng);   /* d * scale */
    float *bfl = mh_alloc(sizeof(float) * (size_t)ng);   /* 32 * d * scale */
    if (!xs || !sfl || !bfl) {
        mh_free(xs); mh_free(sfl); mh_free(bfl);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++)
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 16);

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            float d = mh_f16_to_f32(row[b].d);
            for (int s = 0; s < 16; s++) {
                sfl[b * 16 + s] = d * (float)row[b].scales[s];
                bfl[b * 16 + s] = 32.0f * sfl[b * 16 + s];
            }
        }
        for (int t0 = 0; t0 < n_tok; t0 += MH_BATCH_TILE) {
            const int nt = MH_MIN(MH_BATCH_TILE, n_tok - t0);
            const float *xv[MH_BATCH_TILE];
            for (int k = 0; k < MH_BATCH_TILE; k++)
                xv[k] = x[t0 + (k < nt ? k : nt - 1)];
            /* the centre-of-32 term, one value per (block, 16-value group) */
            float bias[MH_BATCH_TILE];
            for (int k = 0; k < MH_BATCH_TILE; k++) {
                const float *sx = xs + (size_t)(t0 + (k < nt ? k : nt - 1)) * ng;
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++) {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + b * 16),
                                         _mm256_loadu_ps(sx + b * 16), s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + b * 16 + 8),
                                         _mm256_loadu_ps(sx + b * 16 + 8), s1);
                }
                bias[k] = hsum256(_mm256_add_ps(s0, s1));
            }

            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *ql = row[b].ql;
                const uint8_t *qh = row[b].qh;
                for (int half = 0; half < 2; half++) {
                    __m256i ql01 = _mm256_loadu_si256((const __m256i *)ql);
                    __m256i q23 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                    __m256i h32 = _mm256_loadu_si256((const __m256i *)qh);
                    __m256i lo01 = _mm256_and_si256(ql01, m0f);
                    __m256i lo23 = _mm256_and_si256(q23, m0f);
                    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(ql01, 4), m0f);
                    __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), m0f);
                    __m256i c0 = _mm256_or_si256(lo01, _mm256_slli_epi16(
                        _mm256_and_si256(h32, m03), 4));
                    __m256i c1 = _mm256_or_si256(lo23, _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(h32, 2), m03), 4));
                    __m256i c2 = _mm256_or_si256(hi01, _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(h32, 4), m03), 4));
                    __m256i c3 = _mm256_or_si256(hi23, _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(h32, 6), m03), 4));
                    const __m256i codes[4] = { c0, c1, c2, c3 };
                    for (int set = 0; set < 4; set++) {
                        const int sub = half * 8 + set * 2;
                        const __m256 vs0 = _mm256_set1_ps(sfl[b * 16 + sub]);
                        const __m256 vs1 = _mm256_set1_ps(sfl[b * 16 + sub + 1]);
                        const __m128i lo = _mm256_castsi256_si128(codes[set]);
                        const __m128i hi = _mm256_extracti128_si256(codes[set], 1);
                        const __m256 cv0 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vs0);
                        const __m256 cv1 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vs0);
                        const __m256 cv2 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vs1);
                        const __m256 cv3 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vs1);
                        const size_t off = (size_t)b * MH_QK_K + (size_t)half * 128 +
                                           (size_t)set * 32;
                        MH_Q6_8(a0, 0);
                        MH_Q6_8(a1, 1);
                        MH_Q6_8(a2, 2);
                        MH_Q6_8(a3, 3);
                        MH_Q6_8(a4, 4);
                        MH_Q6_8(a5, 5);
                        MH_Q6_8(a6, 6);
                        MH_Q6_8(a7, 7);
                    }
                    ql += 64;
                    qh += 32;
                }
            }
            const __m256 sums[MH_BATCH_TILE] = { a0, a1, a2, a3, a4, a5, a6, a7 };
            for (int k = 0; k < nt; k++)
                y[t0 + k][r] = hsum256(sums[k]) - bias[k];
        }
    }
    mh_free(xs); mh_free(sfl); mh_free(bfl);
}
/* --- batched prompt, Q6_K: three weight rows live, four tokens -------------
 *
 * One x vector feeds three multiplies, one per weight row. Q6_K is harder to
 * share than Q4_K: a half block builds four code vectors, so three rows need
 * twelve, and twelve accumulators plus twelve code vectors overflow the
 * sixteen registers. The codes of the three rows therefore sit in a small
 * stack array, read once per 8 values for four tokens, and the twelve
 * accumulators stay in registers through the block loop. */
/* the two 8-byte halves of a 128-bit register; a shift count has to be an
 * immediate, so this picks instead of shifting */
#define Q6_SH8(V, C) ((C) ? _mm_unpackhi_epi64((V), (V)) : (V))

static void xb_mv_q6_k3(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || n_tok <= 0) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 16;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;

    /* sums of x over each 16-value group: the centre-of-32 term needs them */
    float *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float *sfl = mh_alloc(sizeof(float) * (size_t)ng * 3);   /* three rows */
    float *bfl = mh_alloc(sizeof(float) * (size_t)ng * 3);
    if (!xs || !sfl || !bfl) {
        mh_free(xs); mh_free(sfl); mh_free(bfl);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++)
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 16);

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    for (int r = 0; r < n_out; r += 3) {
        /* a row count that is not a multiple of three leaves the last group
         * short: the extra sets are computed and thrown away, never stored */
        const int nrows = MH_MIN(3, n_out - r);
        const mh_block_q6_k *row[3];
        for (int ri = 0; ri < 3; ri++)
            row[ri] = w + (size_t)(r + (ri < nrows ? ri : nrows - 1)) * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            for (int ri = 0; ri < 3; ri++) {
                const float d = mh_f16_to_f32(row[ri][b].d);
                for (int s = 0; s < 16; s++) {
                    const float sc = d * (float)row[ri][b].scales[s];
                    sfl[(size_t)ri * ng + b * 16 + s] = sc;
                    bfl[(size_t)ri * ng + b * 16 + s] = 32.0f * sc;
                }
            }
        }
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            const int nt = MH_MIN(4, n_tok - t0);
            const float *xv[4];
            for (int k = 0; k < 4; k++)
                xv[k] = x[t0 + (k < nt ? k : nt - 1)];
            float mins0[4], mins1[4], mins2[4];
            for (int k = 0; k < 4; k++) {
                const float *sx = xs + (size_t)(t0 + (k < nt ? k : nt - 1)) * ng;
                __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
                __m256 n2 = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++) {
                    const __m256 s0 = _mm256_loadu_ps(sx + b * 16);
                    const __m256 s1 = _mm256_loadu_ps(sx + b * 16 + 8);
                    n0 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + b * 16), s0, n0);
                    n0 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + b * 16 + 8), s1, n0);
                    n1 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + ng + b * 16), s0, n1);
                    n1 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + ng + b * 16 + 8), s1, n1);
                    n2 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + 2 * ng + b * 16), s0, n2);
                    n2 = _mm256_fmadd_ps(_mm256_loadu_ps(bfl + 2 * ng + b * 16 + 8), s1, n2);
                }
                mins0[k] = hsum256(n0);
                mins1[k] = hsum256(n1);
                mins2[k] = hsum256(n2);
            }

            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                /* 8 groups of 32 values for each of the three rows: 768 bytes
                 * of codes on the stack, read once per 8 values for four
                 * tokens. Keeping them in registers would need 12 more. */
                __m256i codes[3][8];
                for (int ri = 0; ri < 3; ri++) {
                    const uint8_t *ql = row[ri][b].ql;
                    const uint8_t *qh = row[ri][b].qh;
                    for (int half = 0; half < 2; half++) {
                        const __m256i ql01 = _mm256_loadu_si256((const __m256i *)ql);
                        const __m256i q23 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                        const __m256i h32 = _mm256_loadu_si256((const __m256i *)qh);
                        const __m256i lo01 = _mm256_and_si256(ql01, m0f);
                        const __m256i lo23 = _mm256_and_si256(q23, m0f);
                        const __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(ql01, 4), m0f);
                        const __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), m0f);
                        codes[ri][half * 4 + 0] = _mm256_or_si256(lo01, _mm256_slli_epi16(
                            _mm256_and_si256(h32, m03), 4));
                        codes[ri][half * 4 + 1] = _mm256_or_si256(lo23, _mm256_slli_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(h32, 2), m03), 4));
                        codes[ri][half * 4 + 2] = _mm256_or_si256(hi01, _mm256_slli_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(h32, 4), m03), 4));
                        codes[ri][half * 4 + 3] = _mm256_or_si256(hi23, _mm256_slli_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(h32, 6), m03), 4));
                        ql += 64;
                        qh += 32;
                    }
                }
                for (int g = 0; g < 8; g++) {
                    const int sub = (g / 4) * 8 + (g % 4) * 2;
                    const __m128i loA = _mm256_castsi256_si128(codes[0][g]);
                    const __m128i hiA = _mm256_extracti128_si256(codes[0][g], 1);
                    const __m128i loB = _mm256_castsi256_si128(codes[1][g]);
                    const __m128i hiB = _mm256_extracti128_si256(codes[1][g], 1);
                    const __m128i loC = _mm256_castsi256_si128(codes[2][g]);
                    const __m128i hiC = _mm256_extracti128_si256(codes[2][g], 1);
                    for (int c = 0; c < 4; c++) {
                        const int subi = sub + (c >> 1);
                        const __m256 vsa = _mm256_set1_ps(sfl[b * 16 + subi]);
                        const __m256 vsb = _mm256_set1_ps(sfl[ng + b * 16 + subi]);
                        const __m256 vsc = _mm256_set1_ps(sfl[2 * ng + b * 16 + subi]);
                        const int hi8 = c & 1;
                        const __m256 cva = _mm256_mul_ps(_mm256_cvtepi32_ps(
                            _mm256_cvtepu8_epi32(Q6_SH8(c >= 2 ? hiA : loA, hi8))), vsa);
                        const __m256 cvb = _mm256_mul_ps(_mm256_cvtepi32_ps(
                            _mm256_cvtepu8_epi32(Q6_SH8(c >= 2 ? hiB : loB, hi8))), vsb);
                        const __m256 cvc = _mm256_mul_ps(_mm256_cvtepi32_ps(
                            _mm256_cvtepu8_epi32(Q6_SH8(c >= 2 ? hiC : loC, hi8))), vsc);
                        const size_t off = (size_t)b * MH_QK_K + (size_t)g * 32 +
                                           (size_t)c * 8;
                        __m256 xv0 = _mm256_loadu_ps(xv[0] + off);
                        __m256 xv1 = _mm256_loadu_ps(xv[1] + off);
                        __m256 xv2 = _mm256_loadu_ps(xv[2] + off);
                        __m256 xv3 = _mm256_loadu_ps(xv[3] + off);
                        a0 = _mm256_fmadd_ps(cva, xv0, a0);
                        b0 = _mm256_fmadd_ps(cvb, xv0, b0);
                        c0 = _mm256_fmadd_ps(cvc, xv0, c0);
                        a1 = _mm256_fmadd_ps(cva, xv1, a1);
                        b1 = _mm256_fmadd_ps(cvb, xv1, b1);
                        c1 = _mm256_fmadd_ps(cvc, xv1, c1);
                        a2 = _mm256_fmadd_ps(cva, xv2, a2);
                        b2 = _mm256_fmadd_ps(cvb, xv2, b2);
                        c2 = _mm256_fmadd_ps(cvc, xv2, c2);
                        a3 = _mm256_fmadd_ps(cva, xv3, a3);
                        b3 = _mm256_fmadd_ps(cvb, xv3, b3);
                        c3 = _mm256_fmadd_ps(cvc, xv3, c3);
                    }
                }
            }
            const __m256 as[4] = { a0, a1, a2, a3 };
            const __m256 bs[4] = { b0, b1, b2, b3 };
            const __m256 cs[4] = { c0, c1, c2, c3 };
            for (int k = 0; k < nt; k++) {
                y[t0 + k][r] = hsum256(as[k]) - mins0[k];
                if (nrows > 1) y[t0 + k][r + 1] = hsum256(bs[k]) - mins1[k];
                if (nrows > 2) y[t0 + k][r + 2] = hsum256(cs[k]) - mins2[k];
            }
        }
    }
    mh_free(xs); mh_free(sfl); mh_free(bfl);
}


static void x2_mv_q6_k(float *y0, float *y1, const void *W,
                       const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 16);
    mh_fused_xs(xs1, x1, n_in, 16);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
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
                __m256i ql01 = _mm256_loadu_si256((const __m256i *)ql);
                __m256i q23 = _mm256_loadu_si256((const __m256i *)(ql + 32));
                __m256i h32 = _mm256_loadu_si256((const __m256i *)qh);
                __m256i lo01 = _mm256_and_si256(ql01, m0f);
                __m256i lo23 = _mm256_and_si256(q23, m0f);
                __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(ql01, 4), m0f);
                __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), m0f);
                __m256i c0 = _mm256_or_si256(lo01, _mm256_slli_epi16(_mm256_and_si256(h32, m03), 4));
                __m256i c1 = _mm256_or_si256(lo23, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 2), m03), 4));
                __m256i c2 = _mm256_or_si256(hi01, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 4), m03), 4));
                __m256i c3 = _mm256_or_si256(hi23, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h32, 6), m03), 4));
                const __m256i codes[4] = { c0, c1, c2, c3 };
                for (int set = 0; set < 4; set++) {
                    int sub = half * 8 + set * 2;
                    float ds0 = d * (float)sc[sub];
                    float ds1 = d * (float)sc[sub + 1];
                    __m256 v0 = _mm256_set1_ps(ds0);
                    __m256 v1 = _mm256_set1_ps(ds1);
                    q4_fma2(codes[set], xh0 + (size_t)set * 32, &a0, &a1, v0, v1);
                    q4_fma2(codes[set], xh1 + (size_t)set * 32, &b0, &b1, v0, v1);
                    bias0 += 32.0f * (ds0 * sb0[sub] + ds1 * sb0[sub + 1]);
                    bias1 += 32.0f * (ds0 * sb1[sub] + ds1 * sb1[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1)) - bias0;
        y1[r] = hsum256(_mm256_add_ps(b0, b1)) - bias1;
    }
}

static void x2_mv_q8_0(float *y0, float *y1, const void *W,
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
            __m256i q = _mm256_loadu_si256((const __m256i *)row[blk].qs);
            __m128i lo = _mm256_castsi256_si128(q);
            __m128i hi = _mm256_extracti128_si256(q, 1);
            __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
            a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0), a0);
            b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1), b0);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
            a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 8), a1);
            b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 8), b1);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
            a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 16), a0);
            b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 16), b0);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
            a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 24), a1);
            b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 24), b1);
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1));
        y1[r] = hsum256(_mm256_add_ps(b0, b1));
    }
}

static void x2_mv_q4_0(float *y0, float *y1, const void *W,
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
            __m128i lo = _mm_sub_epi8(_mm_and_si128(qs, m0f), off8);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), off8);
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[blk].d));
            __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
            a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0), a0);
            b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1), b0);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
            a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 8), a1);
            b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 8), b1);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
            a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 16), a0);
            b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 16), b0);
            f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
            a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p0 + 24), a1);
            b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(p1 + 24), b1);
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1));
        y1[r] = hsum256(_mm256_add_ps(b0, b1));
    }
}

static void x2_mv_f16(float *y0, float *y1, const void *W,
                      const float *x0, const float *x1, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i m7fff = _mm_set1_epi32(0x7FFF);
    const __m128i m8000 = _mm_set1_epi32(0x8000);
    const __m128i m1c = _mm_set1_epi32(0x1C000);
    const __m128i mexp = _mm_set1_epi16(0x7C00);
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i e = _mm_and_si128(h, mexp);
            __m128i bad = _mm_or_si128(_mm_cmpeq_epi16(e, _mm_setzero_si128()),
                                       _mm_cmpeq_epi16(e, mexp));
            __m256 f;
            if (_mm_movemask_epi8(bad) == 0) {
                __m128i lo = _mm_unpacklo_epi16(h, _mm_setzero_si128());
                __m128i hi = _mm_unpackhi_epi16(h, _mm_setzero_si128());
                __m128i bl = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(lo, m7fff), m1c), 13);
                __m128i bh = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(hi, m7fff), m1c), 13);
                bl = _mm_or_si128(bl, _mm_slli_epi32(_mm_and_si128(lo, m8000), 16));
                bh = _mm_or_si128(bh, _mm_slli_epi32(_mm_and_si128(hi, m8000), 16));
                f = _mm256_castsi256_ps(_mm256_set_m128i(bh, bl));
            } else {
                float tmp[8];
                for (int k = 0; k < 8; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f = _mm256_loadu_ps(tmp);
            }
            if (i & 8) {
                a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x0 + i), a1);
                b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x1 + i), b1);
            } else {
                a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x0 + i), a0);
                b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x1 + i), b0);
            }
        }
        float s0 = hsum256(_mm256_add_ps(a0, a1));
        float s1 = hsum256(_mm256_add_ps(b0, b1));
        for (; i < n_in; i++) {
            float fv = mh_f16_to_f32(row[i]);
            s0 += fv * x0[i];
            s1 += fv * x1[i];
        }
        y0[r] = s0;
        y1[r] = s1;
    }
}

static void x2_mv_bf16(float *y0, float *y1, const void *W,
                       const float *x0, const float *x1, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i z = _mm_setzero_si128();
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i lo = _mm_slli_epi32(_mm_unpacklo_epi16(h, z), 16);
            __m128i hi = _mm_slli_epi32(_mm_unpackhi_epi16(h, z), 16);
            __m256 f = _mm256_castsi256_ps(_mm256_set_m128i(hi, lo));
            if (i & 8) {
                a1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x0 + i), a1);
                b1 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x1 + i), b1);
            } else {
                a0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x0 + i), a0);
                b0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x1 + i), b0);
            }
        }
        float s0 = hsum256(_mm256_add_ps(a0, a1));
        float s1 = hsum256(_mm256_add_ps(b0, b1));
        for (; i < n_in; i++) {
            float fv = mh_bf16_to_f32(row[i]);
            s0 += fv * x0[i];
            s1 += fv * x1[i];
        }
        y0[r] = s0;
        y1[r] = s1;
    }
}

/* Q4_0: nibbles around a centre of 8, taken off as signed bytes so one pass
 * gives the exact sum with no row-sum correction. */
static void x_mv_q4_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i off8 = _mm_set1_epi8(8);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[b].qs);
            __m128i lo = _mm_sub_epi8(_mm_and_si128(qs, m0f), off8);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), off8);
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[b].d));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd),
                                 _mm256_loadu_ps(xp), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd),
                                 _mm256_loadu_ps(xp + 8), a1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd),
                                 _mm256_loadu_ps(xp + 16), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd),
                                 _mm256_loadu_ps(xp + 24), a1);
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* one bit -> one byte of 0x10 / 0x00, for Q5_0 high bits */
static const uint8_t *bit_table(void)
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

/* Q5_0: 5 bits per weight, 4 low bits in qs and 1 high bit in qh */
static void x_mv_q5_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    const uint8_t *bt = bit_table();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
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
            __m256i codes = _mm256_set_m128i(_mm_or_si128(hi, b1), _mm_or_si128(lo, b0));
            float d = mh_f16_to_f32(row[b].d);
            __m256 vd = _mm256_set1_ps(d);
            q4_fma2(codes, xp, &a0, &a1, vd, vd);
            bias += 16.0f * d * xs[b];
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1)) - bias;
    }
}

static void x2_mv_q5_0(float *y0, float *y1, const void *W,
                       const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, MH_QK);
    mh_fused_xs(xs1, x1, n_in, MH_QK);
    const uint8_t *bt = bit_table();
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
            __m128i h0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[0] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[1] * 8)));
            __m128i h1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[2] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[3] * 8)));
            __m256i codes = _mm256_set_m128i(_mm_or_si128(hi, h1), _mm_or_si128(lo, h0));
            float d = mh_f16_to_f32(row[blk].d);
            __m256 vd = _mm256_set1_ps(d);
            q4_fma2(codes, p0, &a0, &a1, vd, vd);
            q4_fma2(codes, p1, &b0, &b1, vd, vd);
            bias0 += 16.0f * d * xs0[blk];
            bias1 += 16.0f * d * xs1[blk];
        }
        y0[r] = hsum256(_mm256_add_ps(a0, a1)) - bias0;
        y1[r] = hsum256(_mm256_add_ps(b0, b1)) - bias1;
    }
}

/* Q8_0: one float scale per 32 signed bytes */
static void x_mv_q8_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q8_0 *w = (const mh_block_q8_0 *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q8_0 *row = w + (size_t)r * (size_t)nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m256 vd = _mm256_set1_ps(mh_f16_to_f32(row[b].d));
            __m256i q = _mm256_loadu_si256((const __m256i *)row[b].qs);
            __m128i a = _mm256_castsi256_si128(q);
            __m128i c = _mm256_extracti128_si256(q, 1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), vd),
                                 _mm256_loadu_ps(xp), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), vd),
                                 _mm256_loadu_ps(xp + 8), a1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), vd),
                                 _mm256_loadu_ps(xp + 16), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c, 8))), vd),
                                 _mm256_loadu_ps(xp + 24), a1);
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* F16: no F16C here, so the bits move by hand. Subnormals, inf and nan take
 * the scalar path; normal blocks never leave the vector path. */
static void x_mv_f16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i m7fff = _mm_set1_epi32(0x7FFF);
    const __m128i m8000 = _mm_set1_epi32(0x8000);
    const __m128i m1c = _mm_set1_epi32(0x1C000);
    const __m128i mexp = _mm_set1_epi16(0x7C00);
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i e = _mm_and_si128(h, mexp);
            __m128i bad = _mm_or_si128(_mm_cmpeq_epi16(e, _mm_setzero_si128()),
                                       _mm_cmpeq_epi16(e, mexp));
            __m256 f;
            if (_mm_movemask_epi8(bad) == 0) {
                __m128i lo = _mm_unpacklo_epi16(h, _mm_setzero_si128());
                __m128i hi = _mm_unpackhi_epi16(h, _mm_setzero_si128());
                __m128i bl = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(lo, m7fff), m1c), 13);
                __m128i bh = _mm_slli_epi32(_mm_add_epi32(_mm_and_si128(hi, m7fff), m1c), 13);
                bl = _mm_or_si128(bl, _mm_slli_epi32(_mm_and_si128(lo, m8000), 16));
                bh = _mm_or_si128(bh, _mm_slli_epi32(_mm_and_si128(hi, m8000), 16));
                f = _mm256_castsi256_ps(_mm256_set_m128i(bh, bl));
            } else {
                float tmp[8];
                for (int k = 0; k < 8; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f = _mm256_loadu_ps(tmp);
            }
            acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc);
        }
        float s = hsum256(acc);
        for (; i < n_in; i++) s += mh_f16_to_f32(row[i]) * x[i];
        y[r] = s;
    }
}

/* BF16 is the top 16 bits of a float */
static void x_mv_bf16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    const __m128i z = _mm_setzero_si128();
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n_in; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(row + i));
            __m128i lo = _mm_slli_epi32(_mm_unpacklo_epi16(h, z), 16);
            __m128i hi = _mm_slli_epi32(_mm_unpackhi_epi16(h, z), 16);
            __m256 f = _mm256_castsi256_ps(_mm256_set_m128i(hi, lo));
            acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc);
        }
        float s = hsum256(acc);
        for (; i < n_in; i++) s += mh_bf16_to_f32(row[i]) * x[i];
        y[r] = s;
    }
}

MH_DEFINE_MATVEC_F32(x, x_dot)

/* F32 matvec, two rows per pass.
 *
 * The one-row form is one dot per row, and both rows of a pair read the same
 * x. Doing two rows in one pass loads x once for both, which lifts this
 * cache-bound loop by about 12% on the shapes the engine uses. Per row the
 * arithmetic is the same four chains over 32 floats and the same horizontal
 * sum, so every value is bit-identical to the one-row kernel.
 *
 * A width that is not a whole number of 32-float blocks takes the one-row
 * kernel: that path ends in a scalar mul+add tail, and a fused tail would
 * change the last bits. */
static float a2_hsum(__m256 a0, __m256 a1, __m256 a2, __m256 a3)
{
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 l = _mm256_castps256_ps128(s);
    __m128 h = _mm256_extractf128_ps(s, 1);
    l = _mm_add_ps(l, h);
    l = _mm_add_ps(l, _mm_shuffle_ps(l, l, 0x4E));
    l = _mm_add_ps(l, _mm_shuffle_ps(l, l, 0xB1));
    return _mm_cvtss_f32(l);
}

static void a2_mv_f32(float *y, const float *W, const float *x, int n_out, int n_in)
{
    if (n_in <= 0 || (n_in & 31) != 0) {   /* odd width: the one-row kernel */
        x_mv_f32(y, W, x, n_out, n_in);
        return;
    }
    int r = 0;
    for (; r + 2 <= n_out; r += 2) {
        const float *r0 = W + (size_t)r * n_in;
        const float *r1 = r0 + n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (int i = 0; i < n_in; i += 32) {
            __m256 x0 = _mm256_loadu_ps(x + i);
            __m256 x1 = _mm256_loadu_ps(x + i + 8);
            __m256 x2 = _mm256_loadu_ps(x + i + 16);
            __m256 x3 = _mm256_loadu_ps(x + i + 24);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), x0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 8), x1, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 16), x2, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 24), x3, a3);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), x0, b0);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 8), x1, b1);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 16), x2, b2);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 24), x3, b3);
        }
        y[r] = a2_hsum(a0, a1, a2, a3);
        y[r + 1] = a2_hsum(b0, b1, b2, b3);
    }
    if (r < n_out) y[r] = x_dot(W + (size_t)r * n_in, x, n_in);
}

const mh_backend mh_be_avx2 = {
    .name = "avx2",
    .req = "avx2+fma",
    .rmsnorm = x_rmsnorm,
    .softmax = mh_softmax_plain,
    .silu_mul = mh_silu_mul_plain,
    .rope = mh_rope_plain,
    .vec_scale_add = mh_vec_scale_add_plain,
    .dot_f32 = x_dot,
    .matvec_f32 = a2_mv_f32,
    .matvec_f16 = x_mv_f16,
    .matvec_bf16 = x_mv_bf16,   /* fused, see above */
    .matvec_q4_0 = x_mv_q4_0,
    .matvec_q5_0 = x_mv_q5_0,
    .matvec_q8_0 = x_mv_q8_0,
    .matvec_q2_k = mh_mv_q2_k_fused,
    .matvec_q3_k = mh_mv_q3_k_fused,
    .matvec_q4_k = x_mv_q4_k,
    .matvec_q5_k = mh_mv_q5_k_fused,
    /* the int8 kernel lives in its own translation unit; the caller checks
     * g_int8_act, g_cpu.avx_vnni and mh_vnni_entry_ok() (the object's own
     * plain-code check) before it is used, and the kernel checks again */
    .matvec_q4_k_i8 = mh_mv_q4_k_i8_vnni,
    .i8_prep = mh_i8_prep,
    .i8_prep_free = mh_i8_prep_free,
    .matvec_q4_k_i8_pre = mh_mv_q4_k_i8_pre,
    .matvec_q4_k_i8_batch = mh_mv_q4_k_i8_batch,
    .i8_batch_prep = mh_i8_batch_prep,
    .i8_batch_prep_free = mh_i8_batch_prep_free,
    .matvec_q4_k_i8_batch_pre = mh_mv_q4_k_i8_batch_pre,
    /* the Q4_0 prompt tile, same object: gemma's file has no Q4_K plane */
    .q4_0_i8_prep = mh_i8_q4_0_prep,
    .matvec_q4_0_i8_batch_pre = mh_mv_q4_0_i8_batch_pre,
    /* this table points at the AVX-VNNI object: it has the two-level kernel
     * and needs the cpu check */
    .i8_ok = mh_i8_levels,
    .matvec_q6_k = x_mv_q6_k,
    .matvec_f16_2 = x2_mv_f16,
    .matvec_bf16_2 = x2_mv_bf16,
    .matvec_q4_0_2 = x2_mv_q4_0,
    .matvec_q5_0_2 = x2_mv_q5_0,
    .matvec_q8_0_2 = x2_mv_q8_0,
    .matvec_q4_k_2 = x2_mv_q4_k,
    .matvec_q6_k_2 = x2_mv_q6_k,
    .matvec_q2_k_2 = mh_mv_q2_k_2,
    .matvec_q3_k_2 = mh_mv_q3_k_2,
    .matvec_q5_k_2 = mh_mv_q5_k_2,
    .matvec_q4_k_4 = x4_mv_q4_k,
    .matvec_q4_k_batch = xb_mv_q4_k8,
    .matvec_q6_k_batch = xb_mv_q6_k,
    .matvec_q6_k_batch3 = xb_mv_q6_k3,
    .matvec_q4_k_batch3 = xb_mv_q4_k3,
    .dequant = x_dequant,
};
