/* fused_i8_sse.h - Q4_K matvec with int8 activations, for 128-bit x86.
 *
 * This is source, not a call path: it is compiled into the sse41 and avx
 * backends with their own flags. Both have pmaddubsw, so a weight code in
 * 0..15 and an activation in -127..127 pair into one exact int16 product,
 * and madd sums the pairs into int32. One instruction pair therefore covers
 * 16 weights, where the float kernel needs two unpacks, two converts, two
 * multiplies and two adds.
 *
 * A Q4_K value is  d*sub*q - dmin*min  with q in 0..15. For one 32-value
 * group, with x = step*xq + e,
 *
 *   sum(q*x) ~= step * sum(q*xq)
 *
 * so the row gets  d*sub*step*sum(q*xq) - dmin*min*sum(x).  The min term uses
 * the exact float sum of x from mh_fused_xs, which the float path uses too.
 *
 * One level leaves the rounding error of x alone: about 1e-3 to 1e-2 relative.
 * The second level holds the part that rounding threw away, so
 * x = step1*q1 + step2*q2 + e with e below step1/254. It costs one more dot
 * pair and one more scale vector per group. `--int8-check` measures both
 * against the double reference.
 */
#ifndef MH_SIMD_FUSED_I8_SSE_H
#define MH_SIMD_FUSED_I8_SSE_H

#include <tmmintrin.h>

#include "core/core.h"
#include "simd/common.h"

/* tokens in one prompt tile: eight accumulators next to two code vectors */
#define MH_I8S_TILE 8

static inline float mh_i8s_hsum(__m128 v)
{
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

/* 16 exact products: unsigned code 0..15 times signed activation */
static inline __m128i mh_i8s_dot16(__m128i codes, const int8_t *xa)
{
    __m128i p = _mm_maddubs_epi16(codes, _mm_loadu_si128((const __m128i *)xa));
    return _mm_madd_epi16(p, _mm_set1_epi16(1));
}

/* eight int32 vectors to 32 int8 values. packs saturate, so a rounded 128 or
 * -128 becomes 127 or -128 without a clamp: SSE2 only, so the avx backend can
 * use this file as it is. */
static inline void mh_i8s_pack(const __m128i *i, __m128i *out)
{
    for (int h = 0; h < 2; h++) {
        __m128i p0 = _mm_packs_epi32(i[h * 4 + 0], i[h * 4 + 1]);
        __m128i p1 = _mm_packs_epi32(i[h * 4 + 2], i[h * 4 + 3]);
        out[h] = _mm_packs_epi16(p0, p1);
    }
}

/* the largest absolute value of 32 floats */
static inline float mh_i8s_amax32(const __m128 *v)
{
    const __m128 mabs = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 a = _mm_setzero_ps();
    for (int i = 0; i < 8; i++) a = _mm_max_ps(a, _mm_and_ps(v[i], mabs));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    a = _mm_max_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

/* one 32-value group: the step of the group and its int8 values.
 * The rounding clamp keeps the code inside +-127, so an element can never be
 * pushed past the scale by one half step and skew the max. */
static inline void mh_i8s_quant32(const float *x, int8_t *q, float *step)
{
    __m128 v[8];
    for (int i = 0; i < 8; i++) v[i] = _mm_loadu_ps(x + (size_t)i * 4);
    const float amax = mh_i8s_amax32(v);
    if (!(amax > 0.0f)) {
        *step = 0.0f;
        _mm_storeu_si128((__m128i *)q, _mm_setzero_si128());
        _mm_storeu_si128((__m128i *)(q + 16), _mm_setzero_si128());
        return;
    }
    *step = amax / 127.0f;
    const __m128 inv = _mm_set1_ps(127.0f / amax);
    __m128i iv[8], out[2];
    for (int i = 0; i < 8; i++) iv[i] = _mm_cvtps_epi32(_mm_mul_ps(v[i], inv));
    mh_i8s_pack(iv, out);
    _mm_storeu_si128((__m128i *)q, out[0]);
    _mm_storeu_si128((__m128i *)(q + 16), out[1]);
}

static inline void mh_i8s_quant(int8_t *q, float *step, const float *x, int n)
{
    for (int b = 0; b < n / 32; b++)
        mh_i8s_quant32(x + (size_t)b * 32, q + (size_t)b * 32, step + b);
}

/* 32 values, two levels: the second one holds the part the first rounded away.
 * The second step is fixed at step1/128, so the row loop builds its scale from
 * the first with one multiply, and q2 = round(x*128/step1) - 128*q1 needs no
 * second amax pass. |q2| <= 64, so it always fits int8. */
static inline void mh_i8s_quant32_2(const float *x, int8_t *q1, float *s1,
                                    int8_t *q2, float *s2)
{
    __m128 v[8];
    for (int i = 0; i < 8; i++) v[i] = _mm_loadu_ps(x + (size_t)i * 4);
    const float amax = mh_i8s_amax32(v);
    if (!(amax > 0.0f)) {
        *s1 = 0.0f; *s2 = 0.0f;
        for (int i = 0; i < 2; i++) {
            _mm_storeu_si128((__m128i *)(q1 + i * 16), _mm_setzero_si128());
            _mm_storeu_si128((__m128i *)(q2 + i * 16), _mm_setzero_si128());
        }
        return;
    }
    *s1 = amax / 127.0f;
    *s2 = *s1 * (1.0f / 128.0f);
    const __m128 inv = _mm_set1_ps(127.0f / amax);
    const __m128 inv2 = _mm_set1_ps(127.0f * 128.0f / amax);   /* x*128/step1 */
    __m128i iv[8], jv[8], out[2];
    for (int i = 0; i < 8; i++) iv[i] = _mm_cvtps_epi32(_mm_mul_ps(v[i], inv));
    mh_i8s_pack(iv, out);
    _mm_storeu_si128((__m128i *)q1, out[0]);
    _mm_storeu_si128((__m128i *)(q1 + 16), out[1]);

    /* the residue in units of step1/128: round(x*128/step1) - 128*q1 */
    for (int i = 0; i < 8; i++)
        jv[i] = _mm_sub_epi32(_mm_cvtps_epi32(_mm_mul_ps(v[i], inv2)),
                              _mm_slli_epi32(iv[i], 7));
    mh_i8s_pack(jv, out);
    _mm_storeu_si128((__m128i *)q2, out[0]);
    _mm_storeu_si128((__m128i *)(q2 + 16), out[1]);
}

/* quantize one activation vector in the form the process chose */
static inline void mh_i8s_quant_form(int8_t *q, float *d, int8_t *q2, float *d2,
                                     const float *x, int n)
{
    if (mh_i8_form() == 2)
        for (int b = 0; b < n / 32; b++)
            mh_i8s_quant32_2(x + (size_t)b * 32, q + (size_t)b * 32, d + b,
                             q2 + (size_t)b * 32, d2 + b);
    else
        mh_i8s_quant(q, d, x, n);
}

/* The row loop, shared by the per-call kernel and the prepared one. lv is a
 * literal at both call sites and the function is always_inline, so the second
 * level folds away when it is off. */
static inline __attribute__((always_inline)) void mh_i8s_rows_lv(
        float *y, const void *W, const int8_t *xq, const float *dx,
        const int8_t *xq2, const float *dx2, const float *xs,
        int n_out, int n_in, const int lv)
{
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128 r128 = _mm_set1_ps(1.0f / 128.0f);   /* step2 / step1 */
    (void)dx2;   /* step2 follows from step1 */
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        /* four chains: one add chain would wait four cycles per step */
        __m128 f0 = _mm_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qs = row[b].qs;
            const int8_t *xb = xq + (size_t)b * MH_QK_K;
            const int8_t *xb2 = lv ? xq2 + (size_t)b * MH_QK_K : NULL;
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            const float *dxb = dx + (size_t)b * 8;
            const float *xsb = xs + (size_t)b * 8;
            uint8_t s[8], m[8];
            mh_q4_k_scales8(row[b].scales, s, m);
            for (int g = 0; g < 8; g++) {
                const uint8_t *qp = qs + (size_t)(g >> 1) * 32;
                __m128i ca = _mm_loadu_si128((const __m128i *)qp);
                __m128i cb = _mm_loadu_si128((const __m128i *)(qp + 16));
                if (g & 1) {
                    ca = _mm_and_si128(_mm_srli_epi16(ca, 4), m0f);
                    cb = _mm_and_si128(_mm_srli_epi16(cb, 4), m0f);
                } else {
                    ca = _mm_and_si128(ca, m0f);
                    cb = _mm_and_si128(cb, m0f);
                }
                const int8_t *xa = xb + (size_t)g * 32;
                const __m128 sc = _mm_set1_ps(d * (float)s[g] * dxb[g]);
                const __m128 va = _mm_mul_ps(_mm_cvtepi32_ps(mh_i8s_dot16(ca, xa)), sc);
                const __m128 vb = _mm_mul_ps(_mm_cvtepi32_ps(mh_i8s_dot16(cb, xa + 16)), sc);
                if (g & 1) {
                    f2 = _mm_add_ps(f2, va);
                    f3 = _mm_add_ps(f3, vb);
                } else {
                    f0 = _mm_add_ps(f0, va);
                    f1 = _mm_add_ps(f1, vb);
                }
                if (lv) {
                    const int8_t *xa2 = xb2 + (size_t)g * 32;
                    const __m128 sc2 = _mm_mul_ps(sc, r128);   /* one multiply */
                    const __m128 wa = _mm_mul_ps(_mm_cvtepi32_ps(mh_i8s_dot16(ca, xa2)), sc2);
                    const __m128 wb = _mm_mul_ps(_mm_cvtepi32_ps(mh_i8s_dot16(cb, xa2 + 16)), sc2);
                    if (g & 1) {
                        f2 = _mm_add_ps(f2, wa);
                        f3 = _mm_add_ps(f3, wb);
                    } else {
                        f0 = _mm_add_ps(f0, wa);
                        f1 = _mm_add_ps(f1, wb);
                    }
                }
                mins += (dm * (float)m[g]) * xsb[g];
            }
        }
        y[r] = mh_i8s_hsum(_mm_add_ps(_mm_add_ps(f0, f1), _mm_add_ps(f2, f3))) - mins;
    }
}

static inline void mh_i8s_rows(float *y, const void *W, const int8_t *xq,
                               const float *dx, const int8_t *xq2, const float *dx2,
                               const float *xs, int n_out, int n_in)
{
    if (mh_i8_form() == 2 && xq2)
        mh_i8s_rows_lv(y, W, xq, dx, xq2, dx2, xs, n_out, n_in, 1);
    else
        mh_i8s_rows_lv(y, W, xq, dx, NULL, NULL, xs, n_out, n_in, 0);
}

/* two levels on this class of cpu: no instruction beyond the backend's own set,
 * so every sse4.1 or avx cpu can run it */
static inline int mh_i8s_levels(void) { return 2; }

/* per-thread scratch, grown once: a matvec is split over the pool by rows, so
 * each worker quantizes the same x unless the caller prepares it */
static __thread int8_t *mh_i8s_tq;
static __thread int8_t *mh_i8s_tq2;
static __thread float *mh_i8s_td;
static __thread float *mh_i8s_td2;
static __thread float *mh_i8s_ts;
static __thread size_t mh_i8s_tcap;

static inline int mh_i8s_grow(int8_t **q, int8_t **q2, float **d, float **d2,
                              float **s, size_t n)
{
    int8_t *nq = realloc(*q, n);
    int8_t *nq2 = realloc(*q2, n);
    float *nd = realloc(*d, sizeof(float) * (n / 32 + 1));
    float *nd2 = realloc(*d2, sizeof(float) * (n / 32 + 1));
    float *ns = realloc(*s, sizeof(float) * n);
    if (!nq || !nq2 || !nd || !nd2 || !ns) {
        free(nq); free(nq2); free(nd); free(nd2); free(ns);
        free(*q); free(*q2); free(*d); free(*d2); free(*s);
        *q = NULL; *q2 = NULL; *d = NULL; *d2 = NULL; *s = NULL;
        return -1;
    }
    *q = nq; *q2 = nq2; *d = nd; *d2 = nd2; *s = ns;
    return 0;
}

static inline int mh_i8s_scratch(size_t n)
{
    if (mh_i8s_tcap >= n) return 0;
    if (mh_i8s_grow(&mh_i8s_tq, &mh_i8s_tq2, &mh_i8s_td, &mh_i8s_td2,
                    &mh_i8s_ts, n) != 0) {
        mh_i8s_tcap = 0;
        return -1;
    }
    mh_i8s_tcap = n;
    return 0;
}

static inline void mh_i8s_mv(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || mh_i8s_scratch((size_t)n_in) != 0) {
        mh_mv_zero(y, n_out);
        return;
    }
    mh_i8s_quant_form(mh_i8s_tq, mh_i8s_td, mh_i8s_tq2, mh_i8s_td2, x, n_in);
    mh_fused_xs(mh_i8s_ts, x, n_in, 32);
    mh_i8s_rows(y, W, mh_i8s_tq, mh_i8s_td, mh_i8s_tq2, mh_i8s_td2,
                mh_i8s_ts, n_out, n_in);
}

/* --- prepared activations, shared by every worker of one matvec ------------ */
typedef struct {
    int     n_in;
    int     lv;
    int8_t *xq;
    int8_t *xq2;
    float  *dx;
    float  *dx2;
    float  *xs;
} mh_i8s_prep_t;

static __thread mh_i8s_prep_t mh_i8s_prep;
static __thread size_t mh_i8s_prep_cap;

static inline void *mh_i8s_prep_make(const float *x, int n_in)
{
    if (!x || n_in <= 0 || n_in % 32 != 0) return NULL;
    if (mh_i8s_prep_cap < (size_t)n_in) {
        if (mh_i8s_grow(&mh_i8s_prep.xq, &mh_i8s_prep.xq2, &mh_i8s_prep.dx,
                        &mh_i8s_prep.dx2, &mh_i8s_prep.xs, (size_t)n_in) != 0) {
            mh_i8s_prep_cap = 0;
            return NULL;
        }
        mh_i8s_prep_cap = (size_t)n_in;
    }
    mh_i8s_prep.n_in = n_in;
    mh_i8s_prep.lv = mh_i8_form() == 2;
    mh_i8s_quant_form(mh_i8s_prep.xq, mh_i8s_prep.dx, mh_i8s_prep.xq2,
                      mh_i8s_prep.dx2, x, n_in);
    mh_fused_xs(mh_i8s_prep.xs, x, n_in, 32);
    return &mh_i8s_prep;
}

static inline void mh_i8s_prep_drop(void *prep) { (void)prep; }

static inline void mh_i8s_mv_pre(float *y, const void *W, const void *prep,
                                 int n_out, int n_in)
{
    const mh_i8s_prep_t *p = (const mh_i8s_prep_t *)prep;
    if (!p || p->n_in != n_in || !mh_fused_ok(n_in, MH_QK_K)) {
        mh_mv_zero(y, n_out);
        return;
    }
    mh_i8s_rows(y, W, p->xq, p->dx, p->lv ? p->xq2 : NULL, p->lv ? p->dx2 : NULL,
                p->xs, n_out, n_in);
}

/* --- prompt tile: one weight block against eight tokens --------------------
 * The 128-bit float kernels have no tile at all, so a prompt slice on this
 * class of cpu runs the pair kernel. This tile decodes a block once for eight
 * tokens and costs two dot pairs plus two multiplies per token and 32
 * weights. It keeps the one-level form: the tile is off by default
 * (BENCHMARK.md 8), so a second level there is unmeasured work. */
static inline void mh_i8s_mv_batch(float *const *y, const void *W,
                                   const float *const *x, int n_tok,
                                   int n_out, int n_in)
{
    if (n_tok <= 0 || !mh_fused_ok(n_in, MH_QK_K)) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 8;
    const int full = n_in / 32;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;

    int8_t *xq = mh_alloc((size_t)n_tok * (size_t)n_in);
    float  *dx = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)full);
    float  *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float  *sfl = mh_alloc(sizeof(float) * (size_t)ng);
    float  *mfl = mh_alloc(sizeof(float) * (size_t)ng);
    float  *sc = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    if (!xq || !dx || !xs || !sfl || !mfl || !sc) {
        mh_free(xq); mh_free(dx); mh_free(xs);
        mh_free(sfl); mh_free(mfl); mh_free(sc);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++) {
        mh_i8s_quant(xq + (size_t)t * n_in, dx + (size_t)t * full, x[t], n_in);
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 32);
    }

    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t s8[8], m8[8];
            mh_q4_k_scales8(row[b].scales, s8, m8);
            for (int g = 0; g < 8; g++) {
                sfl[b * 8 + g] = d * (float)s8[g];
                mfl[b * 8 + g] = dm * (float)m8[g];
            }
        }
        for (int t = 0; t < n_tok; t++)
            for (int b = 0; b < nb; b++) {
                /* eight groups: two vectors of four */
                const __m128 n0 = _mm_mul_ps(_mm_loadu_ps(sfl + b * 8),
                                             _mm_loadu_ps(dx + (size_t)t * ng + b * 8));
                const __m128 n1 = _mm_mul_ps(_mm_loadu_ps(sfl + b * 8 + 4),
                                             _mm_loadu_ps(dx + (size_t)t * ng + b * 8 + 4));
                _mm_storeu_ps(sc + (size_t)t * ng + b * 8, n0);
                _mm_storeu_ps(sc + (size_t)t * ng + b * 8 + 4, n1);
            }
        for (int t0 = 0; t0 < n_tok; t0 += MH_I8S_TILE) {
            const int nt = n_tok - t0 < MH_I8S_TILE ? n_tok - t0 : MH_I8S_TILE;
            __m128 acc[MH_I8S_TILE];
            for (int k = 0; k < MH_I8S_TILE; k++) acc[k] = _mm_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs = row[b].qs;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *qp = qs + (size_t)(g >> 1) * 32;
                    __m128i ca = _mm_loadu_si128((const __m128i *)qp);
                    __m128i cb = _mm_loadu_si128((const __m128i *)(qp + 16));
                    if (g & 1) {
                        ca = _mm_and_si128(_mm_srli_epi16(ca, 4), m0f);
                        cb = _mm_and_si128(_mm_srli_epi16(cb, 4), m0f);
                    } else {
                        ca = _mm_and_si128(ca, m0f);
                        cb = _mm_and_si128(cb, m0f);
                    }
                    for (int k = 0; k < nt; k++) {
                        const int8_t *xa = xq + (size_t)(t0 + k) * n_in +
                                           (size_t)b * MH_QK_K + (size_t)g * 32;
                        const __m128 s = _mm_set1_ps(sc[(size_t)(t0 + k) * ng + b * 8 + g]);
                        acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(
                            _mm_cvtepi32_ps(mh_i8s_dot16(ca, xa)), s));
                        acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(
                            _mm_cvtepi32_ps(mh_i8s_dot16(cb, xa + 16)), s));
                    }
                }
            }
            for (int k = 0; k < nt; k++) {
                const float *sx = xs + (size_t)(t0 + k) * ng;
                __m128 nv = _mm_setzero_ps();
                for (int b = 0; b < nb; b++) {
                    nv = _mm_add_ps(nv, _mm_mul_ps(_mm_loadu_ps(mfl + b * 8),
                                                   _mm_loadu_ps(sx + b * 8)));
                    nv = _mm_add_ps(nv, _mm_mul_ps(_mm_loadu_ps(mfl + b * 8 + 4),
                                                   _mm_loadu_ps(sx + b * 8 + 4)));
                }
                y[t0 + k][r] = mh_i8s_hsum(acc[k]) - mh_i8s_hsum(nv);
            }
        }
    }
    mh_free(xq); mh_free(dx); mh_free(xs);
    mh_free(sfl); mh_free(mfl); mh_free(sc);
}

#endif
