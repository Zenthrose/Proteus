/* common.h - inline kernel source shared by every backend.
 *
 * This is source, not a call path: it is compiled into each backend with that
 * backend's own flags. A backend never calls into another backend at runtime.
 * Backends override the hot kernels (dot / matvec / dequant) with their own
 * instruction-set code. */
#ifndef MH_SIMD_COMMON_H
#define MH_SIMD_COMMON_H

#include <math.h>
#include <stdlib.h>

#include "math/math.h"

/* --- which form of the int8 Q4_K kernel runs -------------------------------
 *
 * One switch for every backend, so the same build answers the same way in the
 * sse41, avx, avx512 and scalar code:
 *
 *   0  one step per 32 values, one level (the old form)
 *   1  one step per 16 values, one level (only the AVX-VNNI object has it)
 *   2  one step per 32 values, two levels (the default)
 *
 * Two levels is the default because it held the logit gate on every prompt
 * that was tried. A backend without the 16-value form runs form 1 as form 0. */
static inline int mh_i8_form(void)
{
    static int v = -1;
    if (v < 0) {
        const char *c = getenv("MH_I8_COLS");
        const char *l = getenv("MH_I8_LEVELS");
        if (c && atoi(c) == 16) v = 1;
        else if (l && atoi(l) == 1) v = 0;
        else v = 2;
    }
    return v;
}

/* --- dequant, exact inline form ------------------------------------------- */
static inline void mh_dec_f16(float *dst, const void *src, int n)
{
    const uint16_t *s = (const uint16_t *)src;
    for (int i = 0; i < n; i++) dst[i] = mh_f16_to_f32(s[i]);
}

static inline void mh_dec_bf16(float *dst, const void *src, int n)
{
    const uint16_t *s = (const uint16_t *)src;
    for (int i = 0; i < n; i++) dst[i] = mh_bf16_to_f32(s[i]);
}

static inline void mh_dec_q8_0(float *dst, const void *src, int n)
{
    const mh_block_q8_0 *b = (const mh_block_q8_0 *)src;
    int nb = n / MH_QK;
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(b[i].d);
        for (int j = 0; j < MH_QK; j++)
            dst[(size_t)i * MH_QK + j] = d * (float)b[i].qs[j];
    }
}

static inline void mh_dec_q4_0(float *dst, const void *src, int n)
{
    const mh_block_q4_0 *b = (const mh_block_q4_0 *)src;
    int nb = n / MH_QK;
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(b[i].d);
        for (int j = 0; j < MH_QK / 2; j++) {
            int lo = (int)(b[i].qs[j] & 0x0F) - 8;
            int hi = (int)(b[i].qs[j] >> 4) - 8;
            dst[(size_t)i * MH_QK + j] = d * (float)lo;
            dst[(size_t)i * MH_QK + j + MH_QK / 2] = d * (float)hi;
        }
    }
}

static inline void mh_q4_k_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *m)
{
    if (j < 4) {
        *sc = q[j] & 63u;
        *m  = q[j + 4] & 63u;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m  = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* The eight 6-bit scales and mins of a Q4_K super block, all at once and with
 * no branch. mh_q4_k_scale_min() branches on the index; this form lets the
 * compiler unroll both groups and keep the eight values in registers, which is
 * what the int8 row loops want, because they take all eight per block. */
static inline void mh_q4_k_scales8(const uint8_t *q, uint8_t s[8], uint8_t m[8])
{
    for (int k = 0; k < 4; k++) {
        s[k] = (uint8_t)(q[k] & 63u);
        m[k] = (uint8_t)(q[k + 4] & 63u);
    }
    for (int k = 4; k < 8; k++) {
        s[k] = (uint8_t)((q[k + 4] & 0x0Fu) | ((q[k - 4] >> 6) << 4));
        m[k] = (uint8_t)((q[k + 4] >> 4) | ((q[k] >> 6) << 4));
    }
}

static inline void mh_dec_q4_k(float *dst, const void *src, int n)
{
    const mh_block_q4_k *b = (const mh_block_q4_k *)src;
    int nb = n / MH_QK_K;
    for (int i = 0; i < nb; i++) {
        const uint8_t *qs = b[i].qs;
        float d = mh_f16_to_f32(b[i].d);
        float dmin = mh_f16_to_f32(b[i].dmin);
        float *y = dst + (size_t)i * MH_QK_K;
        int is = 0;
        for (int j = 0; j < MH_QK_K; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            mh_q4_k_scale_min(is + 0, b[i].scales, &sc0, &m0);
            mh_q4_k_scale_min(is + 1, b[i].scales, &sc1, &m1);
            float d1 = d * (float)sc0, mf1 = dmin * (float)m0;
            float d2 = d * (float)sc1, mf2 = dmin * (float)m1;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(qs[l] & 0x0F) - mf1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(qs[l] >> 4) - mf2;
            qs += 32;
            is += 2;
        }
    }
}

static inline void mh_dec_q5_0(float *dst, const void *src, int n)
{
    const mh_block_q5_0 *b = (const mh_block_q5_0 *)src;
    int nb = n / MH_QK;
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(b[i].d);
        uint32_t qh;
        memcpy(&qh, b[i].qh, 4);
        for (int j = 0; j < MH_QK / 2; j++) {
            int xh0 = (int)((qh >> j) & 1u) << 4;
            int xh1 = (int)((qh >> (j + 16)) & 1u) << 4;
            int q0 = (b[i].qs[j] & 0x0F) | xh0;
            int q1 = (b[i].qs[j] >> 4) | xh1;
            dst[(size_t)i * MH_QK + j] = d * (float)(q0 - 16);
            dst[(size_t)i * MH_QK + j + 16] = d * (float)(q1 - 16);
        }
    }
}

/* Q6_K: 16 sub-blocks of 16 weights, 6-bit values around a -32 centre, one
 * signed scale per sub-block. */
static inline void mh_dec_q6_k(float *dst, const void *src, int n)
{
    const mh_block_q6_k *b = (const mh_block_q6_k *)src;
    int nb = n / MH_QK_K;
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(b[i].d);
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        const int8_t  *sc = b[i].scales;
        float *y = dst + (size_t)i * MH_QK_K;
        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

/* Q2_K: 16 groups of 16, 2-bit codes 0..3 with a 4-bit scale and min each. */
static inline void mh_q3_k_scales8(const uint8_t scales[12], int8_t out[16])
{
    uint32_t aux[4] = { 0, 0, 0, 0 };
    memcpy(aux, scales, 12);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(out, aux, 16);
}

static inline void mh_dec_q2_k(float *dst, const void *src, int n)
{
    const mh_block_q2_k *b = (const mh_block_q2_k *)src;
    const int nb = n / MH_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = mh_f16_to_f32(b[i].d);
        const float dm = mh_f16_to_f32(b[i].dmin);
        float *y = dst + (size_t)i * MH_QK_K;
        int is = 0;
        for (int nh = 0; nh < 2; nh++) {
            const uint8_t *q = b[i].qs + nh * 32;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = b[i].scales[is++];
                float dl = d * (float)(sc & 15), ml = dm * (float)(sc >> 4);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                sc = b[i].scales[is++];
                dl = d * (float)(sc & 15); ml = dm * (float)(sc >> 4);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
        }
    }
}

static inline void mh_dec_q3_k(float *dst, const void *src, int n)
{
    const mh_block_q3_k *b = (const mh_block_q3_k *)src;
    const int nb = n / MH_QK_K;
    for (int i = 0; i < nb; i++) {
        int8_t sc8[16];
        mh_q3_k_scales8(b[i].scales, sc8);
        const float d = mh_f16_to_f32(b[i].d);
        float *y = dst + (size_t)i * MH_QK_K;
        uint8_t m = 1;
        int is = 0;
        for (int nh = 0; nh < 2; nh++) {
            const uint8_t *q = b[i].qs + nh * 32;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d * (float)(sc8[is++] - 32);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)(((q[l] >> shift) & 3) - ((b[i].hmask[l] & m) ? 0 : 4));
                dl = d * (float)(sc8[is++] - 32);
                for (int l = 0; l < 16; l++)
                    *y++ = dl * (float)(((q[l + 16] >> shift) & 3) - ((b[i].hmask[l + 16] & m) ? 0 : 4));
                shift += 2;
                m <<= 1;
            }
        }
    }
}

static inline void mh_dec_q5_k(float *dst, const void *src, int n)
{
    const mh_block_q5_k *b = (const mh_block_q5_k *)src;
    const int nb = n / MH_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = mh_f16_to_f32(b[i].d);
        const float dm = mh_f16_to_f32(b[i].dmin);
        const uint8_t *ql = b[i].qs;
        const uint8_t *qh = b[i].qh;
        float *y = dst + (size_t)i * MH_QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; j++) {
            uint8_t sc, mn;
            mh_q4_k_scale_min(is + 0, b[i].scales, &sc, &mn);
            float d1 = d * (float)sc, m1 = dm * (float)mn;
            mh_q4_k_scale_min(is + 1, b[i].scales, &sc, &mn);
            float d2 = d * (float)sc, m2 = dm * (float)mn;
            for (int l = 0; l < 32; l++)
                *y++ = d1 * (float)((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++)
                *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static inline void mh_dec_any(float *dst, const void *src, int n, int type)
{
    switch (type) {
    case MH_T_F32:  memcpy(dst, src, (size_t)n * sizeof(float)); break;
    case MH_T_F16:  mh_dec_f16(dst, src, n); break;
    case MH_T_BF16: mh_dec_bf16(dst, src, n); break;
    case MH_T_Q4_0: mh_dec_q4_0(dst, src, n); break;
    case MH_T_Q5_0: mh_dec_q5_0(dst, src, n); break;
    case MH_T_Q8_0: mh_dec_q8_0(dst, src, n); break;
    case MH_T_Q2_K: mh_dec_q2_k(dst, src, n); break;
    case MH_T_Q3_K: mh_dec_q3_k(dst, src, n); break;
    case MH_T_Q4_K: mh_dec_q4_k(dst, src, n); break;
    case MH_T_Q5_K: mh_dec_q5_k(dst, src, n); break;
    case MH_T_Q6_K: mh_dec_q6_k(dst, src, n); break;
    default: for (int i = 0; i < n; i++) dst[i] = 0.0f; break;
    }
}

/* --- elementwise ops, plain C form ---------------------------------------- */
static inline void mh_rmsnorm_plain(float *out, const float *x, const float *w, int n, float eps)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)x[i] * (double)x[i];
    float scale = (float)(1.0 / sqrt(sum / (double)n + (double)eps));
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

static inline void mh_softmax_plain(float *x, int n)
{
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += (double)x[i];
    }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static inline void mh_silu_mul_plain(float *out, const float *g, const float *u, int n)
{
    for (int i = 0; i < n; i++) {
        float v = g[i];
        out[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}

static inline void mh_vec_scale_add_plain(float *out, const float *a, float s, int n)
{
    for (int i = 0; i < n; i++) out[i] += a[i] * s;
}

static inline void mh_rope_plain(float *q, float *k, int n_head, int n_head_kv,
                                 int head_dim, double pos, float theta)
{
    const int half = head_dim / 2, nt = n_head + n_head_kv;
    /* The angle depends on the pair, not the head, so one cos/sin serves every
     * head. The values are the same ones, taken in the same order per pair, so
     * the result does not move. */
    for (int i = 0; i < half; i++) {
        double freq = pow((double)theta, -2.0 * (double)i / (double)head_dim);
        double ang = pos * freq;
        double c = cos(ang), s = sin(ang);
        for (int h = 0; h < nt; h++) {
            float *v = (h < n_head) ? q + (size_t)h * head_dim
                                    : k + (size_t)(h - n_head) * head_dim;
            double x0 = v[i], x1 = v[i + half];
            v[i] = (float)(x0 * c - x1 * s);
            v[i + half] = (float)(x0 * s + x1 * c);
        }
    }
}

/* row dot over one row of a quantized or float matrix */
static inline float mh_row_dot_any(const void *row, const float *x, int n, int type,
                                   float *scratch)
{
    float *w = scratch;
    if (type == MH_T_F32) {
        /* a row of plain floats: the same dot, not a stub. The old guard gave
         * one product, which no caller could tell from a wrong answer. */
        double acc = 0.0;
        const float *w32 = (const float *)row;
        for (int i = 0; i < n; i++) acc += (double)w32[i] * (double)x[i];
        return (float)acc;
    }
    mh_dec_any(w, row, n, type);
    double acc = 0.0;
    for (int i = 0; i < n; i++) acc += (double)w[i] * (double)x[i];
    return (float)acc;
}

/* --- fused quantized matvec ------------------------------------------------
 *
 * The blocks are decoded inside the dot loop. No block is expanded into a
 * float buffer, and there is no call per block. A block that stores
 * value = a*q - b is summed as a*sum(q*x) - b*sum(x); the sum of x over each
 * sub-block is the same for every row, so it is computed once per matvec. */

#define MH_FUSED_XS_MAX 8192

/* sum of x over each group sized run, groups of `group` floats */
static inline void mh_fused_xs(float *xs, const float *x, int n, int group)
{
    int nb = n / group;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * (size_t)group;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 4 <= group; i += 4) {
            s0 += xp[i]; s1 += xp[i + 1]; s2 += xp[i + 2]; s3 += xp[i + 3];
        }
        for (; i < group; i++) s0 += xp[i];
        xs[b] = (s0 + s1) + (s2 + s3);
    }
}

static inline int mh_fused_ok(int n_in, int group)
{
    return n_in > 0 && (n_in % group) == 0 && (n_in / group) <= MH_FUSED_XS_MAX;
}

static inline void mh_mv_zero(float *y, int n_out)
{
    for (int i = 0; i < n_out; i++) y[i] = 0.0f;
}

static inline void mh_mv_q8_0_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q8_0 *w = (const mh_block_q8_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q8_0 *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            const int8_t *q = row[b].qs;
            float s = 0.0f;
            for (int i = 0; i < MH_QK; i++) s += (float)q[i] * xp[i];
            acc += mh_f16_to_f32(row[b].d) * s;
        }
        y[r] = acc;
    }
}

/* F16 and BF16 in the fused form: the two bytes become a float inside the dot
 * loop, so there is no decode buffer and no call per block. The scalar version
 * keeps a double accumulator, which is the exact one. */
static inline void mh_mv_f16_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        double acc = 0.0;
        for (int i = 0; i < n_in; i++) acc += (double)mh_f16_to_f32(row[i]) * x[i];
        y[r] = (float)acc;
    }
}

static inline void mh_mv_bf16_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        double acc = 0.0;
        for (int i = 0; i < n_in; i++) acc += (double)mh_bf16_to_f32(row[i]) * x[i];
        y[r] = (float)acc;
    }
}

static inline void mh_mv_q4_0_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            float s = 0.0f;
            for (int j = 0; j < MH_QK / 2; j++) {
                s += (float)(row[b].qs[j] & 0x0F) * xp[j];
                s += (float)(row[b].qs[j] >> 4) * xp[j + MH_QK / 2];
            }
            acc += mh_f16_to_f32(row[b].d) * (s - 8.0f * xs[b]);
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q5_0_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_0 *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            uint32_t qh;
            memcpy(&qh, row[b].qh, 4);
            float s = 0.0f;
            for (int j = 0; j < MH_QK / 2; j++) {
                int q0 = (row[b].qs[j] & 0x0F) | (int)((qh >> j) & 1u) * 16;
                int q1 = (row[b].qs[j] >> 4) | (int)((qh >> (j + 16)) & 1u) * 16;
                s += (float)q0 * xp[j];
                s += (float)q1 * xp[j + MH_QK / 2];
            }
            acc += mh_f16_to_f32(row[b].d) * (s - 16.0f * xs[b]);
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q4_k_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 32);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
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
                float s0 = 0.0f, s1 = 0.0f;
                const float *x0 = xp + (size_t)j * 64;
                for (int l = 0; l < 32; l++) {
                    s0 += (float)(qs[l] & 0x0F) * x0[l];
                    s1 += (float)(qs[l] >> 4) * x0[l + 32];
                }
                acc += (d * (float)sc0) * s0 - (dm * (float)m0) * xsb[j * 2 + 0];
                acc += (d * (float)sc1) * s1 - (dm * (float)m1) * xsb[j * 2 + 1];
                qs += 32;
                is += 2;
            }
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q2_k_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || (n_in / 16) > MH_FUSED_XS_MAX) {
        mh_mv_zero(y, n_out); return;
    }
    const int nb = n_in / MH_QK_K;
    const mh_block_q2_k *w = (const mh_block_q2_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 16);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q2_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const float *xsb = xs + (size_t)b * 16;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            int is = 0;
            for (int nh = 0; nh < 2; nh++) {
                const uint8_t *q = row[b].qs + nh * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = row[b].scales[is++];
                    float dl = d * (float)(sc & 15), ml = dm * (float)(sc >> 4);
                    float s = 0.0f;
                    const float *xg = xp + nh * 128 + j * 32;
                    for (int l = 0; l < 16; l++)
                        s += (float)((q[l] >> shift) & 3) * xg[l];
                    acc += dl * s - ml * xsb[nh * 8 + j * 2];
                    sc = row[b].scales[is++];
                    dl = d * (float)(sc & 15); ml = dm * (float)(sc >> 4);
                    s = 0.0f;
                    for (int l = 0; l < 16; l++)
                        s += (float)((q[l + 16] >> shift) & 3) * xg[l + 16];
                    acc += dl * s - ml * xsb[nh * 8 + j * 2 + 1];
                    shift += 2;
                }
            }
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q3_k_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q3_k *w = (const mh_block_q3_k *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q3_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            int8_t sc8[16];
            mh_q3_k_scales8(row[b].scales, sc8);
            const float *xp = x + (size_t)b * MH_QK_K;
            const float d = mh_f16_to_f32(row[b].d);
            uint8_t m = 1;
            int is = 0;
            for (int nh = 0; nh < 2; nh++) {
                const uint8_t *q = row[b].qs + nh * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl = d * (float)(sc8[is++] - 32);
                    float s = 0.0f;
                    const float *xg = xp + nh * 128 + j * 32;
                    for (int l = 0; l < 16; l++)
                        s += (float)(((q[l] >> shift) & 3) -
                                     ((row[b].hmask[l] & m) ? 0 : 4)) * xg[l];
                    acc += dl * s;
                    dl = d * (float)(sc8[is++] - 32);
                    s = 0.0f;
                    for (int l = 0; l < 16; l++)
                        s += (float)(((q[l + 16] >> shift) & 3) -
                                     ((row[b].hmask[l + 16] & m) ? 0 : 4)) * xg[l + 16];
                    acc += dl * s;
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q5_k_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || (n_in / 32) > MH_FUSED_XS_MAX) {
        mh_mv_zero(y, n_out); return;
    }
    const int nb = n_in / MH_QK_K;
    const mh_block_q5_k *w = (const mh_block_q5_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 32);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const float *xsb = xs + (size_t)b * 8;
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            const uint8_t *ql = row[b].qs;
            const uint8_t *qh = row[b].qh;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; j++) {
                uint8_t sc, mn;
                mh_q4_k_scale_min(is + 0, row[b].scales, &sc, &mn);
                float s = 0.0f;
                const float *xg = xp + j * 64;
                for (int l = 0; l < 32; l++)
                    s += (float)((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) * xg[l];
                acc += d * (float)sc * s - dm * (float)mn * xsb[j * 2 + 0];
                mh_q4_k_scale_min(is + 1, row[b].scales, &sc, &mn);
                s = 0.0f;
                for (int l = 0; l < 32; l++)
                    s += (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * xg[l + 32];
                acc += d * (float)sc * s - dm * (float)mn * xsb[j * 2 + 1];
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        y[r] = acc;
    }
}

static inline void mh_mv_q2_k_2(float *y0, float *y1, const void *W,
                                const float *x0, const float *x1, int n_out, int n_in)
{
    mh_mv_q2_k_fused(y0, W, x0, n_out, n_in);
    mh_mv_q2_k_fused(y1, W, x1, n_out, n_in);
}
static inline void mh_mv_q3_k_2(float *y0, float *y1, const void *W,
                                const float *x0, const float *x1, int n_out, int n_in)
{
    mh_mv_q3_k_fused(y0, W, x0, n_out, n_in);
    mh_mv_q3_k_fused(y1, W, x1, n_out, n_in);
}
static inline void mh_mv_q5_k_2(float *y0, float *y1, const void *W,
                                const float *x0, const float *x1, int n_out, int n_in)
{
    mh_mv_q5_k_fused(y0, W, x0, n_out, n_in);
    mh_mv_q5_k_fused(y1, W, x1, n_out, n_in);
}

static inline void mh_mv_q6_k_fused(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 16);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *ql = row[b].ql;
            const uint8_t *qh = row[b].qh;
            const int8_t  *sc = row[b].scales;
            float d = mh_f16_to_f32(row[b].d);
            const float *xsb = xs + (size_t)b * 16;
            for (int half = 0; half < 2; half++) {
                const float *xh = xp + (size_t)half * 128;
                const int8_t *sch = sc + half * 8;
                const float *xsh = xsb + half * 8;
                for (int set = 0; set < 4; set++) {
                    const uint8_t *qls = ql + ((set == 1 || set == 3) ? 32 : 0);
                    int nib = (set >= 2) ? 4 : 0;   /* low or high nibble of ql */
                    int hib = 2 * set;              /* 2 high bits in qh */
                    const float *xv = xh + (size_t)set * 32;
                    /* four independent sums: one add chain would stall */
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int l = 0; l < 16; l += 2) {
                        int q00 = ((qls[l] >> nib) & 0x0F) | (((qh[l] >> hib) & 3) << 4);
                        int q01 = ((qls[l + 1] >> nib) & 0x0F) | (((qh[l + 1] >> hib) & 3) << 4);
                        int q10 = ((qls[16 + l] >> nib) & 0x0F) | (((qh[16 + l] >> hib) & 3) << 4);
                        int q11 = ((qls[17 + l] >> nib) & 0x0F) | (((qh[17 + l] >> hib) & 3) << 4);
                        a0 += (float)q00 * xv[l];
                        a1 += (float)q01 * xv[l + 1];
                        a2 += (float)q10 * xv[16 + l];
                        a3 += (float)q11 * xv[17 + l];
                    }
                    int sub = set * 2;
                    acc += (d * (float)sch[sub]) * ((a0 + a1) - 32.0f * xsh[sub]);
                    acc += (d * (float)sch[sub + 1]) * ((a2 + a3) - 32.0f * xsh[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y[r] = acc;
    }
}

#endif
