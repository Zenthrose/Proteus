/* ref.c - the truth. Every operation implemented in plain double precision,
 * written from the definitions, with no fast-path tricks. */
#include <math.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"

double mh_ref_dot(const float *a, const float *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

void mh_ref_rmsnorm(float *out, const float *x, const float *w, int n, double eps)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)x[i] * (double)x[i];
    double mean = sum / (double)n;
    double scale = 1.0 / sqrt(mean + eps);
    for (int i = 0; i < n; i++)
        out[i] = (float)((double)x[i] * scale * (double)w[i]);
}

void mh_ref_softmax(float *x, int n)
{
    double mx = (double)x[0];
    for (int i = 1; i < n; i++) if ((double)x[i] > mx) mx = (double)x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double e = exp((double)x[i] - mx);
        x[i] = (float)e;
        sum += e;
    }
    for (int i = 0; i < n; i++) x[i] = (float)((double)x[i] / sum);
}

void mh_ref_silu_mul(float *out, const float *g, const float *u, int n)
{
    for (int i = 0; i < n; i++) {
        double v = (double)g[i];
        double s = v / (1.0 + exp(-v));
        out[i] = (float)(s * (double)u[i]);
    }
}

void mh_ref_rope(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                 double pos, double theta)
{
    int half = head_dim / 2;
    for (int h = 0; h < n_head + n_head_kv; h++) {
        float *v = (h < n_head) ? q + (size_t)h * head_dim : k + (size_t)(h - n_head) * head_dim;
        for (int i = 0; i < half; i++) {
            double freq = pow(theta, -2.0 * (double)i / (double)head_dim);
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = (double)v[i], x1 = (double)v[i + half];
            v[i] = (float)(x0 * c - x1 * s);
            v[i + half] = (float)(x0 * s + x1 * c);
        }
    }
}

void mh_ref_matvec(float *y, const float *W, const float *x, int n_out, int n_in)
{
    for (int r = 0; r < n_out; r++) {
        double acc = 0.0;
        const float *row = W + (size_t)r * n_in;
        for (int c = 0; c < n_in; c++) acc += (double)row[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

/* independent decoders, in double, from the format definitions */
void mh_ref_dequant(float *dst, const void *src, int n, int type)
{
    switch (type) {
    case MH_T_F32:
        memcpy(dst, src, (size_t)n * sizeof(float));
        break;
    case MH_T_F16: {
        const uint16_t *s = (const uint16_t *)src;
        for (int i = 0; i < n; i++) dst[i] = mh_f16_to_f32(s[i]);
        break;
    }
    case MH_T_BF16: {
        const uint16_t *s = (const uint16_t *)src;
        for (int i = 0; i < n; i++) dst[i] = mh_bf16_to_f32(s[i]);
        break;
    }
    case MH_T_Q8_0: {
        const mh_block_q8_0 *b = (const mh_block_q8_0 *)src;
        for (int i = 0; i < n / MH_QK; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            for (int j = 0; j < MH_QK; j++)
                dst[(size_t)i * MH_QK + j] = (float)(d * (double)b[i].qs[j]);
        }
        break;
    }
    case MH_T_Q4_0: {
        const mh_block_q4_0 *b = (const mh_block_q4_0 *)src;
        for (int i = 0; i < n / MH_QK; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            for (int j = 0; j < MH_QK / 2; j++) {
                int lo = (int)(b[i].qs[j] & 0x0F) - 8;
                int hi = (int)(b[i].qs[j] >> 4) - 8;
                dst[(size_t)i * MH_QK + j] = (float)(d * (double)lo);
                dst[(size_t)i * MH_QK + j + MH_QK / 2] = (float)(d * (double)hi);
            }
        }
        break;
    }
    case MH_T_Q5_0: {
        const mh_block_q5_0 *b = (const mh_block_q5_0 *)src;
        for (int i = 0; i < n / MH_QK; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            uint32_t qh;
            memcpy(&qh, b[i].qh, 4);
            for (int j = 0; j < MH_QK / 2; j++) {
                int q0 = (b[i].qs[j] & 0x0F) | (((qh >> j) & 1u) << 4);
                int q1 = (b[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4);
                dst[(size_t)i * MH_QK + j] = (float)(d * (double)(q0 - 16));
                dst[(size_t)i * MH_QK + j + 16] = (float)(d * (double)(q1 - 16));
            }
        }
        break;
    }
    case MH_T_Q6_K: {
        const mh_block_q6_k *b = (const mh_block_q6_k *)src;
        for (int i = 0; i < n / MH_QK_K; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            float *y = dst + (size_t)i * MH_QK_K;
            for (int half = 0; half < 2; half++) {
                const uint8_t *ql = b[i].ql + half * 64;
                const uint8_t *qh = b[i].qh + half * 32;
                const int8_t  *sc = b[i].scales + half * 8;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[half * 128 + l + 0]  = (float)(d * (double)sc[is + 0] * (double)q1);
                    y[half * 128 + l + 32] = (float)(d * (double)sc[is + 2] * (double)q2);
                    y[half * 128 + l + 64] = (float)(d * (double)sc[is + 4] * (double)q3);
                    y[half * 128 + l + 96] = (float)(d * (double)sc[is + 6] * (double)q4);
                }
            }
        }
        break;
    }
    case MH_T_Q2_K: {
        const mh_block_q2_k *b = (const mh_block_q2_k *)src;
        for (int i = 0; i < n / MH_QK_K; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            double dm = (double)mh_f16_to_f32(b[i].dmin);
            float *y = dst + (size_t)i * MH_QK_K;
            int is = 0;
            for (int nh = 0; nh < 2; nh++) {
                const uint8_t *q = b[i].qs + nh * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = b[i].scales[is++];
                    double dl = d * (double)(sc & 15), ml = dm * (double)(sc >> 4);
                    for (int l = 0; l < 16; l++)
                        *y++ = (float)(dl * (double)((q[l] >> shift) & 3) - ml);
                    sc = b[i].scales[is++];
                    dl = d * (double)(sc & 15); ml = dm * (double)(sc >> 4);
                    for (int l = 0; l < 16; l++)
                        *y++ = (float)(dl * (double)((q[l + 16] >> shift) & 3) - ml);
                    shift += 2;
                }
            }
        }
        break;
    }
    case MH_T_Q3_K: {
        const mh_block_q3_k *b = (const mh_block_q3_k *)src;
        for (int i = 0; i < n / MH_QK_K; i++) {
            uint32_t aux[4] = { 0, 0, 0, 0 };
            memcpy(aux, b[i].scales, 12);
            const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            int8_t sc8[16];
            memcpy(sc8, aux, 16);
            double d = (double)mh_f16_to_f32(b[i].d);
            float *y = dst + (size_t)i * MH_QK_K;
            uint8_t m = 1;
            int is = 0;
            for (int nh = 0; nh < 2; nh++) {
                const uint8_t *q = b[i].qs + nh * 32;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    double dl = d * (double)(sc8[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int v = (int)((q[l] >> shift) & 3) -
                                ((b[i].hmask[l] & m) ? 0 : 4);
                        *y++ = (float)(dl * (double)v);
                    }
                    dl = d * (double)(sc8[is++] - 32);
                    for (int l = 0; l < 16; l++) {
                        int v = (int)((q[l + 16] >> shift) & 3) -
                                ((b[i].hmask[l + 16] & m) ? 0 : 4);
                        *y++ = (float)(dl * (double)v);
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        break;
    }
    case MH_T_Q5_K: {
        const mh_block_q5_k *b = (const mh_block_q5_k *)src;
        for (int i = 0; i < n / MH_QK_K; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            double dm = (double)mh_f16_to_f32(b[i].dmin);
            const uint8_t *ql = b[i].qs;
            const uint8_t *qh = b[i].qh;
            float *y = dst + (size_t)i * MH_QK_K;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; j++) {
                int sc, mn;
                if (is < 4) { sc = b[i].scales[is] & 63; mn = b[i].scales[is + 4] & 63; }
                else {
                    sc = (b[i].scales[is + 4] & 0x0F) | ((b[i].scales[is - 4] >> 6) << 4);
                    mn = (b[i].scales[is + 4] >> 4) | ((b[i].scales[is] >> 6) << 4);
                }
                double d1 = d * (double)sc, m1 = dm * (double)mn;
                int is1 = is + 1;
                if (is1 < 4) { sc = b[i].scales[is1] & 63; mn = b[i].scales[is1 + 4] & 63; }
                else {
                    sc = (b[i].scales[is1 + 4] & 0x0F) | ((b[i].scales[is1 - 4] >> 6) << 4);
                    mn = (b[i].scales[is1 + 4] >> 4) | ((b[i].scales[is1] >> 6) << 4);
                }
                double d2 = d * (double)sc, m2 = dm * (double)mn;
                for (int l = 0; l < 32; l++)
                    *y++ = (float)(d1 * (double)((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - m1);
                for (int l = 0; l < 32; l++)
                    *y++ = (float)(d2 * (double)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2);
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        break;
    }
    case MH_T_Q4_K: {
        const mh_block_q4_k *b = (const mh_block_q4_k *)src;
        for (int i = 0; i < n / MH_QK_K; i++) {
            double d = (double)mh_f16_to_f32(b[i].d);
            double dmin = (double)mh_f16_to_f32(b[i].dmin);
            const uint8_t *qs = b[i].qs;
            int idx = 0;
            for (int sub = 0; sub < 8; sub++) {
                int sc, mn;
                if (sub < 4) { sc = b[i].scales[sub] & 63; mn = b[i].scales[sub + 4] & 63; }
                else {
                    sc = (b[i].scales[sub + 4] & 0x0F) | ((b[i].scales[sub - 4] >> 6) << 4);
                    mn = (b[i].scales[sub + 4] >> 4) | ((b[i].scales[sub] >> 6) << 4);
                }
                if (sub % 2 == 0) qs = b[i].qs + (sub / 2) * 32;
                for (int l = 0; l < 32; l++) {
                    int q = (sub % 2 == 0) ? (qs[l] & 0x0F) : (qs[l] >> 4);
                    dst[(size_t)i * MH_QK_K + idx++] = (float)(d * (double)sc * (double)q - dmin * (double)mn);
                }
            }
        }
        break;
    }
    default:
        memset(dst, 0, (size_t)n * sizeof(float));
        break;
    }
}

/* --- backend checking ------------------------------------------------------ */

static double rel_err(double got, double want)
{
    double denom = fabs(want) > 1e-12 ? fabs(want) : 1.0;
    return fabs(got - want) / denom;
}

static void fill_random(float *v, int n, uint32_t *seed)
{
    for (int i = 0; i < n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        v[i] = ((float)((*seed >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
}

/* build a valid block buffer of the given type, without needing an encoder */
static size_t make_blocks(void *buf, int n, int type, uint32_t seed)
{
    const mh_type_info *ti = mh_type(type);
    size_t bytes = (size_t)(n / ti->block_elems) * ti->block_bytes;
    unsigned char *p = buf;
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < bytes; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = (unsigned char)(s >> 16);
    }
    int nblocks = n / ti->block_elems;
    for (int b = 0; b < nblocks; b++) {
        unsigned char *base = p + (size_t)b * ti->block_bytes;
        switch (type) {
        case MH_T_F16: {
            const float *f = (const float *)0;
            (void)f;
            uint16_t h = mh_f32_to_f16(0.75f);
            memcpy(base, &h, 2);
            break;
        }
        case MH_T_BF16: {
            uint16_t h = mh_f32_to_bf16(0.75f);
            memcpy(base, &h, 2);
            break;
        }
        case MH_T_Q4_0: {
            uint16_t h = mh_f32_to_f16(0.05f);
            memcpy(base, &h, 2);
            break;
        }
        case MH_T_Q8_0: {
            uint16_t h = mh_f32_to_f16(0.05f);
            memcpy(base, &h, 2);
            break;
        }
        case MH_T_Q2_K: {
            for (int k = 0; k < 16; k++) base[k] = (unsigned char)(((k * 23) % 12) + 1) | ((((k + 5) * 17) % 12 + 1) << 4);
            { uint16_t d = mh_f32_to_f16(0.02f), dm = mh_f32_to_f16(0.01f);
              memcpy(base + 80, &d, 2); memcpy(base + 82, &dm, 2); }
            break;
        }
        case MH_T_Q3_K: {
            for (int k = 0; k < 12; k++) base[96 + k] = (unsigned char)(((k * 37) % 60) + 2);
            { uint16_t d = mh_f32_to_f16(0.02f); memcpy(base + 108, &d, 2); }
            break;
        }
        case MH_T_Q5_K: {
            for (int k = 0; k < 12; k++) base[4 + k] = (unsigned char)(((k * 37) % 63) + 1);
            { uint16_t d = mh_f32_to_f16(0.02f), dm = mh_f32_to_f16(0.01f);
              memcpy(base, &d, 2); memcpy(base + 2, &dm, 2); }
            break;
        }
        case MH_T_Q4_K: {
            uint16_t d = mh_f32_to_f16(0.02f), dm = mh_f32_to_f16(0.01f);
            memcpy(base, &d, 2);
            memcpy(base + 2, &dm, 2);
            for (int k = 0; k < 12; k++) base[4 + k] = (unsigned char)(((k * 37) % 63) + 1);
            break;
        }
        case MH_T_Q5_0: {
            uint16_t h = mh_f32_to_f16(0.05f);
            memcpy(base, &h, 2);
            break;
        }
        case MH_T_Q6_K: {
            mh_block_q6_k *b = (mh_block_q6_k *)base;
            b->d = mh_f32_to_f16(0.02f);
            for (int k = 0; k < 16; k++) b->scales[k] = (int8_t)((k * 17) % 120 + 1);
            break;
        }
        default:
            break;
        }
    }
    return bytes;
}

int mh_ref_check_backend(const mh_backend *b, int verbose, char *msg, size_t msgcap)
{
    const int n = 1024;
    float *a = mh_alloc(sizeof(float) * n);
    float *x = mh_alloc(sizeof(float) * n);
    float *want = mh_alloc(sizeof(float) * n);
    float *got = mh_alloc(sizeof(float) * n);
    float *wbuf = mh_alloc(sizeof(float) * n);
    unsigned char *blk = mh_alloc(4u << 20);
    int failures = 0;
    double worst = 0.0;
    uint32_t seed = 12345u;

    fill_random(a, n, &seed);
    fill_random(x, n, &seed);

    /* dot */
    {
        double want_d = mh_ref_dot(a, x, n);
        double got_d = (double)b->dot_f32(a, x, n);
        double e = rel_err(got_d, want_d);
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s dot rel err %.3g", b->name, e); }
    }

    /* rmsnorm */
    {
        fill_random(wbuf, n, &seed);
        mh_ref_rmsnorm(want, x, wbuf, n, 1e-5);
        b->rmsnorm(got, x, wbuf, n, 1e-5f);
        double e = 0.0;
        for (int i = 0; i < n; i++) e = MH_MAX(e, rel_err(got[i], want[i]));
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s rmsnorm rel err %.3g", b->name, e); }
    }

    /* softmax */
    {
        memcpy(want, x, sizeof(float) * n);
        memcpy(got, x, sizeof(float) * n);
        mh_ref_softmax(want, n);
        b->softmax(got, n);
        double e = 0.0;
        for (int i = 0; i < n; i++) e = MH_MAX(e, fabs((double)got[i] - want[i]));
        if (e > worst) worst = e;
        if (e > 2e-6) { failures++; if (verbose) MH_ERR("%s softmax abs err %.3g", b->name, e); }
    }

    /* silu_mul */
    {
        fill_random(wbuf, n, &seed);
        mh_ref_silu_mul(want, a, wbuf, n);
        b->silu_mul(got, a, wbuf, n);
        double e = 0.0;
        for (int i = 0; i < n; i++) e = MH_MAX(e, rel_err(got[i], want[i]));
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s silu rel err %.3g", b->name, e); }
    }

    /* rope, 4 heads of 32, 2 kv heads */
    {
        const int nh = 4, nkv = 2, hd = 32;
        int total = (nh + nkv) * hd;
        float *q0 = mh_alloc(sizeof(float) * nh * hd);
        float *k0 = mh_alloc(sizeof(float) * nkv * hd);
        float *q1 = mh_alloc(sizeof(float) * nh * hd);
        float *k1 = mh_alloc(sizeof(float) * nkv * hd);
        fill_random(q0, nh * hd, &seed);
        fill_random(k0, nkv * hd, &seed);
        memcpy(q1, q0, sizeof(float) * nh * hd);
        memcpy(k1, k0, sizeof(float) * nkv * hd);
        mh_ref_rope(q0, k0, nh, nkv, hd, 37.0, 10000.0);
        b->rope(q1, k1, nh, nkv, hd, 37.0, 10000.0f);
        double e = 0.0;
        for (int i = 0; i < total; i++) {
            const float *p0 = i < nh * hd ? q0 : k0;
            const float *p1 = i < nh * hd ? q1 : k1;
            int j = i < nh * hd ? i : i - nh * hd;
            e = MH_MAX(e, rel_err(p1[j], p0[j]) + (i >= nh * hd ? -0.0 : 0.0));
        }
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s rope rel err %.3g", b->name, e); }
        mh_free(q0); mh_free(k0); mh_free(q1); mh_free(k1);
    }

    /* vec_scale_add: out += a*s */
    {
        const int n = 1024;
        float *o0 = mh_alloc(sizeof(float) * n);
        float *o1 = mh_alloc(sizeof(float) * n);
        fill_random(o0, n, &seed);
        fill_random(wbuf, n, &seed);
        memcpy(o1, o0, sizeof(float) * n);
        for (int i = 0; i < n; i++)
            o0[i] = (float)((double)o0[i] + (double)wbuf[i] * 0.75);
        b->vec_scale_add(o1, wbuf, 0.75f, n);
        double e = 0.0;
        for (int i = 0; i < n; i++) e = MH_MAX(e, rel_err(o1[i], o0[i]));
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s vec_scale_add rel err %.3g", b->name, e); }
        mh_free(o0); mh_free(o1);
    }

    /* matvec f32: 64 x 512 */
    {
        const int no = 64, ni = 512;
        float *W = mh_alloc(sizeof(float) * no * ni);
        float *y0 = mh_alloc(sizeof(float) * no);
        float *y1 = mh_alloc(sizeof(float) * no);
        fill_random(W, no * ni, &seed);
        mh_ref_matvec(y0, W, x, no, ni);
        b->matvec_f32(y1, W, x, no, ni);
        double e = 0.0;
        for (int i = 0; i < no; i++) e = MH_MAX(e, rel_err(y1[i], y0[i]));
        if (e > worst) worst = e;
        if (e > 2e-5) { failures++; if (verbose) MH_ERR("%s matvec f32 rel err %.3g", b->name, e); }
        mh_free(W); mh_free(y0); mh_free(y1);
    }

    /* dequant + typed matvec for every format */
    {
        const int ni = 512, no = 32;
        float *W = mh_alloc(sizeof(float) * no * ni);
        float *y0 = mh_alloc(sizeof(float) * no);
        float *y1 = mh_alloc(sizeof(float) * no);
        float *dec_ref = mh_alloc(sizeof(float) * ni);
        float *dec_got = mh_alloc(sizeof(float) * ni);
        fill_random(W, no * ni, &seed);
        /* second token vector, for the two-token kernels */
        float *x2 = mh_alloc(sizeof(float) * ni);
        fill_random(x2, ni, &seed);

        const int types[] = { MH_T_F16, MH_T_BF16, MH_T_Q4_0, MH_T_Q5_0, MH_T_Q8_0,
                              MH_T_Q2_K, MH_T_Q3_K, MH_T_Q4_K, MH_T_Q5_K, MH_T_Q6_K };
        for (int ti = 0; ti < MH_ARRAY_LEN(types); ti++) {
            int type = types[ti];
            size_t rb = mh_type_row_bytes(type, ni);
            size_t total = rb * no;
            if (total > (4u << 20)) {
                MH_ERR("%s: %s block buffer too small for the test", b->name, mh_type(type)->name);
                failures++;
                continue;
            }
            make_blocks(blk, ni, type, (uint32_t)(900 + ti));
            /* replicate the same block content for all rows */
            for (int r = 1; r < no; r++) memcpy(blk + rb * r, blk, rb);

            /* dequant agreement */
            mh_ref_dequant(dec_ref, blk, ni, type);
            b->dequant(dec_got, blk, ni, type);
            double de = 0.0;
            for (int i = 0; i < ni; i++) de = MH_MAX(de, rel_err(dec_got[i], dec_ref[i]));
            double dtol = (type == MH_T_Q2_K || type == MH_T_Q3_K || type == MH_T_Q4_K ||
                           type == MH_T_Q5_K || type == MH_T_Q6_K || type == MH_T_Q5_0) ? 1e-6 : 0.0;
            if (de > dtol) {
                failures++;
                if (verbose) MH_ERR("%s dequant %s rel err %.3g", b->name, mh_type(type)->name, de);
            }

            /* typed matvec against ref dequant + double dot */
            void (*mv)(float *, const void *, const float *, int, int) = NULL;
            switch (type) {
            case MH_T_F16: mv = b->matvec_f16; break;
            case MH_T_BF16: mv = b->matvec_bf16; break;
            case MH_T_Q4_0: mv = b->matvec_q4_0; break;
            case MH_T_Q5_0: mv = b->matvec_q5_0; break;
            case MH_T_Q8_0: mv = b->matvec_q8_0; break;
            case MH_T_Q2_K: mv = b->matvec_q2_k; break;
            case MH_T_Q3_K: mv = b->matvec_q3_k; break;
            case MH_T_Q4_K: mv = b->matvec_q4_k; break;
            case MH_T_Q5_K: mv = b->matvec_q5_k; break;
            case MH_T_Q6_K: mv = b->matvec_q6_k; break;
            }
            if (!mv) { failures++; continue; }
            for (int r = 0; r < no; r++) {
                mh_ref_dequant(dec_ref, blk + rb * r, ni, type);
                y0[r] = (float)mh_ref_dot(dec_ref, x, ni);
            }
            mv(y1, blk, x, no, ni);
            double e = 0.0;
            for (int i = 0; i < no; i++) e = MH_MAX(e, rel_err(y1[i], y0[i]));
            if (e > worst) worst = e;
            if (e > 2e-5) {
                failures++;
                if (verbose) MH_ERR("%s matvec %s rel err %.3g", b->name, mh_type(type)->name, e);
            }

            /* two-token kernel: one decode, two x vectors, both checked */
            void (*mv2)(float *, float *, const void *, const float *,
                        const float *, int, int) = NULL;
            switch (type) {
            case MH_T_F16:  mv2 = b->matvec_f16_2; break;
            case MH_T_BF16: mv2 = b->matvec_bf16_2; break;
            case MH_T_Q4_0: mv2 = b->matvec_q4_0_2; break;
            case MH_T_Q5_0: mv2 = b->matvec_q5_0_2; break;
            case MH_T_Q8_0: mv2 = b->matvec_q8_0_2; break;
            case MH_T_Q2_K: mv2 = b->matvec_q2_k_2; break;
            case MH_T_Q3_K: mv2 = b->matvec_q3_k_2; break;
            case MH_T_Q4_K: mv2 = b->matvec_q4_k_2; break;
            case MH_T_Q5_K: mv2 = b->matvec_q5_k_2; break;
            case MH_T_Q6_K: mv2 = b->matvec_q6_k_2; break;
            }
            if (mv2) {
                /* the single-token kernel is already checked against the double
                 * reference above, so a pair result must match it for both
                 * vectors. An absolute floor keeps a near-zero dot (where the
                 * relative error of any float sum blows up) from failing. */
                float *y2 = mh_alloc(sizeof(float) * no);
                float *r1 = mh_alloc(sizeof(float) * no);
                float *r2 = mh_alloc(sizeof(float) * no);
                mv(r1, blk, x, no, ni);
                mv(r2, blk, x2, no, ni);
                mv2(y1, y2, blk, x, x2, no, ni);
                double e2 = 0.0;
                for (int r = 0; r < no; r++) {
                    e2 = MH_MAX(e2, fabs((double)y1[r] - r1[r]) / MH_MAX(1.0, fabs((double)r1[r])));
                    e2 = MH_MAX(e2, fabs((double)y2[r] - r2[r]) / MH_MAX(1.0, fabs((double)r2[r])));
                }
                if (e2 > worst) worst = e2;
                if (e2 > 2e-5) {
                    failures++;
                    if (verbose) MH_ERR("%s matvec2 %s rel err %.3g", b->name, mh_type(type)->name, e2);
                }
                /* and against the double reference itself, which is the rule:
                 * no fast path is validated only against another fast path */
                float *y0b = mh_alloc(sizeof(float) * no);
                for (int r = 0; r < no; r++) {
                    mh_ref_dequant(dec_ref, blk + rb * r, ni, type);
                    y0b[r] = (float)mh_ref_dot(dec_ref, x2, ni);
                }
                double e2d = 0.0;
                for (int r = 0; r < no; r++) {
                    e2d = MH_MAX(e2d, rel_err(y1[r], y0[r]));
                    e2d = MH_MAX(e2d, rel_err(y2[r], y0b[r]));
                }
                if (e2d > worst) worst = e2d;
                if (e2d > 2e-5) {
                    failures++;
                    if (verbose) MH_ERR("%s matvec2 %s vs double rel err %.3g", b->name, mh_type(type)->name, e2d);
                }
                mh_free(y0b);
                mh_free(y2); mh_free(r1); mh_free(r2);
            }

            /* four-token kernel: four vectors, each result checked against the
             * single-token kernel for that vector */
            if (type == MH_T_Q4_K && b->matvec_q4_k_4) {
                float *x3 = mh_alloc(sizeof(float) * ni);
                float *x4 = mh_alloc(sizeof(float) * ni);
                fill_random(x3, ni, &seed);
                fill_random(x4, ni, &seed);
                const float *xv[4] = { x, x2, x3, x4 };
                float *rq[4], *yq[4];
                for (int k = 0; k < 4; k++) {
                    rq[k] = mh_alloc(sizeof(float) * no);
                    yq[k] = mh_alloc(sizeof(float) * no);
                    mv(rq[k], blk, xv[k], no, ni);
                }
                b->matvec_q4_k_4(yq[0], yq[1], yq[2], yq[3], blk, x, x2, x3, x4, no, ni);
                double e4 = 0.0;
                for (int k = 0; k < 4; k++)
                    for (int r = 0; r < no; r++)
                        e4 = MH_MAX(e4, fabs((double)yq[k][r] - rq[k][r]) /
                                        MH_MAX(1.0, fabs((double)rq[k][r])));
                if (e4 > worst) worst = e4;
                if (e4 > 2e-5) {
                    failures++;
                    if (verbose) MH_ERR("%s matvec4 %s rel err %.3g", b->name, mh_type(type)->name, e4);
                }
                double e4d = 0.0;
                for (int k = 0; k < 4; k++)
                    for (int r = 0; r < no; r++) {
                        mh_ref_dequant(dec_ref, blk + rb * r, ni, type);
                        e4d = MH_MAX(e4d, rel_err(yq[k][r], (float)mh_ref_dot(dec_ref, xv[k], ni)));
                    }
                if (e4d > worst) worst = e4d;
                if (e4d > 2e-5) {
                    failures++;
                    if (verbose) MH_ERR("%s matvec4 %s vs double rel err %.3g", b->name, mh_type(type)->name, e4d);
                }
                for (int k = 0; k < 4; k++) { mh_free(yq[k]); mh_free(rq[k]); }
                mh_free(x3); mh_free(x4);
            }

            /* batched prompt kernel: eight tokens on one weight block, every
             * result against the double reference */
            if (type == MH_T_Q4_K || type == MH_T_Q6_K) {
                enum { NT = 8 };
                float *xt[NT], *yt[NT];
                const float *xv[NT];
                for (int k = 0; k < NT; k++) {
                    xt[k] = mh_alloc(sizeof(float) * ni);
                    yt[k] = mh_alloc(sizeof(float) * no);
                    fill_random(xt[k], ni, &seed);
                    xv[k] = xt[k];
                }
                /* one prompt tile at a time. The per-type tile must match the
                 * block format: a Q6_K block fed to a Q4_K tile decodes as
                 * Q4_K, which is how that mix-up was first caught. */
                struct {
                    void (*fn)(float *const *, const void *, const float *const *, int, int, int);
                    const char *name;
                } tiles[2] = {
                    { type == MH_T_Q6_K ? b->matvec_q6_k_batch : b->matvec_q4_k_batch,
                      "8-token" },
                    { type == MH_T_Q6_K ? b->matvec_q6_k_batch3 : b->matvec_q4_k_batch3,
                      "three-row" },
                };
                for (int ti = 0; ti < 2; ti++) {
                void (*bfn)(float *const *, const void *, const float *const *, int, int, int) =
                    tiles[ti].fn;
                if (!bfn) continue;
                bfn(yt, blk, xv, NT, no, ni);
                double eb = 0.0;
                for (int k = 0; k < NT; k++)
                    for (int r = 0; r < no; r++) {
                        mh_ref_dequant(dec_ref, blk + rb * r, ni, type);
                        eb = MH_MAX(eb, rel_err(yt[k][r], (float)mh_ref_dot(dec_ref, xt[k], ni)));
                    }
                if (eb > worst) worst = eb;
                if (eb > 2e-5) {
                    failures++;
                    if (verbose) {
                        MH_ERR("%s matvec %s tile %s vs double rel err %.3g",
                               b->name, tiles[ti].name, mh_type(type)->name, eb);
                    }
                }
                /* an odd row share, which is what the pool hands a worker
                 * whenever a chunk splits unevenly: the last row pair then has
                 * one real row, and its second result must not be stored */
                {
                    const int odd = no > 1 ? no - 1 : no;
                    bfn(yt, blk, xv, NT, odd, ni);
                    double eo = 0.0;
                    for (int k = 0; k < NT; k++)
                        for (int r = 0; r < odd; r++) {
                            mh_ref_dequant(dec_ref, blk + rb * r, ni, type);
                            eo = MH_MAX(eo, rel_err(yt[k][r], (float)mh_ref_dot(dec_ref, xt[k], ni)));
                        }
                    if (eo > worst) worst = eo;
                    if (eo > 2e-5) {
                        failures++;
                        if (verbose) MH_ERR("%s matvec %s tile, %d rows %s vs double rel err %.3g",
                                            b->name, tiles[ti].name, odd, mh_type(type)->name,
                                            eo);
                    }
                }
                }   /* ti: 8-token, three-row */
                for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
            }
        }
        mh_free(W); mh_free(y0); mh_free(y1); mh_free(x2);
        mh_free(dec_ref); mh_free(dec_got);
    }

    mh_free(a); mh_free(x); mh_free(want); mh_free(got); mh_free(wbuf); mh_free(blk);

    if (msg) snprintf(msg, msgcap, "%s: %s, worst rel err %.2e",
                      b->name, failures ? "FAIL" : "pass", worst);
    return failures;
}

/* --- int8 activation kernel -------------------------------------------------
 *
 * Opt-in, and it does not meet the 2e-5 rule by design: the activations are
 * rounded to 8 bits, so the product carries about 1/254 of relative noise per
 * value. The two limits below are the contract for this kernel. The float
 * kernel stays the default and keeps the 2e-5 rule.
 *
 * The check uses a real Q4_K matrix with random blocks, and compares every row
 * with the double reference: dequantize the row in double, then dot it with
 * the same x in double. No fast path is used as its own truth. */
/* A per-row relative error has no fixed ceiling: a row whose true dot is near
 * zero divides by a small number. So the limit applies to the rms error of the
 * whole output vector, and the max is taken only over rows that are at least
 * a tenth of the largest one. Both were measured before they were written:
 * rms 4.0e-3, max 3e-2 on random Q4_K data. */
#define MH_I8_RMS_LIMIT 8e-3
#define MH_I8_MAX_LIMIT 6e-2
/* The prompt tile is one int8 level with a step per 4 values, which is the lane
 * width of vpdpbusd, so the step is the finest the kernel can use for free. It
 * shares the 6e-2 ceiling with the per-call kernel only because it was measured
 * to meet it: 3.72e-02 at 5632 and 3.51e-02 at 13824 wide, rms 2.9e-03 and
 * 2.5e-03. With one step per 16 values the same check read 5.03e-02 and
 * 6.12e-02, over the ceiling at 13824. The max is a tail: one row of 2048 near
 * the 0.1 floor cancels, so it moves with the sample while the rms falls. */
#define MH_I8_FLOOR MH_I8_LOGIT_FLOOR

/* The activation quantization, repeated in double. This is the kernel's own
 * math, so comparing the two says whether an error is a kernel bug or the
 * rounding that the format does by design. */
static void quant_ref(int8_t *xq, float *dx, const float *x, int n)
{
    for (int b = 0; b < n / 32; b++) {
        const float *xp = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = fabsf(xp[i]);
            if (v > amax) amax = v;
        }
        if (!(amax > 0.0f)) {
            dx[b] = 0.0f;
            for (int i = 0; i < 32; i++) xq[b * 32 + i] = 0;
            continue;
        }
        float inv = 127.0f / amax;
        dx[b] = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xp[i] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            xq[b * 32 + i] = (int8_t)v;
        }
    }
}

/* the 6-bit scale and min of one 32-value group, from the format definition */
static void ref_q4_k_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *m)
{
    if (j < 4) {
        *sc = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static double i8_math_dot(const mh_block_q4_k *row, int nb, const int8_t *xq,
                          const float *dx, const float *xs, int n_in)
{
    double acc = 0.0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = row[b].qs;
        double d = (double)mh_f16_to_f32(row[b].d);
        double dm = (double)mh_f16_to_f32(row[b].dmin);
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            ref_q4_k_scale_min(j * 2 + 0, row[b].scales, &sc0, &m0);
            ref_q4_k_scale_min(j * 2 + 1, row[b].scales, &sc1, &m1);
            const uint8_t *qp = qs + (size_t)j * 32;
            const int8_t *xa = xq + (size_t)b * MH_QK_K + (size_t)j * 64;
            long s0 = 0, s1 = 0;
            for (int l = 0; l < 32; l++) {
                s0 += (long)(qp[l] & 0x0F) * (long)xa[l];
                s1 += (long)(qp[l] >> 4) * (long)xa[l + 32];
            }
            acc += d * (double)sc0 * (double)dx[b * 8 + j * 2 + 0] * (double)s0;
            acc -= dm * (double)m0 * (double)xs[b * 8 + j * 2 + 0];
            acc += d * (double)sc1 * (double)dx[b * 8 + j * 2 + 1] * (double)s1;
            acc -= dm * (double)m1 * (double)xs[b * 8 + j * 2 + 1];
        }
    }
    (void)n_in;
    return acc;
}

/* one input width: the int8 kernel against the double reference only */
static int i8_width(const mh_backend *b, int n_in, int n_out, double *max_rel, double *rms)
{
    size_t rb = mh_type_row_bytes(MH_T_Q4_K, n_in);
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *x = mh_alloc(sizeof(float) * (size_t)n_in);
    float *dec = mh_alloc(sizeof(float) * (size_t)n_in);
    double *ref = mh_alloc(sizeof(double) * (size_t)n_out);
    float *got = mh_alloc(sizeof(float) * (size_t)n_out);
    if (!W || !x || !dec || !ref || !got) {
        mh_free(W); mh_free(x); mh_free(dec); mh_free(ref); mh_free(got);
        return -1;
    }
    uint32_t seed = 99117u;
    for (int r = 0; r < n_out; r++)
        make_blocks(W + rb * (size_t)r, n_in, MH_T_Q4_K, (uint32_t)(13000 + r));
    fill_random(x, n_in, &seed);
    for (int r = 0; r < n_out; r++) {
        mh_ref_dequant(dec, W + rb * (size_t)r, n_in, MH_T_Q4_K);
        ref[r] = mh_ref_dot(dec, x, n_in);
    }
    b->matvec_q4_k_i8(got, W, x, n_out, n_in);
    double refmax = 0.0, se = 0.0, ss = 0.0, worst = 0.0;
    for (int r = 0; r < n_out; r++) refmax = MH_MAX(refmax, fabs(ref[r]));
    for (int r = 0; r < n_out; r++) {
        double e = fabs((double)got[r] - ref[r]);
        se += e * e;
        ss += ref[r] * ref[r];
        if (fabs(ref[r]) >= MH_I8_FLOOR * refmax) worst = MH_MAX(worst, e / fabs(ref[r]));
    }
    *max_rel = worst;
    *rms = ss > 0.0 ? sqrt(se / ss) : 0.0;
    mh_free(W); mh_free(x); mh_free(dec); mh_free(ref); mh_free(got);
    return 0;
}

/* The prompt tile at one input width, against the double reference only. The
 * tile rounds the activations its own way (one level per 4 values, the lane
 * width), and is judged against the same 6e-2 ceiling. Token 0 is the x the
 * per-call kernel runs, so the tile against that output shows what the second
 * level would add. */
static int i8_tile_width(const mh_backend *b, int n_in, int n_out,
                         double *max_rel, double *rms, double *vs_two)
{
    if (!b || n_in <= 0 || n_out <= 0) return -1;
    enum { NT = 8 };
    const size_t rb = mh_type_row_bytes(MH_T_Q4_K, n_in);
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *dec = mh_alloc(sizeof(float) * (size_t)n_in);
    float *x = mh_alloc(sizeof(float) * (size_t)n_in);
    float *got = mh_alloc(sizeof(float) * (size_t)n_out);
    double *ref = mh_alloc(sizeof(double) * (size_t)n_out);
    float *xt[NT] = { 0 }, *yt[NT] = { 0 };
    const float *xv[NT];
    int ok = W && dec && x && got && ref;
    for (int k = 0; k < NT && ok; k++) {
        xt[k] = mh_alloc(sizeof(float) * (size_t)n_in);
        yt[k] = mh_alloc(sizeof(float) * (size_t)n_out);
        if (!xt[k] || !yt[k]) ok = 0;
    }
    if (!ok) {
        for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
        mh_free(W); mh_free(dec); mh_free(x); mh_free(got); mh_free(ref);
        return -1;
    }
    uint32_t seed = 424242u;
    for (int r = 0; r < n_out; r++)
        make_blocks(W + rb * (size_t)r, n_in, MH_T_Q4_K, (uint32_t)(7000 + r));
    fill_random(x, n_in, &seed);
    for (int k = 0; k < NT; k++) {
        if (k == 0) memcpy(xt[k], x, sizeof(float) * (size_t)n_in);
        else fill_random(xt[k], n_in, &seed);
        xv[k] = xt[k];
    }
    b->matvec_q4_k_i8(got, W, x, n_out, n_in);
    b->matvec_q4_k_i8_batch(yt, W, xv, NT, n_out, n_in);

    double se = 0.0, ss = 0.0, worst = 0.0, same = 0.0;
    for (int k = 0; k < NT; k++) {
        for (int r = 0; r < n_out; r++) {
            mh_ref_dequant(dec, W + rb * (size_t)r, n_in, MH_T_Q4_K);
            ref[r] = mh_ref_dot(dec, xt[k], n_in);
        }
        double rmax = 0.0;
        for (int r = 0; r < n_out; r++) rmax = MH_MAX(rmax, fabs(ref[r]));
        for (int r = 0; r < n_out; r++) {
            if (fabs(ref[r]) < MH_I8_FLOOR * rmax) continue;
            const double e = fabs((double)yt[k][r] - ref[r]);
            se += e * e;
            ss += ref[r] * ref[r];
            worst = MH_MAX(worst, e / fabs(ref[r]));
            if (k == 0)
                same = MH_MAX(same,
                    fabs((double)yt[0][r] - got[r]) / fabs(ref[r]));
        }
    }
    *max_rel = worst;
    *rms = ss > 0.0 ? sqrt(se / ss) : 0.0;
    *vs_two = same;
    for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
    mh_free(W); mh_free(dec); mh_free(x); mh_free(got); mh_free(ref);
    return 0;
}

/* --- Q4_0 prompt tile ----------------------------------------------------- */

/* The Q4_0 tile at one width, against the double reference only. It keeps one
 * int8 level with a step per 4 values, and folds the rounding residue of each
 * block into the -8 centre sum. It is judged by the same 6e-2 max and 8e-3 rms
 * limits as the Q4_K tile. A ref dequant per row is reused over the tokens. */
static int q4_0_i8_tile_width(const mh_backend *b, int n_in, int n_out,
                              double *max_rel, double *rms)
{
    if (!b || !b->matvec_q4_0_i8_batch_pre || !b->q4_0_i8_prep) return -1;
    enum { NT = 8 };
    const size_t rb = mh_type_row_bytes(MH_T_Q4_0, n_in);
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *dec = mh_alloc(sizeof(float) * (size_t)n_in);
    double *ref = mh_alloc(sizeof(double) * (size_t)n_out);
    float *xt[NT] = { 0 }, *yt[NT] = { 0 };
    const float *xv[NT];
    int ok = W && dec && ref;
    for (int k = 0; k < NT && ok; k++) {
        xt[k] = mh_alloc(sizeof(float) * (size_t)n_in);
        yt[k] = mh_alloc(sizeof(float) * (size_t)n_out);
        if (!xt[k] || !yt[k]) ok = 0;
    }
    if (!ok) {
        for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
        mh_free(W); mh_free(dec); mh_free(ref);
        return -1;
    }
    uint32_t seed = 5150u;
    for (int r = 0; r < n_out; r++)
        make_blocks(W + rb * (size_t)r, n_in, MH_T_Q4_0, (uint32_t)(6000 + r));
    for (int k = 0; k < NT; k++) {
        fill_random(xt[k], n_in, &seed);
        xv[k] = xt[k];
    }
    void *prep = b->q4_0_i8_prep(xv, NT, n_in);
    if (!prep) {
        for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
        mh_free(W); mh_free(dec); mh_free(ref);
        return -1;
    }
    b->matvec_q4_0_i8_batch_pre(yt, W, prep, NT, n_out, n_in);
    if (b->i8_batch_prep_free) b->i8_batch_prep_free(prep);

    double se = 0.0, ss = 0.0, worst = 0.0;
    for (int k = 0; k < NT; k++) {
        for (int r = 0; r < n_out; r++) {
            mh_ref_dequant(dec, W + rb * (size_t)r, n_in, MH_T_Q4_0);
            ref[r] = mh_ref_dot(dec, xt[k], n_in);
        }
        double rmax = 0.0;
        for (int r = 0; r < n_out; r++) rmax = MH_MAX(rmax, fabs(ref[r]));
        for (int r = 0; r < n_out; r++) {
            if (fabs(ref[r]) < MH_I8_FLOOR * rmax) continue;
            const double e = fabs((double)yt[k][r] - ref[r]);
            se += e * e;
            ss += ref[r] * ref[r];
            worst = MH_MAX(worst, e / fabs(ref[r]));
        }
    }
    *max_rel = worst;
    *rms = ss > 0.0 ? sqrt(se / ss) : 0.0;
    for (int k = 0; k < NT; k++) { mh_free(xt[k]); mh_free(yt[k]); }
    mh_free(W); mh_free(dec); mh_free(ref);
    return 0;
}

int mh_ref_check_q4_0_i8(const mh_backend *b, int speed, char *msg, size_t msgcap)
{
    if (!b || !b->matvec_q4_0_i8_batch_pre || !b->q4_0_i8_prep) {
        if (msg) snprintf(msg, msgcap, "no Q4_0 int8 tile in backend %s",
                          b ? b->name : "?");
        return 1;
    }
    const char *ew = getenv("MH_I8_CHECK_W"), *er = getenv("MH_I8_CHECK_R");
    int n_in = ew ? atoi(ew) : 6144;   /* gemma's feed-forward plane */
    int n_out = er ? atoi(er) : 256;
    if (n_in < 512 || n_in % 256) n_in = 6144;
    if (n_out < 8) n_out = 256;
    double md = 0.0, mr = 0.0;
    if (q4_0_i8_tile_width(b, n_in, n_out, &md, &mr) != 0) {
        printf("  Q4_0 %dx%d: no memory for the check\n", n_in, n_out);
        return 1;
    }
    const int bad = md > MH_I8_MAX_LIMIT || mr > MH_I8_RMS_LIMIT;
    printf("  Q4_0 %dx%d, 8 tokens, one step per 4 values, block sum kept\n",
           n_in, n_out);
    printf("    prompt tile %d wide vs the double reference: max %.2e, rms %.2e "
           "(limits %.0e / %.0e)%s\n",
           n_in, md, mr, (double)MH_I8_MAX_LIMIT, (double)MH_I8_RMS_LIMIT,
           bad ? " FAIL" : "");

    if (speed) {
        /* one weight read for eight tokens against four float pair calls */
        const int ni = 6144, no = 2048;
        const size_t rb2 = mh_type_row_bytes(MH_T_Q4_0, ni);
        unsigned char *W2 = mh_alloc(rb2 * (size_t)no);
        float *xx[8] = { 0 }, *yy[8] = { 0 };
        int ok = W2 != NULL;
        for (int k = 0; k < 8 && ok; k++) {
            xx[k] = mh_alloc(sizeof(float) * (size_t)ni);
            yy[k] = mh_alloc(sizeof(float) * (size_t)no);
            if (!xx[k] || !yy[k]) ok = 0;
        }
        if (!ok) {
            printf("    speed: no memory for the check\n");
        } else {
            uint32_t seed = 7171u;
            for (int r = 0; r < no; r++)
                make_blocks(W2 + rb2 * (size_t)r, ni, MH_T_Q4_0, (uint32_t)(8000 + r));
            for (int k = 0; k < 8; k++) fill_random(xx[k], ni, &seed);
            const float *xv[8];
            for (int k = 0; k < 8; k++) xv[k] = xx[k];
            void *pr = b->q4_0_i8_prep(xv, 8, ni);
            double gf = 0.0, gi = 0.0;
            if (pr && b->matvec_q4_0_2) {
                for (int rpt = 0; rpt < 3; rpt++) {
                    double t0 = mh_now();
                    for (int it = 0; it < 3; it++)
                        for (int k = 0; k < 8; k += 2)
                            b->matvec_q4_0_2(yy[k], yy[k + 1], W2, xx[k], xx[k + 1],
                                             no, ni);
                    double dt = mh_now() - t0;
                    double g = (double)rb2 * (size_t)no * 3.0 / dt / 1e9;
                    if (g > gf) gf = g;
                    t0 = mh_now();
                    for (int it = 0; it < 3; it++)
                        b->matvec_q4_0_i8_batch_pre(yy, W2, pr, 8, no, ni);
                    dt = mh_now() - t0;
                    g = (double)rb2 * (size_t)no * 3.0 / dt / 1e9;
                    if (g > gi) gi = g;
                }
                printf("    speed %dx%d, 8 tokens, best of 3 (GB/s of weight bytes, "
                       "one cpu): float pair %.2f, int8 tile %.2f -> %+.0f%%\n",
                       ni, no, gf, gi, gf > 0.0 ? 100.0 * (gi / gf - 1.0) : 0.0);
            }
            if (pr && b->i8_batch_prep_free) b->i8_batch_prep_free(pr);
        }
        for (int k = 0; k < 8; k++) { mh_free(xx[k]); mh_free(yy[k]); }
        mh_free(W2);
    }

    if (msg) snprintf(msg, msgcap, "int8 Q4_0: %s, max rel %.2e, rms %.2e",
                      bad ? "FAIL" : "pass", md, mr);
    return bad;
}

int mh_ref_check_q4_k_i8(const mh_backend *b, int speed, char *msg, size_t msgcap)
{
    if (!b || !b->matvec_q4_k_i8) {
        if (msg) snprintf(msg, msgcap, "no int8 kernel in backend %s",
                          b ? b->name : "?");
        return 1;
    }
    /* the width is a property of the model, and a narrow row behaves unlike a
     * wide one, so the check takes MH_I8_CHECK_W and MH_I8_CHECK_R */
    const char *ew = getenv("MH_I8_CHECK_W"), *er = getenv("MH_I8_CHECK_R");
    int n_in = ew ? atoi(ew) : 5632;
    int n_out = er ? atoi(er) : 256;
    if (n_in < 512 || n_in % 256) n_in = 5632;   /* the kernel needs whole blocks */
    if (n_out < 8) n_out = 256;
    const size_t rb = mh_type_row_bytes(MH_T_Q4_K, n_in);
    const size_t row_blocks = rb / sizeof(mh_block_q4_k);
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *x = mh_alloc(sizeof(float) * (size_t)n_in);
    float *dec = mh_alloc(sizeof(float) * (size_t)n_in);
    double *ref = mh_alloc(sizeof(double) * (size_t)n_out);
    float *got_f = mh_alloc(sizeof(float) * (size_t)n_out);
    float *got_i = mh_alloc(sizeof(float) * (size_t)n_out);
    if (!W || !x || !dec || !ref || !got_f || !got_i) {
        if (msg) snprintf(msg, msgcap, "out of memory");
        mh_free(W); mh_free(x); mh_free(dec); mh_free(ref);
        mh_free(got_f); mh_free(got_i);
        return 1;
    }

    uint32_t seed = 424242u;
    for (int r = 0; r < n_out; r++)
        make_blocks(W + rb * (size_t)r, n_in, MH_T_Q4_K, (uint32_t)(7000 + r));
    fill_random(x, n_in, &seed);

    /* the truth: double dequant, double dot, one row at a time */
    for (int r = 0; r < n_out; r++) {
        mh_ref_dequant(dec, W + rb * (size_t)r, n_in, MH_T_Q4_K);
        ref[r] = mh_ref_dot(dec, x, n_in);
    }
    b->matvec_q4_k(got_f, W, x, n_out, n_in);
    b->matvec_q4_k_i8(got_i, W, x, n_out, n_in);

    double refmax = 0.0;
    for (int r = 0; r < n_out; r++) refmax = MH_MAX(refmax, fabs(ref[r]));

    /* the same int8 math in double, to show where the error comes from */
    int8_t *xq = mh_alloc((size_t)n_in);
    float *dx = mh_alloc(sizeof(float) * (size_t)(n_in / 32));
    /* One exact sum per 32 values, sized by the width. A 13824-wide plane has
     * 432 of them and a fixed 256-float stack array was smashed there. */
    float *xs = mh_alloc(sizeof(float) * (size_t)(n_in / 32));
    double sim_max = 0.0;
    if (xq && dx && xs) {
        quant_ref(xq, dx, x, n_in);
        for (int b = 0; b < n_in / 32; b++) {
            double s = 0.0;
            for (int i = 0; i < 32; i++) s += (double)x[b * 32 + i];
            xs[b] = (float)s;
        }
        for (int r = 0; r < n_out; r++) {
            double sim = i8_math_dot((const mh_block_q4_k *)(W + rb * (size_t)r),
                                     (int)row_blocks, xq, dx, xs, n_in);
            double den = fabs(sim) > 1e-12 ? fabs(sim) : 1.0;
            sim_max = MH_MAX(sim_max, fabs((double)got_i[r] - sim) / den);
        }
    }

    double f_abs = 0.0, f_rel = 0.0, i_abs = 0.0, i_rel = 0.0;
    double i_se = 0.0, ref_ss = 0.0;
    for (int r = 0; r < n_out; r++) {
        double ef = fabs((double)got_f[r] - ref[r]);
        double ei = fabs((double)got_i[r] - ref[r]);
        f_abs = MH_MAX(f_abs, ef);
        i_abs = MH_MAX(i_abs, ei);
        i_se += ei * ei;
        ref_ss += ref[r] * ref[r];
        if (fabs(ref[r]) >= MH_I8_FLOOR * refmax) {
            f_rel = MH_MAX(f_rel, ef / fabs(ref[r]));
            i_rel = MH_MAX(i_rel, ei / fabs(ref[r]));
        }
    }
    double i_rms = ref_ss > 0.0 ? sqrt(i_se / ref_ss) : 0.0;

    /* The prepared path only moves the quantization of x out of the workers,
     * so it must produce the same numbers as the per-call kernel. */
    double prep_diff = 0.0;
    int prep_bad = 0;
    if (b->i8_prep && b->i8_prep_free && b->matvec_q4_k_i8_pre) {
        void *prep = b->i8_prep(x, n_in);
        float *got_p = mh_alloc(sizeof(float) * (size_t)n_out);
        if (!prep || !got_p) prep_bad = 1;
        else {
            b->matvec_q4_k_i8_pre(got_p, W, prep, n_out, n_in);
            for (int r = 0; r < n_out; r++) {
                double den = fabs((double)got_i[r]) > 1e-12 ? fabs((double)got_i[r]) : 1.0;
                prep_diff = MH_MAX(prep_diff, fabs((double)got_p[r] - got_i[r]) / den);
            }
        }
        if (prep) b->i8_prep_free(prep);
        mh_free(got_p);
        if (prep_diff > 1e-6) prep_bad = 1;
    }
    printf("  Q4_K %dx%d, %zu blocks per row, %d rows vs the double reference\n",
           n_in, n_out, row_blocks, n_out);
    /* The prompt tile: eight tokens against one weight row. It rounds the
     * activations its own way (one level per 4 values, the lane width), and it
     * is checked at two widths: the decode width, and 13824, the 14B
     * feed-forward plane, where the 16-value step was over the 6e-2 ceiling.
     * The forward slice test uses four tokens, under the eight the tile needs,
     * so this path had no check at all. */
    int tile_bad = 0;
    const int has_tile = b->matvec_q4_k_i8_batch != NULL;
    if (has_tile) {
        enum { NW = 2 };
        int widths[NW] = { n_in, 13824 };
        if (widths[1] == widths[0]) widths[1] = 0;   /* already covered */
        for (int w = 0; w < NW; w++) {
            if (!widths[w]) continue;
            double md = 0.0, mr = 0.0, ms = 0.0;
            if (i8_tile_width(b, widths[w], n_out, &md, &mr, &ms) != 0) {
                printf("    prompt tile %d wide: no memory for the check\n",
                       widths[w]);
                tile_bad = 1;
                continue;
            }
            const int bad = md > MH_I8_MAX_LIMIT || mr > MH_I8_RMS_LIMIT;
            printf("    prompt tile %d wide, 8 tokens vs the double reference: "
                   "max %.2e, rms %.2e (limit %.1e), the second level would add "
                   "%.2e%s\n",
                   widths[w], md, mr, (double)MH_I8_MAX_LIMIT, ms,
                   bad ? " FAIL" : "");
            if (bad) tile_bad = 1;
        }
    }

    mh_free(xq); mh_free(dx); mh_free(xs);
    int failures = (i_rms > MH_I8_RMS_LIMIT || i_rel > MH_I8_MAX_LIMIT || !i_rms ||
                    prep_bad || tile_bad) ? 1 : 0;

    /* The scalar backend keeps its int8 kernel behind --int8-act and runs the
     * one-level form there, so the form it really runs is not always the one
     * the process-wide switch names. */
    int form = mh_i8_form();
    if (form == 2 && b->i8_ok && b->i8_ok() == 1) form = 0;
    printf("    backend %s, form %d (%s)\n", b->name, form,
           form == 2 ? "two levels" : form == 1 ? "16 values, one level"
                                                : "32 values, one level");
    printf("    float kernel: max rel %.2e, max abs %.2e\n", f_rel, f_abs);
    printf("    int8 kernel : max rel %.2e, rms %.2e, max abs %.2e\n", i_rel, i_rms, i_abs);
    /* The reference below carries the one-level, 32-value form of the int8
     * math, so it can only judge a kernel of that shape. With one step per 16
     * values or the second level the two are different by design. */
    const int plain = form == 0;
    if (plain)
        printf("    int8 kernel vs the same int8 math in double: %.2e (a bug would show here)\n",
               sim_max);
    else
        printf("    int8 kernel vs the same int8 math in double: not compared (the "
               "reference carries the one-level, 32-value form)\n");
    if (b->matvec_q4_k_i8_pre)
        printf("    prepared activations vs per-call: %.2e%s\n", prep_diff,
               prep_bad ? " FAIL" : " (the pool shares one copy)");
    /* A width past 8192: the 14B feed-forward planes are 13824 wide, and a
     * scratch buffer sized by the width overflowed there. */
    {
        double w_rel = 0.0, w_rms = 0.0;
        if (i8_width(b, 13824, 32, &w_rel, &w_rms) != 0) {
            printf("    width 13824: no memory for the check\n");
            failures = 1;
        } else {
            printf("    width 13824, 54 blocks per row: max rel %.2e, rms %.2e\n", w_rel, w_rms);
            if (w_rel > MH_I8_MAX_LIMIT || w_rms > MH_I8_RMS_LIMIT) failures = 1;
        }
    }
    /* Q4_0 has its own prompt tile, and gemma's file is Q4_0. */
    if (b->matvec_q4_0_i8_batch_pre) {
        printf("\n");
        failures += mh_ref_check_q4_0_i8(b, speed, NULL, 0);
    }
    printf("    limits      : max rel %.1e, rms %.1e -> %s\n",
           MH_I8_MAX_LIMIT, MH_I8_RMS_LIMIT, failures ? "FAIL" : "pass");

    if (speed) {
        /* a matrix bigger than L3, the shape the feed-forward planes use */
        const int no = 2048, ni = 5632;
        const size_t rb2 = mh_type_row_bytes(MH_T_Q4_K, ni);
        unsigned char *W2 = (rb2 * (size_t)no == rb * (size_t)n_out) ? W : mh_alloc(rb2 * (size_t)no);
        float *xx = mh_alloc(sizeof(float) * (size_t)ni);
        float *yy = mh_alloc(sizeof(float) * (size_t)no);
        if (!xx || !yy || !W2) {
            mh_free(xx); mh_free(yy);
            if (msg) snprintf(msg, msgcap, "int8: %s, no memory for the speed test",
                              failures ? "FAIL" : "pass");
            mh_free(W); mh_free(x); mh_free(dec); mh_free(ref);
            mh_free(got_f); mh_free(got_i);
            return failures;
        }
        if (W2 != W) {
            for (int r = 0; r < no; r++)
                make_blocks(W2 + rb2 * (size_t)r, ni, MH_T_Q4_K, (uint32_t)(9000 + r));
        }
        fill_random(xx, ni, &seed);
        double gf = 0.0, gi = 0.0;
        for (int rpt = 0; rpt < 5; rpt++) {
            double t0 = mh_now();
            for (int it = 0; it < 3; it++) b->matvec_q4_k(yy, W2, xx, no, ni);
            double dt = mh_now() - t0;
            double g = (double)rb2 * (size_t)no * 3.0 / dt / 1e9;
            if (g > gf) gf = g;
            t0 = mh_now();
            for (int it = 0; it < 3; it++) b->matvec_q4_k_i8(yy, W2, xx, no, ni);
            dt = mh_now() - t0;
            g = (double)rb2 * (size_t)no * 3.0 / dt / 1e9;
            if (g > gi) gi = g;
        }
        printf("    speed %dx%d, best of 5 (GB/s of weight bytes, one cpu):\n", ni, no);
        printf("      float %.2f, int8 %.2f -> %.0f%%\n", gf, gi,
               gf > 0.0 ? 100.0 * (gi / gf - 1.0) : 0.0);
        /* what one prepared copy costs, against one call of this shape: the
         * per-call kernel paid it in every worker, the prepared one pays it
         * once per matvec */
        if (b->i8_prep && b->matvec_q4_k_i8_pre) {
            void *pr = b->i8_prep(xx, ni);
            const int reps = 200;
            double t0 = mh_now();
            for (int it = 0; it < reps; it++) b->i8_prep(xx, ni);
            double per_prep = (mh_now() - t0) / reps * 1e6;
            t0 = mh_now();
            b->matvec_q4_k_i8_pre(yy, W2, pr, no, ni);
            double per_call = (mh_now() - t0) * 1e6;
            printf("      prepared copy %.1f us, one int8 call of this shape %.0f us"
                   " (%.1f%%)\n", per_prep, per_call,
                   per_call > 0.0 ? 100.0 * per_prep / per_call : 0.0);
            if (b->i8_prep_free) b->i8_prep_free(pr);
        }
        if (W2 != W) mh_free(W2);
        mh_free(xx); mh_free(yy);
    }

    if (msg) snprintf(msg, msgcap, "int8 Q4_K: %s, max rel %.2e, rms %.2e",
                      failures ? "FAIL" : "pass", i_rel, i_rms);
    mh_free(W); mh_free(x); mh_free(dec); mh_free(ref);
    mh_free(got_f); mh_free(got_i);
    return failures;
}
