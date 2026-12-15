/* scalar backend - plain C, no vector types, no ISA extensions assumed. */
#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"

static float s_dot(const float *a, const float *b, int n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

MH_DEFINE_MATVEC_F32(s, s_dot)

/* --- int8 activations for Q4_K, in plain C --------------------------------
 *
 * The vector backends get their speed from one dot instruction per 32 weights.
 * This version keeps the same math without any instruction set, so a cpu with
 * no SIMD path still benefits and the other backends have a reference to
 * compare against.
 *
 * A Q4_K value is d*sc*q - dmin*m with q in 0..15. The activations are rounded
 * to int8 with one step per 32 values, so
 *
 *   dot = d*sc*step * sum(q*xq) - dmin*m * sum(x)
 *
 * and sum(x) stays the exact float sum, because it does not depend on the
 * rounding. The error comes from the rounding of x alone, about 1e-3 relative
 * on a real tensor (`--int8-check` measures it against the double reference).
 */

/* one step per 32 values: amax/127, round to nearest, clamp to the range */
static void s_quant(int8_t *xq, float *dx, const float *x, int n)
{
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = xp[i] < 0.0f ? -xp[i] : xp[i];
            if (a > amax) amax = a;
        }
        int8_t *q = xq + (size_t)b * 32;
        if (!(amax > 0.0f)) {
            dx[b] = 0.0f;
            for (int i = 0; i < 32; i++) q[i] = 0;
            continue;
        }
        const float inv = 127.0f / amax;
        dx[b] = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            float v = xp[i] * inv;
            int r = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
            if (r > 127) r = 127;
            if (r < -127) r = -127;
            q[i] = (int8_t)r;
        }
    }
}

/* 32 values, two levels: the second one holds the part the first rounded away.
 * The second step is fixed at step1/128, so the row loop builds its scale from
 * the first with one multiply, and q2 = round(x*128/step1) - 128*q1 needs no
 * second amax pass. e is below step1/256, so the pair is worth about 15 bits
 * where one level is worth 8 (BENCHMARK.md 7b). */
static void s_quant2(int8_t *q1, float *d1, int8_t *q2, float *d2, const float *x, int n)
{
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = xp[i] < 0.0f ? -xp[i] : xp[i];
            if (a > amax) amax = a;
        }
        int8_t *a = q1 + (size_t)b * 32;
        int8_t *c = q2 + (size_t)b * 32;
        if (!(amax > 0.0f)) {
            d1[b] = 0.0f; d2[b] = 0.0f;
            for (int i = 0; i < 32; i++) { a[i] = 0; c[i] = 0; }
            continue;
        }
        const float inv = 127.0f / amax;
        const float inv2 = inv * 128.0f;   /* x*128/step1 */
        d1[b] = amax / 127.0f;
        d2[b] = d1[b] * (1.0f / 128.0f);
        for (int i = 0; i < 32; i++) {
            const float v = xp[i] * inv;
            int q = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            a[i] = (int8_t)q;
            const float v2 = xp[i] * inv2;
            int r = (int)(v2 >= 0.0f ? v2 + 0.5f : v2 - 0.5f) - 128 * q;
            if (r > 127) r = 127;
            if (r < -127) r = -127;
            c[i] = (int8_t)r;
        }
    }
}

/* one 32-value group of one block: 32 codes times 32 int8 values. The nibble
 * is chosen once for the whole group, not once per value, or the branch costs
 * more than the multiply it guards. */
static inline int32_t s_dot32(const uint8_t *qp, int high, const int8_t *xa)
{
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    if (high) {
        for (int i = 0; i < 32; i += 4) {
            s0 += (qp[i + 0] >> 4) * (int)xa[i + 0];
            s1 += (qp[i + 1] >> 4) * (int)xa[i + 1];
            s2 += (qp[i + 2] >> 4) * (int)xa[i + 2];
            s3 += (qp[i + 3] >> 4) * (int)xa[i + 3];
        }
    } else {
        for (int i = 0; i < 32; i += 4) {
            s0 += (qp[i + 0] & 0x0F) * (int)xa[i + 0];
            s1 += (qp[i + 1] & 0x0F) * (int)xa[i + 1];
            s2 += (qp[i + 2] & 0x0F) * (int)xa[i + 2];
            s3 += (qp[i + 3] & 0x0F) * (int)xa[i + 3];
        }
    }
    return (s0 + s1) + (s2 + s3);
}

/* the row loop: n_in int8 values, one step per 32, and the exact sums of x.
 * xq2 carries the second level; NULL means one level. */
static void s_i8_rows(float *y, const void *W, const int8_t *xq, const float *dx,
                      const int8_t *xq2, const float *dx2, const float *xs,
                      int n_out, int n_in)
{
    (void)dx2;   /* step2 follows from step1 */
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        float acc = 0.0f;
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            const int8_t *xqb = xq + (size_t)b * MH_QK_K;
            const int8_t *xq2b = xq2 ? xq2 + (size_t)b * MH_QK_K : NULL;
            uint8_t sc8[8], mn8[8];
            mh_q4_k_scales8(row[b].scales, sc8, mn8);
            for (int g = 0; g < 8; g++) {
                const uint8_t sc = sc8[g], mn = mn8[g];
                const uint8_t *qp = row[b].qs + (size_t)(g >> 1) * 32;
                const int32_t sum = s_dot32(qp, g & 1, xqb + (size_t)g * 32);
                const float s1f = d * (float)sc * dx[(size_t)b * 8 + g];
                acc += s1f * (float)sum;
                if (xq2b) {
                    const int32_t sum2 = s_dot32(qp, g & 1, xq2b + (size_t)g * 32);
                    acc += (s1f * (1.0f / 128.0f)) * (float)sum2;   /* step2 = step1/128 */
                }
                mins += (dm * (float)mn) * xs[(size_t)b * 8 + g];
            }
        }
        y[r] = acc - mins;
    }
}

/* Two levels in plain C: no instruction beyond the C language, so every cpu
 * that runs this backend can run it. It loses here, though: twice the integer
 * work with no vector unit gives 0.85 GB/s against 1.66 for the float kernel,
 * and one level gives 1.70. So this backend answers 1, ws_matvec keeps the
 * float kernel unless --int8-act asks for the int8 one, and the form it runs
 * then is one level. MH_I8_LEVELS=2 asks for the two-level form, which is the
 * row BENCHMARK.md records at 0.85. */
static int s_two_levels(void)
{
    const char *l = getenv("MH_I8_LEVELS");
    return mh_i8_form() == 2 && l && atoi(l) == 2;
}

static int s_i8_levels(void) { return s_two_levels() ? 2 : 1; }

/* quantize one vector in the form this backend will run */
static void s_quant_form(int8_t *q, float *d, int8_t *q2, float *d2,
                         const float *x, int n)
{
    if (s_two_levels()) s_quant2(q, d, q2, d2, x, n);
    else s_quant(q, d, x, n);
}

/* scratch per thread, grown once: a malloc per matvec costs more than it saves */
static __thread int8_t *t_xq;
static __thread int8_t *t_xq2;
static __thread float *t_dx;
static __thread float *t_dx2;
static __thread float *t_xs;
static __thread size_t t_cap;

static int s_grow(int8_t **q, int8_t **q2, float **d, float **d2, float **s, size_t n)
{
    int8_t *nq = realloc(*q, n);
    int8_t *nq2 = realloc(*q2, n);
    float *nd = realloc(*d, (n / 32 + 1) * sizeof(float));
    float *nd2 = realloc(*d2, (n / 32 + 1) * sizeof(float));
    float *ns = realloc(*s, n * sizeof(float));
    if (!nq || !nq2 || !nd || !nd2 || !ns) {
        free(nq); free(nq2); free(nd); free(nd2); free(ns);
        free(*q); free(*q2); free(*d); free(*d2); free(*s);
        *q = NULL; *q2 = NULL; *d = NULL; *d2 = NULL; *s = NULL;
        return -1;
    }
    *q = nq; *q2 = nq2; *d = nd; *d2 = nd2; *s = ns;
    return 0;
}

static int s_scratch(size_t n)
{
    if (t_cap >= n) return 0;
    if (s_grow(&t_xq, &t_xq2, &t_dx, &t_dx2, &t_xs, n) != 0) {
        t_cap = 0;
        return -1;
    }
    t_cap = n;
    return 0;
}

static void s_mv_q4_k_i8(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || s_scratch((size_t)n_in) != 0) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    s_quant_form(t_xq, t_dx, t_xq2, t_dx2, x, n_in);
    mh_fused_xs(t_xs, x, n_in, 32);
    const int lv = s_two_levels();
    s_i8_rows(y, W, t_xq, t_dx, lv ? t_xq2 : NULL, lv ? t_dx2 : NULL,
              t_xs, n_out, n_in);
}

/* the activations prepared once for the whole matvec and shared read-only by
 * the pool, so eight workers do not quantize the same x eight times */
typedef struct {
    int     n_in;
    int     lv;
    int8_t *xq;
    int8_t *xq2;
    float  *dx;
    float  *dx2;
    float  *xs;
} s_prep;

static __thread s_prep t_prep;
static __thread size_t t_prep_cap;

static void *s_i8_prep(const float *x, int n_in)
{
    if (!x || n_in <= 0 || n_in % 32 != 0) return NULL;
    if (t_prep_cap < (size_t)n_in) {
        if (s_grow(&t_prep.xq, &t_prep.xq2, &t_prep.dx, &t_prep.dx2,
                   &t_prep.xs, (size_t)n_in) != 0) {
            t_prep_cap = 0;
            return NULL;
        }
        t_prep_cap = (size_t)n_in;
    }
    t_prep.n_in = n_in;
    t_prep.lv = s_two_levels();
    s_quant_form(t_prep.xq, t_prep.dx, t_prep.xq2, t_prep.dx2, x, n_in);
    mh_fused_xs(t_prep.xs, x, n_in, 32);
    return &t_prep;
}

static void s_i8_prep_free(void *prep) { (void)prep; }

static void s_mv_q4_k_i8_pre(float *y, const void *W, const void *prep, int n_out, int n_in)
{
    const s_prep *p = (const s_prep *)prep;
    if (!p || p->n_in != n_in || !mh_fused_ok(n_in, MH_QK_K)) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    s_i8_rows(y, W, p->xq, p->dx, p->lv ? p->xq2 : NULL, p->lv ? p->dx2 : NULL,
              p->xs, n_out, n_in);
}

/* the prompt tile: one weight block against eight tokens at a time, so the
 * block is read once per tile instead of once per token */
static void s_mv_q4_k_i8_batch(float *const *y, const void *W, const float *const *x,
                               int n_tok, int n_out, int n_in)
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
    if (!xq || !dx || !xs || !sfl || !mfl) {
        mh_free(xq); mh_free(dx); mh_free(xs); mh_free(sfl); mh_free(mfl);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++) {
        s_quant(xq + (size_t)t * n_in, dx + (size_t)t * full, x[t], n_in);
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 32);
    }

    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t sc8[8], mn8[8];
            mh_q4_k_scales8(row[b].scales, sc8, mn8);
            for (int g = 0; g < 8; g++) {
                sfl[b * 8 + g] = d * (float)sc8[g];
                mfl[b * 8 + g] = dm * (float)mn8[g];
            }
        }
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nt = n_tok - t0 < 8 ? n_tok - t0 : 8;
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs = row[b].qs;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *qp = qs + (size_t)(g >> 1) * 32;
                    const int high = g & 1;
                    const float sfl_g = sfl[b * 8 + g];
                    for (int k = 0; k < nt; k++) {
                        const int8_t *xa = xq + (size_t)(t0 + k) * n_in +
                                           (size_t)b * MH_QK_K + (size_t)g * 32;
                        acc[k] += sfl_g * dx[(size_t)(t0 + k) * ng + b * 8 + g] *
                                  (float)s_dot32(qp, high, xa);
                    }
                }
            }
            for (int k = 0; k < nt; k++) {
                const float *sx = xs + (size_t)(t0 + k) * ng;
                float mins = 0.0f;
                for (int i = 0; i < ng; i++) mins += mfl[i] * sx[i];
                y[t0 + k][r] = acc[k] - mins;
            }
        }
    }
    mh_free(xq); mh_free(dx); mh_free(xs); mh_free(sfl); mh_free(mfl);
}

const mh_backend mh_be_scalar = {
    .name = "scalar",
    .req = "base",
    .rmsnorm = mh_rmsnorm_plain,
    .softmax = mh_softmax_plain,
    .silu_mul = mh_silu_mul_plain,
    .rope = mh_rope_plain,
    .vec_scale_add = mh_vec_scale_add_plain,
    .dot_f32 = s_dot,
    .matvec_f32 = s_mv_f32,
    .matvec_f16 = mh_mv_f16_fused,
    .matvec_bf16 = mh_mv_bf16_fused,
    .matvec_q4_0 = mh_mv_q4_0_fused,
    .matvec_q5_0 = mh_mv_q5_0_fused,
    .matvec_q8_0 = mh_mv_q8_0_fused,
    .matvec_q2_k = mh_mv_q2_k_fused,
    .matvec_q3_k = mh_mv_q3_k_fused,
    .matvec_q4_k = mh_mv_q4_k_fused,
    .matvec_q5_k = mh_mv_q5_k_fused,
    /* In plain C the integer loop is 10% slower than the float one (1.3B, 8
     * tokens: 3.07 s against 2.83 s), because a scalar multiply-add costs the
     * same as the float form it replaces. The fields stay so the code shape is
     * the same as every other backend; the default on this backend is the
     * float kernel, and --int8-act runs the one-level form (BENCHMARK.md 4.4). */
    .matvec_q4_k_i8 = s_mv_q4_k_i8,
    .i8_ok = s_i8_levels,
    .i8_prep = s_i8_prep,
    .i8_prep_free = s_i8_prep_free,
    .matvec_q4_k_i8_pre = s_mv_q4_k_i8_pre,
    .matvec_q4_k_i8_batch = s_mv_q4_k_i8_batch,
    .matvec_q6_k = mh_mv_q6_k_fused,
    .matvec_q2_k_2 = mh_mv_q2_k_2,
    .matvec_q3_k_2 = mh_mv_q3_k_2,
    .matvec_q5_k_2 = mh_mv_q5_k_2,
    .dequant = mh_dec_any,
};
