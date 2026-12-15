/* fwd_layer.c - one layer: the attention block, then the feed forward block.
 * The order of the matvecs is the order of the weight reads, so keep it.
 * The attention is one of two shapes: plain k/v heads, or the latent form of
 * deepseek2 (fwd_mla.c). The feed forward is dense or routed (fwd_moe.c). */
#include "core/core.h"
#include "fwd_internal.h"
#include "model/ws_internal.h"

#include <math.h>

/* gelu, the tanh form, for gemma-style dense blocks */
static inline float gelu_tanh_dense(float xf)
{
    const double x = (double)xf;
    const double k = 0.7978845608028654;
    return (float)(0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x))));
}

/* the window of one layer, 0 for full attention. A file with a sliding window
 * and no per-layer pattern lets every layer use it. */
static int layer_window(const mh_gguf *g, int l)
{
    if (!g->swa_window) return 0;
    if (g->swa && g->n_swa > 0) return (l < g->n_swa && g->swa[l]) ? (int)g->swa_window : 0;
    return (int)g->swa_window;
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

/* --- 16-bit k/v rows -----------------------------------------------------
 * The rows are held as IEEE half. A half keeps 11 bits of mantissa, so a value
 * near one keeps about 5e-4 of itself; the k rows leave rope at unit size and
 * the v rows are normed on the qwen3 models, so the range is far inside half's
 * own. This cpu converts eight values per instruction (F16C); every other cpu
 * gets the same numbers from plain code, slower. */
static inline uint16_t f16_from_f32(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xffu;
    uint32_t m = x & 0x7fffffu;
    if (e == 0xff)                                   /* inf or nan */
        return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));
    int ex = (int)e - 127 + 15;
    if (ex >= 31) return (uint16_t)(sign | 0x7c00u); /* overflow */
    if (ex <= 0) {
        if (ex < -10) return (uint16_t)sign;         /* underflow */
        m |= 0x800000u;
        const int sh = 14 - ex;
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)ex << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;                /* round to nearest even */
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static inline float f32_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float f;
    if (e == 0) {
        if (!m) { uint32_t z = sign; memcpy(&f, &z, sizeof f); return f; }
        const float v = (float)m * 5.960464477539063e-8f;   /* 2^-24 */
        return (h & 0x8000u) ? -v : v;
    }
    const uint32_t x = (e == 31) ? (sign | 0x7f800000u | (m << 13))
                                 : (sign | ((e + 112u) << 23) | (m << 13));
    memcpy(&f, &x, sizeof f);
    return f;
}

#if defined(__x86_64__) || defined(__i386__)
#define MH_F16C __attribute__((target("avx2,fma,f16c")))
MH_F16C static void f16_pack_hw(const float *in, uint16_t *out, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *)(out + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(in + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) out[i] = f16_from_f32(in[i]);
}
MH_F16C static void f16_unpack_hw(const uint16_t *in, float *out, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(in + i))));
    for (; i < n; i++) out[i] = f32_from_f16(in[i]);
}
#endif

/* the conversion is chosen once: this object is linked on every cpu */
static int f16_hw(void)
{
    static int known = -1;
    if (known < 0) {
#if defined(__x86_64__) || defined(__i386__)
        known = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) ? 1 : 0;
#else
        known = 0;
#endif
    }
    return known;
}

static void kv_pack(const float *row, uint16_t *dst, int n)
{
#if defined(__x86_64__) || defined(__i386__)
    if (f16_hw()) { f16_pack_hw(row, dst, n); return; }
#endif
    for (int i = 0; i < n; i++) dst[i] = f16_from_f32(row[i]);
}

static void kv_unpack(const uint16_t *src, float *dst, int n)
{
#if defined(__x86_64__) || defined(__i386__)
    if (f16_hw()) { f16_unpack_hw(src, dst, n); return; }
#endif
    for (int i = 0; i < n; i++) dst[i] = f32_from_f16(src[i]);
}

int fwd_mla_layer(mh_ctx *c, int layer, int pos, fwd_slice *s);  /* fwd_mla.c */
int fwd_gemma_layer(mh_ctx *c, int layer, int pos, fwd_slice *s); /* fwd_gemma.c */
int fwd_ffn_moe(mh_ctx *c, int layer, fwd_slice *s);             /* fwd_moe.c */

/* --- attention of a prompt slice -----------------------------------------
 * The serial form walks one query token at a time and reads every k and v row
 * for it, so a prompt of n tokens reads n² rows and runs on one thread: on the
 * 1.3B a 986 token prompt spent 21 s of its 35 s there, against 14 s of matvec
 * (BENCHMARK.md §9n). The blocked form takes eight query tokens at a time and
 * reads each k and v row once for the eight, then the pool gives one block to
 * each thread. The arithmetic per token is the same order, so the result does
 * not change.
 */
#define ATT_B 8

typedef struct {
    mh_ctx *c;
    int l, pos, n;
    int nh, nkv, group, hd;
    int window;
    float scale, softcap;
    float *const *q;
    float *const *ao;
} attn_job;

/* One score matrix per thread: the eight query tokens of a block need their own
 * rows, and att_h holds one token's rows. Grown once, then reused. */
static __thread float *t_sbuf;
static __thread size_t t_sbuf_n;

static float *att_scratch(size_t n)
{
    if (t_sbuf_n >= n) return t_sbuf;
    float *p = realloc(t_sbuf, sizeof(float) * n);
    if (!p) return NULL;
    t_sbuf = p;
    t_sbuf_n = n;
    return p;
}

/* the three parts of the attention block, for MH_OP. Workers add under a lock;
 * the count of passes is small next to the work inside one. */
static double g_a_score, g_a_soft, g_a_val;
static pthread_mutex_t g_a_mu = PTHREAD_MUTEX_INITIALIZER;

void mh_attn_parts(double *score, double *soft, double *val)
{
    *score = g_a_score;
    *soft = g_a_soft;
    *val = g_a_val;
}

/* --- the value mix, one output row in registers ---------------------------
 * The old loop called a 128-value scale and add for every key and every row,
 * so each call read the output row, added, and wrote it back: three memory
 * operations per two flops. Measured, that was 78 percent of the attention
 * block (BENCHMARK.md §9aa). Here one row of the output stays in registers for
 * the whole walk over the keys and is written once. The multiplication is a
 * plain multiply and the add is separate, in key order, which is the same
 * arithmetic in the same order as before, so the logits do not move.
 */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MH_ATTN_VAL 1
#endif

#ifdef MH_ATTN_VAL
#define MH_VAL_CHUNK 64      /* eight vectors of eight: fits in registers */

__attribute__((target("avx2,fma")))
static void attn_value_row(float *ao, const float *w, const float *vf, const uint16_t *v16,
                           int kw, int nk, int hd, int t0)
{
    float row[1024];
    for (int d = 0; d < hd; d += MH_VAL_CHUNK) {
        const int m = hd - d < MH_VAL_CHUNK ? hd - d : MH_VAL_CHUNK;
        if (m == MH_VAL_CHUNK) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int t = 0; t < nk; t++) {
                const float *vt;
                if (v16) { kv_unpack(v16 + (size_t)(t0 + t) * kw, row, hd); vt = row + d; }
                else vt = vf + (size_t)(t0 + t) * kw + d;
                const __m256 s = _mm256_set1_ps(w[t]);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(s, _mm256_loadu_ps(vt)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 8)));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 16)));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 24)));
                a4 = _mm256_add_ps(a4, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 32)));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 40)));
                a6 = _mm256_add_ps(a6, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 48)));
                a7 = _mm256_add_ps(a7, _mm256_mul_ps(s, _mm256_loadu_ps(vt + 56)));
            }
            _mm256_storeu_ps(ao + d, a0);
            _mm256_storeu_ps(ao + d + 8, a1);
            _mm256_storeu_ps(ao + d + 16, a2);
            _mm256_storeu_ps(ao + d + 24, a3);
            _mm256_storeu_ps(ao + d + 32, a4);
            _mm256_storeu_ps(ao + d + 40, a5);
            _mm256_storeu_ps(ao + d + 48, a6);
            _mm256_storeu_ps(ao + d + 56, a7);
        } else {
            float acc[MH_VAL_CHUNK];
            for (int r = 0; r < m; r++) acc[r] = 0.0f;
            for (int t = 0; t < nk; t++) {
                const float *vt;
                if (v16) { kv_unpack(v16 + (size_t)(t0 + t) * kw, row, hd); vt = row + d; }
                else vt = vf + (size_t)(t0 + t) * kw + d;
                const float s = w[t];
                for (int r = 0; r < m; r++) acc[r] += vt[r] * s;
            }
            for (int r = 0; r < m; r++) ao[d + r] = acc[r];
        }
    }
}
#endif

static void attn_block(void *va, int bi)
{
    attn_job *j = (attn_job *)va;
    mh_ctx *c = j->c;
    const mh_backend *be = c->be;
    const int hd = j->hd, group = j->group, l = j->l, nkv = j->nkv;
    const int kw = nkv * hd;
    const float scale = j->scale > 0.0f ? j->scale : 1.0f / __builtin_sqrtf((float)hd);
    const float softcap = j->softcap;
    const int window = j->window;
    const int i0 = bi * ATT_B;
    int i1 = i0 + ATT_B;
    if (i1 > j->n) i1 = j->n;
    const int nt = i1 - i0;
    const int tmax = j->pos + i1;   /* positions 0 .. tmax-1 exist */
    float krow[1024];
    double t_score = 0.0, t_soft = 0.0, t_val = 0.0;
    float *sc = att_scratch((size_t)group * (size_t)nt * (size_t)tmax);
    if (!sc) return;

    for (int g = 0; g < nkv; g++) {
        const uint16_t *k16 = NULL, *v16 = NULL;
        const float *kp = NULL, *vp = NULL;
        if (c->k16) {
            k16 = c->k16 + c->kv_off[l] + (size_t)g * hd;
            v16 = c->v16 + c->kv_off[l] + (size_t)g * hd;
        } else {
            kp = c->k_cache + c->kv_off[l] + (size_t)g * hd;
            vp = c->v_cache + c->kv_off[l] + (size_t)g * hd;
        }
        const double ts_s = mh_op_on ? mh_now() : 0.0;
        for (int t = 0; t < tmax; t++) {
            const float *kt;
            if (k16) { kv_unpack(k16 + (size_t)t * kw, krow, hd); kt = krow; }
            else kt = kp + (size_t)t * kw;
            for (int b = 0; b < nt; b++) {
                const int i = i0 + b;
                const int p = j->pos + i;
                /* a later token of the block still sees this position, so
                 * skip the one that does not: it is a continue, not a break */
                if (t > p) continue;
                const int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
                if (t < t0) continue;
                for (int jj = 0; jj < group; jj++) {
                    float v = be->dot_f32(j->q[i] + (size_t)(g * group + jj) * hd, kt, hd) * scale;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    sc[(size_t)jj * nt * tmax + (size_t)b * tmax + (size_t)(t - t0)] = v;
                }
            }
        }
        if (mh_op_on) t_score += mh_now() - ts_s;
        const double ts_m = mh_op_on ? mh_now() : 0.0;
        for (int b = 0; b < nt; b++) {
            const int i = i0 + b;
            const int p = j->pos + i;
            const int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
            for (int jj = 0; jj < group; jj++) {
                float *a = sc + (size_t)jj * nt * tmax + (size_t)b * tmax;
                be->softmax(a, p + 1 - t0);
                memset(j->ao[i] + (size_t)(g * group + jj) * hd, 0, sizeof(float) * (size_t)hd);
            }
        }
        if (mh_op_on) t_soft += mh_now() - ts_m;
        const double ts_v = mh_op_on ? mh_now() : 0.0;
#ifdef MH_ATTN_VAL
        /* one output row in registers, walked over the keys and written once */
        for (int b = 0; b < nt; b++) {
            const int i = i0 + b;
            const int p = j->pos + i;
            const int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
            const int nk = p + 1 - t0;
            for (int jj = 0; jj < group; jj++) {
                float *ao = j->ao[i] + (size_t)(g * group + jj) * hd;
                const float *w = sc + (size_t)jj * nt * tmax + (size_t)b * tmax;
                if (v16) attn_value_row(ao, w, NULL, v16, kw, nk, hd, t0);
                else attn_value_row(ao, w, vp, NULL, kw, nk, hd, t0);
            }
        }
#else
        for (int t = 0; t < tmax; t++) {
            const float *vt;
            if (v16) { kv_unpack(v16 + (size_t)t * kw, krow, hd); vt = krow; }
            else vt = vp + (size_t)t * kw;
            for (int b = 0; b < nt; b++) {
                const int i = i0 + b;
                const int p = j->pos + i;
                if (t > p) continue;
                const int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
                if (t < t0) continue;
                for (int jj = 0; jj < group; jj++)
                    be->vec_scale_add(j->ao[i] + (size_t)(g * group + jj) * hd, vt,
                                      sc[(size_t)jj * nt * tmax + (size_t)b * tmax + (size_t)(t - t0)], hd);
            }
        }
#endif
        if (mh_op_on) t_val += mh_now() - ts_v;
    }
    if (mh_op_on && (t_score + t_soft + t_val) > 0.0) {
        pthread_mutex_lock(&g_a_mu);
        g_a_score += t_score;
        g_a_soft += t_soft;
        g_a_val += t_val;
        pthread_mutex_unlock(&g_a_mu);
    }
}

static int attn_llama(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    /* The width of a layer is its attention rows divided by its heads, and a
     * file may state one per layer. Read it there, but never past the width
     * the slice buffers were sized for: a gemma file, the one format with
     * wider layers, has its own block. */
    const int n = s->n, n_embd = c->n_embd, nh = c->n_head, nkv = c->n_head_kv;
    const int lhd = (m->hd_layer && m->hd_layer[l] > 0) ? m->hd_layer[l] : c->hd;
    const int hd = lhd <= c->hd ? lhd : c->hd;
    float *const *xb = s->xb, *const *hn = s->hn, *const *q = s->q, *const *kb = s->kb;
    float *const *vb = s->vb, *const *ao = s->ao;
    const float scale = c->attn_scale > 0.0f ? c->attn_scale
                                             : 1.0f / __builtin_sqrtf((float)hd);
    const float softcap = c->attn_softcap;
    const int window = layer_window(&m->g, l);
    const int kw = nkv * hd;

    const float *nw = c->norm_attn + (size_t)l * n_embd;
    for (int i = 0; i < n; i++) be->rmsnorm(hn[i], xb[i], nw, n_embd, c->eps);

    if (m->idx_attn_qkv && m->idx_attn_qkv[l] >= 0) {
        const int qi = m->idx_attn_qkv[l];
        const mh_tensor *qt = fwd_tensor(c, qi);
        fwd_warm_rows(c, qi, c->q_size);
        if (ws_matvec_rows_batch(c->ws, be, qt, 0, c->q_size,
                                 (const float *const *)hn, n, q) != 0) return -1;
        fwd_warm_rows(c, qi, c->q_size + kw);
        if (ws_matvec_rows_batch(c->ws, be, qt, c->q_size, kw,
                                 (const float *const *)hn, n, kb) != 0) return -1;
        fwd_warm(c, m->idx_attn_out[l]);
        if (ws_matvec_rows_batch(c->ws, be, qt, c->q_size + kw, kw,
                                 (const float *const *)hn, n, vb) != 0) return -1;
    } else {
        fwd_warm(c, m->idx_attn_k[l]);
        if (fwd_mv_op(c, m->idx_attn_q[l], hn, q, n, MH_OP_QKV) != 0) return -1;
        fwd_warm(c, m->idx_attn_v[l]);
        if (fwd_mv_op(c, m->idx_attn_k[l], hn, kb, n, MH_OP_QKV) != 0) return -1;
        fwd_warm(c, m->idx_attn_out[l]);
        if (fwd_mv_op(c, m->idx_attn_v[l], hn, vb, n, MH_OP_QKV) != 0) return -1;
    }

    /* qwen2 style bias: the projection carries it before the qk norm and the
     * rope, which is the order llama.cpp uses and the double reference keeps
     * Here it ran after the norm for a model that has both. */
    /* Each projection is checked on its own: a file may carry a q bias and no
     * k or v bias, and the old test read through a NULL pointer there. */
    if (c->bias_q || c->bias_k || c->bias_v) {
        const float *bq = c->bias_q ? c->bias_q + (size_t)l * c->q_size : NULL;
        const float *bk = c->bias_k ? c->bias_k + (size_t)l * (size_t)kw : NULL;
        const float *bv = c->bias_v ? c->bias_v + (size_t)l * (size_t)kw : NULL;
        for (int i = 0; i < n; i++) {
            if (bq) for (int j = 0; j < c->q_size; j++) q[i][j] += bq[j];
            if (bk) for (int j = 0; j < kw; j++) kb[i][j] += bk[j];
            if (bv) for (int j = 0; j < kw; j++) vb[i][j] += bv[j];
        }
    }

    /* qk norm: one rmsnorm per head, before rope. qwen3 and qwen3vl need it. */
    if (c->q_norm) {
        const float *qn = c->q_norm + (size_t)l * hd;
        const float *kn = c->k_norm + (size_t)l * hd;
        for (int i = 0; i < n; i++) {
            for (int h = 0; h < nh; h++)
                be->rmsnorm(q[i] + (size_t)h * hd, q[i] + (size_t)h * hd, qn, hd, c->eps);
            for (int h = 0; h < nkv; h++)
                be->rmsnorm(kb[i] + (size_t)h * hd, kb[i] + (size_t)h * hd, kn, hd, c->eps);
        }
    }

    const double theta_l = m->theta_layer ? (double)m->theta_layer[l]
                                           : (double)c->rope_theta;
    mh_rope_cfg rc;
    memset(&rc, 0, sizeof rc);
    rc.type = c->rope_type;
    rc.factor = c->rope_factor;
    rc.orig_ctx = c->rope_orig_ctx;
    rc.beta_fast = c->rope_beta_fast;
    rc.beta_slow = c->rope_beta_slow;
    rc.mscale = c->rope_mscale;
    rc.attn_factor = c->rope_attn_factor;
    rc.low_freq = c->rope_low_freq;
    rc.high_freq = c->rope_high_freq;
    for (int i = 0; i < n; i++) {
        int p = pos + i;
        /* a multimodal model turns each pair with the stream of its section; the
         * text tokens have the same value in all three, so the result matches a
         * plain rope, and only the image rows differ */
        if (c->mrope[0] && c->pos3)
            mh_rope_multi(q[i], kb[i], nh, nkv, hd, c->pos3 + 3 * i, c->mrope,
                          c->mrope_interleaved, (double)c->rope_scale, (double)c->rope_theta);
        else if (rc.type > 0)
            mh_rope_scaled(q[i], kb[i], nh, nkv, hd, (double)p, theta_l,
                           &rc, c->rope_adj);
        else if (c->rope_adj)
            mh_rope_pairs(q[i], kb[i], nh, nkv, hd, (double)p / (double)c->rope_scale, theta_l);
        else
            be->rope(q[i], kb[i], nh, nkv, hd, (double)p / (double)c->rope_scale, theta_l);
        if (c->k16) {
            kv_pack(kb[i], c->k16 + c->kv_off[l] + (size_t)p * (size_t)kw, kw);
            kv_pack(vb[i], c->v16 + c->kv_off[l] + (size_t)p * (size_t)kw, kw);
        } else {
            float *kc = c->k_cache + c->kv_off[l] + (size_t)p * (size_t)kw;
            float *vc = c->v_cache + c->kv_off[l] + (size_t)p * (size_t)kw;
            memcpy(kc, kb[i], sizeof(float) * (size_t)kw);
            memcpy(vc, vb[i], sizeof(float) * (size_t)kw);
        }
    }

    /* All keys of the slice are in the cache, so token i sees 0..pos+i.
     *
     * The rows of one kv head are read once and used by every head of its group.
     * The old order put the head outside the position, so a model whose eight kv
     * heads serve forty query heads read the same k and v row five times; the
     * read is what a long context costs (BENCHMARK.md 9i). The arithmetic is the
     * same, head by head and position by position, so the result is unchanged. */
    const int group = nkv > 0 ? nh / nkv : 1;
    const size_t stride = (size_t)c->n_ctx;
    const double at0 = mh_op_on ? mh_now() : 0.0;
    if (n > 1 && hd <= 1024 && c->ws && c->ws->n_threads > 1) {
        attn_job j = { c, l, pos, n, nh, nkv, group, hd, window, scale, softcap, q, ao };
        const char *ser = getenv("MH_ATTN_SERIAL");
        if (ser && *ser) {
            for (int bi = 0; bi < (n + ATT_B - 1) / ATT_B; bi++) attn_block(&j, bi);
        } else
            ws_pool_map(c->ws, attn_block, &j, (n + ATT_B - 1) / ATT_B);
    } else {
        for (int i = 0; i < n; i++) {
            const int p = pos + i;
            const int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
            for (int g = 0; g < nkv; g++) {
                float *const a0 = c->att_h + (size_t)(g * group) * stride;
                const float *krow = NULL, *vrow = NULL;
                const uint16_t *k16 = NULL, *v16 = NULL;
                if (c->k16) {
                    k16 = c->k16 + c->kv_off[l] + (size_t)g * hd;
                    v16 = c->v16 + c->kv_off[l] + (size_t)g * hd;
                } else {
                    krow = c->k_cache + c->kv_off[l] + (size_t)g * hd;
                    vrow = c->v_cache + c->kv_off[l] + (size_t)g * hd;
                }
                for (int t = t0; t <= p; t++) {
                    const float *kt = krow ? krow + (size_t)t * (size_t)kw : NULL;
                    if (k16) { kv_unpack(k16 + (size_t)t * (size_t)kw, c->kvrow, hd); kt = c->kvrow; }
                    for (int j = 0; j < group; j++) {
                        float v = be->dot_f32(q[i] + (size_t)(g * group + j) * hd, kt, hd) * scale;
                        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                        a0[(size_t)j * stride + (size_t)(t - t0)] = v;
                    }
                }
                for (int j = 0; j < group; j++) {
                    float *a = a0 + (size_t)j * stride;
                    be->softmax(a, p + 1 - t0);
                    memset(ao[i] + (size_t)(g * group + j) * hd, 0, sizeof(float) * (size_t)hd);
                }
                for (int t = t0; t <= p; t++) {
                    const float *vt = vrow ? vrow + (size_t)t * (size_t)kw : NULL;
                    if (v16) { kv_unpack(v16 + (size_t)t * (size_t)kw, c->kvrow, hd); vt = c->kvrow; }
                    for (int j = 0; j < group; j++)
                        be->vec_scale_add(ao[i] + (size_t)(g * group + j) * hd, vt,
                                          a0[(size_t)j * stride + (size_t)(t - t0)], hd);
                }
            }
        }
    }

    if (mh_op_on) mh_attn_sec += mh_now() - at0;

    fwd_warm(c, m->idx_ffn_gate[l]);
    if (fwd_mv_op(c, m->idx_attn_out[l], ao, hn, n, MH_OP_ATTN_OUT) != 0) return -1;
    for (int i = 0; i < n; i++) {
        if (m->has_sandwich && c->post_attn)
            be->rmsnorm(hn[i], hn[i], c->post_attn + (size_t)l * n_embd, n_embd, c->eps);
        for (int j = 0; j < n_embd; j++) xb[i][j] += hn[i][j];
    }
    return 0;
}

int fwd_ffn_dense(mh_ctx *c, int l, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, n_embd = c->n_embd;
    float *const *xb = s->xb, *const *hn = s->hn;
    float *const *gate = s->gate, *const *up = s->up, *const *act = s->act;

    const float *nw = c->norm_ffn + (size_t)l * n_embd;
    for (int i = 0; i < n; i++) be->rmsnorm(hn[i], xb[i], nw, n_embd, c->eps);
    fwd_warm(c, m->idx_ffn_up[l]);
    if (fwd_mv_op(c, m->idx_ffn_gate[l], hn, gate, n, MH_OP_FFN_GATE_UP) != 0) return -1;
    fwd_warm(c, m->idx_ffn_down[l]);
    if (fwd_mv_op(c, m->idx_ffn_up[l], hn, up, n, MH_OP_FFN_GATE_UP) != 0) return -1;
    if (m->act_gelu) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < c->n_ff; j++)
                act[i][j] = gelu_tanh_dense(gate[i][j]) * up[i][j];
    } else {
        for (int i = 0; i < n; i++) be->silu_mul(act[i], gate[i], up[i], c->n_ff);
    }
    fwd_warm(c, l + 1 < c->n_layer ? m->idx_attn_q[l + 1] : m->idx_output);
    if (fwd_mv_op(c, m->idx_ffn_down[l], act, hn, n, MH_OP_FFN_DOWN) != 0) return -1;
    for (int i = 0; i < n; i++) {
        if (m->has_sandwich && c->post_ffw)
            be->rmsnorm(hn[i], hn[i], c->post_ffw + (size_t)l * n_embd, n_embd, c->eps);
        for (int j = 0; j < n_embd; j++) xb[i][j] += hn[i][j];
    }
    return 0;
}

static int fwd_layer_body(mh_ctx *c, int l, int pos, fwd_slice *s);

int fwd_layer_run(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const double lt0 = mh_op_on ? mh_now() : 0.0;
    const int rc = fwd_layer_body(c, l, pos, s);
    if (mh_op_on) mh_layer_sec += mh_now() - lt0;
    return rc;
}

static int fwd_layer_body(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    /* the lfm3 block owns both halves: a conv layer or an attention layer,
     * then the dense feed forward with its sandwich norms */
    if (c->m->is_lfm3) return fwd_lfm_layer(c, l, pos, s);
    /* the gemma block owns both halves of the layer: it has its own norms,
     * activation and per layer sizes */
    if (c->m->is_ple) return fwd_gemma_layer(c, l, pos, s);
    if (c->m->is_mla) {
        if (fwd_mla_layer(c, l, pos, s) != 0) return -1;
    } else {
        if (attn_llama(c, l, pos, s) != 0) return -1;
    }
    if (c->m->is_moe) return fwd_ffn_moe(c, l, s);
    return fwd_ffn_dense(c, l, s);
}
