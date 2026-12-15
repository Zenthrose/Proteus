/* fwd_gemma.c - the gemma 4 block. Every branch is wrapped in a norm, the ffn
 * uses gelu, each layer has its own head width and ffn width, the last layers
 * read the k/v of the first ones, and the layer state gates a per layer token
 * embedding that is added back at the end of the layer. */
#include "core/core.h"
#include "fwd_internal.h"

#include <math.h>

/* gelu, the tanh form, in double inside so the fast paths stay honest */
static inline float gelu_tanh(float xf)
{
    const double x = (double)xf;
    const double k = 0.7978845608028654;
    return (float)(0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x))));
}

/* One vector of n_layer*ple_dim per token: the model projection of the token
 * embedding, plus the token's own per layer row, normalized per layer. */
int fwd_ple_prepare(mh_ctx *c, const int *tokens, int n, fwd_slice *s)
{
    const mh_model *m = c->m;
    const int L = c->n_layer;
    const size_t pd = (size_t)c->ple_dim, all = pd * (size_t)L;
    /* the model projection is scaled down, normed on its own, then the token's
     * own per layer row (scaled up by sqrt(per_layer_dim)) is added, and the
     * sum is scaled by 2^-0.5. This order is the reference order. */
    const double psc = 1.0 / sqrt((double)c->n_embd);
    const double tsc = sqrt((double)c->ple_dim);
    const float isc = 0.70710678f;   /* 2^-0.5 */
    if (n <= 0 || n > MH_BATCH_MAX) return -1;

    /* the projection is read once for the whole slice: read per token, a
     * streamed file paid for the same matrix once for every token */
    {
        float *dst[MH_BATCH_MAX];
        for (int i = 0; i < n; i++) dst[i] = c->ple + (size_t)i * all;
        if (ws_matvec_batch(c->ws, c->be, fwd_tensor(c, m->idx_ple_proj),
                            (const float *const *)s->xb, n, dst) != 0) return -1;
    }
    for (int i = 0; i < n; i++) {
        float *dst = c->ple + (size_t)i * all;
        if (ws_read_row(c->ws, c->be, fwd_tensor(c, m->idx_ple_tok), tokens[i], c->ple_tok) != 0)
            return -1;
        for (size_t j = 0; j < all; j++) dst[j] = (float)((double)dst[j] * psc);
        for (int l = 0; l < L; l++) {
            float *row = dst + (size_t)l * pd;
            c->be->rmsnorm(row, row, c->ple_norm_w, (int)pd, c->eps);
            for (size_t j = 0; j < pd; j++)
                row[j] = (row[j] + (float)tsc * c->ple_tok[(size_t)l * pd + j]) * isc;
        }
    }
    return 0;
}

int fwd_gemma_layer(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, e = c->n_embd, nh = c->n_head, nkv = c->n_head_kv;
    const int hd = m->hd_layer[l], kw = nkv * hd;
    const int ffw = m->ff_layer[l], pd = c->ple_dim, src = m->kv_src[l];
    const int own = m->idx_attn_k[l] >= 0;   /* this layer computes its own k/v */
    /* gemma uses a softmax scale of one: the q and k norms already put every
     * head at unit size, so the dot product is not divided by sqrt(head_dim).
     * With the division the attention is far too flat and the text is noise. */
    const float scale = 1.0f;
    float *const *xb = s->xb, *const *hn = s->hn, *const *q = s->q;
    float *const *kb = s->kb, *const *vb = s->vb, *const *ao = s->ao;
    float *const *gate = s->gate, *const *up = s->up, *const *act = s->act;
    float *kc = c->k_cache + c->kv_off[src];
    float *vc = c->v_cache + c->kv_off[src];
    const int window = (m->g.swa_window && m->g.swa && l < m->g.n_swa && m->g.swa[l])
                       ? (int)m->g.swa_window : 0;

    for (int i = 0; i < n; i++)
        be->rmsnorm(hn[i], xb[i], c->norm_attn + (size_t)l * e, e, c->eps);
    fwd_warm(c, own ? m->idx_attn_k[l] : m->idx_attn_out[l]);
    if (fwd_mv_many(c, m->idx_attn_q[l], hn, q, n) != 0) return -1;
    if (own) {
        if (fwd_mv_many(c, m->idx_attn_k[l], hn, kb, n) != 0) return -1;
        if (fwd_mv_many(c, m->idx_attn_v[l], hn, vb, n) != 0) return -1;
    }
    /* v goes through a norm that carries no weights: it only divides by the
     * root mean square of the head */
    for (int i = 0; i < n && own; i++) {
        for (int h = 0; h < nkv; h++) {
            float *vh = vb[i] + (size_t)h * hd;
            double ss = 0.0;
            for (int j = 0; j < hd; j++) ss += (double)vh[j] * (double)vh[j];
            const float r = (float)(1.0 / sqrt(ss / (double)hd + (double)c->eps));
            for (int j = 0; j < hd; j++) vh[j] *= r;
        }
    }
    if (c->q_norm) {
        const float *qn = c->q_norm + (size_t)l * c->max_hd;
        const float *kn = m->idx_k_norm[l] >= 0 ? c->k_norm + (size_t)l * c->max_hd : NULL;
        for (int i = 0; i < n; i++) {
            for (int h = 0; h < nh; h++)
                be->rmsnorm(q[i] + (size_t)h * hd, q[i] + (size_t)h * hd, qn, hd, c->eps);
            if (own && kn)
                for (int h = 0; h < nkv; h++)
                    be->rmsnorm(kb[i] + (size_t)h * hd, kb[i] + (size_t)h * hd, kn, hd, c->eps);
        }
    }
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
        if (rc.type > 0)
            mh_rope_scaled(q[i], kb[i], nh, own ? nkv : 0, hd, (double)p,
                           m->theta_layer[l], &rc, c->rope_adj);
        else
            be->rope(q[i], kb[i], nh, own ? nkv : 0, hd, (double)p / (double)c->rope_scale,
                     m->theta_layer[l]);
        if (own) {
            memcpy(kc + (size_t)p * kw, kb[i], sizeof(float) * (size_t)kw);
            memcpy(vc + (size_t)p * kw, vb[i], sizeof(float) * (size_t)kw);
        }
    }
    for (int i = 0; i < n; i++) {
        int p = pos + i;
        int t0 = window > 0 && p + 1 > window ? p + 1 - window : 0;
        for (int h = 0; h < nh; h++) {
            const float *qh = q[i] + (size_t)h * hd;
            int kvh = h * nkv / nh;
            for (int t = t0; t <= p; t++)
                c->att[t] = be->dot_f32(qh, kc + (size_t)t * kw + (size_t)kvh * hd, hd) * scale;
            be->softmax(c->att + t0, p + 1 - t0);
            float *out = ao[i] + (size_t)h * hd;
            memset(out, 0, sizeof(float) * (size_t)hd);
            for (int t = t0; t <= p; t++)
                be->vec_scale_add(out, vc + (size_t)t * kw + (size_t)kvh * hd, c->att[t], hd);
        }
    }
    if (fwd_mv_many(c, m->idx_attn_out[l], ao, hn, n) != 0) return -1;
    for (int i = 0; i < n; i++) {
        be->rmsnorm(hn[i], hn[i], c->post_attn + (size_t)l * e, e, c->eps);
        for (int j = 0; j < e; j++) xb[i][j] += hn[i][j];
    }

    for (int i = 0; i < n; i++)
        be->rmsnorm(hn[i], xb[i], c->norm_ffn + (size_t)l * e, e, c->eps);
    if (fwd_mv_many(c, m->idx_ffn_gate[l], hn, gate, n) != 0) return -1;
    if (fwd_mv_many(c, m->idx_ffn_up[l], hn, up, n) != 0) return -1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < ffw; j++) act[i][j] = gelu_tanh(gate[i][j]) * up[i][j];
    if (fwd_mv_many(c, m->idx_ffn_down[l], act, hn, n) != 0) return -1;
    for (int i = 0; i < n; i++) {
        be->rmsnorm(hn[i], hn[i], c->post_ffw + (size_t)l * e, e, c->eps);
        for (int j = 0; j < e; j++) xb[i][j] += hn[i][j];
    }

    /* the per layer input: the layer state gates the token's own per layer
     * embedding, the result is projected back to the model width, normed, and
     * added to the layer output. */
    if (c->ple && !getenv("MH_NOPLE")) {
        const size_t stride = (size_t)c->n_layer * (size_t)pd;
        float *gr[MH_BATCH_MAX];
        for (int i = 0; i < n; i++) gr[i] = c->ple_g + (size_t)i * (size_t)pd;
        /* one read of the gate and one of the projection for the whole slice */
        if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_inp_gate[l]),
                            (const float *const *)xb, n, gr) != 0) return -1;
        for (int i = 0; i < n; i++) {
            const float *ple = c->ple + (size_t)i * stride + (size_t)l * pd;
            for (int j = 0; j < pd; j++)
                gr[i][j] = gelu_tanh(gr[i][j]) * ple[j];
        }
        if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_proj[l]),
                            (const float *const *)gr, n, ao) != 0) return -1;
        for (int i = 0; i < n; i++) {
            be->rmsnorm(ao[i], ao[i], c->post_ple + (size_t)l * e, e, c->eps);
            for (int j = 0; j < e; j++) xb[i][j] += ao[i][j];
        }
    }
    /* the layer scalar multiplies the whole layer output, per layer input
     * included */
    {
        const float sc = c->layer_scale[l];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < e; j++) xb[i][j] *= sc;
    }
    return 0;
}
