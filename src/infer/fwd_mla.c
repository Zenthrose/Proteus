/* fwd_mla.c - the latent attention block of deepseek2 (kimi, deepseek v2/v3).
 *
 * One compressed latent per position replaces a k and a v per head. The cache
 * holds the latent (kv_lora values) and the rope key (rope_dim values). K and V
 * are rebuilt from the latent only when they are used:
 *   score = (W_k . q_nope) . latent + q_rope . k_rope
 *   out   = W_v . (sum over positions of weight * latent)
 * so a position costs 512 values in the cache instead of 16 heads of k and v.
 */
#include <math.h>

#include "core/core.h"
#include "fwd_internal.h"

/* One row of the compressed latent, back to float. Every head reads the same
 * row, so it is rebuilt once and passed on. */
static const float *mla_deq_row(mh_ctx *c, int l, int t)
{
    const int kl = (int)c->m->g.kv_lora;
    const int ng = kl / MH_KVQ_GROUP;
    const size_t row = (size_t)l * (size_t)c->kv_cap + (size_t)t;
    const int8_t *q = c->mla_cq + row * (size_t)kl;
    const float *sc = c->mla_cs + row * (size_t)ng;
    for (int g = 0; g < ng; g++) {
        const float s = sc[g];
        for (int j = 0; j < MH_KVQ_GROUP; j++)
            c->mla_deq[g * MH_KVQ_GROUP + j] = s * (float)q[g * MH_KVQ_GROUP + j];
    }
    return c->mla_deq;
}

/* The score of one head at one position: the latent dot and the rope dot. Both
 * cache layouts below compute the same two numbers, so the formula lives here
 * once and the loops only decide where each row comes from. */
static inline float mla_key(const mh_backend *be, const float *u, const float *ct, int kl)
{
    return be->dot_f32(u, ct, kl);
}

static inline float mla_rope(const mh_backend *be, const float *qh, const float *kt, int rd)
{
    return be->dot_f32(qh, kt, rd);
}

/* out += a * latent row */
static inline void mla_mix(const mh_backend *be, float *out, const float *ct,
                           float a, int kl)
{
    be->vec_scale_add(out, ct, a, kl);
}

int fwd_mla_layer(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const mh_gguf *g = &m->g;
    const int n = s->n, ne = c->n_embd, nh = c->n_head;
    const int kl = (int)g->kv_lora, km = (int)g->k_mla, vm = (int)g->v_mla, rd = (int)g->rope_dim;
    const int nope = km - rd;
    const float scale = 1.0f / __builtin_sqrtf((float)km);
    float *const *xb = s->xb, *const *hn = s->hn, *const *q = s->q;
    float *const *lat = s->kb;   /* the slice row is wide enough for the latent */
    float *const *ao = s->ao;

    const float *nw = c->norm_attn + (size_t)l * ne;
    for (int i = 0; i < n; i++) be->rmsnorm(hn[i], xb[i], nw, ne, c->eps);

    fwd_warm(c, m->idx_kv_a[l]);
    if (fwd_mv_many(c, m->idx_attn_q[l], hn, q, n) != 0) return -1;
    fwd_warm(c, m->idx_attn_out[l]);
    if (fwd_mv_many(c, m->idx_kv_a[l], hn, lat, n) != 0) return -1;

    /* k_b holds, for one head, 512 rows of 128 values: row m is the vector
     * that turns the latent into key value m. That is exactly the row shape a
     * matvec wants, so u[m] = row m . q_nope needs no transpose. */
    {
        const mh_tensor *kb = &g->tensors[m->idx_kb[l]];
        if ((int)kb->ne[1] != kl || (int)kb->ne[0] != nope ||
            (kb->ne[2] && (int)kb->ne[2] != nh)) return -1;
    }

    /* u = k_b . q_nope for every token of the slice at once. Each head is one
     * read of its 512x128 block; read per token, a streamed file paid for the
     * same block once for every token of the prompt (BENCHMARK.md 9ad). */
    for (int h = 0; h < nh; h++) {
        const float *qh[MH_BATCH_MAX];
        float *uh[MH_BATCH_MAX];
        for (int i = 0; i < n; i++) {
            qh[i] = q[i] + (size_t)h * km;
            uh[i] = c->mla_ub + ((size_t)i * (size_t)nh + (size_t)h) * kl;
        }
        if (ws_matvec_rows_batch(c->ws, be, fwd_tensor(c, m->idx_kb[l]),
                                 h * kl, kl, qh, n, uh) != 0) return -1;
    }

    for (int i = 0; i < n; i++) {
        int p = pos + i;
        float *kpe = c->mla_kpe + ((size_t)l * (size_t)c->kv_cap + (size_t)p) * (size_t)rd;

        be->rmsnorm(c->mla_lat, lat[i], c->mla_norm + (size_t)l * kl, kl, c->eps);
        if (c->kv_q8) {
            /* one scale per block of 32 values: a single scale for the whole
             * row costs far too much when one value is large */
            const int ng = kl / MH_KVQ_GROUP;
            const size_t row = (size_t)l * (size_t)c->kv_cap + (size_t)p;
            int8_t *qrow = c->mla_cq + row * (size_t)kl;
            float *srow = c->mla_cs + row * (size_t)ng;
            for (int g = 0; g < ng; g++) {
                float amax = 0.0f;
                for (int j = 0; j < MH_KVQ_GROUP; j++) {
                    float v = fabsf(c->mla_lat[g * MH_KVQ_GROUP + j]);
                    if (v > amax) amax = v;
                }
                const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
                for (int j = 0; j < MH_KVQ_GROUP; j++)
                    qrow[g * MH_KVQ_GROUP + j] =
                        (int8_t)lrintf(c->mla_lat[g * MH_KVQ_GROUP + j] / sc);
                srow[g] = sc;
            }
        } else {
            float *cc = c->mla_c + ((size_t)l * (size_t)c->kv_cap + (size_t)p) * (size_t)kl;
            memcpy(cc, c->mla_lat, sizeof(float) * (size_t)kl);
        }
        memcpy(kpe, lat[i] + kl, sizeof(float) * (size_t)rd);

        /* q per head is nope then rope; only the rope part turns, and it turns
         * adjacent pairs, not half-split ones */
        for (int h = 0; h < nh; h++)
            memcpy(c->qpe + (size_t)h * rd, q[i] + (size_t)h * km + nope, sizeof(float) * (size_t)rd);
        if (c->rope_type > 0) {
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
            mh_rope_scaled(c->qpe, kpe, nh, 1, rd, (double)p, c->rope_theta, &rc, 1);
        } else {
            mh_rope_pairs(c->qpe, kpe, nh, 1, rd, (double)p / (double)c->rope_scale, c->rope_theta);
        }

        /* u for this token came from the batched read above */
        const float *ub = c->mla_ub + (size_t)i * (size_t)nh * (size_t)kl;
        float *wb = c->mla_wb + (size_t)i * (size_t)nh * (size_t)kl;

        if (c->kv_q8) {
            /* A released row is rebuilt once per position, and every head reads
             * it, so the two passes below cost 512 conversions a position, not
             * 512 for each of the 16 heads. */
            const int stride = p + 1;
            float *att = c->att_h;
            for (int t = 0; t <= p; t++) {
                const float *ct = mla_deq_row(c, l, t);
                for (int h = 0; h < nh; h++)
                    att[(size_t)h * stride + t] =
                        mla_key(be, ub + (size_t)h * kl, ct, kl);
            }
            for (int h = 0; h < nh; h++) {
                const float *qh = c->qpe + (size_t)h * rd;
                float *a = att + (size_t)h * stride;
                for (int t = 0; t <= p; t++) {
                    const float *kt = c->mla_kpe +
                                      ((size_t)l * (size_t)c->kv_cap + (size_t)t) * (size_t)rd;
                    a[t] = (a[t] + mla_rope(be, qh, kt, rd)) * scale;
                }
                be->softmax(a, stride);
            }
            memset(c->mla_wh, 0, sizeof(float) * (size_t)nh * (size_t)kl);
            for (int t = 0; t <= p; t++) {
                const float *ct = mla_deq_row(c, l, t);
                for (int h = 0; h < nh; h++)
                    mla_mix(be, c->mla_wh + (size_t)h * kl, ct,
                            att[(size_t)h * stride + t], kl);
            }
            /* v_b is read for the whole slice after this loop */
            for (int h = 0; h < nh; h++)
                memcpy(wb + (size_t)h * kl, c->mla_wh + (size_t)h * kl,
                       sizeof(float) * (size_t)kl);
        } else {
            for (int h = 0; h < nh; h++) {
                const float *uh = ub + (size_t)h * kl;
                const float *qh = c->qpe + (size_t)h * rd;
                for (int t = 0; t <= p; t++) {
                    const float *ct = c->mla_c + ((size_t)l * (size_t)c->kv_cap + (size_t)t) * (size_t)kl;
                    const float *kt = c->mla_kpe + ((size_t)l * (size_t)c->kv_cap + (size_t)t) * (size_t)rd;
                    c->att[t] = (mla_key(be, uh, ct, kl) + mla_rope(be, qh, kt, rd)) * scale;
                }
                be->softmax(c->att, p + 1);
                float *w = c->mla_w;
                memset(w, 0, sizeof(float) * (size_t)kl);
                for (int t = 0; t <= p; t++) {
                    const float *ct = c->mla_c + ((size_t)l * (size_t)c->kv_cap + (size_t)t) * (size_t)kl;
                    mla_mix(be, w, ct, c->att[t], kl);
                }
                memcpy(wb + (size_t)h * kl, w, sizeof(float) * (size_t)kl);
            }
        }
    }

    /* v_b . w for every token at once, one read of v_b per head. The output
     * rows already have the layout the result wants: ao[i] is [n_head][vm]. */
    for (int h = 0; h < nh; h++) {
        const float *wh[MH_BATCH_MAX];
        float *yh[MH_BATCH_MAX];
        for (int i = 0; i < n; i++) {
            wh[i] = c->mla_wb + ((size_t)i * (size_t)nh + (size_t)h) * kl;
            yh[i] = ao[i] + (size_t)h * vm;
        }
        if (ws_matvec_rows_batch(c->ws, be, fwd_tensor(c, m->idx_vb[l]),
                                 h * vm, vm, wh, n, yh) != 0) return -1;
    }
    if (fwd_mv_many(c, m->idx_attn_out[l], ao, hn, n) != 0) return -1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < ne; j++) xb[i][j] += hn[i][j];
    return 0;
}
