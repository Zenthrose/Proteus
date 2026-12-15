/* fwd_lfm.c - one layer of the lfm3 hybrid stack.
 *
 * A file of this family mixes two kinds of sequence block. A conv layer is the
 * gated short convolution: in_proj makes B, C and X, the depthwise causal
 * convolution of B*X is multiplied by C, and out_proj turns the result back.
 * An attention layer is grouped causal attention with a per head norm on q and
 * k, a partial rope on the global layers, a sliding window on the others, and
 * one sigmoid gate per head on the output.
 *
 * Both kinds sit between the same norms: the operator norm before the block, a
 * sandwich norm on its output, then the dense feed forward and its own sandwich
 * norm. The reference order is llama.cpp src/models/lfm3.cpp.
 *
 * The convolution keeps the last k-1 inputs of every conv layer in this
 * context. The history is keyed by position, so a token that is run again
 * (the last cached prompt token) drops its own old entry instead of shifting
 * the window.
 */
#include <math.h>

#include "core/core.h"
#include "fwd_internal.h"
#include "model/ws_internal.h"

#define LFM_K_MAX 16
#define LFM_B_MAX MH_BATCH_MAX

/* rope with the pairs that turn: pair j is (j, j+half), the layout every other
 * model here uses. A partial rope leaves the pairs past `pairs` alone, which is
 * what a factor of 1e30 in the file's rope_freqs means. */
static void rope_lfm(float *v, int n_head, int hd, int pairs, double pos, double theta)
{
    const int half = hd / 2;
    for (int h = 0; h < n_head; h++) {
        float *x = v + (size_t)h * (size_t)hd;
        for (int j = 0; j < pairs; j++) {
            const double f = pow(theta, -2.0 * (double)j / (double)hd);
            const double a = pos * f;
            const float c = (float)cos(a), s = (float)sin(a);
            const float x0 = x[j], x1 = x[j + half];
            x[j] = x0 * c - x1 * s;
            x[j + half] = x0 * s + x1 * c;
        }
    }
}

/* the dense feed forward with the sandwich norm on its output */
static int ffn_lfm(mh_ctx *c, int l, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, E = c->n_embd;
    float *const *xb = s->xb, *const *hn = s->hn;
    float *const *gate = s->gate, *const *up = s->up, *const *act = s->act;

    const float *nw = c->norm_ffn + (size_t)l * E;
    for (int i = 0; i < n; i++) be->rmsnorm(hn[i], xb[i], nw, E, c->eps);
    if (fwd_mv_op(c, m->idx_ffn_gate[l], hn, gate, n, MH_OP_FFN_GATE_UP) != 0) return -1;
    if (fwd_mv_op(c, m->idx_ffn_up[l], hn, up, n, MH_OP_FFN_GATE_UP) != 0) return -1;
    for (int i = 0; i < n; i++) be->silu_mul(act[i], gate[i], up[i], c->n_ff);
    if (fwd_mv_op(c, m->idx_ffn_down[l], act, hn, n, MH_OP_FFN_DOWN) != 0) return -1;
    if (m->idx_post_ffn_norm[l] >= 0) {
        const float *pw = c->post_ffw + (size_t)l * E;
        for (int i = 0; i < n; i++) be->rmsnorm(hn[i], hn[i], pw, E, c->eps);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < E; j++) xb[i][j] += hn[i][j];
    return 0;
}

/* the gated short convolution block */
static int conv_block(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, E = c->n_embd, K = c->conv_k;
    float *const *xb = s->xb, *const *hn = s->hn;
    if (K < 2 || K > LFM_K_MAX) return -1;

    /* in_proj: one row of 3 * E per token, B then C then X */
    float *bc[LFM_B_MAX], *cy[LFM_B_MAX];
    for (int i = 0; i < n; i++) {
        bc[i] = c->lfm_bc + (size_t)i * 3 * (size_t)E;
        cy[i] = c->lfm_cy + (size_t)i * (size_t)E;
    }
    if (fwd_mv_op(c, m->idx_conv_in[l], hn, bc, n, MH_OP_QKV) != 0) return -1;

    float *w = mh_alloc(sizeof(float) * (size_t)K * (size_t)E);
    float *hist = mh_alloc(sizeof(float) * (size_t)(K - 1) * (size_t)E);
    if (!w || !hist) { free(w); free(hist); return -1; }
    if (ws_load_full(c->ws, c->be, fwd_tensor(c, m->idx_conv_k[l]), w) != 0) {
        free(w);
        free(hist);
        return -1;
    }

    /* the convolution sees b * x, not x alone */
    float *bx[LFM_B_MAX];
    for (int i = 0; i < n; i++) bx[i] = c->lfm_bx + (size_t)i * (size_t)E;
    for (int i = 0; i < n; i++)
        for (int d = 0; d < E; d++) bx[i][d] = bc[i][d] * bc[i][2 * E + d];

    /* the inputs already in the context, oldest first. A token that is run a
     * second time drops the entries at or past its own position. */
    int hp[LFM_K_MAX];
    int hcount = c->conv_n[l];
    if (hcount > K - 1) hcount = K - 1;
    for (int j = 0; j < hcount; j++) {
        hp[j] = c->conv_pos[(size_t)l * (size_t)(K - 1) + (size_t)j];
        memcpy(hist + (size_t)j * (size_t)E,
               c->conv_bx + ((size_t)l * (size_t)(K - 1) + (size_t)j) * (size_t)E,
               sizeof(float) * (size_t)E);
    }

    for (int i = 0; i < n; i++) {
        const int p = pos + i;
        while (hcount > 0 && hp[hcount - 1] >= p) hcount--;
        const float *taps[LFM_K_MAX];
        for (int k = 0; k < K - 1; k++) {
            const int want = p - (K - 1) + k;
            const float *row = NULL;
            for (int j = 0; j < hcount; j++)
                if (hp[j] == want) { row = hist + (size_t)j * (size_t)E; break; }
            taps[k] = row;
        }
        for (int d = 0; d < E; d++) {
            float acc = 0.0f;
            for (int k = 0; k < K - 1; k++)
                if (taps[k]) acc += w[(size_t)d * (size_t)K + (size_t)k] * taps[k][d];
            acc += w[(size_t)d * (size_t)K + (size_t)(K - 1)] * bx[i][d];
            cy[i][d] = bc[i][E + d] * acc;
        }
        /* keep the input of this token for the next ones */
        if (hcount == K - 1) {
            memmove(hist, hist + (size_t)E, sizeof(float) * (size_t)(K - 2) * (size_t)E);
            memmove(hp, hp + 1, sizeof(int) * (size_t)(K - 2));
            hcount--;
        }
        memcpy(hist + (size_t)hcount * (size_t)E, bx[i], sizeof(float) * (size_t)E);
        hp[hcount++] = p;
    }
    free(w);

    if (fwd_mv_op(c, m->idx_conv_out[l], cy, s->ao, n, MH_OP_ATTN_OUT) != 0) {
        free(hist);
        return -1;
    }

    if (m->idx_post_attn_norm[l] >= 0) {
        const float *pw = c->post_attn + (size_t)l * E;
        for (int i = 0; i < n; i++) be->rmsnorm(s->ao[i], s->ao[i], pw, E, c->eps);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < E; j++) xb[i][j] += s->ao[i][j];

    /* write the history back, oldest first */
    c->conv_n[l] = hcount;
    for (int j = 0; j < hcount; j++) {
        c->conv_pos[(size_t)l * (size_t)(K - 1) + (size_t)j] = hp[j];
        memcpy(c->conv_bx + ((size_t)l * (size_t)(K - 1) + (size_t)j) * (size_t)E,
               hist + (size_t)j * (size_t)E, sizeof(float) * (size_t)E);
    }
    free(hist);
    return 0;
}

/* grouped causal attention, one sigmoid gate per head, and the sandwich norm */
static int attn_block(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, E = c->n_embd;
    const int nh = c->n_head, nkv = m->nf_kv[l], hd = c->hd, kw = nkv * hd;
    const int group = nkv > 0 ? nh / nkv : 1;
    const int window = (m->g.swa && l < m->g.n_swa && m->g.swa[l]) ? (int)m->g.swa_window : 0;
    const int pairs = window ? hd / 2 : (c->rot_pairs > 0 ? c->rot_pairs : hd / 2);
    const double theta = m->theta_layer[l];
    float *const *xb = s->xb, *const *hn = s->hn;
    float *const *q = s->q, *const *kb = s->kb, *const *vb = s->vb, *const *ao = s->ao;
    const float scale = 1.0f / __builtin_sqrtf((float)hd);

    if (nkv <= 0 || nkv > nh) return -1;
    if (fwd_mv_op(c, m->idx_attn_q[l], hn, q, n, MH_OP_QKV) != 0) return -1;
    if (fwd_mv_op(c, m->idx_attn_k[l], hn, kb, n, MH_OP_QKV) != 0) return -1;
    if (fwd_mv_op(c, m->idx_attn_v[l], hn, vb, n, MH_OP_QKV) != 0) return -1;
    if (fwd_mv_op(c, m->idx_attn_gate[l], hn, s->gate, n, MH_OP_QKV) != 0) return -1;

    /* one rmsnorm per head, before the rope */
    for (int i = 0; i < n; i++) {
        for (int h = 0; h < nh; h++)
            be->rmsnorm(q[i] + (size_t)h * hd, q[i] + (size_t)h * hd,
                        c->q_norm + (size_t)l * c->max_hd, hd, c->eps);
        for (int h = 0; h < nkv; h++)
            be->rmsnorm(kb[i] + (size_t)h * hd, kb[i] + (size_t)h * hd,
                        c->k_norm + (size_t)l * c->max_hd, hd, c->eps);
    }
    for (int i = 0; i < n; i++) {
        const int p = pos + i;
        rope_lfm(q[i], nh, hd, pairs, (double)p, theta);
        rope_lfm(kb[i], nkv, hd, pairs, (double)p, theta);
        memcpy(c->k_cache + c->kv_off[l] + (size_t)p * (size_t)kw, kb[i],
               sizeof(float) * (size_t)kw);
        memcpy(c->v_cache + c->kv_off[l] + (size_t)p * (size_t)kw, vb[i],
               sizeof(float) * (size_t)kw);
    }

    for (int i = 0; i < n; i++) {
        const int p = pos + i;
        const int t0 = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0;
        const int nk = p - t0 + 1;
        for (int g = 0; g < nkv; g++) {
            const float *krow = c->k_cache + c->kv_off[l] + (size_t)g * hd;
            const float *vrow = c->v_cache + c->kv_off[l] + (size_t)g * hd;
            for (int j = 0; j < group; j++) {
                const float *qi = q[i] + (size_t)(g * group + j) * hd;
                float *a = c->att + t0;
                for (int t = t0; t <= p; t++)
                    a[t - t0] = be->dot_f32(qi, krow + (size_t)t * (size_t)kw, hd) * scale;
                be->softmax(a, nk);
                float *out = ao[i] + (size_t)(g * group + j) * hd;
                memset(out, 0, sizeof(float) * (size_t)hd);
                for (int t = t0; t <= p; t++)
                    be->vec_scale_add(out, vrow + (size_t)t * (size_t)kw, a[t - t0], hd);
            }
        }
        /* the per head gate, sigmoid of one value per head */
        for (int h = 0; h < nh; h++) {
            const float gv = 1.0f / (1.0f + expf(-s->gate[i][h]));
            float *out = ao[i] + (size_t)h * hd;
            for (int d = 0; d < hd; d++) out[d] *= gv;
        }
    }

    if (fwd_mv_op(c, m->idx_attn_out[l], ao, hn, n, MH_OP_ATTN_OUT) != 0) return -1;
    if (m->idx_post_attn_norm[l] >= 0) {
        const float *pw = c->post_attn + (size_t)l * E;
        for (int i = 0; i < n; i++) be->rmsnorm(hn[i], hn[i], pw, E, c->eps);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < E; j++) xb[i][j] += hn[i][j];
    return 0;
}

int fwd_lfm_layer(mh_ctx *c, int l, int pos, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const int n = s->n, E = c->n_embd;

    const float *nw = c->norm_attn + (size_t)l * E;
    for (int i = 0; i < n; i++) be->rmsnorm(s->hn[i], s->xb[i], nw, E, c->eps);

    const int rc = m->is_conv[l] ? conv_block(c, l, pos, s) : attn_block(c, l, pos, s);
    if (rc != 0) return -1;
    return ffn_lfm(c, l, s);
}
