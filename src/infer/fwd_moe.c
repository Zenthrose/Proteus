/* fwd_moe.c - the routed feed forward of deepseek2.
 *
 * The first `leading_dense_block_count` layers use the dense ffn. Every other
 * layer holds 64 experts of 1408 values each: a router scores all of them, the
 * best `expert_used_count` run, and their weighted sum is added to two shared
 * experts that always run.
 *
 * A prompt slice picks a different set of experts for every token. If each
 * token read its own experts, one matrix would be read once per token that
 * chose it. So the slice is grouped by expert instead: each expert matrix is
 * read once, and every token that chose it arrives in the same call. That is
 * what makes a prompt cheap.
 */
#include <math.h>

#include "core/core.h"
#include "fwd_internal.h"

int fwd_ffn_moe(mh_ctx *c, int l, fwd_slice *s)
{
    const mh_backend *be = c->be;
    const mh_model *m = c->m;
    const mh_gguf *g = &m->g;
    if (l < (int)g->n_dense) return fwd_ffn_dense(c, l, s);

    const int n = s->n, ne = c->n_embd;
    const int E = (int)g->n_expert, K = (int)g->n_expert_used, fe = (int)g->n_ff_exp;
    /* both factors come from the file: the product must not overflow, or nsh
     * goes negative and the shared expert rows stop matching their buffers */
    if (fe <= 0 || g->n_expert_shared > 1024 ||
        (long long)fe * (long long)g->n_expert_shared > (1LL << 30)) return -1;
    const int nsh = fe * (int)g->n_expert_shared;
    float *const *xb = s->xb, *const *hn = s->hn;
    const float *nw = c->norm_ffn + (size_t)l * ne;
    float *const bg = c->moe_bg;
    float *const bw = c->moe_bw;
    int *const bsel = c->moe_bsel;
    float *const acc = c->moe_bacc;
    float *const gal = c->moe_bge, *gal_u = c->moe_bue, *gal_a = c->moe_bae;
    float **const xs = c->moe_bxs, **const ys = c->moe_bys;
    const float *bias = c->moe_bias ? c->moe_bias + (size_t)l * E : NULL;

    if (K > 256 || E > 256) return -1;
    for (int i = 0; i < n; i++) be->rmsnorm(hn[i], xb[i], nw, ne, c->eps);

    /* the router: one read of its matrix for the whole slice */
    for (int i = 0; i < n; i++) ys[i] = bg + (size_t)i * E;
    if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_gate_inp[l]),
                        (const float *const *)hn, n, ys) != 0) return -1;

    /* scores, the choice (bias only chooses), the weights, then normalize and
     * scale. One token at a time, but no weights are read here. */
    for (int i = 0; i < n; i++) {
        const float *gl = bg + (size_t)i * E;
        float *sc = c->moe_w;
        float *choice = c->moe_choice;
        /* 2 is sigmoid (deepseek2 and kimi state it); a file with no
         * expert_gating_func key is a softmax mixture such as mixtral, and the
         * loader now defaults to that. Any other value stays softmax. */
        if (g->gating_func != 2) {
            memcpy(sc, gl, sizeof(float) * (size_t)E);
            be->softmax(sc, E);
        } else {
            for (int e = 0; e < E; e++) sc[e] = 1.0f / (1.0f + expf(-gl[e]));
        }
        for (int e = 0; e < E; e++) choice[e] = sc[e] + (bias ? bias[e] : 0.0f);

        memset(c->moe_used, 0, (size_t)E);
        for (int k = 0; k < K; k++) {
            int best = -1;
            float bv = -1e30f;
            for (int e = 0; e < E; e++)
                if (!c->moe_used[e] && choice[e] > bv) { bv = choice[e]; best = e; }
            if (best < 0) break;
            c->moe_used[best] = 1;
            bsel[(size_t)i * K + k] = best;
            bw[(size_t)i * K + k] = sc[best];
        }
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += bw[(size_t)i * K + k];
        if (g->expert_norm && sum > 0.0f)
            for (int k = 0; k < K; k++) bw[(size_t)i * K + k] /= sum;
        if (g->expert_scale > 0.0f)
            for (int k = 0; k < K; k++) bw[(size_t)i * K + k] *= g->expert_scale;
    }

    for (int i = 0; i < n; i++) memset(acc + (size_t)i * ne, 0, sizeof(float) * (size_t)ne);

    /* Which experts ran, in order. The list is known before the first read, so
     * the next matrix can be on its way while this one computes: without that
     * every expert matrix is a read that blocks until it lands. */
    int used[256];
    int nused = 0;
    {
        int cnt[256];
        for (int e = 0; e < E; e++) cnt[e] = 0;
        for (int i = 0; i < n; i++)
            for (int k = 0; k < K; k++) cnt[bsel[(size_t)i * K + k]]++;
        for (int e = 0; e < E; e++) if (cnt[e] > 0) used[nused++] = e;
    }
    if (nused > 0) fwd_warm_rows(c, m->idx_gate_exps[l], used[0] * fe);

    /* one pass per expert: gather every token that chose it, read its three
     * matrices once, and spread the weighted result back over the tokens */
    for (int q = 0; q < nused; q++) {
        const int e = used[q];
        const int e_next = q + 1 < nused ? used[q + 1] : -1;
        int cnt = 0;
        for (int i = 0; i < n; i++)
            for (int k = 0; k < K; k++)
                if (bsel[(size_t)i * K + k] == e) {
                    xs[cnt] = hn[i];
                    c->moe_bwt[cnt] = bw[(size_t)i * K + k];
                    c->moe_brow[cnt] = i;
                    cnt++;
                }
        if (cnt == 0) continue;

        /* read the next matrix while this one is computed */
        fwd_warm_rows(c, m->idx_up_exps[l], e * fe);
        for (int j = 0; j < cnt; j++) ys[j] = gal + (size_t)j * fe;
        if (ws_matvec_rows_batch(c->ws, be, fwd_tensor(c, m->idx_gate_exps[l]),
                                 e * fe, fe, (const float *const *)xs, cnt, ys) != 0)
            return -1;
        fwd_warm_rows(c, m->idx_down_exps[l], e * ne);
        for (int j = 0; j < cnt; j++) ys[j] = gal_u + (size_t)j * fe;
        if (ws_matvec_rows_batch(c->ws, be, fwd_tensor(c, m->idx_up_exps[l]),
                                 e * fe, fe, (const float *const *)xs, cnt, ys) != 0)
            return -1;
        for (int j = 0; j < cnt; j++)
            be->silu_mul(gal_a + (size_t)j * fe, gal + (size_t)j * fe,
                         gal_u + (size_t)j * fe, fe);
        if (e_next >= 0) fwd_warm_rows(c, m->idx_gate_exps[l], e_next * fe);
        for (int j = 0; j < cnt; j++) {
            xs[j] = gal_a + (size_t)j * fe;
            ys[j] = c->moe_bout + (size_t)j * ne;
        }
        if (ws_matvec_rows_batch(c->ws, be, fwd_tensor(c, m->idx_down_exps[l]),
                                 e * ne, ne, (const float *const *)xs, cnt, ys) != 0)
            return -1;
        for (int j = 0; j < cnt; j++) {
            const float wgt = c->moe_bwt[j];
            float *a = acc + (size_t)c->moe_brow[j] * ne;
            const float *d = c->moe_bout + (size_t)j * ne;
            for (int r = 0; r < ne; r++) a[r] += wgt * d[r];
        }
    }

    /* the shared experts run for every token, so they are one batched read */
    if (nsh > 0 && m->idx_gate_sh[l] >= 0) {
        float *const sg = c->moe_bsg, *const su = c->moe_bsu, *const sa = c->moe_bsa;
        for (int i = 0; i < n; i++) ys[i] = sg + (size_t)i * nsh;
        if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_gate_sh[l]),
                            (const float *const *)hn, n, ys) != 0) return -1;
        for (int i = 0; i < n; i++) ys[i] = su + (size_t)i * nsh;
        if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_up_sh[l]),
                            (const float *const *)hn, n, ys) != 0) return -1;
        for (int i = 0; i < n; i++)
            be->silu_mul(sa + (size_t)i * nsh, sg + (size_t)i * nsh, su + (size_t)i * nsh, nsh);
        for (int i = 0; i < n; i++) {
            xs[i] = sa + (size_t)i * nsh;
            ys[i] = c->moe_bsd + (size_t)i * ne;
        }
        if (ws_matvec_batch(c->ws, be, fwd_tensor(c, m->idx_down_sh[l]),
                            (const float *const *)xs, n, ys) != 0) return -1;
        for (int i = 0; i < n; i++) {
            const float *d = c->moe_bsd + (size_t)i * ne;
            float *a = acc + (size_t)i * ne;
            for (int r = 0; r < ne; r++) a[r] += d[r];
        }
    }

    for (int i = 0; i < n; i++) {
        const float *a = acc + (size_t)i * ne;
        for (int r = 0; r < ne; r++) xb[i][r] += a[r];
    }
    return 0;
}
