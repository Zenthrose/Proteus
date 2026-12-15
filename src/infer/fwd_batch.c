/* fwd_batch.c - batch handling: turn n tokens into one slice of per token rows,
 * then run the embedding reads, the layer sequence and the output step. */
#include "fwd_internal.h"

int fwd_ple_prepare(mh_ctx *c, const int *tokens, int n, fwd_slice *s);  /* fwd_gemma.c */

int g_fwd_layer_limit;   /* 0: every layer. --refcheck sets a smaller count. */

/* The first weight tensor of a layer, whatever block style it uses. The forward
 * loop asks the store for it one layer ahead so the read overlaps the layer
 * that is still computing. */
static int fwd_layer_head(const mh_ctx *c, int l)
{
    const mh_model *m = c->m;
    if (l < 0 || l >= c->n_layer) return -1;
    if (m->idx_attn_q && m->idx_attn_q[l] >= 0) return m->idx_attn_q[l];
    if (m->idx_conv_in && m->idx_conv_in[l] >= 0) return m->idx_conv_in[l];
    if (m->idx_kv_a && m->idx_kv_a[l] >= 0) return m->idx_kv_a[l];
    if (m->idx_attn_k && m->idx_attn_k[l] >= 0) return m->idx_attn_k[l];
    if (m->idx_attn_v && m->idx_attn_v[l] >= 0) return m->idx_attn_v[l];
    if (m->idx_ffn_gate && m->idx_ffn_gate[l] >= 0) return m->idx_ffn_gate[l];
    return -1;
}

void fwd_slice_make(mh_ctx *c, int n, fwd_slice *s)
{
    const size_t step = (size_t)c->bat_dim;
    memset(s, 0, sizeof *s);
    s->n = n;
    for (int i = 0; i < n; i++) {
        s->xb[i]   = c->xb_b   + (size_t)i * step;
        s->hn[i]   = c->hn_b   + (size_t)i * step;
        s->q[i]    = c->q_b    + (size_t)i * step;
        s->kb[i]   = c->kb_b   + (size_t)i * step;
        s->vb[i]   = c->vb_b   + (size_t)i * step;
        s->ao[i]   = c->ao_b   + (size_t)i * step;
        s->gate[i] = c->gate_b + (size_t)i * step;
        s->up[i]   = c->up_b   + (size_t)i * step;
        s->act[i]  = c->act_b  + (size_t)i * step;
    }
}

static int fwd_forward_vl_core(mh_ctx *c, const int *tokens, int n, int pos,
                               const mh_fwd_vl *vl, float **logits_out,
                               float *hidden_out, int want_logits)
{
    if (n <= 0 || n > c->bat || pos < 0 || pos + n > c->n_ctx) return -1;
    if (fwd_kv_need(c, pos + n - 1) != 0) return -1;
    const mh_model *m = c->m;
    const float *embd = (vl && vl->embd) ? vl->embd : NULL;

    /* On the first pass, choose the selective resident tensors when the file
     * streams: hot weights stay in ram while the rest still comes from disk. */
    ws_plan_model(c->ws, &m->g);

    fwd_slice s;
    fwd_slice_make(c, n, &s);
    c->pos3 = (vl && vl->pos3) ? vl->pos3 : NULL;

    fwd_warm(c, fwd_layer_head(c, 0));
    for (int i = 0; i < n; i++) {
        if (embd && vl->is_img && vl->is_img[i]) {
            memcpy(s.xb[i], embd + (size_t)i * (size_t)c->n_embd,
                   sizeof(float) * (size_t)c->n_embd);
            continue;
        }
        if (ws_read_row(c->ws, c->be, fwd_tensor(c, m->idx_tok_embd), tokens[i], s.xb[i]) != 0) {
            c->pos3 = NULL;
            return -1;
        }
        /* gemma scales the token embedding by sqrt(embedding_length) */
        if (m->embd_scale != 1.0f)
            for (int j = 0; j < c->n_embd; j++) s.xb[i][j] *= m->embd_scale;
    }
    /* the per layer rows are read for every token, image rows too: the
     * reference model gives an image row the per layer row of token 0 */
    if (m->is_ple && fwd_ple_prepare(c, tokens, n, &s) != 0) {
        c->pos3 = NULL;
        return -1;
    }

    const int n_deep = vl ? vl->n_deep : 0;
    const int n_run = (g_fwd_layer_limit > 0 && g_fwd_layer_limit < c->n_layer)
                          ? g_fwd_layer_limit : c->n_layer;
    for (int l = 0; l < n_run; l++) {
        /* Cross-layer prefetch: ask for the next layer's first tensor before
         * this layer starts, so its read overlaps the current layer. The
         * lookahead queue keeps it in order behind the current tensor. */
        if (l + 1 < n_run) fwd_warm(c, fwd_layer_head(c, l + 1));
        if (fwd_layer_run(c, l, pos, &s) != 0) {
            c->pos3 = NULL;
            return -1;
        }
        /* deepstack: extra image rows enter the residual stream after the first
         * layers, as the reference model does */
        if (l < n_deep && vl->deep && vl->deep[l]) {
            for (int i = 0; i < n; i++) {
                const float *d = vl->deep[l] + (size_t)i * (size_t)c->n_embd;
                for (int j = 0; j < c->n_embd; j++) s.xb[i][j] += d[j];
            }
        }
    }
    c->pos3 = NULL;
    if (want_logits) {
        const int rc = fwd_output_run(c, &s, logits_out);
        if (rc == 0 && hidden_out)
            memcpy(hidden_out, s.hn[n - 1], sizeof(float) * (size_t)c->n_embd);
        return rc;
    }
    if (hidden_out) {
        c->be->rmsnorm(s.hn[n - 1], s.xb[n - 1], c->norm_out, c->n_embd, c->eps);
        memcpy(hidden_out, s.hn[n - 1], sizeof(float) * (size_t)c->n_embd);
    }
    ws_warm_flush(c->ws);
    if (logits_out) *logits_out = NULL;
    return 0;
}

int fwd_forward_vl(mh_ctx *c, const int *tokens, int n, int pos,
                   const mh_fwd_vl *vl, float **logits_out)
{
    return fwd_forward_vl_core(c, tokens, n, pos, vl, logits_out, NULL, 1);
}

int fwd_forward_vl_hidden(mh_ctx *c, const int *tokens, int n, int pos,
                          const mh_fwd_vl *vl, float **logits_out,
                          float *hidden_out, int want_logits)
{
    return fwd_forward_vl_core(c, tokens, n, pos, vl, logits_out, hidden_out,
                               want_logits);
}

int fwd_forward_batch(mh_ctx *c, const int *tokens, int n, int pos, float **logits_out)
{
    return fwd_forward_vl(c, tokens, n, pos, NULL, logits_out);
}

/* Prompt tokens in one slice for this prompt.
 *
 * A streamed file pays one pass over the weights for every slice, because the
 * weights arrive from disk and are gone after the pass. A routed model reads a
 * different set of experts for each prompt, so a second slice is a second read
 * of nearly the whole file: 111 tokens of Kimi read 12.70 GiB in one slice
 * against 17.99 GiB in two, and ran 24.9 s against 27.9 s (BENCHMARK.md 9w).
 *
 * A dense model reads its whole file for every slice too, but its second pass
 * was hidden behind the kernel and a wider tile costs it more than the reads:
 * the same prompt took 18.3 s in one slice against 16.7 s in two, because the
 * kernel ran 140 ms a token against 122. So a dense file keeps the profile's
 * width, and so does a file the store holds. --batch still sets the width. */
int fwd_prompt_slice(const mh_ctx *c, int n_prompt)
{
    const int bat = c->bat > 0 ? c->bat : 1;
    if (n_prompt <= bat || n_prompt > MH_BATCH_MAX) return bat;
    if (bat != g_batch_max) return bat;          /* --batch picked this width */
    if (!c->m || !c->m->is_moe) return bat;      /* dense: 64 measured better */
    if (!ws_streams(c->ws)) return bat;          /* the file is already in ram */
    return n_prompt;
}

int fwd_forward(mh_ctx *c, int token, int pos, float **logits_out)
{
    return fwd_forward_vl(c, &token, 1, pos, NULL, logits_out);
}
