/* fwd_setup.c - buffer setup for the forward pass. It loads the small weights
 * that stay resident (norm vectors, biases), sizes the working buffers, and
 * owns the per slice buffers. No math and no weights on the streaming path. */
#include "infer/forward.h"

#include <math.h>

#include "core/core.h"
#include "core/memplan.h"
#include "fwd_internal.h"

/* -1 means nobody chose yet: the float cache is used, and the caller decides */
int g_kv_q8 = -1;
/* the same for the 16-bit rows of the dense path: -1 asks mh_kv16_wanted */
int g_kv16 = -1;

int fwd_init(mh_ctx *c, const mh_model *m, mh_ws *ws, const mh_backend *be, int n_ctx)
{
    memset(c, 0, sizeof *c);
    /* The int8 activation kernel stays off for a mixture of experts unless
     * --int8-act forces it, and the answer comes from the model's metadata.
     * It is set here and not in the loader: a vision tower is a second model in
     * its own file, so a load there would overwrite the text model's answer. */
    g_i8_moe = m->is_moe ? 1 : 0;
    c->keep_all_logits = mh_logits_all;
    c->m = m;
    c->ws = ws;
    c->be = be;
    c->n_embd = (int)m->g.n_embd;
    c->n_layer = (int)m->g.n_layer;
    c->n_head = (int)m->g.n_head;
    c->n_head_kv = (int)m->g.n_head_kv;
    c->hd = m->head_dim;
    c->max_hd = m->max_hd > 0 ? m->max_hd : m->head_dim;
    c->n_ff = m->max_ff > 0 ? m->max_ff : (int)m->g.n_ff;
    c->n_vocab = m->n_vocab;
    c->q_size = m->q_dim > 0 ? m->q_dim : c->n_head * c->hd;
    c->rope_theta = m->g.rope_theta;
    c->rope_scale = m->g.rope_scale > 0.0f ? m->g.rope_scale : 1.0f;
    c->rope_type = m->rope_type;
    c->rope_factor = m->rope_type == 1 ? c->rope_scale
                      : (m->rope_factor > 0.0f ? m->rope_factor : 1.0f);
    c->rope_orig_ctx = m->rope_orig_ctx > 0.0f ? m->rope_orig_ctx : 4096.0f;
    c->rope_beta_fast = m->rope_beta_fast > 0.0f ? m->rope_beta_fast : 32.0f;
    c->rope_beta_slow = m->rope_beta_slow > 0.0f ? m->rope_beta_slow : 1.0f;
    c->rope_mscale = m->rope_mscale;
    c->rope_attn_factor = m->rope_attn_factor > 0.0f ? m->rope_attn_factor : 1.0f;
    c->rope_low_freq = m->rope_low_freq > 0.0f ? m->rope_low_freq : 1.0f;
    c->rope_high_freq = m->rope_high_freq > 0.0f ? m->rope_high_freq : 4.0f;
    c->attn_scale = m->query_scale;
    c->attn_softcap = m->attn_softcap;
    /* A llama file stores q and k in llama.cpp's adjacent-pair layout (rope
     * type NORMAL). qwen, gemma and lfm keep the half-split pairs of NEOX, and
     * deepseek2 turns adjacent pairs on its own latent path. */
    c->rope_adj = strncmp(m->g.arch, "llama", 5) == 0;
    /* a multimodal rope states one section per stream; the sections must fill
     * the head exactly, or the plain rope stays */
    {
        int sum = 0;
        for (int i = 0; i < 4; i++) {
            c->mrope[i] = (int)m->g.rope_sect[i];
            sum += c->mrope[i];
        }
        if (sum != c->hd / 2) memset(c->mrope, 0, sizeof c->mrope);
        /* qwen3vl interleaves the three streams pair by pair */
        c->mrope_interleaved = strstr(m->g.arch, "qwen3vl") != NULL;
    }
    c->eps = m->g.eps;
    c->n_ctx = n_ctx > 0 ? n_ctx : (int)m->g.n_ctx;
    if (c->n_ctx <= 0) c->n_ctx = 512;
    if (c->n_ctx > (int)m->g.n_ctx && m->g.n_ctx > 0) c->n_ctx = (int)m->g.n_ctx;
    /* the compressed latent is chosen by the caller from mh_kv_q8_wanted; a
     * test or a check that does not ask keeps the float path */
    c->kv_q8 = g_kv_q8 > 0 ? 1 : 0;

    const mh_gguf *g = &m->g;
    /* The head width can change from layer to layer, so every layer gets its
     * own run of rows; a layer that shares its k/v points at the source run. */
    if (!m->is_mla) {
        /* nothing is taken now: the rows are added as tokens arrive */
        c->kv_off = mh_alloc(sizeof(size_t) * (size_t)c->n_layer);
        if (!c->kv_off) return -1;
        c->kvw = mh_alloc(sizeof(int) * (size_t)c->n_layer);
        if (!c->kvw) return -1;
        /* a layer states its own kv head count: 0 for a conv layer of lfm3,
         * and the file's single value for every other model */
        for (int l = 0; l < c->n_layer; l++) {
            const int nkv = m->nf_kv ? m->nf_kv[l] : c->n_head_kv;
            c->kvw[l] = nkv * (m->hd_layer[l] > 0 ? m->hd_layer[l] : c->hd);
        }
        c->kv_cap = 0;
        c->kv_bytes = 0;
        c->k_cache = c->v_cache = NULL;
        c->kv16 = mh_kv16_wanted(m, c->n_ctx);
        c->k16 = c->v16 = NULL;
        if (c->kv16) {
            /* one converted row, for the dot products of every head */
            int wmax = 0;
            for (int l = 0; l < c->n_layer; l++)
                if (c->kvw[l] > wmax) wmax = c->kvw[l];
            c->kvrow = mh_alloc(sizeof(float) * (size_t)wmax);
            if (!c->kvrow) return -1;
        }
    }

    /* lfm3: the conv history, the block's slice buffers, the sandwich norms
     * and the pairs a partial rope turns */
    if (m->is_lfm3) {
        const size_t K = g->shortconv;
        if (K < 2 || K > 16) return -1;
        c->conv_k = (int)K;
        c->lfm_bc = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * 3 * (size_t)c->n_embd);
        c->lfm_bx = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * (size_t)c->n_embd);
        c->lfm_cy = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * (size_t)c->n_embd);
        c->conv_bx = mh_alloc(sizeof(float) * (size_t)c->n_layer * (K - 1) * (size_t)c->n_embd);
        c->conv_pos = mh_alloc(sizeof(int) * (size_t)c->n_layer * (K - 1));
        c->conv_n = mh_alloc(sizeof(int) * (size_t)c->n_layer);
        c->post_attn = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        c->post_ffw = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        if (!c->lfm_bc || !c->lfm_bx || !c->lfm_cy || !c->conv_bx || !c->conv_pos ||
            !c->conv_n || !c->post_attn || !c->post_ffw)
            return -1;
        memset(c->conv_n, 0, sizeof(int) * (size_t)c->n_layer);
        for (int l = 0; l < c->n_layer; l++) {
            if (m->idx_post_attn_norm[l] < 0 || m->idx_post_ffn_norm[l] < 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_attn_norm[l]),
                               c->post_attn + (size_t)l * c->n_embd) != 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_ffn_norm[l]),
                               c->post_ffw + (size_t)l * c->n_embd) != 0) return -1;
        }
        c->rot_pairs = c->hd / 2;
        if (m->idx_rope_freqs >= 0) {
            float *f = mh_alloc(sizeof(float) * (size_t)(c->hd / 2));
            if (!f) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_rope_freqs), f) != 0) {
                free(f);
                return -1;
            }
            int pairs = 0;
            for (int i = 0; i < c->hd / 2; i++)
                if (f[i] < 1e9f) pairs++;
            free(f);
            if (pairs > 0 && pairs <= c->hd / 2) c->rot_pairs = pairs;
        }
        c->scratch_bytes += (uint64_t)(
            (size_t)MH_BATCH_MAX * (size_t)c->n_embd * sizeof(float) * 5 +
            (size_t)c->n_layer * (size_t)(K - 1) * (size_t)c->n_embd * sizeof(float) +
            (size_t)c->n_layer * (size_t)c->n_embd * sizeof(float) * 2);
    }

    if (m->is_mla) {
        const size_t nl = (size_t)c->n_layer;
        const size_t kl = g->kv_lora, rd = g->rope_dim;
        /* the rows come as tokens arrive, like the k/v cache */
        c->mla_c = c->mla_kpe = NULL;
        c->mla_cq = NULL;
        c->mla_cs = NULL;
        c->mla_c_bytes = c->mla_kpe_bytes = c->mla_cs_bytes = 0;
        c->mla_norm = mh_alloc(sizeof(float) * nl * kl);
        c->qpe = mh_alloc(sizeof(float) * (size_t)c->n_head * rd);
        c->mla_u = mh_alloc(sizeof(float) * (size_t)c->n_head * kl);
        c->mla_lat = mh_alloc(sizeof(float) * kl);
        c->mla_w = mh_alloc(sizeof(float) * kl);
        /* one slice's worth, so a prompt reads k_b and v_b once per head and
         * not once per token; the batch can grow to MH_BATCH_MAX after setup */
        c->mla_ub = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * (size_t)c->n_head * kl);
        c->mla_wb = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * (size_t)c->n_head * kl);
        /* mla_c and mla_kpe are made on the first token, so they are not
         * checked here */
        if (!c->mla_norm || !c->qpe || !c->mla_u || !c->mla_lat || !c->mla_w ||
            !c->mla_ub || !c->mla_wb)
            return -1;
        if (c->kv_q8) {
            c->mla_deq = mh_alloc(sizeof(float) * (size_t)kl);
            c->mla_wh = mh_alloc(sizeof(float) * (size_t)c->n_head * (size_t)kl);
            c->att_h = mh_alloc(sizeof(float) * (size_t)c->n_head * (size_t)c->n_ctx);
            if (!c->mla_deq || !c->mla_wh || !c->att_h) return -1;
        }
        for (int l = 0; l < c->n_layer; l++)
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_kv_a_norm[l]),
                               c->mla_norm + (size_t)l * kl) != 0) return -1;
    }

    c->norm_attn = mh_alloc(sizeof(float) * (size_t)c->n_embd * c->n_layer);
    c->norm_ffn = mh_alloc(sizeof(float) * (size_t)c->n_embd * c->n_layer);
    c->norm_out = mh_alloc(sizeof(float) * (size_t)c->n_embd);

    for (int l = 0; l < c->n_layer; l++) {
        if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_attn_norm[l]), c->norm_attn + (size_t)l * c->n_embd) != 0) return -1;
        if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_ffn_norm[l]), c->norm_ffn + (size_t)l * c->n_embd) != 0) return -1;
    }
    if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_out_norm), c->norm_out) != 0) return -1;

    if (m->has_qk_norm) {
        /* one vector per head, shared by every head of the layer. The stride is
         * the widest head, because a layer's own head width can be smaller. */
        const size_t hdm = (size_t)c->max_hd;
        c->q_norm = mh_alloc(sizeof(float) * (size_t)c->n_layer * hdm);
        c->k_norm = mh_alloc(sizeof(float) * (size_t)c->n_layer * hdm);
        if (!c->q_norm || !c->k_norm) return -1;
        for (int l = 0; l < c->n_layer; l++) {
            if (m->idx_q_norm[l] >= 0 &&
                ws_read_vector(ws, be, fwd_tensor(c, m->idx_q_norm[l]), c->q_norm + (size_t)l * hdm) != 0)
                return -1;
            if (m->idx_k_norm[l] >= 0 &&
                ws_read_vector(ws, be, fwd_tensor(c, m->idx_k_norm[l]), c->k_norm + (size_t)l * hdm) != 0)
                return -1;
        }
    }

    if (m->has_sandwich) {
        c->post_attn = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        c->post_ffw = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        if (!c->post_attn || !c->post_ffw) return -1;
        for (int l = 0; l < c->n_layer; l++) {
            if (m->idx_post_attn_norm[l] < 0 || m->idx_post_ffn_norm[l] < 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_attn_norm[l]),
                               c->post_attn + (size_t)l * c->n_embd) != 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_ffn_norm[l]),
                               c->post_ffw + (size_t)l * c->n_embd) != 0) return -1;
        }
    }

    if (m->is_ple) {
        /* the sandwich norms, the per layer embedding norm and the layer scales */
        const size_t pd = g->ple_dim;
        c->ple_dim = (int)pd;
        c->post_attn = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        c->post_ffw = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        c->post_ple = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->n_embd);
        c->ple_norm_w = mh_alloc(sizeof(float) * pd);
        c->ple_tok = mh_alloc(sizeof(float) * (size_t)c->n_layer * pd);
        c->ple_proj = mh_alloc(sizeof(float) * (size_t)c->n_layer * pd);
        c->ple_g = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * pd);
        c->ple = mh_alloc(sizeof(float) * (size_t)MH_BATCH_MAX * (size_t)c->n_layer * pd);
        c->layer_scale = mh_alloc(sizeof(float) * (size_t)c->n_layer);
        if (!c->post_attn || !c->post_ffw || !c->post_ple || !c->ple_norm_w ||
            !c->ple_tok || !c->ple_proj || !c->ple_g || !c->ple || !c->layer_scale)
            return -1;
        if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_ple_norm), c->ple_norm_w) != 0) return -1;
        for (int l = 0; l < c->n_layer; l++) {
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_attn[l]),
                               c->post_attn + (size_t)l * c->n_embd) != 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_ffw[l]),
                               c->post_ffw + (size_t)l * c->n_embd) != 0) return -1;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_post_ple[l]),
                               c->post_ple + (size_t)l * c->n_embd) != 0) return -1;
            float ls = 1.0f;
            if (ws_read_vector(ws, be, fwd_tensor(c, m->idx_layer_scale[l]), &ls) != 0) return -1;
            c->layer_scale[l] = ls;
        }
    }

    if (m->has_bias) {
        size_t kw = (size_t)c->n_head_kv * (size_t)c->hd;
        c->bias_q = mh_alloc(sizeof(float) * (size_t)c->n_layer * (size_t)c->q_size);
        c->bias_k = mh_alloc(sizeof(float) * (size_t)c->n_layer * kw);
        c->bias_v = mh_alloc(sizeof(float) * (size_t)c->n_layer * kw);
        if (!c->bias_q || !c->bias_k || !c->bias_v) return -1;
        for (int l = 0; l < c->n_layer; l++) {
            if (m->idx_bias_qkv && m->idx_bias_qkv[l] >= 0 && m->idx_bias_q[l] < 0) {
                /* one fused bias holds q then k then v */
                const mh_tensor *bt = fwd_tensor(c, m->idx_bias_qkv[l]);
                const size_t total = (size_t)c->q_size + 2 * kw;
                const size_t tn = (size_t)bt->ne[0] * (bt->ne[1] ? bt->ne[1] : 1);
                if (tn != total) return -1;
                float *tmp = mh_alloc(sizeof(float) * total);
                if (!tmp) return -1;
                if (ws_read_vector(ws, be, bt, tmp) != 0) { free(tmp); return -1; }
                memcpy(c->bias_q + (size_t)l * c->q_size, tmp, sizeof(float) * (size_t)c->q_size);
                memcpy(c->bias_k + (size_t)l * kw, tmp + c->q_size, sizeof(float) * kw);
                memcpy(c->bias_v + (size_t)l * kw, tmp + c->q_size + kw, sizeof(float) * kw);
                free(tmp);
                continue;
            }
            if (m->idx_bias_q[l] >= 0 &&
                ws_read_vector(ws, be, fwd_tensor(c, m->idx_bias_q[l]), c->bias_q + (size_t)l * c->q_size) != 0) return -1;
            if (m->idx_bias_k[l] >= 0 &&
                ws_read_vector(ws, be, fwd_tensor(c, m->idx_bias_k[l]), c->bias_k + (size_t)l * kw) != 0) return -1;
            if (m->idx_bias_v[l] >= 0 &&
                ws_read_vector(ws, be, fwd_tensor(c, m->idx_bias_v[l]), c->bias_v + (size_t)l * kw) != 0) return -1;
        }
    }

    int max_dim = MH_MAX(c->n_embd, MH_MAX(c->n_ff, MH_MAX(c->n_vocab, c->q_size)));
    c->max_dim = max_dim;
    c->bat_dim = MH_MAX(c->n_embd, MH_MAX(c->n_ff, c->q_size));
    c->bat = g_batch_max;    /* tokens per prompt slice; memory stays small, reads stay few */
    c->xb = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->hn = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->q = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->kb = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->vb = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->ao = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->gate = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->up = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->act = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->logits = mh_alloc(sizeof(float) * (size_t)max_dim);
    c->att = mh_alloc(sizeof(float) * (size_t)c->n_ctx);
    /* the dense attention keeps one score row per head, so one kv row can serve
     * its whole group; the latent path sizes it for itself already */
    if (!c->att_h)
        c->att_h = mh_alloc(sizeof(float) * (size_t)c->n_head * (size_t)c->n_ctx);

    if (m->is_moe) {
        /* one token at a time through the router: scores, weights, and the
         * three expert widths. Small on purpose. */
        size_t e = g->n_expert ? g->n_expert : 1;
        size_t ef = g->n_ff_exp ? g->n_ff_exp : 1;
        c->moe_g = mh_alloc(sizeof(float) * e);
        c->moe_w = mh_alloc(sizeof(float) * e);
        c->moe_ge = mh_alloc(sizeof(float) * ef);
        c->moe_ue = mh_alloc(sizeof(float) * ef);
        c->moe_ae = mh_alloc(sizeof(float) * ef);
        c->moe_de = mh_alloc(sizeof(float) * (size_t)c->n_embd);
        c->moe_d2 = mh_alloc(sizeof(float) * (size_t)c->n_embd);
        c->moe_sd = mh_alloc(sizeof(float) * (size_t)c->n_embd);
        size_t nsh = ef * (g->n_expert_shared ? g->n_expert_shared : 1);
        c->moe_sg = mh_alloc(sizeof(float) * nsh);
        c->moe_su = mh_alloc(sizeof(float) * nsh);
        c->moe_sa = mh_alloc(sizeof(float) * nsh);
        c->moe_choice = mh_alloc(sizeof(float) * e);
        c->moe_used = mh_alloc(e);

        /* prompt slices: enough room for a whole slice, so no expert is read
         * twice and no token waits for its own pass over the same matrix */
        const size_t nb = MH_BATCH_MAX;
        const size_t nk = nb * (size_t)(g->n_expert_used ? g->n_expert_used : 1);
        const size_t nsh_e = ef * (g->n_expert_shared ? g->n_expert_shared : 1);
        c->moe_bg = mh_alloc(sizeof(float) * nb * e);
        c->moe_bw = mh_alloc(sizeof(float) * nk);
        c->moe_bsel = mh_alloc(sizeof(int) * nk);
        c->moe_bacc = mh_alloc(sizeof(float) * nb * (size_t)c->n_embd);
        c->moe_bge = mh_alloc(sizeof(float) * nb * ef);
        c->moe_bue = mh_alloc(sizeof(float) * nb * ef);
        c->moe_bae = mh_alloc(sizeof(float) * nb * ef);
        c->moe_bout = mh_alloc(sizeof(float) * nb * (size_t)c->n_embd);
        c->moe_bsg = mh_alloc(sizeof(float) * nb * nsh_e);
        c->moe_bsu = mh_alloc(sizeof(float) * nb * nsh_e);
        c->moe_bsa = mh_alloc(sizeof(float) * nb * nsh_e);
        c->moe_bsd = mh_alloc(sizeof(float) * nb * (size_t)c->n_embd);
        c->moe_bxs = mh_alloc(sizeof(float *) * nb);
        c->moe_bys = mh_alloc(sizeof(float *) * nb);
        c->moe_bwt = mh_alloc(sizeof(float) * nb);
        c->moe_brow = mh_alloc(sizeof(int) * nb);
        if (!c->moe_bg || !c->moe_bw || !c->moe_bsel || !c->moe_bacc ||
            !c->moe_bge || !c->moe_bue || !c->moe_bae || !c->moe_bout ||
            !c->moe_bsg || !c->moe_bsu || !c->moe_bsa || !c->moe_bsd ||
            !c->moe_bxs || !c->moe_bys || !c->moe_bwt || !c->moe_brow)
            return -1;
        if (!c->moe_g || !c->moe_w || !c->moe_ge || !c->moe_ue || !c->moe_ae ||
            !c->moe_de || !c->moe_d2 || !c->moe_sd || !c->moe_sg || !c->moe_su ||
            !c->moe_sa || !c->moe_used || !c->moe_choice)
            return -1;
        /* the router bias is one vector per layer: keep it resident. A model
         * may carry it on some layers only, so look at every layer, and give
         * the layers without one a zero vector. */
        int have_bias = 0;
        for (int l = 0; l < c->n_layer; l++)
            if (m->idx_gate_inp_bias[l] >= 0) have_bias = 1;
        if (have_bias) {
            c->moe_bias = mh_alloc(sizeof(float) * (size_t)c->n_layer * e);
            if (!c->moe_bias) return -1;
            memset(c->moe_bias, 0, sizeof(float) * (size_t)c->n_layer * e);
            for (int l = 0; l < c->n_layer; l++)
                if (m->idx_gate_inp_bias[l] >= 0 &&
                    ws_read_vector(ws, be, fwd_tensor(c, m->idx_gate_inp_bias[l]),
                                   c->moe_bias + (size_t)l * e) != 0) return -1;
        }
    }

    c->scratch_bytes = (uint64_t)(
        (size_t)max_dim * 9 * sizeof(float) + (size_t)c->n_ctx * sizeof(float) +
        (size_t)(c->kv_bytes * 2) +
        (size_t)c->n_embd * (size_t)(c->n_layer * 2 + 1) * sizeof(float) +
        (size_t)c->n_layer * (size_t)(c->hd + 1) * sizeof(float));
    if (fwd_set_batch(c, c->bat) != 0) return -1;
    return 0;
}

/* --- the k/v rows are added as tokens arrive ------------------------------
 *
 * An earlier version reserved the whole context up front. For a 262k context
 * that is 72 GiB of address space and the process looked like it had taken it.
 * Here nothing is taken until a token needs room: the rows are mapped for the
 * tokens in hand and grow by doubling. Growth stops at 60% of the memory that
 * is free at that moment, so the harness cannot eat the machine. The context
 * length is not cut: when even one more token does not fit, the turn fails
 * with a clear message instead of a smaller window. */

size_t mh_kv_bytes_per_token(const mh_model *m)
{
    if (!m) return 0;
    const mh_gguf *g = &m->g;
    if (m->is_mla)
        return (size_t)g->n_layer * ((size_t)g->kv_lora + (size_t)g->rope_dim) *
               sizeof(float);
    size_t w = 0;
    for (int l = 0; l < (int)g->n_layer; l++) {
        /* lfm3 states its kv heads per layer, and a conv layer has none */
        const int nkv = m->nf_kv ? m->nf_kv[l] : (int)g->n_head_kv;
        w += (size_t)nkv *
             (size_t)(m->hd_layer[l] > 0 ? m->hd_layer[l] : m->head_dim);
    }
    return w * 2 * sizeof(float);   /* the k row and the v row */
}

int mh_kv_fit_tokens(const mh_model *m, size_t bytes)
{
    size_t per = mh_kv_bytes_per_token(m);
    if (!per || !bytes) return 0;
    size_t n = bytes / per;
    return n > 1000000000u ? 1000000000 : (int)n;
}

size_t mh_kv_bytes_per_token_mode(const mh_model *m, int q8)
{
    if (!m) return 0;
    const mh_gguf *g = &m->g;
    if (!q8 || !m->is_mla) return mh_kv_bytes_per_token(m);
    /* the latent is one byte per value and one float scale per block of 32; the
     * rope key stays float, it is only 64 values */
    return (size_t)g->n_layer * ((size_t)g->kv_lora +
                                 (size_t)(g->kv_lora / MH_KVQ_GROUP) * sizeof(float) +
                                 (size_t)g->rope_dim * sizeof(float));
}

/* Bytes one token takes at one context length. The dense rows are halved when
 * mh_kv16_wanted says so, which looks at that length: the memory plan has to
 * count two bytes per value when the store will be on, or it holds back half
 * the context the cache can keep. */
size_t mh_kv_bytes_per_token_ctx(const mh_model *m, int q8, int n_ctx)
{
    size_t per = mh_kv_bytes_per_token_mode(m, q8);
    if (per && m && !m->is_mla && !m->is_ple && mh_kv16_wanted(m, n_ctx)) per /= 2;
    return per;
}

/* The longest context the plan can hold. The store and the length decide each
 * other: the float rows may fill only a short length, and that length turns the
 * 16-bit store on, which halves a token and doubles the length. So this asks
 * again at the length it just picked. The bytes a token needs only go down, so
 * the loop stops at once when the store does not change. A length under 128
 * tokens is not a context the plan picks: the model's own limit stays, and the
 * cache grows until it meets the ceiling, as before. *per gets the bytes one
 * token takes at the length this returns. */
int mh_kv_ctx_fit(const mh_model *m, int q8, size_t allowed, int n_ctx_max,
                  size_t *per)
{
    if (n_ctx_max < 1) n_ctx_max = 1;
    int nc = n_ctx_max;
    for (int pass = 0; pass < 3; pass++) {
        size_t p = mh_kv_bytes_per_token_ctx(m, q8, nc);
        if (!p || !allowed) break;
        size_t fit = allowed / p;
        int want = fit > (size_t)n_ctx_max ? n_ctx_max : (int)fit;
        if (want < 128) want = n_ctx_max;
        else {
            want &= ~255;
            if (want < 128) want = 128;
        }
        if (want == nc) break;
        nc = want;
    }
    size_t end = mh_kv_bytes_per_token_ctx(m, q8, nc);
    if (per) *per = end;
    return nc;
}

void mh_kv_set_q8(int on)
{
    g_kv_q8 = on ? 1 : 0;
}

int mh_kv_q8_wanted(const mh_model *m)
{
    const char *env = getenv("MH_KV_Q8");
    if (env && *env) return atoi(env) > 0;
    if (!m || !m->is_mla || m->g.n_ctx <= 0) return 0;
    if (m->g.kv_lora == 0 || m->g.kv_lora % MH_KVQ_GROUP != 0) return 0;
    const size_t full = mh_kv_bytes_per_token(m) * (size_t)m->g.n_ctx;
    const size_t allowed = mh_mem_plan_kv_allowed();
    return allowed && full > allowed;
}

/* 16-bit k/v rows: the dense path only. The latent cache has its own form, and
 * gemma's block reads the rows through its own code. A half keeps 11 bits of
 * mantissa (about 5e-4 of a value near one), and it halves the bytes a context
 * reads for every token. Small caches keep the float rows: the conversion has
 * a fixed cost and there is nothing to save on a few hundred kilobytes.
 * MH_KV16=0 or 1 forces the answer, for the comparison run. */
void mh_kv_set16(int on)
{
    g_kv16 = on ? 1 : 0;
}

int mh_kv16_wanted(const mh_model *m, int n_ctx)
{
    if (g_kv16 >= 0) return g_kv16;
    const char *env = getenv("MH_KV16");
    if (env && *env) return atoi(env) > 0;
    /* lfm3 keeps float rows: its attention block reads them with its own
     * loop, which has no 16-bit form */
    if (!m || m->is_mla || m->is_ple || m->is_lfm3 || n_ctx <= 0) return 0;
    return mh_kv_bytes_per_token(m) * (size_t)n_ctx >= ((size_t)16 << 20);
}

/* bytes per element of one k or v row */
static size_t kv_elem_bytes(const mh_ctx *c)
{
    return c->kv16 ? sizeof(uint16_t) : sizeof(float);
}

static size_t kv_bytes_at(const mh_ctx *c, int cap)
{
    size_t off = 0;
    for (int l = 0; l < c->n_layer; l++) off += (size_t)c->kvw[l] * (size_t)cap;
    return off * kv_elem_bytes(c);
}

static int kv_grow(mh_ctx *c, int cap)
{
    if (c->kv16) {
        size_t want = kv_bytes_at(c, cap);
        uint16_t *nk = mh_alloc_lazy(want), *nv = mh_alloc_lazy(want);
        if (!nk || !nv) { mh_free_lazy(nk, want); mh_free_lazy(nv, want); return -1; }
        size_t off = 0;
        for (int l = 0; l < c->n_layer; l++) {
            const size_t row = (size_t)c->kvw[l];
            if (c->k16) {
                const size_t keep = row * (size_t)c->kv_cap * sizeof(uint16_t);
                memcpy(nk + off, c->k16 + c->kv_off[l], keep);
                memcpy(nv + off, c->v16 + c->kv_off[l], keep);
            }
            c->kv_off[l] = off;
            off += row * (size_t)cap;
        }
        if (c->k16) {
            mh_free_lazy(c->k16, c->kv_bytes);
            mh_free_lazy(c->v16, c->kv_bytes);
        }
        c->k16 = nk;
        c->v16 = nv;
        c->kv_cap = cap;
        c->kv_bytes = want;
        return 0;
    }
    size_t want = kv_bytes_at(c, cap);
    float *nk = mh_alloc_lazy(want), *nv = mh_alloc_lazy(want);
    if (!nk || !nv) { mh_free_lazy(nk, want); mh_free_lazy(nv, want); return -1; }
    if (c->k_cache) {
        size_t old = 0;
        for (int l = 0; l < c->n_layer; l++) {
            size_t row = (size_t)c->kvw[l];
            size_t keep = row * (size_t)c->kv_cap * sizeof(float);
            memcpy(nk + old, c->k_cache + c->kv_off[l], keep);
            memcpy(nv + old, c->v_cache + c->kv_off[l], keep);
            old += row * (size_t)cap;
        }
        mh_free_lazy(c->k_cache, c->kv_bytes);
        mh_free_lazy(c->v_cache, c->kv_bytes);
    }
    size_t off = 0;
    for (int l = 0; l < c->n_layer; l++) {
        c->kv_off[l] = off;
        off += (size_t)c->kvw[l] * (size_t)cap;
    }
    c->k_cache = nk;
    c->v_cache = nv;
    c->kv_cap = cap;
    c->kv_bytes = want;
    return 0;
}

static int mla_grow(mh_ctx *c, int cap)
{
    const mh_model *m = c->m;
    const size_t nl = (size_t)c->n_layer;
    const size_t kl = m->g.kv_lora, rd = m->g.rope_dim;
    size_t want_c = sizeof(float) * nl * (size_t)cap * kl;
    size_t want_p = sizeof(float) * nl * (size_t)cap * rd;
    float *nc = mh_alloc_lazy(want_c), *np = mh_alloc_lazy(want_p);
    if (!nc || !np) { mh_free_lazy(nc, want_c); mh_free_lazy(np, want_p); return -1; }
    if (c->mla_c) {
        for (size_t l = 0; l < nl; l++) {
            size_t keep_c = (size_t)c->kv_cap * kl * sizeof(float);
            size_t keep_p = (size_t)c->kv_cap * rd * sizeof(float);
            memcpy(nc + l * (size_t)cap * kl, c->mla_c + l * (size_t)c->kv_cap * kl, keep_c);
            memcpy(np + l * (size_t)cap * rd, c->mla_kpe + l * (size_t)c->kv_cap * rd, keep_p);
        }
        mh_free_lazy(c->mla_c, c->mla_c_bytes);
        mh_free_lazy(c->mla_kpe, c->mla_kpe_bytes);
    }
    c->mla_c = nc;
    c->mla_kpe = np;
    c->mla_c_bytes = want_c;
    c->mla_kpe_bytes = want_p;
    c->kv_cap = cap;
    return 0;
}

/* the same growth, with one int8 row and one float scale per position in place
 * of a float row. The rope key stays float. */
static int mla_grow_q8(mh_ctx *c, int cap)
{
    const mh_model *m = c->m;
    const size_t nl = (size_t)c->n_layer;
    const size_t kl = m->g.kv_lora, rd = m->g.rope_dim;
    const size_t ng = kl / MH_KVQ_GROUP;
    size_t want_q = nl * (size_t)cap * kl;
    size_t want_s = sizeof(float) * nl * (size_t)cap * ng;
    size_t want_p = sizeof(float) * nl * (size_t)cap * rd;
    int8_t *nq = mh_alloc_lazy(want_q);
    float *ns = mh_alloc_lazy(want_s);
    float *np = mh_alloc_lazy(want_p);
    if (!nq || !ns || !np) {
        mh_free_lazy(nq, want_q);
        mh_free_lazy(ns, want_s);
        mh_free_lazy(np, want_p);
        return -1;
    }
    if (c->mla_cq) {
        for (size_t l = 0; l < nl; l++) {
            memcpy(nq + l * (size_t)cap * kl, c->mla_cq + l * (size_t)c->kv_cap * kl,
                   (size_t)c->kv_cap * kl);
            memcpy(ns + l * (size_t)cap * ng, c->mla_cs + l * (size_t)c->kv_cap * ng,
                   sizeof(float) * (size_t)c->kv_cap * ng);
            memcpy(np + l * (size_t)cap * rd, c->mla_kpe + l * (size_t)c->kv_cap * rd,
                   sizeof(float) * (size_t)c->kv_cap * rd);
        }
        mh_free_lazy(c->mla_cq, c->mla_c_bytes);
        mh_free_lazy(c->mla_cs, c->mla_cs_bytes);
        mh_free_lazy(c->mla_kpe, c->mla_kpe_bytes);
    }
    c->mla_cq = nq;
    c->mla_cs = ns;
    c->mla_kpe = np;
    c->mla_c_bytes = want_q;
    c->mla_cs_bytes = want_s;
    c->mla_kpe_bytes = want_p;
    c->kv_cap = cap;
    return 0;
}

int fwd_kv_need(mh_ctx *c, int pos)
{
    if (pos < c->kv_cap) return 0;
    if (pos >= c->n_ctx) return -1;

    /* The k/v cache comes out of the one memory plan. It may take 60% of what is
     * free right now, but never more than the plan has left after the resident
     * weights and the block cache. MH_KV_ALLOW_MB pins it lower, to test the
     * stop without filling the machine first. */
    size_t allowed = mh_mem_plan_kv_allowed();
    const char *pin = getenv("MH_KV_ALLOW_MB");
    int pinned = pin && atol(pin) > 0;
    if (pinned) {
        size_t p = (size_t)atol(pin) << 20;
        if (p < allowed) allowed = p;
    }
    if (allowed == 0) {
        MH_ERR("the memory plan leaves nothing for the k/v cache at token %d", pos);
        return -1;
    }

    int cap = c->kv_cap > 0 ? c->kv_cap * 2 : 256;
    while (cap <= pos) {
        if (cap > c->n_ctx / 2) { cap = c->n_ctx; break; }
        cap *= 2;
    }
    if (cap > c->n_ctx) cap = c->n_ctx;

    /* the old rows stay mapped while the new ones are copied, so the peak is
     * both of them together. Growing past the ceiling is what fills the
     * machine, so the check below counts the peak, not the new size. */
    size_t held = c->kv_q8 ? (c->mla_c_bytes + c->mla_cs_bytes + c->mla_kpe_bytes)
                           : (c->m->is_mla ? (c->mla_c_bytes + c->mla_kpe_bytes)
                                          : 2 * c->kv_bytes);
    /* Every term below is built from file metadata. Bound the inputs so the
     * products cannot wrap size_t: a wrapped size would pass the fit test and
     * leave the layer code writing past a cache that is too small. */
    if (c->n_layer <= 0 || c->n_layer > 1024 || cap <= 0 || cap > (1 << 22) ||
        c->m->g.kv_lora > (1u << 20) || c->m->g.rope_dim > (1u << 20)) {
        MH_ERR("the k/v cache sizes in this file are out of range");
        return -1;
    }
    for (;;) {
        /* both rows count: the k row and the v row are the same size */
        size_t want;
        if (c->kv_q8) {
            const mh_model *m = c->m;
            want = (size_t)c->n_layer * (size_t)cap *
                   ((size_t)m->g.kv_lora +
                    (size_t)(m->g.kv_lora / MH_KVQ_GROUP) * sizeof(float)) +
                   sizeof(float) * (size_t)c->n_layer * (size_t)cap * m->g.rope_dim;
        } else if (c->m->is_mla) {
            const mh_model *m = c->m;
            want = sizeof(float) * (size_t)c->n_layer * (size_t)cap *
                   (m->g.kv_lora + m->g.rope_dim);
        } else {
            want = 2 * kv_bytes_at(c, cap);
        }
        /* written as a subtraction: want + held can wrap on a huge metadata set */
        if (cap > pos && held <= allowed && want <= allowed - held) break;
        if (cap <= pos + 1) {
            MH_ERR("the k/v cache would need %.1f MiB for token %d plus %.1f MiB still "
                   "held, over the %.1f MiB ceiling (%s); stopping here",
                   (double)want / 1048576.0, pos, (double)held / 1048576.0,
                   (double)allowed / 1048576.0,
                   pinned ? "MH_KV_ALLOW_MB"
                          : "the memory plan: 85% of free, less the weights and block cache");
            return -1;
        }
        cap = pos + 1 + (cap - pos - 1) / 2;         /* ask for less */
    }
    if (c->kv_q8) return mla_grow_q8(c, cap);
    return c->m->is_mla ? mla_grow(c, cap) : kv_grow(c, cap);
}

static void batch_free(mh_ctx *c)
{
    free(c->xb_b); free(c->hn_b); free(c->q_b); free(c->kb_b); free(c->vb_b);
    free(c->ao_b); free(c->gate_b); free(c->up_b); free(c->act_b);
    free(c->logits_b);
    c->xb_b = c->hn_b = c->q_b = c->kb_b = c->vb_b = NULL;
    c->ao_b = c->gate_b = c->up_b = c->act_b = NULL;
    c->logits_b = NULL;
}

int fwd_set_batch(mh_ctx *c, int n)
{
    if (n < 1) n = 1;
    if (n > MH_BATCH_MAX) n = MH_BATCH_MAX;
    if (c->xb_b && n == c->bat) return 0;
    batch_free(c);
    size_t bd = sizeof(float) * (size_t)c->bat_dim * (size_t)n;
    size_t ld = sizeof(float) * (size_t)n * (size_t)c->n_vocab;
    c->xb_b = mh_alloc(bd); c->hn_b = mh_alloc(bd); c->q_b = mh_alloc(bd);
    c->kb_b = mh_alloc(bd); c->vb_b = mh_alloc(bd); c->ao_b = mh_alloc(bd);
    c->gate_b = mh_alloc(bd); c->up_b = mh_alloc(bd); c->act_b = mh_alloc(bd);
    c->logits_b = mh_alloc(ld);
    if (!c->xb_b || !c->hn_b || !c->q_b || !c->kb_b || !c->vb_b || !c->ao_b ||
        !c->gate_b || !c->up_b || !c->act_b || !c->logits_b) {
        batch_free(c);
        c->bat = 1;
        return -1;
    }
    c->bat = n;
    c->scratch_bytes += (uint64_t)(bd * 9 + ld);
    return 0;
}

void fwd_free(mh_ctx *c)
{
    mh_free_lazy(c->k_cache, c->kv_bytes);
    mh_free_lazy(c->v_cache, c->kv_bytes);
    mh_free_lazy(c->k16, c->kv_bytes);
    mh_free_lazy(c->v16, c->kv_bytes);
    mh_free(c->kvrow);
    free(c->kv_off);
    free(c->kvw);
    free(c->post_attn); free(c->post_ffw); free(c->post_ple);
    free(c->ple_norm_w); free(c->ple); free(c->ple_tok); free(c->ple_proj);
    free(c->ple_g);
    free(c->layer_scale);
    free(c->lfm_bc); free(c->lfm_bx); free(c->lfm_cy);
    free(c->conv_bx); free(c->conv_pos); free(c->conv_n);
    free(c->norm_attn); free(c->norm_ffn); free(c->norm_out);
    free(c->bias_q); free(c->bias_k); free(c->bias_v);
    free(c->q_norm); free(c->k_norm);
    mh_free_lazy(c->mla_c, c->mla_c_bytes);
    mh_free_lazy(c->mla_cq, c->mla_c_bytes);
    mh_free_lazy(c->mla_cs, c->mla_cs_bytes);
    mh_free_lazy(c->mla_kpe, c->mla_kpe_bytes);
    free(c->mla_norm);
    free(c->qpe);
    free(c->mla_u); free(c->mla_lat); free(c->mla_w);
    free(c->mla_ub); free(c->mla_wb);
    free(c->mla_deq); free(c->mla_wh); free(c->att_h);
    free(c->moe_g); free(c->moe_w); free(c->moe_ge); free(c->moe_ue);
    free(c->moe_ae); free(c->moe_de);
    free(c->moe_d2); free(c->moe_sg); free(c->moe_su); free(c->moe_sa); free(c->moe_sd);
    free(c->moe_bias); free(c->moe_used); free(c->moe_choice);
    free(c->moe_bg); free(c->moe_bw); free(c->moe_bsel); free(c->moe_bacc);
    free(c->moe_bge); free(c->moe_bue); free(c->moe_bae); free(c->moe_bout);
    free(c->moe_bsg); free(c->moe_bsu); free(c->moe_bsa); free(c->moe_bsd);
    free(c->moe_bxs); free(c->moe_bys); free(c->moe_bwt); free(c->moe_brow);
    free(c->xb); free(c->hn); free(c->q); free(c->kb); free(c->vb);
    free(c->ao); free(c->gate); free(c->up); free(c->act); free(c->logits);
    free(c->att);
    batch_free(c);
    memset(c, 0, sizeof *c);
}
