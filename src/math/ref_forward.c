/* ref_forward.c - the whole forward pass in double precision, on resident float
 * weights. This is the truth the streaming fast path is checked against: the
 * llama block, the latent attention of deepseek2, and its routed experts. */
#include "math/ref_forward.h"

#include <math.h>

#include "core/core.h"

static double dot(const float *a, const double *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

static double dotd(const double *a, const double *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void rmsnorm(double *out, const double *x, const float *w, int n, double eps)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    double scale = 1.0 / sqrt(sum / (double)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * (double)w[i];
}

/* rotate adjacent (2i, 2i+1) pairs: what deepseek2's latent attention asks
 * for. The model's own code de-interleaves the rope part, turns half-split
 * pairs and keeps q and k permuted alike; the permutation cancels in the dot
 * product, so the open-code result is this one. */
static void rope_pairs_d(double *v, int n, double pos, double theta)
{
    for (int i = 0; i < n / 2; i++) {
        double freq = pow(theta, -2.0 * (double)i / (double)n);
        double ang = pos * freq;
        double c = cos(ang), sn = sin(ang);
        double x0 = v[2 * i], x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * sn;
        v[2 * i + 1] = x0 * sn + x1 * c;
    }
}

/* rotate (i, i + n/2) pairs, the layout the other models here use */
static void rope_d(double *v, int n, double pos, double theta)
{
    for (int i = 0; i < n / 2; i++) {
        double freq = pow(theta, -2.0 * (double)i / (double)n);
        double ang = pos * freq;
        double c = cos(ang), sn = sin(ang);
        double x0 = v[i], x1 = v[i + n / 2];
        v[i] = x0 * c - x1 * sn;
        v[i + n / 2] = x0 * sn + x1 * c;
    }
}

/* a model that scales its positions divides them first; 0 means no scaling */
static double rope_pos(const mh_ref_model *m, int pos)
{
    return (double)pos / (m->rope_scale > 0.0 ? m->rope_scale : 1.0);
}

static void softmax_d(double *a, int n)
{
    double mx = -1e30;
    for (int i = 0; i < n; i++) if (a[i] > mx) mx = a[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { a[i] = exp(a[i] - mx); sum += a[i]; }
    for (int i = 0; i < n; i++) a[i] /= sum;
}

void mh_ref_state_init(mh_ref_state *s, const mh_ref_model *m, int n_ctx)
{
    s->n_ctx = n_ctx;
    s->g_kw = 0;
    s->c_bx = NULL;
    if (m->is_lfm3) {
        /* the conv history of every conv layer, keyed by position, so a token
         * that is run again drops its own old entry instead of shifting */
        const size_t n = (size_t)m->n_layer * (size_t)n_ctx * (size_t)m->n_embd;
        s->c_bx = mh_alloc(sizeof(double) * n);
        if (s->c_bx) memset(s->c_bx, 0, sizeof(double) * n);
    }
    if (m->is_gemma) {
        /* the rows belong to the layer that computes the k/v, so the state holds
         * every layer of the file, not just the one resident in the slot */
        const int L = m->n_layer_file > 0 ? m->n_layer_file : m->n_layer;
        s->g_kw = m->n_head_kv * m->hd;
        const size_t n = (size_t)L * (size_t)n_ctx * (size_t)s->g_kw;
        s->g_k = mh_alloc(sizeof(double) * n);
        s->g_v = mh_alloc(sizeof(double) * n);
        if (s->g_k) memset(s->g_k, 0, sizeof(double) * n);
        if (s->g_v) memset(s->g_v, 0, sizeof(double) * n);
        s->k = s->v = s->lat = s->kpe = NULL;
        return;
    }
    s->g_k = s->g_v = NULL;
    const size_t rows = (size_t)m->n_layer * (size_t)n_ctx;
    if (m->is_mla) {
        s->lat = mh_alloc(sizeof(double) * rows * (size_t)m->kv_lora);
        s->kpe = mh_alloc(sizeof(double) * rows * (size_t)m->rd);
        s->k = s->v = NULL;
    } else {
        size_t n = rows * (size_t)m->n_head_kv * (size_t)m->hd;
        s->k = mh_alloc(sizeof(double) * n);
        s->v = mh_alloc(sizeof(double) * n);
        s->lat = s->kpe = NULL;
    }
}

void mh_ref_state_free(mh_ref_state *s)
{
    free(s->c_bx);
    free(s->k);
    free(s->v);
    free(s->lat);
    free(s->kpe);
    free(s->g_k);
    free(s->g_v);
    memset(s, 0, sizeof *s);
}

/* latent attention: one compressed row per position instead of k and v heads */
static void ref_mla(const mh_ref_model *m, mh_ref_state *s, int l, int pos,
                    const double *h, double *ao, double *q, double *lat,
                    double *u, double *wsum, double *qrope, double *att)
{
    const int ne = m->n_embd, nh = m->n_head, kl = m->kv_lora, rd = m->rd, vm = m->v_mla;
    const int km = m->k_mla, nope = km - rd;

    for (int r = 0; r < nh * km; r++) q[r] = dot(m->wq[l] + (size_t)r * ne, h, ne);
    for (int r = 0; r < kl + rd; r++) lat[r] = dot(m->kv_a[l] + (size_t)r * ne, h, ne);

    /* the cache keeps the normed latent and the rope key of this position */
    double *lc = s->lat + ((size_t)l * s->n_ctx + pos) * (size_t)kl;
    double *kp = s->kpe + ((size_t)l * s->n_ctx + pos) * (size_t)rd;
    rmsnorm(lc, lat, m->kv_a_norm[l], kl, m->eps);
    memcpy(kp, lat + kl, sizeof(double) * (size_t)rd);
    rope_pairs_d(kp, rd, rope_pos(m, pos), m->theta);

    for (int hh = 0; hh < nh; hh++)
        memcpy(qrope + (size_t)hh * rd, q + (size_t)hh * km + nope, sizeof(double) * (size_t)rd);
    for (int hh = 0; hh < nh; hh++)
        rope_pairs_d(qrope + (size_t)hh * rd, rd, rope_pos(m, pos), m->theta);

    const double scale = 1.0 / sqrt((double)km);
    for (int hh = 0; hh < nh; hh++) {
        /* u[m] = row m of this head's k_b slab . q_nope: the rows of a head are
         * one contiguous slab, exactly what the fast path slices out */
        for (int r = 0; r < kl; r++)
            u[r] = dot(m->kb[l] + (size_t)(hh * kl + r) * nope, q + (size_t)hh * km, nope);
        const double *qh = qrope + (size_t)hh * rd;
        for (int t = 0; t <= pos; t++) {
            const double *ct = s->lat + ((size_t)l * s->n_ctx + t) * (size_t)kl;
            const double *kt = s->kpe + ((size_t)l * s->n_ctx + t) * (size_t)rd;
            att[t] = (dotd(u, ct, kl) + dotd(qh, kt, rd)) * scale;
        }
        softmax_d(att, pos + 1);
        for (int i = 0; i < kl; i++) wsum[i] = 0.0;
        for (int t = 0; t <= pos; t++) {
            const double *ct = s->lat + ((size_t)l * s->n_ctx + t) * (size_t)kl;
            for (int i = 0; i < kl; i++) wsum[i] += att[t] * ct[i];
        }
        for (int r = 0; r < vm; r++)
            ao[(size_t)hh * vm + r] = dot(m->vb[l] + (size_t)(hh * vm + r) * kl, wsum, kl);
    }
}

/* the routed feed forward: a router picks K of E experts, and a group of shared
 * experts always runs. Same order as the fast path, down to the tie break. */
static void ref_moe(const mh_ref_model *m, int l, const double *h, double *de,
                    double *ge, double *ue, double *act, double *d2,
                    double *sg, double *su, double *sa, double *sd, double *sc,
                    double *choice, int *sel, unsigned char *used)
{
    const int ne = m->n_embd, E = m->n_expert, K = m->n_used, fe = m->n_ff_exp;
    const int nsh = fe * m->n_shared;

    for (int e = 0; e < E; e++) sc[e] = dot(m->gate_inp[l] + (size_t)e * ne, h, ne);
    if (m->gating == 1.0) softmax_d(sc, E);
    else for (int e = 0; e < E; e++) sc[e] = 1.0 / (1.0 + exp(-sc[e]));
    for (int e = 0; e < E; e++)
        choice[e] = sc[e] + (m->gate_inp_bias && m->gate_inp_bias[l]
                             ? (double)m->gate_inp_bias[l][e] : 0.0);

    memset(used, 0, (size_t)E);
    for (int k = 0; k < K; k++) {
        int best = -1;
        double bv = -1e30;
        for (int e = 0; e < E; e++)
            if (!used[e] && choice[e] > bv) { bv = choice[e]; best = e; }
        if (best < 0) break;
        used[best] = 1;
        sel[k] = best;
    }
    double sum = 0.0;
    for (int k = 0; k < K; k++) sum += sc[sel[k]];
    for (int k = 0; k < K; k++) {
        double w = sc[sel[k]];
        if (m->expert_norm && sum > 0.0) w /= sum;
        if (m->expert_scale > 0.0) w *= m->expert_scale;
        const int e = sel[k];
        for (int r = 0; r < fe; r++) {
            ge[r] = dot(m->gate_exps[l] + ((size_t)e * fe + r) * ne, h, ne);
            ue[r] = dot(m->up_exps[l] + ((size_t)e * fe + r) * ne, h, ne);
        }
        for (int r = 0; r < fe; r++) {
            double g = ge[r];
            act[r] = (g / (1.0 + exp(-g))) * ue[r];
        }
        for (int r = 0; r < ne; r++)
            d2[r] = dot(m->down_exps[l] + ((size_t)e * ne + r) * fe, act, fe);
        for (int r = 0; r < ne; r++) de[r] += w * d2[r];
    }

    if (nsh > 0 && m->gate_sh && m->gate_sh[l]) {
        for (int r = 0; r < nsh; r++) {
            sg[r] = dot(m->gate_sh[l] + (size_t)r * ne, h, ne);
            su[r] = dot(m->up_sh[l] + (size_t)r * ne, h, ne);
        }
        for (int r = 0; r < nsh; r++) {
            double g = sg[r];
            sa[r] = (g / (1.0 + exp(-g))) * su[r];
        }
        for (int r = 0; r < ne; r++) sd[r] = dot(m->down_sh[l] + (size_t)r * nsh, sa, nsh);
        for (int r = 0; r < ne; r++) de[r] += sd[r];
    }
}

/* the buffers one layer works in; a whole sequence shares one set, so the
 * caller can keep the residual rows and give the reference one layer at a
 * time instead of the whole model at once */
typedef struct {
    double *x, *h, *q, *kb, *vb, *att, *ao;
    double *gate, *up, *act, *lat, *u, *wsum, *qrope;
    double *sc, *choice, *de, *d2;
    int *sel;
    unsigned char *used;
} ref_scratch;

static void scratch_init(ref_scratch *w, const mh_ref_model *m, int n_ctx)
{
    const int ne = m->n_embd, hd = m->hd, nh = m->n_head;
    const int kl = m->kv_lora, rd = m->rd, vm = m->v_mla, km = m->k_mla;
    const int ff = m->n_ff;
    int max_dim = MH_MAX(ne, MH_MAX(MH_MAX(ff, MH_MAX(m->n_vocab, nh * hd)), nh * MH_MAX(km, vm)));
    max_dim = MH_MAX(max_dim, 3 * ne);   /* lfm3 in_proj writes B, C and X */
    max_dim = MH_MAX(max_dim, MH_MAX(kl + rd, MH_MAX(m->n_ff_exp * (m->n_shared ? m->n_shared : 1),
                                                     nh * MH_MAX(rd, kl))));
    memset(w, 0, sizeof *w);
    w->x = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->h = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->q = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->kb = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->vb = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->att = mh_alloc(sizeof(double) * (size_t)n_ctx);
    w->ao = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->gate = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->up = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->act = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->lat = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->u = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->wsum = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->qrope = mh_alloc(sizeof(double) * (size_t)max_dim);
    w->sc = mh_alloc(sizeof(double) * (size_t)MH_MAX(m->n_expert, 1));
    w->choice = mh_alloc(sizeof(double) * (size_t)MH_MAX(m->n_expert, 1));
    w->de = mh_alloc(sizeof(double) * (size_t)ne);
    w->d2 = mh_alloc(sizeof(double) * (size_t)ne);
    w->sel = mh_alloc(sizeof(int) * (size_t)MH_MAX(m->n_used, 1));
    w->used = mh_alloc((size_t)MH_MAX(m->n_expert, 1));
}

static void scratch_free(ref_scratch *w)
{
    mh_free(w->x); mh_free(w->h); mh_free(w->q); mh_free(w->kb); mh_free(w->vb);
    mh_free(w->att); mh_free(w->ao); mh_free(w->gate); mh_free(w->up);
    mh_free(w->act); mh_free(w->lat); mh_free(w->u); mh_free(w->wsum);
    mh_free(w->qrope); mh_free(w->sc); mh_free(w->choice); mh_free(w->de);
    mh_free(w->d2); mh_free(w->sel); mh_free(w->used);
    memset(w, 0, sizeof *w);
}

/* rope with only the first `pairs` pairs turning: the partial rope of an lfm3
 * global layer. The windowed layers turn every pair. */
static void rope_n(double *v, int n_head, int hd, int pairs, double pos, double theta)
{
    const int half = hd / 2;
    for (int h = 0; h < n_head; h++) {
        double *x = v + (size_t)h * (size_t)hd;
        for (int j = 0; j < pairs; j++) {
            const double f = pow(theta, -2.0 * (double)j / (double)hd);
            const double a = pos * f;
            const double c = cos(a), s = sin(a);
            const double x0 = x[j], x1 = x[j + half];
            x[j] = x0 * c - x1 * s;
            x[j + half] = x0 * s + x1 * c;
        }
    }
}

/* one lfm3 layer: a gated short convolution or a gated attention block, then
 * the dense feed forward, with a sandwich norm on both outputs. The order is
 * the one in fwd_lfm.c and src/models/lfm3.cpp. */
static void ref_lfm_layer(const mh_ref_model *m, mh_ref_state *s, int l, int pos,
                          ref_scratch *w)
{
    const int ne = m->n_embd, nh = m->n_head, hd = m->hd, K = m->ck, ff = m->n_ff;
    double *x = w->x, *h = w->h, *q = w->q, *kb = w->kb, *vb = w->vb;
    double *att = w->att, *ao = w->ao;

    rmsnorm(h, x, m->attn_norm[l], ne, m->eps);

    if (m->lfm_conv[l]) {
        /* in_proj gives one row of 3 * ne per token: B, then C, then X */
        double *bc = w->lat, *cy = w->up;
        for (int r = 0; r < 3 * ne; r++) bc[r] = dot(m->w_in[l] + (size_t)r * ne, h, ne);
        double *bx = s->c_bx + ((size_t)l * (size_t)s->n_ctx + (size_t)pos) * (size_t)ne;
        for (int d = 0; d < ne; d++) bx[d] = bc[d] * bc[2 * ne + d];
        for (int d = 0; d < ne; d++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                const int t = pos - (K - 1) + k;
                if (t < 0) continue;
                acc += (double)m->w_ck[l][(size_t)d * (size_t)K + (size_t)k] *
                       s->c_bx[((size_t)l * (size_t)s->n_ctx + (size_t)t) * (size_t)ne + d];
            }
            cy[d] = bc[ne + d] * acc;      /* C gates the convolution */
        }
        for (int r = 0; r < ne; r++) ao[r] = dot(m->w_co[l] + (size_t)r * ne, cy, ne);
        rmsnorm(ao, ao, m->post_a[l], ne, m->eps);
        for (int i = 0; i < ne; i++) x[i] += ao[i];
    } else {
        const int nkv = m->lfm_nkv[l], kw = nkv * hd, kwr = m->n_head_kv * hd;
        const int group = nh / nkv;
        const int window = (m->lfm_swa && l < m->lfm_nswa && m->lfm_swa[l]) ? m->lfm_win : 0;
        const int pairs = window ? hd / 2 : (m->rot_pairs > 0 ? m->rot_pairs : hd / 2);
        const double theta = m->theta_l ? (double)m->theta_l[l] : m->theta;

        for (int r = 0; r < nh * hd; r++) q[r] = dot(m->wq[l] + (size_t)r * ne, h, ne);
        for (int r = 0; r < kw; r++) kb[r] = dot(m->wk[l] + (size_t)r * ne, h, ne);
        for (int r = 0; r < kw; r++) vb[r] = dot(m->wv[l] + (size_t)r * ne, h, ne);
        for (int hh = 0; hh < nh; hh++) {
            double *v = q + (size_t)hh * hd, sum = 0.0;
            for (int i = 0; i < hd; i++) sum += v[i] * v[i];
            const double sc = 1.0 / sqrt(sum / (double)hd + m->eps);
            for (int i = 0; i < hd; i++) v[i] = v[i] * sc * (double)m->q_norm[l][i];
        }
        for (int hh = 0; hh < nkv; hh++) {
            double *v = kb + (size_t)hh * hd, sum = 0.0;
            for (int i = 0; i < hd; i++) sum += v[i] * v[i];
            const double sc = 1.0 / sqrt(sum / (double)hd + m->eps);
            for (int i = 0; i < hd; i++) v[i] = v[i] * sc * (double)m->k_norm[l][i];
        }
        rope_n(q, nh, hd, pairs, rope_pos(m, pos), theta);
        rope_n(kb, nkv, hd, pairs, rope_pos(m, pos), theta);

        double *kc = s->k + ((size_t)l * s->n_ctx + pos) * (size_t)kwr;
        double *vc = s->v + ((size_t)l * s->n_ctx + pos) * (size_t)kwr;
        memcpy(kc, kb, sizeof(double) * (size_t)kw);
        memcpy(vc, vb, sizeof(double) * (size_t)kw);

        const double scale = 1.0 / sqrt((double)hd);
        const int t0 = window > 0 && pos + 1 > window ? pos + 1 - window : 0;
        for (int g = 0; g < nkv; g++) {
            const double *krow = s->k + ((size_t)l * s->n_ctx) * (size_t)kwr + (size_t)g * hd;
            const double *vrow = s->v + ((size_t)l * s->n_ctx) * (size_t)kwr + (size_t)g * hd;
            for (int j = 0; j < group; j++) {
                const int hh = g * group + j;
                const double *qh = q + (size_t)hh * hd;
                for (int t = t0; t <= pos; t++)
                    att[t] = dotd(qh, krow + (size_t)t * (size_t)kwr, hd) * scale;
                softmax_d(att + t0, pos + 1 - t0);
                double *out = ao + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) out[i] = 0.0;
                for (int t = t0; t <= pos; t++)
                    for (int i = 0; i < hd; i++)
                        out[i] += att[t] * vrow[(size_t)t * (size_t)kwr + i];
                /* one sigmoid gate per head, on the output of that head */
                const double gv = 1.0 / (1.0 + exp(-dot(m->w_ag[l] + (size_t)hh * ne, h, ne)));
                for (int i = 0; i < hd; i++) out[i] *= gv;
            }
        }
        for (int r = 0; r < ne; r++)
            h[r] = dot(m->wo[l] + (size_t)r * (size_t)(nh * hd), ao, nh * hd);
        rmsnorm(h, h, m->post_a[l], ne, m->eps);
        for (int i = 0; i < ne; i++) x[i] += h[i];
    }

    rmsnorm(h, x, m->norm_ffn[l], ne, m->eps);
    for (int r = 0; r < ff; r++) w->gate[r] = dot(m->w1[l] + (size_t)r * ne, h, ne);
    for (int r = 0; r < ff; r++) w->up[r] = dot(m->w3[l] + (size_t)r * ne, h, ne);
    for (int i = 0; i < ff; i++) {
        const double g = w->gate[i];
        w->act[i] = (g / (1.0 + exp(-g))) * w->up[i];
    }
    for (int r = 0; r < ne; r++) h[r] = dot(m->w2[l] + (size_t)r * ff, w->act, ff);
    rmsnorm(h, h, m->post_f[l], ne, m->eps);
    for (int i = 0; i < ne; i++) x[i] += h[i];
}

/* one layer: the residual row goes in and comes out through w->x */
static void ref_layer(const mh_ref_model *m, mh_ref_state *s, int l, int pos, ref_scratch *w)
{
    if (m->is_lfm3) { ref_lfm_layer(m, s, l, pos, w); return; }
    const int ne = m->n_embd, hd = m->hd, nh = m->n_head, nkv = m->n_head_kv;
    const int ff = m->n_ff, vm = m->v_mla;
    double *x = w->x, *h = w->h;
    double *q = w->q, *kb = w->kb, *vb = w->vb, *att = w->att, *ao = w->ao;
    double *lat = w->lat, *u = w->u, *wsum = w->wsum, *qrope = w->qrope;

    {
        rmsnorm(h, x, m->attn_norm[l], ne, m->eps);

        if (m->is_mla) {
            ref_mla(m, s, l, pos, h, ao, q, lat, u, wsum, qrope, att);
        } else {
            for (int r = 0; r < ne; r++) q[r] = dot(m->wq[l] + (size_t)r * ne, h, ne);
            int kvw = nkv * hd;
            for (int r = 0; r < kvw; r++) kb[r] = dot(m->wk[l] + (size_t)r * ne, h, ne);
            for (int r = 0; r < kvw; r++) vb[r] = dot(m->wv[l] + (size_t)r * ne, h, ne);

            /* qwen2 style bias, added before the qk norm and the rope */
            if (m->bq) {
                for (int r = 0; r < nh * hd; r++) q[r] += (double)m->bq[l][r];
                for (int r = 0; r < kvw; r++) kb[r] += (double)m->bk[l][r];
                for (int r = 0; r < kvw; r++) vb[r] += (double)m->bv[l][r];
            }

            /* per head qk norm, before rope: qwen3 and qwen3vl ask for it */
            if (m->q_norm) {
                for (int hh = 0; hh < nh; hh++) {
                    double *v = q + (size_t)hh * hd;
                    double sum = 0.0;
                    for (int i = 0; i < hd; i++) sum += v[i] * v[i];
                    double scn = 1.0 / sqrt(sum / (double)hd + m->eps);
                    for (int i = 0; i < hd; i++) v[i] = v[i] * scn * (double)m->q_norm[l][i];
                }
                for (int hh = 0; hh < nkv; hh++) {
                    double *v = kb + (size_t)hh * hd;
                    double sum = 0.0;
                    for (int i = 0; i < hd; i++) sum += v[i] * v[i];
                    double scn = 1.0 / sqrt(sum / (double)hd + m->eps);
                    for (int i = 0; i < hd; i++) v[i] = v[i] * scn * (double)m->k_norm[l][i];
                }
            }

            for (int hh = 0; hh < nh + nkv; hh++) {
                double *v = (hh < nh) ? q + (size_t)hh * hd : kb + (size_t)(hh - nh) * hd;
                if (m->rope_adj) rope_pairs_d(v, hd, rope_pos(m, pos), m->theta);
                else rope_d(v, hd, rope_pos(m, pos), m->theta);
            }

            double *kc = s->k + ((size_t)l * s->n_ctx + pos) * kvw;
            double *vc = s->v + ((size_t)l * s->n_ctx + pos) * kvw;
            memcpy(kc, kb, sizeof(double) * (size_t)kvw);
            memcpy(vc, vb, sizeof(double) * (size_t)kvw);

            double scale = 1.0 / sqrt((double)hd);
            for (int hh = 0; hh < nh; hh++) {
                const double *qh = q + (size_t)hh * hd;
                int kvh = hh * nkv / nh;
                for (int t = 0; t <= pos; t++) {
                    const double *kt = s->k + ((size_t)l * s->n_ctx + t) * kvw + (size_t)kvh * hd;
                    att[t] = dotd(qh, kt, hd) * scale;
                }
                softmax_d(att, pos + 1);
                double *out = ao + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) out[i] = 0.0;
                for (int t = 0; t <= pos; t++) {
                    const double *vt = s->v + ((size_t)l * s->n_ctx + t) * kvw + (size_t)kvh * hd;
                    for (int i = 0; i < hd; i++) out[i] += att[t] * vt[i];
                }
            }
        }

        const int aow = m->is_mla ? nh * vm : nh * hd;
        for (int r = 0; r < ne; r++) h[r] = dot(m->wo[l] + (size_t)r * aow, w->ao, aow);
        for (int i = 0; i < ne; i++) x[i] += h[i];

        rmsnorm(h, x, m->norm_ffn[l], ne, m->eps);
        if (m->is_moe && m->base_layer + l >= m->n_dense) {
            for (int i = 0; i < ne; i++) w->de[i] = 0.0;
            ref_moe(m, l, h, w->de, w->gate, w->up, w->act, w->d2, w->gate, w->up,
                    w->act, w->d2, w->sc, w->choice, w->sel, w->used);
            for (int i = 0; i < ne; i++) x[i] += w->de[i];
        } else {
            for (int r = 0; r < ff; r++) w->gate[r] = dot(m->w1[l] + (size_t)r * ne, h, ne);
            for (int r = 0; r < ff; r++) w->up[r] = dot(m->w3[l] + (size_t)r * ne, h, ne);
            for (int i = 0; i < ff; i++) {
                double g = w->gate[i];
                w->act[i] = (g / (1.0 + exp(-g))) * w->up[i];
            }
            for (int r = 0; r < ne; r++) h[r] = dot(m->w2[l] + (size_t)r * ff, w->act, ff);
            for (int i = 0; i < ne; i++) x[i] += h[i];
        }
    }
}

/* gelu, the tanh form the gemma block uses */
static double gelu_d(double x)
{
    const double k = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

void mh_ref_ple_row(int n_embd, double eps, int n_layer, int ple_dim, const float *norm,
                    const float *proj, const float *tok, double *out)
{
    const double psc = 1.0 / sqrt((double)n_embd);
    const double tsc = sqrt((double)ple_dim);
    const double isc = 0.7071067811865476;   /* 2^-0.5 */
    for (int l = 0; l < n_layer; l++) {
        const size_t off = (size_t)l * (size_t)ple_dim;
        double *row = out + off;
        double sum = 0.0;
        for (int j = 0; j < ple_dim; j++) {
            row[j] = (double)proj[off + j] * psc;
            sum += row[j] * row[j];
        }
        const double sc = 1.0 / sqrt(sum / (double)ple_dim + eps);
        for (int j = 0; j < ple_dim; j++)
            row[j] = (row[j] * sc * (double)norm[j] + tsc * (double)tok[off + j]) * isc;
    }
}

/* one gemma 4 layer: every branch wrapped in a norm, gelu in the ffn, a v norm
 * without weights, unit attention scale, a window when the layer asks for it,
 * the k/v of an earlier layer when this one shares, and the gated per layer
 * input at the end */
static void ref_gemma_layer(const mh_ref_model *m, mh_ref_state *s, int l, int pos,
                            const double *ple, ref_scratch *w)
{
    const int ne = m->n_embd, nh = m->n_head, nkv = m->n_head_kv;
    /* slot 0 holds file layer base_layer, and the per layer arrays of the model
     * are indexed by that number, not by the slot */
    const int fl = m->base_layer + l;
    const int hd = m->hd_l ? m->hd_l[fl] : m->hd;
    const int ff = m->ff_l ? m->ff_l[fl] : m->n_ff;
    const int kw = nkv * hd, qw = nh * hd;
    const int src = m->kv_src ? m->kv_src[fl] : fl;
    const int own = (src == fl);
    const int window = (m->swa && fl < m->n_swa && m->swa[fl]) ? m->swa_window : 0;
    const double theta = m->theta_l ? (double)m->theta_l[fl] : m->theta;
    double *x = w->x, *h = w->h, *q = w->q, *kb = w->kb, *vb = w->vb;
    double *att = w->att, *ao = w->ao;

    rmsnorm(h, x, m->attn_norm[l], ne, m->eps);
    for (int r = 0; r < qw; r++) q[r] = dot(m->wq[l] + (size_t)r * ne, h, ne);
    if (own) {
        for (int r = 0; r < kw; r++) kb[r] = dot(m->wk[l] + (size_t)r * ne, h, ne);
        for (int r = 0; r < kw; r++) vb[r] = dot(m->wv[l] + (size_t)r * ne, h, ne);
        /* v goes through a norm that carries no weights */
        for (int hh = 0; hh < nkv; hh++) {
            double *vh = vb + (size_t)hh * hd, sum = 0.0;
            for (int i = 0; i < hd; i++) sum += vh[i] * vh[i];
            const double r = 1.0 / sqrt(sum / (double)hd + m->eps);
            for (int i = 0; i < hd; i++) vh[i] *= r;
        }
    }
    if (m->q_norm) {
        for (int hh = 0; hh < nh; hh++) {
            double *v = q + (size_t)hh * hd, sum = 0.0;
            for (int i = 0; i < hd; i++) sum += v[i] * v[i];
            const double sc = 1.0 / sqrt(sum / (double)hd + m->eps);
            for (int i = 0; i < hd; i++) v[i] = v[i] * sc * (double)m->q_norm[l][i];
        }
        if (own && m->k_norm && m->k_norm[l]) {
            for (int hh = 0; hh < nkv; hh++) {
                double *v = kb + (size_t)hh * hd, sum = 0.0;
                for (int i = 0; i < hd; i++) sum += v[i] * v[i];
                const double sc = 1.0 / sqrt(sum / (double)hd + m->eps);
                for (int i = 0; i < hd; i++) v[i] = v[i] * sc * (double)m->k_norm[l][i];
            }
        }
    }
    {
        const double rp = rope_pos(m, pos);
        for (int hh = 0; hh < nh; hh++) rope_d(q + (size_t)hh * hd, hd, rp, theta);
        if (own)
            for (int hh = 0; hh < nkv; hh++) rope_d(kb + (size_t)hh * hd, hd, rp, theta);
    }

    const size_t base = ((size_t)src * (size_t)s->n_ctx + (size_t)pos) * (size_t)s->g_kw;
    if (own) {
        memcpy(s->g_k + base, kb, sizeof(double) * (size_t)kw);
        memcpy(s->g_v + base, vb, sizeof(double) * (size_t)kw);
    }

    /* unit scale: the q and k norms already put every head at one size */
    const int t0 = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    for (int hh = 0; hh < nh; hh++) {
        const double *qh = q + (size_t)hh * hd;
        const int kvh = hh * nkv / nh;
        for (int t = t0; t <= pos; t++) {
            const double *kt = s->g_k + ((size_t)src * (size_t)s->n_ctx + (size_t)t) *
                               (size_t)s->g_kw + (size_t)kvh * hd;
            att[t] = dotd(qh, kt, hd);
        }
        softmax_d(att + t0, pos + 1 - t0);
        double *out = ao + (size_t)hh * hd;
        for (int i = 0; i < hd; i++) out[i] = 0.0;
        for (int t = t0; t <= pos; t++) {
            const double *vt = s->g_v + ((size_t)src * (size_t)s->n_ctx + (size_t)t) *
                               (size_t)s->g_kw + (size_t)kvh * hd;
            for (int i = 0; i < hd; i++) out[i] += att[t] * vt[i];
        }
    }

    for (int r = 0; r < ne; r++) h[r] = dot(m->wo[l] + (size_t)r * qw, ao, qw);
    rmsnorm(h, h, m->post_attn[l], ne, m->eps);
    for (int i = 0; i < ne; i++) x[i] += h[i];

    rmsnorm(h, x, m->norm_ffn[l], ne, m->eps);
    for (int r = 0; r < ff; r++) w->gate[r] = dot(m->w1[l] + (size_t)r * ne, h, ne);
    for (int r = 0; r < ff; r++) w->up[r] = dot(m->w3[l] + (size_t)r * ne, h, ne);
    for (int i = 0; i < ff; i++) w->act[i] = gelu_d(w->gate[i]) * w->up[i];
    for (int r = 0; r < ne; r++) h[r] = dot(m->w2[l] + (size_t)r * ff, w->act, ff);
    rmsnorm(h, h, m->post_ffw[l], ne, m->eps);
    for (int i = 0; i < ne; i++) x[i] += h[i];

    /* the layer state gates this token's per layer embedding, the result is
     * projected back to the model width, normed and added */
    if (ple && m->inp_gate && m->proj && m->post_ple) {
        const int pd = m->ple_dim;
        for (int r = 0; r < pd; r++) w->gate[r] = dot(m->inp_gate[l] + (size_t)r * ne, x, ne);
        for (int j = 0; j < pd; j++) w->gate[j] = gelu_d(w->gate[j]) * ple[j];
        for (int r = 0; r < ne; r++) h[r] = dot(m->proj[l] + (size_t)r * pd, w->gate, pd);
        rmsnorm(h, h, m->post_ple[l], ne, m->eps);
        for (int i = 0; i < ne; i++) x[i] += h[i];
    }

    const double sc = m->lscale ? (double)m->lscale[l] : 1.0;
    if (sc != 1.0)
        for (int i = 0; i < ne; i++) x[i] *= sc;
}

/* every position of one layer on one set of buffers: a windowed model is
 * checked over more positions than its window, and one scratch for the whole
 * run is the difference between a minute and a quarter of an hour */
void mh_ref_gemma_layer_rows(const mh_ref_model *m, mh_ref_state *s, int np,
                             double *rows, const double *ple, int ple_all)
{
    const int ne = m->n_embd;
    ref_scratch w;
    scratch_init(&w, m, s->n_ctx);
    for (int pos = 0; pos < np; pos++) {
        double *x = rows + (size_t)pos * (size_t)ne;
        /* `ple` already points at this layer's slice of position 0 */
        const double *slice = ple ? ple + (size_t)pos * (size_t)ple_all : NULL;
        memcpy(w.x, x, sizeof(double) * (size_t)ne);
        ref_gemma_layer(m, s, 0, pos, slice, &w);
        memcpy(x, w.x, sizeof(double) * (size_t)ne);
    }
    scratch_free(&w);
}

void mh_ref_forward(const mh_ref_model *m, mh_ref_state *s, int token, int pos, double *logits)
{
    const int ne = m->n_embd;
    ref_scratch w;
    scratch_init(&w, m, s->n_ctx);
    for (int i = 0; i < ne; i++) w.x[i] = (double)m->tok_embd[(size_t)token * ne + i];
    for (int l = 0; l < m->n_layer; l++) ref_layer(m, s, l, pos, &w);
    mh_ref_output_forward(m, w.x, logits);
    scratch_free(&w);
}

void mh_ref_layer_forward(const mh_ref_model *m, mh_ref_state *s, int l, int pos, double *x)
{
    ref_scratch w;
    scratch_init(&w, m, s->n_ctx);
    memcpy(w.x, x, sizeof(double) * (size_t)m->n_embd);
    ref_layer(m, s, l, pos, &w);
    memcpy(x, w.x, sizeof(double) * (size_t)m->n_embd);
    scratch_free(&w);
}

void mh_ref_output_forward(const mh_ref_model *m, const double *x, double *logits)
{
    const int ne = m->n_embd;
    double *h = mh_alloc(sizeof(double) * (size_t)MH_MAX(ne, m->n_vocab));
    rmsnorm(h, x, m->norm_out, ne, m->eps);
    for (int r = 0; r < m->n_vocab; r++) logits[r] = dot(m->output + (size_t)r * ne, h, ne);
    /* gemma caps the logits: the tail of the distribution is flat without it */
    if (m->logit_softcap > 0.0f) {
        const double cap = (double)m->logit_softcap;
        for (int r = 0; r < m->n_vocab; r++) logits[r] = cap * tanh(logits[r] / cap);
    }
    mh_free(h);
}
