/* vgemma4.c - the gemma4v vision tower.
 *
 * A patch conv with no bias, two axial position tables that are looked up and
 * added (no interpolation), 16 pre-norm blocks with separate q/k/v projections,
 * a per-head norm on q and k, a weightless norm on v, an axial 2D rope, and a
 * sandwich norm after each half block. Every matvec clamps its input and its
 * output between the limits the file stores next to the weight. The tokens are
 * pooled 3x3, scaled by sqrt(width), normed once more and projected into the
 * text model's space.
 *
 * Every patch sees every other patch: there is no attention mask.
 */
#include "vision/vision.h"

#include <float.h>
#include <math.h>

#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

#define G4_MAX_PATCHES (1 << 12)
#define G4_THETA      100.0

static float gelu_tanh1(float x)
{
    const double d = (double)x, k = 0.7978845608028654;
    return (float)(0.5 * d * (1.0 + tanh(k * (d + 0.044715 * d * d * d))));
}

/* root mean square norm: one scale per row, then the weight when there is one */
static void rmsn(float *out, const float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static int mv(mh_mmproj *p, int idx, float *x, int xs, float *y, int ys, int n_tok,
              float **xp, float **yp)
{
    if (idx < 0) return -1;
    for (int i = 0; i < n_tok; i++) {
        xp[i] = x + (size_t)i * (size_t)xs;
        yp[i] = y + (size_t)i * (size_t)ys;
    }
    return ws_matvec_batch(&p->ws, g_be, &p->g.tensors[idx],
                           (const float *const *)xp, n_tok, yp);
}

static int read_vec_row(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_read_vector(&p->ws, g_be, &p->g.tensors[idx], dst);
}

/* MH_VISION_TRACE=<dir> writes one stage per file, for the float64 reference
 * in tools/ref_vision.py to compare against. It costs nothing when unset. */
static void trace_dump(const char *tag, const float *a, size_t n)
{
    const char *dir = getenv("MH_VISION_TRACE");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s/%s.f32", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(a, sizeof(float), n, f);
    fclose(f);
}

static void clampi(float *v, size_t n, float lo, float hi)
{
    for (size_t i = 0; i < n; i++) {
        const float x = v[i];
        v[i] = x < lo ? lo : x > hi ? hi : x;
    }
}

/* the clamp limits of one matvec; -1 when the file gives none */
static int clamp_index(const mh_mmproj *p, int layer, int which)
{
    for (int i = 0; i < p->n_clamp; i++)
        if (p->cl[i].layer == layer && p->cl[i].which == which) return i;
    return -1;
}

int vision_gemma4_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                         mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!img || !img->rgb || img->w <= 0 || img->h <= 0) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }
    if (max_pixels <= 0) max_pixels = (768 * 768);

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, HD = p->hd, NH = p->n_head;
    const int merge = p->merge > 0 ? p->merge : 3;
    const int factor = P * merge;

    int tw = 0, th = 0;
    if (vision_target_size(img->w, img->h, factor, max_pixels, &tw, &th) != 0) {
        snprintf(err, errcap, "cannot size the image for this tower");
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > G4_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, G4_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by %d", gw, gh, merge);
        return -1;
    }
    const int out_w = gw / merge, out_h = gh / merge, m = out_w * out_h;

    mh_image fit;
    memset(&fit, 0, sizeof fit);
    if (tw != img->w || th != img->h) {
        if (mh_image_resize(img, tw, th, &fit, err, errcap) != 0) return -1;
    }
    const mh_image *src = (tw != img->w || th != img->h) ? &fit : img;

    int ok = 1;
    float *x    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *hn   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *xc   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *q    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *k    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *vv   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *ao   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *gate = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *up   = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *sc   = mh_alloc(sizeof(float) * (size_t)n);
    float *pool = mh_alloc(sizeof(float) * (size_t)m * C);
    float *res  = mh_alloc(sizeof(float) * (size_t)m * p->out_dim);
    float *post = mh_alloc(sizeof(float) * (size_t)(gw + gh) * C);
    float *weff = mh_alloc(sizeof(float) * (size_t)C * 3 * P * P);
    float *row  = mh_alloc(sizeof(float) * C);
    float *iq   = mh_alloc(sizeof(float) * HD);
    float *ik   = mh_alloc(sizeof(float) * HD);
    float **xs  = mh_alloc(sizeof(float *) * (size_t)n);
    float **ys  = mh_alloc(sizeof(float *) * (size_t)n);
    if (!x || !hn || !xc || !q || !k || !vv || !ao || !gate || !up || !sc || !pool ||
        !res || !post || !weff || !row || !iq || !ik || !xs || !ys)
        ok = 0;
    if (!ok) {
        snprintf(err, errcap, "out of memory for a %dx%d image (%d patches)", tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    /* the clamp limits live next to each weight, as one value per side */
    float clv[MH_MMPROJ_MAX_CLAMP][4];
    for (int i = 0; i < p->n_clamp; i++) {
        clv[i][0] = -FLT_MAX; clv[i][1] = FLT_MAX;
        clv[i][2] = -FLT_MAX; clv[i][3] = FLT_MAX;
        const int ids[4] = { p->cl[i].i_lo, p->cl[i].i_hi, p->cl[i].o_lo, p->cl[i].o_hi };
        for (int j = 0; j < 4; j++) {
            if (ids[j] < 0) continue;
            if (ws_read_vector(&p->ws, g_be, &p->g.tensors[ids[j]], &clv[i][j]) != 0) {
                snprintf(err, errcap, "cannot read a clamp limit from the projector file");
                goto fail;
            }
        }
    }

    /* the patch conv: one PxP window per token, input scaled to -1..1 */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], weff) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    const size_t pv = (size_t)3 * P * P;
    float patch[3 * 64 * 64];
    if (pv > sizeof patch / sizeof patch[0]) {
        snprintf(err, errcap, "patch %d is too large", P);
        goto fail;
    }
    for (int py = 0; py < gh; py++) {
        for (int px = 0; px < gw; px++) {
            size_t kk = 0;
            for (int c = 0; c < 3; c++)
                for (int ky = 0; ky < P; ky++)
                    for (int kx = 0; kx < P; kx++) {
                        const int y = py * P + ky, xx = px * P + kx;
                        const float u = src->rgb[((size_t)y * (size_t)src->w + (size_t)xx) * 3 + (size_t)c];
                        /* mean 0 and std 1 in the file; the tower reads 2x - 1 */
                        patch[kk++] = (u - p->mean[c]) / p->std[c] * 2.0f - 1.0f;
                    }
            float *dst = x + ((size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
            g_be->matvec_f32(dst, weff, patch, C, (int)pv);
        }
    }

    /* the two position tables: one row per column index, one per row index,
     * looked up as they are, with no resampling */
    {
        const mh_tensor *pt = &p->g.tensors[p->idx_pos2];
        if (pt->ne[2] != 2) {
            snprintf(err, errcap, "the position embedding has %llu tables, not 2",
                     (unsigned long long)pt->ne[2]);
            goto fail;
        }
        if (p->pos_rows < gh || p->pos_rows < gw) {
            snprintf(err, errcap, "the position table holds %d rows, the image needs %d",
                     p->pos_rows, gh > gw ? gh : gw);
            goto fail;
        }
    }
    for (int px = 0; px < gw; px++) {
        if (ws_read_row(&p->ws, g_be, &p->g.tensors[p->idx_pos2], px, post + (size_t)px * C) != 0) {
            snprintf(err, errcap, "cannot read position column %d", px);
            goto fail;
        }
    }
    for (int py = 0; py < gh; py++) {
        if (ws_read_row(&p->ws, g_be, &p->g.tensors[p->idx_pos2], p->pos_rows + py,
                        post + (size_t)(gw + py) * C) != 0) {
            snprintf(err, errcap, "cannot read position row %d", py);
            goto fail;
        }
    }
    for (int py = 0; py < gh; py++)
        for (int px = 0; px < gw; px++) {
            float *r = x + ((size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
            const float *rx = post + (size_t)px * C;
            const float *ry = post + (size_t)(gw + py) * C;
            for (int j = 0; j < C; j++) r[j] += rx[j] + ry[j];
        }
    trace_dump("x0", x, (size_t)n * C);

    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec_row(p, p->idx_ln1[l], row) != 0) {
            snprintf(err, errcap, "cannot read the attention norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            rmsn(hn + (size_t)i * C, x + (size_t)i * C, row, C, p->eps);

        if (l == 0) trace_dump("h0", hn, (size_t)n * C);
        /* q, k and v: each one clamped on the way in and on the way out */
        for (int w = 0; w < 3; w++) {
            const int ci = clamp_index(p, l, MH_CL_Q + w);
            const int idx = w == 0 ? p->idx_q[l] : w == 1 ? p->idx_k[l] : p->idx_v[l];
            float *dst = w == 0 ? q : w == 1 ? k : vv;
            memcpy(xc, hn, sizeof(float) * (size_t)n * C);
            if (ci >= 0) clampi(xc, (size_t)n * C, clv[ci][0], clv[ci][1]);
            if (mv(p, idx, xc, C, dst, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the qkv projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(dst, (size_t)n * C, clv[ci][2], clv[ci][3]);
        }

        if (l == 0) {
            trace_dump("qraw0", q, (size_t)n * C);
            trace_dump("vraw0", vv, (size_t)n * C);
        }
        /* per head: one norm for q, one for k, then the axial rope */
        {
            float qn[64], kn[64];
            if (p->hd > 64 || read_vec_row(p, p->idx_qn[l], qn) != 0 ||
                read_vec_row(p, p->idx_kn[l], kn) != 0) {
                snprintf(err, errcap, "cannot read the head norms of layer %d", l);
                goto fail;
            }
            for (int i = 0; i < n; i++) {
                const int py = i / gw, px = i % gw;
                for (int h = 0; h < NH; h++) {
                    float *qp = q + (size_t)i * C + (size_t)h * HD;
                    float *kp = k + (size_t)i * C + (size_t)h * HD;
                    for (int j = 0; j < HD; j++) { iq[j] = qp[j]; ik[j] = kp[j]; }
                    rmsn(qp, iq, qn, HD, p->eps);
                    rmsn(kp, ik, kn, HD, p->eps);
                    for (int half = 0; half < 2; half++) {
                        const int base = half * (HD / 2);
                        const double pos = (double)(half == 0 ? px : py);
                        for (int i2 = 0; i2 < HD / 4; i2++) {
                            const double f = pow(G4_THETA, -2.0 * (double)i2 / (double)(HD / 2));
                            const double a = pos * f;
                            const float c = (float)cos(a), s = (float)sin(a);
                            float *vq = qp + base, *vk = kp + base;
                            const int j2 = i2 + HD / 4;
                            float a0 = vq[i2], a1 = vq[j2];
                            vq[i2] = a0 * c - a1 * s;
                            vq[j2] = a0 * s + a1 * c;
                            a0 = vk[i2]; a1 = vk[j2];
                            vk[i2] = a0 * c - a1 * s;
                            vk[j2] = a0 * s + a1 * c;
                        }
                    }
                }
            }
        }
        /* v: one norm per head, and it carries no weights */
        for (int i = 0; i < n; i++)
            for (int h = 0; h < NH; h++) {
                float *vp = vv + (size_t)i * C + (size_t)h * HD;
                for (int j = 0; j < HD; j++) iq[j] = vp[j];
                rmsn(vp, iq, NULL, HD, p->eps);
            }

        if (l == 0) {
            trace_dump("q0", q, (size_t)n * C);
            trace_dump("k0", k, (size_t)n * C);
            trace_dump("v0", vv, (size_t)n * C);
        }
        /* every patch attends to every other patch: one softmax per head, over
         * that head's own values, with a scale of one */
        for (int h = 0; h < NH; h++) {
            const size_t ho = (size_t)h * (size_t)HD;
            for (int i = 0; i < n; i++) {
                const float *qi = q + (size_t)i * C + ho;
                float maxs = -FLT_MAX;
                for (int j = 0; j < n; j++) {
                    sc[j] = g_be->dot_f32(qi, k + (size_t)j * C + ho, HD);
                    if (sc[j] > maxs) maxs = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < n; j++) {
                    sc[j] = (float)exp((double)(sc[j] - maxs));
                    sum += (double)sc[j];
                }
                const float inv = (float)(1.0 / sum);
                float *dst = ao + (size_t)i * C + ho;
                memset(dst, 0, sizeof(float) * (size_t)HD);
                for (int j = 0; j < n; j++) {
                    const float wgt = sc[j] * inv;
                    g_be->vec_scale_add(dst, vv + (size_t)j * C + ho, wgt, HD);
                }
            }
        }

        /* out projection, then a norm before the residual */
        {
            const int ci = clamp_index(p, l, MH_CL_O);
            memcpy(xc, ao, sizeof(float) * (size_t)n * C);
            if (ci >= 0) clampi(xc, (size_t)n * C, clv[ci][0], clv[ci][1]);
            if (mv(p, p->idx_out[l], xc, C, ao, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(ao, (size_t)n * C, clv[ci][2], clv[ci][3]);
        }
        if (l == 0) trace_dump("ao0", ao, (size_t)n * C);
        if (read_vec_row(p, p->idx_post_attn[l], row) != 0) {
            snprintf(err, errcap, "cannot read the post attention norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++) {
            rmsn(hn + (size_t)i * C, ao + (size_t)i * C, row, C, p->eps);
            float *r = x + (size_t)i * C;
            for (int j = 0; j < C; j++) r[j] += hn[(size_t)i * C + j];
        }

        if (l == 0) trace_dump("attn0", x, (size_t)n * C);
        if (read_vec_row(p, p->idx_ln2[l], row) != 0) {
            snprintf(err, errcap, "cannot read the ffn norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            rmsn(hn + (size_t)i * C, x + (size_t)i * C, row, C, p->eps);

        /* gate and up, then gelu(gate) * up */
        for (int w = 0; w < 2; w++) {
            const int ci = clamp_index(p, l, w == 0 ? MH_CL_GATE : MH_CL_UP);
            const int idx = w == 0 ? p->idx_gate[l] : p->idx_up[l];
            float *dst = w == 0 ? gate : up;
            memcpy(xc, hn, sizeof(float) * (size_t)n * C);
            if (ci >= 0) clampi(xc, (size_t)n * C, clv[ci][0], clv[ci][1]);
            if (mv(p, idx, xc, C, dst, FF, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the ffn gate of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(dst, (size_t)n * (size_t)FF, clv[ci][2], clv[ci][3]);
        }
        for (size_t i = 0; i < (size_t)n * (size_t)FF; i++)
            gate[i] = gelu_tanh1(gate[i]) * up[i];
        {
            const int ci = clamp_index(p, l, MH_CL_DOWN);
            if (ci >= 0) clampi(gate, (size_t)n * (size_t)FF, clv[ci][0], clv[ci][1]);
            if (mv(p, p->idx_down[l], gate, FF, up, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the ffn down projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(up, (size_t)n * C, clv[ci][2], clv[ci][3]);
        }
        if (l == 0) trace_dump("gate0", gate, (size_t)n * FF);
        if (read_vec_row(p, p->idx_post_ffn[l], row) != 0) {
            snprintf(err, errcap, "cannot read the post ffn norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++) {
            rmsn(hn + (size_t)i * C, up + (size_t)i * C, row, C, p->eps);
            float *r = x + (size_t)i * C;
            for (int j = 0; j < C; j++) r[j] += hn[(size_t)i * C + j];
        }
        char tag[32];
        snprintf(tag, sizeof tag, "layer%02d", l);
        trace_dump(tag, x, (size_t)n * C);
    }

    /* average pool, then the scale and the projection into text space */
    {
        const float scale = sqrtf((float)C) / (float)(merge * merge);
        for (int oy = 0; oy < out_h; oy++)
            for (int ox = 0; ox < out_w; ox++) {
                float *dst = pool + ((size_t)oy * (size_t)out_w + (size_t)ox) * (size_t)C;
                memset(dst, 0, sizeof(float) * (size_t)C);
                for (int dy = 0; dy < merge; dy++)
                    for (int dx = 0; dx < merge; dx++) {
                        const size_t at = (size_t)(oy * merge + dy) * (size_t)gw +
                                          (size_t)(ox * merge + dx);
                        const float *s2 = x + at * (size_t)C;
                        for (int j = 0; j < C; j++) dst[j] += s2[j];
                    }
                for (int j = 0; j < C; j++) dst[j] *= scale;
            }
    }
    trace_dump("pooled", pool, (size_t)m * C);
    for (int i = 0; i < m; i++) rmsn(hn + (size_t)i * C, pool + (size_t)i * C, NULL, C, p->eps);
    {
        const int ci = clamp_index(p, -1, -1);
        if (ci >= 0) clampi(hn, (size_t)m * C, clv[ci][0], clv[ci][1]);
        if (mv(p, p->idx_mm_in, hn, C, res, p->out_dim, m, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the projection into text space");
            goto fail;
        }
        if (ci >= 0) clampi(res, (size_t)m * (size_t)p->out_dim, clv[ci][2], clv[ci][3]);
    }

    trace_dump("rows", res, (size_t)m * (size_t)p->out_dim);
    out->embd = mh_alloc(sizeof(float) * (size_t)m * (size_t)p->out_dim);
    if (!out->embd) {
        snprintf(err, errcap, "out of memory for the image rows");
        goto fail;
    }
    memcpy(out->embd, res, sizeof(float) * (size_t)m * (size_t)p->out_dim);
    out->n_tokens = m;
    out->n_embd = p->out_dim;
    out->grid_h = out_h;
    out->grid_w = out_w;
    out->n_patches = n;
    out->n_deep = 0;
    out->seconds = mh_now() - t0;

    free(x); free(hn); free(xc); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(sc); free(pool); free(res); free(post);
    free(weff); free(row); free(iq); free(ik); free(xs); free(ys);
    mh_image_free(&fit);
    return 0;

fail:
    free(x); free(hn); free(xc); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(sc); free(pool); free(res); free(post);
    free(weff); free(row); free(iq); free(ik); free(xs); free(ys);
    mh_image_free(&fit);
    vision_free(out);
    return -1;
}

int vision_gemma4_encode_many(mh_mmproj *p, const mh_image *const *imgs,
                              int n_slices, mh_vision_out *out,
                              char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || !p->open) {
        snprintf(err, errcap, "no usable gemma4 vision tower");
        return -1;
    }
    if (!imgs || n_slices <= 0) {
        snprintf(err, errcap, "the video has no frames");
        return -1;
    }
    if (!imgs[0] || !imgs[0]->rgb || imgs[0]->w <= 0 || imgs[0]->h <= 0) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }
    const int tw = imgs[0]->w, th = imgs[0]->h;
    for (int g = 0; g < n_slices; g++) {
        if (!imgs[g] || !imgs[g]->rgb || imgs[g]->w <= 0 || imgs[g]->h <= 0) {
            snprintf(err, errcap, "the image is empty");
            return -1;
        }
        if (imgs[g]->w != tw || imgs[g]->h != th) {
            snprintf(err, errcap, "the video frames do not have the same size");
            return -1;
        }
    }

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, HD = p->hd, NH = p->n_head;
    const int merge = p->merge > 0 ? p->merge : 3;
    if (P <= 0 || tw % P != 0 || th % P != 0) {
        snprintf(err, errcap, "the image size %dx%d does not divide by the patch size %d",
                 tw, th, P);
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > G4_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, G4_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by %d", gw, gh, merge);
        return -1;
    }
    const int out_w = gw / merge, out_h = gh / merge, m = out_w * out_h;
    if (n_slices > 0x7fffffff / n) {
        snprintf(err, errcap, "too many video frames for the gemma4 vision tower");
        return -1;
    }
    const size_t tn = (size_t)n_slices * (size_t)n;
    const size_t tm = (size_t)n_slices * (size_t)m;

    float *x    = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *hn   = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *xc   = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *q    = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *k    = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *vv   = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *ao   = mh_alloc(sizeof(float) * tn * (size_t)C);
    float *gate = mh_alloc(sizeof(float) * tn * (size_t)FF);
    float *up   = mh_alloc(sizeof(float) * tn * (size_t)FF);
    float *sc   = mh_alloc(sizeof(float) * (size_t)n);
    float *pool = mh_alloc(sizeof(float) * tm * (size_t)C);
    float *res  = mh_alloc(sizeof(float) * tm * (size_t)p->out_dim);
    float *post = mh_alloc(sizeof(float) * (size_t)(gw + gh) * (size_t)C);
    float *weff = mh_alloc(sizeof(float) * (size_t)C * 3 * (size_t)P * (size_t)P);
    float *row  = mh_alloc(sizeof(float) * (size_t)C);
    float *iq   = mh_alloc(sizeof(float) * (size_t)HD);
    float *ik   = mh_alloc(sizeof(float) * (size_t)HD);
    float **xs  = mh_alloc(sizeof(float *) * tn);
    float **ys  = mh_alloc(sizeof(float *) * tn);
    if (!x || !hn || !xc || !q || !k || !vv || !ao || !gate || !up || !sc || !pool ||
        !res || !post || !weff || !row || !iq || !ik || !xs || !ys) {
        snprintf(err, errcap, "out of memory for %d frames of %dx%d (%d patches)",
                 n_slices, tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    /* the clamp limits live next to each weight, as one value per side */
    float clv[MH_MMPROJ_MAX_CLAMP][4];
    for (int i = 0; i < p->n_clamp; i++) {
        clv[i][0] = -FLT_MAX; clv[i][1] = FLT_MAX;
        clv[i][2] = -FLT_MAX; clv[i][3] = FLT_MAX;
        const int ids[4] = { p->cl[i].i_lo, p->cl[i].i_hi, p->cl[i].o_lo, p->cl[i].o_hi };
        for (int j = 0; j < 4; j++) {
            if (ids[j] < 0) continue;
            if (ws_read_vector(&p->ws, g_be, &p->g.tensors[ids[j]], &clv[i][j]) != 0) {
                snprintf(err, errcap, "cannot read a clamp limit from the projector file");
                goto fail;
            }
        }
    }

    /* the patch conv: one PxP window per token, input scaled to -1..1 */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], weff) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    const size_t pv = (size_t)3 * (size_t)P * (size_t)P;
    float patch[3 * 64 * 64];
    if (pv > sizeof patch / sizeof patch[0]) {
        snprintf(err, errcap, "patch %d is too large", P);
        goto fail;
    }
    for (int g = 0; g < n_slices; g++) {
        const mh_image *src = imgs[g];
        for (int py = 0; py < gh; py++) {
            for (int px = 0; px < gw; px++) {
                size_t kk = 0;
                for (int c = 0; c < 3; c++)
                    for (int ky = 0; ky < P; ky++)
                        for (int kx = 0; kx < P; kx++) {
                            const int y = py * P + ky, xx = px * P + kx;
                            const float u = src->rgb[((size_t)y * (size_t)src->w + (size_t)xx) * 3 + (size_t)c];
                            patch[kk++] = (u - p->mean[c]) / p->std[c] * 2.0f - 1.0f;
                        }
                float *dst = x + ((size_t)g * (size_t)n + (size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
                g_be->matvec_f32(dst, weff, patch, C, (int)pv);
            }
        }
    }

    /* the two position tables: one row per column index, one per row index */
    {
        const mh_tensor *pt = &p->g.tensors[p->idx_pos2];
        if (pt->ne[2] != 2) {
            snprintf(err, errcap, "the position embedding has %llu tables, not 2",
                     (unsigned long long)pt->ne[2]);
            goto fail;
        }
        if (p->pos_rows < gh || p->pos_rows < gw) {
            snprintf(err, errcap, "the position table holds %d rows, the image needs %d",
                     p->pos_rows, gh > gw ? gh : gw);
            goto fail;
        }
    }
    for (int px = 0; px < gw; px++) {
        if (ws_read_row(&p->ws, g_be, &p->g.tensors[p->idx_pos2], px, post + (size_t)px * C) != 0) {
            snprintf(err, errcap, "cannot read position column %d", px);
            goto fail;
        }
    }
    for (int py = 0; py < gh; py++) {
        if (ws_read_row(&p->ws, g_be, &p->g.tensors[p->idx_pos2], p->pos_rows + py,
                        post + (size_t)(gw + py) * C) != 0) {
            snprintf(err, errcap, "cannot read position row %d", py);
            goto fail;
        }
    }
    for (int g = 0; g < n_slices; g++)
        for (int py = 0; py < gh; py++)
            for (int px = 0; px < gw; px++) {
                float *r = x + ((size_t)g * (size_t)n + (size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
                const float *rx = post + (size_t)px * C;
                const float *ry = post + (size_t)(gw + py) * C;
                for (int j = 0; j < C; j++) r[j] += rx[j] + ry[j];
            }
    trace_dump("x0", x, (size_t)n * C);

    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec_row(p, p->idx_ln1[l], row) != 0) {
            snprintf(err, errcap, "cannot read the attention norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < tn; i++)
            rmsn(hn + i * (size_t)C, x + i * (size_t)C, row, C, p->eps);

        if (l == 0) trace_dump("h0", hn, (size_t)n * C);
        /* q, k and v: each one clamped on the way in and on the way out */
        for (int w = 0; w < 3; w++) {
            const int ci = clamp_index(p, l, MH_CL_Q + w);
            const int idx = w == 0 ? p->idx_q[l] : w == 1 ? p->idx_k[l] : p->idx_v[l];
            float *dst = w == 0 ? q : w == 1 ? k : vv;
            memcpy(xc, hn, sizeof(float) * tn * (size_t)C);
            if (ci >= 0) clampi(xc, tn * (size_t)C, clv[ci][0], clv[ci][1]);
            if (mv(p, idx, xc, C, dst, C, (int)tn, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the qkv projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(dst, tn * (size_t)C, clv[ci][2], clv[ci][3]);
        }

        if (l == 0) {
            trace_dump("qraw0", q, (size_t)n * C);
            trace_dump("vraw0", vv, (size_t)n * C);
        }
        /* per head: one norm for q, one for k, then the axial rope */
        {
            float qn[64], kn[64];
            if (p->hd > 64 || read_vec_row(p, p->idx_qn[l], qn) != 0 ||
                read_vec_row(p, p->idx_kn[l], kn) != 0) {
                snprintf(err, errcap, "cannot read the head norms of layer %d", l);
                goto fail;
            }
            for (int g = 0; g < n_slices; g++) {
                const size_t base = (size_t)g * (size_t)n * (size_t)C;
                for (int i = 0; i < n; i++) {
                    const int py = i / gw, px = i % gw;
                    for (int h = 0; h < NH; h++) {
                        float *qp = q + base + (size_t)i * C + (size_t)h * HD;
                        float *kp = k + base + (size_t)i * C + (size_t)h * HD;
                        for (int j = 0; j < HD; j++) { iq[j] = qp[j]; ik[j] = kp[j]; }
                        rmsn(qp, iq, qn, HD, p->eps);
                        rmsn(kp, ik, kn, HD, p->eps);
                        for (int half = 0; half < 2; half++) {
                            const int hb = half * (HD / 2);
                            const double pos = (double)(half == 0 ? px : py);
                            for (int i2 = 0; i2 < HD / 4; i2++) {
                                const double f = pow(G4_THETA, -2.0 * (double)i2 / (double)(HD / 2));
                                const double a = pos * f;
                                const float c = (float)cos(a), s = (float)sin(a);
                                float *vq = qp + hb, *vk = kp + hb;
                                const int j2 = i2 + HD / 4;
                                float a0 = vq[i2], a1 = vq[j2];
                                vq[i2] = a0 * c - a1 * s;
                                vq[j2] = a0 * s + a1 * c;
                                a0 = vk[i2]; a1 = vk[j2];
                                vk[i2] = a0 * c - a1 * s;
                                vk[j2] = a0 * s + a1 * c;
                            }
                        }
                    }
                }
            }
        }
        /* v: one norm per head, and it carries no weights */
        for (size_t i = 0; i < tn; i++)
            for (int h = 0; h < NH; h++) {
                float *vp = vv + i * (size_t)C + (size_t)h * HD;
                for (int j = 0; j < HD; j++) iq[j] = vp[j];
                rmsn(vp, iq, NULL, HD, p->eps);
            }

        if (l == 0) {
            trace_dump("q0", q, (size_t)n * C);
            trace_dump("k0", k, (size_t)n * C);
            trace_dump("v0", vv, (size_t)n * C);
        }
        /* every patch attends to every other patch of its own slice */
        for (int g = 0; g < n_slices; g++) {
            const size_t base = (size_t)g * (size_t)n * (size_t)C;
            for (int h = 0; h < NH; h++) {
                const size_t ho = (size_t)h * (size_t)HD;
                for (int i = 0; i < n; i++) {
                    const float *qi = q + base + (size_t)i * C + ho;
                    float maxs = -FLT_MAX;
                    for (int j = 0; j < n; j++) {
                        sc[j] = g_be->dot_f32(qi, k + base + (size_t)j * C + ho, HD);
                        if (sc[j] > maxs) maxs = sc[j];
                    }
                    double sum = 0.0;
                    for (int j = 0; j < n; j++) {
                        sc[j] = (float)exp((double)(sc[j] - maxs));
                        sum += (double)sc[j];
                    }
                    const float inv = (float)(1.0 / sum);
                    float *dst = ao + base + (size_t)i * C + ho;
                    memset(dst, 0, sizeof(float) * (size_t)HD);
                    for (int j = 0; j < n; j++) {
                        const float wgt = sc[j] * inv;
                        g_be->vec_scale_add(dst, vv + base + (size_t)j * C + ho, wgt, HD);
                    }
                }
            }
        }

        /* out projection, then a norm before the residual */
        {
            const int ci = clamp_index(p, l, MH_CL_O);
            memcpy(xc, ao, sizeof(float) * tn * (size_t)C);
            if (ci >= 0) clampi(xc, tn * (size_t)C, clv[ci][0], clv[ci][1]);
            if (mv(p, p->idx_out[l], xc, C, ao, C, (int)tn, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(ao, tn * (size_t)C, clv[ci][2], clv[ci][3]);
        }
        if (l == 0) trace_dump("ao0", ao, (size_t)n * C);
        if (read_vec_row(p, p->idx_post_attn[l], row) != 0) {
            snprintf(err, errcap, "cannot read the post attention norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < tn; i++) {
            rmsn(hn + i * (size_t)C, ao + i * (size_t)C, row, C, p->eps);
            float *r = x + i * (size_t)C;
            for (int j = 0; j < C; j++) r[j] += hn[i * (size_t)C + j];
        }

        if (l == 0) trace_dump("attn0", x, (size_t)n * C);
        if (read_vec_row(p, p->idx_ln2[l], row) != 0) {
            snprintf(err, errcap, "cannot read the ffn norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < tn; i++)
            rmsn(hn + i * (size_t)C, x + i * (size_t)C, row, C, p->eps);

        /* gate and up, then gelu(gate) * up */
        for (int w = 0; w < 2; w++) {
            const int ci = clamp_index(p, l, w == 0 ? MH_CL_GATE : MH_CL_UP);
            const int idx = w == 0 ? p->idx_gate[l] : p->idx_up[l];
            float *dst = w == 0 ? gate : up;
            memcpy(xc, hn, sizeof(float) * tn * (size_t)C);
            if (ci >= 0) clampi(xc, tn * (size_t)C, clv[ci][0], clv[ci][1]);
            if (mv(p, idx, xc, C, dst, FF, (int)tn, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the ffn gate of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(dst, tn * (size_t)FF, clv[ci][2], clv[ci][3]);
        }
        for (size_t i = 0; i < tn * (size_t)FF; i++)
            gate[i] = gelu_tanh1(gate[i]) * up[i];
        {
            const int ci = clamp_index(p, l, MH_CL_DOWN);
            if (ci >= 0) clampi(gate, tn * (size_t)FF, clv[ci][0], clv[ci][1]);
            if (mv(p, p->idx_down[l], gate, FF, up, C, (int)tn, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the ffn down projection of layer %d", l);
                goto fail;
            }
            if (ci >= 0) clampi(up, tn * (size_t)C, clv[ci][2], clv[ci][3]);
        }
        if (l == 0) trace_dump("gate0", gate, (size_t)n * FF);
        if (read_vec_row(p, p->idx_post_ffn[l], row) != 0) {
            snprintf(err, errcap, "cannot read the post ffn norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < tn; i++) {
            rmsn(hn + i * (size_t)C, up + i * (size_t)C, row, C, p->eps);
            float *r = x + i * (size_t)C;
            for (int j = 0; j < C; j++) r[j] += hn[i * (size_t)C + j];
        }
        if (l == 0) trace_dump("layer00", x, (size_t)n * C);
    }

    /* average pool per slice, then the scale and the projection into text space */
    {
        const float scale = sqrtf((float)C) / (float)(merge * merge);
        for (int g = 0; g < n_slices; g++) {
            const size_t xb = (size_t)g * (size_t)n * (size_t)C;
            const size_t pb = (size_t)g * (size_t)m * (size_t)C;
            for (int oy = 0; oy < out_h; oy++)
                for (int ox = 0; ox < out_w; ox++) {
                    float *dst = pool + pb + ((size_t)oy * (size_t)out_w + (size_t)ox) * (size_t)C;
                    memset(dst, 0, sizeof(float) * (size_t)C);
                    for (int dy = 0; dy < merge; dy++)
                        for (int dx = 0; dx < merge; dx++) {
                            const size_t at = (size_t)(oy * merge + dy) * (size_t)gw +
                                              (size_t)(ox * merge + dx);
                            const float *s2 = x + xb + at * (size_t)C;
                            for (int j = 0; j < C; j++) dst[j] += s2[j];
                        }
                    for (int j = 0; j < C; j++) dst[j] *= scale;
                }
        }
    }
    trace_dump("pooled", pool, (size_t)m * C);
    for (size_t i = 0; i < tm; i++) rmsn(hn + i * (size_t)C, pool + i * (size_t)C, NULL, C, p->eps);
    {
        const int ci = clamp_index(p, -1, -1);
        if (ci >= 0) clampi(hn, tm * (size_t)C, clv[ci][0], clv[ci][1]);
        if (mv(p, p->idx_mm_in, hn, C, res, p->out_dim, (int)tm, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the projection into text space");
            goto fail;
        }
        if (ci >= 0) clampi(res, tm * (size_t)p->out_dim, clv[ci][2], clv[ci][3]);
    }

    trace_dump("rows", res, (size_t)m * (size_t)p->out_dim);
    out->embd = mh_alloc(sizeof(float) * tm * (size_t)p->out_dim);
    if (!out->embd) {
        snprintf(err, errcap, "out of memory for the image rows");
        goto fail;
    }
    memcpy(out->embd, res, sizeof(float) * tm * (size_t)p->out_dim);
    out->n_tokens = (int)tm;
    out->n_embd = p->out_dim;
    out->grid_h = out_h;
    out->grid_w = out_w;
    out->n_patches = (int)tn;
    out->n_deep = 0;
    out->n_slices = n_slices;
    out->slice_tokens = m;
    out->slice_grid_h = out_h;
    out->slice_grid_w = out_w;
    out->seconds = mh_now() - t0;

    free(x); free(hn); free(xc); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(sc); free(pool); free(res); free(post);
    free(weff); free(row); free(iq); free(ik); free(xs); free(ys);
    return 0;

fail:
    free(x); free(hn); free(xc); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(sc); free(pool); free(res); free(post);
    free(weff); free(row); free(iq); free(ik); free(xs); free(ys);
    vision_free(out);
    return -1;
}
