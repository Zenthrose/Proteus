/* vlfm3.c - the lfm3vl vision tower.
 *
 * A patchifier with two temporal slices (a still image fills both, so the two
 * kernels add), one norm on the patch rows, and 14 layers that alternate a
 * gated 3x3 depthwise convolution over the patch grid with grouped attention.
 * There is no learned position table: the attention layers turn a 2D rope, the
 * row on one half of each head and the column on the other.
 *
 * The projector is a plain layer norm, a 2x2 merge in raster order (top left,
 * top right, bottom left, bottom right), one matvec, GELU, and the matvec into
 * the text width. The reference is llama.cpp tools/mtmd/models/lfm3vl.cpp.
 */
#include "vision/vision.h"

#include <float.h>
#include <math.h>

#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"
#include "model/ws_internal.h"

#define LFM3V_MAX_PATCHES (1 << 13)
#define LFM3V_THETA       1.0e6f

static float gelu_erf1(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

/* root mean square norm with one weight per value */
static void rmsn(float *out, const float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

/* a layer norm with a mean, a variance, and both weight and bias */
static void ln1(float *out, const float *x, const float *w, const float *b, int n, float eps)
{
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    for (int i = 0; i < n; i++) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    const float inv = 1.0f / sqrtf((float)var + eps);
    for (int i = 0; i < n; i++)
        out[i] = ((float)((double)x[i] - mean) * inv) * w[i] + b[i];
}

/* one matvec for every token of the image: one read of the weights */
static int mmv(mh_mmproj *p, int idx, float *x, int xs, float *y, int ys, int n_tok,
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

static int read_vec(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_read_vector(&p->ws, g_be, &p->g.tensors[idx], dst);
}

/* the attention of one layer: one query patch per call, every patch visible */
typedef struct {
    mh_mmproj *p;
    const float *q, *k, *v;
    float *ao;
    int n, nh, nkv, hd, group, stride;
} vjob;

static __thread float *t_sc;
static __thread size_t t_sc_n;

static float *att_scratch(size_t n)
{
    if (t_sc_n >= n) return t_sc;
    float *s = realloc(t_sc, sizeof(float) * n);
    if (!s) return NULL;
    t_sc = s;
    t_sc_n = n;
    return s;
}

static void att_one(void *arg, int i)
{
    vjob *j = (vjob *)arg;
    const int hd = j->hd, group = j->group, nh = j->nh;
    const float scale = 1.0f / __builtin_sqrtf((float)hd);
    float *sc = att_scratch((size_t)j->n);
    if (!sc) return;
    for (int h = 0; h < nh; h++) {
        const int g = h / group;
        const float *qi = j->q + (size_t)i * (size_t)nh * (size_t)hd + (size_t)h * (size_t)hd;
        const float *kbase = j->k + (size_t)g * (size_t)hd;
        const float *vbase = j->v + (size_t)g * (size_t)hd;
        const int stride = j->stride; /* k/v rows sit in rows of the full width */
        for (int t = 0; t < j->n; t++)
            sc[t] = g_be->dot_f32(qi, kbase + (size_t)t * (size_t)stride, hd) * scale;
        g_be->softmax(sc, j->n);
        float *out = j->ao + (size_t)i * (size_t)nh * (size_t)hd + (size_t)h * (size_t)hd;
        memset(out, 0, sizeof(float) * (size_t)hd);
        for (int t = 0; t < j->n; t++)
            g_be->vec_scale_add(out, vbase + (size_t)t * (size_t)stride, sc[t], hd);
    }
}

/* 2D rope: the first quarter of the pairs turns with the row, the next with the
 * column, and pair j is (j, j + head/2) */
static void rope2d(float *v, int n_head, int hd, int py, int px)
{
    const int half = hd / 2, q = hd / 4;
    for (int h = 0; h < n_head; h++) {
        float *x = v + (size_t)h * (size_t)hd;
        for (int j = 0; j < half; j++) {
            const int use_row = j < q;
            const int k = use_row ? j : j - q;
            const double f = pow((double)LFM3V_THETA, -2.0 * (double)k / (double)half);
            const double a = (double)(use_row ? py : px) * f;
            const float c = (float)cos(a), s = (float)sin(a);
            const float x0 = x[j], x1 = x[j + half];
            x[j] = x0 * c - x1 * s;
            x[j + half] = x0 * s + x1 * c;
        }
    }
}

static int lfm3_encode2(mh_mmproj *p, const mh_image *img0, const mh_image *img1,
                        int max_pixels, mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!img0 || !img0->rgb || img0->w <= 0 || img0->h <= 0 ||
        (img1 && (!img1->rgb || img1->w <= 0 || img1->h <= 0))) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }
    if (max_pixels <= 0) max_pixels = (768 * 768);

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, merge = p->merge;
    const int NH = p->n_head, NKV = p->n_head_kv, HD = p->hd;
    const int group = NH / NKV;
    if (P <= 0 || merge <= 0 || (P * merge) <= 0) {
        snprintf(err, errcap, "the projector has a bad patch or merge size");
        return -1;
    }
    const int factor = P * merge;

    int tw = 0, th = 0;
    if (vision_target_size(img0->w, img0->h, factor, max_pixels, &tw, &th) != 0) {
        snprintf(err, errcap, "cannot size the image for this tower");
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > LFM3V_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, LFM3V_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by the merge of %d",
                 gw, gh, merge);
        return -1;
    }
    const int mw = gw / merge, mh = gh / merge, m = mw * mh;

    mh_image fit, fit1;
    memset(&fit, 0, sizeof fit);
    memset(&fit1, 0, sizeof fit1);
    if (tw != img0->w || th != img0->h) {
        if (mh_image_resize(img0, tw, th, &fit, err, errcap) != 0) return -1;
    }
    const mh_image *src = (tw != img0->w || th != img0->h) ? &fit : img0;
    const mh_image *src1 = src;
    if (img1 && (tw != img1->w || th != img1->h)) {
        if (mh_image_resize(img1, tw, th, &fit1, err, errcap) != 0) {
            mh_image_free(&fit);
            return -1;
        }
        src1 = &fit1;
    } else if (img1) {
        src1 = img1;
    }

    float *x    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *hn   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *bc   = mh_alloc(sizeof(float) * (size_t)n * 3 * C);
    float *cy   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *q    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *k    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *vv   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *ao   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *gate = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *up   = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *act  = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *mg   = mh_alloc(sizeof(float) * (size_t)m * (size_t)p->merge_dim);
    float *res  = mh_alloc(sizeof(float) * (size_t)m * (size_t)p->out_dim);
    float *we0  = mh_alloc(sizeof(float) * (size_t)C * 3 * P * P);
    float *we1  = mh_alloc(sizeof(float) * (size_t)C * 3 * P * P);
    float *tmp  = mh_alloc(sizeof(float) * C);
    float *lnw  = mh_alloc(sizeof(float) * C);
    float *lnb  = mh_alloc(sizeof(float) * C);
    float *qnw  = mh_alloc(sizeof(float) * HD);
    float *knw  = mh_alloc(sizeof(float) * HD);
    float *bias = mh_alloc(sizeof(float) * (size_t)(p->merge_dim > FF ? p->merge_dim : FF));
    float **xs  = mh_alloc(sizeof(float *) * (size_t)n);
    float **ys  = mh_alloc(sizeof(float *) * (size_t)n);
    if (!x || !hn || !bc || !cy || !q || !k || !vv || !ao || !gate || !up || !act ||
        !mg || !res || !we0 || !we1 || !tmp || !lnw || !lnb || !qnw || !knw || !bias ||
        !xs || !ys) {
        snprintf(err, errcap, "out of memory for a %dx%d image (%d patches)", tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    /* the patchifier: both temporal kernels apply to a still image */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], we0) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    if (p->idx_patch1 >= 0 &&
        ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch1], we1) != 0) {
        snprintf(err, errcap, "cannot read the second patch embedding");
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
                        patch[kk++] = (u - p->mean[c]) / p->std[c];
                    }
            float *dst = x + ((size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
            g_be->matvec_f32(dst, we0, patch, C, (int)pv);
            if (p->idx_patch1 >= 0) {
                if (img1) {
                    size_t kk2 = 0;
                    for (int c = 0; c < 3; c++)
                        for (int ky = 0; ky < P; ky++)
                            for (int kx = 0; kx < P; kx++) {
                                const int y = py * P + ky, xx = px * P + kx;
                                const float u = src1->rgb[((size_t)y * (size_t)src1->w + (size_t)xx) * 3 + (size_t)c];
                                patch[kk2++] = (u - p->mean[c]) / p->std[c];
                            }
                }
                g_be->matvec_f32(tmp, we1, patch, C, (int)pv);
                for (int j = 0; j < C; j++) dst[j] += tmp[j];
            }
        }
    }

    if (read_vec(p, p->idx_emb_norm, lnw) != 0) {
        snprintf(err, errcap, "cannot read the embedding norm");
        goto fail;
    }
    for (int i = 0; i < n; i++) rmsn(x + (size_t)i * C, x + (size_t)i * C, lnw, C, p->eps);

    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec(p, p->idx_ln1[l], lnw) != 0 ||
            read_vec(p, p->idx_ln2[l], lnb) != 0) {
            snprintf(err, errcap, "cannot read the norms of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++) rmsn(hn + (size_t)i * C, x + (size_t)i * C, lnw, C, p->eps);

        if (p->idx_conv_in[l] >= 0) {
            /* gate, 3x3 depthwise convolution on the patch grid, gate again */
            if (mmv(p, p->idx_conv_in[l], hn, C, bc, 3 * C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the conv input projection of layer %d", l);
                goto fail;
            }
            if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_conv_sp[l]], we1) != 0) {
                snprintf(err, errcap, "cannot read the 3x3 convolution of layer %d", l);
                goto fail;
            }
            for (int py = 0; py < gh; py++) {
                for (int px = 0; px < gw; px++) {
                    const int i = py * gw + px;
                    const float *pi = bc + (size_t)i * 3 * C;
                    for (int c = 0; c < C; c++) {
                        double acc = 0.0;
                        for (int ky = -1; ky <= 1; ky++) {
                            const int yy = py + ky;
                            if (yy < 0 || yy >= gh) continue;
                            for (int kx = -1; kx <= 1; kx++) {
                                const int xx = px + kx;
                                if (xx < 0 || xx >= gw) continue;
                                const int j = yy * gw + xx;
                                const float gv = bc[(size_t)j * 3 * C + c] *
                                                 bc[(size_t)j * 3 * C + 2 * C + c];
                                acc += (double)we1[(size_t)c * 9 + (size_t)(ky + 1) * 3 + (size_t)(kx + 1)] * gv;
                            }
                        }
                        cy[(size_t)i * C + c] = pi[C + c] * (float)acc;
                    }
                }
            }
            if (mmv(p, p->idx_conv_out[l], cy, C, hn, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the conv output projection of layer %d", l);
                goto fail;
            }
        } else {
            if (mmv(p, p->idx_q[l], hn, C, q, C, n, xs, ys) != 0 ||
                mmv(p, p->idx_k[l], hn, C, k, C, n, xs, ys) != 0 ||
                mmv(p, p->idx_v[l], hn, C, vv, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention projections of layer %d", l);
                goto fail;
            }
            if (read_vec(p, p->idx_qn[l], qnw) != 0 || read_vec(p, p->idx_kn[l], knw) != 0) {
                snprintf(err, errcap, "cannot read the qk norms of layer %d", l);
                goto fail;
            }
            for (int i = 0; i < n; i++) {
                const int py = i / gw, px = i % gw;
                for (int h = 0; h < NH; h++)
                    rmsn(q + (size_t)i * C + (size_t)h * HD, q + (size_t)i * C + (size_t)h * HD,
                         qnw, HD, p->eps);
                for (int h = 0; h < NKV; h++)
                    rmsn(k + (size_t)i * C + (size_t)h * HD, k + (size_t)i * C + (size_t)h * HD,
                         knw, HD, p->eps);
                rope2d(q + (size_t)i * C, NH, HD, py, px);
                rope2d(k + (size_t)i * C, NKV, HD, py, px);
            }
            vjob j = { p, q, k, vv, ao, n, NH, NKV, HD, group, C };
            ws_pool_map(&p->ws, att_one, &j, n);
            if (mmv(p, p->idx_out[l], ao, C, hn, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention output of layer %d", l);
                goto fail;
            }
        }
        for (int i = 0; i < n; i++)
            for (int c = 0; c < C; c++) x[(size_t)i * C + c] += hn[(size_t)i * C + c];

        /* the feed forward: norm, gated silu, down */
        for (int i = 0; i < n; i++) rmsn(hn + (size_t)i * C, x + (size_t)i * C, lnb, C, p->eps);
        if (mmv(p, p->idx_gate[l], hn, C, gate, FF, n, xs, ys) != 0 ||
            mmv(p, p->idx_up[l], hn, C, up, FF, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the feed forward of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            g_be->silu_mul(act + (size_t)i * FF, gate + (size_t)i * FF, up + (size_t)i * FF, FF);
        if (mmv(p, p->idx_down[l], act, FF, hn, C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the feed forward down projection of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            for (int c = 0; c < C; c++) x[(size_t)i * C + c] += hn[(size_t)i * C + c];
    }

    /* the projector: layer norm, 2x2 merge, two matvecs with GELU between */
    if (read_vec(p, p->idx_mm_in_n, lnw) != 0 || read_vec(p, p->idx_mm_in_nb, lnb) != 0) {
        snprintf(err, errcap, "cannot read the projector norm");
        goto fail;
    }
    const float peps = 1e-6f;
    for (int ty = 0; ty < mh; ty++) {
        for (int tx = 0; tx < mw; tx++) {
            float *o = mg + ((size_t)ty * (size_t)mw + (size_t)tx) * (size_t)p->merge_dim;
            for (int dy = 0; dy < merge; dy++) {
                for (int dx = 0; dx < merge; dx++) {
                    const int y = ty * merge + dy, xx = tx * merge + dx;
                    const int i = y * gw + xx;
                    ln1(o + ((size_t)(dy * merge + dx)) * (size_t)C,
                        x + (size_t)i * C, lnw, lnb, C, peps);
                }
            }
        }
    }
    if (mmv(p, p->idx_mm0, mg, p->merge_dim, act, p->merge_dim, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the projector");
        goto fail;
    }
    if (read_vec(p, p->idx_mm0_b, bias) != 0) {
        snprintf(err, errcap, "cannot read the projector bias");
        goto fail;
    }
    for (int i = 0; i < m; i++) {
        float *r = act + (size_t)i * p->merge_dim;
        for (int c = 0; c < p->merge_dim; c++) r[c] = gelu_erf1(r[c] + bias[c]);
    }
    if (mmv(p, p->idx_mm2, act, p->merge_dim, res, p->out_dim, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the last projector matvec");
        goto fail;
    }
    if (read_vec(p, p->idx_mm2_b, bias) != 0) {
        snprintf(err, errcap, "cannot read the last projector bias");
        goto fail;
    }
    for (int i = 0; i < m; i++)
        for (int c = 0; c < p->out_dim; c++) res[(size_t)i * p->out_dim + c] += bias[c];

    out->n_tokens = m;
    out->n_embd = p->out_dim;
    out->grid_w = mw;
    out->grid_h = mh;
    out->n_patches = n;
    out->embd = res;
    out->n_slices = 1;
    out->slice_tokens = m;
    out->slice_grid_w = mw;
    out->slice_grid_h = mh;
    out->seconds = mh_now() - t0;
    res = NULL;
    goto done;

fail:
    free(res);
    res = NULL;
done:
    free(x); free(hn); free(bc); free(cy); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(act); free(mg); free(res); free(we0); free(we1);
    free(tmp); free(lnw); free(lnb); free(qnw); free(knw); free(bias); free(xs); free(ys);
    if (fit.rgb) mh_image_free(&fit);
    if (fit1.rgb) mh_image_free(&fit1);
    return out->embd ? 0 : -1;
}

int vision_lfm3_encode_many(mh_mmproj *p, const mh_image *const *img0,
                            const mh_image *const *img1, int n_slices,
                            mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || !p->open) {
        snprintf(err, errcap, "no usable vision tower");
        return -1;
    }
    if (!img0 || !img1 || n_slices <= 0) {
        snprintf(err, errcap, "the video has no slices");
        return -1;
    }
    for (int g = 0; g < n_slices; g++) {
        if (!img0[g] || !img0[g]->rgb || !img1[g] || !img1[g]->rgb ||
            img0[g]->w <= 0 || img0[g]->h <= 0 ||
            (g > 0 && (img0[g]->w != img0[0]->w || img0[g]->h != img0[0]->h)) ||
            img1[g]->w != img0[0]->w || img1[g]->h != img0[0]->h) {
            snprintf(err, errcap, "the video slices do not have the same size");
            return -1;
        }
    }

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, merge = p->merge;
    const int NH = p->n_head, NKV = p->n_head_kv, HD = p->hd;
    const int group = NH / NKV;
    if (P <= 0 || merge <= 0) {
        snprintf(err, errcap, "the projector has a bad patch or merge size");
        return -1;
    }
    const int tw = img0[0]->w, th = img0[0]->h;
    if (tw % P || th % P) {
        snprintf(err, errcap, "the video frames are not a multiple of the patch size");
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > LFM3V_MAX_PATCHES) {
        snprintf(err, errcap, "a frame of %dx%d makes %d patches, over the %d limit",
                 tw, th, n, LFM3V_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by the merge of %d",
                 gw, gh, merge);
        return -1;
    }
    const int mw = gw / merge, mh = gh / merge, m = mw * mh;
    const size_t total_n = (size_t)n * (size_t)n_slices;
    const size_t total_m = (size_t)m * (size_t)n_slices;
    if (total_n > (size_t)2147483647 || total_m > (size_t)2147483647) {
        snprintf(err, errcap, "too many video tokens for one tower call");
        return -1;
    }
    const size_t max_tok = total_n > total_m ? total_n : total_m;

    float *x    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *hn   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *bc   = mh_alloc(sizeof(float) * total_n * (size_t)3 * (size_t)C);
    float *cy   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *q    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *k    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *vv   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *ao   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *gate = mh_alloc(sizeof(float) * total_n * (size_t)FF);
    float *up   = mh_alloc(sizeof(float) * total_n * (size_t)FF);
    float *act  = mh_alloc(sizeof(float) * total_n * (size_t)FF);
    float *mg   = mh_alloc(sizeof(float) * total_m * (size_t)p->merge_dim);
    float *res  = mh_alloc(sizeof(float) * total_m * (size_t)p->out_dim);
    float *we0  = mh_alloc(sizeof(float) * (size_t)C * 3 * (size_t)P * (size_t)P);
    float *we1  = mh_alloc(sizeof(float) * (size_t)C * 3 * (size_t)P * (size_t)P);
    float *tmp  = mh_alloc(sizeof(float) * (size_t)C);
    float *lnw  = mh_alloc(sizeof(float) * (size_t)C);
    float *lnb  = mh_alloc(sizeof(float) * (size_t)C);
    float *qnw  = mh_alloc(sizeof(float) * (size_t)HD);
    float *knw  = mh_alloc(sizeof(float) * (size_t)HD);
    float *bias = mh_alloc(sizeof(float) * (size_t)(p->merge_dim > FF ? p->merge_dim : FF));
    float **xs  = mh_alloc(sizeof(float *) * max_tok);
    float **ys  = mh_alloc(sizeof(float *) * max_tok);
    if (!x || !hn || !bc || !cy || !q || !k || !vv || !ao || !gate || !up || !act ||
        !mg || !res || !we0 || !we1 || !tmp || !lnw || !lnb || !qnw || !knw || !bias ||
        !xs || !ys) {
        snprintf(err, errcap, "out of memory for a %dx%d video batch (%d slices)",
                 tw, th, n_slices);
        goto fail;
    }
    const double t0 = mh_now();

    /* the patchifier, one temporal pair per slice */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], we0) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    if (p->idx_patch1 >= 0 &&
        ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch1], we1) != 0) {
        snprintf(err, errcap, "cannot read the second patch embedding");
        goto fail;
    }
    const size_t pv = (size_t)3 * (size_t)P * (size_t)P;
    float patch[3 * 64 * 64];
    if (pv > sizeof patch / sizeof patch[0]) {
        snprintf(err, errcap, "patch %d is too large", P);
        goto fail;
    }
    for (int g = 0; g < n_slices; g++) {
        const mh_image *src = img0[g], *src1 = img1[g];
        for (int py = 0; py < gh; py++) {
            for (int px = 0; px < gw; px++) {
                size_t kk = 0;
                for (int c = 0; c < 3; c++)
                    for (int ky = 0; ky < P; ky++)
                        for (int kx = 0; kx < P; kx++) {
                            const int y = py * P + ky, xx = px * P + kx;
                            const float u = src->rgb[((size_t)y * (size_t)src->w + (size_t)xx) * 3 + (size_t)c];
                            patch[kk++] = (u - p->mean[c]) / p->std[c];
                        }
                const size_t at = (size_t)g * (size_t)n + (size_t)py * (size_t)gw + (size_t)px;
                float *dst = x + at * (size_t)C;
                g_be->matvec_f32(dst, we0, patch, C, (int)pv);
                if (p->idx_patch1 >= 0) {
                    size_t kk2 = 0;
                    for (int c = 0; c < 3; c++)
                        for (int ky = 0; ky < P; ky++)
                            for (int kx = 0; kx < P; kx++) {
                                const int y = py * P + ky, xx = px * P + kx;
                                const float u = src1->rgb[((size_t)y * (size_t)src1->w + (size_t)xx) * 3 + (size_t)c];
                                patch[kk2++] = (u - p->mean[c]) / p->std[c];
                            }
                    g_be->matvec_f32(tmp, we1, patch, C, (int)pv);
                    for (int j = 0; j < C; j++) dst[j] += tmp[j];
                }
            }
        }
    }

    if (read_vec(p, p->idx_emb_norm, lnw) != 0) {
        snprintf(err, errcap, "cannot read the embedding norm");
        goto fail;
    }
    for (size_t i = 0; i < total_n; i++)
        rmsn(x + i * (size_t)C, x + i * (size_t)C, lnw, C, p->eps);

    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec(p, p->idx_ln1[l], lnw) != 0 ||
            read_vec(p, p->idx_ln2[l], lnb) != 0) {
            snprintf(err, errcap, "cannot read the norms of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            rmsn(hn + i * (size_t)C, x + i * (size_t)C, lnw, C, p->eps);

        if (p->idx_conv_in[l] >= 0) {
            if (mmv(p, p->idx_conv_in[l], hn, C, bc, 3 * C, (int)total_n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the conv input projection of layer %d", l);
                goto fail;
            }
            if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_conv_sp[l]], we1) != 0) {
                snprintf(err, errcap, "cannot read the 3x3 convolution of layer %d", l);
                goto fail;
            }
            for (int g = 0; g < n_slices; g++) {
                const size_t base = (size_t)g * (size_t)n;
                for (int py = 0; py < gh; py++) {
                    for (int px = 0; px < gw; px++) {
                        const int i = py * gw + px;
                        const float *pi = bc + (base + (size_t)i) * (size_t)3 * (size_t)C;
                        for (int c = 0; c < C; c++) {
                            double acc = 0.0;
                            for (int ky = -1; ky <= 1; ky++) {
                                const int yy = py + ky;
                                if (yy < 0 || yy >= gh) continue;
                                for (int kx = -1; kx <= 1; kx++) {
                                    const int xx = px + kx;
                                    if (xx < 0 || xx >= gw) continue;
                                    const int j = yy * gw + xx;
                                    const float gv = bc[(base + (size_t)j) * (size_t)3 * (size_t)C + (size_t)c] *
                                                     bc[(base + (size_t)j) * (size_t)3 * (size_t)C + (size_t)2 * (size_t)C + (size_t)c];
                                    acc += (double)we1[(size_t)c * 9 + (size_t)(ky + 1) * 3 + (size_t)(kx + 1)] * gv;
                                }
                            }
                            cy[(base + (size_t)i) * (size_t)C + (size_t)c] = pi[C + c] * (float)acc;
                        }
                    }
                }
            }
            if (mmv(p, p->idx_conv_out[l], cy, C, hn, C, (int)total_n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the conv output projection of layer %d", l);
                goto fail;
            }
        } else {
            if (mmv(p, p->idx_q[l], hn, C, q, C, (int)total_n, xs, ys) != 0 ||
                mmv(p, p->idx_k[l], hn, C, k, C, (int)total_n, xs, ys) != 0 ||
                mmv(p, p->idx_v[l], hn, C, vv, C, (int)total_n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention projections of layer %d", l);
                goto fail;
            }
            if (read_vec(p, p->idx_qn[l], qnw) != 0 || read_vec(p, p->idx_kn[l], knw) != 0) {
                snprintf(err, errcap, "cannot read the qk norms of layer %d", l);
                goto fail;
            }
            for (int g = 0; g < n_slices; g++) {
                const size_t base = (size_t)g * (size_t)n;
                for (int i = 0; i < n; i++) {
                    const int py = i / gw, px = i % gw;
                    const size_t row = (base + (size_t)i) * (size_t)C;
                    for (int h = 0; h < NH; h++)
                        rmsn(q + row + (size_t)h * (size_t)HD,
                             q + row + (size_t)h * (size_t)HD, qnw, HD, p->eps);
                    for (int h = 0; h < NKV; h++)
                        rmsn(k + row + (size_t)h * (size_t)HD,
                             k + row + (size_t)h * (size_t)HD, knw, HD, p->eps);
                    rope2d(q + row, NH, HD, py, px);
                    rope2d(k + row, NKV, HD, py, px);
                }
                vjob j = { p, q + base * (size_t)C, k + base * (size_t)C,
                          vv + base * (size_t)C, ao + base * (size_t)C,
                          n, NH, NKV, HD, group, C };
                ws_pool_map(&p->ws, att_one, &j, n);
            }
            if (mmv(p, p->idx_out[l], ao, C, hn, C, (int)total_n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the attention output of layer %d", l);
                goto fail;
            }
        }
        for (size_t i = 0; i < total_n; i++)
            for (int c = 0; c < C; c++)
                x[i * (size_t)C + (size_t)c] += hn[i * (size_t)C + (size_t)c];

        for (size_t i = 0; i < total_n; i++)
            rmsn(hn + i * (size_t)C, x + i * (size_t)C, lnb, C, p->eps);
        if (mmv(p, p->idx_gate[l], hn, C, gate, FF, (int)total_n, xs, ys) != 0 ||
            mmv(p, p->idx_up[l], hn, C, up, FF, (int)total_n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the feed forward of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            g_be->silu_mul(act + i * (size_t)FF, gate + i * (size_t)FF,
                           up + i * (size_t)FF, FF);
        if (mmv(p, p->idx_down[l], act, FF, hn, C, (int)total_n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the feed forward down projection of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            for (int c = 0; c < C; c++)
                x[i * (size_t)C + (size_t)c] += hn[i * (size_t)C + (size_t)c];
    }

    /* the projector: one norm and merge for each slice, then batched matvecs */
    if (read_vec(p, p->idx_mm_in_n, lnw) != 0 || read_vec(p, p->idx_mm_in_nb, lnb) != 0) {
        snprintf(err, errcap, "cannot read the projector norm");
        goto fail;
    }
    const float peps = 1e-6f;
    for (int g = 0; g < n_slices; g++) {
        const size_t base = (size_t)g * (size_t)n;
        const size_t mbase = (size_t)g * (size_t)m;
        for (int ty = 0; ty < mh; ty++) {
            for (int tx = 0; tx < mw; tx++) {
                float *o = mg + (mbase + (size_t)ty * (size_t)mw + (size_t)tx) * (size_t)p->merge_dim;
                for (int dy = 0; dy < merge; dy++) {
                    for (int dx = 0; dx < merge; dx++) {
                        const int y = ty * merge + dy, xx = tx * merge + dx;
                        const int i = y * gw + xx;
                        ln1(o + (size_t)(dy * merge + dx) * (size_t)C,
                            x + (base + (size_t)i) * (size_t)C, lnw, lnb, C, peps);
                    }
                }
            }
        }
    }
    if (mmv(p, p->idx_mm0, mg, p->merge_dim, act, p->merge_dim, (int)total_m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the projector");
        goto fail;
    }
    if (read_vec(p, p->idx_mm0_b, bias) != 0) {
        snprintf(err, errcap, "cannot read the projector bias");
        goto fail;
    }
    for (size_t i = 0; i < total_m; i++) {
        float *r = act + i * (size_t)p->merge_dim;
        for (int c = 0; c < p->merge_dim; c++) r[c] = gelu_erf1(r[c] + bias[c]);
    }
    if (mmv(p, p->idx_mm2, act, p->merge_dim, res, p->out_dim, (int)total_m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the last projector matvec");
        goto fail;
    }
    if (read_vec(p, p->idx_mm2_b, bias) != 0) {
        snprintf(err, errcap, "cannot read the last projector bias");
        goto fail;
    }
    for (size_t i = 0; i < total_m; i++)
        for (int c = 0; c < p->out_dim; c++)
            res[i * (size_t)p->out_dim + (size_t)c] += bias[c];

    out->n_tokens = (int)total_m;
    out->n_embd = p->out_dim;
    out->grid_w = mw;
    out->grid_h = mh;
    out->n_patches = (int)total_n;
    out->embd = res;
    out->n_slices = n_slices;
    out->slice_tokens = m;
    out->slice_grid_w = mw;
    out->slice_grid_h = mh;
    out->n_deep = 0;
    out->seconds = mh_now() - t0;
    res = NULL;
    goto done;

fail:
    free(res);
    res = NULL;
done:
    free(x); free(hn); free(bc); free(cy); free(q); free(k); free(vv); free(ao);
    free(gate); free(up); free(act); free(mg); free(res); free(we0); free(we1);
    free(tmp); free(lnw); free(lnb); free(qnw); free(knw); free(bias); free(xs); free(ys);
    if (!out->embd) {
        vision_free(out);
        return -1;
    }
    return 0;
}

int vision_lfm3_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                       mh_vision_out *out, char *err, size_t errcap)
{
    return lfm3_encode2(p, img, NULL, max_pixels, out, err, errcap);
}

int vision_lfm3_encode_pair(mh_mmproj *p, const mh_image *img0, const mh_image *img1,
                            int max_pixels, mh_vision_out *out, char *err, size_t errcap)
{
    return lfm3_encode2(p, img0, img1, max_pixels, out, err, errcap);
}
