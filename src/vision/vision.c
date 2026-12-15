/* vision.c - the vision tower of a VL model's mmproj file.
 *
 * The shape is the qwen3vl merger: a patch embedding, a learned position grid,
 * a stack of pre-norm blocks with a fused qkv and 2D rope, a 2x2 merge, and two
 * matvecs that put the result in the text model's embedding space. The tower
 * reads its weights through its own store, so nothing is copied twice.
 *
 * Every image patch is one token. The tokens stay in raster order, which is
 * what the blocks (per token, plus a permutation-equivariant attention) allow;
 * the merge sorts the four patches of each output token as top left, top right,
 * bottom left, bottom right, which is the order the weights were trained with.
 */
#include "vision/vision.h"

#include <math.h>

#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

#define VISION_MAX_PATCHES (1 << 14)   /* a 2048 x 2048 image at patch 16 */
#define VISION_ROPE_BASE   10000.0

static void gelu(float *x, int n)
{
    /* exact erf, as the reference model defines it */
    const float k = 0.7071067811865476f;
    for (int i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * k));
}

static void layernorm(float *out, const float *x, const float *w, const float *b,
                      int n, float eps)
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

/* one matvec for every token of the image: one read of the weights, n_tok uses */
static int mmv(mh_mmproj *p, int idx, float *x, int xstride, float *y, int ystride,
               int n_tok, float **xs, float **ys)
{
    if (idx < 0) return -1;
    for (int i = 0; i < n_tok; i++) {
        xs[i] = x + (size_t)i * (size_t)xstride;
        ys[i] = y + (size_t)i * (size_t)ystride;
    }
    return ws_matvec_batch(&p->ws, g_be, &p->g.tensors[idx],
                           (const float *const *)xs, n_tok, ys);
}

static void add_bias(float *y, int stride, int n_tok, const float *b, int n)
{
    if (!b) return;
    for (int i = 0; i < n_tok; i++) {
        float *r = y + (size_t)i * (size_t)stride;
        for (int j = 0; j < n; j++) r[j] += b[j];
    }
}

static int read_vec(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_read_vector(&p->ws, g_be, &p->g.tensors[idx], dst);
}

/* cos and sin of one axis, per patch position: pair i uses freq i % (half/2) */
static void pos_tables(float *cs, float *sn, int n_pos, int half)
{
    const int q = half / 2;
    for (int p = 0; p < n_pos; p++) {
        for (int i = 0; i < half; i++) {
            const double f = pow(VISION_ROPE_BASE, -2.0 * (double)(i % q) / (double)half);
            const double a = (double)p * f;
            cs[(size_t)p * half + i] = (float)cos(a);
            sn[(size_t)p * half + i] = (float)sin(a);
        }
    }
}

/* 2D rope: the first half of the pairs turn with the row, the rest with the
 * column, and a pair (i, i + half) turns together */
static void rope2d(float *v, int n_head, int hd, int half,
                   const float *cr, const float *sr, const float *cc, const float *sc)
{
    const int q = half / 2;
    for (int h = 0; h < n_head; h++) {
        float *x = v + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; i++) {
            const int use_row = i < q;
            const float c = use_row ? cr[i] : cc[i - q];
            const float s = use_row ? sr[i] : sc[i - q];
            const float x0 = x[i], x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
    }
}

/* copy the four patches of each output token into one row, 4 * width wide */
static void merge_patches(const float *x, int C, int gh, int gw, int merge,
                          float *dst)
{
    const int th = gh / merge, tw = gw / merge;
    const int row = merge * merge * C;   /* one row holds every patch of the tile */
    for (int ty = 0; ty < th; ty++) {
        for (int tx = 0; tx < tw; tx++) {
            float *o = dst + ((size_t)ty * (size_t)tw + (size_t)tx) * (size_t)row;
            for (int dy = 0; dy < merge; dy++) {
                for (int dx = 0; dx < merge; dx++) {
                    const int y = ty * merge + dy, xx = tx * merge + dx;
                    const float *src = x + ((size_t)y * (size_t)gw + (size_t)xx) * (size_t)C;
                    memcpy(o + ((size_t)(dy * merge + dx)) * (size_t)C, src,
                           sizeof(float) * (size_t)C);
                }
            }
        }
    }
}

int vision_target_size(int w, int h, int factor, int max_pixels, int *tw, int *th)
{
    if (w <= 0 || h <= 0 || factor <= 0) return -1;
    const double f = (double)factor;
    int wb = (int)(round((double)w / f) * f);
    int hb = (int)(round((double)h / f) * f);
    if (wb < factor) wb = factor;
    if (hb < factor) hb = factor;
    const double px = (double)wb * (double)hb;
    if (px > (double)max_pixels) {
        const double beta = sqrt((double)w * (double)h / (double)max_pixels);
        wb = (int)(floor((double)w / beta / f) * f);
        hb = (int)(floor((double)h / beta / f) * f);
    } else if (px < 65536.0) {
        const double beta = sqrt(65536.0 / ((double)w * (double)h));
        wb = (int)(ceil((double)w * beta / f) * f);
        hb = (int)(ceil((double)h * beta / f) * f);
    }
    if (wb < factor) wb = factor;
    if (hb < factor) hb = factor;
    *tw = wb;
    *th = hb;
    return 0;
}

static void *xalloc(size_t n, int *ok)
{
    void *p = mh_alloc(n);
    if (!p) *ok = 0;
    return p;
}

int vision_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                  mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || !p->open) {
        snprintf(err, errcap, "no usable vision tower");
        return -1;
    }
    if (p->type == MH_MMPROJ_GEMMA4V)
        return vision_gemma4_encode(p, img, max_pixels, out, err, errcap);
    if (p->type == MH_MMPROJ_KIMIVL)
        return vision_kimivl_encode(p, img, max_pixels, out, err, errcap);
    if (p->type == MH_MMPROJ_LFM3VL)
        return vision_lfm3_encode(p, img, max_pixels, out, err, errcap);
    if (p->type != MH_MMPROJ_QWEN3VL) {
        snprintf(err, errcap, "no usable vision tower");
        return -1;
    }
    if (!img || !img->rgb || img->w <= 0 || img->h <= 0) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }
    if (max_pixels <= 0) max_pixels = (768 * 768);

    const int C = p->n_embd, FF = p->n_ff, P = p->patch;
    /* patch and merge come from the projector file: zero would divide below */
    if (P <= 0 || p->merge <= 0 || p->merge > 8) {
        snprintf(err, errcap, "the projector has a bad patch or merge size (%d, %u)",
                 P, p->merge);
        return -1;
    }
    const int factor = P * p->merge;

    int tw = 0, th = 0;
    if (vision_target_size(img->w, img->h, factor, max_pixels, &tw, &th) != 0) {
        snprintf(err, errcap, "cannot size the image for this tower");
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > VISION_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, VISION_MAX_PATCHES);
        return -1;
    }
    if (gh % p->merge || gw % p->merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by the merge of %d",
                 gw, gh, p->merge);
        return -1;
    }
    const int m = n / (p->merge * p->merge);

    mh_image fit;
    memset(&fit, 0, sizeof fit);
    if (tw != img->w || th != img->h) {
        if (mh_image_resize(img, tw, th, &fit, err, errcap) != 0) return -1;
    }
    const mh_image *src = (tw != img->w || th != img->h) ? &fit : img;

    int ok = 1;
    float *x     = xalloc(sizeof(float) * (size_t)n * C, &ok);
    float *hn    = xalloc(sizeof(float) * (size_t)n * C, &ok);
    float *qkv   = xalloc(sizeof(float) * (size_t)n * (size_t)3 * C, &ok);
    float *ao    = xalloc(sizeof(float) * (size_t)n * C, &ok);
    float *act   = xalloc(sizeof(float) * (size_t)n * FF, &ok);
    float *att   = xalloc(sizeof(float) * (size_t)n, &ok);
    float *mg    = xalloc(sizeof(float) * (size_t)n * C, &ok);
    float *hid   = xalloc(sizeof(float) * (size_t)m * (size_t)p->merge_dim, &ok);
    float *res   = xalloc(sizeof(float) * (size_t)m * (size_t)p->out_dim, &ok);
    float *weff  = xalloc(sizeof(float) * (size_t)C * (size_t)3 * P * P, &ok);
    float *w2    = xalloc(sizeof(float) * (size_t)C * (size_t)3 * P * P, &ok);
    float *pbias = xalloc(sizeof(float) * C, &ok);
    size_t bmax = (size_t)FF;
    if (bmax < (size_t)(3 * C)) bmax = (size_t)(3 * C);
    if (bmax < (size_t)p->merge_dim) bmax = (size_t)p->merge_dim;
    if (bmax < (size_t)p->out_dim) bmax = (size_t)p->out_dim;
    float *bias  = xalloc(sizeof(float) * bmax, &ok);
    float *lnw   = xalloc(sizeof(float) * C, &ok);
    float *lnb   = xalloc(sizeof(float) * C, &ok);
    float *csr   = xalloc(sizeof(float) * (size_t)gh * (size_t)(p->hd / 2), &ok);
    float *snr   = xalloc(sizeof(float) * (size_t)gh * (size_t)(p->hd / 2), &ok);
    float *csc   = xalloc(sizeof(float) * (size_t)gw * (size_t)(p->hd / 2), &ok);
    float *snc   = xalloc(sizeof(float) * (size_t)gw * (size_t)(p->hd / 2), &ok);
    float **xs   = xalloc(sizeof(float *) * (size_t)n, &ok);
    float **ys   = xalloc(sizeof(float *) * (size_t)n, &ok);
    float *pos   = xalloc(sizeof(float) * (size_t)p->pos_count * C, &ok);
    if (!ok) {
        snprintf(err, errcap, "out of memory for a %dx%d image (%d patches)", tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    /* the patch embedding is a conv3d with a temporal kernel of 2, which the
     * file stores as two conv2d weights; a still image uses both on one frame */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], weff) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    if (p->idx_patch1 >= 0) {
        if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch1], w2) != 0) {
            snprintf(err, errcap, "cannot read the second patch embedding");
            goto fail;
        }
        const size_t nw = (size_t)C * (size_t)3 * P * P;
        for (size_t i = 0; i < nw; i++) weff[i] += w2[i];
    }
    if (read_vec(p, p->idx_patch_b, pbias) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding bias");
        goto fail;
    }

    /* one token per patch, in raster order. The inner order is channel, then
     * row, then column, which is how the weight rows are laid out. */
    const size_t pv = (size_t)3 * P * P;
    float patch[3 * 64 * 64];
    if (pv > sizeof patch / sizeof patch[0]) {
        snprintf(err, errcap, "patch %d is too large", P);
        goto fail;
    }
    for (int py = 0; py < gh; py++) {
        for (int px = 0; px < gw; px++) {
            size_t k = 0;
            for (int c = 0; c < 3; c++) {
                for (int ky = 0; ky < P; ky++) {
                    for (int kx = 0; kx < P; kx++) {
                        const int y = py * P + ky, xx = px * P + kx;
                        const float v = src->rgb[((size_t)y * (size_t)src->w + (size_t)xx) * 3 + (size_t)c];
                        patch[k++] = (v - p->mean[c]) / p->std[c];
                    }
                }
            }
            float *row = x + ((size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
            g_be->matvec_f32(row, weff, patch, C, (int)pv);
            for (int j = 0; j < C; j++) row[j] += pbias[j];
        }
    }

    /* the learned position grid is 48 x 48; another grid is read from it with
     * bilinear weights and the corners pinned (align_corners) */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_pos], pos) != 0) {
        snprintf(err, errcap, "cannot read the position grid");
        goto fail;
    }
    {
        const int side = p->pos_side;
        for (int y = 0; y < gh; y++) {
            const float fy = gh > 1 ? (float)y * (float)(side - 1) / (float)(gh - 1) : 0.0f;
            const int y0 = (int)fy;
            const int y1 = y0 + 1 < side ? y0 + 1 : y0;
            const float wy = fy - (float)y0;
            for (int xx = 0; xx < gw; xx++) {
                const float fx = gw > 1 ? (float)xx * (float)(side - 1) / (float)(gw - 1) : 0.0f;
                const int x0 = (int)fx;
                const int x1 = x0 + 1 < side ? x0 + 1 : x0;
                const float wx = fx - (float)x0;
                const float *p00 = pos + ((size_t)y0 * (size_t)side + (size_t)x0) * (size_t)C;
                const float *p01 = pos + ((size_t)y0 * (size_t)side + (size_t)x1) * (size_t)C;
                const float *p10 = pos + ((size_t)y1 * (size_t)side + (size_t)x0) * (size_t)C;
                const float *p11 = pos + ((size_t)y1 * (size_t)side + (size_t)x1) * (size_t)C;
                float *row = x + ((size_t)y * (size_t)gw + (size_t)xx) * (size_t)C;
                for (int j = 0; j < C; j++) {
                    const float a = p00[j] + (p01[j] - p00[j]) * wx;
                    const float b = p10[j] + (p11[j] - p10[j]) * wx;
                    row[j] += a + (b - a) * wy;
                }
            }
        }
    }

    const int half = p->hd / 2;
    pos_tables(csr, snr, gh, half);
    pos_tables(csc, snc, gw, half);

    for (int l = 0; l < p->n_layer; l++) {
        /* attention: pre-norm, fused qkv with one bias, full attention */
        if (read_vec(p, p->idx_ln1[l], lnw) != 0 || read_vec(p, p->idx_ln1_b[l], lnb) != 0) {
            snprintf(err, errcap, "cannot read layer %d norms", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            layernorm(hn + (size_t)i * C, x + (size_t)i * C, lnw, lnb, C, p->eps);
        if (read_vec(p, p->idx_qkv_b[l], bias) != 0) {
            snprintf(err, errcap, "cannot read layer %d qkv bias", l);
            goto fail;
        }
        if (mmv(p, p->idx_qkv[l], hn, C, qkv, 3 * C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run layer %d qkv", l);
            goto fail;
        }
        add_bias(qkv, 3 * C, n, bias, 3 * C);
        for (int i = 0; i < n; i++) {
            const int y = i / gw, xx = i % gw;
            float *row = qkv + (size_t)i * 3 * C;
            rope2d(row, p->n_head, p->hd, half, csr + (size_t)y * half, snr + (size_t)y * half,
                   csc + (size_t)xx * half, snc + (size_t)xx * half);
            rope2d(row + C, p->n_head, p->hd, half, csr + (size_t)y * half,
                   snr + (size_t)y * half, csc + (size_t)xx * half, snc + (size_t)xx * half);
        }
        {
            const float scale = 1.0f / sqrtf((float)p->hd);
            for (int h = 0; h < p->n_head; h++) {
                for (int i = 0; i < n; i++) {
                    const float *qi = qkv + (size_t)i * 3 * C + (size_t)h * p->hd;
                    for (int j = 0; j < n; j++) {
                        const float *kj = qkv + (size_t)j * 3 * C + C + (size_t)h * p->hd;
                        att[j] = g_be->dot_f32(qi, kj, p->hd) * scale;
                    }
                    g_be->softmax(att, n);
                    float *o = ao + (size_t)i * C + (size_t)h * p->hd;
                    memset(o, 0, sizeof(float) * (size_t)p->hd);
                    for (int j = 0; j < n; j++) {
                        const float *vj = qkv + (size_t)j * 3 * C + 2 * C + (size_t)h * p->hd;
                        g_be->vec_scale_add(o, vj, att[j], p->hd);
                    }
                }
            }
        }
        if (read_vec(p, p->idx_out_b[l], bias) != 0) {
            snprintf(err, errcap, "cannot read layer %d attention bias", l);
            goto fail;
        }
        if (mmv(p, p->idx_out[l], ao, C, hn, C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run layer %d attention output", l);
            goto fail;
        }
        add_bias(hn, C, n, bias, C);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < C; j++) x[(size_t)i * C + j] += hn[(size_t)i * C + j];

        /* feed forward: pre-norm, gelu, second residual */
        if (read_vec(p, p->idx_ln2[l], lnw) != 0 || read_vec(p, p->idx_ln2_b[l], lnb) != 0) {
            snprintf(err, errcap, "cannot read layer %d ffn norms", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            layernorm(hn + (size_t)i * C, x + (size_t)i * C, lnw, lnb, C, p->eps);
        if (read_vec(p, p->idx_up_b[l], bias) != 0) {
            snprintf(err, errcap, "cannot read layer %d ffn up bias", l);
            goto fail;
        }
        if (mmv(p, p->idx_up[l], hn, C, act, FF, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run layer %d ffn up", l);
            goto fail;
        }
        add_bias(act, FF, n, bias, FF);
        gelu(act, n * FF);
        if (read_vec(p, p->idx_down_b[l], bias) != 0) {
            snprintf(err, errcap, "cannot read layer %d ffn down bias", l);
            goto fail;
        }
        if (mmv(p, p->idx_down[l], act, FF, hn, C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run layer %d ffn down", l);
            goto fail;
        }
        add_bias(hn, C, n, bias, C);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < C; j++) x[(size_t)i * C + j] += hn[(size_t)i * C + j];

        /* deepstack: the text model also reads this layer's merged output */
        for (int d = 0; d < p->n_deep; d++) {
            if (p->deep_layer[d] != l) continue;
            merge_patches(x, C, gh, gw, p->merge, mg);
            /* the deepstack norm has one weight per merged value: read it in
             * full, then the bias, and norm each merged row with both */
            {
                float *dnw = xalloc(sizeof(float) * (size_t)p->merge_dim, &ok);
                float *dnb = xalloc(sizeof(float) * (size_t)p->merge_dim, &ok);
                if (!ok || !dnw || !dnb) {
                    free(dnw); free(dnb);
                    snprintf(err, errcap, "out of memory for deepstack");
                    goto fail;
                }
                const int rcw = read_vec(p, p->idx_ds_norm[d], dnw);
                const int rcb = read_vec(p, p->idx_ds_norm_b[d], dnb);
                if (rcw != 0 || rcb != 0) {
                    free(dnw); free(dnb);
                    snprintf(err, errcap, "cannot read deepstack %d norm", d);
                    goto fail;
                }
                for (int i = 0; i < m; i++)
                    layernorm(hid + (size_t)i * p->merge_dim, mg + (size_t)i * p->merge_dim,
                              dnw, dnb, p->merge_dim, p->eps);
                free(dnw);
                free(dnb);
            }
            if (read_vec(p, p->idx_ds_fc1_b[d], bias) != 0) {
                snprintf(err, errcap, "cannot read deepstack %d fc1 bias", d);
                goto fail;
            }
            if (mmv(p, p->idx_ds_fc1[d], hid, p->merge_dim, mg, p->merge_dim, m, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run deepstack %d fc1", d);
                goto fail;
            }
            add_bias(mg, p->merge_dim, m, bias, p->merge_dim);
            gelu(mg, m * p->merge_dim);
            if (read_vec(p, p->idx_ds_fc2_b[d], bias) != 0) {
                snprintf(err, errcap, "cannot read deepstack %d fc2 bias", d);
                goto fail;
            }
            if (mmv(p, p->idx_ds_fc2[d], mg, p->merge_dim, res, p->out_dim, m, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run deepstack %d fc2", d);
                goto fail;
            }
            add_bias(res, p->out_dim, m, bias, p->out_dim);
            out->deep[d] = xalloc(sizeof(float) * (size_t)m * (size_t)p->out_dim, &ok);
            if (!ok) {
                snprintf(err, errcap, "out of memory for the deepstack rows");
                goto fail;
            }
            memcpy(out->deep[d], res, sizeof(float) * (size_t)m * (size_t)p->out_dim);
        }
    }

    /* the last norm, the 2x2 merge, and the two matvecs into text space */
    if (read_vec(p, p->idx_post_ln, lnw) != 0 || read_vec(p, p->idx_post_ln_b, lnb) != 0) {
        snprintf(err, errcap, "cannot read the final norm");
        goto fail;
    }
    for (int i = 0; i < n; i++)
        layernorm(hn + (size_t)i * C, x + (size_t)i * C, lnw, lnb, C, p->eps);
    merge_patches(hn, C, gh, gw, p->merge, mg);
    if (read_vec(p, p->idx_mm0_b, bias) != 0) {
        snprintf(err, errcap, "cannot read mm.0 bias");
        goto fail;
    }
    if (mmv(p, p->idx_mm0, mg, p->merge_dim, hid, p->merge_dim, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run mm.0");
        goto fail;
    }
    add_bias(hid, p->merge_dim, m, bias, p->merge_dim);
    gelu(hid, m * p->merge_dim);
    if (read_vec(p, p->idx_mm2_b, bias) != 0) {
        snprintf(err, errcap, "cannot read mm.2 bias");
        goto fail;
    }
    if (mmv(p, p->idx_mm2, hid, p->merge_dim, res, p->out_dim, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run mm.2");
        goto fail;
    }
    add_bias(res, p->out_dim, m, bias, p->out_dim);

    out->embd = xalloc(sizeof(float) * (size_t)m * (size_t)p->out_dim, &ok);
    if (!ok) {
        snprintf(err, errcap, "out of memory for the image rows");
        goto fail;
    }
    memcpy(out->embd, res, sizeof(float) * (size_t)m * (size_t)p->out_dim);
    out->n_tokens = m;
    out->n_embd = p->out_dim;
    out->grid_h = gh / p->merge;
    out->grid_w = gw / p->merge;
    out->n_patches = n;
    out->n_deep = p->n_deep;
    out->seconds = mh_now() - t0;

    free(weff); free(w2); free(pbias); free(pos);
    free(x); free(hn); free(qkv); free(ao); free(act); free(att);
    free(mg); free(hid); free(res);
    free(bias); free(lnw); free(lnb);
    free(csr); free(snr); free(csc); free(snc);
    free(xs); free(ys);
    mh_image_free(&fit);
    return 0;

fail:
    free(weff); free(w2); free(pbias); free(pos);
    free(x); free(hn); free(qkv); free(ao); free(act); free(att);
    free(mg); free(hid); free(res);
    free(bias); free(lnw); free(lnb);
    free(csr); free(snr); free(csc); free(snc);
    free(xs); free(ys);
    mh_image_free(&fit);
    vision_free(out);
    return -1;
}

void vision_free(mh_vision_out *o)
{
    if (!o) return;
    free(o->embd);
    for (int i = 0; i < o->n_deep; i++) free(o->deep[i]);
    memset(o, 0, sizeof *o);
}
