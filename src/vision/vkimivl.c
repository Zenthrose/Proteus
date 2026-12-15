/* vkimivl.c - the kimivl tower (MoonViT).
 *
 * A patch conv with a bias, a learned 64x64 position grid read with bilinear
 * weights (corners not pinned), 27 pre-norm blocks with separate q/k/v and a
 * layer norm before each half block, a plain 2D rope (the first 36 values turn
 * with the column, the rest with the row), then a 2x2 patch merge, one layer
 * norm per patch, and a two matvec mlp into the text space.
 *
 * Every patch sees every other patch: there is no attention mask.
 */
#include "vision/vision.h"

#include <float.h>
#include <math.h>

#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

#define VK_MAX_PATCHES (1 << 12)
#define VK_THETA       10000.0

static float gelu_tanh1(float x)
{
    const double d = (double)x, k = 0.7978845608028654;
    return (float)(0.5 * d * (1.0 + tanh(k * (d + 0.044715 * d * d * d))));
}

/* layer norm: mean and biased variance over the row, then the weight and bias */
static void ln(float *out, const float *x, const float *w, const float *b, int n, float eps)
{
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    for (int i = 0; i < n; i++) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    const float r = (float)(1.0 / sqrt(var + (double)eps));
    for (int i = 0; i < n; i++)
        out[i] = ((float)((double)x[i] - mean) * r) * w[i] + b[i];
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

int vision_kimivl_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                         mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!img || !img->rgb || img->w <= 0 || img->h <= 0) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }
    if (max_pixels <= 0) max_pixels = (768 * 768);

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, HD = p->hd, NH = p->n_head;
    const int merge = p->merge > 0 ? p->merge : 2;
    const int factor = P * merge;

    int tw = 0, th = 0;
    if (vision_target_size(img->w, img->h, factor, max_pixels, &tw, &th) != 0) {
        snprintf(err, errcap, "cannot size the image for this tower");
        return -1;
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > VK_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, VK_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by %d", gw, gh, merge);
        return -1;
    }
    const int m = (gw / merge) * (gh / merge), mrow = C * merge * merge;

    mh_image fit;
    memset(&fit, 0, sizeof fit);
    if (tw != img->w || th != img->h) {
        if (mh_image_resize(img, tw, th, &fit, err, errcap) != 0) return -1;
    }
    const mh_image *src = (tw != img->w || th != img->h) ? &fit : img;

    int ok = 1;
    float *x    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *hn   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *q    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *k    = mh_alloc(sizeof(float) * (size_t)n * C);
    float *vv   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *ao   = mh_alloc(sizeof(float) * (size_t)n * C);
    float *up   = mh_alloc(sizeof(float) * (size_t)n * FF);
    float *sc   = mh_alloc(sizeof(float) * (size_t)n);
    float *mg   = mh_alloc(sizeof(float) * (size_t)m * (size_t)mrow);
    float *mg2  = mh_alloc(sizeof(float) * (size_t)m * (size_t)mrow);
    float *res  = mh_alloc(sizeof(float) * (size_t)m * (size_t)p->out_dim);
    float *pos  = mh_alloc(sizeof(float) * (size_t)p->pos_rows * C);
    float *weff = mh_alloc(sizeof(float) * (size_t)C * 3 * P * P);
    float *pw   = mh_alloc(sizeof(float) * C);
    float *pb   = mh_alloc(sizeof(float) * C);
    float *w2   = mh_alloc(sizeof(float) * C);
    /* the widest bias of the tower: the mlp of the projector is 4608 wide */
    const size_t bwide = (size_t)(mrow > FF ? mrow : FF) + (size_t)C;
    float *b2   = mh_alloc(sizeof(float) * bwide);
    float **xs  = mh_alloc(sizeof(float *) * (size_t)n);
    float **ys  = mh_alloc(sizeof(float *) * (size_t)n);
    if (!x || !hn || !q || !k || !vv || !ao || !up || !sc || !mg || !mg2 || !res ||
        !pos || !weff || !pw || !pb || !w2 || !b2 || !xs || !ys)
        ok = 0;
    if (!ok) {
        snprintf(err, errcap, "out of memory for a %dx%d image (%d patches)", tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    /* the patch conv: one PxP window per token, input in -1..1 */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], weff) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    if (read_vec_row(p, p->idx_patch_b, pb) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding bias");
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
            g_be->matvec_f32(dst, weff, patch, C, (int)pv);
            for (int j = 0; j < C; j++) dst[j] += pb[j];
        }
    }

    /* the learned position grid is 64 x 64; another grid is read from it with
     * bilinear weights that do not pin the corners */
    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_pos], pos) != 0) {
        snprintf(err, errcap, "cannot read the position grid");
        goto fail;
    }
    {
        const int side = p->pos_side;
        for (int py = 0; py < gh; py++) {
            const double fy = ((double)py + 0.5) * (double)side / (double)gh - 0.5;
            int y0 = (int)floor(fy);
            if (y0 < 0) y0 = 0;
            if (y0 > side - 1) y0 = side - 1;
            const int y1 = y0 + 1 < side ? y0 + 1 : y0;
            const float wy = (float)(fy - (double)y0);
            for (int px = 0; px < gw; px++) {
                const double fx = ((double)px + 0.5) * (double)side / (double)gw - 0.5;
                int x0 = (int)floor(fx);
                if (x0 < 0) x0 = 0;
                if (x0 > side - 1) x0 = side - 1;
                const int x1 = x0 + 1 < side ? x0 + 1 : x0;
                const float wx = (float)(fx - (double)x0);
                const float *r00 = pos + ((size_t)y0 * (size_t)side + (size_t)x0) * C;
                const float *r01 = pos + ((size_t)y0 * (size_t)side + (size_t)x1) * C;
                const float *r10 = pos + ((size_t)y1 * (size_t)side + (size_t)x0) * C;
                const float *r11 = pos + ((size_t)y1 * (size_t)side + (size_t)x1) * C;
                float *dst = x + ((size_t)py * (size_t)gw + (size_t)px) * (size_t)C;
                for (int j = 0; j < C; j++) {
                    const float a = r00[j] + (r01[j] - r00[j]) * wx;
                    const float b = r10[j] + (r11[j] - r10[j]) * wx;
                    dst[j] += a + (b - a) * wy;
                }
            }
        }
    }

    trace_dump("x0", x, (size_t)n * C);
    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec_row(p, p->idx_ln1[l], pw) != 0 || read_vec_row(p, p->idx_ln1_b[l], pb) != 0) {
            snprintf(err, errcap, "cannot read the attention norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++) ln(hn + (size_t)i * C, x + (size_t)i * C, pw, pb, C, p->eps);

        for (int w = 0; w < 3; w++) {
            const int idx = w == 0 ? p->idx_q[l] : w == 1 ? p->idx_k[l] : p->idx_v[l];
            const int bidx = w == 0 ? p->idx_q_b[l] : w == 1 ? p->idx_k_b[l] : p->idx_v_b[l];
            float *dst = w == 0 ? q : w == 1 ? k : vv;
            if (read_vec_row(p, bidx, b2) != 0) {
                snprintf(err, errcap, "cannot read a qkv bias of layer %d", l);
                goto fail;
            }
            if (mv(p, idx, hn, C, dst, C, n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the qkv projection of layer %d", l);
                goto fail;
            }
            for (int i = 0; i < n; i++)
                for (int j = 0; j < C; j++) dst[(size_t)i * C + j] += b2[j];
        }

        if (l == 0) {
            trace_dump("h0", hn, (size_t)n * C);
            trace_dump("qraw0", q, (size_t)n * C);
        }
        /* plain 2D rope, adjacent pairs: the first half turns with the column */
        for (int i = 0; i < n; i++) {
            const int py = i / gw, px = i % gw;
            for (int h = 0; h < NH; h++) {
                float *qp = q + (size_t)i * C + (size_t)h * HD;
                float *kp = k + (size_t)i * C + (size_t)h * HD;
                for (int half = 0; half < 2; half++) {
                    const int base = half * (HD / 2);
                    const double posi = (double)(half == 0 ? px : py);
                    for (int i2 = 0; i2 < HD / 4; i2++) {
                        const double f = pow(VK_THETA, -2.0 * (double)i2 / (double)(HD / 2));
                        const double a = posi * f;
                        const float c = (float)cos(a), s = (float)sin(a);
                        const int j2 = base + 2 * i2;
                        float a0 = qp[j2], a1 = qp[j2 + 1];
                        qp[j2] = a0 * c - a1 * s;
                        qp[j2 + 1] = a0 * s + a1 * c;
                        a0 = kp[j2]; a1 = kp[j2 + 1];
                        kp[j2] = a0 * c - a1 * s;
                        kp[j2 + 1] = a0 * s + a1 * c;
                    }
                }
            }
        }

        if (l == 0) {
            trace_dump("q0", q, (size_t)n * C);
            trace_dump("k0", k, (size_t)n * C);
        }
        /* every patch attends to every other patch: one softmax per head, over
         * that head's own values, scaled by 1/sqrt(head) */
        {
            const float scale = 1.0f / sqrtf((float)HD);
            for (int h = 0; h < NH; h++) {
                const size_t ho = (size_t)h * (size_t)HD;
                for (int i = 0; i < n; i++) {
                    const float *qi = q + (size_t)i * C + ho;
                    float maxs = -FLT_MAX;
                    for (int j = 0; j < n; j++) {
                        sc[j] = g_be->dot_f32(qi, k + (size_t)j * C + ho, HD) * scale;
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
                        const float w = sc[j] * inv;
                        g_be->vec_scale_add(dst, vv + (size_t)j * C + ho, w, HD);
                    }
                }
            }
        }

        if (l == 0) trace_dump("ao0", ao, (size_t)n * C);
        if (read_vec_row(p, p->idx_out_b[l], b2) != 0) {
            snprintf(err, errcap, "cannot read the attention bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_out[l], ao, C, hn, C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the attention projection of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < C; j++) {
                float *r = x + (size_t)i * C;
                r[j] += hn[(size_t)i * C + j] + b2[j];
            }

        if (l == 0) trace_dump("attn0", x, (size_t)n * C);
        if (read_vec_row(p, p->idx_ln2[l], pw) != 0 || read_vec_row(p, p->idx_ln2_b[l], pb) != 0) {
            snprintf(err, errcap, "cannot read the ffn norm of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++) ln(hn + (size_t)i * C, x + (size_t)i * C, pw, pb, C, p->eps);
        if (read_vec_row(p, p->idx_up_b[l], b2) != 0) {
            snprintf(err, errcap, "cannot read the ffn bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_up[l], hn, C, up, FF, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the ffn up projection of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < FF; j++) up[(size_t)i * FF + j] = gelu_tanh1(up[(size_t)i * FF + j] + b2[j]);
        if (l == 0) trace_dump("ff0", up, (size_t)n * FF);
        if (read_vec_row(p, p->idx_down_b[l], w2) != 0) {
            snprintf(err, errcap, "cannot read the ffn down bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_down[l], up, FF, hn, C, n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the ffn down projection of layer %d", l);
            goto fail;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < C; j++) x[(size_t)i * C + j] += hn[(size_t)i * C + j] + w2[j];
        char tag[32];
        snprintf(tag, sizeof tag, "layer%02d", l);
        trace_dump(tag, x, (size_t)n * C);
    }

    /* the last norm */
    if (read_vec_row(p, p->idx_post_ln, pw) != 0 || read_vec_row(p, p->idx_post_ln_b, pb) != 0) {
        snprintf(err, errcap, "cannot read the final norm");
        goto fail;
    }
    for (int i = 0; i < n; i++) ln(hn + (size_t)i * C, x + (size_t)i * C, pw, pb, C, p->eps);
    trace_dump("postln", hn, (size_t)n * C);

    /* 2x2 merge: the four patches of a token, in the order the file trains */
    {
        const int ow = gw / merge;
        for (int oy = 0; oy < gh / merge; oy++)
            for (int ox = 0; ox < ow; ox++) {
                float *dst = mg + ((size_t)oy * (size_t)ow + (size_t)ox) * (size_t)mrow;
                for (int dy = 0; dy < merge; dy++)
                    for (int dx = 0; dx < merge; dx++) {
                        const size_t at = (size_t)(oy * merge + dy) * (size_t)gw + (size_t)(ox * merge + dx);
                        memcpy(dst + (size_t)(dy * merge + dx) * (size_t)C,
                               hn + at * (size_t)C, sizeof(float) * (size_t)C);
                    }
            }
    }
    trace_dump("merged", mg, (size_t)m * (size_t)mrow);
    /* one layer norm per patch, with its own weight and bias */
    if (read_vec_row(p, p->idx_mm_in_n, pw) != 0 || read_vec_row(p, p->idx_mm_in_nb, pb) != 0) {
        snprintf(err, errcap, "cannot read the projector norm");
        goto fail;
    }
    for (int i = 0; i < m; i++)
        for (int c = 0; c < merge * merge; c++) {
            float *row = mg + (size_t)i * (size_t)mrow + (size_t)c * (size_t)C;
            for (int j = 0; j < C; j++) w2[j] = row[j];
            ln(row, w2, pw, pb, C, p->eps);
        }
    /* the mlp: one matvec, gelu, one matvec */
    if (read_vec_row(p, p->idx_mm1_b, b2) != 0) {
        snprintf(err, errcap, "cannot read the projector bias");
        goto fail;
    }
    if (mv(p, p->idx_mm1, mg, mrow, mg2, mrow, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the first projector matvec");
        goto fail;
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < mrow; j++) mg[(size_t)i * mrow + j] = gelu_tanh1(mg2[(size_t)i * mrow + j] + b2[j]);
    if (read_vec_row(p, p->idx_mm2_b, b2) != 0) {
        snprintf(err, errcap, "cannot read the last projector bias");
        goto fail;
    }
    if (mv(p, p->idx_mm2, mg, mrow, res, p->out_dim, m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the last projector matvec");
        goto fail;
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < p->out_dim; j++) res[(size_t)i * p->out_dim + j] += b2[j];

    trace_dump("rows", res, (size_t)m * (size_t)p->out_dim);
    out->embd = mh_alloc(sizeof(float) * (size_t)m * (size_t)p->out_dim);
    if (!out->embd) {
        snprintf(err, errcap, "out of memory for the image rows");
        goto fail;
    }
    memcpy(out->embd, res, sizeof(float) * (size_t)m * (size_t)p->out_dim);
    out->n_tokens = m;
    out->n_embd = p->out_dim;
    out->grid_h = gh / merge;
    out->grid_w = gw / merge;
    out->n_patches = n;
    out->n_deep = 0;
    out->seconds = mh_now() - t0;

    free(x); free(hn); free(q); free(k); free(vv); free(ao); free(up); free(sc);
    free(mg); free(mg2); free(res); free(pos); free(weff); free(pw); free(pb);
    free(w2); free(b2);
    free(xs); free(ys);
    mh_image_free(&fit);
    return 0;

fail:
    free(x); free(hn); free(q); free(k); free(vv); free(ao); free(up); free(sc);
    free(mg); free(mg2); free(res); free(pos); free(weff); free(pw); free(pb);
    free(w2); free(b2);
    free(xs); free(ys);
    mh_image_free(&fit);
    vision_free(out);
    return -1;
}

int vision_kimivl_encode_many(mh_mmproj *p, const mh_image *const *imgs,
                               int n_slices, mh_vision_out *out,
                               char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || !imgs || n_slices <= 0 || !imgs[0] || !imgs[0]->rgb ||
        imgs[0]->w <= 0 || imgs[0]->h <= 0) {
        snprintf(err, errcap, "the image is empty");
        return -1;
    }

    const int C = p->n_embd, FF = p->n_ff, P = p->patch, HD = p->hd, NH = p->n_head;
    const int merge = p->merge > 0 ? p->merge : 2;
    const int tw = imgs[0]->w, th = imgs[0]->h;
    for (int g = 1; g < n_slices; g++) {
        if (!imgs[g] || !imgs[g]->rgb || imgs[g]->w != tw || imgs[g]->h != th) {
            snprintf(err, errcap, "the tower slices do not have the same size");
            return -1;
        }
    }
    const int gw = tw / P, gh = th / P;
    const int n = gw * gh;
    if (n <= 0 || n > VK_MAX_PATCHES) {
        snprintf(err, errcap, "an image of %dx%d makes %d patches, over the %d limit; "
                              "lower --max-pixels", tw, th, n, VK_MAX_PATCHES);
        return -1;
    }
    if (gh % merge || gw % merge) {
        snprintf(err, errcap, "the patch grid %dx%d does not divide by %d", gw, gh, merge);
        return -1;
    }
    const int out_w = gw / merge, out_h = gh / merge;
    const int m = out_w * out_h, mrow = C * merge * merge;
    const size_t total_n = (size_t)n_slices * (size_t)n;
    const size_t total_m = (size_t)n_slices * (size_t)m;
    if (total_n > ((size_t)1 << 30) || total_m > ((size_t)1 << 30)) {
        snprintf(err, errcap, "too many rows for the image tower");
        return -1;
    }

    int ok = 1;
    float *x    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *hn   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *q    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *k    = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *vv   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *ao   = mh_alloc(sizeof(float) * total_n * (size_t)C);
    float *up   = mh_alloc(sizeof(float) * total_n * (size_t)FF);
    float *sc   = mh_alloc(sizeof(float) * (size_t)n);
    float *mg   = mh_alloc(sizeof(float) * total_m * (size_t)mrow);
    float *mg2  = mh_alloc(sizeof(float) * total_m * (size_t)mrow);
    float *res  = mh_alloc(sizeof(float) * total_m * (size_t)p->out_dim);
    float *pos  = mh_alloc(sizeof(float) * (size_t)p->pos_rows * (size_t)C);
    float *weff = mh_alloc(sizeof(float) * (size_t)C * 3 * (size_t)P * (size_t)P);
    float *pw   = mh_alloc(sizeof(float) * (size_t)C);
    float *pb   = mh_alloc(sizeof(float) * (size_t)C);
    float *w2   = mh_alloc(sizeof(float) * (size_t)C);
    const size_t bwide = (size_t)(mrow > FF ? mrow : FF) + (size_t)C;
    float *b2   = mh_alloc(sizeof(float) * bwide);
    float **xs  = mh_alloc(sizeof(float *) * total_n);
    float **ys  = mh_alloc(sizeof(float *) * total_n);
    if (!x || !hn || !q || !k || !vv || !ao || !up || !sc || !mg || !mg2 || !res ||
        !pos || !weff || !pw || !pb || !w2 || !b2 || !xs || !ys)
        ok = 0;
    if (!ok) {
        snprintf(err, errcap, "out of memory for a %dx%d image (%d patches)", tw, th, n);
        goto fail;
    }
    const double t0 = mh_now();

    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_patch0], weff) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding");
        goto fail;
    }
    if (read_vec_row(p, p->idx_patch_b, pb) != 0) {
        snprintf(err, errcap, "cannot read the patch embedding bias");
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
        const size_t base = (size_t)g * (size_t)n;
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
                float *dst = x + (base + (size_t)(py * gw + px)) * (size_t)C;
                g_be->matvec_f32(dst, weff, patch, C, (int)pv);
                for (int j = 0; j < C; j++) dst[j] += pb[j];
            }
        }
    }

    if (ws_load_full(&p->ws, g_be, &p->g.tensors[p->idx_pos], pos) != 0) {
        snprintf(err, errcap, "cannot read the position grid");
        goto fail;
    }
    {
        const int side = p->pos_side;
        for (int py = 0; py < gh; py++) {
            const double fy = ((double)py + 0.5) * (double)side / (double)gh - 0.5;
            int y0 = (int)floor(fy);
            if (y0 < 0) y0 = 0;
            if (y0 > side - 1) y0 = side - 1;
            const int y1 = y0 + 1 < side ? y0 + 1 : y0;
            const float wy = (float)(fy - (double)y0);
            for (int px = 0; px < gw; px++) {
                const double fx = ((double)px + 0.5) * (double)side / (double)gw - 0.5;
                int x0 = (int)floor(fx);
                if (x0 < 0) x0 = 0;
                if (x0 > side - 1) x0 = side - 1;
                const int x1 = x0 + 1 < side ? x0 + 1 : x0;
                const float wx = (float)(fx - (double)x0);
                const float *r00 = pos + ((size_t)y0 * (size_t)side + (size_t)x0) * C;
                const float *r01 = pos + ((size_t)y0 * (size_t)side + (size_t)x1) * C;
                const float *r10 = pos + ((size_t)y1 * (size_t)side + (size_t)x0) * C;
                const float *r11 = pos + ((size_t)y1 * (size_t)side + (size_t)x1) * C;
                for (int g = 0; g < n_slices; g++) {
                    float *dst = x + ((size_t)g * (size_t)n + (size_t)(py * gw + px)) * (size_t)C;
                    for (int j = 0; j < C; j++) {
                        const float a = r00[j] + (r01[j] - r00[j]) * wx;
                        const float b = r10[j] + (r11[j] - r10[j]) * wx;
                        dst[j] += a + (b - a) * wy;
                    }
                }
            }
        }
    }

    trace_dump("x0", x, total_n * (size_t)C);
    for (int l = 0; l < p->n_layer; l++) {
        if (read_vec_row(p, p->idx_ln1[l], pw) != 0 || read_vec_row(p, p->idx_ln1_b[l], pb) != 0) {
            snprintf(err, errcap, "cannot read the attention norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            ln(hn + i * (size_t)C, x + i * (size_t)C, pw, pb, C, p->eps);

        for (int w = 0; w < 3; w++) {
            const int idx = w == 0 ? p->idx_q[l] : w == 1 ? p->idx_k[l] : p->idx_v[l];
            const int bidx = w == 0 ? p->idx_q_b[l] : w == 1 ? p->idx_k_b[l] : p->idx_v_b[l];
            float *dst = w == 0 ? q : w == 1 ? k : vv;
            if (read_vec_row(p, bidx, b2) != 0) {
                snprintf(err, errcap, "cannot read a qkv bias of layer %d", l);
                goto fail;
            }
            if (mv(p, idx, hn, C, dst, C, (int)total_n, xs, ys) != 0) {
                snprintf(err, errcap, "cannot run the qkv projection of layer %d", l);
                goto fail;
            }
            for (size_t i = 0; i < total_n; i++)
                for (int j = 0; j < C; j++) dst[i * (size_t)C + (size_t)j] += b2[j];
        }

        if (l == 0) {
            trace_dump("h0", hn, total_n * (size_t)C);
            trace_dump("qraw0", q, total_n * (size_t)C);
        }
        for (int g = 0; g < n_slices; g++) {
            const size_t base = (size_t)g * (size_t)n;
            for (int i = 0; i < n; i++) {
                const int py = i / gw, px = i % gw;
                for (int h = 0; h < NH; h++) {
                    float *qp = q + (base + (size_t)i) * (size_t)C + (size_t)h * (size_t)HD;
                    float *kp = k + (base + (size_t)i) * (size_t)C + (size_t)h * (size_t)HD;
                    for (int half = 0; half < 2; half++) {
                        const int hbase = half * (HD / 2);
                        const double posi = (double)(half == 0 ? px : py);
                        for (int i2 = 0; i2 < HD / 4; i2++) {
                            const double f = pow(VK_THETA, -2.0 * (double)i2 / (double)(HD / 2));
                            const double a = posi * f;
                            const float c = (float)cos(a), s = (float)sin(a);
                            const int j2 = hbase + 2 * i2;
                            float a0 = qp[j2], a1 = qp[j2 + 1];
                            qp[j2] = a0 * c - a1 * s;
                            qp[j2 + 1] = a0 * s + a1 * c;
                            a0 = kp[j2]; a1 = kp[j2 + 1];
                            kp[j2] = a0 * c - a1 * s;
                            kp[j2 + 1] = a0 * s + a1 * c;
                        }
                    }
                }
            }
        }

        if (l == 0) {
            trace_dump("q0", q, total_n * (size_t)C);
            trace_dump("k0", k, total_n * (size_t)C);
        }
        {
            const float scale = 1.0f / sqrtf((float)HD);
            for (int h = 0; h < NH; h++) {
                const size_t ho = (size_t)h * (size_t)HD;
                for (int g = 0; g < n_slices; g++) {
                    const size_t base = (size_t)g * (size_t)n;
                    for (int i = 0; i < n; i++) {
                        const float *qi = q + (base + (size_t)i) * (size_t)C + ho;
                        float maxs = -FLT_MAX;
                        for (int j = 0; j < n; j++) {
                            sc[j] = g_be->dot_f32(qi, k + (base + (size_t)j) * (size_t)C + ho, HD) * scale;
                            if (sc[j] > maxs) maxs = sc[j];
                        }
                        double sum = 0.0;
                        for (int j = 0; j < n; j++) {
                            sc[j] = (float)exp((double)(sc[j] - maxs));
                            sum += (double)sc[j];
                        }
                        const float inv = (float)(1.0 / sum);
                        float *dst = ao + (base + (size_t)i) * (size_t)C + ho;
                        memset(dst, 0, sizeof(float) * (size_t)HD);
                        for (int j = 0; j < n; j++) {
                            const float w = sc[j] * inv;
                            g_be->vec_scale_add(dst, vv + (base + (size_t)j) * (size_t)C + ho, w, HD);
                        }
                    }
                }
            }
        }

        if (l == 0) trace_dump("ao0", ao, total_n * (size_t)C);
        if (read_vec_row(p, p->idx_out_b[l], b2) != 0) {
            snprintf(err, errcap, "cannot read the attention bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_out[l], ao, C, hn, C, (int)total_n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the attention projection of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            for (int j = 0; j < C; j++) {
                float *r = x + i * (size_t)C;
                r[j] += hn[i * (size_t)C + (size_t)j] + b2[j];
            }

        if (l == 0) trace_dump("attn0", x, total_n * (size_t)C);
        if (read_vec_row(p, p->idx_ln2[l], pw) != 0 || read_vec_row(p, p->idx_ln2_b[l], pb) != 0) {
            snprintf(err, errcap, "cannot read the ffn norm of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            ln(hn + i * (size_t)C, x + i * (size_t)C, pw, pb, C, p->eps);
        if (read_vec_row(p, p->idx_up_b[l], b2) != 0) {
            snprintf(err, errcap, "cannot read the ffn bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_up[l], hn, C, up, FF, (int)total_n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the ffn up projection of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            for (int j = 0; j < FF; j++)
                up[i * (size_t)FF + (size_t)j] = gelu_tanh1(up[i * (size_t)FF + (size_t)j] + b2[j]);
        if (l == 0) trace_dump("ff0", up, total_n * (size_t)FF);
        if (read_vec_row(p, p->idx_down_b[l], w2) != 0) {
            snprintf(err, errcap, "cannot read the ffn down bias of layer %d", l);
            goto fail;
        }
        if (mv(p, p->idx_down[l], up, FF, hn, C, (int)total_n, xs, ys) != 0) {
            snprintf(err, errcap, "cannot run the ffn down projection of layer %d", l);
            goto fail;
        }
        for (size_t i = 0; i < total_n; i++)
            for (int j = 0; j < C; j++) x[i * (size_t)C + (size_t)j] += hn[i * (size_t)C + (size_t)j] + w2[j];
        char tag[32];
        snprintf(tag, sizeof tag, "layer%02d", l);
        trace_dump(tag, x, total_n * (size_t)C);
    }

    if (read_vec_row(p, p->idx_post_ln, pw) != 0 || read_vec_row(p, p->idx_post_ln_b, pb) != 0) {
        snprintf(err, errcap, "cannot read the final norm");
        goto fail;
    }
    for (size_t i = 0; i < total_n; i++)
        ln(hn + i * (size_t)C, x + i * (size_t)C, pw, pb, C, p->eps);
    trace_dump("postln", hn, total_n * (size_t)C);

    for (int g = 0; g < n_slices; g++) {
        const size_t base_n = (size_t)g * (size_t)n;
        const size_t base_m = (size_t)g * (size_t)m;
        for (int oy = 0; oy < out_h; oy++)
            for (int ox = 0; ox < out_w; ox++) {
                float *dst = mg + (base_m + (size_t)(oy * out_w + ox)) * (size_t)mrow;
                for (int dy = 0; dy < merge; dy++)
                    for (int dx = 0; dx < merge; dx++) {
                        const size_t at = base_n + (size_t)(oy * merge + dy) * (size_t)gw +
                                          (size_t)(ox * merge + dx);
                        memcpy(dst + (size_t)(dy * merge + dx) * (size_t)C,
                               hn + at * (size_t)C, sizeof(float) * (size_t)C);
                    }
            }
    }
    trace_dump("merged", mg, total_m * (size_t)mrow);
    if (read_vec_row(p, p->idx_mm_in_n, pw) != 0 || read_vec_row(p, p->idx_mm_in_nb, pb) != 0) {
        snprintf(err, errcap, "cannot read the projector norm");
        goto fail;
    }
    for (size_t i = 0; i < total_m; i++)
        for (int c = 0; c < merge * merge; c++) {
            float *row = mg + i * (size_t)mrow + (size_t)c * (size_t)C;
            for (int j = 0; j < C; j++) w2[j] = row[j];
            ln(row, w2, pw, pb, C, p->eps);
        }
    if (read_vec_row(p, p->idx_mm1_b, b2) != 0) {
        snprintf(err, errcap, "cannot read the projector bias");
        goto fail;
    }
    if (mv(p, p->idx_mm1, mg, mrow, mg2, mrow, (int)total_m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the first projector matvec");
        goto fail;
    }
    for (size_t i = 0; i < total_m; i++)
        for (int j = 0; j < mrow; j++)
            mg[i * (size_t)mrow + (size_t)j] = gelu_tanh1(mg2[i * (size_t)mrow + (size_t)j] + b2[j]);
    if (read_vec_row(p, p->idx_mm2_b, b2) != 0) {
        snprintf(err, errcap, "cannot read the last projector bias");
        goto fail;
    }
    if (mv(p, p->idx_mm2, mg, mrow, res, p->out_dim, (int)total_m, xs, ys) != 0) {
        snprintf(err, errcap, "cannot run the last projector matvec");
        goto fail;
    }
    for (size_t i = 0; i < total_m; i++)
        for (int j = 0; j < p->out_dim; j++)
            res[i * (size_t)p->out_dim + (size_t)j] += b2[j];

    trace_dump("rows", res, total_m * (size_t)p->out_dim);
    out->embd = mh_alloc(sizeof(float) * total_m * (size_t)p->out_dim);
    if (!out->embd) {
        snprintf(err, errcap, "out of memory for the image rows");
        goto fail;
    }
    memcpy(out->embd, res, sizeof(float) * total_m * (size_t)p->out_dim);
    out->n_tokens = (int)total_m;
    out->n_embd = p->out_dim;
    out->grid_h = out_h;
    out->grid_w = out_w;
    out->slice_grid_h = out_h;
    out->slice_grid_w = out_w;
    out->slice_tokens = m;
    out->n_slices = n_slices;
    out->n_patches = (int)total_n;
    out->n_deep = 0;
    out->seconds = mh_now() - t0;

    free(x); free(hn); free(q); free(k); free(vv); free(ao); free(up); free(sc);
    free(mg); free(mg2); free(res); free(pos); free(weff); free(pw); free(pb);
    free(w2); free(b2);
    free(xs); free(ys);
    return 0;

fail:
    free(x); free(hn); free(q); free(k); free(vv); free(ao); free(up); free(sc);
    free(mg); free(mg2); free(res); free(pos); free(weff); free(pw); free(pb);
    free(w2); free(b2);
    free(xs); free(ys);
    vision_free(out);
    return -1;
}
