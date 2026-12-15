/* vlfm3a.c - the lfm3 audio tower.
 *
 * A three stage strided convolution downsampler turns the log-mel spectrogram
 * into 768 wide frames. 14 layers run a gated causal short convolution and 3
 * run grouped attention with a sliding causal window and neox rope. A layer
 * norm, normal layer norm, and two matvecs with GELU project into text width.
 */
#include "vision/vision.h"

#include <math.h>
#include <string.h>

#include "audio/audio.h"
#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

#define LFM3A_MAX_POS 16384

static float silu1(float x) { return x / (1.0f + expf(-x)); }

static float gelu1(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

static void rmsn_out(float *out, const float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static void layernorm_out(float *out, const float *x, const float *w, const float *b,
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

static int loadf(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_load_full(&p->ws, g_be, &p->g.tensors[idx], dst);
}

static int mmv(mh_mmproj *p, int idx, const float *x, int xs, float *y, int ys,
               int n_tok, float **xp, float **yp)
{
    if (idx < 0) return -1;
    for (int i = 0; i < n_tok; i++) {
        xp[i] = (float *)(x + (size_t)i * (size_t)xs);
        yp[i] = y + (size_t)i * (size_t)ys;
    }
    return ws_matvec_batch(&p->ws, g_be, &p->g.tensors[idx],
                           (const float *const *)xp, n_tok, yp);
}

static void conv3_s2(const float *in, int Tin, int Fin, int depthwise,
                     const float *w, const float *b, float *out, int *Tout, int *Fout)
{
    const int To = (Tin - 1) / 2 + 1;
    const int Fo = (Fin - 1) / 2 + 1;
    const int Co = 256;
    for (int t = 0; t < To; t++) {
        for (int f = 0; f < Fo; f++) {
            float *dst = out + ((size_t)t * Fo + f) * Co;
            for (int oc = 0; oc < Co; oc++) dst[oc] = b ? b[oc] : 0.0f;
            for (int kt = 0; kt < 3; kt++) {
                const int ti = 2 * t + kt - 1;
                if (ti < 0 || ti >= Tin) continue;
                for (int kf = 0; kf < 3; kf++) {
                    const int fi = 2 * f + kf - 1;
                    if (fi < 0 || fi >= Fin) continue;
                    if (depthwise) {
                        const float *src = in + ((size_t)ti * Fin + fi) * Co;
                        for (int oc = 0; oc < Co; oc++)
                            dst[oc] += src[oc] * w[kt + 3 * kf + 9 * oc];
                    } else {
                        const float val = in[(size_t)ti * Fin + fi];
                        for (int oc = 0; oc < Co; oc++)
                            dst[oc] += val * w[kt + 3 * kf + 9 * oc];
                    }
                }
            }
        }
    }
    *Tout = To;
    *Fout = Fo;
}

static void conv1x1(const float *in, int T, int F, const float *w, const float *b,
                    float *out)
{
    for (int t = 0; t < T; t++) {
        for (int f = 0; f < F; f++) {
            const float *src = in + ((size_t)t * F + f) * 256;
            float *dst = out + ((size_t)t * F + f) * 256;
            for (int oc = 0; oc < 256; oc++) {
                float acc = b ? b[oc] : 0.0f;
                const float *wr = w + (size_t)oc * 256;
                for (int ic = 0; ic < 256; ic++) acc += src[ic] * wr[ic];
                dst[oc] = acc;
            }
        }
    }
}

int vision_lfm3a_encode(mh_mmproj *p, const mh_mel *mel,
                        mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || p->atype != MH_MMPROJ_LFM3A) {
        snprintf(err, errcap, "this projector has no lfm3 audio tower");
        return -1;
    }
    if (!mel || !mel->data || mel->n_frames <= 0) {
        snprintf(err, errcap, "no mel frames for the audio tower");
        return -1;
    }
    const int C = p->a.n_embd, FF = p->a.n_ff, L = p->a.n_layer;
    const int NH = p->a.n_head, NKV = p->a.n_head_kv, HD = p->a.hd;
    const int NMEL = p->a.n_mel, WIN = p->a.window ? p->a.window : 32;
    const float eps = p->a.eps > 0.0f ? p->a.eps : 1e-5f;
    const float theta = 1.0e6f;
    const int OD = p->a.out_dim;
    if (C != 768 || FF != 1792 || NH != 8 || NKV != 4 || HD != 96 || NMEL != 128 ||
        OD != 2048) {
        snprintf(err, errcap, "unsupported lfm3 audio shape (%d, %d, %d, %d, %d, %d)",
                 C, FF, NH, NKV, HD, NMEL);
        return -1;
    }
    if (mel->n_mel != NMEL) {
        snprintf(err, errcap, "mel has %d bins, the audio tower needs %d",
                 mel->n_mel, NMEL);
        return -1;
    }

    float *x0 = NULL, *x1 = NULL, *x2a = NULL, *x2 = NULL, *x3a = NULL, *x3 = NULL;
    float *w0 = NULL, *b0 = NULL, *w2 = NULL, *b2 = NULL, *w3 = NULL, *b3 = NULL;
    float *w5 = NULL, *b5 = NULL, *w6 = NULL, *b6 = NULL;
    float *cur = NULL, *res = NULL, *hn = NULL, *ta = NULL, *tb = NULL, *tc = NULL;
    float *q = NULL, *kk = NULL, *vv = NULL, *ao = NULL;
    float *bcx = NULL, *bx = NULL, *hc = NULL;
    float *normw = NULL, *normb = NULL, *dww = NULL, *postw = NULL;
    float *mm0w = NULL, *mm0b = NULL, *mm1b = NULL, *bmm3 = NULL;
    float *sc = NULL, **xp = NULL, **yp = NULL, *out_rows = NULL;
    int rc = -1;

    const int T0 = mel->n_frames;
    const int WW = FF > OD ? FF : OD;
    int T1 = 0, F1 = 0, T2 = 0, F2 = 0, T3 = 0, F3 = 0;

    x0 = calloc((size_t)T0 * 128, sizeof(float));
    w0 = malloc(sizeof(float) * 3 * 3 * 256);
    b0 = malloc(sizeof(float) * 256);
    w2 = malloc(sizeof(float) * 3 * 3 * 256);
    b2 = malloc(sizeof(float) * 256);
    w3 = malloc(sizeof(float) * 256 * 256);
    b3 = malloc(sizeof(float) * 256);
    w5 = malloc(sizeof(float) * 3 * 3 * 256);
    b5 = malloc(sizeof(float) * 256);
    w6 = malloc(sizeof(float) * 256 * 256);
    b6 = malloc(sizeof(float) * 256);
    if (!x0 || !w0 || !b0 || !w2 || !b2 || !w3 || !b3 || !w5 || !b5 || !w6 || !b6 ||
        loadf(p, p->a.c0w, w0) != 0 || loadf(p, p->a.c0b, b0) != 0 ||
        loadf(p, p->a.c2w, w2) != 0 || loadf(p, p->a.c2b, b2) != 0 ||
        loadf(p, p->a.c3w, w3) != 0 || loadf(p, p->a.c3b, b3) != 0 ||
        loadf(p, p->a.c5w, w5) != 0 || loadf(p, p->a.c5b, b5) != 0 ||
        loadf(p, p->a.c6w, w6) != 0 || loadf(p, p->a.c6b, b6) != 0) {
        snprintf(err, errcap, "cannot read the lfm3 audio downsampler weights");
        goto done;
    }
    for (int t = 0; t < T0; t++)
        for (int f = 0; f < 128; f++)
            x0[(size_t)t * 128 + f] = mel->data[(size_t)f * T0 + t];

    x1 = malloc(sizeof(float) * (size_t)((T0 + 1) / 2) * 64 * 256);
    if (!x1) { snprintf(err, errcap, "out of memory for the audio tower"); goto done; }
    conv3_s2(x0, T0, 128, 0, w0, b0, x1, &T1, &F1);
    free(x0); x0 = NULL;
    for (size_t i = 0; i < (size_t)T1 * F1 * 256; i++) x1[i] = silu1(x1[i]);

    T2 = (T1 - 1) / 2 + 1;
    x2a = malloc(sizeof(float) * (size_t)T2 * 32 * 256);
    x2 = malloc(sizeof(float) * (size_t)T2 * 32 * 256);
    if (!x2a || !x2) { snprintf(err, errcap, "out of memory for the audio tower"); goto done; }
    conv3_s2(x1, T1, F1, 1, w2, b2, x2a, &T2, &F2);
    free(x1); x1 = NULL;
    conv1x1(x2a, T2, F2, w3, b3, x2);
    free(x2a); x2a = NULL;
    for (size_t i = 0; i < (size_t)T2 * F2 * 256; i++) x2[i] = silu1(x2[i]);

    T3 = (T2 - 1) / 2 + 1;
    x3a = malloc(sizeof(float) * (size_t)T3 * 16 * 256);
    x3 = malloc(sizeof(float) * (size_t)T3 * 16 * 256);
    if (!x3a || !x3) { snprintf(err, errcap, "out of memory for the audio tower"); goto done; }
    conv3_s2(x2, T2, F2, 1, w5, b5, x3a, &T3, &F3);
    free(x2); x2 = NULL;
    conv1x1(x3a, T3, F3, w6, b6, x3);
    free(x3a); x3a = NULL;
    for (size_t i = 0; i < (size_t)T3 * F3 * 256; i++) x3[i] = silu1(x3[i]);
    if (F1 != 64 || F2 != 32 || F3 != 16 || T3 <= 0 || T3 > LFM3A_MAX_POS) {
        snprintf(err, errcap, "audio downsampler gave an unexpected shape");
        goto done;
    }
    const int n = T3;

    cur = malloc(sizeof(float) * (size_t)n * C);
    res = malloc(sizeof(float) * (size_t)n * C);
    hn = malloc(sizeof(float) * (size_t)n * WW);
    ta = malloc(sizeof(float) * (size_t)n * WW);
    tb = malloc(sizeof(float) * (size_t)n * WW);
    tc = malloc(sizeof(float) * (size_t)n * WW);
    q = malloc(sizeof(float) * (size_t)n * C);
    kk = malloc(sizeof(float) * (size_t)n * (C / 2));
    vv = malloc(sizeof(float) * (size_t)n * (C / 2));
    ao = malloc(sizeof(float) * (size_t)n * C);
    bcx = malloc(sizeof(float) * (size_t)n * 3 * C);
    bx = malloc(sizeof(float) * (size_t)n * C);
    hc = malloc(sizeof(float) * (size_t)n * (4096 > 3 * C ? 4096 : 3 * C));
    normw = malloc(sizeof(float) * (size_t)(C > 256 ? C : 256));
    normb = malloc(sizeof(float) * (size_t)(C > 256 ? C : 256));
    dww = malloc(sizeof(float) * 3 * C);
    postw = malloc(sizeof(float) * C);
    mm0w = malloc(sizeof(float) * C);
    mm0b = malloc(sizeof(float) * C);
    mm1b = malloc(sizeof(float) * OD);
    bmm3 = malloc(sizeof(float) * OD);
    sc = malloc(sizeof(float) * (size_t)WIN);
    xp = malloc(sizeof(float *) * (size_t)(n + 2));
    yp = malloc(sizeof(float *) * (size_t)(n + 2));
    out_rows = malloc(sizeof(float) * (size_t)n * OD);
    if (!cur || !res || !hn || !ta || !tb || !tc || !q || !kk || !vv || !ao ||
        !bcx || !bx || !hc || !normw || !normb || !dww || !postw || !mm0w ||
        !mm0b || !mm1b || !bmm3 || !sc || !xp || !yp || !out_rows) {
        snprintf(err, errcap, "out of memory for the audio tower");
        goto done;
    }

    /* flatten per frame: frequency fastest (f + 16 * channel) */
    for (int t = 0; t < n; t++)
        for (int c = 0; c < 256; c++)
            for (int f = 0; f < 16; f++)
                hc[(size_t)t * 4096 + (size_t)c * 16 + f] =
                    x3[((size_t)t * 16 + f) * 256 + c];
    free(x3); x3 = NULL;
    if (mmv(p, p->a.pre_w, hc, 4096, cur, C, n, xp, yp) != 0 ||
        loadf(p, p->a.pre_b, normw) != 0) {
        snprintf(err, errcap, "cannot run the audio pre projection");
        goto done;
    }
    for (int t = 0; t < n; t++)
        for (int i = 0; i < C; i++) cur[(size_t)t * C + i] += normw[i];

    for (int l = 0; l < L; l++) {
        if (loadf(p, p->a.lf_ln1[l], normw) != 0) {
            snprintf(err, errcap, "cannot read layer norm 1 of audio layer %d", l);
            goto done;
        }
        for (int t = 0; t < n; t++)
            rmsn_out(hn + (size_t)t * C, cur + (size_t)t * C, normw, C, eps);
        if (p->a.lf_dw[l] >= 0) {
            if (mmv(p, p->a.lf_pw1[l], hn, C, bcx, 3 * C, n, xp, yp) != 0 ||
                loadf(p, p->a.lf_dw[l], dww) != 0) {
                snprintf(err, errcap, "cannot run short conv of audio layer %d", l);
                goto done;
            }
            for (int t = 0; t < n; t++) {
                const float *r = bcx + (size_t)t * 3 * C;
                float *d = bx + (size_t)t * C;
                for (int i = 0; i < C; i++) d[i] = r[i] * r[2 * C + i];
            }
            for (int t = 0; t < n; t++) {
                for (int c = 0; c < C; c++) {
                    float acc = 0.0f;
                    for (int tap = 0; tap < 3; tap++) {
                        const int ti = t - 2 + tap;
                        if (ti < 0) continue;
                        acc += dww[c * 3 + tap] * bx[(size_t)ti * C + c];
                    }
                    hc[(size_t)t * C + c] = acc * bcx[(size_t)t * 3 * C + C + c];
                }
            }
            if (mmv(p, p->a.lf_pw2[l], hc, C, res, C, n, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run short conv out of audio layer %d", l);
                goto done;
            }
            for (size_t i = 0; i < (size_t)n * C; i++) cur[i] += res[i];
        } else {
            if (mmv(p, p->a.lf_q[l], hn, C, q, C, n, xp, yp) != 0 ||
                mmv(p, p->a.lf_k[l], hn, C, kk, C / 2, n, xp, yp) != 0 ||
                mmv(p, p->a.lf_v[l], hn, C, vv, C / 2, n, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run attention of audio layer %d", l);
                goto done;
            }
            if (loadf(p, p->a.lf_qn[l], normw) != 0 ||
                loadf(p, p->a.lf_kn[l], normb) != 0) {
                snprintf(err, errcap, "cannot read the qk norms of audio layer %d", l);
                goto done;
            }
            for (int t = 0; t < n; t++) {
                for (int h = 0; h < NH; h++)
                    rmsn_out(q + (size_t)t * C + (size_t)h * HD,
                             q + (size_t)t * C + (size_t)h * HD,
                             normw, HD, eps);
                for (int h = 0; h < NKV; h++)
                    rmsn_out(kk + (size_t)t * (C / 2) + (size_t)h * HD,
                             kk + (size_t)t * (C / 2) + (size_t)h * HD,
                             normb, HD, eps);
                for (int h = 0; h < NH; h++) {
                    float *v = q + (size_t)t * C + (size_t)h * HD;
                    for (int j = 0; j < HD / 2; j++) {
                        const float freq = powf(theta, -2.0f * (float)j / (float)HD);
                        const float ang = (float)t * freq;
                        const float cs = cosf(ang), sn = sinf(ang);
                        const float a = v[j], b = v[j + HD / 2];
                        v[j] = a * cs - b * sn;
                        v[j + HD / 2] = a * sn + b * cs;
                    }
                }
                for (int h = 0; h < NKV; h++) {
                    float *v = kk + (size_t)t * (C / 2) + (size_t)h * HD;
                    for (int j = 0; j < HD / 2; j++) {
                        const float freq = powf(theta, -2.0f * (float)j / (float)HD);
                        const float ang = (float)t * freq;
                        const float cs = cosf(ang), sn = sinf(ang);
                        const float a = v[j], b = v[j + HD / 2];
                        v[j] = a * cs - b * sn;
                        v[j + HD / 2] = a * sn + b * cs;
                    }
                }
            }
            const float att_scale = 1.0f / sqrtf((float)HD);
            for (int t = 0; t < n; t++) {
                int k0 = t - (WIN - 1);
                if (k0 < 0) k0 = 0;
                const int nk = t - k0 + 1;
                for (int h = 0; h < NH; h++) {
                    const int g = h * NKV / NH;
                    const float *qh = q + (size_t)t * C + (size_t)h * HD;
                    for (int j = 0; j < nk; j++) {
                        const int kt = k0 + j;
                        sc[j] = g_be->dot_f32(qh, kk + (size_t)kt * (C / 2) +
                                              (size_t)g * HD, HD) * att_scale;
                    }
                    g_be->softmax(sc, nk);
                    float *out_h = ao + (size_t)t * C + (size_t)h * HD;
                    memset(out_h, 0, sizeof(float) * HD);
                    for (int j = 0; j < nk; j++) {
                        const int kt = k0 + j;
                        g_be->vec_scale_add(out_h, vv + (size_t)kt * (C / 2) +
                                            (size_t)g * HD, sc[j], HD);
                    }
                }
            }
            if (mmv(p, p->a.lf_o[l], ao, C, res, C, n, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run attention out of audio layer %d", l);
                goto done;
            }
            for (size_t i = 0; i < (size_t)n * C; i++) cur[i] += res[i];
        }

        if (loadf(p, p->a.lf_ln2[l], normw) != 0) {
            snprintf(err, errcap, "cannot read layer norm 2 of audio layer %d", l);
            goto done;
        }
        for (int t = 0; t < n; t++)
            rmsn_out(hn + (size_t)t * C, cur + (size_t)t * C, normw, C, eps);
        if (mmv(p, p->a.lf_gate[l], hn, C, ta, FF, n, xp, yp) != 0 ||
            mmv(p, p->a.lf_up[l], hn, C, tb, FF, n, xp, yp) != 0) {
            snprintf(err, errcap, "cannot run feed forward up of audio layer %d", l);
            goto done;
        }
        g_be->silu_mul(tc, ta, tb, n * FF);
        if (mmv(p, p->a.lf_down[l], tc, FF, res, C, n, xp, yp) != 0) {
            snprintf(err, errcap, "cannot run feed forward down of audio layer %d", l);
            goto done;
        }
        for (size_t i = 0; i < (size_t)n * C; i++) cur[i] += res[i];
    }

    if (loadf(p, p->a.post_ln, postw) != 0 ||
        loadf(p, p->a.mm0w, mm0w) != 0 || loadf(p, p->a.mm0b, mm0b) != 0 ||
        loadf(p, p->a.mm1b, mm1b) != 0 || loadf(p, p->a.mm3b, bmm3) != 0) {
        snprintf(err, errcap, "cannot read the audio projector weights");
        goto done;
    }
    for (int t = 0; t < n; t++)
        rmsn_out(hn + (size_t)t * C, cur + (size_t)t * C, postw, C, eps);
    for (int t = 0; t < n; t++)
        layernorm_out(res + (size_t)t * C, hn + (size_t)t * C, mm0w, mm0b, C, 1e-5f);
    if (mmv(p, p->a.mm1w, res, C, ta, OD, n, xp, yp) != 0) {
        snprintf(err, errcap, "cannot run the audio projector first matvec");
        goto done;
    }
    for (int t = 0; t < n; t++)
        for (int i = 0; i < OD; i++) ta[(size_t)t * OD + i] += mm1b[i];
    for (size_t i = 0; i < (size_t)n * OD; i++) ta[i] = gelu1(ta[i]);
    if (mmv(p, p->a.mm3w, ta, OD, out_rows, OD, n, xp, yp) != 0) {
        snprintf(err, errcap, "cannot run the audio projector second matvec");
        goto done;
    }
    for (int t = 0; t < n; t++)
        for (int i = 0; i < OD; i++) out_rows[(size_t)t * OD + i] += bmm3[i];

    out->embd = out_rows;
    out_rows = NULL;
    out->n_tokens = n;
    out->n_embd = OD;
    out->grid_h = 1;
    out->grid_w = n;
    out->n_patches = n;
    out->n_deep = 0;
    rc = 0;

done:
    free(x0); free(x1); free(x2a); free(x2); free(x3a); free(x3);
    free(w0); free(b0); free(w2); free(b2); free(w3); free(b3);
    free(w5); free(b5); free(w6); free(b6);
    free(cur); free(res); free(hn); free(ta); free(tb); free(tc);
    free(q); free(kk); free(vv); free(ao); free(bcx); free(bx); free(hc);
    free(normw); free(normb); free(dww); free(postw);
    free(mm0w); free(mm0b); free(mm1b); free(bmm3);
    free(sc); free(xp); free(yp); free(out_rows);
    return rc;
}
