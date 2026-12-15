/* vgemma4a.c - the gemma4 audio tower (Conformer encoder).
 *
 * Twice a strided 3x3 conv subsamples the log-mel patch grid, then 12
 * conformer blocks each run a half-step silu feed forward, local causal
 * attention with sinusoidal relative positions, a gated depthwise convolution,
 * and a second half-step feed forward. Every linear matvec can carry an input
 * and output clamp stored next to its weights. The output projection is
 * followed by a norm and a projection into the text width.
 */
#include "vision/vision.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include "audio/audio.h"
#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

#define G4A_MAX_POS 4096

static float silu1(float x) { return x / (1.0f + expf(-x)); }

static void rmsn_out(float *out, const float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static void layer_norm_ch(float *out, const float *x, const float *w, int n, float eps)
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
        out[i] = ((float)((double)x[i] - mean) * inv) * w[i];
}

static int loadf(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_load_full(&p->ws, g_be, &p->g.tensors[idx], dst);
}

static void clampi(float *v, size_t n, float lo, float hi)
{
    for (size_t i = 0; i < n; i++) {
        const float x = v[i];
        v[i] = x < lo ? lo : x > hi ? hi : x;
    }
}

/* one matvec for every token, with optional clamps on its input and output */
static int mmv(mh_mmproj *p, int idx, int ci, const float (*clv)[4],
               const float *x, int xs, float *y, int ys, int n_tok,
               float *xbuf, float **xp, float **yp)
{
    if (idx < 0) return -1;
    const float *src = x;
    if (ci >= 0) {
        const size_t tot = (size_t)n_tok * (size_t)xs;
        for (size_t i = 0; i < tot; i++) {
            const float v = x[i];
            xbuf[i] = v < clv[ci][0] ? clv[ci][0] : v > clv[ci][1] ? clv[ci][1] : v;
        }
        src = xbuf;
    }
    for (int i = 0; i < n_tok; i++) {
        xp[i] = (float *)(src + (size_t)i * (size_t)xs);
        yp[i] = y + (size_t)i * (size_t)ys;
    }
    if (ws_matvec_batch(&p->ws, g_be, &p->g.tensors[idx],
                        (const float *const *)xp, n_tok, yp) != 0)
        return -1;
    if (ci >= 0) clampi(y, (size_t)n_tok * (size_t)ys, clv[ci][2], clv[ci][3]);
    return 0;
}

static int clamp_code(const mh_mmproj *p, int layer, int which)
{
    for (int i = 0; i < p->a.n_clamp; i++)
        if (p->a.cl[i].layer == layer && p->a.cl[i].which == which) return i;
    return -1;
}

#define FREE_CHUNK() do { \
    free(x0); free(x1); free(x2); free(cur); free(res); free(hn); \
    free(ta); free(tb); free(tc); free(q); free(k); free(v); free(ao); \
    free(hc); free(xbuf); free(normw); free(perd); free(perk); \
    free(ones); free(sc); free(xp); free(yp); free(bias); \
} while (0)

int vision_gemma4a_encode(mh_mmproj *p, const mh_mel_set *mels,
                          mh_vision_out *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!p || p->atype != MH_MMPROJ_GEMMA4A) {
        snprintf(err, errcap, "this projector has no gemma4 audio tower");
        return -1;
    }
    if (!mels || mels->n_chunks <= 0) {
        snprintf(err, errcap, "no mel chunks for the audio tower");
        return -1;
    }
    const int C = p->a.n_embd, FF = p->a.n_ff, L = p->a.n_layer;
    const int NH = p->a.n_head, HD = p->a.hd, NMEL = p->a.n_mel;
    const float eps = 1e-6f;
    const int OD = p->a.out_dim;
    if (C != 1024 || FF != 4096 || NH != 8 || HD != 128 || NMEL != 128) {
        snprintf(err, errcap, "unsupported gemma4 audio shape (%d, %d, %d, %d)",
                 C, FF, NH, HD);
        return -1;
    }

    float (*clv)[4] = calloc(256, sizeof(float[4]));
    if (!clv) {
        snprintf(err, errcap, "out of memory for the audio tower");
        return -1;
    }
    for (int i = 0; i < p->a.n_clamp; i++) {
        const int ids[4] = { p->a.cl[i].i_lo, p->a.cl[i].i_hi,
                             p->a.cl[i].o_lo, p->a.cl[i].o_hi };
        for (int j = 0; j < 4; j++) {
            clv[i][j] = 0.0f;
            if (ids[j] >= 0 && loadf(p, ids[j], &clv[i][j]) != 0) {
                free(clv);
                snprintf(err, errcap, "cannot read an audio clamp limit");
                return -1;
            }
        }
    }

    const int R = 13;
    float *pos_emb = malloc(sizeof(float) * (size_t)R * (size_t)C);
    float *rpe = malloc(sizeof(float) * (size_t)R * (size_t)C);
    float *w_conv0 = malloc(sizeof(float) * 3 * 3 * 1 * 128);
    float *w_conv1 = malloc(sizeof(float) * 3 * 3 * 128 * 32);
    float *n_conv0 = malloc(sizeof(float) * 128);
    float *n_conv1 = malloc(sizeof(float) * 32);
    if (!pos_emb || !rpe || !w_conv0 || !w_conv1 || !n_conv0 || !n_conv1 ||
        loadf(p, p->a.conv_w[0], w_conv0) != 0 ||
        loadf(p, p->a.conv_w[1], w_conv1) != 0 ||
        loadf(p, p->a.conv_norm[0], n_conv0) != 0 ||
        loadf(p, p->a.conv_norm[1], n_conv1) != 0) {
        free(clv); free(pos_emb); free(rpe);
        free(w_conv0); free(w_conv1); free(n_conv0); free(n_conv1);
        snprintf(err, errcap, "cannot read the gemma4 audio front weights");
        return -1;
    }
    const int half_c = C / 2;
    const float inc = logf(10000.0f) / (float)(half_c - 1 > 1 ? half_c - 1 : 1);
    for (int r = 0; r < R; r++) {
        const float position = (float)(R - 1 - r);
        for (int i = 0; i < half_c; i++) {
            const float a = position * expf(-(float)i * inc);
            pos_emb[(size_t)r * C + i] = sinf(a);
            pos_emb[(size_t)r * C + half_c + i] = cosf(a);
        }
    }

    int total = 0;
    for (int ci = 0; ci < mels->n_chunks; ci++) {
        const mh_mel *m = &mels->chunks[ci];
        if (m->n_mel != NMEL) {
            free(clv); free(pos_emb); free(rpe);
            free(w_conv0); free(w_conv1); free(n_conv0); free(n_conv1);
            snprintf(err, errcap, "mel has %d bins, the audio tower needs %d",
                     m->n_mel, NMEL);
            return -1;
        }
        total += mh_mel_tokens_gemma4a(m->n_frames);
    }
    float *out_rows = malloc(sizeof(float) * (size_t)(total > 0 ? total : 1) * (size_t)OD);
    if (!out_rows) {
        free(clv); free(pos_emb); free(rpe);
        free(w_conv0); free(w_conv1); free(n_conv0); free(n_conv1);
        snprintf(err, errcap, "out of memory for the audio rows");
        return -1;
    }

    int out_at = 0;
    if (mels->n_chunks == 1) {
    for (int ci = 0; ci < mels->n_chunks; ci++) {
        const mh_mel *m = &mels->chunks[ci];
        const int T0 = m->n_frames;
        const int T1 = (T0 - 1) / 2 + 1;
        const int T2 = (T1 - 1) / 2 + 1;
        const int n = T2;
        if (n <= 0 || n > G4A_MAX_POS) {
            snprintf(err, errcap, "audio chunk makes %d tokens, over the %d limit",
                     n, G4A_MAX_POS);
            goto fail;
        }
        float *x0 = calloc((size_t)T0 * 128, sizeof(float));
        float *x1 = malloc(sizeof(float) * (size_t)T1 * 64 * 128);
        float *x2 = malloc(sizeof(float) * (size_t)T2 * 32 * 32);
        float *cur = malloc(sizeof(float) * (size_t)n * C);
        float *res = malloc(sizeof(float) * (size_t)n * C);
        float *hn = malloc(sizeof(float) * (size_t)n * FF);
        float *ta = malloc(sizeof(float) * (size_t)n * FF);
        float *tb = malloc(sizeof(float) * (size_t)n * FF);
        float *tc = malloc(sizeof(float) * (size_t)n * FF);
        float *q = malloc(sizeof(float) * (size_t)n * C);
        float *k = malloc(sizeof(float) * (size_t)n * C);
        float *v = malloc(sizeof(float) * (size_t)n * C);
        float *ao = malloc(sizeof(float) * (size_t)n * C);
        float *hc = malloc(sizeof(float) * (size_t)n * C);
        float *xbuf = malloc(sizeof(float) * (size_t)n * FF);
        float *normw = malloc(sizeof(float) * C);
        float *perd = malloc(sizeof(float) * HD);
        float *perk = malloc(sizeof(float) * HD);
        float *ones = malloc(sizeof(float) * FF);
        float *sc = malloc(sizeof(float) * R);
        float *bias = malloc(sizeof(float) * OD);
        float **xp = malloc(sizeof(float *) * (size_t)(n + R + 4));
        float **yp = malloc(sizeof(float *) * (size_t)(n + R + 4));
        if (!x0 || !x1 || !x2 || !cur || !res || !hn || !ta || !tb || !tc ||
            !q || !k || !v || !ao || !hc || !xbuf || !normw || !perd || !perk ||
            !ones || !sc || !bias || !xp || !yp) {
            FREE_CHUNK();
            snprintf(err, errcap, "out of memory for the audio tower");
            goto fail;
        }
        for (int i = 0; i < FF; i++) ones[i] = 1.0f;
        for (int t = 0; t < T0; t++)
            for (int f = 0; f < 128; f++)
                x0[(size_t)t * 128 + f] = m->data[(size_t)f * T0 + t];

        /* first strided conv: 3x3x1 -> 128, freq 128 -> 64 */
        for (int t = 0; t < T1; t++) {
            for (int f = 0; f < 64; f++) {
                float *dst = x1 + ((size_t)t * 64 + f) * 128;
                memset(dst, 0, sizeof(float) * 128);
                for (int kh = 0; kh < 3; kh++) {
                    const int ti = 2 * t + kh - 1;
                    if (ti < 0 || ti >= T0) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        const int fi = 2 * f + kw - 1;
                        if (fi < 0 || fi >= 128) continue;
                        const float val = x0[(size_t)ti * 128 + fi];
                        for (int oc = 0; oc < 128; oc++)
                            dst[oc] += val * w_conv0[kw + 3 * kh + 9 * oc];
                    }
                }
                layer_norm_ch(dst, dst, n_conv0, 128, eps);
                for (int oc = 0; oc < 128; oc++) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
            }
        }
        /* second strided conv: 3x3x128 -> 32, freq 64 -> 32 */
        for (int t = 0; t < T2; t++) {
            for (int f = 0; f < 32; f++) {
                float *dst = x2 + ((size_t)t * 32 + f) * 32;
                memset(dst, 0, sizeof(float) * 32);
                for (int kh = 0; kh < 3; kh++) {
                    const int ti = 2 * t + kh - 1;
                    if (ti < 0 || ti >= T1) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        const int fi = 2 * f + kw - 1;
                        if (fi < 0 || fi >= 64) continue;
                        const float *src = x1 + ((size_t)ti * 64 + fi) * 128;
                        for (int ic = 0; ic < 128; ic++) {
                            const float val = src[ic];
                            const int base = kw + 3 * kh + 9 * ic;
                            for (int oc = 0; oc < 32; oc++)
                                dst[oc] += val * w_conv1[base + 9 * 128 * oc];
                        }
                    }
                }
                layer_norm_ch(dst, dst, n_conv1, 32, eps);
                for (int oc = 0; oc < 32; oc++) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
            }
        }
        for (int t = 0; t < n; t++)
            for (int f = 0; f < 32; f++)
                memcpy(hc + (size_t)t * 1024 + (size_t)f * 32,
                       x2 + ((size_t)t * 32 + f) * 32, sizeof(float) * 32);
        free(x0); x0 = NULL;
        free(x1); x1 = NULL;
        free(x2); x2 = NULL;
        if (mmv(p, p->a.inp_proj, -1, clv, hc, 1024, cur, C, n, xbuf, xp, yp) != 0) {
            FREE_CHUNK();
            snprintf(err, errcap, "cannot run the audio input projection");
            goto fail;
        }

        const float q_scale = (1.0f / sqrtf((float)HD)) / logf(2.0f);
        const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);

        for (int l = 0; l < L; l++) {
            const int cq = clamp_code(p, l, MH_ACL_Q);
            const int ck = clamp_code(p, l, MH_ACL_K);
            const int cv = clamp_code(p, l, MH_ACL_V);
            const int co = clamp_code(p, l, MH_ACL_O);
            const int cup = clamp_code(p, l, MH_ACL_FFN_UP);
            const int cdown = clamp_code(p, l, MH_ACL_FFN_DOWN);
            const int cup1 = clamp_code(p, l, MH_ACL_FFN_UP1);
            const int cdown1 = clamp_code(p, l, MH_ACL_FFN_DOWN1);
            const int cpw1 = clamp_code(p, l, MH_ACL_CONV_PW1);
            const int cpw2 = clamp_code(p, l, MH_ACL_CONV_PW2);

            memcpy(res, cur, sizeof(float) * (size_t)n * C);

            /* FFN 1 */
            if (loadf(p, p->a.ffn_norm[l], normw) != 0) {
                snprintf(err, errcap, "cannot read ffn norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
            if (mmv(p, p->a.ffn_up[l], cup, clv, hn, C, ta, FF, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run ffn up of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                g_be->silu_mul(tb + (size_t)t * FF, ta + (size_t)t * FF, ones, FF);
            if (mmv(p, p->a.ffn_down[l], cdown, clv, tb, FF, tc, C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run ffn down of audio layer %d", l);
                goto chunk_bad;
            }
            if (loadf(p, p->a.ffn_post[l], normw) != 0) {
                snprintf(err, errcap, "cannot read ffn post norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++) {
                rmsn_out(hn + (size_t)t * C, tc + (size_t)t * C, normw, C, eps);
                float *r = res + (size_t)t * C;
                const float *h = hn + (size_t)t * C;
                for (int i = 0; i < C; i++) r[i] += 0.5f * h[i];
            }

            /* local causal attention with relative position bias */
            if (loadf(p, p->a.attn_pre[l], normw) != 0) {
                snprintf(err, errcap, "cannot read attention norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
            if (mmv(p, p->a.attn_q[l], cq, clv, hn, C, q, C, n, xbuf, xp, yp) != 0 ||
                mmv(p, p->a.attn_k[l], ck, clv, hn, C, k, C, n, xbuf, xp, yp) != 0 ||
                mmv(p, p->a.attn_v[l], cv, clv, hn, C, v, C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run attention projections of audio layer %d", l);
                goto chunk_bad;
            }
            if (mmv(p, p->a.attn_k_rel[l], -1, clv, pos_emb, C, rpe, C, R, NULL, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run the relative position projection of layer %d", l);
                goto chunk_bad;
            }
            if (loadf(p, p->a.per_dim[l], perd) != 0) {
                snprintf(err, errcap, "cannot read the per dim scale of layer %d", l);
                goto chunk_bad;
            }
            if (p->a.per_dim_k[l] >= 0 && loadf(p, p->a.per_dim_k[l], perk) != 0) {
                snprintf(err, errcap, "cannot read the per dim k scale of layer %d", l);
                goto chunk_bad;
            }
            const int has_pk = p->a.per_dim_k[l] >= 0;
            for (int t = 0; t < n; t++) {
                for (int h = 0; h < NH; h++) {
                    float *qh = q + (size_t)t * C + (size_t)h * HD;
                    float *kh = k + (size_t)t * C + (size_t)h * HD;
                    for (int d = 0; d < HD; d++) {
                        qh[d] *= q_scale * perd[d];
                        kh[d] *= k_scale * (has_pk ? perk[d] : 1.0f);
                    }
                }
            }
            for (int t = 0; t < n; t++) {
                int k0 = t - 11;
                if (k0 < 0) k0 = 0;
                const int nk = t - k0 + 1;
                for (int h = 0; h < NH; h++) {
                    const float *qh = q + (size_t)t * C + (size_t)h * HD;
                    float *out_h = ao + (size_t)t * C + (size_t)h * HD;
                    for (int j = 0; j < nk; j++) {
                        const int kk = k0 + j;
                        const int d = t - kk;
                        const int r = 12 - d;
                        const float *rph = rpe + (size_t)r * C + (size_t)h * HD;
                        float s = g_be->dot_f32(qh, k + (size_t)kk * C + (size_t)h * HD, HD) +
                                  g_be->dot_f32(qh, rph, HD);
                        sc[j] = 50.0f * tanhf(s / 50.0f);
                    }
                    g_be->softmax(sc, nk);
                    memset(out_h, 0, sizeof(float) * HD);
                    for (int j = 0; j < nk; j++) {
                        const int kk = k0 + j;
                        g_be->vec_scale_add(out_h, v + (size_t)kk * C + (size_t)h * HD,
                                            sc[j], HD);
                    }
                }
            }
            if (mmv(p, p->a.attn_out[l], co, clv, ao, C, ta, C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run attention output of audio layer %d", l);
                goto chunk_bad;
            }
            if (loadf(p, p->a.attn_post[l], normw) != 0) {
                snprintf(err, errcap, "cannot read attention post norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++) {
                rmsn_out(hn + (size_t)t * C, ta + (size_t)t * C, normw, C, eps);
                float *r = res + (size_t)t * C;
                const float *h = hn + (size_t)t * C;
                for (int i = 0; i < C; i++) r[i] += h[i];
            }

            /* convolution module */
            if (loadf(p, p->a.conv_in_norm[l], normw) != 0) {
                snprintf(err, errcap, "cannot read conv norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
            if (mmv(p, p->a.conv_pw1[l], cpw1, clv, hn, C, ta, 2 * C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run conv pw1 of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++) {
                const float *a = ta + (size_t)t * 2 * C;
                const float *g = a + C;
                float *d = hc + (size_t)t * C;
                for (int i = 0; i < C; i++)
                    d[i] = a[i] / (1.0f + expf(-g[i]));
            }
            {
                const float *dw = NULL;
                float *dwb = malloc(sizeof(float) * (size_t)C * 5);
                if (!dwb) {
                    snprintf(err, errcap, "out of memory for the audio tower");
                    goto chunk_bad;
                }
                (void)dw;
                if (loadf(p, p->a.conv_dw[l], dwb) != 0) {
                    free(dwb);
                    snprintf(err, errcap, "cannot read conv dw of audio layer %d", l);
                    goto chunk_bad;
                }
                for (int t = 0; t < n; t++) {
                    for (int c = 0; c < C; c++) {
                        double acc = 0.0;
                        for (int tap = 0; tap < 5; tap++) {
                            const int ti = t - 4 + tap;
                            if (ti < 0) continue;
                            acc += (double)dwb[c * 5 + tap] * hc[(size_t)ti * C + c];
                        }
                        tb[(size_t)t * C + c] = (float)acc;
                    }
                }
                free(dwb);
            }
            if (loadf(p, p->a.conv_out_norm[l], normw) != 0) {
                snprintf(err, errcap, "cannot read conv post norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(hc + (size_t)t * C, tb + (size_t)t * C, normw, C, eps);
            for (size_t i = 0; i < (size_t)n * C; i++) hc[i] = silu1(hc[i]);
            if (mmv(p, p->a.conv_pw2[l], cpw2, clv, hc, C, ta, C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run conv pw2 of audio layer %d", l);
                goto chunk_bad;
            }
            for (size_t i = 0; i < (size_t)n * C; i++) res[i] += ta[i];

            /* FFN 2 */
            if (loadf(p, p->a.ffn_norm1[l], normw) != 0) {
                snprintf(err, errcap, "cannot read ffn1 norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
            if (mmv(p, p->a.ffn_up1[l], cup1, clv, hn, C, ta, FF, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run ffn1 up of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                g_be->silu_mul(tb + (size_t)t * FF, ta + (size_t)t * FF, ones, FF);
            if (mmv(p, p->a.ffn_down1[l], cdown1, clv, tb, FF, tc, C, n, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run ffn1 down of audio layer %d", l);
                goto chunk_bad;
            }
            if (loadf(p, p->a.ffn_post1[l], normw) != 0) {
                snprintf(err, errcap, "cannot read ffn1 post norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++) {
                rmsn_out(hn + (size_t)t * C, tc + (size_t)t * C, normw, C, eps);
                float *r = res + (size_t)t * C;
                const float *h = hn + (size_t)t * C;
                for (int i = 0; i < C; i++) r[i] += 0.5f * h[i];
            }

            if (loadf(p, p->a.ln2[l], normw) != 0) {
                snprintf(err, errcap, "cannot read the layer norm of audio layer %d", l);
                goto chunk_bad;
            }
            for (int t = 0; t < n; t++)
                rmsn_out(cur + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
        }

        /* output projection, norm and projection into text width */
        if (mmv(p, p->a.out_w, -1, clv, cur, C, ta, OD, n, NULL, xp, yp) != 0 ||
            loadf(p, p->a.out_b, bias) != 0) {
            snprintf(err, errcap, "cannot run the audio output projection");
            goto chunk_bad;
        }
        for (int t = 0; t < n; t++)
            for (int i = 0; i < OD; i++) ta[(size_t)t * OD + i] += bias[i];
        for (int t = 0; t < n; t++)
            rmsn_out(hn + (size_t)t * OD, ta + (size_t)t * OD, NULL, OD, eps);
        if (mmv(p, p->a.mm_proj, -1, clv, hn, OD,
                out_rows + (size_t)out_at * OD, OD, n, NULL, xp, yp) != 0) {
            snprintf(err, errcap, "cannot run the audio text projection");
            goto chunk_bad;
        }
        out_at += n;
        {
            FREE_CHUNK();
            continue;
        }
chunk_bad:
        FREE_CHUNK();
        goto fail;
    }
    } else {
        /* Long audio: batches of chunks share every weight load.  Tokens of
         * all chunks in one batch run through the linear layers together;
         * attention and the causal convolution still stop at chunk borders
         * and use chunk-local positions. */
        enum { G4A_BATCH_TOKENS = 4096 };
        float *ones = malloc(sizeof(float) * (size_t)FF);
        float *normw = malloc(sizeof(float) * (size_t)C);
        float *perd = malloc(sizeof(float) * (size_t)HD);
        float *perk = malloc(sizeof(float) * (size_t)HD);
        float *sc = malloc(sizeof(float) * (size_t)R);
        float *bias = malloc(sizeof(float) * (size_t)OD);
        float *dwb = malloc(sizeof(float) * (size_t)C * 5);
        if (!ones || !normw || !perd || !perk || !sc || !bias || !dwb) {
            free(ones); free(normw); free(perd); free(perk);
            free(sc); free(bias); free(dwb);
            snprintf(err, errcap, "out of memory for the audio tower");
            goto fail;
        }
        for (int i = 0; i < FF; i++) ones[i] = 1.0f;
        const float q_scale = (1.0f / sqrtf((float)HD)) / logf(2.0f);
        const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);

#define FREE_BATCH() do { \
    free(offs); free(cns); free(cur); free(res); free(hn); \
    free(ta); free(tb); free(tc); free(q); free(k); free(v); free(ao); \
    free(hc); free(xbuf); free(xp); free(yp); \
    free(x0); free(x1); free(x2); \
} while (0)

        int ci0 = 0;
        while (ci0 < mels->n_chunks) {
            int ci1 = ci0, nb = 0;
            while (ci1 < mels->n_chunks) {
                const int cn = mh_mel_tokens_gemma4a(mels->chunks[ci1].n_frames);
                if (cn <= 0 || cn > G4A_MAX_POS) {
                    snprintf(err, errcap, "audio chunk makes %d tokens, over the %d limit",
                             cn, G4A_MAX_POS);
                    free(ones); free(normw); free(perd); free(perk);
                    free(sc); free(bias); free(dwb);
                    goto fail;
                }
                if (ci1 > ci0 && nb + cn > G4A_BATCH_TOKENS) break;
                nb += cn;
                ci1++;
            }
            const int nc = ci1 - ci0;
            int *offs = NULL, *cns = NULL;
            float *x0 = NULL, *x1 = NULL, *x2 = NULL;
            float *cur = NULL, *res = NULL, *hn = NULL;
            float *ta = NULL, *tb = NULL, *tc = NULL;
            float *q = NULL, *k = NULL, *v = NULL, *ao = NULL, *hc = NULL;
            float *xbuf = NULL;
            float **xp = NULL, **yp = NULL;
            offs = malloc(sizeof(int) * (size_t)nc);
            cns = malloc(sizeof(int) * (size_t)nc);
            cur = malloc(sizeof(float) * (size_t)nb * C);
            res = malloc(sizeof(float) * (size_t)nb * C);
            hn = malloc(sizeof(float) * (size_t)nb * FF);
            ta = malloc(sizeof(float) * (size_t)nb * FF);
            tb = malloc(sizeof(float) * (size_t)nb * FF);
            tc = malloc(sizeof(float) * (size_t)nb * FF);
            q = malloc(sizeof(float) * (size_t)nb * C);
            k = malloc(sizeof(float) * (size_t)nb * C);
            v = malloc(sizeof(float) * (size_t)nb * C);
            ao = malloc(sizeof(float) * (size_t)nb * C);
            hc = malloc(sizeof(float) * (size_t)nb * C);
            xbuf = malloc(sizeof(float) * (size_t)nb * FF);
            const int slots = (nb > R ? nb : R) + 4;
            xp = malloc(sizeof(float *) * (size_t)slots);
            yp = malloc(sizeof(float *) * (size_t)slots);
            if (!offs || !cns || !cur || !res || !hn || !ta || !tb || !tc ||
                !q || !k || !v || !ao || !hc || !xbuf || !xp || !yp) {
                FREE_BATCH();
                free(ones); free(normw); free(perd); free(perk);
                free(sc); free(bias); free(dwb);
                snprintf(err, errcap, "out of memory for the audio tower");
                goto fail;
            }

            int at = 0;
            for (int j = 0; j < nc; j++) {
                const mh_mel *m = &mels->chunks[ci0 + j];
                const int T0 = m->n_frames;
                const int T1 = (T0 - 1) / 2 + 1;
                const int T2 = (T1 - 1) / 2 + 1;
                cns[j] = T2;
                offs[j] = at;
                at += T2;
                x0 = calloc((size_t)T0 * 128, sizeof(float));
                x1 = malloc(sizeof(float) * (size_t)T1 * 64 * 128);
                x2 = malloc(sizeof(float) * (size_t)T2 * 32 * 32);
                if (!x0 || !x1 || !x2) {
                    FREE_BATCH();
                    free(ones); free(normw); free(perd); free(perk);
                    free(sc); free(bias); free(dwb);
                    snprintf(err, errcap, "out of memory for the audio tower");
                    goto fail;
                }
                for (int t = 0; t < T0; t++)
                    for (int f = 0; f < 128; f++)
                        x0[(size_t)t * 128 + f] = m->data[(size_t)f * T0 + t];
                /* first strided conv: 3x3x1 -> 128, freq 128 -> 64 */
                for (int t = 0; t < T1; t++) {
                    for (int f = 0; f < 64; f++) {
                        float *dst = x1 + ((size_t)t * 64 + f) * 128;
                        memset(dst, 0, sizeof(float) * 128);
                        for (int kh = 0; kh < 3; kh++) {
                            const int ti = 2 * t + kh - 1;
                            if (ti < 0 || ti >= T0) continue;
                            for (int kw = 0; kw < 3; kw++) {
                                const int fi = 2 * f + kw - 1;
                                if (fi < 0 || fi >= 128) continue;
                                const float val = x0[(size_t)ti * 128 + fi];
                                for (int oc = 0; oc < 128; oc++)
                                    dst[oc] += val * w_conv0[kw + 3 * kh + 9 * oc];
                            }
                        }
                        layer_norm_ch(dst, dst, n_conv0, 128, eps);
                        for (int oc = 0; oc < 128; oc++) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
                    }
                }
                /* second strided conv: 3x3x128 -> 32, freq 64 -> 32 */
                for (int t = 0; t < T2; t++) {
                    for (int f = 0; f < 32; f++) {
                        float *dst = x2 + ((size_t)t * 32 + f) * 32;
                        memset(dst, 0, sizeof(float) * 32);
                        for (int kh = 0; kh < 3; kh++) {
                            const int ti = 2 * t + kh - 1;
                            if (ti < 0 || ti >= T1) continue;
                            for (int kw = 0; kw < 3; kw++) {
                                const int fi = 2 * f + kw - 1;
                                if (fi < 0 || fi >= 64) continue;
                                const float *src = x1 + ((size_t)ti * 64 + fi) * 128;
                                for (int ic = 0; ic < 128; ic++) {
                                    const float val = src[ic];
                                    const int base = kw + 3 * kh + 9 * ic;
                                    for (int oc = 0; oc < 32; oc++)
                                        dst[oc] += val * w_conv1[base + 9 * 128 * oc];
                                }
                            }
                        }
                        layer_norm_ch(dst, dst, n_conv1, 32, eps);
                        for (int oc = 0; oc < 32; oc++) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
                    }
                }
                for (int t = 0; t < T2; t++)
                    for (int f = 0; f < 32; f++)
                        memcpy(hc + ((size_t)(offs[j] + t) * C) + (size_t)f * 32,
                               x2 + ((size_t)t * 32 + f) * 32, sizeof(float) * 32);
                free(x0); x0 = NULL;
                free(x1); x1 = NULL;
                free(x2); x2 = NULL;
            }
            if (mmv(p, p->a.inp_proj, -1, clv, hc, 1024, cur, C, nb, xbuf, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run the audio input projection");
                goto batch_bad;
            }

            for (int l = 0; l < L; l++) {
                const int cq = clamp_code(p, l, MH_ACL_Q);
                const int ck = clamp_code(p, l, MH_ACL_K);
                const int cv = clamp_code(p, l, MH_ACL_V);
                const int co = clamp_code(p, l, MH_ACL_O);
                const int cup = clamp_code(p, l, MH_ACL_FFN_UP);
                const int cdown = clamp_code(p, l, MH_ACL_FFN_DOWN);
                const int cup1 = clamp_code(p, l, MH_ACL_FFN_UP1);
                const int cdown1 = clamp_code(p, l, MH_ACL_FFN_DOWN1);
                const int cpw1 = clamp_code(p, l, MH_ACL_CONV_PW1);
                const int cpw2 = clamp_code(p, l, MH_ACL_CONV_PW2);

                memcpy(res, cur, sizeof(float) * (size_t)nb * C);

                /* FFN 1 */
                if (loadf(p, p->a.ffn_norm[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read ffn norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
                if (mmv(p, p->a.ffn_up[l], cup, clv, hn, C, ta, FF, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run ffn up of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    g_be->silu_mul(tb + (size_t)t * FF, ta + (size_t)t * FF, ones, FF);
                if (mmv(p, p->a.ffn_down[l], cdown, clv, tb, FF, tc, C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run ffn down of audio layer %d", l);
                    goto batch_bad;
                }
                if (loadf(p, p->a.ffn_post[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read ffn post norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++) {
                    rmsn_out(hn + (size_t)t * C, tc + (size_t)t * C, normw, C, eps);
                    float *r = res + (size_t)t * C;
                    const float *h = hn + (size_t)t * C;
                    for (int i = 0; i < C; i++) r[i] += 0.5f * h[i];
                }

                /* local causal attention with relative position bias */
                if (loadf(p, p->a.attn_pre[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read attention norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
                if (mmv(p, p->a.attn_q[l], cq, clv, hn, C, q, C, nb, xbuf, xp, yp) != 0 ||
                    mmv(p, p->a.attn_k[l], ck, clv, hn, C, k, C, nb, xbuf, xp, yp) != 0 ||
                    mmv(p, p->a.attn_v[l], cv, clv, hn, C, v, C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run attention projections of audio layer %d", l);
                    goto batch_bad;
                }
                if (mmv(p, p->a.attn_k_rel[l], -1, clv, pos_emb, C, rpe, C, R, NULL, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run the relative position projection of layer %d", l);
                    goto batch_bad;
                }
                if (loadf(p, p->a.per_dim[l], perd) != 0) {
                    snprintf(err, errcap, "cannot read the per dim scale of layer %d", l);
                    goto batch_bad;
                }
                if (p->a.per_dim_k[l] >= 0 && loadf(p, p->a.per_dim_k[l], perk) != 0) {
                    snprintf(err, errcap, "cannot read the per dim k scale of layer %d", l);
                    goto batch_bad;
                }
                const int has_pk = p->a.per_dim_k[l] >= 0;
                for (int t = 0; t < nb; t++) {
                    for (int h = 0; h < NH; h++) {
                        float *qh = q + (size_t)t * C + (size_t)h * HD;
                        float *kh = k + (size_t)t * C + (size_t)h * HD;
                        for (int d = 0; d < HD; d++) {
                            qh[d] *= q_scale * perd[d];
                            kh[d] *= k_scale * (has_pk ? perk[d] : 1.0f);
                        }
                    }
                }
                for (int j = 0; j < nc; j++) {
                    const int off = offs[j];
                    const int n = cns[j];
                    for (int t = 0; t < n; t++) {
                        int k0 = t - 11;
                        if (k0 < 0) k0 = 0;
                        const int nk = t - k0 + 1;
                        const int gt = off + t;
                        for (int h = 0; h < NH; h++) {
                            const float *qh = q + (size_t)gt * C + (size_t)h * HD;
                            float *out_h = ao + (size_t)gt * C + (size_t)h * HD;
                            for (int jj = 0; jj < nk; jj++) {
                                const int kk = k0 + jj;
                                const int d = t - kk;
                                const int r = 12 - d;
                                const float *rph = rpe + (size_t)r * C + (size_t)h * HD;
                                float s = g_be->dot_f32(qh, k + (size_t)(off + kk) * C + (size_t)h * HD, HD) +
                                          g_be->dot_f32(qh, rph, HD);
                                sc[jj] = 50.0f * tanhf(s / 50.0f);
                            }
                            g_be->softmax(sc, nk);
                            memset(out_h, 0, sizeof(float) * HD);
                            for (int jj = 0; jj < nk; jj++) {
                                const int kk = k0 + jj;
                                g_be->vec_scale_add(out_h,
                                                    v + (size_t)(off + kk) * C + (size_t)h * HD,
                                                    sc[jj], HD);
                            }
                        }
                    }
                }
                if (mmv(p, p->a.attn_out[l], co, clv, ao, C, ta, C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run attention output of audio layer %d", l);
                    goto batch_bad;
                }
                if (loadf(p, p->a.attn_post[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read attention post norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++) {
                    rmsn_out(hn + (size_t)t * C, ta + (size_t)t * C, normw, C, eps);
                    float *r = res + (size_t)t * C;
                    const float *h = hn + (size_t)t * C;
                    for (int i = 0; i < C; i++) r[i] += h[i];
                }

                /* convolution module */
                if (loadf(p, p->a.conv_in_norm[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read conv norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
                if (mmv(p, p->a.conv_pw1[l], cpw1, clv, hn, C, ta, 2 * C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run conv pw1 of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++) {
                    const float *a = ta + (size_t)t * 2 * C;
                    const float *g = a + C;
                    float *d = hc + (size_t)t * C;
                    for (int i = 0; i < C; i++)
                        d[i] = a[i] / (1.0f + expf(-g[i]));
                }
                if (loadf(p, p->a.conv_dw[l], dwb) != 0) {
                    snprintf(err, errcap, "cannot read conv dw of audio layer %d", l);
                    goto batch_bad;
                }
                for (int j = 0; j < nc; j++) {
                    const int off = offs[j];
                    const int n = cns[j];
                    for (int t = 0; t < n; t++) {
                        for (int c = 0; c < C; c++) {
                            double acc = 0.0;
                            for (int tap = 0; tap < 5; tap++) {
                                const int ti = t - 4 + tap;
                                if (ti < 0) continue;
                                acc += (double)dwb[c * 5 + tap] *
                                       hc[(size_t)(off + ti) * C + c];
                            }
                            tb[(size_t)(off + t) * C + c] = (float)acc;
                        }
                    }
                }
                if (loadf(p, p->a.conv_out_norm[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read conv post norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(hc + (size_t)t * C, tb + (size_t)t * C, normw, C, eps);
                for (size_t i = 0; i < (size_t)nb * C; i++) hc[i] = silu1(hc[i]);
                if (mmv(p, p->a.conv_pw2[l], cpw2, clv, hc, C, ta, C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run conv pw2 of audio layer %d", l);
                    goto batch_bad;
                }
                for (size_t i = 0; i < (size_t)nb * C; i++) res[i] += ta[i];

                /* FFN 2 */
                if (loadf(p, p->a.ffn_norm1[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read ffn1 norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(hn + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
                if (mmv(p, p->a.ffn_up1[l], cup1, clv, hn, C, ta, FF, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run ffn1 up of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    g_be->silu_mul(tb + (size_t)t * FF, ta + (size_t)t * FF, ones, FF);
                if (mmv(p, p->a.ffn_down1[l], cdown1, clv, tb, FF, tc, C, nb, xbuf, xp, yp) != 0) {
                    snprintf(err, errcap, "cannot run ffn1 down of audio layer %d", l);
                    goto batch_bad;
                }
                if (loadf(p, p->a.ffn_post1[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read ffn1 post norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++) {
                    rmsn_out(hn + (size_t)t * C, tc + (size_t)t * C, normw, C, eps);
                    float *r = res + (size_t)t * C;
                    const float *h = hn + (size_t)t * C;
                    for (int i = 0; i < C; i++) r[i] += 0.5f * h[i];
                }
                if (loadf(p, p->a.ln2[l], normw) != 0) {
                    snprintf(err, errcap, "cannot read the layer norm of audio layer %d", l);
                    goto batch_bad;
                }
                for (int t = 0; t < nb; t++)
                    rmsn_out(cur + (size_t)t * C, res + (size_t)t * C, normw, C, eps);
            }

            /* output projection, norm and projection into text width */
            if (mmv(p, p->a.out_w, -1, clv, cur, C, ta, OD, nb, NULL, xp, yp) != 0 ||
                loadf(p, p->a.out_b, bias) != 0) {
                snprintf(err, errcap, "cannot run the audio output projection");
                goto batch_bad;
            }
            for (int t = 0; t < nb; t++)
                for (int i = 0; i < OD; i++) ta[(size_t)t * OD + i] += bias[i];
            for (int t = 0; t < nb; t++)
                rmsn_out(hn + (size_t)t * OD, ta + (size_t)t * OD, NULL, OD, eps);
            if (mmv(p, p->a.mm_proj, -1, clv, hn, OD,
                    out_rows + (size_t)out_at * OD, OD, nb, NULL, xp, yp) != 0) {
                snprintf(err, errcap, "cannot run the audio text projection");
                goto batch_bad;
            }
            out_at += nb;
            FREE_BATCH();
            ci0 = ci1;
            continue;

batch_bad:
            FREE_BATCH();
            free(ones); free(normw); free(perd); free(perk);
            free(sc); free(bias); free(dwb);
            goto fail;
        }
#undef FREE_BATCH
        free(ones); free(normw); free(perd); free(perk);
        free(sc); free(bias); free(dwb);
    }

    out->embd = out_rows;
    out->n_tokens = out_at;
    out->n_embd = OD;
    out->grid_h = 1;
    out->grid_w = out_at;
    out->n_patches = out_at;
    out->n_deep = 0;
    free(clv); free(pos_emb); free(rpe);
    free(w_conv0); free(w_conv1); free(n_conv0); free(n_conv1);
    return 0;

fail:
    free(clv); free(pos_emb); free(rpe);
    free(w_conv0); free(w_conv1); free(n_conv0); free(n_conv1);
    free(out_rows);
    return -1;
}
