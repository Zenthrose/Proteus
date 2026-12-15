/* lfm3gen.c - LFM3-Omni speech output for a projector with lfm3a_gen tensors.
 *
 * The speech output has two networks:
 *   - a.gen.code.*: a 3-layer depthformer that samples a frame of 12 FSQ codes
 *     with MaskGIT (12 codebooks, blocks of 4) from one LM hidden row;
 *   - a.gen.wav.*: an 8-layer LiquidCodec decoder that turns the 12 codes into
 *     6 polar-spectrum frames, which a streaming host ISTFT turns into 24 kHz
 *     PCM (1280-point FFT, hop 320). The feedback row for the next LM step is
 *     the sum of the 12 codebook output embeddings.
 *
 * This mirrors the reference mtmd lfm3a-gen.cpp / TensorSharp LFM3 speech path.
 */
#include "vision/lfm3gen.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/core.h"
#include "model/weightstore.h"

#define L3G_CB        12
#define L3G_VOCAB     2017
#define L3G_EOS       2016
#define L3G_DEPTH_W   1024
#define L3G_DEPTH_FF  2816
#define L3G_DEPTH_L   3
#define L3G_DEPTH_H   32
#define L3G_DEPTH_KV  8
#define L3G_DEPTH_HD  32
#define L3G_CODEC_W   512
#define L3G_CODEC_FF  2304
#define L3G_CODEC_L   8
#define L3G_CODEC_H   8
#define L3G_CODEC_KV  2
#define L3G_CODEC_HD  64
#define L3G_CODEC_WIN 30
#define L3G_CODEC_TAP 7
#define L3G_STACK     6
#define L3G_NFFT      1280
#define L3G_HOP       320
#define L3G_BINS      (L3G_NFFT / 2 + 1)
#define L3G_RATE      24000
#define L3G_FSQ_DIM   4
#define L3G_QUANT_DIM 256

typedef struct {
    int q, k, v, o, gate, qn, kn, ln1, ln2, fg, fu, fd;
    int conv, dw, pw1, pw2, post_a, post_f;
} l3g_layer;

struct mh_lfm3_gen {
    mh_mmproj *p;
    int hidden;
    float temp, penalty;
    int topk, rep_window;
    uint64_t rng;

    int hist[64][L3G_CB];
    int hist_n;

    /* depthformer tensor indexes */
    int proj_in_w, proj_in_b, mask_embd, embd_w, head_norm, output_norm, out_embd;
    l3g_layer dl[L3G_DEPTH_L];

    /* codec tensor indexes */
    int quant_cb, quant_w, quant_b, in_w, in_b, out_norm, out_w, out_b;
    l3g_layer cl[L3G_CODEC_L];

    /* codec stream state */
    int codec_pos;
    float conv_state[L3G_CODEC_L][L3G_CODEC_TAP - 1][L3G_CODEC_W];
    float attn_k[L3G_CODEC_L][L3G_CODEC_WIN - 1][L3G_CODEC_KV * L3G_CODEC_HD];
    float attn_v[L3G_CODEC_L][L3G_CODEC_WIN - 1][L3G_CODEC_KV * L3G_CODEC_HD];
    int attn_n[L3G_CODEC_L];

    /* streaming ISTFT state */
    float overlap[L3G_NFFT], wsum[L3G_NFFT];
    float window[L3G_NFFT];
    double cos_tab[L3G_NFFT], sin_tab[L3G_NFFT];
    double *fft_re, *fft_im, *fft_sre, *fft_sim;
    int pad_remove;

    float *pcm;
    int n_pcm, cap_pcm;
};

static int mv(mh_mmproj *p, int idx, const float *x, int xs, float *y, int ys, int n)
{
    if (idx < 0 || n <= 0 || n > 64) return -1;
    const float *xp[64];
    float *yp[64];
    for (int i = 0; i < n; i++) {
        xp[i] = x + (size_t)i * (size_t)xs;
        yp[i] = y + (size_t)i * (size_t)ys;
    }
    return ws_matvec_batch(&p->ws, g_be, &p->g.tensors[idx], xp, n, yp);
}

static int loadf(mh_mmproj *p, int idx, float *dst)
{
    if (idx < 0) return -1;
    return ws_load_full(&p->ws, g_be, &p->g.tensors[idx], dst);
}

static int load_row(mh_mmproj *p, int idx, int row, float *dst)
{
    if (idx < 0) return -1;
    return ws_read_row(&p->ws, g_be, &p->g.tensors[idx], row, dst);
}

static void rmsnorm_w(float *out, const float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static float sigmoidf1(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf1(float x) { return x / (1.0f + expf(-x)); }

static void rope_neox_one(float *x, int hd, int pos, double theta, double *freq)
{
    const int half = hd / 2;
    for (int i = 0; i < half; i++) {
        const double a = (double)pos * freq[i];
        const float c = (float)cos(a), s = (float)sin(a);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

static void rope_freqs(double *freq, int hd, double theta)
{
    for (int i = 0; i < hd / 2; i++)
        freq[i] = pow(theta, -2.0 * (double)i / (double)hd);
}

static uint64_t rng_next(mh_lfm3_gen *g)
{
    uint64_t x = g->rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g->rng = x;
    return x * 2685821657736338717ULL;
}

static double rng_double(mh_lfm3_gen *g)
{
    return (double)(rng_next(g) >> 11) * (1.0 / 9007199254740992.0);
}

static int rng_below(mh_lfm3_gen *g, int n)
{
    return (int)(rng_double(g) * (double)n);
}

static int pcm_append(mh_lfm3_gen *g, const float *s, int n, char *err, size_t errcap)
{
    if (n <= 0) return 0;
    if (g->n_pcm + n > g->cap_pcm) {
        int nc = g->cap_pcm > 0 ? g->cap_pcm : 4096;
        while (nc < g->n_pcm + n) nc *= 2;
        float *np = realloc(g->pcm, sizeof(float) * (size_t)nc);
        if (!np) {
            snprintf(err, errcap, "out of memory for the speech samples");
            return -1;
        }
        g->pcm = np;
        g->cap_pcm = nc;
    }
    memcpy(g->pcm + g->n_pcm, s, sizeof(float) * (size_t)n);
    g->n_pcm += n;
    return 0;
}

/* ---- depthformer --------------------------------------------------------- */

static int depth_pass(mh_lfm3_gen *g, const float *proj, const int codes[L3G_CB],
                      const int *selected, int n_sel, float *logits)
{
    mh_mmproj *p = g->p;
    const int W = L3G_DEPTH_W, FF = L3G_DEPTH_FF, H = L3G_DEPTH_H;
    const int KV = L3G_DEPTH_KV, HD = L3G_DEPTH_HD, KVD = KV * HD;
    const float eps = 1e-5f;
    double freq[64];
    rope_freqs(freq, HD, 1.0e6);

    float *x = calloc((size_t)L3G_CB * W, sizeof(float));
    float *h = calloc((size_t)L3G_CB * W, sizeof(float));
    float *q = calloc((size_t)L3G_CB * W, sizeof(float));
    float *k = calloc((size_t)L3G_CB * KVD, sizeof(float));
    float *v = calloc((size_t)L3G_CB * KVD, sizeof(float));
    float *ao = calloc((size_t)L3G_CB * W, sizeof(float));
    float *gate = calloc((size_t)L3G_CB * H, sizeof(float));
    float *fg = calloc((size_t)L3G_CB * FF, sizeof(float));
    float *fu = calloc((size_t)L3G_CB * FF, sizeof(float));
    float *act = calloc((size_t)L3G_CB * FF, sizeof(float));
    float *tmp = calloc((size_t)L3G_CB * W, sizeof(float));
    float *lnw = calloc((size_t)W, sizeof(float));
    float *maskw = calloc((size_t)W, sizeof(float));
    float *qn = calloc((size_t)HD, sizeof(float));
    float *kn = calloc((size_t)HD, sizeof(float));
    int rc = -1;
    if (!x || !h || !q || !k || !v || !ao || !gate || !fg || !fu || !act ||
        !tmp || !lnw || !maskw || !qn || !kn) goto done;

    if (loadf(p, g->mask_embd, maskw) != 0) goto done;
    for (int cb = 0; cb < L3G_CB; cb++) {
        float *row = x + (size_t)cb * W;
        memcpy(row, proj + (size_t)cb * W, sizeof(float) * (size_t)W);
        if (codes[cb] >= 0) {
            if (codes[cb] >= L3G_VOCAB ||
                load_row(p, g->embd_w, cb * L3G_VOCAB + codes[cb], h) != 0)
                goto done;
            for (int i = 0; i < W; i++) row[i] += h[i];
        } else {
            for (int i = 0; i < W; i++) row[i] += maskw[i];
        }
    }

    for (int l = 0; l < L3G_DEPTH_L; l++) {
        const l3g_layer *ly = &g->dl[l];
        if (loadf(p, ly->ln1, lnw) != 0) goto done;
        for (int cb = 0; cb < L3G_CB; cb++)
            rmsnorm_w(h + (size_t)cb * W, x + (size_t)cb * W, lnw, W, eps);
        if (mv(p, ly->q, h, W, q, W, L3G_CB) != 0 ||
            mv(p, ly->k, h, W, k, KVD, L3G_CB) != 0 ||
            mv(p, ly->v, h, W, v, KVD, L3G_CB) != 0 ||
            mv(p, ly->gate, h, W, gate, H, L3G_CB) != 0) goto done;
        if (loadf(p, ly->qn, qn) != 0 || loadf(p, ly->kn, kn) != 0) goto done;
        for (int cb = 0; cb < L3G_CB; cb++) {
            for (int hh = 0; hh < H; hh++) {
                float *vq = q + (size_t)cb * W + (size_t)hh * HD;
                rmsnorm_w(vq, vq, qn, HD, eps);
                rope_neox_one(vq, HD, cb, 1.0e6, freq);
            }
            for (int kh = 0; kh < KV; kh++) {
                float *vk = k + (size_t)cb * KVD + (size_t)kh * HD;
                rmsnorm_w(vk, vk, kn, HD, eps);
                rope_neox_one(vk, HD, cb, 1.0e6, freq);
            }
        }
        const float scale = 1.0f / sqrtf((float)HD);
        for (int cb = 0; cb < L3G_CB; cb++) {
            for (int hh = 0; hh < H; hh++) {
                const float *qi = q + (size_t)cb * W + (size_t)hh * HD;
                const int kh = hh * KV / H;
                float sc[L3G_CB];
                float mx = -1e30f;
                for (int j = 0; j < L3G_CB; j++) {
                    const float *kj = k + (size_t)j * KVD + (size_t)kh * HD;
                    double dot = 0.0;
                    for (int d = 0; d < HD; d++) dot += (double)qi[d] * (double)kj[d];
                    sc[j] = (float)dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < L3G_CB; j++) {
                    sc[j] = (float)exp((double)(sc[j] - mx));
                    sum += (double)sc[j];
                }
                const float inv = (float)(1.0 / sum);
                float *o = ao + (size_t)cb * W + (size_t)hh * HD;
                memset(o, 0, sizeof(float) * (size_t)HD);
                for (int j = 0; j < L3G_CB; j++) {
                    const float wgt = sc[j] * inv;
                    const float *vj = v + (size_t)j * KVD + (size_t)kh * HD;
                    for (int d = 0; d < HD; d++) o[d] += wgt * vj[d];
                }
                const float gsig = sigmoidf1(gate[(size_t)cb * H + hh]);
                for (int d = 0; d < HD; d++) o[d] *= gsig;
            }
        }
        if (mv(p, ly->o, ao, W, tmp, W, L3G_CB) != 0) goto done;
        for (int i = 0; i < L3G_CB * W; i++) x[i] += tmp[i];

        if (loadf(p, ly->ln2, lnw) != 0) goto done;
        for (int cb = 0; cb < L3G_CB; cb++)
            rmsnorm_w(h + (size_t)cb * W, x + (size_t)cb * W, lnw, W, eps);
        if (mv(p, ly->fg, h, W, fg, FF, L3G_CB) != 0 ||
            mv(p, ly->fu, h, W, fu, FF, L3G_CB) != 0) goto done;
        for (int i = 0; i < L3G_CB * FF; i++) act[i] = siluf1(fg[i]) * fu[i];
        if (mv(p, ly->fd, act, FF, tmp, W, L3G_CB) != 0) goto done;
        for (int i = 0; i < L3G_CB * W; i++) x[i] += tmp[i];
    }

    if (loadf(p, g->output_norm, lnw) != 0) goto done;
    for (int cb = 0; cb < L3G_CB; cb++)
        rmsnorm_w(x + (size_t)cb * W, x + (size_t)cb * W, lnw, W, eps);
    for (int s = 0; s < n_sel; s++) {
        const int cb = selected[s];
        if (cb < 0 || cb >= L3G_CB) goto done;
        if (load_row(p, g->head_norm, cb, lnw) != 0) goto done;
        float *y = x + (size_t)cb * W;
        rmsnorm_w(y, y, lnw, W, eps);
        const float *xp[1] = { y };
        float *yp[1] = { logits + (size_t)s * L3G_VOCAB };
        if (ws_matvec_rows_batch(&p->ws, g_be, &p->g.tensors[g->embd_w],
                                 cb * L3G_VOCAB, L3G_VOCAB, xp, 1, yp) != 0)
            goto done;
    }
    rc = 0;
done:
    free(x); free(h); free(q); free(k); free(v); free(ao); free(gate);
    free(fg); free(fu); free(act); free(tmp); free(lnw); free(maskw);
    free(qn); free(kn);
    return rc;
}

static void apply_rep_penalty(mh_lfm3_gen *g, int cb, float *l)
{
    if (g->penalty <= 1.0f || g->rep_window <= 0 || g->hist_n <= 0) return;
    unsigned char seen[L3G_VOCAB];
    memset(seen, 0, sizeof seen);
    for (int i = 0; i < g->hist_n; i++) {
        const int c = g->hist[i][cb];
        if (c < 0 || c >= L3G_VOCAB || seen[c]) continue;
        seen[c] = 1;
        l[c] = l[c] > 0.0f ? l[c] / g->penalty : l[c] * g->penalty;
    }
}

static int draw_code(mh_lfm3_gen *g, const float *l)
{
    if (g->temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < L3G_VOCAB; i++) if (l[i] > l[best]) best = i;
        return best;
    }
    float min_l = -INFINITY;
    if (g->topk > 0 && g->topk < L3G_VOCAB) {
        float *sorted = malloc(sizeof(float) * L3G_VOCAB);
        if (sorted) {
            memcpy(sorted, l, sizeof(float) * L3G_VOCAB);
            /* selection: find the topk-th largest value with a simple sort */
            for (int i = 0; i < L3G_VOCAB; i++) {
                for (int j = i + 1; j < L3G_VOCAB; j++) {
                    if (sorted[j] < sorted[i]) {
                        const float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t;
                    }
                }
            }
            min_l = sorted[L3G_VOCAB - g->topk];
            free(sorted);
        }
    }
    float mx = -INFINITY;
    for (int i = 0; i < L3G_VOCAB; i++) if (l[i] > mx) mx = l[i];
    double sum = 0.0;
    double prob[L3G_VOCAB];
    for (int i = 0; i < L3G_VOCAB; i++) {
        prob[i] = l[i] < min_l ? 0.0 : exp((double)(l[i] - mx) / (double)g->temp);
        sum += prob[i];
    }
    double r = rng_double(g) * sum;
    for (int i = 0; i < L3G_VOCAB; i++) {
        r -= prob[i];
        if (r <= 0.0) return i;
    }
    return L3G_VOCAB - 1;
}

/* ---- codec decoder ------------------------------------------------------- */

static void ifft_rec(const double *re, const double *im, int off, int stride, int n,
                     const double *ct, const double *st, int N,
                     double *ore, double *oim, int oat)
{
    if (n % 2 == 1) {
        const int step = N / n;
        for (int k = 0; k < n; k++) {
            double sr = 0.0, si = 0.0;
            for (int t = 0; t < n; t++) {
                const int idx = (int)(((long long)k * t * step) % N);
                const double c = ct[idx], s = st[idx];
                const double xr = re[off + t * stride], xi = im[off + t * stride];
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            ore[oat + k] = sr;
            oim[oat + k] = si;
        }
        return;
    }
    const int half = n / 2;
    ifft_rec(re, im, off, stride * 2, half, ct, st, N, ore, oim, oat);
    ifft_rec(re, im, off + stride, stride * 2, half, ct, st, N, ore, oim, oat + half);
    const int tw = N / n;
    for (int k = 0; k < half; k++) {
        const double c = ct[k * tw], s = st[k * tw];
        const double er = ore[oat + k], ei = oim[oat + k];
        const double orr = ore[oat + half + k], oi = oim[oat + half + k];
        const double tr = c * orr - s * oi, ti = c * oi + s * orr;
        ore[oat + k] = er + tr;
        oim[oat + k] = ei + ti;
        ore[oat + half + k] = er - tr;
        oim[oat + half + k] = ei - ti;
    }
}

static int istft_emit(mh_lfm3_gen *g, int count, int trim_leading,
                      char *err, size_t errcap)
{
    float frame[L3G_HOP];
    if (count > L3G_HOP) count = L3G_HOP;
    for (int i = 0; i < count; i++)
        frame[i] = g->wsum[i] > 1e-8f ? g->overlap[i] / g->wsum[i] : g->overlap[i];
    memmove(g->overlap, g->overlap + count, sizeof(float) * (size_t)(L3G_NFFT - count));
    memset(g->overlap + (L3G_NFFT - count), 0, sizeof(float) * (size_t)count);
    memmove(g->wsum, g->wsum + count, sizeof(float) * (size_t)(L3G_NFFT - count));
    memset(g->wsum + (L3G_NFFT - count), 0, sizeof(float) * (size_t)count);
    int skip = 0;
    if (trim_leading) {
        skip = g->pad_remove < count ? g->pad_remove : count;
        g->pad_remove -= skip;
    }
    if (count - skip > 0)
        return pcm_append(g, frame + skip, count - skip, err, errcap);
    return 0;
}

static int istft_frame(mh_lfm3_gen *g, const float *logmag, const float *phase,
                       char *err, size_t errcap)
{
    const int N = L3G_NFFT, B = L3G_BINS;
    double *re = g->fft_re, *im = g->fft_im;
    memset(re, 0, sizeof(double) * N);
    memset(im, 0, sizeof(double) * N);
    for (int j = 0; j < B; j++) {
        const double mag = exp((double)logmag[j]);
        re[j] = mag * cos((double)phase[j]);
        im[j] = mag * sin((double)phase[j]);
    }
    for (int j = 1; j < B - 1; j++) {
        re[N - j] = re[j];
        im[N - j] = -im[j];
    }
    ifft_rec(re, im, 0, 1, N, g->cos_tab, g->sin_tab, N,
             g->fft_sre, g->fft_sim, 0);
    for (int j = 0; j < N; j++) {
        const float w = g->window[j];
        g->wsum[j] += w * w;
        g->overlap[j] += (float)(g->fft_sre[j] / (double)N) * w;
    }
    return istft_emit(g, L3G_HOP, 1, err, errcap);
}

static void istft_reset(mh_lfm3_gen *g)
{
    memset(g->overlap, 0, sizeof g->overlap);
    memset(g->wsum, 0, sizeof g->wsum);
    g->pad_remove = (L3G_NFFT - L3G_HOP) / 2;
}

static int decode_frame(mh_lfm3_gen *g, const int codes[L3G_CB], char *err, size_t errcap)
{
    mh_mmproj *p = g->p;
    const int C = L3G_CODEC_W, FF = L3G_CODEC_FF, HD = L3G_CODEC_HD;
    const int KVD = L3G_CODEC_KV * HD, N = L3G_STACK;
    const float eps = 1e-5f;
    double qfreq[L3G_CODEC_HD / 2];
    rope_freqs(qfreq, HD, 1.0e6);

    float *x = calloc((size_t)N * C, sizeof(float));
    float *h = calloc((size_t)N * C, sizeof(float));
    float *q = calloc((size_t)N * C, sizeof(float));
    float *k = calloc((size_t)N * KVD, sizeof(float));
    float *v = calloc((size_t)N * KVD, sizeof(float));
    float *gate = calloc((size_t)N * L3G_CODEC_H, sizeof(float));
    float *bcx = calloc((size_t)N * 3 * C, sizeof(float));
    float *mix = calloc((size_t)N * C, sizeof(float));
    float *cc = calloc((size_t)N * C, sizeof(float));
    float *att = calloc((size_t)N * C, sizeof(float));
    float *fg = calloc((size_t)N * FF, sizeof(float));
    float *fu = calloc((size_t)N * FF, sizeof(float));
    float *act = calloc((size_t)N * FF, sizeof(float));
    float *ffd = calloc((size_t)N * C, sizeof(float));
    float *out = calloc((size_t)N * (2 * L3G_BINS), sizeof(float));
    float *dww = calloc((size_t)L3G_CODEC_W * L3G_CODEC_TAP, sizeof(float));
    float *lnw = calloc((size_t)FF, sizeof(float));
    float *qn = calloc((size_t)HD, sizeof(float));
    float *kn = calloc((size_t)HD, sizeof(float));
    float *fbuf = calloc((size_t)L3G_CODEC_W, sizeof(float));
    const float *qs[L3G_STACK];
    int rc = -1;
    if (!x || !h || !q || !k || !v || !gate || !bcx || !mix || !cc || !att ||
        !fg || !fu || !act || !ffd || !out || !dww || !lnw || !qn || !kn || !fbuf)
        goto done;

    /* FSQ decode + quantizer + input projection for this frame */
    float qvals[L3G_CB * L3G_FSQ_DIM];
    float qout[L3G_QUANT_DIM];
    for (int cb = 0; cb < L3G_CB; cb++) {
        if (codes[cb] < 0 || codes[cb] >= L3G_EOS) {
            snprintf(err, errcap, "speech code %d is out of range", codes[cb]);
            goto done;
        }
        if (load_row(p, g->quant_cb, codes[cb], qvals + cb * L3G_FSQ_DIM) != 0)
            goto done;
    }
    if (mv(p, g->quant_w, qvals, L3G_CB * L3G_FSQ_DIM, qout, L3G_QUANT_DIM, 1) != 0)
        goto done;
    if (loadf(p, g->quant_b, lnw) != 0) goto done;
    for (int i = 0; i < L3G_QUANT_DIM; i++) qout[i] += lnw[i];
    if (mv(p, g->in_w, qout, L3G_QUANT_DIM, fbuf, C, 1) != 0) goto done;
    if (loadf(p, g->in_b, lnw) != 0) goto done;
    for (int i = 0; i < C; i++) fbuf[i] += lnw[i];
    for (int t = 0; t < N; t++) memcpy(x + (size_t)t * C, fbuf, sizeof(float) * (size_t)C);

    for (int l = 0; l < L3G_CODEC_L; l++) {
        const l3g_layer *ly = &g->cl[l];
        if (loadf(p, ly->ln1, lnw) != 0) goto done;
        for (int t = 0; t < N; t++)
            rmsnorm_w(h + (size_t)t * C, x + (size_t)t * C, lnw, C, eps);
        if (ly->conv) {
            if (mv(p, ly->pw1, h, C, bcx, 3 * C, N) != 0) goto done;
            if (loadf(p, ly->dw, dww) != 0) goto done;
            for (int t = 0; t < N; t++) {
                float b[L3G_CODEC_W], ccv[L3G_CODEC_W], bx[L3G_CODEC_W];
                const float *brow = bcx + (size_t)t * 3 * C;
                for (int i = 0; i < C; i++) bx[i] = brow[i] * brow[2 * C + i];
                for (int ch = 0; ch < C; ch++) {
                    double acc = 0.0;
                    const float *w = dww + (size_t)ch * L3G_CODEC_TAP;
                    for (int tap = 0; tap < L3G_CODEC_TAP; tap++) {
                        const float val = tap < L3G_CODEC_TAP - 1
                            ? g->conv_state[l][tap][ch] : bx[ch];
                        acc += (double)w[tap] * (double)val;
                    }
                    b[ch] = brow[C + ch] * (float)acc;
                    ccv[ch] = b[ch];
                }
                memcpy(cc + (size_t)t * C, ccv, sizeof(float) * (size_t)C);
                memmove(g->conv_state[l][0], g->conv_state[l][1],
                        sizeof(float) * (size_t)(C * (L3G_CODEC_TAP - 2)));
                memcpy(g->conv_state[l][L3G_CODEC_TAP - 2], bx,
                       sizeof(float) * (size_t)C);
            }
            if (mv(p, ly->pw2, cc, C, mix, C, N) != 0) goto done;
        } else {
            if (mv(p, ly->q, h, C, q, C, N) != 0 ||
                mv(p, ly->k, h, C, k, KVD, N) != 0 ||
                mv(p, ly->v, h, C, v, KVD, N) != 0 ||
                mv(p, ly->gate, h, C, gate, L3G_CODEC_H, N) != 0) goto done;
            if (loadf(p, ly->qn, qn) != 0 || loadf(p, ly->kn, kn) != 0) goto done;
            for (int t = 0; t < N; t++) {
                const int pos = g->codec_pos + t;
                for (int hh = 0; hh < L3G_CODEC_H; hh++) {
                    float *vq = q + (size_t)t * C + (size_t)hh * HD;
                    rmsnorm_w(vq, vq, qn, HD, eps);
                    rope_neox_one(vq, HD, pos, 1.0e6, qfreq);
                }
                for (int kh = 0; kh < L3G_CODEC_KV; kh++) {
                    float *vk = k + (size_t)t * KVD + (size_t)kh * HD;
                    rmsnorm_w(vk, vk, kn, HD, eps);
                    rope_neox_one(vk, HD, pos, 1.0e6, qfreq);
                }
                int prev = g->attn_n[l];
                const float scale = 1.0f / sqrtf((float)HD);
                for (int hh = 0; hh < L3G_CODEC_H; hh++) {
                    const int kh = hh * L3G_CODEC_KV / L3G_CODEC_H;
                    const float *vq = q + (size_t)t * C + (size_t)hh * HD;
                    float scores[L3G_CODEC_WIN];
                    float mx = -1e30f;
                    const int total = prev + 1;
                    for (int j = 0; j < prev; j++) {
                        const float *kj = g->attn_k[l][j] + (size_t)kh * HD;
                        double dot = 0.0;
                        for (int d = 0; d < HD; d++) dot += (double)vq[d] * (double)kj[d];
                        scores[j] = (float)dot * scale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    {
                        const float *kj = k + (size_t)t * KVD + (size_t)kh * HD;
                        double dot = 0.0;
                        for (int d = 0; d < HD; d++) dot += (double)vq[d] * (double)kj[d];
                        scores[prev] = (float)dot * scale;
                        if (scores[prev] > mx) mx = scores[prev];
                    }
                    double sum = 0.0;
                    for (int j = 0; j < total; j++) {
                        scores[j] = (float)exp((double)(scores[j] - mx));
                        sum += (double)scores[j];
                    }
                    const float inv = (float)(1.0 / sum);
                    float *o = att + (size_t)t * C + (size_t)hh * HD;
                    memset(o, 0, sizeof(float) * (size_t)HD);
                    for (int j = 0; j < prev; j++) {
                        const float wgt = scores[j] * inv;
                        const float *vj = g->attn_v[l][j] + (size_t)kh * HD;
                        for (int d = 0; d < HD; d++) o[d] += wgt * vj[d];
                    }
                    const float wgt = scores[prev] * inv;
                    const float *vj = v + (size_t)t * KVD + (size_t)kh * HD;
                    for (int d = 0; d < HD; d++) o[d] += wgt * vj[d];
                    const float gsig = sigmoidf1(gate[(size_t)t * L3G_CODEC_H + hh]);
                    for (int d = 0; d < HD; d++) o[d] *= gsig;
                }
                if (prev >= L3G_CODEC_WIN - 1) {
                    memmove(g->attn_k[l][0], g->attn_k[l][1],
                            sizeof(float) * (size_t)(L3G_CODEC_WIN - 2) * KVD);
                    memmove(g->attn_v[l][0], g->attn_v[l][1],
                            sizeof(float) * (size_t)(L3G_CODEC_WIN - 2) * KVD);
                    prev = L3G_CODEC_WIN - 2;
                }
                memcpy(g->attn_k[l][prev], k + (size_t)t * KVD, sizeof(float) * (size_t)KVD);
                memcpy(g->attn_v[l][prev], v + (size_t)t * KVD, sizeof(float) * (size_t)KVD);
                g->attn_n[l] = prev + 1;
            }
            if (mv(p, ly->o, att, C, mix, C, N) != 0) goto done;
        }
        /* sandwich post-attention norm and residual */
        if (loadf(p, ly->post_a, lnw) != 0) goto done;
        for (int t = 0; t < N; t++) {
            rmsnorm_w(fbuf, mix + (size_t)t * C, lnw, C, eps);
            for (int i = 0; i < C; i++) x[(size_t)t * C + i] += fbuf[i];
        }
        /* feed forward with sandwich post norm */
        if (loadf(p, ly->ln2, lnw) != 0) goto done;
        for (int t = 0; t < N; t++)
            rmsnorm_w(h + (size_t)t * C, x + (size_t)t * C, lnw, C, eps);
        if (mv(p, ly->fg, h, C, fg, FF, N) != 0 ||
            mv(p, ly->fu, h, C, fu, FF, N) != 0) goto done;
        for (int i = 0; i < N * FF; i++) act[i] = siluf1(fg[i]) * fu[i];
        if (mv(p, ly->fd, act, FF, ffd, C, N) != 0) goto done;
        if (loadf(p, ly->post_f, lnw) != 0) goto done;
        for (int t = 0; t < N; t++) {
            rmsnorm_w(fbuf, ffd + (size_t)t * C, lnw, C, eps);
            for (int i = 0; i < C; i++) x[(size_t)t * C + i] += fbuf[i];
        }
    }

    if (loadf(p, g->out_norm, lnw) != 0) goto done;
    for (int t = 0; t < N; t++)
        rmsnorm_w(x + (size_t)t * C, x + (size_t)t * C, lnw, C, eps);
    if (mv(p, g->out_w, x, C, out, 2 * L3G_BINS, N) != 0) goto done;
    if (loadf(p, g->out_b, lnw) != 0) goto done;
    /* out_b has 1282 floats; lnw was allocated FF=2304, enough */
    for (int t = 0; t < N; t++) {
        for (int i = 0; i < 2 * L3G_BINS; i++)
            out[(size_t)t * (2 * L3G_BINS) + i] += lnw[i];
        if (istft_frame(g, out + (size_t)t * (2 * L3G_BINS),
                        out + (size_t)t * (2 * L3G_BINS) + L3G_BINS, err, errcap) != 0)
            goto done;
    }
    g->codec_pos += N;
    rc = 0;
done:
    free(x); free(h); free(q); free(k); free(v); free(gate); free(bcx);
    free(mix); free(cc); free(att); free(fg); free(fu); free(act);
    free(ffd); free(out); free(dww); free(lnw); free(qn); free(kn); free(fbuf);
    (void)qs;
    return rc;
}

/* ---- opening and public API ---------------------------------------------- */

static int get_idx(mh_mmproj *p, const char *name, char *err, size_t errcap)
{
    const int i = mmproj_find_tensor(p, name);
    if (i < 0) snprintf(err, errcap, "mmproj is missing %s", name);
    return i;
}

int lfm3_gen_open(mh_mmproj *p, int hidden, mh_lfm3_gen **out,
                  char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    *out = NULL;
    if (!p || !p->open || !mmproj_has_lfm3_gen(p)) {
        snprintf(err, errcap, "the projector has no lfm3a_gen speech decoder");
        return -1;
    }
    if (p->g.gen_audio_type[0] && strcmp(p->g.gen_audio_type, "lfm3a_gen") != 0) {
        snprintf(err, errcap, "the projector speech decoder is %s, not lfm3a_gen",
                 p->g.gen_audio_type);
        return -1;
    }
    if (hidden != 2048) {
        snprintf(err, errcap, "lfm3a_gen needs 2048-wide LM hidden rows, got %d", hidden);
        return -1;
    }
    mh_lfm3_gen *g = calloc(1, sizeof *g);
    if (!g) { snprintf(err, errcap, "out of memory for the speech decoder"); return -1; }
    g->p = p;
    g->hidden = hidden;
    g->temp = p->g.gen_temp > 0.0f ? p->g.gen_temp : 0.4f;
    g->penalty = p->g.gen_penalty_repeat > 0.0f ? p->g.gen_penalty_repeat : 1.2f;
    g->topk = p->g.gen_top_k > 0 ? p->g.gen_top_k : 0;
    g->rep_window = p->g.gen_penalty_last_n > 0 ? p->g.gen_penalty_last_n : 64;
    if (g->rep_window > 64) g->rep_window = 64;
    g->rng = 0x9e3779b97f4a7c15ULL;
    istft_reset(g);

    char name[128];
    g->proj_in_w = get_idx(p, "a.gen.code.proj_in.weight", err, errcap);
    g->proj_in_b = get_idx(p, "a.gen.code.proj_in.bias", err, errcap);
    g->mask_embd = get_idx(p, "a.gen.code.mask_embd", err, errcap);
    g->embd_w = get_idx(p, "a.gen.code.embd.weight", err, errcap);
    g->head_norm = get_idx(p, "a.gen.code.head_norm.weight", err, errcap);
    g->output_norm = get_idx(p, "a.gen.code.output_norm.weight", err, errcap);
    g->out_embd = get_idx(p, "a.gen.code.out_embd.weight", err, errcap);
    if (g->proj_in_w < 0 || g->proj_in_b < 0 || g->mask_embd < 0 || g->embd_w < 0 ||
        g->head_norm < 0 || g->output_norm < 0 || g->out_embd < 0) goto bad;
    for (int l = 0; l < L3G_DEPTH_L; l++) {
        l3g_layer *ly = &g->dl[l];
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_q.weight", l); ly->q = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_k.weight", l); ly->k = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_v.weight", l); ly->v = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_out.weight", l); ly->o = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_gate.weight", l); ly->gate = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_q_norm.weight", l); ly->qn = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.attn_k_norm.weight", l); ly->kn = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.ln1.weight", l); ly->ln1 = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.ln2.weight", l); ly->ln2 = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.ffn_gate.weight", l); ly->fg = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.ffn_up.weight", l); ly->fu = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.code.blk.%d.ffn_down.weight", l); ly->fd = get_idx(p, name, err, errcap);
        if (ly->q < 0 || ly->k < 0 || ly->v < 0 || ly->o < 0 || ly->gate < 0 ||
            ly->qn < 0 || ly->kn < 0 || ly->ln1 < 0 || ly->ln2 < 0 ||
            ly->fg < 0 || ly->fu < 0 || ly->fd < 0) goto bad;
    }
    g->quant_cb = get_idx(p, "a.gen.wav.quant.first.codebook.weight", err, errcap);
    g->quant_w = get_idx(p, "a.gen.wav.quant.first.out_proj.weight", err, errcap);
    g->quant_b = get_idx(p, "a.gen.wav.quant.first.out_proj.bias", err, errcap);
    g->in_w = get_idx(p, "a.gen.wav.tfm.in_proj.weight", err, errcap);
    g->in_b = get_idx(p, "a.gen.wav.tfm.in_proj.bias", err, errcap);
    g->out_norm = get_idx(p, "a.gen.wav.tfm.output_norm.weight", err, errcap);
    g->out_w = get_idx(p, "a.gen.wav.tfm.out_proj.weight", err, errcap);
    g->out_b = get_idx(p, "a.gen.wav.tfm.out_proj.bias", err, errcap);
    if (g->quant_cb < 0 || g->quant_w < 0 || g->quant_b < 0 || g->in_w < 0 ||
        g->in_b < 0 || g->out_norm < 0 || g->out_w < 0 || g->out_b < 0) goto bad;
    for (int l = 0; l < L3G_CODEC_L; l++) {
        l3g_layer *ly = &g->cl[l];
        memset(ly, 0, sizeof *ly);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ln1.weight", l); ly->ln1 = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ln2.weight", l); ly->ln2 = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_post_norm.weight", l); ly->post_a = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ffn_post_norm.weight", l); ly->post_f = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ffn_gate.weight", l); ly->fg = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ffn_up.weight", l); ly->fu = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.ffn_down.weight", l); ly->fd = get_idx(p, name, err, errcap);
        snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.conv_dw.weight", l);
        ly->conv = mmproj_find_tensor(p, name) >= 0;
        if (ly->conv) {
            ly->dw = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.conv_pw1.weight", l); ly->pw1 = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.conv_pw2.weight", l); ly->pw2 = get_idx(p, name, err, errcap);
        } else {
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_q.weight", l); ly->q = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_k.weight", l); ly->k = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_v.weight", l); ly->v = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_out.weight", l); ly->o = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_gate.weight", l); ly->gate = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_q_norm.weight", l); ly->qn = get_idx(p, name, err, errcap);
            snprintf(name, sizeof name, "a.gen.wav.tfm.blk.%d.attn_k_norm.weight", l); ly->kn = get_idx(p, name, err, errcap);
            if (ly->q < 0 || ly->k < 0 || ly->v < 0 || ly->o < 0 || ly->gate < 0 ||
                ly->qn < 0 || ly->kn < 0) goto bad;
        }
        if (ly->ln1 < 0 || ly->ln2 < 0 || ly->post_a < 0 || ly->post_f < 0 ||
            ly->fg < 0 || ly->fu < 0 || ly->fd < 0 ||
            (ly->conv && (ly->dw < 0 || ly->pw1 < 0 || ly->pw2 < 0))) goto bad;
    }
    /* shape checks for the critical tensors */
    if (p->g.tensors[g->proj_in_w].ne[0] != (uint64_t)hidden ||
        p->g.tensors[g->out_embd].ne[0] != (uint64_t)hidden ||
        p->g.tensors[g->embd_w].ne[0] != L3G_DEPTH_W ||
        p->g.tensors[g->embd_w].ne[1] != L3G_VOCAB ||
        p->g.tensors[g->in_w].ne[0] != L3G_QUANT_DIM ||
        p->g.tensors[g->out_w].ne[1] != 2 * L3G_BINS) {
        snprintf(err, errcap, "lfm3a_gen tensor shapes do not match LFM3-Omni-2B");
        goto bad;
    }

    g->fft_re = malloc(sizeof(double) * L3G_NFFT);
    g->fft_im = malloc(sizeof(double) * L3G_NFFT);
    g->fft_sre = malloc(sizeof(double) * 2 * L3G_NFFT);
    g->fft_sim = malloc(sizeof(double) * 2 * L3G_NFFT);
    if (!g->fft_re || !g->fft_im || !g->fft_sre || !g->fft_sim) {
        snprintf(err, errcap, "out of memory for the speech ISTFT");
        goto bad;
    }
    for (int i = 0; i < L3G_NFFT; i++) {
        const double a = 2.0 * M_PI * (double)i / (double)L3G_NFFT;
        g->cos_tab[i] = cos(a);
        g->sin_tab[i] = sin(a);
        g->window[i] = (float)(0.5 * (1.0 - cos(a)));
    }
    *out = g;
    return 0;
bad:
    lfm3_gen_free(g);
    if (err && err[0] == 0) snprintf(err, errcap, "cannot load the lfm3a_gen speech decoder");
    return -1;
}

void lfm3_gen_free(mh_lfm3_gen *g)
{
    if (!g) return;
    free(g->fft_re); free(g->fft_im); free(g->fft_sre); free(g->fft_sim);
    free(g->pcm);
    free(g);
}

void lfm3_gen_set_sampling(mh_lfm3_gen *g, float temp, uint32_t seed)
{
    if (!g) return;
    if (temp >= 0.0f) g->temp = temp;
    if (seed) g->rng = ((uint64_t)seed << 32) ^ (uint64_t)seed ^ 0x9e3779b97f4a7c15ULL;
}

void lfm3_gen_reset(mh_lfm3_gen *g)
{
    if (!g) return;
    g->hist_n = 0;
    g->codec_pos = 0;
    memset(g->conv_state, 0, sizeof g->conv_state);
    memset(g->attn_k, 0, sizeof g->attn_k);
    memset(g->attn_v, 0, sizeof g->attn_v);
    memset(g->attn_n, 0, sizeof g->attn_n);
    g->n_pcm = 0;
    istft_reset(g);
}

int lfm3_gen_sample(mh_lfm3_gen *g, const float *hidden, int codes[L3G_CB],
                    int *eos, char *err, size_t errcap)
{
    if (!g || !hidden || !codes) return -1;
    if (err && errcap) err[0] = 0;
    *eos = 0;
    float *proj = malloc(sizeof(float) * (size_t)L3G_DEPTH_W * L3G_CB);
    float *bias = malloc(sizeof(float) * (size_t)L3G_DEPTH_W * L3G_CB);
    int order[L3G_CB];
    float logits[4 * L3G_VOCAB];
    int rc = -1;
    if (!proj || !bias) {
        snprintf(err, errcap, "out of memory for the speech depthformer");
        goto done;
    }
    if (mv(g->p, g->proj_in_w, hidden, g->hidden, proj, L3G_DEPTH_W * L3G_CB, 1) != 0 ||
        loadf(g->p, g->proj_in_b, bias) != 0) {
        snprintf(err, errcap, "cannot run the speech depthformer input projection");
        goto done;
    }
    for (int i = 0; i < L3G_DEPTH_W * L3G_CB; i++) proj[i] += bias[i];
    for (int i = 0; i < L3G_CB; i++) order[i] = i;
    for (int i = L3G_CB - 1; i > 0; i--) {
        const int j = rng_below(g, i + 1);
        const int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    for (int i = 0; i < L3G_CB; i++) codes[i] = -1;
    const int schedule[3] = { 4, 4, 4 };
    int k = 0;
    for (int pass = 0; pass < 3; pass++) {
        if (depth_pass(g, proj, codes, order + k, schedule[pass], logits) != 0) {
            snprintf(err, errcap, "cannot run the speech depthformer");
            goto done;
        }
        for (int j = 0; j < schedule[pass]; j++) {
            const int cb = order[k + j];
            float *l = logits + (size_t)j * L3G_VOCAB;
            apply_rep_penalty(g, cb, l);
            codes[cb] = draw_code(g, l);
        }
        k += schedule[pass];
    }
    for (int i = 0; i < L3G_CB; i++) {
        if (codes[i] == L3G_EOS) {
            for (int j = 0; j < L3G_CB; j++) codes[j] = L3G_EOS;
            *eos = 1;
            rc = 0;
            goto done;
        }
    }
    if (g->rep_window > 0) {
        if (g->hist_n < g->rep_window) {
            memcpy(g->hist[g->hist_n], codes, sizeof(int) * L3G_CB);
            g->hist_n++;
        } else {
            memmove(g->hist[0], g->hist[1],
                    sizeof(int) * (size_t)(g->rep_window - 1) * L3G_CB);
            memcpy(g->hist[g->rep_window - 1], codes, sizeof(int) * L3G_CB);
        }
    }
    rc = 0;
done:
    free(proj); free(bias);
    return rc;
}

int lfm3_gen_feedback(mh_lfm3_gen *g, const int codes[L3G_CB], float *row,
                      char *err, size_t errcap)
{
    if (!g || !codes || !row) return -1;
    memset(row, 0, sizeof(float) * (size_t)g->hidden);
    float *tmp = malloc(sizeof(float) * (size_t)g->hidden);
    if (!tmp) {
        snprintf(err, errcap, "out of memory for the speech feedback row");
        return -1;
    }
    for (int cb = 0; cb < L3G_CB; cb++) {
        if (codes[cb] < 0 || codes[cb] >= L3G_VOCAB ||
            load_row(g->p, g->out_embd, cb * L3G_VOCAB + codes[cb], tmp) != 0) {
            snprintf(err, errcap, "cannot read the speech feedback embedding");
            free(tmp);
            return -1;
        }
        for (int i = 0; i < g->hidden; i++) row[i] += tmp[i];
    }
    free(tmp);
    return 0;
}

int lfm3_gen_decode(mh_lfm3_gen *g, const int codes[L3G_CB], char *err, size_t errcap)
{
    if (!g || !codes) return -1;
    return decode_frame(g, codes, err, errcap);
}

int lfm3_gen_flush(mh_lfm3_gen *g, char *err, size_t errcap)
{
    if (!g) return -1;
    if (g->codec_pos <= 0) return 0;
    const     int before = g->n_pcm;
    int remaining = L3G_NFFT - L3G_HOP;
    while (remaining > 0) {
        const int chunk = remaining < L3G_HOP ? remaining : L3G_HOP;
        if (istft_emit(g, chunk, 0, err, errcap) != 0) return -1;
        remaining -= chunk;
    }
    int added = g->n_pcm - before;
    const int trim = (L3G_NFFT - L3G_HOP) / 2;
    if (added < trim) g->n_pcm = before;
    else g->n_pcm -= trim;
    istft_reset(g);
    g->codec_pos = 0;
    memset(g->conv_state, 0, sizeof g->conv_state);
    memset(g->attn_k, 0, sizeof g->attn_k);
    memset(g->attn_v, 0, sizeof g->attn_v);
    memset(g->attn_n, 0, sizeof g->attn_n);
    return 0;
}

const float *lfm3_gen_pcm(const mh_lfm3_gen *g, int *n)
{
    if (n) *n = g ? g->n_pcm : 0;
    return g ? g->pcm : NULL;
}

int lfm3_gen_rate(const mh_lfm3_gen *g) { (void)g; return L3G_RATE; }
