/* audio.c - WAV loader, resampler and log-mel frontends. */
#include "audio/audio.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/core.h"

#define AUDIO_MIN_RATE 4000
#define AUDIO_MAX_RATE 192000
#define AUDIO_MAX_SECONDS 3600

static uint16_t le16(const unsigned char *p)
{
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t le32(const unsigned char *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

void mh_pcm_free(mh_pcm *a)
{
    if (!a) return;
    free(a->samples);
    memset(a, 0, sizeof *a);
}

void mh_mel_free(mh_mel *m)
{
    if (!m) return;
    free(m->data);
    memset(m, 0, sizeof *m);
}

void mh_mel_set_free(mh_mel_set *s)
{
    if (!s) return;
    for (int i = 0; i < s->n_chunks; i++) mh_mel_free(&s->chunks[i]);
    free(s->chunks);
    memset(s, 0, sizeof *s);
}

/* windowed sinc resample of one channel; ratio = out_rate / in_rate */
static int resample_channel(const float *in, size_t n_in, int in_rate,
                            float **out, size_t *n_out, char *err, size_t errcap)
{
    const double ratio = 16000.0 / (double)in_rate;
    const size_t cap = (size_t)ceil((double)n_in * ratio) + 8;
    float *dst = malloc(sizeof(float) * cap);
    if (!dst) {
        snprintf(err, errcap, "out of memory for the resampler");
        return -1;
    }
    const double cutoff = ratio < 1.0 ? ratio : 1.0;
    const int half = 12;   /* taps on each side */
    size_t m = 0;
    const double last = (double)n_in - 1.0;
    for (size_t j = 0; j < cap; j++) {
        const double t = (double)j / ratio;
        if (t > last + 1e-9) break;
        const long c0 = (long)floor(t);
        double acc = 0.0, wsum = 0.0;
        for (int k = c0 - half; k <= c0 + half; k++) {
            if (k < 0 || k >= (long)n_in) continue;
            const double d = t - (double)k;
            const double x = d * cutoff;
            double w;
            if (fabs(x) < 1e-12) {
                w = 1.0;
            } else {
                w = sin(M_PI * x) / (M_PI * x);
            }
            /* Blackman window over the tap span */
            const double u = ((double)(k - (c0 - half)) + 0.5) / (double)(2 * half + 1);
            const double win = 0.42 - 0.5 * cos(2.0 * M_PI * u) + 0.08 * cos(4.0 * M_PI * u);
            w *= win;
            acc += (double)in[k] * w;
            wsum += w;
        }
        if (fabs(wsum) > 1e-12) acc /= wsum;
        if (acc > 1.0) acc = 1.0;
        if (acc < -1.0) acc = -1.0;
        dst[m++] = (float)acc;
    }
    *out = dst;
    *n_out = m;
    return 0;
}

int mh_wav_load(const char *path, mh_pcm *out, char *err, size_t errcap)
{
    if (!path || !*path || !out) return -1;
    memset(out, 0, sizeof *out);
    size_t len = 0;
    char *buf = mh_read_file(path, &len);
    if (!buf) {
        snprintf(err, errcap, "%s: cannot read the audio file", path);
        return -1;
    }
    const unsigned char *d = (const unsigned char *)buf;
    if (len < 12 || memcmp(d, "RIFF", 4) != 0 || memcmp(d + 8, "WAVE", 4) != 0) {
        snprintf(err, errcap, "%s: not a RIFF WAVE file", path);
        free(buf);
        return -1;
    }
    int fmt = 0, channels = 0, rate = 0, bits = 0;
    const unsigned char *data = NULL;
    size_t data_len = 0;
    size_t pos = 12;
    while (pos + 8 <= len) {
        const unsigned char *ck = d + pos;
        uint32_t sz = le32(ck + 4);
        const size_t body = pos + 8;
        if (body > len || (size_t)sz > len - body) break;
        if (memcmp(ck, "fmt ", 4) == 0 && sz >= 16) {
            fmt = (int)le16(d + body);
            channels = (int)le16(d + body + 2);
            rate = (int)le32(d + body + 4);
            bits = (int)le16(d + body + 14);
            if (fmt == 0xFFFE && sz >= 26) fmt = (int)le16(d + body + 24);
        } else if (memcmp(ck, "data", 4) == 0) {
            data = d + body;
            data_len = sz;
        }
        pos = body + sz + (sz & 1u);
    }
    if (!data || channels <= 0 || rate < AUDIO_MIN_RATE || rate > AUDIO_MAX_RATE) {
        snprintf(err, errcap, "%s: WAV is missing a valid fmt or data chunk", path);
        free(buf);
        return -1;
    }
    const int ok_pcm = fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
    const int ok_flt = fmt == 3 && (bits == 32 || bits == 64);
    if (!ok_pcm && !ok_flt) {
        snprintf(err, errcap, "%s: WAV format %d with %d bits is not supported",
                 path, fmt, bits);
        free(buf);
        return -1;
    }
    const size_t bps = (size_t)(bits / 8);
    const size_t frame_bytes = bps * (size_t)channels;
    if (frame_bytes == 0) {
        free(buf);
        return -1;
    }
    const size_t n_in = data_len / frame_bytes;
    if ((double)n_in / (double)rate > (double)AUDIO_MAX_SECONDS) {
        snprintf(err, errcap, "%s: audio is longer than %d s", path, AUDIO_MAX_SECONDS);
        free(buf);
        return -1;
    }
    float *mono = malloc(sizeof(float) * (n_in ? n_in : 1));
    if (!mono) {
        snprintf(err, errcap, "out of memory for the audio samples");
        free(buf);
        return -1;
    }
    for (size_t i = 0; i < n_in; i++) {
        double acc = 0.0;
        for (int c = 0; c < channels; c++) {
            const unsigned char *p = data + i * frame_bytes + (size_t)c * bps;
            double v = 0.0;
            if (fmt == 3 && bits == 32) {
                uint32_t u = le32(p);
                float f;
                memcpy(&f, &u, sizeof f);
                v = f;
            } else if (fmt == 3 && bits == 64) {
                uint64_t u = (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
                double f;
                memcpy(&f, &u, sizeof f);
                v = f;
            } else if (bits == 8) {
                v = ((double)p[0] - 128.0) / 128.0;
            } else if (bits == 16) {
                int16_t s = (int16_t)le16(p);
                v = (double)s / 32768.0;
            } else if (bits == 24) {
                int32_t s = (int32_t)p[0] | ((int32_t)p[1] << 8) | ((int32_t)p[2] << 16);
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = (double)s / 8388608.0;
            } else {
                int32_t s = (int32_t)le32(p);
                v = (double)s / 2147483648.0;
            }
            if (!isfinite(v)) v = 0.0;
            acc += v;
        }
        mono[i] = (float)(acc / (double)channels);
    }
    free(buf);

    float *out_s = NULL;
    size_t n_out = 0;
    if (rate == 16000) {
        out_s = mono;
        n_out = n_in;
        mono = NULL;
    } else {
        if (resample_channel(mono, n_in, rate, &out_s, &n_out, err, errcap) != 0) {
            free(mono);
            return -1;
        }
    }
    free(mono);
    if (n_out == 0) {
        free(out_s);
        snprintf(err, errcap, "%s: audio holds no samples", path);
        return -1;
    }
    out->samples = out_s;
    out->n = (int)n_out;
    out->seconds = (double)n_out / 16000.0;
    return 0;
}

/* ---- mel frontends ---------------------------------------------------- */

typedef struct {
    int     n_mel;
    int     n_fft;
    double *win;       /* length n_fft */
    float  *filt;      /* [n_mel][n_fft/2+1] */
    double *cos_t;     /* length n_fft */
    double *sin_t;
} mel_cfg;

static void mel_cfg_free(mel_cfg *c)
{
    free(c->win);
    free(c->filt);
    free(c->cos_t);
    free(c->sin_t);
    memset(c, 0, sizeof *c);
}

static double hz_to_mel(double f, int htk)
{
    if (htk) return 2595.0 * log10(1.0 + f / 700.0);
    const double slope = 3.0 / 200.0;
    const double min_hz = 1000.0;
    const double min_mel = min_hz * slope;
    const double step = log(6.4) / 27.0;
    if (f < min_hz) return f * slope;
    return min_mel + log(f / min_hz) / step;
}

static double mel_to_hz(double m, int htk)
{
    if (htk) return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
    const double slope = 3.0 / 200.0;
    const double min_hz = 1000.0;
    const double min_mel = min_hz * slope;
    const double step = log(6.4) / 27.0;
    if (m < min_mel) return m / slope;
    return min_hz * exp((m - min_mel) * step);
}

static int mel_cfg_init(mel_cfg *c, int n_mel, int n_fft, int htk, int slaney,
                        char *err, size_t errcap)
{
    memset(c, 0, sizeof *c);
    c->n_mel = n_mel;
    c->n_fft = n_fft;
    const int bins = n_fft / 2 + 1;
    c->win = malloc(sizeof(double) * (size_t)n_fft);
    c->cos_t = malloc(sizeof(double) * (size_t)n_fft);
    c->sin_t = malloc(sizeof(double) * (size_t)n_fft);
    c->filt = malloc(sizeof(float) * (size_t)n_mel * (size_t)bins);
    if (!c->win || !c->cos_t || !c->sin_t || !c->filt) {
        mel_cfg_free(c);
        snprintf(err, errcap, "out of memory for the mel frontend");
        return -1;
    }
    for (int i = 0; i < n_fft; i++) {
        const double a = 2.0 * M_PI * (double)i / (double)n_fft;
        c->cos_t[i] = cos(a);
        c->sin_t[i] = sin(a);
    }
    for (int i = 0; i < n_fft; i++) c->win[i] = 0.0;
    double *pts = malloc(sizeof(double) * (size_t)(n_mel + 2) * 2);
    if (!pts) {
        mel_cfg_free(c);
        snprintf(err, errcap, "out of memory for the mel frontend");
        return -1;
    }
    double *mpts = pts;
    double *hpts = pts + n_mel + 2;
    const double mlo = hz_to_mel(0.0, htk);
    const double mhi = hz_to_mel(8000.0, htk);
    for (int i = 0; i < n_mel + 2; i++) {
        mpts[i] = mlo + (mhi - mlo) * ((double)i / (double)(n_mel + 1));
        hpts[i] = mel_to_hz(mpts[i], htk);
    }
    const double bin_hz = 16000.0 / (double)n_fft;
    for (int m = 0; m < n_mel; m++) {
        const double fl = hpts[m], fc = hpts[m + 1], fr = hpts[m + 2];
        const double dl = fc - fl > 1e-30 ? fc - fl : 1e-30;
        const double dr = fr - fc > 1e-30 ? fr - fc : 1e-30;
        const double enorm = slaney && (fr - fl) > 1e-30 ? 2.0 / (fr - fl) : 1.0;
        for (int k = 0; k < bins; k++) {
            const double f = (double)k * bin_hz;
            double w = 0.0;
            if (f >= fl && f <= fc) w = (f - fl) / dl;
            else if (f > fc && f <= fr) w = (fr - f) / dr;
            c->filt[(size_t)m * (size_t)bins + (size_t)k] = (float)(w * enorm);
        }
    }
    free(pts);
    return 0;
}

/* Compute log-mel of padded samples into out [n_mel][n_frames]. */
static int mel_compute_frames(const mel_cfg *c, const float *samples, int n_samples,
                              int hop, int window_len, int n_frames,
                              int use_magnitude, double floor_v, int natural_log,
                              float *out, char *err, size_t errcap)
{
    const int n_fft = c->n_fft;
    const int bins = n_fft / 2 + 1;
    double *re = malloc(sizeof(double) * (size_t)bins);
    double *im = malloc(sizeof(double) * (size_t)bins);
    double *winx = malloc(sizeof(double) * (size_t)n_fft);
    if (!re || !im || !winx) {
        free(re);
        free(im);
        free(winx);
        snprintf(err, errcap, "out of memory for the mel frontend");
        return -1;
    }
    for (int f = 0; f < n_frames; f++) {
        const int base = f * hop;
        if (base + window_len > n_samples) {
            free(re);
            free(im);
            free(winx);
            snprintf(err, errcap, "mel frame is outside the padded samples");
            return -1;
        }
        for (int i = 0; i < n_fft; i++) {
            winx[i] = (i < window_len) ? (double)samples[base + i] * c->win[i] : 0.0;
        }
        /* symmetry of the real input halves the work */
        for (int k = 0; k < bins; k++) {
            double sr = 0.0, si = 0.0;
            for (int n = 0; n < n_fft; n++) {
                const int q = (n * k) % n_fft;
                sr += winx[n] * c->cos_t[q];
                si -= winx[n] * c->sin_t[q];
            }
            re[k] = sr;
            im[k] = si;
        }
        for (int m = 0; m < c->n_mel; m++) {
            double acc = 0.0;
            const float *row = c->filt + (size_t)m * (size_t)bins;
            for (int k = 0; k < bins; k++) {
                double p = re[k] * re[k] + im[k] * im[k];
                if (use_magnitude) p = sqrt(p);
                acc += p * (double)row[k];
            }
            if (acc < floor_v) acc = floor_v;
            double v = log(acc);
            if (!natural_log) v /= log(10.0);
            out[(size_t)m * (size_t)n_frames + (size_t)f] = (float)v;
        }
    }
    free(re);
    free(im);
    free(winx);
    return 0;
}

int mh_mel_tokens_gemma4a(int n_frames)
{
    if (n_frames <= 0) return 0;
    int n = (n_frames - 1) / 2 + 1;
    n = (n - 1) / 2 + 1;
    return n;
}

int mh_mel_tokens_lfm3a(int n_frames)
{
    if (n_frames <= 0) return 0;
    int n = (n_frames - 1) / 2 + 1;
    n = (n - 1) / 2 + 1;
    n = (n - 1) / 2 + 1;
    return n;
}

int mh_mel_gemma4a(const mh_pcm *pcm, int n_mel, mh_mel_set *out,
                   char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!pcm || !pcm->samples || pcm->n <= 0 || n_mel <= 0) {
        snprintf(err, errcap, "no audio samples for the mel frontend");
        return -1;
    }
    mel_cfg c;
    if (mel_cfg_init(&c, n_mel, 512, 1, 0, err, errcap) != 0) return -1;
    /* periodic Hann of 320 samples, zero padded to 512, centered */
    const int win_len = 320;
    for (int i = 0; i < win_len; i++)
        c.win[96 + i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)win_len);

    const int chunk_max = 30 * 16000;
    const int pad_left = win_len / 2;
    const int hop = 160;
    int n_chunks = (pcm->n + chunk_max - 1) / chunk_max;
    mh_mel *chunks = calloc((size_t)n_chunks, sizeof(mh_mel));
    if (!chunks) {
        mel_cfg_free(&c);
        snprintf(err, errcap, "out of memory for the mel chunks");
        return -1;
    }
    for (int ci = 0; ci < n_chunks; ci++) {
        int off = ci * chunk_max;
        int clen = pcm->n - off;
        if (clen > chunk_max) clen = chunk_max;
        /* a very short tail is extended with silence so one frame exists */
        int use_len = clen < 161 ? 161 : clen;
        int n_with_left = use_len + pad_left;
        int pt_frames = (n_with_left - (win_len + 1)) / hop + 1;
        if (pt_frames < 1) pt_frames = 1;
        int need = (pt_frames - 1) * hop + 512;
        int total_pad = need - use_len;
        if (total_pad < pad_left) total_pad = pad_left;
        int plen = total_pad + use_len;
        float *pad = calloc((size_t)plen, sizeof(float));
        if (!pad) {
            mh_mel_set_free(&(mh_mel_set){ .chunks = chunks, .n_chunks = ci });
            mel_cfg_free(&c);
            snprintf(err, errcap, "out of memory for the padded audio");
            return -1;
        }
        memcpy(pad + pad_left, pcm->samples + off, sizeof(float) * (size_t)clen);
        int n_frames = (plen - 512) / hop + 1;
        if (n_frames > pt_frames) n_frames = pt_frames;
        if (n_frames < 1) n_frames = 1;
        chunks[ci].n_mel = n_mel;
        chunks[ci].n_frames = n_frames;
        chunks[ci].data = malloc(sizeof(float) * (size_t)n_mel * (size_t)n_frames);
        if (!chunks[ci].data ||
            mel_compute_frames(&c, pad, plen, hop, 512, n_frames, 1, 0.001, 1,
                               chunks[ci].data, err, errcap) != 0) {
            free(pad);
            mh_mel_set_free(&(mh_mel_set){ .chunks = chunks, .n_chunks = ci + 1 });
            mel_cfg_free(&c);
            if (!err[0]) snprintf(err, errcap, "cannot compute the mel frames");
            return -1;
        }
        free(pad);
    }
    mel_cfg_free(&c);
    out->chunks = chunks;
    out->n_chunks = n_chunks;
    return 0;
}

int mh_mel_lfm3a(const mh_pcm *pcm, int n_mel, mh_mel *out,
                 char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!pcm || !pcm->samples || pcm->n <= 0 || n_mel <= 0) {
        snprintf(err, errcap, "no audio samples for the mel frontend");
        return -1;
    }
    mel_cfg c;
    if (mel_cfg_init(&c, n_mel, 400, 0, 1, err, errcap) != 0) return -1;
    const int win_len = 400, hop = 160;
    for (int i = 0; i < win_len; i++)
        c.win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)win_len);
    size_t n = (size_t)pcm->n;
    size_t n_padded = win_len;
    if (n > (size_t)win_len)
        n_padded = n + (size_t)((hop - ((int)(n - win_len)) % hop) % hop);
    int n_frames = ((int)n_padded - win_len) / hop + 1;
    if (n_frames < 1) n_frames = 1;
    float *pad = calloc(n_padded, sizeof(float));
    float *mel = malloc(sizeof(float) * (size_t)n_mel * (size_t)n_frames);
    if (!pad || !mel) {
        free(pad);
        free(mel);
        mel_cfg_free(&c);
        snprintf(err, errcap, "out of memory for the mel frames");
        return -1;
    }
    memcpy(pad, pcm->samples, sizeof(float) * n);
    if (mel_compute_frames(&c, pad, (int)n_padded, hop, win_len, n_frames, 0,
                           1e-12, 0, mel, err, errcap) != 0) {
        free(pad);
        free(mel);
        mel_cfg_free(&c);
        return -1;
    }
    free(pad);
    mel_cfg_free(&c);
    for (int i = 0; i < n_mel * n_frames; i++) mel[i] = (mel[i] + 4.0f) / 4.0f;
    out->n_mel = n_mel;
    out->n_frames = n_frames;
    out->data = mel;
    return 0;
}
