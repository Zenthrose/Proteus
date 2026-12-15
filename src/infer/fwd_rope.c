/* fwd_rope.c - the rope a vision-language model turns: three position streams.
 *
 * A plain model turns every pair of a head with one position. A multimodal
 * model gives each pair a stream: time, height or width. Text has the same
 * value in all three, so this gives the same result as the backend rope; only
 * the image rows differ.
 *
 * Two layouts exist. qwen3vl interleaves the streams (pair 0 time, 1 height,
 * 2 width, and the rest of the head time), and an older layout gives each
 * stream a block of pairs. The frequency of a pair is its own index in both,
 * so the frequency is never reset at a section edge.
 */
#include "infer/forward.h"

#include <math.h>

#include "core/core.h"

static int pair_stream(int j, const int sect[4], int interleaved)
{
    if (interleaved) {
        const int h_end = 3 * sect[1], w_end = 3 * sect[2];
        if (j < h_end && j % 3 == 1) return 1;
        if (j < w_end && j % 3 == 2) return 2;
        return 0;
    }
    if (j < sect[0]) return 0;
    if (j < sect[0] + sect[1]) return 1;
    if (j < sect[0] + sect[1] + sect[2]) return 2;
    return 3;
}

/* The latent attention of deepseek2 turns adjacent pairs instead: (2j, 2j+1)
 * takes frequency j. The model's own code reaches this by de-interleaving the
 * rope part, turning half-split pairs, and leaving both q and k permuted: a
 * permutation on both sides leaves the dot product unchanged, so the result
 * is plain adjacent-pair rope. */
void mh_rope_pairs(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                   double pos, double theta)
{
    const int half = head_dim / 2, nt = n_head + n_head_kv;
    /* one cos/sin per pair, used by every head: the angle does not depend on
     * the head, and the arithmetic per value is unchanged */
    for (int j = 0; j < half; j++) {
        const double freq = pow(theta, -2.0 * (double)j / (double)head_dim);
        const double ang = pos * freq;
        const float c = (float)cos(ang), sn = (float)sin(ang);
        for (int h = 0; h < nt; h++) {
            float *v = (h < n_head) ? q + (size_t)h * (size_t)head_dim
                                    : k + (size_t)(h - n_head) * (size_t)head_dim;
            const float x0 = v[2 * j], x1 = v[2 * j + 1];
            v[2 * j] = x0 * c - x1 * sn;
            v[2 * j + 1] = x0 * sn + x1 * c;
        }
    }
}

void mh_rope_multi(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                   const int pos[3], const int sect[4], int interleaved,
                   double scale, double theta)
{
    const int half = head_dim / 2, nt = n_head + n_head_kv;
    for (int j = 0; j < half; j++) {
        const int s = pair_stream(j, sect, interleaved);
        const double freq = pow(theta, -2.0 * (double)j / (double)head_dim);
        const double ang = (double)pos[s] / scale * freq;
        const float c = (float)cos(ang), sn = (float)sin(ang);
        for (int h = 0; h < nt; h++) {
            float *v = (h < n_head) ? q + (size_t)h * (size_t)head_dim
                                    : k + (size_t)(h - n_head) * (size_t)head_dim;
            const float x0 = v[j], x1 = v[j + half];
            v[j] = x0 * c - x1 * sn;
            v[j + half] = x0 * sn + x1 * c;
        }
    }
}

void mh_rope_cfg_from_model(const mh_model *m, mh_rope_cfg *cfg)
{
    memset(cfg, 0, sizeof *cfg);
    if (!m) return;
    cfg->type = m->rope_type;
    cfg->factor = m->rope_factor > 0.0f ? m->rope_factor : 1.0;
    cfg->orig_ctx = m->rope_orig_ctx > 0.0f ? m->rope_orig_ctx : 4096.0;
    cfg->beta_fast = m->rope_beta_fast > 0.0f ? m->rope_beta_fast : 32.0;
    cfg->beta_slow = m->rope_beta_slow > 0.0f ? m->rope_beta_slow : 1.0;
    cfg->mscale = m->rope_mscale;
    cfg->attn_factor = m->rope_attn_factor > 0.0f ? m->rope_attn_factor : 1.0;
    cfg->low_freq = m->rope_low_freq > 0.0f ? m->rope_low_freq : 1.0;
    cfg->high_freq = m->rope_high_freq > 0.0f ? m->rope_high_freq : 4.0;
}

/* frequency of pair j before scaling. */
static double base_freq(double theta, int j, int head_dim)
{
    return pow(theta, -2.0 * (double)j / (double)head_dim);
}

/* llama3 frequency adjustment: high frequencies stay, low frequencies divide
 * by factor, and the band between blends linearly by wavelength. */
static double freq_llama3(double f, int j, int head_dim, double theta,
                          const mh_rope_cfg *cfg)
{
    const double old = cfg->orig_ctx > 0.0 ? cfg->orig_ctx : 4096.0;
    const double lo = cfg->low_freq > 0.0 ? cfg->low_freq : 1.0;
    const double hi = cfg->high_freq > 0.0 ? cfg->high_freq : 4.0;
    const double factor = cfg->factor > 0.0 ? cfg->factor : 1.0;
    if (factor == 1.0 || hi <= lo) return f;
    const double wavelen = 2.0 * 3.14159265358979323846 / f;
    /* theta=0 means f=1: wavelength is tiny and stays untouched */
    if (wavelen < old / hi) return f;
    if (wavelen > old / lo) return f / factor;
    const double smooth = (old / wavelen - lo) / (hi - lo);
    (void)j; (void)head_dim; (void)theta;
    return (1.0 - smooth) * (f / factor) + smooth * f;
}

/* yarn frequency interpolation over wavelength bands, plus the attention
 * multiplier. */
static double freq_yarn(double f, int head_dim, const mh_rope_cfg *cfg)
{
    const double old = cfg->orig_ctx > 0.0 ? cfg->orig_ctx : 4096.0;
    const double fast = cfg->beta_fast > 0.0 ? cfg->beta_fast : 32.0;
    const double slow = cfg->beta_slow > 0.0 ? cfg->beta_slow : 1.0;
    const double factor = cfg->factor > 1.0 ? cfg->factor : 1.0;
    if (factor == 1.0) return f;
    const double wavelen = 2.0 * 3.14159265358979323846 / f;
    const double lo_wavelen = old / fast;
    const double hi_wavelen = old / slow;
    if (wavelen < lo_wavelen) return f;
    if (wavelen > hi_wavelen) return f / factor;
    if (fast <= slow) return f;
    const double ramp = (old / wavelen - fast) / (slow - fast);
    return ((1.0 - ramp) * f + ramp * (f / factor));
}

void mh_rope_scaled(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                    double pos, double theta, const mh_rope_cfg *cfg, int adjacent)
{
    if (!cfg || cfg->type <= 0) {
        if (adjacent) mh_rope_pairs(q, k, n_head, n_head_kv, head_dim, pos, theta);
        else {
            /* callers keep the backend rope for the default path; this branch
             * is only a safety net when no backend is available */
            const int half = head_dim / 2, nt = n_head + n_head_kv;
            for (int j = 0; j < half; j++) {
                const double ang = pos * base_freq(theta, j, head_dim);
                const float c = (float)cos(ang), sn = (float)sin(ang);
                for (int h = 0; h < nt; h++) {
                    float *v = (h < n_head) ? q + (size_t)h * (size_t)head_dim
                                            : k + (size_t)(h - n_head) * (size_t)head_dim;
                    const float x0 = v[j], x1 = v[j + half];
                    v[j] = x0 * c - x1 * sn;
                    v[j + half] = x0 * sn + x1 * c;
                }
            }
        }
        return;
    }
    const int half = head_dim / 2, nt = n_head + n_head_kv;
    const double factor = cfg->factor > 0.0 ? cfg->factor : 1.0;
    const double orig = cfg->orig_ctx > 0.0 ? cfg->orig_ctx : 4096.0;
    double dyn_theta = theta;
    if (cfg->type == 4 && factor > 1.0 && pos + 1.0 > orig && head_dim > 2)
        dyn_theta = theta * pow(factor * (pos + 1.0) / orig - (factor - 1.0),
                                (double)head_dim / (double)(head_dim - 2));
    double mscale = cfg->attn_factor > 0.0 ? cfg->attn_factor : 1.0;
    if (cfg->type == 2) {
        /* yarn's default multiplier when the file does not state one */
        if (cfg->mscale > 0.0) mscale *= cfg->mscale;
        else if (factor > 1.0) mscale *= 0.1 * log(factor) + 1.0;
    }
    for (int j = 0; j < half; j++) {
        double freq;
        if (cfg->type == 4 && dyn_theta != theta)
            freq = base_freq(dyn_theta, j, head_dim);
        else
            freq = base_freq(theta, j, head_dim);
        if (cfg->type == 1)
            freq /= factor;
        else if (cfg->type == 2)
            freq = freq_yarn(freq, head_dim, cfg);
        else if (cfg->type == 3)
            freq = freq_llama3(freq, j, head_dim, theta, cfg);
        const double ang = pos * freq;
        const float c = (float)(cos(ang) * mscale);
        const float sn = (float)(sin(ang) * mscale);
        for (int h = 0; h < nt; h++) {
            float *v = (h < n_head) ? q + (size_t)h * (size_t)head_dim
                                    : k + (size_t)(h - n_head) * (size_t)head_dim;
            if (adjacent) {
                const float x0 = v[2 * j], x1 = v[2 * j + 1];
                v[2 * j] = x0 * c - x1 * sn;
                v[2 * j + 1] = x0 * sn + x1 * c;
            } else {
                const float x0 = v[j], x1 = v[j + half];
                v[j] = x0 * c - x1 * sn;
                v[j + half] = x0 * sn + x1 * c;
            }
        }
    }
}
