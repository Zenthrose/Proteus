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
