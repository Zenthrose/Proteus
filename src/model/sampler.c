#include "model/sampler.h"

#include <math.h>

#include "core/core.h"

void sampler_init(mh_sampler *s, uint32_t seed)
{
    s->temp = 0.8f;
    s->top_p = 0.9f;
    s->top_k = 40;
    s->repeat_penalty = 1.1f;
    s->seed = seed;
    s->rng = seed | 1u;
}

static float frand(mh_sampler *s)
{
    s->rng = s->rng * 1664525u + 1013904223u;
    return (float)((s->rng >> 8) & 0xFFFFFF) / 16777216.0f;
}

/* One scratch array for the whole process. The old code allocated n ints on
 * every token and selected with a partial selection sort, k*n comparisons: 5.2M
 * on a 131k vocabulary, which cost 16% of a token on the 1.3B (BENCHMARK.md
 * 9i). A heap of k entries costs n log k and no allocation. */
static int *g_idx;
static int  g_idx_cap;

static int *idx_scratch(int n)
{
    if (g_idx_cap >= n) return g_idx;
    int cap = g_idx_cap ? g_idx_cap : 1024;
    while (cap < n) cap *= 2;
    int *p = mh_realloc(g_idx, sizeof(int) * (size_t)cap);
    if (!p) return NULL;
    g_idx = p;
    g_idx_cap = cap;
    return g_idx;
}

/* min-heap of indices by logits, so the root is the weakest of the k kept */
static void sift_down(int *h, int n, int i, const float *v)
{
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && v[h[l]] < v[h[m]]) m = l;
        if (r < n && v[h[r]] < v[h[m]]) m = r;
        if (m == i) break;
        int t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

int sampler_pick(mh_sampler *s, float *logits, int n, const int *recent, int n_recent)
{
    if (n <= 0) return 0;

    for (int i = 0; i < n_recent; i++) {
        int id = recent[i];
        if (id < 0 || id >= n) continue;
        if (logits[id] > 0.0f) logits[id] /= s->repeat_penalty;
        else logits[id] *= s->repeat_penalty;
    }

    if (s->temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    int k = s->top_k > 0 ? s->top_k : n;
    if (k > n) k = n;
    int *h = idx_scratch(n);
    if (!h) return 0;

    /* Heap of the k strongest. The weakest kept value is held in a register: the
     * scan is then one sequential read per logit, and a random read only when
     * the heap changes (about k*log(n/k) times in all). */
    const int cnt = k < n ? k : n;
    for (int i = 0; i < cnt; i++) h[i] = i;
    for (int i = cnt / 2 - 1; i >= 0; i--) sift_down(h, cnt, i, logits);
    float rootv = logits[h[0]];
    for (int i = cnt; i < n; i++) {
        if (logits[i] > rootv) {
            h[0] = i;
            sift_down(h, cnt, 0, logits);
            rootv = logits[h[0]];
        }
    }
    /* The heap is a min-heap that holds the k strongest, and this walk turns
     * it into descending order: h[0] is the strongest logit and h[cnt-1] the
     * weakest of the k kept. Every loop below starts at h[0]. */
    for (int end = cnt - 1; end > 0; end--) {
        int t = h[0]; h[0] = h[end]; h[end] = t;
        sift_down(h, end, 0, logits);
    }

    /* The anchor is the strongest logit, so the largest exponent is zero and
     * no term overflows, however low the temperature is. */
    const float invt = 1.0f / s->temp;
    const float mx = logits[h[0]] * invt;
    double sum = 0.0;
    for (int i = 0; i < cnt; i++) {
        const float p = expf(logits[h[i]] * invt - mx);
        logits[h[i]] = p;
        sum += (double)p;
    }
    /* nucleus cut: keep the strongest tokens that carry top_p of the mass.
     * top_p 1 or more keeps all of them, as llama.cpp does. */
    int keep = cnt;
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < cnt; i++) {
            acc += (double)logits[h[i]] / sum;
            if (acc >= (double)s->top_p) { keep = i + 1; break; }
        }
    }
    double keep_sum = 0.0;
    for (int i = 0; i < keep; i++) keep_sum += (double)logits[h[i]];

    float r = frand(s) * (float)keep_sum;
    double c = 0.0;
    int chosen = h[0];
    for (int i = 0; i < keep; i++) {
        c += (double)logits[h[i]];
        if ((double)r <= c) { chosen = h[i]; break; }
    }
    return chosen;
}
