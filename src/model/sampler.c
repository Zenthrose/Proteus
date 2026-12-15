#include "model/sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/core.h"

void sampler_init(mh_sampler *s, uint32_t seed)
{
    s->temp = 0.8f;
    s->top_p = 0.9f;
    s->top_k = 40;
    s->repeat_penalty = 1.1f;
    s->min_p = 0.0f;
    s->presence_penalty = 0.0f;
    s->frequency_penalty = 0.0f;
    s->typical_p = 0.0f;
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
 * on a 131k vocabulary, which cost 16% of a token (BENCHMARK.md 9i). A heap
 * of k entries costs n log k and no allocation. */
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

/* Presence and frequency penalties are additive and apply once per unique
 * token / per occurrence in the history. They are skipped entirely when both
 * are zero so the original path stays bit-for-bit the same. */
static void apply_history_penalties(const mh_sampler *s, float *logits, int n,
                                    const int *recent, int n_recent)
{
    if (s->presence_penalty == 0.0f && s->frequency_penalty == 0.0f) return;
    for (int i = 0; i < n_recent; i++) {
        const int id = recent[i];
        if (id < 0 || id >= n) continue;
        int seen_before = 0;
        for (int j = 0; j < i; j++) if (recent[j] == id) { seen_before = 1; break; }
        int count = 0;
        for (int j = i; j < n_recent; j++) if (recent[j] == id) count++;
        if (!seen_before) {
            logits[id] -= s->presence_penalty;
            logits[id] -= s->frequency_penalty * (float)count;
        }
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
    apply_history_penalties(s, logits, n, recent, n_recent);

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
    int cnt = k < n ? k : n;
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

    /* Typical sampling: keep tokens whose surprisal is closest to the
     * distribution entropy until typical_p of the mass is kept. */
    if (s->typical_p > 0.0f && s->typical_p < 1.0f && sum > 0.0) {
        double H = 0.0;
        for (int i = 0; i < cnt; i++) {
            const double p = (double)logits[h[i]] / sum;
            if (p > 0.0) H -= p * log((double)p);
        }
        int *ord = malloc(sizeof(int) * (size_t)cnt);
        int *sel = malloc(sizeof(int) * (size_t)cnt);
        if (ord && sel) {
            for (int i = 0; i < cnt; i++) ord[i] = i;
            /* insertion sort by |surprisal - entropy|, ties keep heap order */
            for (int i = 1; i < cnt; i++) {
                int v = ord[i];
                double pv = (double)logits[h[v]] / sum;
                double kv = fabs(-log((double)(pv > 0.0 ? pv : 1e-30)) - H);
                int j = i - 1;
                while (j >= 0) {
                    double pp = (double)logits[h[ord[j]]] / sum;
                    double kp = fabs(-log((double)(pp > 0.0 ? pp : 1e-30)) - H);
                    if (kp <= kv) break;
                    ord[j + 1] = ord[j];
                    j--;
                }
                ord[j + 1] = v;
            }
            int keep = 0;
            double acc = 0.0;
            while (keep < cnt) {
                int idx = ord[keep];
                double p = (double)logits[h[idx]] / sum;
                acc += p;
                keep++;
                if (acc >= (double)s->typical_p) break;
            }
            if (keep < 1) keep = 1;
            for (int i = 0; i < keep; i++) sel[i] = h[ord[i]];
            /* keep the selected ids in descending probability order so the
             * top_p and min_p prefix cuts below stay valid */
            for (int i = 1; i < keep; i++) {
                int v = sel[i];
                float pv = logits[v];
                int j = i - 1;
                while (j >= 0 && logits[sel[j]] < pv) {
                    sel[j + 1] = sel[j];
                    j--;
                }
                sel[j + 1] = v;
            }
            for (int i = 0; i < keep; i++) h[i] = sel[i];
            cnt = keep;
            sum = 0.0;
            for (int i = 0; i < cnt; i++) sum += (double)logits[h[i]];
        }
        free(ord);
        free(sel);
        if (cnt < 1) cnt = 1;
    }

    /* nucleus cut: keep the strongest tokens that carry top_p of the mass.
     * top_p 1 or more keeps all of them, as llama.cpp does. */
    int keep = cnt;
    if (s->min_p > 0.0f && s->min_p < 1.0f) {
        const double maxp = (double)logits[h[0]];
        const double cut = maxp * (double)s->min_p;
        int km = 0;
        while (km < cnt && (double)logits[h[km]] >= cut) km++;
        if (km < 1) km = 1;
        if (km < keep) keep = km;
    }
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < cnt; i++) {
            acc += (double)logits[h[i]] / sum;
            if (acc >= (double)s->top_p) {
                if (i + 1 < keep) keep = i + 1;
                break;
            }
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

int sampler_pick_hist(mh_sampler *s, float *logits, int n,
                      const int *hist, int n_hist)
{
    return sampler_pick(s, logits, n, hist, n_hist);
}

void sampler_apply_logit_bias(float *logits, int n, const int *ids,
                              const float *bias, int count)
{
    if (!logits || !ids || !bias) return;
    for (int i = 0; i < count; i++)
        if (ids[i] >= 0 && ids[i] < n) logits[ids[i]] += bias[i];
}

int sampler_find_stop(const char *text, size_t len, const char *const *stops,
                      int n_stops, size_t *off)
{
    if (!text || !stops) return -1;
    int best = -1;
    size_t boff = len + 1;
    for (int i = 0; i < n_stops; i++) {
        const char *st = stops[i];
        if (!st || !*st) continue;
        const size_t sl = strlen(st);
        if (sl > len) continue;
        for (size_t p = 0; p + sl <= len; p++) {
            if (p >= boff) break;
            if (memcmp(text + p, st, sl) == 0) {
                if (p < boff) { boff = p; best = i; }
                break;
            }
        }
    }
    if (best >= 0 && off) *off = boff;
    return best;
}
