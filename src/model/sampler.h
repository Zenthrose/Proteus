#ifndef MH_SAMPLER_H
#define MH_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    float    temp;
    float    top_p;
    int      top_k;
    float    repeat_penalty;
    /* Additive controls. All are off at zero (or typical_p <= 0 / >= 1), so
     * the old path keeps its exact numeric behavior and RNG sequence. */
    float    min_p;             /* 0..1: keep tokens with p >= min_p * p_max */
    float    presence_penalty;  /* additive penalty once per seen token */
    float    frequency_penalty; /* additive penalty per occurrence */
    float    typical_p;         /* 0 or 1: off; (0,1): typical sampling mass */
    uint32_t seed;
    uint32_t rng;
} mh_sampler;

void sampler_init(mh_sampler *s, uint32_t seed);
int  sampler_pick(mh_sampler *s, float *logits, int n, const int *recent, int n_recent);
/* Same as sampler_pick; named form for callers that pass the full output
 * history (presence/frequency penalties count every occurrence in hist). */
int  sampler_pick_hist(mh_sampler *s, float *logits, int n,
                       const int *hist, int n_hist);

/* Add bias[id] to logits[id] for each listed id. Out-of-range ids are ignored. */
void sampler_apply_logit_bias(float *logits, int n, const int *ids,
                              const float *bias, int count);

/* Find the earliest stop string in text[0..len). Returns the index of the
 * matching stop, or -1. *off gets its byte offset. Empty stop strings are
 * ignored. */
int  sampler_find_stop(const char *text, size_t len, const char *const *stops,
                       int n_stops, size_t *off);

#endif
