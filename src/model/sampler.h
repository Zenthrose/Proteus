#ifndef MH_SAMPLER_H
#define MH_SAMPLER_H

#include <stdint.h>

typedef struct {
    float    temp;
    float    top_p;
    int      top_k;
    float    repeat_penalty;
    uint32_t seed;
    uint32_t rng;
} mh_sampler;

void sampler_init(mh_sampler *s, uint32_t seed);
int  sampler_pick(mh_sampler *s, float *logits, int n, const int *recent, int n_recent);

#endif
