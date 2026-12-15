/* lfm3gen.h - LFM3-Omni speech output (clip.gen.audio.projector_type
 * "lfm3a_gen"): MaskGIT depthformer sampler and LiquidCodec decoder. */
#ifndef MH_LFM3GEN_H
#define MH_LFM3GEN_H

#include <stddef.h>
#include <stdint.h>

#include "vision/mmproj.h"

typedef struct mh_lfm3_gen mh_lfm3_gen;

/* Open the speech decoder of an mmproj file. hidden is the LM embedding width
 * (2048 for LFM3-Omni-2B). */
int  lfm3_gen_open(mh_mmproj *p, int hidden, mh_lfm3_gen **out,
                   char *err, size_t errcap);
void lfm3_gen_free(mh_lfm3_gen *g);

/* Override the sampling temperature (<0 keeps the file default) and seed. */
void lfm3_gen_set_sampling(mh_lfm3_gen *g, float temp, uint32_t seed);

/* Sample one frame of 12 codes from a post-final-norm LM hidden row. eos is
 * set to 1 when the frame is the end-of-audio frame (all codes are 2016). */
int  lfm3_gen_sample(mh_lfm3_gen *g, const float *hidden, int codes[12], int *eos,
                     char *err, size_t errcap);
/* Build the feedback row (width hidden) for an audio frame. */
int  lfm3_gen_feedback(mh_lfm3_gen *g, const int codes[12], float *row,
                       char *err, size_t errcap);
/* Decode one non-end frame into the internal 24 kHz PCM buffer. */
int  lfm3_gen_decode(mh_lfm3_gen *g, const int codes[12],
                     char *err, size_t errcap);
/* Flush the ISTFT tail of the current speech segment. */
int  lfm3_gen_flush(mh_lfm3_gen *g, char *err, size_t errcap);
/* Reset the codec stream and sampling history for a new utterance. */
void lfm3_gen_reset(mh_lfm3_gen *g);
const float *lfm3_gen_pcm(const mh_lfm3_gen *g, int *n);
int  lfm3_gen_rate(const mh_lfm3_gen *g);

#endif
