/* vlprompt.h - a prompt that holds an image, audio or video.
 *
 * The text markers <image>, <audio> and <video> become blocks on the token
 * level. Each block uses the wrapper tokens of its tower family and carries the
 * rope positions of its model. Every marker gets the same attached asset, so a
 * chat history keeps it.
 */
#ifndef MH_VL_PROMPT_H
#define MH_VL_PROMPT_H

#include <stddef.h>

#include "model/tokenizer.h"
#include "vision/mmproj.h"
#include "vision/vision.h"

#define MH_VL_MARKER       "<image>"
#define MH_VL_AUDIO_MARKER "<audio>"
#define MH_VL_VIDEO_MARKER "<video>"

typedef struct {
    int *ids;               /* [n] */
    int n;
    int *pos3;              /* [n][3] rope positions */
    float *embd;            /* [n][n_embd], tower rows only */
    unsigned char *is_img;  /* [n] 1 = the row comes from a tower */
    float *deep[MH_MMPROJ_MAX_DEEP];
    int n_deep;
    int n_tokens;           /* rows the assets add */
    int next_pos;           /* rope position of the first token after the prompt */
} mh_vl_prompt;

int  mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                        const char *image_path, const char *audio_path,
                        const char *video_path, int max_pixels, int add_bos,
                        mh_vl_prompt *q, char *err, size_t errcap);
void mh_vl_prompt_free(mh_vl_prompt *q);

#endif
