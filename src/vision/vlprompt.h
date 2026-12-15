/* vlprompt.h - a prompt that holds an image: token ids, image rows, positions.
 *
 * The text marker <image> becomes one image on the token level: a vision start
 * token, one token per merged patch, a vision end token. The rows for those
 * tokens come from the tower, and each token carries its own three rope
 * positions, because an image is a 2D block in a 1D text stream. Every marker
 * in the prompt gets the same image, so a chat history keeps it.
 */
#ifndef MH_VL_PROMPT_H
#define MH_VL_PROMPT_H

#include <stddef.h>

#include "model/tokenizer.h"
#include "vision/mmproj.h"
#include "vision/vision.h"

#define MH_VL_MARKER "<image>"

typedef struct {
    int *ids;               /* [n] */
    int n;
    int *pos3;              /* [n][3] rope positions */
    float *embd;            /* [n][n_embd], image rows only */
    unsigned char *is_img;  /* [n] 1 = the row comes from the tower */
    float *deep[MH_MMPROJ_MAX_DEEP];
    int n_deep;
    int n_tokens;           /* rows the image adds */
    int next_pos;           /* rope position of the first token after the prompt */
} mh_vl_prompt;

int  mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                        const char *image_path, int max_pixels, int add_bos,
                        mh_vl_prompt *q, char *err, size_t errcap);
void mh_vl_prompt_free(mh_vl_prompt *q);

#endif
