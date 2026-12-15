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

#define MH_VL_MAX_MEDIA 16

typedef enum { MH_MEDIA_IMAGE = 0, MH_MEDIA_AUDIO = 1, MH_MEDIA_VIDEO = 2 } mh_media_kind;

typedef struct {
    mh_media_kind kind;
    char path[1024];
    double start, end;   /* seconds for audio segments; 0 = whole asset */
} mh_media_ref;

typedef struct {
    mh_media_ref refs[MH_VL_MAX_MEDIA];
    int n;
} mh_media_list;

/* Marker forms: <image>, <image:N>, <audio>, <audio:N>, <audio:N:S-E>,
 * <video>, <video:N>, <video:N:S-E>. N is the 1-based asset number of that
 * kind; S and E are seconds. */
int  mh_vl_prompt_build_assets(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                               const mh_media_list *media, int max_pixels,
                               int max_video_frames, int add_bos,
                               mh_vl_prompt *q, char *err, size_t errcap);
int  mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                        const char *image_path, const char *audio_path,
                        const char *video_path, int max_pixels, int add_bos,
                        mh_vl_prompt *q, char *err, size_t errcap);
void mh_vl_prompt_free(mh_vl_prompt *q);

#endif
