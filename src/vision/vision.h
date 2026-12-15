/* vision.h - the image tower: pixels in, text embedding rows out.
 *
 * The tower is the vision half of a VL model. It reads its own weight file
 * (mmproj), so the text model keeps its own store and its own memory share.
 */
#ifndef MH_VISION_H
#define MH_VISION_H

#include <stddef.h>

#include "audio/audio.h"
#include "image/image.h"
#include "vision/mmproj.h"

typedef struct {
    int n_tokens;        /* rows this image adds to the text prompt */
    int n_embd;          /* width of each row: the text embedding width */
    int grid_h, grid_w;  /* merged tokens per side */
    int n_patches;       /* tower tokens before the merge */
    float *embd;         /* n_tokens * n_embd */
    int n_deep;          /* deepstack rows, for the first text layers */
    float *deep[MH_MMPROJ_MAX_DEEP];
    int n_slices;        /* video temporal slices; 1 for still images and audio */
    int slice_tokens;    /* rows per slice */
    int slice_grid_h, slice_grid_w;
    /* start and end time of each video slice; n_slice_times == n_slices when
     * known. The arrays are owned by this output. */
    int n_slice_times;
    double *slice_t0, *slice_t1;
    double seconds;
} mh_vision_out;

/* Target image size: both sides a multiple of patch * merge, aspect kept. */
int vision_target_size(int w, int h, int factor, int max_pixels, int *tw, int *th);

/* Run the tower over one image. Returns 0 on success. */
int  vision_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                   mh_vision_out *out, char *err, size_t errcap);
/* Run the vision tower over video frames. Pair towers group the frames in
 * twos; frame towers encode each frame on its own. All frames are resized to
 * a common target size. */
int  vision_encode_frames(mh_mmproj *p, const mh_image *frames, int n_frames,
                          int max_pixels, mh_vision_out *out, char *err,
                          size_t errcap);
/* The same, with the source time in seconds of every frame and the end time
 * of the clip, so each slice records its time span. */
int  vision_encode_frames_timed(mh_mmproj *p, const mh_image *frames, int n_frames,
                                int max_pixels, const double *times, double duration,
                                mh_vision_out *out, char *err, size_t errcap);

/* Run the audio tower over a WAV file (or an already decoded mel). */
int  vision_encode_audio(mh_mmproj *p, const char *path, mh_vision_out *out,
                         char *err, size_t errcap);
int  vision_gemma4a_encode(mh_mmproj *p, const mh_mel_set *mels,
                           mh_vision_out *out, char *err, size_t errcap);
int  vision_lfm3a_encode(mh_mmproj *p, const mh_mel *mel,
                         mh_vision_out *out, char *err, size_t errcap);

/* the gemma4v tower: patch conv, 16 pre-norm blocks, 3x3 pool, one projection */
int  vision_gemma4_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                          mh_vision_out *out, char *err, size_t errcap);

/* the kimivl tower: patch conv, 27 pre-norm blocks, 2x2 merge, an mlp */
int  vision_kimivl_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                          mh_vision_out *out, char *err, size_t errcap);

/* the lfm3vl tower: two-slice patchifier, 14 layers of a gated 3x3 convolution
 * or grouped attention with a 2D rope, a 2x2 merge, an mlp */
int  vision_lfm3_encode(mh_mmproj *p, const mh_image *img, int max_pixels,
                        mh_vision_out *out, char *err, size_t errcap);
int  vision_lfm3_encode_pair(mh_mmproj *p, const mh_image *img0, const mh_image *img1,
                             int max_pixels, mh_vision_out *out, char *err, size_t errcap);

/* Batched towers: many slices in one call, all slices already resized to one
 * common target size. Every slice keeps its own geometry, position grid and
 * attention block, while the tower's linear layers run once over the rows of
 * all slices so each weight is loaded once per layer. The output has
 * n_slices slices and n_tokens = n_slices * slice_tokens rows; deepstack rows
 * are concatenated in the same order when the tower has them. */
int  vision_gemma4_encode_many(mh_mmproj *p, const mh_image *const *imgs,
                               int n_slices, mh_vision_out *out,
                               char *err, size_t errcap);
int  vision_kimivl_encode_many(mh_mmproj *p, const mh_image *const *imgs,
                               int n_slices, mh_vision_out *out,
                               char *err, size_t errcap);
int  vision_qwen3_encode_many(mh_mmproj *p, const mh_image *const *img0,
                              const mh_image *const *img1, int n_slices,
                              mh_vision_out *out, char *err, size_t errcap);
int  vision_lfm3_encode_many(mh_mmproj *p, const mh_image *const *img0,
                             const mh_image *const *img1, int n_slices,
                             mh_vision_out *out, char *err, size_t errcap);
/* Cached frontends: keyed by path, size, mtime and options. */
int vision_encode_image_path(mh_mmproj *p, const char *path, int max_pixels,
                             mh_vision_out *out, char *err, size_t errcap);
int vision_encode_audio_seg(mh_mmproj *p, const char *path, double start_s,
                            double end_s, mh_vision_out *out,
                            char *err, size_t errcap);
int vision_encode_video_path(mh_mmproj *p, const char *path, int max_pixels,
                             int max_frames, mh_vision_out *out,
                             char *err, size_t errcap);
void vision_free(mh_vision_out *o);
/* Cooperative cancellation between media slices. */
void vision_cancel_all(void);
void vision_clear_cancel(void);
int  vision_cancelled(void);

#endif
