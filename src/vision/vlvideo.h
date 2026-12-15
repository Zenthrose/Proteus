/* vlvideo.h - video frames for the vision tower.
 *
 * A video is a directory of images (natural name order), one YUV4MPEG2 (.y4m)
 * file with 8-bit 4:2:0 frames, or an AVI file with MJPEG video frames. A
 * single image file is a one-frame video.
 *
 * Frames are decoded one at a time and scaled to the target pixel budget while
 * they are decoded. The loader picks evenly spaced frames when a limit is set
 * and keeps the source timing (fps and a time in seconds for each frame).
 */
#ifndef MH_VLVIDEO_H
#define MH_VLVIDEO_H

#include <stddef.h>

#include "audio/audio.h"
#include "image/image.h"

#define MH_VIDEO_DEFAULT_FRAMES 64
#define MH_VIDEO_MAX_SIDE       8192

typedef struct {
    int max_frames;     /* <= 0: MH_VIDEO_DEFAULT_FRAMES */
    int max_pixels;     /* <= 0: no size cap beyond 768*768 */
    int target_w, target_h; /* optional exact tower size; 0 = derive */
} mh_video_opts;

typedef struct {
    mh_image *frames;
    int       n_frames;
    int       src_w, src_h;
    double    fps;      /* <= 0 when unknown */
    double   *times;    /* seconds for each kept frame, may be NULL */
} mh_video;

/* Load video with default options (64 frames, 768x768 pixel cap). */
int  mh_video_load(const char *path, mh_video *out, char *err, size_t errcap);
int  mh_video_load_ex(const char *path, const mh_video_opts *opts,
                      mh_video *out, char *err, size_t errcap);
void mh_video_free(mh_video *v);

#endif
