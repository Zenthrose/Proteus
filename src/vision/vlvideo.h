/* vlvideo.h - video frames for the vision tower.
 *
 * A video is a directory of images (loaded in name order) or one YUV4MPEG2
 * (.y4m) file with 8-bit 4:2:0 frames. A single image file is a one-frame
 * video.
 */
#ifndef MH_VLVIDEO_H
#define MH_VLVIDEO_H

#include <stddef.h>

#include "image/image.h"

typedef struct {
    mh_image *frames;
    int       n_frames;
} mh_video;

int  mh_video_load(const char *path, mh_video *out, char *err, size_t errcap);
void mh_video_free(mh_video *v);

#endif
