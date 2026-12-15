/* visioncheck.h - the multimodal tower check (needs an mmproj file and media). */
#ifndef MH_VISIONCHECK_H
#define MH_VISIONCHECK_H

int run_visioncheck(const char *mmproj_path, const char *image_path,
                    const char *audio_path, const char *video_path, int max_pixels);

#endif
