/* image.h - image files in, RGB floats out, for the vision encoder. */
#ifndef MH_IMAGE_H
#define MH_IMAGE_H

#include <stddef.h>

typedef struct {
    int    w, h;
    float *rgb;   /* h*w*3 floats in 0..1, row major, red first */
} mh_image;

/* PNG, JPEG, BMP, PPM (P6) and PGM (P5). Returns 0 on success. */
int  mh_image_load(const char *path, mh_image *img, char *err, size_t errcap);
/* Decode one JPEG frame from memory (used by the AVI reader). */
int  mh_image_load_jpeg_mem(const unsigned char *data, size_t len, mh_image *img,
                            char *err, size_t errcap);
void mh_image_free(mh_image *img);
/* bilinear resize; src and dst must not be the same struct */
int  mh_image_resize(const mh_image *src, int w, int h, mh_image *dst,
                     char *err, size_t errcap);
/* "png, jpeg, bmp, ppm, pgm" for help text */
const char *mh_image_formats(void);

#endif
