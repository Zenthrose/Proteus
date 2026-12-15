/* vlvideo.c - load video frames from a directory of images or a .y4m file. */
#include "vision/vlvideo.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "core/core.h"

#define VL_VIDEO_MAX_FRAMES 256
#define VL_VIDEO_MAX_SIDE   8192

void mh_video_free(mh_video *v)
{
    if (!v) return;
    for (int i = 0; i < v->n_frames; i++) mh_image_free(&v->frames[i]);
    free(v->frames);
    memset(v, 0, sizeof *v);
}

static int has_image_ext(const char *name)
{
    const char *dot = strrchr(name, '.');
    if (!dot) return 0;
    dot++;
    return strcasecmp(dot, "png") == 0 || strcasecmp(dot, "jpg") == 0 ||
           strcasecmp(dot, "jpeg") == 0 || strcasecmp(dot, "bmp") == 0 ||
           strcasecmp(dot, "ppm") == 0 || strcasecmp(dot, "pgm") == 0;
}

static int cmp_name(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void yuv_to_rgb8(unsigned char y, unsigned char u, unsigned char v,
                        float *rgb)
{
    /* BT.601 limited range, 8 bit */
    const double yy = ((double)y - 16.0) * 1.164;
    const double cb = (double)u - 128.0;
    const double cr = (double)v - 128.0;
    double r = (yy + 1.596 * cr) / 255.0;
    double g = (yy - 0.391 * cb - 0.813 * cr) / 255.0;
    double b = (yy + 2.018 * cb) / 255.0;
    if (r < 0) r = 0;
    if (r > 1) r = 1;
    if (g < 0) g = 0;
    if (g > 1) g = 1;
    if (b < 0) b = 0;
    if (b > 1) b = 1;
    rgb[0] = (float)r;
    rgb[1] = (float)g;
    rgb[2] = (float)b;
}

static int load_y4m(const char *path, const char *buf, size_t len,
                    mh_video *out, char *err, size_t errcap)
{
    size_t pos = 0;
    /* header line ends at '\n' */
    const char *nl = memchr(buf, '\n', len);
    if (!nl) {
        snprintf(err, errcap, "%s: truncated Y4M header", path);
        return -1;
    }
    char hdr[512];
    size_t hl = (size_t)(nl - buf);
    if (hl >= sizeof hdr) hl = sizeof hdr - 1;
    memcpy(hdr, buf, hl);
    hdr[hl] = 0;
    pos = (size_t)(nl - buf) + 1;
    int w = 0, h = 0;
    const char *p = hdr + 9;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        if (*p == 'W') w = atoi(p + 1);
        else if (*p == 'H') h = atoi(p + 1);
        else if (*p == 'C' && strncmp(p, "C420", 4) != 0 && strncmp(p, "C444", 4) != 0) {
            snprintf(err, errcap, "%s: Y4M colorspace is not supported", path);
            return -1;
        }
        while (*p && *p != ' ') p++;
    }
    if (w <= 0 || h <= 0 || w > VL_VIDEO_MAX_SIDE || h > VL_VIDEO_MAX_SIDE ||
        (w & 1) || (h & 1)) {
        snprintf(err, errcap, "%s: bad Y4M frame size %dx%d", path, w, h);
        return -1;
    }
    const size_t ysz = (size_t)w * (size_t)h;
    const size_t csz = (size_t)(w / 2) * (size_t)(h / 2);
    const size_t fsz = ysz + 2 * csz;
    mh_image *frames = NULL;
    int n = 0;
    while (pos < len) {
        if (pos + 5 > len || memcmp(buf + pos, "FRAME", 5) != 0) break;
        const char *fnl = memchr(buf + pos, '\n', len - pos);
        if (!fnl) break;
        pos = (size_t)(fnl - buf) + 1;
        if (pos + fsz > len) break;
        if (n >= VL_VIDEO_MAX_FRAMES) {
            snprintf(err, errcap, "%s: more than %d frames", path, VL_VIDEO_MAX_FRAMES);
            free(frames);
            return -1;
        }
        mh_image *nf = realloc(frames, sizeof(mh_image) * (size_t)(n + 1));
        if (!nf) {
            snprintf(err, errcap, "out of memory for the video");
            free(frames);
            return -1;
        }
        frames = nf;
        mh_image *im = &frames[n];
        memset(im, 0, sizeof *im);
        im->w = w;
        im->h = h;
        im->rgb = malloc(sizeof(float) * 3 * ysz);
        if (!im->rgb) {
            snprintf(err, errcap, "out of memory for the video frame");
            free(frames);
            return -1;
        }
        const unsigned char *Y = (const unsigned char *)buf + pos;
        const unsigned char *U = Y + ysz;
        const unsigned char *V = U + csz;
        const int cw = w / 2;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const int ci = (y / 2) * cw + (x / 2);
                yuv_to_rgb8(Y[y * w + x], U[ci], V[ci], im->rgb + 3 * (y * w + x));
            }
        }
        n++;
        pos += fsz;
    }
    if (n == 0) {
        free(frames);
        snprintf(err, errcap, "%s: Y4M file has no frames", path);
        return -1;
    }
    out->frames = frames;
    out->n_frames = n;
    return 0;
}

int mh_video_load(const char *path, mh_video *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!path || !*path) {
        snprintf(err, errcap, "no video path");
        return -1;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        snprintf(err, errcap, "%s: cannot read the video path", path);
        return -1;
    }
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) {
            snprintf(err, errcap, "%s: cannot open the frame folder", path);
            return -1;
        }
        char **names = NULL;
        int n = 0;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') continue;
            if (!has_image_ext(de->d_name)) continue;
            if (n >= VL_VIDEO_MAX_FRAMES) {
                snprintf(err, errcap, "%s: more than %d frames", path, VL_VIDEO_MAX_FRAMES);
                closedir(d);
                for (int i = 0; i < n; i++) free(names[i]);
                free(names);
                return -1;
            }
            char **nn = realloc(names, sizeof(char *) * (size_t)(n + 1));
            if (!nn) {
                snprintf(err, errcap, "out of memory for the frame list");
                closedir(d);
                for (int i = 0; i < n; i++) free(names[i]);
                free(names);
                return -1;
            }
            names = nn;
            names[n] = strdup(de->d_name);
            if (!names[n]) {
                snprintf(err, errcap, "out of memory for the frame list");
                closedir(d);
                for (int i = 0; i < n; i++) free(names[i]);
                free(names);
                return -1;
            }
            n++;
        }
        closedir(d);
        if (n == 0) {
            free(names);
            snprintf(err, errcap, "%s: no image frames in this folder", path);
            return -1;
        }
        qsort(names, (size_t)n, sizeof(char *), cmp_name);
        out->frames = calloc((size_t)n, sizeof(mh_image));
        if (!out->frames) {
            snprintf(err, errcap, "out of memory for the video");
            for (int i = 0; i < n; i++) free(names[i]);
            free(names);
            return -1;
        }
        out->n_frames = n;
        for (int i = 0; i < n; i++) {
            char full[2048];
            snprintf(full, sizeof full, "%s/%s", path, names[i]);
            if (mh_image_load(full, &out->frames[i], err, errcap) != 0) {
                for (int j = 0; j < n; j++) free(names[j]);
                free(names);
                mh_video_free(out);
                return -1;
            }
        }
        for (int i = 0; i < n; i++) free(names[i]);
        free(names);
        return 0;
    }

    size_t len = 0;
    char *buf = mh_read_file(path, &len);
    if (!buf) {
        snprintf(err, errcap, "%s: cannot read the video file", path);
        return -1;
    }
    if (len >= 9 && memcmp(buf, "YUV4MPEG2", 9) == 0) {
        int rc = load_y4m(path, buf, len, out, err, errcap);
        free(buf);
        return rc;
    }
    free(buf);
    /* anything else is one still image */
    out->frames = calloc(1, sizeof(mh_image));
    if (!out->frames) {
        snprintf(err, errcap, "out of memory for the video");
        return -1;
    }
    if (mh_image_load(path, &out->frames[0], err, errcap) != 0) {
        free(out->frames);
        out->frames = NULL;
        return -1;
    }
    out->n_frames = 1;
    return 0;
}
