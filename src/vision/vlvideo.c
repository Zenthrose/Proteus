/* vlvideo.c - stream video frames from a folder, .y4m or .avi file. */
#include "vision/vlvideo.h"

#include <ctype.h>
#include <math.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "core/core.h"

static unsigned le32(const unsigned char *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

#define VL_AVI_MAX_BYTES (512u * 1024u * 1024u)

void mh_video_free(mh_video *v)
{
    if (!v) return;
    for (int i = 0; i < v->n_frames; i++) mh_image_free(&v->frames[i]);
    free(v->frames);
    free(v->times);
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

/* natural order: frame2 comes before frame10 */
static int cmp_name(const void *a, const void *b)
{
    const char *x = *(const char *const *)a, *y = *(const char *const *)b;
    while (*x && *y) {
        if (isdigit((unsigned char)*x) && isdigit((unsigned char)*y)) {
            char *ex, *ey;
            unsigned long vx = strtoul(x, &ex, 10), vy = strtoul(y, &ey, 10);
            if (vx != vy) return vx < vy ? -1 : 1;
            x = ex; y = ey;
        } else {
            if (*x != *y) return (unsigned char)*x < (unsigned char)*y ? -1 : 1;
            x++; y++;
        }
    }
    return *x ? 1 : (*y ? -1 : 0);
}

static void yuv_to_rgb8(unsigned char y, unsigned char u, unsigned char v,
                        float *rgb)
{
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
    rgb[0] = (float)r; rgb[1] = (float)g; rgb[2] = (float)b;
}

/* Downscale a decoded frame with bilinear sampling straight into the target
 * buffer. No full-size float copy is kept for the pixels that are dropped. */
static int shrink_frame(const mh_image *src, int tw, int th, mh_image *dst,
                        char *err, size_t errcap)
{
    memset(dst, 0, sizeof *dst);
    dst->w = tw;
    dst->h = th;
    dst->rgb = malloc(sizeof(float) * 3 * (size_t)tw * (size_t)th);
    if (!dst->rgb) {
        snprintf(err, errcap, "out of memory for the video frame");
        return -1;
    }
    const float sx = (float)src->w / (float)tw;
    const float sy = (float)src->h / (float)th;
    for (int y = 0; y < th; y++) {
        float fy = ((float)y + 0.5f) * sy - 0.5f;
        if (fy < 0) fy = 0;
        int y0 = (int)fy;
        int y1 = y0 + 1 < src->h ? y0 + 1 : y0;
        float wy = fy - (float)y0;
        for (int x = 0; x < tw; x++) {
            float fx = ((float)x + 0.5f) * sx - 0.5f;
            if (fx < 0) fx = 0;
            int x0 = (int)fx;
            int x1 = x0 + 1 < src->w ? x0 + 1 : x0;
            float wx = fx - (float)x0;
            const float *p00 = src->rgb + 3 * ((size_t)y0 * (size_t)src->w + (size_t)x0);
            const float *p10 = src->rgb + 3 * ((size_t)y0 * (size_t)src->w + (size_t)x1);
            const float *p01 = src->rgb + 3 * ((size_t)y1 * (size_t)src->w + (size_t)x0);
            const float *p11 = src->rgb + 3 * ((size_t)y1 * (size_t)src->w + (size_t)x1);
            float *o = dst->rgb + 3 * ((size_t)y * (size_t)tw + (size_t)x);
            for (int c = 0; c < 3; c++) {
                float a = p00[c] * (1 - wx) + p10[c] * wx;
                float b = p01[c] * (1 - wx) + p11[c] * wx;
                o[c] = a * (1 - wy) + b * wy;
            }
        }
    }
    return 0;
}

static int target_for(const mh_video_opts *o, int w, int h, int *tw, int *th)
{
    if (o && o->target_w > 0 && o->target_h > 0) {
        *tw = o->target_w;
        *th = o->target_h;
        return 0;
    }
    int max_px = (o && o->max_pixels > 0) ? o->max_pixels : 768 * 768;
    *tw = w;
    *th = h;
    if ((double)w * (double)h <= (double)max_px) return 0;
    double scale = sqrt((double)max_px / ((double)w * (double)h));
    *tw = (int)((double)w * scale);
    *th = (int)((double)h * scale);
    if (*tw < 1) *tw = 1;
    if (*th < 1) *th = 1;
    return 0;
}

static int append_frame(mh_video *out, int cap, mh_image *img, double t,
                        char *err, size_t errcap)
{
    if (out->n_frames >= cap) return 0;
    mh_image *nf = realloc(out->frames, sizeof(mh_image) * (size_t)(out->n_frames + 1));
    if (!nf) { snprintf(err, errcap, "out of memory for the video"); return -1; }
    out->frames = nf;
    double *nt = realloc(out->times, sizeof(double) * (size_t)(out->n_frames + 1));
    if (!nt) { snprintf(err, errcap, "out of memory for the video times"); return -1; }
    out->times = nt;
    out->frames[out->n_frames] = *img;
    out->times[out->n_frames] = t;
    out->n_frames++;
    memset(img, 0, sizeof *img);
    return 0;
}

static double y4m_fps_d(const char *hdr)
{
    const char *p = strstr(hdr, " F");
    if (!p) return 0.0;
    char *q;
    double num = strtod(p + 2, &q);
    double den = 1.0;
    if (q && *q == ':') den = strtod(q + 1, NULL);
    if (den <= 0) den = 1.0;
    double fps = num / den;
    if (fps > 1000) fps /= 1000.0;
    return (fps > 0 && fps < 1000) ? fps : 0.0;
}

static int load_y4m(const char *path, FILE *f, const char *hdr, size_t hlen,
                    const mh_video_opts *o, int cap, mh_video *out,
                    char *err, size_t errcap)
{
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
    if (w <= 0 || h <= 0 || w > MH_VIDEO_MAX_SIDE || h > MH_VIDEO_MAX_SIDE ||
        (w & 1) || (h & 1)) {
        snprintf(err, errcap, "%s: bad Y4M frame size %dx%d", path, w, h);
        return -1;
    }
    const size_t ysz = (size_t)w * (size_t)h;
    const size_t csz = (size_t)(w / 2) * (size_t)(h / 2);
    const size_t fsz = ysz + 2 * csz;
    const long data0 = ftell(f);
    int total = 0;
    /* first pass: count frames by reading headers and skipping payloads */
    for (;;) {
        char line[256];
        if (!fgets(line, sizeof line, f)) break;
        if (strncmp(line, "FRAME", 5) != 0) break;
        total++;
        if (fseek(f, (long)fsz, SEEK_CUR) != 0) break;
    }
    if (total <= 0) {
        snprintf(err, errcap, "%s: Y4M file has no frames", path);
        return -1;
    }
    int keep = total < cap ? total : cap;
    int tw = w, th = h;
    target_for(o, w, h, &tw, &th);
    out->src_w = w; out->src_h = h;
    out->fps = y4m_fps_d(hdr);
    if (fseek(f, data0, SEEK_SET) != 0) {
        snprintf(err, errcap, "%s: cannot seek the Y4M file", path);
        return -1;
    }
    unsigned char *raw = malloc(fsz);
    if (!raw) { snprintf(err, errcap, "out of memory for the video frame"); return -1; }
    int rc = -1, idx = -1, got = 0;
    for (;;) {
        char line[256];
        if (!fgets(line, sizeof line, f)) break;
        if (strncmp(line, "FRAME", 5) != 0) break;
        idx++;
        int want = 0;
        if (keep == 1) want = (idx == 0);
        else if (keep == total) want = 1;
        else {
            /* even spacing, keeping the first and last frames */
            long long slot = (long long)idx * (long long)(keep - 1) +
                             (long long)(total - 1) / 2;
            int pick = (int)(slot / (long long)(total - 1));
            if (idx == total - 1) pick = keep - 1;
            want = (pick == got);
        }
        if (!want) {
            if (fseek(f, (long)fsz, SEEK_CUR) != 0) break;
            continue;
        }
        if (fread(raw, 1, fsz, f) != fsz) {
            snprintf(err, errcap, "%s: truncated Y4M frame", path);
            goto done;
        }
        const unsigned char *Y = raw, *U = raw + ysz, *V = U + csz;
        mh_image full;
        memset(&full, 0, sizeof full);
        full.w = w; full.h = h;
        full.rgb = malloc(sizeof(float) * 3 * ysz);
        if (!full.rgb) {
            snprintf(err, errcap, "out of memory for the video frame");
            goto done;
        }
        const int cw = w / 2;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const int ci = (y / 2) * cw + (x / 2);
                yuv_to_rgb8(Y[y * w + x], U[ci], V[ci],
                            full.rgb + 3 * (y * w + x));
            }
        mh_image fitted;
        if (tw == w && th == h) {
            fitted = full;
            memset(&full, 0, sizeof full);
        } else if (shrink_frame(&full, tw, th, &fitted, err, errcap) != 0) {
            mh_image_free(&full);
            goto done;
        }
        mh_image_free(&full);
        double fps = out->fps > 0 ? out->fps : 0.0;
        double t = out->fps > 0 ? (double)idx / fps : (double)idx;
        if (append_frame(out, keep, &fitted, t, err, errcap) != 0) {
            mh_image_free(&fitted);
            goto done;
        }
        got++;
        if (got >= keep) break;
    }
    if (got == 0) {
        snprintf(err, errcap, "%s: could not decode a Y4M frame", path);
        goto done;
    }
    rc = 0;
done:
    free(raw);
    if (rc != 0) mh_video_free(out);
    return rc;
}

static int is_avi(const unsigned char *d, size_t len)
{
    return len >= 12 && memcmp(d, "RIFF", 4) == 0 && memcmp(d + 8, "AVI ", 4) == 0;
}

static int load_avi_frames(const char *path, const unsigned char *d, size_t len,
                           const mh_video_opts *o, int cap, mh_video *out,
                           char *err, size_t errcap)
{
    /* Find the video stream index from hdrl: first strl whose strh type is vids. */
    int vstream = 0, have_vstream = 0, vw = 0, vh = 0;
    for (size_t i = 0; i + 20 < len && !have_vstream; i++) {
        if (memcmp(d + i, "strh", 4) != 0) continue;
        uint32_t sz = le32(d + i + 4);
        if (i + 8 + sz > len || sz < 8) continue;
        if (memcmp(d + i + 8, "vids", 4) != 0) continue;
        /* stream index is the ordinal through the hdrl strl lists: count
         * strl chunks before this position */
        int idx = 0;
        for (size_t k = 12; k + 8 < i; k++) {
            if (memcmp(d + k, "LIST", 4) == 0 &&
                k + 12 <= len && memcmp(d + k + 8, "strl", 4) == 0) idx++;
        }
        vstream = idx;
        have_vstream = 1;
        /* look ahead for strf bitmap size */
        size_t j = i + 8 + sz + (sz & 1u);
        for (int k = 0; k < 8 && j + 8 <= len; k++) {
            uint32_t s2 = le32(d + j + 4);
            if (j + 8 + s2 > len) break;
            if (memcmp(d + j, "strf", 4) == 0 && s2 >= 20) {
                vw = (int)le32(d + j + 8 + 4);
                vh = (int)le32(d + j + 8 + 8);
                break;
            }
            if (j + 8 <= len && memcmp(d + j, "strl", 4) == 0) break;
            j += 8 + s2 + (s2 & 1u);
        }
    }
    (void)vstream;
    /* collect video chunk locations */
    typedef struct { size_t off, sz; } chunk;
    chunk *chunks = NULL;
    int nch = 0, chcap = 0;
    size_t pos = 12;
    while (pos + 8 <= len) {
        uint32_t sz = le32(d + pos + 4);
        if (pos + 8 + (size_t)sz > len) break;
        if (memcmp(d + pos, "LIST", 4) == 0 && sz >= 4) {
            size_t q = pos + 12, qe = pos + 8 + sz;
            while (q + 8 <= qe) {
                uint32_t s2 = le32(d + q + 4);
                if (q + 8 + (size_t)s2 > qe) break;
                const unsigned char *id = d + q;
                if ((id[2] == 'd' && (id[3] == 'c' || id[3] == 'b')) && s2 > 0) {
                    if (nch == chcap) {
                        chcap = chcap ? chcap * 2 : 64;
                        chunk *nc = realloc(chunks, sizeof(chunk) * (size_t)chcap);
                        if (!nc) { free(chunks); snprintf(err, errcap, "out of memory for AVI frames"); return -1; }
                        chunks = nc;
                    }
                    chunks[nch].off = q + 8;
                    chunks[nch].sz = s2;
                    nch++;
                }
                q += 8 + (size_t)s2 + (s2 & 1u);
            }
        }
        pos += 8 + (size_t)sz + (sz & 1u);
    }
    if (nch == 0) {
        free(chunks);
        snprintf(err, errcap, "%s: AVI has no MJPEG video frames", path);
        return -1;
    }
    int keep = nch < cap ? nch : cap;
    double fps = 0.0;
    /* crude fps from avih: dwMicroSecPerFrame at offset 8+4? avih body starts
     * with dwMicroSecPerFrame */
    for (size_t i = 12; i + 24 < len; i++) {
        if (memcmp(d + i, "avih", 4) == 0) {
            uint32_t us = le32(d + i + 8);
            if (us > 0) fps = 1000000.0 / (double)us;
            break;
        }
    }
    out->fps = fps;
    out->src_w = vw; out->src_h = vh;
    int got = 0;
    for (int idx = 0; idx < nch && got < keep; idx++) {
        int want = 0;
        if (keep == 1) want = (idx == 0);
        else if (keep == nch) want = 1;
        else {
            long long slot = (long long)idx * (long long)(keep - 1) +
                             (long long)(nch - 1) / 2;
            int pick = (int)(slot / (long long)(nch - 1));
            if (idx == nch - 1) pick = keep - 1;
            want = (pick == got);
        }
        if (!want) continue;
        mh_image img;
        memset(&img, 0, sizeof img);
        if (mh_image_load_jpeg_mem(d + chunks[idx].off, chunks[idx].sz, &img,
                                   err, errcap) != 0) {
            free(chunks);
            mh_video_free(out);
            return -1;
        }
        if (out->src_w <= 0) out->src_w = img.w;
        if (out->src_h <= 0) out->src_h = img.h;
        int tw = img.w, th = img.h;
        target_for(o, img.w, img.h, &tw, &th);
        mh_image fitted;
        if (tw == img.w && th == img.h) {
            fitted = img;
            memset(&img, 0, sizeof img);
        } else if (shrink_frame(&img, tw, th, &fitted, err, errcap) != 0) {
            mh_image_free(&img);
            free(chunks);
            mh_video_free(out);
            return -1;
        }
        mh_image_free(&img);
        double t = fps > 0 ? (double)idx / fps : (double)idx;
        if (append_frame(out, keep, &fitted, t, err, errcap) != 0) {
            mh_image_free(&fitted);
            free(chunks);
            mh_video_free(out);
            return -1;
        }
        got++;
    }
    free(chunks);
    if (got == 0) {
        snprintf(err, errcap, "%s: could not decode an AVI frame", path);
        mh_video_free(out);
        return -1;
    }
    return 0;
}

int mh_video_load_ex(const char *path, const mh_video_opts *opts,
                     mh_video *out, char *err, size_t errcap)
{
    memset(out, 0, sizeof *out);
    if (!path || !*path) {
        snprintf(err, errcap, "no video path");
        return -1;
    }
    int cap = opts && opts->max_frames > 0 ? opts->max_frames : MH_VIDEO_DEFAULT_FRAMES;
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
        int keep = n < cap ? n : cap;
        for (int idx = 0; idx < n && out->n_frames < keep; idx++) {
            int want = 0, got = out->n_frames;
            if (keep == 1) want = (idx == 0);
            else if (keep == n) want = 1;
            else {
                long long slot = (long long)idx * (long long)(keep - 1) +
                                 (long long)(n - 1) / 2;
                int pick = (int)(slot / (long long)(n - 1));
                if (idx == n - 1) pick = keep - 1;
                want = (pick == got);
            }
            if (!want) continue;
            char full[2048];
            snprintf(full, sizeof full, "%s/%s", path, names[idx]);
            mh_image img;
            memset(&img, 0, sizeof img);
            if (mh_image_load(full, &img, err, errcap) != 0) {
                for (int j = 0; j < n; j++) free(names[j]);
                free(names);
                mh_video_free(out);
                return -1;
            }
            if (out->src_w <= 0) { out->src_w = img.w; out->src_h = img.h; }
            int tw = img.w, th = img.h;
            target_for(opts, img.w, img.h, &tw, &th);
            mh_image fitted;
            if (tw == img.w && th == img.h) {
                fitted = img;
                memset(&img, 0, sizeof img);
            } else if (shrink_frame(&img, tw, th, &fitted, err, errcap) != 0) {
                mh_image_free(&img);
                for (int j = 0; j < n; j++) free(names[j]);
                free(names);
                mh_video_free(out);
                return -1;
            }
            mh_image_free(&img);
            if (append_frame(out, keep, &fitted, (double)idx, err, errcap) != 0) {
                mh_image_free(&fitted);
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

    struct stat fst;
    if (stat(path, &fst) == 0 && fst.st_size > (off_t)VL_AVI_MAX_BYTES) {
        snprintf(err, errcap, "%s: video file is larger than %u MiB", path,
                 VL_AVI_MAX_BYTES / (1024u * 1024u));
        return -1;
    }
    size_t len = 0;
    char *buf = mh_read_file(path, &len);
    if (!buf) {
        snprintf(err, errcap, "%s: cannot read the video file", path);
        return -1;
    }
    if (len >= 9 && memcmp(buf, "YUV4MPEG2", 9) == 0) {
        FILE *f = fopen(path, "rb");
        if (!f) {
            free(buf);
            snprintf(err, errcap, "%s: cannot read the video file", path);
            return -1;
        }
        /* header is the first line; buf already holds it */
        const char *nl = memchr(buf, '\n', len);
        size_t hl = nl ? (size_t)(nl - buf) : len;
        char hdr[512];
        if (hl >= sizeof hdr) {
            fclose(f);
            free(buf);
            snprintf(err, errcap, "%s: Y4M header is too long", path);
            return -1;
        }
        memcpy(hdr, buf, hl);
        hdr[hl] = 0;
        fseek(f, (long)(hl + (nl ? 1 : 0)), SEEK_SET);
        int rc = load_y4m(path, f, hdr, hl, opts, cap, out, err, errcap);
        fclose(f);
        free(buf);
        return rc;
    }
    if (is_avi((const unsigned char *)buf, len)) {
        int rc = load_avi_frames(path, (const unsigned char *)buf, len, opts,
                                 cap, out, err, errcap);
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
    mh_image img;
    memset(&img, 0, sizeof img);
    if (mh_image_load(path, &img, err, errcap) != 0) {
        free(out->frames);
        out->frames = NULL;
        return -1;
    }
    out->src_w = img.w;
    out->src_h = img.h;
    int tw = img.w, th = img.h;
    target_for(opts, img.w, img.h, &tw, &th);
    if (tw != img.w || th != img.h) {
        mh_image fitted;
        if (shrink_frame(&img, tw, th, &fitted, err, errcap) != 0) {
            mh_image_free(&img);
            free(out->frames);
            out->frames = NULL;
            return -1;
        }
        mh_image_free(&img);
        out->frames[0] = fitted;
    } else {
        out->frames[0] = img;
    }
    out->n_frames = 1;
    out->times = calloc(1, sizeof(double));
    return 0;
}

int mh_video_load(const char *path, mh_video *out, char *err, size_t errcap)
{
    return mh_video_load_ex(path, NULL, out, err, errcap);
}
