/* image.c - image files in, RGB floats out, for the vision encoder.
 *
 * Four readers live here, one per format, and they share one rule: every size
 * and offset that comes out of the file is checked before it is used, and a bad
 * file says what is wrong in simple words. No library is used:
 *   - PNG gets its own inflate (RFC 1951), because the deflate stream is the
 *     only hard part of the format.
 *   - JPEG decodes baseline and progressive scans and runs its own 8x8 IDCT.
 *   - BMP and PPM/PGM are simple enough to read in a few lines each.
 * Alpha is dropped and the colour is composited over white, so a cut-out
 * picture reads the way it looks on a white page.
 */
#include "image/image.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/core.h"

/* A picture larger than this is not a picture for a prompt. The limit keeps
 * the float buffer (12 bytes per pixel) below about 400 MiB. */
#define IMG_MAX_SIDE   32768
#define IMG_MAX_PIXELS (32u * 1024u * 1024u)

static int ifail(char *err, size_t cap, const char *fmt, ...)
{
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static int img_alloc(mh_image *img, int w, int h, char *err, size_t cap)
{
    if (w <= 0 || h <= 0 || w > IMG_MAX_SIDE || h > IMG_MAX_SIDE)
        return ifail(err, cap, "image size %dx%d is not supported", w, h);
    if ((uint64_t)w * (uint64_t)h > (uint64_t)IMG_MAX_PIXELS)
        return ifail(err, cap, "image of %dx%d has too many pixels", w, h);
    img->w = w;
    img->h = h;
    img->rgb = mh_alloc(sizeof(float) * 3u * (size_t)w * (size_t)h);
    if (!img->rgb) {
        img->w = img->h = 0;
        return ifail(err, cap, "out of memory for a %dx%d image", w, h);
    }
    return 0;
}

void mh_image_free(mh_image *img)
{
    if (!img) return;
    mh_free(img->rgb);
    img->rgb = NULL;
    img->w = img->h = 0;
}

const char *mh_image_formats(void) { return "png, jpeg, bmp, ppm, pgm"; }

/* --- deflate (RFC 1951): the stream inside every PNG ---------------------- */

typedef struct {
    const unsigned char *in;
    size_t n, pos;
    uint32_t bits;
    int nbits;
    unsigned char *out;
    size_t cap, len;
} inflate_t;

typedef struct {
    unsigned short count[17];
    unsigned short symbol[288];
} ihuff;

/* deflate fills each byte from its least significant bit up, so the bits come
 * out that way too. A Huffman code still arrives most significant bit first,
 * because the decoder builds it in the order the bits arrive. */
static int ibits(inflate_t *s, int n, uint32_t *v)
{
    while (s->nbits < n) {
        if (s->pos >= s->n) return -1;
        s->bits |= (uint32_t)s->in[s->pos++] << s->nbits;
        s->nbits += 8;
    }
    *v = s->bits & ((1u << n) - 1u);
    s->bits >>= n;
    s->nbits -= n;
    return 0;
}

/* puff-style canonical table: count per length, then the symbols in order */
static int ihuff_build(ihuff *h, const unsigned char *len, int n)
{
    unsigned short offs[17];
    int left = 1;
    memset(h, 0, sizeof *h);
    for (int i = 0; i < n; i++) {
        if (len[i] > 15) return -1;
        h->count[len[i]]++;
    }
    h->count[0] = 0;
    for (int l = 1; l <= 15; l++) {
        left <<= 1;
        left -= h->count[l];
        if (left < 0) return -1;
    }
    offs[1] = 0;
    for (int l = 1; l < 15; l++) offs[l + 1] = (unsigned short)(offs[l] + h->count[l]);
    for (int i = 0; i < n; i++)
        if (len[i]) h->symbol[offs[len[i]]++] = (unsigned short)i;
    return 0;
}

static int ihuff_dec(inflate_t *s, const ihuff *h)
{
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        uint32_t b;
        if (ibits(s, 1, &b) != 0) return -1;
        code |= (int)b;
        const int count = h->count[len];
        if (code - count < first) return h->symbol[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return -1;
}

static const unsigned short inf_len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const unsigned char inf_len_extra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const unsigned short inf_dist_base[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const unsigned char inf_dist_extra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

static int inf_codes(inflate_t *s, const ihuff *lit, const ihuff *dist)
{
    for (;;) {
        int sym = ihuff_dec(s, lit);
        if (sym < 0) return -1;
        if (sym < 256) {
            if (s->len >= s->cap) return -1;
            s->out[s->len++] = (unsigned char)sym;
            continue;
        }
        if (sym == 256) return 0;
        sym -= 257;
        if (sym >= 29) return -1;
        uint32_t extra;
        if (ibits(s, inf_len_extra[sym], &extra) != 0) return -1;
        const size_t len = (size_t)inf_len_base[sym] + extra;
        const int ds = ihuff_dec(s, dist);
        if (ds < 0 || ds >= 30) return -1;
        if (ibits(s, inf_dist_extra[ds], &extra) != 0) return -1;
        const size_t off = (size_t)inf_dist_base[ds] + extra;
        if (off == 0 || off > s->len || len > s->cap - s->len) return -1;
        for (size_t i = 0; i < len; i++, s->len++) s->out[s->len] = s->out[s->len - off];
    }
}

static int inf_dynamic(inflate_t *s, ihuff *lit, ihuff *dist)
{
    static const unsigned char ord[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    uint32_t hlit = 0, hdist = 0, hclen = 0, v = 0;
    if (ibits(s, 5, &hlit) || ibits(s, 5, &hdist) || ibits(s, 4, &hclen)) return -1;
    hlit += 257;
    hdist += 1;
    hclen += 4;
    unsigned char lens[320];
    memset(lens, 0, sizeof lens);
    for (uint32_t i = 0; i < hclen; i++) {
        if (ibits(s, 3, &v)) return -1;
        lens[ord[i]] = (unsigned char)v;
    }
    ihuff cl;
    if (ihuff_build(&cl, lens, 19) != 0) return -1;
    memset(lens, 0, sizeof lens);
    uint32_t i = 0;
    while (i < hlit + hdist) {
        const int sym = ihuff_dec(s, &cl);
        if (sym < 0) return -1;
        if (sym < 16) {
            lens[i++] = (unsigned char)sym;
            continue;
        }
        uint32_t rep = 0, val = 0;
        if (sym == 16) {
            if (i == 0) return -1;
            val = lens[i - 1];
            if (ibits(s, 2, &rep)) return -1;
            rep += 3;
        } else if (sym == 17) {
            if (ibits(s, 3, &rep)) return -1;
            rep += 3;
        } else {
            if (ibits(s, 7, &rep)) return -1;
            rep += 11;
        }
        if (i + rep > hlit + hdist) return -1;
        for (uint32_t k = 0; k < rep; k++) lens[i++] = (unsigned char)val;
    }
    if (lens[256] == 0) return -1;   /* no end-of-block code */
    if (ihuff_build(lit, lens, (int)hlit) != 0) return -1;
    if (ihuff_build(dist, lens + hlit, (int)hdist) != 0) return -1;
    return 0;
}

/* zlib stream: two header bytes, deflate blocks, adler32 (not checked) */
static int inflate_run(inflate_t *s)
{
    if (s->n < 2) return -1;
    const unsigned cmf = s->in[0], flg = s->in[1];
    if ((cmf & 0x0F) != 8 || ((cmf << 8) + flg) % 31 != 0) return -1;
    if (flg & 0x20) return -1;   /* a preset dictionary is not allowed in PNG */
    s->pos = 2;
    int final = 0;
    while (!final) {
        uint32_t btype = 0;
        if (ibits(s, 1, &btype)) return -1;
        final = (int)btype;
        if (ibits(s, 2, &btype)) return -1;
        if (btype == 0) {
            s->nbits = 0;   /* the padding bits of the last byte are dropped */
            if (s->pos + 4 > s->n) return -1;
            const unsigned len = (unsigned)s->in[s->pos] | ((unsigned)s->in[s->pos + 1] << 8);
            const unsigned nlen = (unsigned)s->in[s->pos + 2] | ((unsigned)s->in[s->pos + 3] << 8);
            s->pos += 4;
            if ((len ^ 0xFFFFu) != nlen) return -1;
            if (len > s->n - s->pos || len > s->cap - s->len) return -1;
            memcpy(s->out + s->len, s->in + s->pos, len);
            s->len += len;
            s->pos += len;
            continue;
        }
        ihuff lit, dist;
        if (btype == 1) {
            unsigned char lens[288];
            for (int i = 0; i < 288; i++) lens[i] = (unsigned char)(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
            if (ihuff_build(&lit, lens, 288) != 0) return -1;
            for (int i = 0; i < 30; i++) lens[i] = 5;
            if (ihuff_build(&dist, lens, 30) != 0) return -1;
        } else if (btype == 2) {
            if (inf_dynamic(s, &lit, &dist) != 0) return -1;
        } else {
            return -1;
        }
        if (inf_codes(s, &lit, &dist) != 0) return -1;
    }
    return 0;
}

/* --- PNG ------------------------------------------------------------------- */

typedef struct {
    unsigned w, h;
    int depth, ctype, interlace;
} png_head;

static int png_channels(int ctype)
{
    switch (ctype) {
    case 0: return 1;   /* gray */
    case 2: return 3;   /* rgb */
    case 3: return 1;   /* palette index */
    case 4: return 2;   /* gray + alpha */
    case 6: return 4;   /* rgba */
    default: return 0;
    }
}

static void png_pass_dims(const png_head *ph, int pass, int *pw, int *phh)
{
    static const int xs[7] = { 0, 4, 0, 2, 0, 1, 0 };
    static const int ys[7] = { 0, 0, 4, 0, 2, 0, 1 };
    static const int xd[7] = { 8, 8, 4, 4, 2, 2, 1 };
    static const int yd[7] = { 8, 8, 8, 4, 4, 2, 2 };
    if (pass < 0) {
        *pw = (int)ph->w;
        *phh = (int)ph->h;
        return;
    }
    *pw = ph->w > (unsigned)xs[pass] ? (int)((ph->w - (unsigned)xs[pass] + (unsigned)xd[pass] - 1) / (unsigned)xd[pass]) : 0;
    *phh = ph->h > (unsigned)ys[pass] ? (int)((ph->h - (unsigned)ys[pass] + (unsigned)yd[pass] - 1) / (unsigned)yd[pass]) : 0;
}

static size_t png_row_bytes(int w, int depth, int ch)
{
    return ((size_t)w * (size_t)depth * (size_t)ch + 7u) / 8u;
}

static int png_paeth(int a, int b, int c)
{
    const int p = a + b - c;
    const int pa = p > a ? p - a : a - p;
    const int pb = p > b ? p - b : b - p;
    const int pc = p > c ? p - c : c - p;
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}

/* undo the row filters of one pass, in place */
static int png_unfilter(unsigned char *raw, size_t total, int w, int h, int depth, int ch)
{
    const size_t rb = png_row_bytes(w, depth, ch);
    const size_t bpp = (size_t)(depth >= 8 ? depth / 8 : 1) * (size_t)ch;
    size_t off = 0;
    const unsigned char *prev = NULL;
    for (int y = 0; y < h; y++) {
        if (off + 1 + rb > total) return -1;
        const int f = raw[off];
        unsigned char *row = raw + off + 1;
        switch (f) {
        case 0:
            break;
        case 1:
            for (size_t i = bpp; i < rb; i++) row[i] = (unsigned char)(row[i] + row[i - bpp]);
            break;
        case 2:
            if (prev) for (size_t i = 0; i < rb; i++) row[i] = (unsigned char)(row[i] + prev[i]);
            break;
        case 3:
            for (size_t i = 0; i < rb; i++) {
                const int a = i >= bpp ? row[i - bpp] : 0;
                const int b = prev ? prev[i] : 0;
                row[i] = (unsigned char)(row[i] + ((a + b) >> 1));
            }
            break;
        case 4:
            for (size_t i = 0; i < rb; i++) {
                const int a = i >= bpp ? row[i - bpp] : 0;
                const int b = prev ? prev[i] : 0;
                const int c = (i >= bpp && prev) ? prev[i - bpp] : 0;
                row[i] = (unsigned char)(row[i] + png_paeth(a, b, c));
            }
            break;
        default:
            return -1;
        }
        prev = row;
        off += 1 + rb;
    }
    return off == total ? 0 : -1;
}

static unsigned png_sample(const unsigned char *row, int idx, int depth)
{
    if (depth == 8) return row[idx];
    if (depth == 16) return ((unsigned)row[2 * idx] << 8) | row[2 * idx + 1];
    const int per = 8 / depth;
    const unsigned v = row[idx / per];
    const int shift = 8 - depth * (idx % per + 1);
    return (v >> (unsigned)shift) & ((1u << depth) - 1u);
}

static void png_pixel(const png_head *ph, const unsigned char *row, int col,
                      const unsigned char *pal, int paln, float *out)
{
    const int ch = png_channels(ph->ctype);
    const unsigned maxv = (unsigned)((1u << ph->depth) - 1u);
    float r = 0, g = 0, b = 0, a = 1.0f;
    if (ph->ctype == 3) {
        unsigned idx = png_sample(row, col, ph->depth);
        if ((int)idx >= paln) idx = 0;
        r = (float)pal[idx * 3] / 255.0f;
        g = (float)pal[idx * 3 + 1] / 255.0f;
        b = (float)pal[idx * 3 + 2] / 255.0f;
    } else if (ph->ctype == 0 || ph->ctype == 4) {
        r = g = b = (float)png_sample(row, col * ch, ph->depth) / (float)maxv;
        if (ch == 2) a = (float)png_sample(row, col * ch + 1, ph->depth) / (float)maxv;
    } else if (ph->ctype == 2) {
        r = (float)png_sample(row, col * ch + 0, ph->depth) / (float)maxv;
        g = (float)png_sample(row, col * ch + 1, ph->depth) / (float)maxv;
        b = (float)png_sample(row, col * ch + 2, ph->depth) / (float)maxv;
    } else {
        r = (float)png_sample(row, col * ch + 0, ph->depth) / (float)maxv;
        g = (float)png_sample(row, col * ch + 1, ph->depth) / (float)maxv;
        b = (float)png_sample(row, col * ch + 2, ph->depth) / (float)maxv;
        a = (float)png_sample(row, col * ch + 3, ph->depth) / (float)maxv;
    }
    /* alpha is dropped: the colour is laid over white, as it looks on a page */
    out[0] = r * a + (1.0f - a);
    out[1] = g * a + (1.0f - a);
    out[2] = b * a + (1.0f - a);
}

static uint32_t be32(const unsigned char *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static int png_decode(const char *path, const unsigned char *d, size_t n, mh_image *img,
                      char *err, size_t cap)
{
    png_head ph;
    memset(&ph, 0, sizeof ph);
    unsigned char pal[256 * 3];
    int paln = 0;
    int have_ihdr = 0;
    unsigned char *idat = NULL;
    size_t idat_len = 0, idat_cap = 0;
    unsigned char *rows = NULL;
    int rc = -1;

    /* every way out goes through the one label, so nothing that was taken is
     * left behind when a damaged file stops the read */
#define PNG_FAIL(...) do { ifail(err, cap, __VA_ARGS__); goto out; } while (0)

    size_t pos = 8;
    while (pos + 8 <= n) {
        const uint32_t len = be32(d + pos);
        const char *ty = (const char *)(d + pos + 4);
        pos += 8;
        if (len > 0x7FFFFFFFu || len > n - pos || n - pos - len < 4)
            PNG_FAIL("%s: PNG chunk runs past the end of the file", path);
        const unsigned char *data = d + pos;
        if (memcmp(ty, "IHDR", 4) == 0) {
            if (len != 13) PNG_FAIL("%s: PNG header is %u bytes, not 13", path, len);
            ph.w = be32(data);
            ph.h = be32(data + 4);
            ph.depth = data[8];
            ph.ctype = data[9];
            if (data[10] != 0 || data[11] != 0)
                PNG_FAIL("%s: PNG compression or filter method is not supported", path);
            ph.interlace = data[12];
            if (ph.interlace > 1) PNG_FAIL("%s: PNG interlace method %d is not known", path, ph.interlace);
            const int ch = png_channels(ph.ctype);
            if (!ch) PNG_FAIL("%s: PNG colour type %d is not known", path, ph.ctype);
            const int ok = ph.depth == 1 || ph.depth == 2 || ph.depth == 4 ||
                           ph.depth == 8 || ph.depth == 16;
            if (!ok) PNG_FAIL("%s: PNG bit depth %d is not known", path, ph.depth);
            if (ph.depth < 8 && ph.ctype != 0 && ph.ctype != 3)
                PNG_FAIL("%s: PNG colour type %d needs 8 or 16 bit samples", path, ph.ctype);
            if (ph.depth == 16 && ph.ctype == 3)
                PNG_FAIL("%s: PNG palette with 16 bit samples is not valid", path);
            have_ihdr = 1;
        } else if (memcmp(ty, "PLTE", 4) == 0) {
            if (len % 3 || len > sizeof pal)
                PNG_FAIL("%s: PNG palette is %u bytes, not a list of colours", path, len);
            memcpy(pal, data, len);
            paln = (int)(len / 3);
        } else if (memcmp(ty, "IDAT", 4) == 0) {
            if (!have_ihdr) PNG_FAIL("%s: PNG data comes before the header", path);
            if (idat_len + len > idat_cap) {
                size_t want = idat_cap ? idat_cap : (size_t)1 << 16;
                while (want < idat_len + len) {
                    if (want > ((size_t)1 << 30)) PNG_FAIL("%s: PNG data is too big", path);
                    want *= 2;
                }
                unsigned char *nb = mh_alloc(want);
                if (!nb) PNG_FAIL("%s: out of memory for the PNG data", path);
                if (idat) {
                    memcpy(nb, idat, idat_len);
                    mh_free(idat);
                }
                idat = nb;
                idat_cap = want;
            }
            /* an empty chunk leaves idat at NULL, and NULL plus zero is still a
             * null pointer, so copy only when a byte is there to copy */
            if (len) {
                memcpy(idat + idat_len, data, len);
                idat_len += len;
            }
        } else if (memcmp(ty, "IEND", 4) == 0) {
            break;
        }
        pos += len + 4;   /* the chunk data and its CRC */
    }

    if (!have_ihdr) PNG_FAIL("%s: PNG has no header chunk", path);
    if (!idat_len) PNG_FAIL("%s: PNG has no image data", path);
    if (ph.ctype == 3 && !paln) PNG_FAIL("%s: PNG palette image has no palette", path);
    if (img_alloc(img, (int)ph.w, (int)ph.h, err, cap) != 0) goto out;

    /* the exact size of the filtered rows, pass by pass */
    size_t raw = 0;
    const int ch = png_channels(ph.ctype);
    const int passes = ph.interlace ? 7 : 1;
    for (int p = 0; p < passes; p++) {
        int pw, phh;
        png_pass_dims(&ph, ph.interlace ? p : -1, &pw, &phh);
        if (pw <= 0 || phh <= 0) continue;
        raw += (size_t)phh * (png_row_bytes(pw, ph.depth, ch) + 1);
        if (raw > (size_t)1 << 31) PNG_FAIL("%s: PNG image is too big", path);
    }
    rows = mh_alloc(raw ? raw : 1);
    if (!rows) PNG_FAIL("%s: out of memory for the PNG rows", path);

    inflate_t inf;
    memset(&inf, 0, sizeof inf);
    inf.in = idat;
    inf.n = idat_len;
    inf.out = rows;
    inf.cap = raw;
    if (inflate_run(&inf) != 0) PNG_FAIL("%s: PNG image data is damaged", path);
    if (inf.len != raw)
        PNG_FAIL("%s: PNG has %zu bytes of rows, but the size says %zu", path, inf.len, raw);

    /* every pass is filtered on its own, then its pixels go to their place */
    size_t off = 0;
    for (int p = 0; p < passes; p++) {
        int pw, phh;
        png_pass_dims(&ph, ph.interlace ? p : -1, &pw, &phh);
        if (pw <= 0 || phh <= 0) continue;
        const size_t rb = png_row_bytes(pw, ph.depth, ch);
        const size_t size = (size_t)phh * (rb + 1);
        if (png_unfilter(rows + off, size, pw, phh, ph.depth, ch) != 0)
            PNG_FAIL("%s: PNG row filter %d is not valid", path, (int)rows[off]);
        static const int xs[7] = { 0, 4, 0, 2, 0, 1, 0 };
        static const int ys[7] = { 0, 0, 4, 0, 2, 0, 1 };
        static const int xd[7] = { 8, 8, 4, 4, 2, 2, 1 };
        static const int yd[7] = { 8, 8, 8, 4, 4, 2, 2 };
        for (int y = 0; y < phh; y++) {
            const unsigned char *row = rows + off + (size_t)y * (rb + 1) + 1;
            for (int x = 0; x < pw; x++) {
                const int dx = ph.interlace ? xs[p] + x * xd[p] : x;
                const int dy = ph.interlace ? ys[p] + y * yd[p] : y;
                png_pixel(&ph, row, x, pal, paln,
                          img->rgb + ((size_t)dy * (size_t)img->w + (size_t)dx) * 3);
            }
        }
        off += size;
    }
    rc = 0;
out:
#undef PNG_FAIL
    if (rc != 0) mh_image_free(img);
    mh_free(rows);
    mh_free(idat);
    return rc;
}

/* --- JPEG ------------------------------------------------------------------ */

typedef struct {
    int count[17];
    int symbol[256];
    int n;
    int ok;
} jhuff;

typedef struct {
    int id, hs, vs, tq, td, ta;
    int bw, bh;      /* blocks the picture itself needs */
    int pwb, phb;    /* blocks the MCU grid covers: the last MCU may overhang */
    int32_t *coef;   /* pwb*phb blocks of 64, natural order */
    int pred;
} jcomp;

typedef struct {
    const unsigned char *d;
    size_t n, pos;
    int w, h, precision, prog, ncomp;
    int restart_int;
    int max_h, max_v, mcu_x, mcu_y;
    jcomp c[4];
    uint16_t qt[4][64];
    int qt_ok[4];
    jhuff dc[4], ac[4];
    int adobe, adobe_transform;
    uint32_t bits;
    int nbits;
    int eobrun;
    int marker;
    size_t marker_at;
} jdec;

static const unsigned char jzz[64] = {
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

/* one byte of entropy data: 0xFF00 is a data byte, a marker stops the scan */
static int jb_fill(jdec *d)
{
    if (d->pos >= d->n) return -1;
    const unsigned b = d->d[d->pos++];
    if (b != 0xFF) return (int)b;
    const size_t at = d->pos - 1;
    while (d->pos < d->n && d->d[d->pos] == 0xFF) d->pos++;
    if (d->pos >= d->n) return -1;
    const unsigned m = d->d[d->pos++];
    if (m == 0) return 0xFF;
    d->marker = (int)m;
    d->marker_at = at;
    return -2;
}

static int jb_bit(jdec *d)
{
    if (d->nbits == 0) {
        const int b = jb_fill(d);
        if (b < 0) return -1;
        d->bits = (uint32_t)b;
        d->nbits = 8;
    }
    d->nbits--;
    return (int)((d->bits >> d->nbits) & 1u);
}

static int jb_bits(jdec *d, int n, int *out)
{
    int v = 0;
    for (int i = 0; i < n; i++) {
        const int b = jb_bit(d);
        if (b < 0) return -1;
        v = (v << 1) | b;
    }
    *out = v;
    return 0;
}

static int jh_decode(jdec *d, const jhuff *h)
{
    int code = 0, first = 0, index = 0;
    if (!h->ok) return -1;
    for (int len = 1; len <= 16; len++) {
        const int b = jb_bit(d);
        if (b < 0) return -1;
        code |= b;
        const int count = h->count[len];
        if (code - count < first) {
            const int k = index + (code - first);
            return k >= 0 && k < h->n ? h->symbol[k] : -1;
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return -1;
}

/* bits holds the 16 counts of the file, one per code length: bits[0] is the
 * count for length 1 */
static int jh_build(jhuff *h, const unsigned char *bits, const unsigned char *vals, int nvals)
{
    int total = 0, left = 1;
    memset(h, 0, sizeof *h);
    for (int i = 1; i <= 16; i++) {
        h->count[i] = bits[i - 1];
        total += bits[i - 1];
    }
    if (total > nvals || total > 256) return -1;
    for (int i = 0; i < total; i++) h->symbol[i] = vals[i];
    h->n = total;
    for (int len = 1; len <= 16; len++) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return -1;
    }
    h->ok = total > 0;
    return 0;
}

static int jextend(int v, int n)
{
    if (n <= 0) return 0;
    return v < (1 << (n - 1)) ? v - (1 << n) + 1 : v;
}

static int jrestart(jdec *d)
{
    d->nbits = 0;   /* the encoder pads to the byte boundary before the marker */
    for (;;) {
        if (d->pos >= d->n) return -1;
        if (d->d[d->pos] == 0xFF) {
            size_t p = d->pos + 1;
            while (p < d->n && d->d[p] == 0xFF) p++;
            if (p >= d->n) return -1;
            const int m = d->d[p];
            d->pos = p + 1;
            if (m >= 0xD0 && m <= 0xD7) break;
            if (m == 0) continue;
            return -1;
        }
        d->pos++;
    }
    for (int i = 0; i < d->ncomp; i++) d->c[i].pred = 0;
    d->eobrun = 0;
    d->marker = -1;
    return 0;
}

static int jblk_seq(jdec *d, int32_t *blk, const jhuff *hdc, const jhuff *hac, int *pred)
{
    int s = jh_decode(d, hdc);
    if (s < 0 || s > 15) return -1;
    int diff = 0;
    if (s) {
        int v;
        if (jb_bits(d, s, &v) != 0) return -1;
        diff = jextend(v, s);
    }
    *pred += diff;
    blk[0] = *pred;
    int k = 1;
    while (k < 64) {
        const int rs = jh_decode(d, hac);
        if (rs < 0) return -1;
        const int r = rs >> 4, sz = rs & 15;
        if (sz == 0) {
            if (r == 15) {
                k += 16;
                continue;
            }
            break;
        }
        k += r;
        if (k > 63) break;
        int v;
        if (jb_bits(d, sz, &v) != 0) return -1;
        blk[jzz[k]] = jextend(v, sz);
        k++;
    }
    return 0;
}

static int jblk_dc_first(jdec *d, int32_t *blk, const jhuff *hdc, int *pred, int al)
{
    const int s = jh_decode(d, hdc);
    if (s < 0 || s > 15) return -1;
    int diff = 0;
    if (s) {
        int v;
        if (jb_bits(d, s, &v) != 0) return -1;
        diff = jextend(v, s);
    }
    *pred += diff;
    blk[0] = *pred * (1 << al);   /* a multiply, so a negative value is defined */
    return 0;
}

static int jblk_dc_refine(jdec *d, int32_t *blk, int al)
{
    const int b = jb_bit(d);
    if (b < 0) return -1;
    if (b) blk[0] |= 1 << al;
    return 0;
}

static int jblk_ac_first(jdec *d, int32_t *blk, const jhuff *hac, int ss, int se, int al)
{
    if (d->eobrun > 0) {
        d->eobrun--;
        return 0;
    }
    for (int k = ss; k <= se; k++) {
        const int rs = jh_decode(d, hac);
        if (rs < 0) return -1;
        const int r = rs >> 4, s = rs & 15;
        if (s == 0) {
            if (r < 15) {
                int v = 0;
                if (jb_bits(d, r, &v) != 0) return -1;
                d->eobrun = (1 << r) + v - 1;
                return 0;
            }
            k += 15;
            continue;
        }
        k += r;
        if (k > se) return -1;
        int v;
        if (jb_bits(d, s, &v) != 0) return -1;
        blk[jzz[k]] = jextend(v, s) * (1 << al);
    }
    return 0;
}

static int jblk_ac_refine(jdec *d, int32_t *blk, const jhuff *hac, int ss, int se, int al)
{
    const int p1 = 1 << al, m1 = -(1 << al);
    int k = ss;
    if (d->eobrun == 0) {
        while (k <= se) {
            const int rs = jh_decode(d, hac);
            if (rs < 0) return -1;
            int r = rs >> 4;
            const int s = rs & 15;
            int newval = 0, broke = 0;
            if (s) {
                if (s != 1) return -1;
                const int b = jb_bit(d);
                if (b < 0) return -1;
                newval = b ? p1 : m1;
            } else if (r != 15) {
                int v = 0;
                if (r && jb_bits(d, r, &v) != 0) return -1;
                d->eobrun = (1 << r) + v;
                break;
            }
            while (k <= se) {
                int32_t *c = &blk[jzz[k]];
                if (*c != 0) {
                    const int b = jb_bit(d);
                    if (b < 0) return -1;
                    if (b && (*c & p1) == 0) *c += *c >= 0 ? p1 : m1;
                } else {
                    if (r == 0) {
                        broke = 1;
                        break;
                    }
                    r--;
                }
                k++;
            }
            if (newval) {
                if (k <= se) {
                    blk[jzz[k]] = newval;
                    k++;
                }
            } else if (broke) {
                k++;
            }
        }
    }
    if (d->eobrun > 0) {
        for (; k <= se; k++) {
            int32_t *c = &blk[jzz[k]];
            if (*c != 0) {
                const int b = jb_bit(d);
                if (b < 0) return -1;
                if (b && (*c & p1) == 0) *c += *c >= 0 ? p1 : m1;
            }
        }
        d->eobrun--;
    }
    return 0;
}

static int32_t *jblock_at(jdec *d, int ci, int row, int col)
{
    const jcomp *c = &d->c[ci];
    if (row < 0 || col < 0 || row >= c->phb || col >= c->pwb) return NULL;
    return c->coef + ((size_t)row * (size_t)c->pwb + (size_t)col) * 64;
}

static int jscan(jdec *d, int ns, const int *cidx, const int *td, const int *ta,
                 int ss, int se, int ah, int al)
{
    const int interleaved = ns > 1;
    const int total = interleaved ? d->mcu_x * d->mcu_y
                                  : d->c[cidx[0]].bw * d->c[cidx[0]].bh;
    int mcus = 0;
    for (int i = 0; i < d->ncomp; i++) d->c[i].pred = 0;
    d->eobrun = 0;
    d->marker = -1;
    /* the bits left in the last byte of the scan before this one are padding */
    d->nbits = 0;
    d->bits = 0;

    for (int m = 0; m < total; m++) {
        if (d->restart_int > 0 && m && m % d->restart_int == 0) {
            if (jrestart(d) != 0) return -1;
        }
        if (interleaved) {
            const int mx = m % d->mcu_x, my = m / d->mcu_x;
            for (int s = 0; s < ns; s++) {
                const int ci = cidx[s];
                const jcomp *c = &d->c[ci];
                const jhuff *hdc = &d->dc[td[s]], *hac = &d->ac[ta[s]];
                if (!hdc->ok || (ss > 0 && !hac->ok)) return -1;
                for (int v = 0; v < c->vs; v++) {
                    for (int h = 0; h < c->hs; h++) {
                        int32_t *blk = jblock_at(d, ci, my * c->vs + v, mx * c->hs + h);
                        if (!blk) return -1;
                        int rc;
                        if (!d->prog) rc = jblk_seq(d, blk, hdc, hac, &d->c[ci].pred);
                        else if (ss == 0) rc = ah ? jblk_dc_refine(d, blk, al)
                                                  : jblk_dc_first(d, blk, hdc, &d->c[ci].pred, al);
                        else rc = ah ? jblk_ac_refine(d, blk, hac, ss, se, al)
                                     : jblk_ac_first(d, blk, hac, ss, se, al);
                        if (rc != 0) {
                            if (d->marker > 0) goto done;
                            return -1;
                        }
                    }
                }
            }
        } else {
            const int ci = cidx[0];
            const jcomp *c = &d->c[ci];
            const jhuff *hdc = &d->dc[td[0]], *hac = &d->ac[ta[0]];
            if (!hdc->ok || (ss > 0 && !hac->ok)) return -1;
            int32_t *blk = jblock_at(d, ci, m / c->bw, m % c->bw);
            if (!blk) return -1;
            int rc;
            if (!d->prog) rc = jblk_seq(d, blk, hdc, hac, &d->c[ci].pred);
            else if (ss == 0) rc = ah ? jblk_dc_refine(d, blk, al)
                                      : jblk_dc_first(d, blk, hdc, &d->c[ci].pred, al);
            else rc = ah ? jblk_ac_refine(d, blk, hac, ss, se, al)
                         : jblk_ac_first(d, blk, hac, ss, se, al);
            if (rc != 0) {
                if (d->marker > 0) goto done;
                return -1;
            }
        }
        mcus++;
    }
done:
    return 0;
}

static int jseg_len(const unsigned char *d, size_t n, size_t pos, int *out)
{
    if (pos + 2 > n) return -1;
    const int len = ((int)d[pos] << 8) | d[pos + 1];
    if (len < 2 || (size_t)len > n - pos) return -1;
    *out = len;
    return 0;
}

static const char *jfmt_name(int marker)
{
    switch (marker) {
    case 0xC0: return "baseline";
    case 0xC1: return "extended sequential";
    case 0xC2: return "progressive";
    case 0xC3: return "lossless";
    default: return "unknown";
    }
}

static int jpeg_decode(const char *path, const unsigned char *d, size_t n, mh_image *img,
                       char *err, size_t cap)
{
    jdec *jd = mh_alloc(sizeof *jd);
    if (!jd) return ifail(err, cap, "%s: out of memory", path);
    memset(jd, 0, sizeof *jd);
    jd->d = d;
    jd->n = n;
    jd->pos = 2;
    jd->marker = -1;
    int rc = -1, have_sof = 0, seen_eoi = 0;
    unsigned char *plane[4] = { NULL, NULL, NULL, NULL };

    while (!seen_eoi && jd->pos < n) {
        /* between segments the file holds whole markers, but a few encoders
         * leave junk there; skip bytes until the next 0xFF */
        if (d[jd->pos] != 0xFF) {
            jd->pos++;
            continue;
        }
        size_t p = jd->pos;
        while (p < n && d[p] == 0xFF) p++;
        if (p >= n) break;
        const int m = d[p];
        jd->pos = p + 1;
        if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
        if (m == 0xD9) {
            seen_eoi = 1;
            break;
        }
        int len = 0;
        if (jseg_len(d, n, jd->pos, &len) != 0) {
            ifail(err, cap, "%s: JPEG segment %02X is truncated", path, m);
            goto out;
        }
        const unsigned char *seg = d + jd->pos + 2;
        const int slen = len - 2;
        jd->pos += (size_t)len;

        if (m == 0xDB) {
            for (int i = 0; i < slen; ) {
                if (i + 1 > slen) goto badseg;
                const int pq = seg[i] >> 4, tq = seg[i] & 15;
                i++;
                if (tq > 3 || pq > 1) goto badseg;
                const int need = 64 * (pq ? 2 : 1);
                if (i + need > slen) goto badseg;
                for (int k = 0; k < 64; k++) {
                    const int v = pq ? ((seg[i + 2 * k] << 8) | seg[i + 2 * k + 1]) : seg[i + k];
                    jd->qt[tq][jzz[k]] = (uint16_t)v;
                }
                jd->qt_ok[tq] = 1;
                i += need;
            }
        } else if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            if (have_sof) {
                ifail(err, cap, "%s: JPEG has more than one frame header", path);
                goto out;
            }
            if (m != 0xC0 && m != 0xC1 && m != 0xC2) {
                ifail(err, cap, "%s: JPEG is %s (%s), which is not supported",
                      path, jfmt_name(m), m == 0xC3 ? "lossless" : "not baseline or progressive");
                goto out;
            }
            if (slen < 6) goto badseg;
            jd->precision = seg[0];
            jd->h = (seg[1] << 8) | seg[2];
            jd->w = (seg[3] << 8) | seg[4];
            jd->ncomp = seg[5];
            jd->prog = m == 0xC2;
            /* four planes are all the reader has: a bad count stops here, and
             * the buffer of components is left empty for the cleanup below */
            if (jd->ncomp < 1 || jd->ncomp > 4) {
                jd->ncomp = 0;
                ifail(err, cap, "%s: JPEG says it has %d colour channels", path, seg[5]);
                goto out;
            }
            if (jd->precision != 8) {
                ifail(err, cap, "%s: JPEG has %d bit samples; only 8 bit is supported", path, jd->precision);
                goto out;
            }
            if (jd->w <= 0 || jd->h <= 0 || jd->w > IMG_MAX_SIDE || jd->h > IMG_MAX_SIDE) {
                ifail(err, cap, "%s: JPEG size %dx%d is not supported", path, jd->w, jd->h);
                goto out;
            }
            /* the same pixel limit as a PNG or a BMP, before any coefficient
             * buffer is made: 64 Int32 per block is 256 bytes, so the block
             * count alone allowed a 16 GiB allocation */
            if ((uint64_t)jd->w * (uint64_t)jd->h > (uint64_t)IMG_MAX_PIXELS) {
                ifail(err, cap, "%s: JPEG image of %dx%d has too many pixels",
                      path, jd->w, jd->h);
                goto out;
            }
            if (jd->ncomp < 1 || jd->ncomp > 4) goto badseg;
            if (slen < 6 + jd->ncomp * 3) goto badseg;
            jd->max_h = jd->max_v = 1;
            for (int i = 0; i < jd->ncomp; i++) {
                const unsigned char *q = seg + 6 + i * 3;
                jd->c[i].id = q[0];
                jd->c[i].hs = q[1] >> 4;
                jd->c[i].vs = q[1] & 15;
                jd->c[i].tq = q[2];
                jd->c[i].td = jd->c[i].ta = 0;
                if (jd->c[i].hs < 1 || jd->c[i].hs > 4 || jd->c[i].vs < 1 || jd->c[i].vs > 4 ||
                    jd->c[i].tq > 3)
                    goto badseg;
                if (jd->c[i].hs > jd->max_h) jd->max_h = jd->c[i].hs;
                if (jd->c[i].vs > jd->max_v) jd->max_v = jd->c[i].vs;
            }
            jd->mcu_x = (jd->w + jd->max_h * 8 - 1) / (jd->max_h * 8);
            jd->mcu_y = (jd->h + jd->max_v * 8 - 1) / (jd->max_v * 8);
            size_t blocks = 0;
            for (int i = 0; i < jd->ncomp; i++) {
                jcomp *c = &jd->c[i];
                c->bw = (jd->w * c->hs + jd->max_h * 8 - 1) / (jd->max_h * 8);
                c->bh = (jd->h * c->vs + jd->max_v * 8 - 1) / (jd->max_v * 8);
                /* an interleaved MCU carries hs*vs blocks of its component, so
                 * the last MCU can reach past the picture: those blocks are
                 * decoded and then dropped, as the reference decoder does */
                c->pwb = jd->mcu_x * c->hs;
                c->phb = jd->mcu_y * c->vs;
                if (c->pwb < c->bw) c->pwb = c->bw;
                if (c->phb < c->bh) c->phb = c->bh;
                blocks += (size_t)c->pwb * (size_t)c->phb;
            }
            if (blocks > (size_t)64 * 1024 * 1024) {
                ifail(err, cap, "%s: JPEG image is too big", path);
                goto out;
            }
            for (int i = 0; i < jd->ncomp; i++) {
                const size_t nb = (size_t)jd->c[i].pwb * (size_t)jd->c[i].phb * 64;
                jd->c[i].coef = mh_alloc(sizeof(int32_t) * nb);
                if (!jd->c[i].coef) {
                    ifail(err, cap, "%s: out of memory for the JPEG picture", path);
                    goto out;
                }
            }
            have_sof = 1;
        } else if (m == 0xC4) {
            for (int i = 0; i < slen; ) {
                if (i + 17 > slen) goto badseg;
                const int tc = seg[i] >> 4, th = seg[i] & 15;
                const unsigned char *bits = seg + i + 1;
                int total = 0;
                for (int k = 0; k < 16; k++) total += bits[k];
                i += 17;
                if (th > 3 || i + total > slen) goto badseg;
                jhuff *h = tc ? &jd->ac[th] : &jd->dc[th];
                if (jh_build(h, bits, seg + i, total) != 0) {
                    ifail(err, cap, "%s: JPEG Huffman table is not valid", path);
                    goto out;
                }
                i += total;
            }
        } else if (m == 0xDD) {
            if (slen < 2) goto badseg;
            jd->restart_int = (seg[0] << 8) | seg[1];
        } else if (m == 0xEE) {
            if (slen >= 12 && memcmp(seg, "Adobe", 5) == 0) {
                jd->adobe = 1;
                jd->adobe_transform = seg[11];
            }
        } else if (m == 0xDA) {
            if (!have_sof) {
                ifail(err, cap, "%s: JPEG scan comes before the frame header", path);
                goto out;
            }
            if (slen < 1) goto badseg;
            const int ns = seg[0];
            if (ns < 1 || ns > jd->ncomp || slen < 1 + ns * 2 + 3) goto badseg;
            int cidx[4], td[4], ta[4];
            for (int i = 0; i < ns; i++) {
                const int id = seg[1 + i * 2], t = seg[2 + i * 2];
                cidx[i] = -1;
                for (int k = 0; k < jd->ncomp; k++)
                    if (jd->c[k].id == id) cidx[i] = k;
                if (cidx[i] < 0) goto badseg;
                td[i] = t >> 4;
                ta[i] = t & 15;
                if (td[i] > 3 || ta[i] > 3) goto badseg;
            }
            const int ss = seg[1 + ns * 2], se = seg[2 + ns * 2];
            const int ah = seg[3 + ns * 2] >> 4, al = seg[3 + ns * 2] & 15;
            if (ss > se || se > 63 || al > 13 || ah > 13) goto badseg;
            if (!jd->prog && (ss != 0 || se != 63 || ah || al)) goto badseg;
            if (jscan(jd, ns, cidx, td, ta, ss, se, ah, al) != 0) {
                ifail(err, cap, "%s: JPEG image data is damaged", path);
                goto out;
            }
            if (jd->marker > 0 && jd->marker_at) jd->pos = jd->marker_at;
            jd->marker = -1;
        }
        continue;
badseg:
        ifail(err, cap, "%s: JPEG segment %02X is not valid", path, m);
        goto out;
    }

    if (!have_sof) {
        ifail(err, cap, "%s: JPEG has no frame header", path);
        goto out;
    }
    for (int i = 0; i < jd->ncomp; i++)
        if (!jd->qt_ok[jd->c[i].tq]) {
            ifail(err, cap, "%s: JPEG uses a quantisation table that is not in the file", path);
            goto out;
        }
    if (img_alloc(img, jd->w, jd->h, err, cap) != 0) goto out;

    /* inverse DCT tables: c[x][u] = cos((2x+1)u pi/16) / 2, with the DC scale */
    static float ct[8][8];
    static int ct_ready = 0;
    if (!ct_ready) {
        for (int x = 0; x < 8; x++)
            for (int u = 0; u < 8; u++) {
                const double cu = u == 0 ? 0.7071067811865476 : 1.0;
                ct[x][u] = (float)(cu * cos((2.0 * x + 1.0) * u * 3.141592653589793 / 16.0) / 2.0);
            }
        ct_ready = 1;
    }

    /* each component becomes a plane of samples, then the planes are combined */
    for (int ci = 0; ci < jd->ncomp; ci++) {
        const jcomp *c = &jd->c[ci];
        const int pw = c->bw * 8, phh = c->bh * 8;
        plane[ci] = mh_alloc((size_t)pw * (size_t)phh);
        if (!plane[ci]) {
            ifail(err, cap, "%s: out of memory for the JPEG planes", path);
            goto out;
        }
        for (int by = 0; by < c->bh; by++) {
            for (int bx = 0; bx < c->bw; bx++) {
                const int32_t *co = jblock_at((jdec *)jd, ci, by, bx);
                float src[64];
                for (int i = 0; i < 64; i++)
                    src[i] = (float)co[i] * (float)jd->qt[c->tq][i];
                float tmp[64], out[64];
                for (int y = 0; y < 8; y++) {
                    for (int x = 0; x < 8; x++) {
                        float s = 0.0f;
                        for (int u = 0; u < 8; u++) s += src[y * 8 + u] * ct[x][u];
                        tmp[y * 8 + x] = s;
                    }
                }
                for (int x = 0; x < 8; x++) {
                    for (int y = 0; y < 8; y++) {
                        float s = 0.0f;
                        for (int v = 0; v < 8; v++) s += tmp[v * 8 + x] * ct[y][v];
                        out[y * 8 + x] = s;
                    }
                }
                for (int y = 0; y < 8; y++)
                    for (int x = 0; x < 8; x++) {
                        int v = (int)lrintf(out[y * 8 + x] + 128.0f);
                        if (v < 0) v = 0;
                        if (v > 255) v = 255;
                        plane[ci][(size_t)(by * 8 + y) * (size_t)pw + (size_t)(bx * 8 + x)] = (unsigned char)v;
                    }
            }
        }
        /* the samples are in the plane now, so the block grid can go before
         * the next plane is made: a large picture then needs less memory */
        mh_free(jd->c[ci].coef);
        jd->c[ci].coef = NULL;
    }

    /* chroma planes can be smaller than the picture: sample them bilinearly,
     * which is what the reference decoder does at 2x and 2y */
    const int h_exp = jd->max_h, v_exp = jd->max_v;
    for (int y = 0; y < jd->h; y++) {
        for (int x = 0; x < jd->w; x++) {
            float v[4] = { 0, 0, 0, 0 };
            for (int ci = 0; ci < jd->ncomp; ci++) {
                const jcomp *c = &jd->c[ci];
                const int pw = c->bw * 8, phh = c->bh * 8;
                const int eh = h_exp / c->hs, ev = v_exp / c->vs;
                float sx = eh > 1 ? (float)(x + 0.5f) / (float)eh - 0.5f : (float)x;
                float sy = ev > 1 ? (float)(y + 0.5f) / (float)ev - 0.5f : (float)y;
                if (sx < 0) sx = 0;
                if (sy < 0) sy = 0;
                if (sx > (float)(pw - 1)) sx = (float)(pw - 1);
                if (sy > (float)(phh - 1)) sy = (float)(phh - 1);
                const int x0 = (int)sx, y0 = (int)sy;
                const int x1 = x0 + 1 < pw ? x0 + 1 : x0;
                const int y1 = y0 + 1 < phh ? y0 + 1 : y0;
                const float fx = sx - (float)x0, fy = sy - (float)y0;
                const unsigned char *q = plane[ci];
                const float a = (1.0f - fx) * (1.0f - fy) * q[(size_t)y0 * pw + x0] +
                                fx * (1.0f - fy) * q[(size_t)y0 * pw + x1] +
                                (1.0f - fx) * fy * q[(size_t)y1 * pw + x0] +
                                fx * fy * q[(size_t)y1 * pw + x1];
                v[ci] = a;
            }
            float *o = img->rgb + ((size_t)y * (size_t)jd->w + (size_t)x) * 3;
            if (jd->ncomp == 1) {
                o[0] = o[1] = o[2] = v[0] / 255.0f;
            } else if (jd->ncomp == 3 && jd->adobe && jd->adobe_transform == 0) {
                o[0] = v[0] / 255.0f;
                o[1] = v[1] / 255.0f;
                o[2] = v[2] / 255.0f;
            } else if (jd->ncomp == 3) {
                const float yy = v[0], cb = v[1] - 128.0f, cr = v[2] - 128.0f;
                o[0] = (yy + 1.402f * cr) / 255.0f;
                o[1] = (yy - 0.344136f * cb - 0.714136f * cr) / 255.0f;
                o[2] = (yy + 1.772f * cb) / 255.0f;
                for (int k = 0; k < 3; k++) {
                    if (o[k] < 0.0f) o[k] = 0.0f;
                    if (o[k] > 1.0f) o[k] = 1.0f;
                }
            } else {
                ifail(err, cap, "%s: JPEG with %d colour channels is not supported", path, jd->ncomp);
                goto out;
            }
        }
    }
    rc = 0;
out:
    for (int i = 0; i < jd->ncomp && i < 4; i++) mh_free(jd->c[i].coef);
    mh_free(plane[0]);
    mh_free(plane[1]);
    mh_free(plane[2]);
    mh_free(plane[3]);
    if (rc != 0) mh_image_free(img);
    mh_free(jd);
    return rc;
}

/* --- BMP ------------------------------------------------------------------- */

static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t le32(const unsigned char *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int bmp_decode(const char *path, const unsigned char *d, size_t n, mh_image *img,
                      char *err, size_t cap)
{
    if (n < 54) return ifail(err, cap, "%s: BMP header is truncated", path);
    const uint32_t off = le32(d + 10);
    const uint32_t hdr = le32(d + 14);
    if (hdr < 40 || hdr > n) return ifail(err, cap, "%s: BMP header size %u is not supported", path, hdr);
    const int32_t w = (int32_t)le32(d + 18);
    const int32_t hraw = (int32_t)le32(d + 22);
    const int bpp = le16(d + 28);
    const uint32_t comp = le32(d + 30);
    if (w <= 0 || hraw == 0 || hraw == INT32_MIN || hraw > IMG_MAX_SIDE || hraw < -IMG_MAX_SIDE)
        return ifail(err, cap, "%s: BMP size %dx%d is not supported", path, w, hraw);
    const int h = hraw < 0 ? -hraw : hraw;
    if (bpp != 24 && bpp != 32)
        return ifail(err, cap, "%s: BMP has %d bits per pixel; only 24 and 32 are supported", path, bpp);
    if (comp != 0 && !(comp == 3 && bpp == 32 && hdr >= 52))
        return ifail(err, cap, "%s: BMP compression %u is not supported", path, comp);
    const size_t stride = ((size_t)w * (size_t)bpp + 31u) / 32u * 4u;
    if (h > IMG_MAX_SIDE || (uint64_t)w * (uint64_t)h > IMG_MAX_PIXELS)
        return ifail(err, cap, "%s: BMP image of %dx%d is too big", path, w, h);
    if (off > n || (uint64_t)stride * (uint64_t)h > (uint64_t)(n - off))
        return ifail(err, cap, "%s: BMP pixel data runs past the end of the file", path);
    if (img_alloc(img, w, h, err, cap) != 0) return -1;

    const int top_down = hraw < 0;
    for (int y = 0; y < h; y++) {
        const int src = top_down ? y : h - 1 - y;
        const unsigned char *row = d + off + (size_t)src * stride;
        float *o = img->rgb + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; x++) {
            const int b = row[(size_t)x * (size_t)(bpp / 8) + 0];
            const int g = row[(size_t)x * (size_t)(bpp / 8) + 1];
            const int r = row[(size_t)x * (size_t)(bpp / 8) + 2];
            o[x * 3 + 0] = (float)r / 255.0f;
            o[x * 3 + 1] = (float)g / 255.0f;
            o[x * 3 + 2] = (float)b / 255.0f;
        }
    }
    return 0;
}

/* --- PPM (P6) and PGM (P5) ------------------------------------------------ */

static int pnm_token(const unsigned char *d, size_t n, size_t *pos, unsigned long *out)
{
    while (*pos < n) {
        const unsigned char c = d[*pos];
        if (c == '#') {
            while (*pos < n && d[*pos] != '\n') (*pos)++;
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            (*pos)++;
        } else {
            break;
        }
    }
    if (*pos >= n) return -1;
    unsigned long v = 0;
    size_t digits = 0;
    while (*pos < n && d[*pos] >= '0' && d[*pos] <= '9') {
        if (v > 100000000ul) return -1;
        v = v * 10 + (unsigned long)(d[*pos] - '0');
        (*pos)++;
        digits++;
    }
    if (!digits) return -1;
    *out = v;
    return 0;
}

static int pnm_decode(const char *path, const unsigned char *d, size_t n, mh_image *img,
                      char *err, size_t cap)
{
    const int color = d[1] == '6';
    size_t pos = 2;
    unsigned long w = 0, h = 0, maxv = 0;
    if (pnm_token(d, n, &pos, &w) || pnm_token(d, n, &pos, &h) || pnm_token(d, n, &pos, &maxv))
        return ifail(err, cap, "%s: PPM header is damaged", path);
    if (w == 0 || h == 0 || w > IMG_MAX_SIDE || h > IMG_MAX_SIDE || maxv == 0 || maxv > 65535)
        return ifail(err, cap, "%s: PPM size %lux%lu is not supported", path, w, h);
    if (pos >= n) return ifail(err, cap, "%s: PPM header is truncated", path);
    pos++;   /* the one white space after the maximum value */
    const size_t ch = color ? 3 : 1;
    const size_t bytes = maxv > 255 ? 2 : 1;
    const uint64_t need = (uint64_t)w * (uint64_t)h * ch * bytes;
    if (need > (uint64_t)IMG_MAX_PIXELS * ch * bytes || need > (uint64_t)(n - pos))
        return ifail(err, cap, "%s: PPM pixel data runs past the end of the file", path);
    if (img_alloc(img, (int)w, (int)h, err, cap) != 0) return -1;
    const unsigned char *p = d + pos;
    for (int y = 0; y < (int)h; y++) {
        float *o = img->rgb + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < (int)w; x++) {
            float s[3];
            for (size_t c = 0; c < ch; c++) {
                const unsigned v = bytes == 2 ? ((unsigned)p[0] << 8) | p[1] : p[0];
                p += bytes;
                s[c] = (float)v / (float)maxv;
            }
            if (ch == 1) s[1] = s[2] = s[0];
            o[x * 3 + 0] = s[0];
            o[x * 3 + 1] = s[1];
            o[x * 3 + 2] = s[2];
        }
    }
    return 0;
}

/* --- the public entry points ---------------------------------------------- */

int mh_image_load(const char *path, mh_image *img, char *err, size_t errcap)
{
    if (!path || !*path || !img) return ifail(err, errcap, "no image path");
    memset(img, 0, sizeof *img);
    size_t n = 0;
    char *d = mh_read_file(path, &n);
    if (!d) return ifail(err, errcap, "%s: cannot read the file", path);
    const unsigned char *u = (const unsigned char *)d;
    int rc;
    if (n >= 8 && memcmp(u, "\x89PNG\r\n\x1a\n", 8) == 0)
        rc = png_decode(path, u, n, img, err, errcap);
    else if (n >= 3 && u[0] == 0xFF && u[1] == 0xD8 && u[2] == 0xFF)
        rc = jpeg_decode(path, u, n, img, err, errcap);
    else if (n >= 2 && u[0] == 'B' && u[1] == 'M')
        rc = bmp_decode(path, u, n, img, err, errcap);
    else if (n >= 2 && u[0] == 'P' && (u[1] == '5' || u[1] == '6'))
        rc = pnm_decode(path, u, n, img, err, errcap);
    else
        rc = ifail(err, errcap, "%s: not a PNG, JPEG, BMP or PPM file", path);
    mh_free(d);
    if (rc != 0) mh_image_free(img);
    return rc;
}

int mh_image_load_jpeg_mem(const unsigned char *data, size_t len, mh_image *img,
                           char *err, size_t errcap)
{
    if (!data || !img) return ifail(err, errcap, "no JPEG data");
    memset(img, 0, sizeof *img);
    int rc = jpeg_decode("jpeg", data, len, img, err, errcap);
    if (rc != 0) mh_image_free(img);
    return rc;
}

int mh_image_resize(const mh_image *src, int w, int h, mh_image *dst,
                    char *err, size_t errcap)
{
    if (!src || !src->rgb || src->w <= 0 || src->h <= 0)
        return ifail(err, errcap, "resize needs a source image");
    if (!dst) return ifail(err, errcap, "resize needs a place for the result");
    memset(dst, 0, sizeof *dst);
    if (img_alloc(dst, w, h, err, errcap) != 0) return -1;
    const float sx = (float)src->w / (float)w;
    const float sy = (float)src->h / (float)h;
    for (int y = 0; y < h; y++) {
        float fy = ((float)y + 0.5f) * sy - 0.5f;
        if (fy < 0) fy = 0;
        int y0 = (int)fy;
        if (y0 > src->h - 1) y0 = src->h - 1;
        const int y1 = y0 + 1 < src->h ? y0 + 1 : y0;
        const float ty = fy - (float)y0;
        for (int x = 0; x < w; x++) {
            float fx = ((float)x + 0.5f) * sx - 0.5f;
            if (fx < 0) fx = 0;
            int x0 = (int)fx;
            if (x0 > src->w - 1) x0 = src->w - 1;
            const int x1 = x0 + 1 < src->w ? x0 + 1 : x0;
            const float tx = fx - (float)x0;
            const float *a = src->rgb + ((size_t)y0 * (size_t)src->w + (size_t)x0) * 3;
            const float *b = src->rgb + ((size_t)y0 * (size_t)src->w + (size_t)x1) * 3;
            const float *c = src->rgb + ((size_t)y1 * (size_t)src->w + (size_t)x0) * 3;
            const float *e = src->rgb + ((size_t)y1 * (size_t)src->w + (size_t)x1) * 3;
            float *o = dst->rgb + ((size_t)y * (size_t)w + (size_t)x) * 3;
            for (int k = 0; k < 3; k++) {
                const float top = a[k] + (b[k] - a[k]) * tx;
                const float bot = c[k] + (e[k] - c[k]) * tx;
                o[k] = top + (bot - top) * ty;
            }
        }
    }
    return 0;
}
