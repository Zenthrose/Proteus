/* vlprompt.c - put images, audio and video into a text prompt at token level. */
#include "vision/vlprompt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/core.h"
#include "image/image.h"
#include "model/tokenizer.h"
#include "vision/mmproj.h"
#include "vision/vlvideo.h"

#define VL_MAX_BLOCKS 16

typedef struct {
    int n, cap, n_embd, n_deep;
    int *ids;
    int *pos3;
    float *embd;
    unsigned char *is_img;
    float *deep[MH_MMPROJ_MAX_DEEP];
} vb;

static void vb_free(vb *b)
{
    free(b->ids);
    free(b->pos3);
    free(b->embd);
    free(b->is_img);
    for (int i = 0; i < MH_MMPROJ_MAX_DEEP; i++) free(b->deep[i]);
    memset(b, 0, sizeof *b);
}

static int vb_init(vb *b, int n_embd, int n_deep)
{
    memset(b, 0, sizeof *b);
    b->n_embd = n_embd;
    b->n_deep = n_deep;
    return 0;
}

static int vb_grow(vb *b, int extra, char *err, size_t errcap)
{
    if (b->n + extra <= b->cap) return 0;
    int nc = b->cap ? b->cap : 256;
    while (nc < b->n + extra) nc *= 2;
    int *ni = realloc(b->ids, sizeof(int) * (size_t)nc);
    if (!ni) goto oom;
    b->ids = ni;
    int *np = realloc(b->pos3, sizeof(int) * 3 * (size_t)nc);
    if (!np) goto oom;
    b->pos3 = np;
    float *ne = realloc(b->embd, sizeof(float) * (size_t)nc * (size_t)b->n_embd);
    if (!ne) goto oom;
    b->embd = ne;
    unsigned char *nm = realloc(b->is_img, (size_t)nc);
    if (!nm) goto oom;
    b->is_img = nm;
    for (int d = 0; d < b->n_deep; d++) {
        float *nd = realloc(b->deep[d], sizeof(float) * (size_t)nc * (size_t)b->n_embd);
        if (!nd) goto oom;
        b->deep[d] = nd;
    }
    b->cap = nc;
    return 0;
oom:
    snprintf(err, errcap, "out of memory for the prompt");
    return -1;
}

static int vb_put(vb *b, int id, int p0, int p1, int p2, int is_img,
                  const float *row, const float *const *drows,
                  char *err, size_t errcap)
{
    if (vb_grow(b, 1, err, errcap) != 0) return -1;
    const int at = b->n++;
    b->ids[at] = id;
    b->pos3[3 * at] = p0;
    b->pos3[3 * at + 1] = p1;
    b->pos3[3 * at + 2] = p2;
    b->is_img[at] = (unsigned char)(is_img ? 1 : 0);
    float *er = b->embd + (size_t)at * (size_t)b->n_embd;
    if (is_img && row) memcpy(er, row, sizeof(float) * (size_t)b->n_embd);
    else memset(er, 0, sizeof(float) * (size_t)b->n_embd);
    for (int d = 0; d < b->n_deep; d++) {
        float *dr = b->deep[d] + (size_t)at * (size_t)b->n_embd;
        if (is_img && drows && drows[d])
            memcpy(dr, drows[d], sizeof(float) * (size_t)b->n_embd);
        else
            memset(dr, 0, sizeof(float) * (size_t)b->n_embd);
    }
    return 0;
}

static int vb_put_plain(vb *b, int id, int pos, char *err, size_t errcap)
{
    return vb_put(b, id, pos, pos, pos, 0, NULL, NULL, err, errcap);
}

static int vb_puts(vb *b, mh_tokenizer *tok, const char *text, int *pos,
                   int *ids_tmp, int tmp_cap, int *nrows,
                   char *err, size_t errcap)
{
    int got = tok_encode(tok, text, ids_tmp, tmp_cap);
    if (got < 0) {
        snprintf(err, errcap, "the prompt does not fit its buffer");
        return -1;
    }
    for (int i = 0; i < got; i++) {
        if (vb_put_plain(b, ids_tmp[i], (*pos)++, err, errcap) != 0) return -1;
        (*nrows)++;
    }
    return 0;
}

/* ids of one family's image block */
typedef struct {
    int beg, end, pad;
} imgids;

static int image_ids(mh_mmproj *p, mh_tokenizer *tok, imgids *out,
                     char *err, size_t errcap)
{
    const char *wb, *we, *wp;
    if (p->type == MH_MMPROJ_GEMMA4V) {
        wb = "<|image>"; we = "<image|>"; wp = NULL;
    } else if (p->type == MH_MMPROJ_KIMIVL) {
        wb = "<|media_start|>"; we = "<|media_end|>"; wp = "<|media_pad|>";
    } else if (p->type == MH_MMPROJ_LFM3VL) {
        wb = "<|vision_start|>"; we = "<|vision_end|>"; wp = "<|image|>";
    } else if (p->type == MH_MMPROJ_QWEN3VL) {
        wb = "<|vision_start|>"; we = "<|vision_end|>"; wp = "<|image_pad|>";
    } else {
        snprintf(err, errcap, "no vision tower for an image marker");
        return -1;
    }
    out->beg = tok_lookup(tok, wb);
    out->end = tok_lookup(tok, we);
    out->pad = wp ? tok_lookup(tok, wp) : 0;
    if (out->beg < 0 || out->end < 0 || (wp && out->pad < 0)) {
        snprintf(err, errcap, wp ? "this vocabulary has no vision tokens (%s, %s, %s)"
                                 : "this vocabulary has no image tokens (%s, %s)",
                 wb, wp ? wp : we, we);
        return -1;
    }
    return 0;
}

static int emit_image(vb *b, mh_mmproj *p, mh_tokenizer *tok, const mh_vision_out *vo,
                      const imgids *ids, int *pos, int *nrows,
                      char *err, size_t errcap)
{
    const int g4 = p->type == MH_MMPROJ_GEMMA4V;
    const int kv = p->type == MH_MMPROJ_KIMIVL;
    const int lf = p->type == MH_MMPROJ_LFM3VL;
    if (kv) {
        int toks[16];
        int got = tok_encode(tok, "<|media_start|>image<|media_content|>", toks, 16);
        if (got <= 0) {
            snprintf(err, errcap, "this vocabulary has no kimi image tokens");
            return -1;
        }
        for (int i = 0; i < got; i++) {
            if (vb_put_plain(b, toks[i], (*pos)++, err, errcap) != 0) return -1;
            (*nrows)++;
        }
    } else {
        if (vb_put_plain(b, ids->beg, (*pos)++, err, errcap) != 0) return -1;
        (*nrows)++;
    }
    const int start = *pos;
    const int n = vo->n_tokens;
    for (int k = 0; k < n; k++) {
        const float *drows[MH_MMPROJ_MAX_DEEP];
        for (int d = 0; d < vo->n_deep; d++)
            drows[d] = vo->deep[d] + (size_t)k * (size_t)vo->n_embd;
        const float *row = vo->embd + (size_t)k * (size_t)vo->n_embd;
        if (lf) {
            if (vb_put(b, ids->pad, start + k, start + k, start + k, 1, row, drows,
                       err, errcap) != 0) return -1;
        } else {
            const int rowp = vo->grid_w > 0 ? k / vo->grid_w : 0;
            const int colp = vo->grid_w > 0 ? k % vo->grid_w : 0;
            if (vb_put(b, ids->pad, start, start + rowp, start + colp, 1, row, drows,
                       err, errcap) != 0) return -1;
        }
        (*nrows)++;
    }
    *pos = start + ((g4 || kv || lf) ? n : (vo->grid_h > vo->grid_w ? vo->grid_h : vo->grid_w));
    if (vb_put_plain(b, ids->end, (*pos)++, err, errcap) != 0) return -1;
    (*nrows)++;
    return 0;
}

static int emit_video(vb *b, mh_mmproj *p, mh_tokenizer *tok, const mh_vision_out *vo,
                      int *pos, int *nrows, char *err, size_t errcap)
{
    const int n = vo->n_tokens;
    if (p->type == MH_MMPROJ_QWEN3VL) {
        const int ib = tok_lookup(tok, "<|vision_start|>");
        const int ie = tok_lookup(tok, "<|vision_end|>");
        const int ip = tok_lookup(tok, "<|video_pad|>");
        if (ib < 0 || ie < 0 || ip < 0) {
            snprintf(err, errcap, "this vocabulary has no video tokens");
            return -1;
        }
        const int slices = vo->n_slices > 0 ? vo->n_slices : 1;
        const int st = vo->slice_tokens > 0 ? vo->slice_tokens : n / slices;
        const int gw = vo->slice_grid_w > 0 ? vo->slice_grid_w : vo->grid_w;
        const int gh = vo->slice_grid_h > 0 ? vo->slice_grid_h : vo->grid_h;
        for (int s = 0; s < slices; s++) {
            if (vb_put_plain(b, ib, (*pos)++, err, errcap) != 0) return -1;
            (*nrows)++;
            const int start = *pos;
            for (int k = 0; k < st; k++) {
                const int idx = s * st + k;
                if (idx >= n) break;
                const float *drows[MH_MMPROJ_MAX_DEEP];
                for (int d = 0; d < vo->n_deep; d++)
                    drows[d] = vo->deep[d] + (size_t)idx * (size_t)vo->n_embd;
                const float *row = vo->embd + (size_t)idx * (size_t)vo->n_embd;
                const int rp = gw > 0 ? k / gw : 0;
                const int cp = gw > 0 ? k % gw : 0;
                if (vb_put(b, ip, start, start + rp, start + cp, 1, row, drows,
                           err, errcap) != 0) return -1;
                (*nrows)++;
            }
            *pos = start + (gh > gw ? gh : gw);
            if (vb_put_plain(b, ie, (*pos)++, err, errcap) != 0) return -1;
            (*nrows)++;
        }
        return 0;
    }
    if (p->type == MH_MMPROJ_LFM3VL) {
        const int ib = tok_lookup(tok, "<|vision_start|>");
        const int ie = tok_lookup(tok, "<|vision_end|>");
        const int ip = tok_lookup(tok, "<|video|>");
        if (ib < 0 || ie < 0 || ip < 0) {
            snprintf(err, errcap, "this vocabulary has no video tokens");
            return -1;
        }
        if (vb_put_plain(b, ib, (*pos)++, err, errcap) != 0) return -1;
        (*nrows)++;
        const int start = *pos;
        for (int k = 0; k < n; k++) {
            const float *drows[MH_MMPROJ_MAX_DEEP];
            for (int d = 0; d < vo->n_deep; d++)
                drows[d] = vo->deep[d] + (size_t)k * (size_t)vo->n_embd;
            const float *row = vo->embd + (size_t)k * (size_t)vo->n_embd;
            if (vb_put(b, ip, start + k, start + k, start + k, 1, row, drows,
                       err, errcap) != 0) return -1;
            (*nrows)++;
        }
        *pos = start + n;
        if (vb_put_plain(b, ie, (*pos)++, err, errcap) != 0) return -1;
        (*nrows)++;
        return 0;
    }
    if (p->type == MH_MMPROJ_KIMIVL) {
        int toks[16];
        const int got = tok_encode(tok, "<|media_start|>video<|media_content|>", toks, 16);
        const int ip = tok_lookup(tok, "<|media_pad|>");
        const int ie = tok_lookup(tok, "<|media_end|>");
        if (got <= 0 || ip < 0 || ie < 0) {
            snprintf(err, errcap, "this vocabulary has no kimi video tokens");
            return -1;
        }
        for (int i = 0; i < got; i++) {
            if (vb_put_plain(b, toks[i], (*pos)++, err, errcap) != 0) return -1;
            (*nrows)++;
        }
        const int start = *pos;
        for (int k = 0; k < n; k++) {
            const float *drows[MH_MMPROJ_MAX_DEEP];
            for (int d = 0; d < vo->n_deep; d++)
                drows[d] = vo->deep[d] + (size_t)k * (size_t)vo->n_embd;
            const float *row = vo->embd + (size_t)k * (size_t)vo->n_embd;
            if (vb_put(b, ip, start + k, start + k, start + k, 1, row, drows,
                       err, errcap) != 0) return -1;
            (*nrows)++;
        }
        *pos = start + n;
        if (vb_put_plain(b, ie, (*pos)++, err, errcap) != 0) return -1;
        (*nrows)++;
        return 0;
    }
    if (p->type == MH_MMPROJ_GEMMA4V) {
        imgids ids;
        if (image_ids(p, tok, &ids, err, errcap) != 0) return -1;
        const int slices = vo->n_slices > 0 ? vo->n_slices : 1;
        const int st = vo->slice_tokens > 0 ? vo->slice_tokens : n / slices;
        for (int s = 0; s < slices; s++) {
            mh_vision_out one;
            memset(&one, 0, sizeof one);
            one.n_tokens = st;
            one.grid_h = vo->slice_grid_h > 0 ? vo->slice_grid_h : vo->grid_h;
            one.grid_w = vo->slice_grid_w > 0 ? vo->slice_grid_w : vo->grid_w;
            one.n_deep = vo->n_deep;
            one.n_embd = vo->n_embd;
            one.embd = vo->embd + (size_t)s * (size_t)st * (size_t)vo->n_embd;
            for (int d = 0; d < vo->n_deep; d++)
                one.deep[d] = vo->deep[d] + (size_t)s * (size_t)st * (size_t)vo->n_embd;
            if (emit_image(b, p, tok, &one, &ids, pos, nrows, err, errcap) != 0)
                return -1;
        }
        return 0;
    }
    snprintf(err, errcap, "no vision tower for a video marker");
    return -1;
}

static int emit_audio(vb *b, mh_mmproj *p, mh_tokenizer *tok, const mh_vision_out *vo,
                      int *pos, int *nrows, char *err, size_t errcap)
{
    if (p->atype == MH_MMPROJ_AUDIO_NONE) {
        snprintf(err, errcap, "the prompt has <audio>, but the projector has no audio tower");
        return -1;
    }
    const char *wb = p->atype == MH_MMPROJ_GEMMA4A ? "<|audio>" : "<|vision_start|>";
    const char *we = p->atype == MH_MMPROJ_GEMMA4A ? "<audio|>" : "<|vision_end|>";
    const char *wp = p->atype == MH_MMPROJ_GEMMA4A ? NULL : "<|audio|>";
    const int ib = tok_lookup(tok, wb);
    const int ie = tok_lookup(tok, we);
    const int ip = wp ? tok_lookup(tok, wp) : 0;
    if (ib < 0 || ie < 0 || (wp && ip < 0)) {
        snprintf(err, errcap, "this vocabulary has no audio tokens (%s, %s)", wb, we);
        return -1;
    }
    if (vb_put_plain(b, ib, (*pos)++, err, errcap) != 0) return -1;
    (*nrows)++;
    const int start = *pos;
    for (int k = 0; k < vo->n_tokens; k++) {
        const float *row = vo->embd + (size_t)k * (size_t)vo->n_embd;
        if (vb_put(b, ip, start + k, start + k, start + k, 1, row, NULL,
                   err, errcap) != 0) return -1;
        (*nrows)++;
    }
    *pos = start + vo->n_tokens;
    if (vb_put_plain(b, ie, (*pos)++, err, errcap) != 0) return -1;
    (*nrows)++;
    return 0;
}

typedef struct {
    int kind, index;
    double start, end;
    const char *at;
    size_t len;
} vmark;

/* Find the next media marker at or after `at`. Returns NULL when none is
 * left. Malformed markers return -1 in *bad. */
static const char *next_marker(const char *at, vmark *m, int *bad)
{
    static const char *names[3] = { "<image", "<audio", "<video" };
    const char *best = NULL;
    int bk = -1;
    for (int k = 0; k < 3; k++) {
        const char *h = strstr(at, names[k]);
        if (h && (!best || h < best)) { best = h; bk = k; }
    }
    if (!best) return NULL;
    const char *gt = strchr(best, '>');
    if (!gt) { *bad = 1; return best; }
    *bad = 0;
    m->kind = bk;
    m->index = 1;
    m->start = m->end = 0;
    m->at = best;
    m->len = (size_t)(gt - best) + 1;
    const char *q = best + strlen(names[bk]);
    if (*q == ':') {
        q++;
        char *e;
        long v = strtol(q, &e, 10);
        if (e == q || v < 1 || v > 999) { *bad = 1; return best; }
        m->index = (int)v;
        q = e;
        if (*q == ':') {
            q++;
            char *e2;
            double st = strtod(q, &e2);
            if (e2 == q || *e2 != '-') { *bad = 1; return best; }
            q = e2 + 1;
            char *e3;
            double en = strtod(q, &e3);
            if (e3 == q) { *bad = 1; return best; }
            m->start = st;
            m->end = en;
            q = e3;
        }
        if (q != gt) { *bad = 1; return best; }
    } else if (q != gt) {
        /* "<image>" prefix that is part of other text, not a marker */
        return NULL;
    }
    return best;
}

int mh_vl_prompt_build_assets(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                              const mh_media_list *media, int max_pixels,
                              int max_video_frames, int add_bos,
                              mh_vl_prompt *q, char *err, size_t errcap)
{
    memset(q, 0, sizeof *q);
    if (!p || !p->open) {
        snprintf(err, errcap, "no vision projector is open");
        return -1;
    }
    if (!text) text = "";
    mh_media_list empty;
    if (!media) { memset(&empty, 0, sizeof empty); media = &empty; }
    if (media->n > MH_VL_MAX_MEDIA) {
        snprintf(err, errcap, "at most %d media assets are supported", MH_VL_MAX_MEDIA);
        return -1;
    }
    if (max_video_frames <= 0) max_video_frames = MH_VIDEO_DEFAULT_FRAMES;

    vmark marks[VL_MAX_BLOCKS];
    int n_marks = 0;
    const char *at = text;
    while (*at) {
        int bad = 0;
        vmark m;
        const char *hit = next_marker(at, &m, &bad);
        if (!hit) break;
        if (bad) {
            snprintf(err, errcap, "malformed media marker near %.24s", hit);
            return -1;
        }
        if (n_marks >= VL_MAX_BLOCKS) {
            snprintf(err, errcap, "the prompt holds more than %d media markers",
                     VL_MAX_BLOCKS);
            return -1;
        }
        marks[n_marks++] = m;
        at = hit + m.len;
    }
    if (n_marks == 0) {
        snprintf(err, errcap, "the prompt has no media marker");
        return -1;
    }
    /* check all referenced assets exist before encoding */
    int kind_count[3] = { 0, 0, 0 };
    for (int i = 0; i < media->n; i++) kind_count[(int)media->refs[i].kind]++;
    for (int i = 0; i < n_marks; i++) {
        vmark *m = &marks[i];
        if (m->index > kind_count[m->kind]) {
            const char *nm = m->kind == 0 ? "image" : m->kind == 1 ? "audio" : "video";
            snprintf(err, errcap, "%s asset %d is not attached (%d attached)", nm,
                     m->index, kind_count[m->kind]);
            return -1;
        }
        if (m->start > 0 || m->end > 0) {
            if (m->kind == MH_MEDIA_IMAGE) {
                snprintf(err, errcap, "time segments are supported only on <audio> and <video>");
                return -1;
            }
            if (m->end <= m->start) {
                snprintf(err, errcap, "%s segment end must be after its start",
                         m->kind == MH_MEDIA_AUDIO ? "audio" : "video");
                return -1;
            }
        }
    }
    if (kind_count[1] && p->atype == MH_MMPROJ_AUDIO_NONE) {
        snprintf(err, errcap, "the prompt has <audio>, but the projector has no audio tower");
        return -1;
    }
    if ((kind_count[0] || kind_count[2]) && p->type == MH_MMPROJ_NONE) {
        snprintf(err, errcap, "the prompt has image or video markers, but the projector has no vision tower");
        return -1;
    }

    mh_vision_out enc[MH_VL_MAX_MEDIA];
    int have_enc[MH_VL_MAX_MEDIA];
    mh_vision_out seg[VL_MAX_BLOCKS];
    int have_seg[VL_MAX_BLOCKS];
    memset(enc, 0, sizeof enc);
    memset(have_enc, 0, sizeof have_enc);
    memset(seg, 0, sizeof seg);
    memset(have_seg, 0, sizeof have_seg);
    int n_embd = 0, n_deep = 0, n_tokens = 0;
    int rc = -1;

    /* Select the temporal slices of an encoded video that overlap [st, en).
     * The returned view borrows the parent rows and time arrays. */
    mh_vision_out vview[VL_MAX_BLOCKS];
    int have_vview[VL_MAX_BLOCKS];
    memset(have_vview, 0, sizeof have_vview);

    for (int i = 0; i < n_marks; i++) {
        vmark *m = &marks[i];
        int ai = -1, seen = 0;
        for (int k = 0; k < media->n; k++) {
            if ((int)media->refs[k].kind != m->kind) continue;
            if (++seen == m->index) { ai = k; break; }
        }
        if (ai < 0) { snprintf(err, errcap, "media asset is missing"); goto out; }
        const mh_media_ref *r = &media->refs[ai];
        double st = m->start > 0 ? m->start : r->start;
        double en = m->end > 0 ? m->end : r->end;
        mh_vision_out *o = NULL;
        if (m->kind == MH_MEDIA_AUDIO && (st > 0 || en > 0)) {
            if (vision_encode_audio_seg(p, r->path, st, en, &seg[i], err, errcap) != 0)
                goto out;
            have_seg[i] = 1;
            o = &seg[i];
        } else {
            if (!have_enc[ai]) {
                int er;
                if (m->kind == MH_MEDIA_IMAGE)
                    er = vision_encode_image_path(p, r->path, max_pixels, &enc[ai], err, errcap);
                else if (m->kind == MH_MEDIA_AUDIO)
                    er = vision_encode_audio_seg(p, r->path, r->start, r->end, &enc[ai], err, errcap);
                else
                    er = vision_encode_video_path(p, r->path, max_pixels, max_video_frames,
                                                  &enc[ai], err, errcap);
                if (er != 0) goto out;
                have_enc[ai] = 1;
            }
            const mh_vision_out *full = &enc[ai];
            if (m->kind == MH_MEDIA_VIDEO && (st > 0 || en > 0)) {
                const int slices = full->n_slices > 0 ? full->n_slices : 1;
                const int stoks = full->slice_tokens > 0 ? full->slice_tokens
                                                         : full->n_tokens / slices;
                if (full->n_slice_times != slices || !full->slice_t0 || !full->slice_t1) {
                    snprintf(err, errcap, "this video has no per-slice timing");
                    goto out;
                }
                int first = -1, count = 0;
                for (int s = 0; s < slices; s++) {
                    if (!(full->slice_t1[s] > st && full->slice_t0[s] < en)) continue;
                    if (first < 0) first = s;
                    count++;
                }
                if (first < 0 || count <= 0) {
                    snprintf(err, errcap, "video segment %g-%g selects no frames", st, en);
                    goto out;
                }
                mh_vision_out *v = &vview[i];
                memset(v, 0, sizeof *v);
                *v = *full;
                v->embd = full->embd + (size_t)first * (size_t)stoks * (size_t)full->n_embd;
                for (int d = 0; d < full->n_deep; d++)
                    v->deep[d] = full->deep[d] + (size_t)first * (size_t)stoks * (size_t)full->n_embd;
                v->n_tokens = count * stoks;
                v->n_slices = count;
                v->slice_tokens = stoks;
                v->slice_t0 = full->slice_t0 + first;
                v->slice_t1 = full->slice_t1 + first;
                v->n_slice_times = count;
                have_vview[i] = 1;
                o = v;
            } else {
                o = &enc[ai];
            }
        }
        n_tokens += o->n_tokens;
        if (!n_embd) { n_embd = o->n_embd; n_deep = o->n_deep; }
    }
    if (!n_embd) n_embd = p->out_dim;
    if (n_deep > MH_MMPROJ_MAX_DEEP) n_deep = MH_MMPROJ_MAX_DEEP;

    vb b;
    vb_init(&b, n_embd, n_deep);
    if (vb_grow(&b, 64, err, errcap) != 0) goto out;
    imgids iids;
    memset(&iids, 0, sizeof iids);
    if (kind_count[0] && image_ids(p, tok, &iids, err, errcap) != 0) goto out;

    const size_t seg_cap = strlen(text) * 4 + 64;
    int *seg_ids = malloc(sizeof(int) * seg_cap);
    char *sbuf = malloc(strlen(text) + 1);
    if (!seg_ids || !sbuf) {
        free(seg_ids); free(sbuf); vb_free(&b);
        snprintf(err, errcap, "out of memory for the prompt");
        goto out;
    }
    int pos = 0, nrows = 0;
    const int bos = tok_bos(tok);
    if (add_bos && bos >= 0) {
        if (vb_put_plain(&b, bos, pos++, err, errcap) != 0) {
            free(seg_ids); free(sbuf); vb_free(&b); goto out;
        }
        nrows++;
    }
    const char *cur = text;
    for (int i = 0; i < n_marks; i++) {
        vmark *m = &marks[i];
        const size_t l0 = (size_t)(m->at - cur);
        memcpy(sbuf, cur, l0);
        sbuf[l0] = 0;
        if (vb_puts(&b, tok, sbuf, &pos, seg_ids, (int)seg_cap, &nrows,
                    err, errcap) != 0) {
            free(seg_ids); free(sbuf); vb_free(&b); goto out;
        }
        int ai = -1, seen = 0;
        for (int k = 0; k < media->n; k++) {
            if ((int)media->refs[k].kind != m->kind) continue;
            if (++seen == m->index) { ai = k; break; }
        }
        const mh_vision_out *o = have_seg[i] ? &seg[i]
                                 : have_vview[i] ? &vview[i] : &enc[ai];
        int er = 0;
        if (m->kind == MH_MEDIA_IMAGE)
            er = emit_image(&b, p, tok, o, &iids, &pos, &nrows, err, errcap);
        else if (m->kind == MH_MEDIA_AUDIO)
            er = emit_audio(&b, p, tok, o, &pos, &nrows, err, errcap);
        else
            er = emit_video(&b, p, tok, o, &pos, &nrows, err, errcap);
        if (er != 0) {
            free(seg_ids); free(sbuf); vb_free(&b); goto out;
        }
        cur = m->at + m->len;
    }
    if (vb_puts(&b, tok, cur, &pos, seg_ids, (int)seg_cap, &nrows,
                err, errcap) != 0) {
        free(seg_ids); free(sbuf); vb_free(&b); goto out;
    }
    free(seg_ids);
    free(sbuf);

    q->ids = b.ids;
    q->n = b.n;
    q->pos3 = b.pos3;
    q->embd = b.embd;
    q->is_img = b.is_img;
    for (int d = 0; d < n_deep; d++) {
        q->deep[d] = b.deep[d];
        b.deep[d] = NULL;
    }
    q->n_deep = n_deep;
    q->n_tokens = n_tokens;
    q->next_pos = pos;
    b.ids = NULL; b.pos3 = NULL; b.embd = NULL; b.is_img = NULL;
    rc = 0;
out:
    for (int i = 0; i < MH_VL_MAX_MEDIA; i++) if (have_enc[i]) vision_free(&enc[i]);
    for (int i = 0; i < VL_MAX_BLOCKS; i++) if (have_seg[i]) vision_free(&seg[i]);
    if (rc != 0) mh_vl_prompt_free(q);
    return rc;
}

int mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                       const char *image_path, const char *audio_path,
                       const char *video_path, int max_pixels, int add_bos,
                       mh_vl_prompt *q, char *err, size_t errcap)
{
    mh_media_list ml;
    memset(&ml, 0, sizeof ml);
    if (image_path && *image_path) {
        ml.refs[ml.n].kind = MH_MEDIA_IMAGE;
        snprintf(ml.refs[ml.n].path, sizeof ml.refs[ml.n].path, "%s", image_path);
        ml.n++;
    }
    if (audio_path && *audio_path) {
        ml.refs[ml.n].kind = MH_MEDIA_AUDIO;
        snprintf(ml.refs[ml.n].path, sizeof ml.refs[ml.n].path, "%s", audio_path);
        ml.n++;
    }
    if (video_path && *video_path) {
        ml.refs[ml.n].kind = MH_MEDIA_VIDEO;
        snprintf(ml.refs[ml.n].path, sizeof ml.refs[ml.n].path, "%s", video_path);
        ml.n++;
    }
    return mh_vl_prompt_build_assets(p, tok, text, &ml, max_pixels,
                                     MH_VIDEO_DEFAULT_FRAMES, add_bos, q, err, errcap);
}

void mh_vl_prompt_free(mh_vl_prompt *q)
{
    if (!q) return;
    free(q->ids);
    free(q->pos3);
    free(q->embd);
    free(q->is_img);
    for (int i = 0; i < MH_MMPROJ_MAX_DEEP; i++) free(q->deep[i]);
    memset(q, 0, sizeof *q);
}
