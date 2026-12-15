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

int mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                       const char *image_path, const char *audio_path,
                       const char *video_path, int max_pixels, int add_bos,
                       mh_vl_prompt *q, char *err, size_t errcap)
{
    memset(q, 0, sizeof *q);
    if (!p || !p->open) {
        snprintf(err, errcap, "no vision projector is open");
        return -1;
    }
    if (!text) text = "";
    if (!image_path) image_path = "";
    if (!audio_path) audio_path = "";
    if (!video_path) video_path = "";
    int mc[3] = { 0, 0, 0 };
    const char *marks[3] = { MH_VL_MARKER, MH_VL_AUDIO_MARKER, MH_VL_VIDEO_MARKER };
    const char *paths[3] = { image_path, audio_path, video_path };
    const char *names[3] = { "image", "audio", "video" };
    for (const char *at = text; *at;) {
        const char *best = NULL;
        int bi = -1;
        for (int i = 0; i < 3; i++) {
            const char *m = strstr(at, marks[i]);
            if (m && (!best || m < best)) { best = m; bi = i; }
        }
        if (!best) break;
        mc[bi]++;
        at = best + strlen(marks[bi]);
    }
    int n_marks = mc[0] + mc[1] + mc[2];
    for (int i = 0; i < 3; i++) {
        if (paths[i][0] && mc[i] == 0) {
            snprintf(err, errcap, "the prompt has no %s marker, but %s is attached",
                     i == 0 ? MH_VL_MARKER : i == 1 ? MH_VL_AUDIO_MARKER : MH_VL_VIDEO_MARKER,
                     names[i]);
            return -1;
        }
        if (!paths[i][0] && mc[i] > 0) {
            snprintf(err, errcap, "the prompt has %s, but no %s is attached",
                     i == 0 ? MH_VL_MARKER : i == 1 ? MH_VL_AUDIO_MARKER : MH_VL_VIDEO_MARKER,
                     names[i]);
            return -1;
        }
    }
    if (n_marks == 0) {
        snprintf(err, errcap, "the prompt has no media marker");
        return -1;
    }
    if (n_marks > VL_MAX_BLOCKS) {
        snprintf(err, errcap, "the prompt holds %d media markers; %d is the limit",
                 n_marks, VL_MAX_BLOCKS);
        return -1;
    }
    if (mc[1] && p->atype == MH_MMPROJ_AUDIO_NONE) {
        snprintf(err, errcap, "the prompt has <audio>, but the projector has no audio tower");
        return -1;
    }
    if (mc[2] && p->type == MH_MMPROJ_NONE) {
        snprintf(err, errcap, "the prompt has <video>, but the projector has no vision tower");
        return -1;
    }

    mh_vision_out vi, va, vv;
    memset(&vi, 0, sizeof vi);
    memset(&va, 0, sizeof va);
    memset(&vv, 0, sizeof vv);
    int have_i = 0, have_a = 0, have_v = 0;
    if (image_path[0]) {
        imgids ids0;
        if (image_ids(p, tok, &ids0, err, errcap) != 0) goto fail;
        mh_image img;
        memset(&img, 0, sizeof img);
        if (mh_image_load(image_path, &img, err, errcap) != 0) goto fail;
        if (vision_encode(p, &img, max_pixels, &vi, err, errcap) != 0) {
            mh_image_free(&img);
            goto fail;
        }
        mh_image_free(&img);
        have_i = 1;
    }
    if (audio_path[0]) {
        if (vision_encode_audio(p, audio_path, &va, err, errcap) != 0) goto fail;
        have_a = 1;
    }
    if (video_path[0]) {
        mh_video vid;
        memset(&vid, 0, sizeof vid);
        if (mh_video_load(video_path, &vid, err, errcap) != 0) goto fail;
        if (vision_encode_frames(p, vid.frames, vid.n_frames, max_pixels, &vv,
                                 err, errcap) != 0) {
            mh_video_free(&vid);
            goto fail;
        }
        mh_video_free(&vid);
        have_v = 1;
    }

    int n_embd = 0, n_deep = 0;
    if (have_i) { n_embd = vi.n_embd; n_deep = vi.n_deep; }
    if (have_a && !n_embd) n_embd = va.n_embd;
    if (have_v) { if (!n_embd) { n_embd = vv.n_embd; n_deep = vv.n_deep; } }
    if (!n_embd) n_embd = p->out_dim;
    if (n_deep > MH_MMPROJ_MAX_DEEP) n_deep = MH_MMPROJ_MAX_DEEP;

    vb b;
    vb_init(&b, n_embd, n_deep);
    if (vb_grow(&b, 64, err, errcap) != 0) goto fail;
    imgids iids;
    memset(&iids, 0, sizeof iids);
    if (have_i && image_ids(p, tok, &iids, err, errcap) != 0) goto fail;

    const size_t seg_cap = strlen(text) * 4 + 64;
    int *seg_ids = malloc(sizeof(int) * seg_cap);
    char *seg = malloc(strlen(text) + 1);
    if (!seg_ids || !seg) {
        free(seg_ids); free(seg);
        vb_free(&b);
        snprintf(err, errcap, "out of memory for the prompt");
        goto fail;
    }
    int pos = 0, nrows = 0;
    if (add_bos) {
        const int bos = tok_bos(tok);
        if (bos >= 0) {
            if (vb_put_plain(&b, bos, pos++, err, errcap) != 0) {
                free(seg_ids); free(seg); vb_free(&b); goto fail;
            }
            nrows++;
        }
    }
    const char *at = text;
    for (;;) {
        const char *best = NULL;
        int bi = -1;
        for (int i = 0; i < 3; i++) {
            const char *m = strstr(at, marks[i]);
            if (m && (!best || m < best)) { best = m; bi = i; }
        }
        const size_t l0 = best ? (size_t)(best - at) : strlen(at);
        memcpy(seg, at, l0);
        seg[l0] = 0;
        if (vb_puts(&b, tok, seg, &pos, seg_ids, (int)seg_cap, &nrows,
                    err, errcap) != 0) {
            free(seg_ids); free(seg); vb_free(&b); goto fail;
        }
        if (!best) break;
        int rc = 0;
        if (bi == 0) rc = emit_image(&b, p, tok, &vi, &iids, &pos, &nrows, err, errcap);
        else if (bi == 1) rc = emit_audio(&b, p, tok, &va, &pos, &nrows, err, errcap);
        else rc = emit_video(&b, p, tok, &vv, &pos, &nrows, err, errcap);
        if (rc != 0) {
            free(seg_ids); free(seg); vb_free(&b); goto fail;
        }
        at = best + strlen(marks[bi]);
    }
    free(seg_ids);
    free(seg);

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
    q->n_tokens = (have_i ? vi.n_tokens * mc[0] : 0) +
                  (have_a ? va.n_tokens * mc[1] : 0) +
                  (have_v ? vv.n_tokens * mc[2] : 0);
    q->next_pos = pos;
    /* free the remaining builder parts that q took */
    b.ids = NULL;
    b.pos3 = NULL;
    b.embd = NULL;
    b.is_img = NULL;
    vision_free(&vi);
    vision_free(&va);
    vision_free(&vv);
    return 0;

fail:
    vision_free(&vi);
    vision_free(&va);
    vision_free(&vv);
    mh_vl_prompt_free(q);
    return -1;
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
