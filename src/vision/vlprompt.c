/* vlprompt.c - put an image into a text prompt, at token level.
 *
 * Every <image> marker becomes a vision start token, one token per merged
 * patch, and a vision end token. The rows for those tokens come from the tower,
 * and each token carries its own three rope positions, because an image is a 2D
 * block inside a 1D text stream. A prompt may hold more than one marker; each
 * one shows the same image, which is what an image kept in a chat history is.
 */
#include "vision/vlprompt.h"

#include "core/core.h"
#include "image/image.h"
#include "model/tokenizer.h"
#include "vision/mmproj.h"
#include "vision/vision.h"

#define VL_MAX_BLOCKS 16

typedef struct {
    int first, n;      /* the first image token, and how many */
} vl_block;

/* one token with one position in all three streams */
static void put1(int *ids, int *pos3, int cap, int *n, int id, int pos)
{
    if (*n >= cap) return;
    ids[*n] = id;
    pos3[3 * *n] = pos3[3 * *n + 1] = pos3[3 * *n + 2] = pos;
    (*n)++;
}

int mh_vl_prompt_build(mh_mmproj *p, mh_tokenizer *tok, const char *text,
                       const char *image_path, int max_pixels, int add_bos,
                       mh_vl_prompt *q, char *err, size_t errcap)
{
    memset(q, 0, sizeof *q);
    if (!p || !p->open) {
        snprintf(err, errcap, "no vision projector is open");
        return -1;
    }
    if (!text) text = "";
    int n_marks = 0;
    for (const char *m = text; (m = strstr(m, MH_VL_MARKER)) != NULL; m += strlen(MH_VL_MARKER))
        n_marks++;
    if (n_marks == 0) {
        snprintf(err, errcap, "the prompt has no " MH_VL_MARKER " marker, but an image is attached");
        return -1;
    }
    if (n_marks > VL_MAX_BLOCKS) {
        snprintf(err, errcap, "the prompt holds %d images; %d is the limit", n_marks, VL_MAX_BLOCKS);
        return -1;
    }

    /* every family wraps the image in its own tokens, and some keep no token
     * per image row: the rows then take id 0, as the reference model does */
    const int g4 = p->type == MH_MMPROJ_GEMMA4V;
    const int kv = p->type == MH_MMPROJ_KIMIVL;
    const int lf = p->type == MH_MMPROJ_LFM3VL;
    /* lfm3vl keeps one <|image|> token per merged patch, between vision start
     * and vision end, and its text model turns a plain 1D rope */
    const char *want_beg = g4 ? "<|image>" : kv ? "<|media_start|>" : "<|vision_start|>";
    const char *want_end = g4 ? "<image|>" : kv ? "<|media_end|>" : "<|vision_end|>";
    const char *want_pad = g4 ? NULL : kv ? "<|media_pad|>" : lf ? "<|image|>" : "<|image_pad|>";
    int id_vs = tok_lookup(tok, want_beg);
    int id_ve = tok_lookup(tok, want_end);
    int id_pad = want_pad ? tok_lookup(tok, want_pad) : 0;
    if (id_vs < 0 || id_ve < 0 || (want_pad && id_pad < 0)) {
        snprintf(err, errcap, want_pad ? "this vocabulary has no vision tokens (%s, %s, %s)"
                                       : "this vocabulary has no image tokens (%s, %s)",
                 want_beg, want_pad ? want_pad : want_end, want_end);
        return -1;
    }

    mh_image img;
    memset(&img, 0, sizeof img);
    if (mh_image_load(image_path, &img, err, errcap) != 0) return -1;

    mh_vision_out vo;
    memset(&vo, 0, sizeof vo);
    if (vision_encode(p, &img, max_pixels, &vo, err, errcap) != 0) {
        mh_image_free(&img);
        return -1;
    }
    mh_image_free(&img);
    if (vo.n_embd != p->out_dim) {
        snprintf(err, errcap, "the tower made %d wide rows, not %d", vo.n_embd, p->out_dim);
        vision_free(&vo);
        return -1;
    }

    const size_t cap = strlen(text) * 4 + (size_t)vo.n_tokens * (size_t)n_marks + 64;
    int *ids = mh_alloc(sizeof(int) * cap);
    int *pos3 = mh_alloc(sizeof(int) * 3 * cap);
    char *seg = mh_alloc(strlen(text) + 1);
    if (!ids || !pos3 || !seg) {
        free(ids);
        free(pos3);
        free(seg);
        snprintf(err, errcap, "out of memory for the prompt");
        vision_free(&vo);
        return -1;
    }

    vl_block blocks[VL_MAX_BLOCKS];
    int n = 0, pos = 0, nb = 0;
    if (add_bos) {
        const int bos = tok_bos(tok);
        if (bos >= 0) put1(ids, pos3, (int)cap, &n, bos, pos++);
    }

    const char *at = text;
    for (;;) {
        const char *mk = strstr(at, MH_VL_MARKER);
        const size_t l0 = mk ? (size_t)(mk - at) : strlen(at);
        memcpy(seg, at, l0);
        seg[l0] = 0;
        int got = tok_encode(tok, seg, ids + n, (int)(cap - (size_t)n));
        if (got < 0) {
            snprintf(err, errcap, "the prompt does not fit its buffer");
            goto fail;
        }
        for (int i = 0; i < got; i++) put1(ids, pos3, (int)cap, &n, ids[n], pos++);
        if (!mk) break;

        /* kimi marks the image as a content item: a start token, the word
         * "image", and a content token, then the rows */
        if (kv) {
            const char *beg = "<|media_start|>image<|media_content|>";
            int got2 = tok_encode(tok, beg, ids + n, (int)(cap - (size_t)n));
            if (got2 < 0) {
                snprintf(err, errcap, "the prompt does not fit its buffer");
                goto fail;
            }
            for (int i = 0; i < got2; i++) put1(ids, pos3, (int)cap, &n, ids[n], pos++);
        } else {
            put1(ids, pos3, (int)cap, &n, id_vs, pos++);
        }
        const int start = pos;
        blocks[nb].first = n;
        blocks[nb].n = vo.n_tokens;
        for (int k = 0; k < vo.n_tokens; k++) {
            if (n >= (int)cap) break;
            ids[n] = id_pad;
            if (lf) {
                /* one position stream: the rows are text positions */
                put1(ids, pos3, (int)cap, &n, id_pad, start + k);
                continue;
            }
            /* the image tokens sit at the position the text reached, with their
             * row and column in the other two streams */
            pos3[3 * n] = start;
            pos3[3 * n + 1] = start + k / vo.grid_w;
            pos3[3 * n + 2] = start + k % vo.grid_w;
            n++;
        }
        /* a plain rope moves one step per token; the multimodal rope moves to
         * the far corner of the image block, because its positions are 2D */
        pos = start + ((g4 || kv || lf) ? vo.n_tokens
                                        : (vo.grid_h > vo.grid_w ? vo.grid_h : vo.grid_w));
        put1(ids, pos3, (int)cap, &n, id_ve, pos++);
        nb++;
        at = mk + strlen(MH_VL_MARKER);
    }

    float *embd = mh_alloc(sizeof(float) * (size_t)n * (size_t)vo.n_embd);
    unsigned char *is_img = mh_alloc((size_t)n);
    if (!embd || !is_img) {
        free(embd);
        free(is_img);
        snprintf(err, errcap, "out of memory for the prompt");
        goto fail;
    }
    memset(embd, 0, sizeof(float) * (size_t)n * (size_t)vo.n_embd);
    memset(is_img, 0, (size_t)n);
    for (int b = 0; b < nb; b++) {
        for (int t = 0; t < blocks[b].n; t++) {
            const int at2 = blocks[b].first + t;
            if (at2 >= n) break;
            is_img[at2] = 1;
            memcpy(embd + (size_t)at2 * (size_t)vo.n_embd,
                   vo.embd + (size_t)t * (size_t)vo.n_embd,
                   sizeof(float) * (size_t)vo.n_embd);
        }
    }

    /* deepstack: the tower's extra rows go to the image tokens only */
    int n_deep = vo.n_deep;
    for (int k = 0; k < n_deep; k++) {
        if (!vo.deep[k]) { n_deep = k; break; }
        float *d = mh_alloc(sizeof(float) * (size_t)n * (size_t)vo.n_embd);
        if (!d) { n_deep = k; break; }
        memset(d, 0, sizeof(float) * (size_t)n * (size_t)vo.n_embd);
        for (int b = 0; b < nb; b++)
            for (int t = 0; t < blocks[b].n; t++) {
                const int at2 = blocks[b].first + t;
                if (at2 >= n) break;
                memcpy(d + (size_t)at2 * (size_t)vo.n_embd,
                       vo.deep[k] + (size_t)t * (size_t)vo.n_embd,
                       sizeof(float) * (size_t)vo.n_embd);
            }
        q->deep[k] = d;
    }
    q->n_deep = n_deep;
    q->ids = ids;
    q->n = n;
    q->pos3 = pos3;
    q->embd = embd;
    q->is_img = is_img;
    q->n_tokens = vo.n_tokens * nb;
    q->next_pos = pos;
    free(seg);
    vision_free(&vo);
    return 0;

fail:
    free(ids);
    free(pos3);
    free(seg);
    vision_free(&vo);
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
    for (int i = 0; i < q->n_deep; i++) free(q->deep[i]);
    memset(q, 0, sizeof *q);
}
