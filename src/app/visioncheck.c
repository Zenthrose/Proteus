/* visioncheck.c - one tower on one image, audio file or video, with numbers.
 *
 * This is the check for the mmproj path: it prints the shape and a few values
 * of the rows the tower makes, and runs the tower twice so a difference between
 * two runs of the same input shows up. A reference implementation (double
 * precision, in another language) must give the same numbers.
 */
#include "app/visioncheck.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "core/core.h"
#include "image/image.h"
#include "vision/mmproj.h"
#include "vision/vision.h"
#include "vision/vlvideo.h"

static void write_dump(const char *dump, const mh_vision_out *a)
{
    if (!dump || !*dump) return;
    FILE *f = fopen(dump, "wb");
    if (!f) return;
    fwrite(a->embd, sizeof(float), (size_t)a->n_tokens * (size_t)a->n_embd, f);
    fclose(f);
    printf("  wrote %s (%d x %d floats)\n", dump, a->n_tokens, a->n_embd);
}

/* Check one tower output against a second run of the same input. */
static int check_pair(const mh_vision_out *a, const mh_vision_out *b)
{
    int bad = 0;
    for (int i = 0; i < a->n_tokens * a->n_embd; i++)
        if (!isfinite(a->embd[i])) bad++;
    printf("  not finite: %d of %d\n", bad, a->n_tokens * a->n_embd);
    for (int t = 0; t < a->n_tokens; t += (a->n_tokens > 5 ? 5 : 1)) {
        printf("  row %d:", t);
        for (int j = 0; j < 8; j++)
            printf(" %.5f", (double)a->embd[(size_t)t * a->n_embd + j]);
        printf("\n");
    }
    double sums = 0.0;
    for (int i = 0; i < a->n_tokens * a->n_embd; i++) sums += fabs((double)a->embd[i]);
    printf("  sum of |row values|: %.4f\n", sums);
    int same = 1;
    for (int i = 0; i < a->n_tokens * a->n_embd; i++)
        if (a->embd[i] != b->embd[i]) same = 0;
    printf("  the same on a second run: %s\n", same ? "yes" : "no");
    return bad || !same;
}

static int run_audio_check(mh_mmproj *p, const char *path, const char *dump)
{
    printf("  sound tower: %s, %d layers, width %d, %d heads/%d kv, %d mel bins\n",
           p->atype_name, p->a.n_layer, p->a.n_embd, p->a.n_head, p->a.n_head_kv,
           p->a.n_mel);
    printf("  audio: %s\n", path);
    mh_vision_out a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    char err[512] = { 0 };
    if (vision_encode_audio(p, path, &a, err, sizeof err) != 0) {
        printf("  tower failed: %s\n", err);
        return 1;
    }
    if (vision_encode_audio(p, path, &b, err, sizeof err) != 0) {
        printf("  second run failed: %s\n", err);
        vision_free(&a);
        return 1;
    }
    printf("  rows: %d, %.2f s\n", a.n_tokens, a.seconds);
    write_dump(dump, &a);
    int bad = check_pair(&a, &b);
    vision_free(&a);
    vision_free(&b);
    return bad;
}

static int run_video_check(mh_mmproj *p, const char *path, int max_pixels, const char *dump)
{
    printf("  tower: %s, %d layers, width %d, %d heads of %d, patch %d, merge %d\n",
           p->type_name, p->n_layer, p->n_embd, p->n_head, p->hd, p->patch, p->merge);
    mh_video v;
    memset(&v, 0, sizeof v);
    char err[512] = { 0 };
    if (mh_video_load(path, &v, err, sizeof err) != 0) {
        printf("  cannot read the video: %s\n", err);
        return 1;
    }
    printf("  video: %d frame%s, first %dx%d\n", v.n_frames, v.n_frames == 1 ? "" : "s",
           v.frames[0].w, v.frames[0].h);
    mh_vision_out a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    if (vision_encode_frames(p, v.frames, v.n_frames, max_pixels, &a, err,
                             sizeof err) != 0) {
        printf("  tower failed: %s\n", err);
        mh_video_free(&v);
        return 1;
    }
    if (vision_encode_frames(p, v.frames, v.n_frames, max_pixels, &b, err,
                             sizeof err) != 0) {
        printf("  second run failed: %s\n", err);
        vision_free(&a);
        mh_video_free(&v);
        return 1;
    }
    printf("  rows: %d, slices %d, %d rows each, grid %d x %d, deepstack %d, %.2f s\n",
           a.n_tokens, a.n_slices, a.slice_tokens, a.slice_grid_w, a.slice_grid_h,
           a.n_deep, a.seconds);
    write_dump(dump, &a);
    int bad = check_pair(&a, &b);
    if (a.n_deep) {
        printf("  deep[0] row 0:");
        for (int j = 0; j < 4; j++) printf(" %.5f", (double)a.deep[0][j]);
        printf("\n");
    }
    vision_free(&a);
    vision_free(&b);
    mh_video_free(&v);
    return bad;
}

int run_visioncheck(const char *mmproj_path, const char *image_path,
                    const char *audio_path, const char *video_path, int max_pixels)
{
    char err[512] = { 0 };
    printf("== vision tower check ==\n");
    if (!mmproj_path) {
        printf("  needs --visioncheck <mmproj file> and --image, --audio or --video\n");
        return 1;
    }
    if (!image_path && !audio_path && !video_path) {
        printf("  needs --image <file>, --audio <file> or --video <path>\n");
        return 1;
    }

    mh_mmproj p;
    if (mmproj_open(&p, mmproj_path, err, sizeof err) != 0) {
        printf("  cannot open it: %s\n", err);
        return 1;
    }
    /* the tower's own pool: the machine's count, the same number the text side
     * uses. One thread made the Kimi tower take 16 s on a 6-cpu mask. */
    ws_set_threads(&p.ws, ws_avail_cpus());
    const char *dump = getenv("MH_VISION_DUMP");

    int bad;
    if (!image_path && audio_path) {
        if (p.atype == MH_MMPROJ_AUDIO_NONE) {
            printf("  this projector has no audio tower\n");
            mmproj_close(&p);
            return 1;
        }
        bad = run_audio_check(&p, audio_path, dump);
        mmproj_close(&p);
        printf("  result: %s\n", bad ? "FAIL" : "ok");
        return bad ? 1 : 0;
    }
    if (!image_path && video_path) {
        if (p.type == MH_MMPROJ_NONE) {
            printf("  this projector has no vision tower\n");
            mmproj_close(&p);
            return 1;
        }
        bad = run_video_check(&p, video_path, max_pixels, dump);
        mmproj_close(&p);
        printf("  result: %s\n", bad ? "FAIL" : "ok");
        return bad ? 1 : 0;
    }

    if (p.type == MH_MMPROJ_NONE) {
        printf("  this projector has no vision tower\n");
        mmproj_close(&p);
        return 1;
    }
    printf("  tower: %s, %d layers, width %d, %d heads of %d, patch %d, merge %d\n",
           p.type_name, p.n_layer, p.n_embd, p.n_head, p.hd, p.patch, p.merge);

    mh_image img;
    memset(&img, 0, sizeof img);
    if (mh_image_load(image_path, &img, err, sizeof err) != 0) {
        printf("  cannot read the image: %s\n", err);
        mmproj_close(&p);
        return 1;
    }
    int tw = 0, th = 0;
    vision_target_size(img.w, img.h, p.patch * p.merge, max_pixels, &tw, &th);
    printf("  image: %dx%d, sent to the tower as %dx%d (%d x %d patches)\n",
           img.w, img.h, tw, th, tw / p.patch, th / p.patch);

    mh_vision_out a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    if (vision_encode(&p, &img, max_pixels, &a, err, sizeof err) != 0) {
        printf("  tower failed: %s\n", err);
        mh_image_free(&img);
        mmproj_close(&p);
        return 1;
    }
    if (vision_encode(&p, &img, max_pixels, &b, err, sizeof err) != 0) {
        printf("  second run failed: %s\n", err);
        vision_free(&a);
        mh_image_free(&img);
        mmproj_close(&p);
        return 1;
    }

    /* the whole matrix, for a comparison with a reference implementation */
    write_dump(dump, &a);

    printf("  rows: %d, grid %d x %d, deepstack %d, %.2f s\n", a.n_tokens, a.grid_w,
           a.grid_h, a.n_deep, a.seconds);
    bad = check_pair(&a, &b);
    if (a.n_deep) {
        printf("  deep[0] row 0:");
        for (int j = 0; j < 4; j++) printf(" %.5f", (double)a.deep[0][j]);
        printf("\n");
    }
    vision_free(&a);
    vision_free(&b);
    mh_image_free(&img);
    mmproj_close(&p);
    printf("  result: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
