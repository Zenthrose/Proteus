/* mmproj.h - the multimodal projector of a vision-language model.
 *
 * The projector is a GGUF file of its own (arch "clip"). It holds a vision
 * tower and a projector that turns the tower output into rows of the text
 * model's embedding space. This header opens the file and names every tensor
 * the tower reads; vision.c runs the tower.
 */
#ifndef MH_MMPROJ_H
#define MH_MMPROJ_H

#include <stddef.h>

#include "model/gguf.h"
#include "model/weightstore.h"

/* The projector shapes this build runs. A file of another shape is read far
 * enough to say what it is, then refused with a message that names it. */
enum { MH_MMPROJ_NONE = 0, MH_MMPROJ_QWEN3VL = 1, MH_MMPROJ_GEMMA4V = 2,
       MH_MMPROJ_KIMIVL = 3, MH_MMPROJ_LFM3VL = 4 };

/* the matvecs of a gemma4v block, and the projection after the tower, whose
 * input and output are clamped between limits the file stores */
enum { MH_CL_Q = 0, MH_CL_K, MH_CL_V, MH_CL_O, MH_CL_GATE, MH_CL_UP, MH_CL_DOWN };

#define MH_MMPROJ_MAX_LAYER 128
#define MH_MMPROJ_MAX_DEEP  8
#define MH_MMPROJ_MAX_CLAMP 256

typedef struct {
    mh_gguf g;
    mh_ws   ws;
    char    path[512];
    int     open;
    int     type;
    const char *type_name;

    /* the vision tower */
    int n_embd, n_ff, n_layer, n_head, n_head_kv, hd, patch, merge, image_size;
    int pos_side, pos_count;   /* the learned position grid, 48 x 48 */
    /* the projector */
    int merge_dim, out_dim;    /* the width before and after the last matvec */
    float eps, mean[3], std[3];

    /* deepstack: tower layers whose output also goes to the text model */
    int n_deep;
    int deep_layer[MH_MMPROJ_MAX_DEEP];

    int idx_patch0, idx_patch1, idx_patch_b, idx_pos;
    int idx_mm0, idx_mm0_b, idx_mm2, idx_mm2_b;
    int idx_post_ln, idx_post_ln_b;
    int idx_ln1[MH_MMPROJ_MAX_LAYER], idx_ln1_b[MH_MMPROJ_MAX_LAYER];
    int idx_ln2[MH_MMPROJ_MAX_LAYER], idx_ln2_b[MH_MMPROJ_MAX_LAYER];
    int idx_qkv[MH_MMPROJ_MAX_LAYER], idx_qkv_b[MH_MMPROJ_MAX_LAYER];
    int idx_out[MH_MMPROJ_MAX_LAYER], idx_out_b[MH_MMPROJ_MAX_LAYER];
    int idx_up[MH_MMPROJ_MAX_LAYER], idx_up_b[MH_MMPROJ_MAX_LAYER];
    int idx_down[MH_MMPROJ_MAX_LAYER], idx_down_b[MH_MMPROJ_MAX_LAYER];
    int idx_ds_norm[MH_MMPROJ_MAX_DEEP], idx_ds_norm_b[MH_MMPROJ_MAX_DEEP];

    /* gemma4v: separate q/k/v with one norm per head, a norm before each
     * residual, one projection, two axial position tables, and one clamp limit
     * per side of every matvec */
    int idx_q[MH_MMPROJ_MAX_LAYER], idx_k[MH_MMPROJ_MAX_LAYER];
    int idx_v[MH_MMPROJ_MAX_LAYER], idx_gate[MH_MMPROJ_MAX_LAYER];
    int idx_qn[MH_MMPROJ_MAX_LAYER], idx_kn[MH_MMPROJ_MAX_LAYER];
    int idx_post_attn[MH_MMPROJ_MAX_LAYER], idx_post_ffn[MH_MMPROJ_MAX_LAYER];
    int idx_pos2, pos_rows, idx_mm_in;

    /* kimivl: layer norms with a bias, one patch bias, and a two matvec mlp */
    int idx_q_b[MH_MMPROJ_MAX_LAYER], idx_k_b[MH_MMPROJ_MAX_LAYER];
    int idx_v_b[MH_MMPROJ_MAX_LAYER];   /* idx_out_b, idx_mm2, idx_mm2_b are shared */
    int idx_mm_in_n, idx_mm_in_nb, idx_mm1, idx_mm1_b;
    int n_clamp;
    struct {
        short layer, which;     /* which -1: the projection after the tower */
        int i_lo, i_hi, o_lo, o_hi;
    } cl[MH_MMPROJ_MAX_CLAMP];
    int idx_ds_fc1[MH_MMPROJ_MAX_DEEP], idx_ds_fc1_b[MH_MMPROJ_MAX_DEEP];
    int idx_ds_fc2[MH_MMPROJ_MAX_DEEP], idx_ds_fc2_b[MH_MMPROJ_MAX_DEEP];

    /* lfm3vl: a patchifier, a norm on its rows, then per layer either a gated
     * 3x3 depthwise convolution or grouped attention. The projector is a plain
     * layer norm, a 2x2 merge and two matvecs. */
    int idx_emb_norm;
    int idx_conv_in[MH_MMPROJ_MAX_LAYER], idx_conv_sp[MH_MMPROJ_MAX_LAYER];
    int idx_conv_out[MH_MMPROJ_MAX_LAYER];
} mh_mmproj;

/* Read the file and find every tensor. Returns 0 on success. */
int  mmproj_open(mh_mmproj *p, const char *path, char *err, size_t errcap);
void mmproj_close(mh_mmproj *p);

#endif
