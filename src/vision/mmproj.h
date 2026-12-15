/* mmproj.h - the multimodal projector of a vision-language model.
 *
 * The projector is a GGUF file of its own (arch "clip"). It can hold a vision
 * tower, an audio tower, or both. This header opens the file and names every
 * tensor the towers read.
 */
#ifndef MH_MMPROJ_H
#define MH_MMPROJ_H

#include <stddef.h>

#include "model/gguf.h"
#include "model/weightstore.h"

enum { MH_MMPROJ_NONE = 0, MH_MMPROJ_QWEN3VL = 1, MH_MMPROJ_GEMMA4V = 2,
       MH_MMPROJ_KIMIVL = 3, MH_MMPROJ_LFM3VL = 4 };
enum { MH_MMPROJ_AUDIO_NONE = 0, MH_MMPROJ_GEMMA4A = 1, MH_MMPROJ_LFM3A = 2 };

/* the matvecs of a gemma4v block, and the projection after the tower, whose
 * input and output are clamped between limits the file stores */
enum { MH_CL_Q = 0, MH_CL_K, MH_CL_V, MH_CL_O, MH_CL_GATE, MH_CL_UP, MH_CL_DOWN };

/* gemma4a audio matvecs with stored clamp limits */
enum { MH_ACL_Q = 0, MH_ACL_K, MH_ACL_V, MH_ACL_O, MH_ACL_FFN_UP,
       MH_ACL_FFN_DOWN, MH_ACL_FFN_UP1, MH_ACL_FFN_DOWN1, MH_ACL_CONV_PW1,
       MH_ACL_CONV_PW2 };

#define MH_MMPROJ_MAX_LAYER  128
#define MH_MMPROJ_MAX_DEEP   8
#define MH_MMPROJ_MAX_CLAMP  256
#define MH_MMPROJ_MAX_ACLAMP 256

typedef struct {
    int n_embd, n_ff, n_layer, n_head, n_head_kv, hd, n_mel, window, out_dim;
    float eps;

    /* gemma4a */
    int conv_w[2], conv_norm[2], inp_proj, out_w, out_b, mm_proj;
    int ffn_norm[MH_MMPROJ_MAX_LAYER], ffn_up[MH_MMPROJ_MAX_LAYER];
    int ffn_down[MH_MMPROJ_MAX_LAYER], ffn_post[MH_MMPROJ_MAX_LAYER];
    int ffn_norm1[MH_MMPROJ_MAX_LAYER], ffn_up1[MH_MMPROJ_MAX_LAYER];
    int ffn_down1[MH_MMPROJ_MAX_LAYER], ffn_post1[MH_MMPROJ_MAX_LAYER];
    int attn_pre[MH_MMPROJ_MAX_LAYER], attn_q[MH_MMPROJ_MAX_LAYER];
    int attn_k[MH_MMPROJ_MAX_LAYER], attn_v[MH_MMPROJ_MAX_LAYER];
    int attn_out[MH_MMPROJ_MAX_LAYER], attn_post[MH_MMPROJ_MAX_LAYER];
    int per_dim[MH_MMPROJ_MAX_LAYER], per_dim_k[MH_MMPROJ_MAX_LAYER];
    int attn_k_rel[MH_MMPROJ_MAX_LAYER], ln2[MH_MMPROJ_MAX_LAYER];
    int conv_in_norm[MH_MMPROJ_MAX_LAYER], conv_out_norm[MH_MMPROJ_MAX_LAYER];
    int conv_dw[MH_MMPROJ_MAX_LAYER], conv_pw1[MH_MMPROJ_MAX_LAYER];
    int conv_pw2[MH_MMPROJ_MAX_LAYER];
    int n_clamp;
    struct {
        short layer, which;
        int i_lo, i_hi, o_lo, o_hi;
    } cl[MH_MMPROJ_MAX_ACLAMP];

    /* lfm3a */
    int c0w, c0b, c2w, c2b, c3w, c3b, c5w, c5b, c6w, c6b;
    int pre_w, pre_b, post_ln;
    int mm0w, mm0b, mm1w, mm1b, mm3w, mm3b;
    int lf_ln1[MH_MMPROJ_MAX_LAYER], lf_ln2[MH_MMPROJ_MAX_LAYER];
    int lf_pw1[MH_MMPROJ_MAX_LAYER], lf_dw[MH_MMPROJ_MAX_LAYER];
    int lf_pw2[MH_MMPROJ_MAX_LAYER];
    int lf_q[MH_MMPROJ_MAX_LAYER], lf_k[MH_MMPROJ_MAX_LAYER];
    int lf_v[MH_MMPROJ_MAX_LAYER], lf_o[MH_MMPROJ_MAX_LAYER];
    int lf_qn[MH_MMPROJ_MAX_LAYER], lf_kn[MH_MMPROJ_MAX_LAYER];
    int lf_gate[MH_MMPROJ_MAX_LAYER], lf_up[MH_MMPROJ_MAX_LAYER];
    int lf_down[MH_MMPROJ_MAX_LAYER];
} mh_mmproj_audio;

typedef struct {
    mh_gguf g;
    mh_ws   ws;
    char    path[512];
    int     open;
    int     type;
    const char *type_name;
    int     atype;
    const char *atype_name;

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

    /* the audio tower, when the file holds one */
    mh_mmproj_audio a;
} mh_mmproj;

/* Read the file and find every tensor. Returns 0 on success. */
int  mmproj_open(mh_mmproj *p, const char *path, char *err, size_t errcap);
void mmproj_close(mh_mmproj *p);
/* Tensor index by name, or -1 when the file has no such tensor. */
int  mmproj_find_tensor(mh_mmproj *p, const char *name);
/* 1 when the projector carries the lfm3a_gen speech decoder tensors. */
int  mmproj_has_lfm3_gen(mh_mmproj *p);

#endif
