/* mmproj.c - open the projector file and name its tensors. No math here: the
 * tower in vision.c reads whatever this file points at. */
#include "vision/mmproj.h"

#include <math.h>
#include <stdio.h>

#include "core/core.h"
#include "model/gguf.h"
#include "model/weightstore.h"

static void idx_clear(mh_mmproj *p)
{
    p->idx_patch0 = p->idx_patch1 = p->idx_patch_b = p->idx_pos = -1;
    p->idx_mm0 = p->idx_mm0_b = p->idx_mm2 = p->idx_mm2_b = -1;
    p->idx_post_ln = p->idx_post_ln_b = -1;
    for (int i = 0; i < MH_MMPROJ_MAX_LAYER; i++) {
        p->idx_ln1[i] = p->idx_ln1_b[i] = -1;
        p->idx_ln2[i] = p->idx_ln2_b[i] = -1;
        p->idx_qkv[i] = p->idx_qkv_b[i] = -1;
        p->idx_out[i] = p->idx_out_b[i] = -1;
        p->idx_up[i] = p->idx_up_b[i] = -1;
        p->idx_down[i] = p->idx_down_b[i] = -1;
    }
    for (int i = 0; i < MH_MMPROJ_MAX_DEEP; i++) {
        p->idx_ds_norm[i] = p->idx_ds_norm_b[i] = -1;
        p->idx_ds_fc1[i] = p->idx_ds_fc1_b[i] = -1;
        p->idx_ds_fc2[i] = p->idx_ds_fc2_b[i] = -1;
    }
    p->idx_pos2 = p->idx_mm_in = -1;
    p->idx_emb_norm = -1;
    for (int i = 0; i < MH_MMPROJ_MAX_LAYER; i++)
        p->idx_conv_in[i] = p->idx_conv_sp[i] = p->idx_conv_out[i] = -1;
    p->n_head_kv = 0;
    p->pos_rows = 0;
    p->n_clamp = 0;
    p->idx_mm_in_n = p->idx_mm_in_nb = -1;
    p->idx_mm1 = p->idx_mm1_b = p->idx_mm2 = p->idx_mm2_b = -1;
    for (int i = 0; i < MH_MMPROJ_MAX_LAYER; i++) {
        p->idx_q[i] = p->idx_k[i] = p->idx_v[i] = -1;
        p->idx_gate[i] = -1;
        p->idx_qn[i] = p->idx_kn[i] = -1;
        p->idx_post_attn[i] = p->idx_post_ffn[i] = -1;
        p->idx_q_b[i] = p->idx_k_b[i] = p->idx_v_b[i] = -1;
        p->idx_out_b[i] = -1;
    }
}

static int find(mh_mmproj *p, const char *name)
{
    const mh_tensor *t = gguf_find(&p->g, name);
    return t ? (int)(t - p->g.tensors) : -1;
}

int mmproj_find_tensor(mh_mmproj *p, const char *name)
{
    return (p && p->open) ? find(p, name) : -1;
}

int mmproj_has_lfm3_gen(mh_mmproj *p)
{
    return p && p->open && find(p, "a.gen.code.proj_in.weight") >= 0 &&
           find(p, "a.gen.wav.tfm.out_proj.weight") >= 0;
}

/* a tensor that the tower cannot run without */
static int need(mh_mmproj *p, const char *name, char *err, size_t errcap)
{
    int i = find(p, name);
    if (i < 0) snprintf(err, errcap, "%s: missing tensor %s", p->path, name);
    return i;
}

static int need_layer(mh_mmproj *p, const char *fmt, int layer, char *err, size_t errcap)
{
    char name[96];
    snprintf(name, sizeof name, fmt, layer);
    return need(p, name, err, errcap);
}

/* one clamp limit set for a matvec: four values that sit next to the weight.
 * A file without them gets no entry, which means no clamp. */
static void add_clamp(mh_mmproj *p, const char *prefix, int layer, int which)
{
    if (p->n_clamp >= MH_MMPROJ_MAX_CLAMP) return;
    static const char *suffix[4] = { ".input_min", ".input_max", ".output_min", ".output_max" };
    int ids[4];
    int any = 0;
    for (int i = 0; i < 4; i++) {
        char nm[120];
        snprintf(nm, sizeof nm, "%s%s", prefix, suffix[i]);
        ids[i] = find(p, nm);
        if (ids[i] >= 0) any = 1;
    }
    if (!any) return;
    int c = p->n_clamp++;
    p->cl[c].layer = (short)layer;
    p->cl[c].which = (short)which;
    p->cl[c].i_lo = ids[0];
    p->cl[c].i_hi = ids[1];
    p->cl[c].o_lo = ids[2];
    p->cl[c].o_hi = ids[3];
}

/* gemma4v: a patch conv, 16 pre-norm blocks with separate q/k/v, a 3x3 pool
 * and one projection. No deepstack, no post norm, no biases. */
static int open_gemma4v(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    p->n_embd = (int)p->g.n_embd;
    p->n_ff = (int)p->g.n_ff;
    p->n_layer = (int)p->g.n_layer;
    p->n_head = (int)p->g.n_head;
    p->patch = (int)p->g.vision_patch;
    p->merge = (int)p->g.vision_scale;
    if (p->merge <= 0) p->merge = 3;   /* the pool window of this tower */
    p->eps = p->g.vision_eps > 0.0f ? p->g.vision_eps : 1e-6f;
    for (int i = 0; i < 3; i++) {
        p->mean[i] = p->g.vision_mean[i];
        p->std[i] = p->g.vision_std[i] > 0.0f ? p->g.vision_std[i] : 1.0f;
    }
    if (p->n_embd <= 0 || p->n_ff <= 0 || p->n_layer <= 0 || p->n_layer > MH_MMPROJ_MAX_LAYER) {
        snprintf(err, errcap, "%s: the vision sizes are missing or too large (%d layers, "
                              "width %d, feed forward %d)", path, p->n_layer, p->n_embd, p->n_ff);
        return -1;
    }
    if (p->n_head <= 0 || p->n_embd % p->n_head) {
        snprintf(err, errcap, "%s: width %d does not divide into %d heads", path, p->n_embd, p->n_head);
        return -1;
    }
    p->hd = p->n_embd / p->n_head;
    if (p->hd > 64) {
        snprintf(err, errcap, "%s: a head of %d values is wider than this tower allows", path, p->hd);
        return -1;
    }
    if (p->patch <= 0 || p->merge <= 0) {
        snprintf(err, errcap, "%s: patch_size or the pool window is missing", path);
        return -1;
    }

    if ((p->idx_patch0 = need(p, "v.patch_embd.weight", err, errcap)) < 0) return -1;
    if ((p->idx_pos2 = need(p, "v.position_embd.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm_in = need(p, "mm.input_projection.weight", err, errcap)) < 0) return -1;
    p->merge_dim = p->n_embd;
    p->out_dim = (int)p->g.tensors[p->idx_mm_in].ne[1];
    if (p->g.vision_proj_dim && (int)p->g.vision_proj_dim != p->out_dim) {
        snprintf(err, errcap, "%s: projection_dim is %u but the projection gives %d rows per token",
                 path, p->g.vision_proj_dim, p->out_dim);
        return -1;
    }
    p->pos_rows = (int)p->g.tensors[p->idx_pos2].ne[1];
    if (p->pos_rows <= 0) {
        snprintf(err, errcap, "%s: the position table is empty", path);
        return -1;
    }

    for (int l = 0; l < p->n_layer; l++) {
        if ((p->idx_ln1[l] = need_layer(p, "v.blk.%d.ln1.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2[l] = need_layer(p, "v.blk.%d.ln2.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_q[l] = need_layer(p, "v.blk.%d.attn_q.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_k[l] = need_layer(p, "v.blk.%d.attn_k.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_v[l] = need_layer(p, "v.blk.%d.attn_v.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_qn[l] = need_layer(p, "v.blk.%d.attn_q_norm.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_kn[l] = need_layer(p, "v.blk.%d.attn_k_norm.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_out[l] = need_layer(p, "v.blk.%d.attn_out.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_post_attn[l] = need_layer(p, "v.blk.%d.attn_post_norm.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_gate[l] = need_layer(p, "v.blk.%d.ffn_gate.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up[l] = need_layer(p, "v.blk.%d.ffn_up.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down[l] = need_layer(p, "v.blk.%d.ffn_down.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_post_ffn[l] = need_layer(p, "v.blk.%d.ffn_post_norm.weight", l, err, errcap)) < 0) goto fail;
    }
    /* every matvec of the tower carries its own limits, in tensors named for
     * the matvec without the .weight suffix */
    for (int l = 0; l < p->n_layer; l++) {
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.attn_q", l);
        add_clamp(p, nm, l, MH_CL_Q);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_k", l);
        add_clamp(p, nm, l, MH_CL_K);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_v", l);
        add_clamp(p, nm, l, MH_CL_V);
        snprintf(nm, sizeof nm, "v.blk.%d.attn_out", l);
        add_clamp(p, nm, l, MH_CL_O);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_gate", l);
        add_clamp(p, nm, l, MH_CL_GATE);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up", l);
        add_clamp(p, nm, l, MH_CL_UP);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down", l);
        add_clamp(p, nm, l, MH_CL_DOWN);
    }
    add_clamp(p, "mm.input_projection", -1, -1);

    {
        const mh_tensor *pt = &p->g.tensors[p->idx_patch0];
        if (pt->ne[0] != (uint64_t)p->patch || pt->ne[1] != (uint64_t)p->patch ||
            pt->ne[2] != 3 || pt->ne[3] != (uint64_t)p->n_embd) {
            snprintf(err, errcap, "%s: patch embedding is %llux%llux%llux%llu, not %dx%dx3x%d",
                     path, (unsigned long long)pt->ne[0], (unsigned long long)pt->ne[1],
                     (unsigned long long)pt->ne[2], (unsigned long long)pt->ne[3],
                     p->patch, p->patch, p->n_embd);
            goto fail;
        }
        const mh_tensor *pos = &p->g.tensors[p->idx_pos2];
        if (pos->ne[0] != (uint64_t)p->n_embd || pos->ne[2] != 2) {
            snprintf(err, errcap, "%s: the position tables are %llux%llux%llu, not %dx%d x2",
                     path, (unsigned long long)pos->ne[0], (unsigned long long)pos->ne[1],
                     (unsigned long long)pos->ne[2], p->n_embd, p->pos_rows);
            goto fail;
        }
        const mh_tensor *mmp = &p->g.tensors[p->idx_mm_in];
        if (mmp->ne[0] != (uint64_t)p->n_embd) {
            snprintf(err, errcap, "%s: the projection takes %llu values per row, not %d",
                     path, (unsigned long long)mmp->ne[0], p->n_embd);
            goto fail;
        }
    }
    return 0;

fail:
    return -1;
}

/* kimivl: a patch conv with a bias, a 64x64 position grid, 27 pre-norm blocks
 * with layer norms that carry a bias, a 2x2 merge and a two matvec mlp. */
static int open_kimivl(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    p->n_embd = (int)p->g.n_embd;
    p->n_ff = (int)p->g.n_ff;
    p->n_layer = (int)p->g.n_layer;
    p->n_head = (int)p->g.n_head;
    p->patch = (int)p->g.vision_patch;
    p->merge = (int)p->g.vision_scale;
    if (p->merge <= 0) p->merge = 2;   /* the patch merge of this tower */
    p->eps = p->g.vision_eps > 0.0f ? p->g.vision_eps : 1e-5f;
    for (int i = 0; i < 3; i++) {
        p->mean[i] = p->g.vision_mean[i];
        p->std[i] = p->g.vision_std[i] > 0.0f ? p->g.vision_std[i] : 1.0f;
    }
    if (p->n_embd <= 0 || p->n_ff <= 0 || p->n_layer <= 0 || p->n_layer > MH_MMPROJ_MAX_LAYER) {
        snprintf(err, errcap, "%s: the vision sizes are missing or too large (%d layers, "
                              "width %d, feed forward %d)", path, p->n_layer, p->n_embd, p->n_ff);
        return -1;
    }
    if (p->n_head <= 0 || p->n_embd % p->n_head) {
        snprintf(err, errcap, "%s: width %d does not divide into %d heads", path, p->n_embd, p->n_head);
        return -1;
    }
    p->hd = p->n_embd / p->n_head;
    if (p->patch <= 0 || p->merge <= 0) {
        snprintf(err, errcap, "%s: patch_size or the merge size is missing", path);
        return -1;
    }

    if ((p->idx_patch0 = need(p, "v.patch_embd.weight", err, errcap)) < 0) return -1;
    if ((p->idx_patch_b = need(p, "v.patch_embd.bias", err, errcap)) < 0) return -1;
    if ((p->idx_pos = need(p, "v.position_embd.weight", err, errcap)) < 0) return -1;
    if ((p->idx_post_ln = need(p, "v.post_ln.weight", err, errcap)) < 0) return -1;
    if ((p->idx_post_ln_b = need(p, "v.post_ln.bias", err, errcap)) < 0) return -1;
    if ((p->idx_mm_in_n = need(p, "mm.input_norm.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm_in_nb = need(p, "mm.input_norm.bias", err, errcap)) < 0) return -1;
    if ((p->idx_mm1 = need(p, "mm.1.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm1_b = need(p, "mm.1.bias", err, errcap)) < 0) return -1;
    if ((p->idx_mm2 = need(p, "mm.2.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm2_b = need(p, "mm.2.bias", err, errcap)) < 0) return -1;

    for (int l = 0; l < p->n_layer; l++) {
        if ((p->idx_ln1[l] = need_layer(p, "v.blk.%d.ln1.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln1_b[l] = need_layer(p, "v.blk.%d.ln1.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2[l] = need_layer(p, "v.blk.%d.ln2.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2_b[l] = need_layer(p, "v.blk.%d.ln2.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_q[l] = need_layer(p, "v.blk.%d.attn_q.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_q_b[l] = need_layer(p, "v.blk.%d.attn_q.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_k[l] = need_layer(p, "v.blk.%d.attn_k.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_k_b[l] = need_layer(p, "v.blk.%d.attn_k.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_v[l] = need_layer(p, "v.blk.%d.attn_v.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_v_b[l] = need_layer(p, "v.blk.%d.attn_v.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_out[l] = need_layer(p, "v.blk.%d.attn_out.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_out_b[l] = need_layer(p, "v.blk.%d.attn_out.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up[l] = need_layer(p, "v.blk.%d.ffn_up.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up_b[l] = need_layer(p, "v.blk.%d.ffn_up.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down[l] = need_layer(p, "v.blk.%d.ffn_down.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down_b[l] = need_layer(p, "v.blk.%d.ffn_down.bias", l, err, errcap)) < 0) goto fail;
    }

    p->merge_dim = p->n_embd * p->merge * p->merge;
    p->out_dim = (int)p->g.tensors[p->idx_mm2].ne[1];
    if (p->g.vision_proj_dim && (int)p->g.vision_proj_dim != p->out_dim) {
        snprintf(err, errcap, "%s: projection_dim is %u but mm.2 gives %d rows per token",
                 path, p->g.vision_proj_dim, p->out_dim);
        return -1;
    }
    if ((int)p->g.tensors[p->idx_mm1].ne[0] != p->merge_dim ||
        (int)p->g.tensors[p->idx_mm1].ne[1] != p->merge_dim) {
        snprintf(err, errcap, "%s: mm.1 is not %d by %d", path, p->merge_dim, p->merge_dim);
        return -1;
    }
    if ((int)p->g.tensors[p->idx_mm2].ne[0] != p->merge_dim) {
        snprintf(err, errcap, "%s: mm.2 takes %llu values per row, not %d", path,
                 (unsigned long long)p->g.tensors[p->idx_mm2].ne[0], p->merge_dim);
        return -1;
    }
    {
        const mh_tensor *pt = &p->g.tensors[p->idx_patch0];
        if (pt->ne[0] != (uint64_t)p->patch || pt->ne[1] != (uint64_t)p->patch ||
            pt->ne[2] != 3 || pt->ne[3] != (uint64_t)p->n_embd) {
            snprintf(err, errcap, "%s: patch embedding is %llux%llux%llux%llu, not %dx%dx3x%d",
                     path, (unsigned long long)pt->ne[0], (unsigned long long)pt->ne[1],
                     (unsigned long long)pt->ne[2], (unsigned long long)pt->ne[3],
                     p->patch, p->patch, p->n_embd);
            return -1;
        }
        const mh_tensor *pos = &p->g.tensors[p->idx_pos];
        if (pos->ne[0] != (uint64_t)p->n_embd) {
            snprintf(err, errcap, "%s: position embedding is %llu wide, not %d",
                     path, (unsigned long long)pos->ne[0], p->n_embd);
            return -1;
        }
        p->pos_rows = (int)pos->ne[1];
        p->pos_side = (int)(sqrt((double)p->pos_rows) + 0.5);
        if (p->pos_side <= 0 ||
            (uint64_t)p->pos_side * (uint64_t)p->pos_side != (uint64_t)p->pos_rows) {
            snprintf(err, errcap, "%s: %d positions do not form a square grid", path, p->pos_rows);
            return -1;
        }
    }
    return 0;

fail:
    return -1;
}

/* lfm3vl: a patchifier with a temporal pair, a norm on the patch rows, and 14
 * layers that alternate a gated 3x3 depthwise convolution with grouped
 * attention. The projector is a layer norm, a 2x2 merge, one matvec, GELU and
 * the matvec into the text width. There is no learned position table: the
 * attention layers turn a 2D rope instead. */
static int open_lfm3vl(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    p->n_embd = (int)p->g.n_embd;
    p->n_ff = (int)p->g.n_ff;
    p->n_layer = (int)p->g.n_layer;
    p->n_head = (int)p->g.n_head;
    p->n_head_kv = (int)p->g.vision_head_kv;
    p->patch = (int)p->g.vision_patch;
    p->merge = (int)p->g.vision_merge;
    p->image_size = (int)p->g.vision_image_size;
    p->eps = p->g.vision_eps > 0.0f ? p->g.vision_eps : 1e-6f;
    for (int i = 0; i < 3; i++) {
        p->mean[i] = p->g.vision_mean[i];
        p->std[i] = p->g.vision_std[i] > 0.0f ? p->g.vision_std[i] : 1.0f;
    }
    if (p->n_embd <= 0 || p->n_ff <= 0 || p->n_layer <= 0 || p->n_head <= 0 ||
        p->n_layer > MH_MMPROJ_MAX_LAYER) {
        snprintf(err, errcap, "%s: the vision sizes are missing or too large (%d layers, "
                              "width %d, feed forward %d, %d heads)",
                 path, p->n_layer, p->n_embd, p->n_ff, p->n_head);
        return -1;
    }
    if (p->n_embd % p->n_head) {
        snprintf(err, errcap, "%s: width %d does not divide into %d heads",
                 path, p->n_embd, p->n_head);
        return -1;
    }
    p->hd = p->n_embd / p->n_head;
    if (p->n_head_kv <= 0 || p->n_head_kv > p->n_head || p->n_head % p->n_head_kv) {
        snprintf(err, errcap, "%s: %d kv heads do not fit %d heads",
                 path, p->n_head_kv, p->n_head);
        return -1;
    }
    if (p->patch <= 0 || p->merge <= 0 || p->merge > 8) {
        snprintf(err, errcap, "%s: patch_size or spatial_merge_size is missing", path);
        return -1;
    }
    if (p->hd % 4) {
        snprintf(err, errcap, "%s: a head of %d values does not fit the 2D rope", path, p->hd);
        return -1;
    }

    if ((p->idx_patch0 = need(p, "v.patch_embd.weight", err, errcap)) < 0) return -1;
    p->idx_patch1 = find(p, "v.patch_embd.weight.1");
    if ((p->idx_emb_norm = need(p, "v.embedding_norm.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm_in_n = need(p, "mm.input_norm.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm_in_nb = need(p, "mm.input_norm.bias", err, errcap)) < 0) return -1;
    if ((p->idx_mm0 = need(p, "mm.0.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm0_b = need(p, "mm.0.bias", err, errcap)) < 0) return -1;
    if ((p->idx_mm2 = need(p, "mm.2.weight", err, errcap)) < 0) return -1;
    if ((p->idx_mm2_b = need(p, "mm.2.bias", err, errcap)) < 0) return -1;

    for (int l = 0; l < p->n_layer; l++) {
        if ((p->idx_ln1[l] = need_layer(p, "v.blk.%d.ln1.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2[l] = need_layer(p, "v.blk.%d.ln2.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_gate[l] = need_layer(p, "v.blk.%d.ffn_gate.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up[l] = need_layer(p, "v.blk.%d.ffn_up.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down[l] = need_layer(p, "v.blk.%d.ffn_down.weight", l, err, errcap)) < 0) goto fail;
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.conv2d_in_proj.weight", l);
        p->idx_conv_in[l] = find(p, nm);
        if (p->idx_conv_in[l] >= 0) {
            if ((p->idx_conv_sp[l] = need_layer(p, "v.blk.%d.conv2d_spatial.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_conv_out[l] = need_layer(p, "v.blk.%d.conv2d_out_proj.weight", l, err, errcap)) < 0) goto fail;
        } else {
            if ((p->idx_q[l] = need_layer(p, "v.blk.%d.attn_q.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_k[l] = need_layer(p, "v.blk.%d.attn_k.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_v[l] = need_layer(p, "v.blk.%d.attn_v.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_out[l] = need_layer(p, "v.blk.%d.attn_out.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_qn[l] = need_layer(p, "v.blk.%d.attn_q_norm.weight", l, err, errcap)) < 0) goto fail;
            if ((p->idx_kn[l] = need_layer(p, "v.blk.%d.attn_k_norm.weight", l, err, errcap)) < 0) goto fail;
        }
    }

    p->merge_dim = p->n_embd * p->merge * p->merge;
    p->out_dim = (int)p->g.tensors[p->idx_mm2].ne[1];
    if (p->g.vision_proj_dim && (int)p->g.vision_proj_dim != p->out_dim) {
        snprintf(err, errcap, "%s: projection_dim is %u but mm.2 gives %d rows per token",
                 path, p->g.vision_proj_dim, p->out_dim);
        return -1;
    }
    if ((int)p->g.tensors[p->idx_mm0].ne[0] != p->merge_dim ||
        (int)p->g.tensors[p->idx_mm2].ne[0] != (int)p->g.tensors[p->idx_mm0].ne[1]) {
        snprintf(err, errcap, "%s: the projector is not %d wide on both matvecs",
                 path, p->merge_dim);
        return -1;
    }
    {
        const mh_tensor *pt = &p->g.tensors[p->idx_patch0];
        if (pt->ne[0] != (uint64_t)p->patch || pt->ne[1] != (uint64_t)p->patch ||
            pt->ne[2] != 3 || pt->ne[3] != (uint64_t)p->n_embd) {
            snprintf(err, errcap, "%s: patch embedding is %llux%llux%llux%llu, not %dx%dx3x%d",
                     path, (unsigned long long)pt->ne[0], (unsigned long long)pt->ne[1],
                     (unsigned long long)pt->ne[2], (unsigned long long)pt->ne[3],
                     p->patch, p->patch, p->n_embd);
            return -1;
        }
        if (p->idx_patch1 >= 0) {
            const mh_tensor *pt1 = &p->g.tensors[p->idx_patch1];
            if (pt1->ne[0] != pt->ne[0] || pt1->ne[1] != pt->ne[1] ||
                pt1->ne[2] != pt->ne[2] || pt1->ne[3] != pt->ne[3]) {
                snprintf(err, errcap, "%s: the second patch embedding has another shape", path);
                return -1;
            }
        }
    }
    return 0;

fail:
    return -1;
}


static void add_audio_clamp(mh_mmproj *p, int layer, int which, const char *fmt)
{
    if (p->a.n_clamp >= MH_MMPROJ_MAX_ACLAMP) return;
    char prefix[96];
    snprintf(prefix, sizeof prefix, fmt, layer);
    static const char *suffix[4] = { ".input_min", ".input_max", ".output_min", ".output_max" };
    int ids[4], any = 0;
    for (int i = 0; i < 4; i++) {
        char nm[140];
        snprintf(nm, sizeof nm, "%s%s", prefix, suffix[i]);
        ids[i] = find(p, nm);
        if (ids[i] >= 0) any = 1;
    }
    if (!any) return;
    int c = p->a.n_clamp++;
    p->a.cl[c].layer = (short)layer;
    p->a.cl[c].which = (short)which;
    p->a.cl[c].i_lo = ids[0];
    p->a.cl[c].i_hi = ids[1];
    p->a.cl[c].o_lo = ids[2];
    p->a.cl[c].o_hi = ids[3];
}

static int open_gemma4a(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    const mh_gguf *g = &p->g;
    const int L = (int)g->audio_layer;
    p->a.n_embd = (int)g->audio_embd;
    p->a.n_ff = (int)g->audio_ff;
    p->a.n_layer = L;
    p->a.n_head = (int)g->audio_head;
    p->a.n_mel = g->audio_n_mel ? (int)g->audio_n_mel : 128;
    p->a.eps = g->audio_eps > 0.0f ? g->audio_eps : 1e-6f;
    if (p->a.n_embd <= 0 || p->a.n_ff <= 0 || L <= 0 || L > MH_MMPROJ_MAX_LAYER ||
        p->a.n_head <= 0 || p->a.n_embd % p->a.n_head) {
        snprintf(err, errcap, "%s: bad gemma4a audio sizes (%d layers, width %d, ffn %d, %d heads)",
                 path, L, p->a.n_embd, p->a.n_ff, p->a.n_head);
        return -1;
    }
    p->a.hd = p->a.n_embd / p->a.n_head;
    if ((p->a.conv_w[0] = need(p, "a.conv1d.0.weight", err, errcap)) < 0) return -1;
    if ((p->a.conv_norm[0] = need(p, "a.conv1d.0.norm.weight", err, errcap)) < 0) return -1;
    if ((p->a.conv_w[1] = need(p, "a.conv1d.1.weight", err, errcap)) < 0) return -1;
    if ((p->a.conv_norm[1] = need(p, "a.conv1d.1.norm.weight", err, errcap)) < 0) return -1;
    if ((p->a.inp_proj = need(p, "a.input_projection.weight", err, errcap)) < 0) return -1;
    if ((p->a.out_w = need(p, "a.pre_encode.out.weight", err, errcap)) < 0) return -1;
    p->a.out_b = find(p, "a.pre_encode.out.bias");
    if (p->a.out_b < 0) p->a.out_b = find(p, "a.pre_encode.out.weight.bias");
    if ((p->a.mm_proj = need(p, "mm.a.input_projection.weight", err, errcap)) < 0) return -1;
    for (int l = 0; l < L; l++) {
        if ((p->a.ffn_norm[l] = need_layer(p, "a.blk.%d.ffn_norm.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_up[l] = need_layer(p, "a.blk.%d.ffn_up.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_down[l] = need_layer(p, "a.blk.%d.ffn_down.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_post[l] = need_layer(p, "a.blk.%d.ffn_post_norm.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_norm1[l] = need_layer(p, "a.blk.%d.ffn_norm_1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_up1[l] = need_layer(p, "a.blk.%d.ffn_up_1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_down1[l] = need_layer(p, "a.blk.%d.ffn_down_1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ffn_post1[l] = need_layer(p, "a.blk.%d.ffn_post_norm_1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_pre[l] = need_layer(p, "a.blk.%d.attn_pre_norm.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_q[l] = need_layer(p, "a.blk.%d.attn_q.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_k[l] = need_layer(p, "a.blk.%d.attn_k.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_v[l] = need_layer(p, "a.blk.%d.attn_v.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_out[l] = need_layer(p, "a.blk.%d.attn_out.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.attn_post[l] = need_layer(p, "a.blk.%d.attn_post_norm.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.per_dim[l] = need_layer(p, "a.blk.%d.per_dim_scale.weight", l, err, errcap)) < 0) return -1;
        char nm[96];
        snprintf(nm, sizeof nm, "a.blk.%d.per_dim_k_scale.weight", l);
        p->a.per_dim_k[l] = find(p, nm);
        if ((p->a.attn_k_rel[l] = need_layer(p, "a.blk.%d.attn_k_rel.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.ln2[l] = need_layer(p, "a.blk.%d.ln2.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.conv_in_norm[l] = need_layer(p, "a.blk.%d.conv_norm.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.conv_out_norm[l] = need_layer(p, "a.blk.%d.norm_conv.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.conv_dw[l] = need_layer(p, "a.blk.%d.conv_dw.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.conv_pw1[l] = need_layer(p, "a.blk.%d.conv_pw1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.conv_pw2[l] = need_layer(p, "a.blk.%d.conv_pw2.weight", l, err, errcap)) < 0) return -1;
        add_audio_clamp(p, l, MH_ACL_Q, "a.blk.%d.attn_q");
        add_audio_clamp(p, l, MH_ACL_K, "a.blk.%d.attn_k");
        add_audio_clamp(p, l, MH_ACL_V, "a.blk.%d.attn_v");
        add_audio_clamp(p, l, MH_ACL_O, "a.blk.%d.attn_out");
        add_audio_clamp(p, l, MH_ACL_FFN_UP, "a.blk.%d.ffn_up");
        add_audio_clamp(p, l, MH_ACL_FFN_DOWN, "a.blk.%d.ffn_down");
        add_audio_clamp(p, l, MH_ACL_FFN_UP1, "a.blk.%d.ffn_up_1");
        add_audio_clamp(p, l, MH_ACL_FFN_DOWN1, "a.blk.%d.ffn_down_1");
        add_audio_clamp(p, l, MH_ACL_CONV_PW1, "a.blk.%d.conv_pw1");
        add_audio_clamp(p, l, MH_ACL_CONV_PW2, "a.blk.%d.conv_pw2");
    }
    const int OD = (int)p->g.tensors[p->a.mm_proj].ne[1];
    if ((int)p->g.tensors[p->a.out_w].ne[1] != OD || OD != p->a.n_embd + 512) {
        snprintf(err, errcap, "%s: the gemma4a output projection does not match the text width", path);
        return -1;
    }
    if (g->audio_proj_dim && (int)g->audio_proj_dim != OD) {
        snprintf(err, errcap, "%s: audio_proj_dim is %u but the audio projector gives %d",
                 path, g->audio_proj_dim, OD);
        return -1;
    }
    if (p->type != MH_MMPROJ_NONE && p->out_dim != OD) {
        snprintf(err, errcap, "%s: the audio width %d differs from the vision width %d",
                 path, OD, p->out_dim);
        return -1;
    }
    p->a.out_dim = OD;
    if (p->type == MH_MMPROJ_NONE) p->out_dim = OD;
    return 0;
}

static int open_lfm3a(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    const mh_gguf *g = &p->g;
    const int L = (int)g->audio_layer;
    p->a.n_embd = (int)g->audio_embd;
    p->a.n_ff = (int)g->audio_ff;
    p->a.n_layer = L;
    p->a.n_head = (int)g->audio_head;
    p->a.n_head_kv = (int)g->audio_head_kv;
    p->a.n_mel = g->audio_n_mel ? (int)g->audio_n_mel : 128;
    p->a.window = g->audio_window ? (int)g->audio_window : 32;
    p->a.eps = g->audio_eps > 0.0f ? g->audio_eps : 1e-5f;
    if (p->a.n_embd <= 0 || p->a.n_ff <= 0 || L <= 0 || L > MH_MMPROJ_MAX_LAYER ||
        p->a.n_head <= 0 || p->a.n_head_kv <= 0 || p->a.n_head % p->a.n_head_kv ||
        p->a.n_embd % p->a.n_head || p->a.n_mel % 8) {
        snprintf(err, errcap, "%s: bad lfm3a audio sizes (%d layers, width %d, ffn %d, %d heads)",
                 path, L, p->a.n_embd, p->a.n_ff, p->a.n_head);
        return -1;
    }
    p->a.hd = p->a.n_embd / p->a.n_head;
    if ((p->a.c0w = need(p, "a.conv1d.0.weight", err, errcap)) < 0) return -1;
    if ((p->a.c0b = need(p, "a.conv1d.0.bias", err, errcap)) < 0) return -1;
    if ((p->a.c2w = need(p, "a.conv1d.2.weight", err, errcap)) < 0) return -1;
    if ((p->a.c2b = need(p, "a.conv1d.2.bias", err, errcap)) < 0) return -1;
    if ((p->a.c3w = need(p, "a.conv1d.3.weight", err, errcap)) < 0) return -1;
    if ((p->a.c3b = need(p, "a.conv1d.3.bias", err, errcap)) < 0) return -1;
    if ((p->a.c5w = need(p, "a.conv1d.5.weight", err, errcap)) < 0) return -1;
    if ((p->a.c5b = need(p, "a.conv1d.5.bias", err, errcap)) < 0) return -1;
    if ((p->a.c6w = need(p, "a.conv1d.6.weight", err, errcap)) < 0) return -1;
    if ((p->a.c6b = need(p, "a.conv1d.6.bias", err, errcap)) < 0) return -1;
    if ((p->a.pre_w = need(p, "a.pre_encode.out.weight", err, errcap)) < 0) return -1;
    if ((p->a.pre_b = need(p, "a.pre_encode.out.bias", err, errcap)) < 0) return -1;
    if ((p->a.post_ln = need(p, "a.post_ln.weight", err, errcap)) < 0) return -1;
    if ((p->a.mm0w = need(p, "mm.a.mlp.0.weight", err, errcap)) < 0) return -1;
    if ((p->a.mm0b = need(p, "mm.a.mlp.0.bias", err, errcap)) < 0) return -1;
    if ((p->a.mm1w = need(p, "mm.a.mlp.1.weight", err, errcap)) < 0) return -1;
    if ((p->a.mm1b = need(p, "mm.a.mlp.1.bias", err, errcap)) < 0) return -1;
    if ((p->a.mm3w = need(p, "mm.a.mlp.3.weight", err, errcap)) < 0) return -1;
    if ((p->a.mm3b = need(p, "mm.a.mlp.3.bias", err, errcap)) < 0) return -1;
    for (int l = 0; l < L; l++) {
        if ((p->a.lf_ln1[l] = need_layer(p, "a.blk.%d.ln1.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.lf_ln2[l] = need_layer(p, "a.blk.%d.ln2.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.lf_gate[l] = need_layer(p, "a.blk.%d.ffn_gate.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.lf_up[l] = need_layer(p, "a.blk.%d.ffn_up.weight", l, err, errcap)) < 0) return -1;
        if ((p->a.lf_down[l] = need_layer(p, "a.blk.%d.ffn_down.weight", l, err, errcap)) < 0) return -1;
        char nm[96];
        snprintf(nm, sizeof nm, "a.blk.%d.conv_dw.weight", l);
        p->a.lf_dw[l] = find(p, nm);
        if (p->a.lf_dw[l] >= 0) {
            if ((p->a.lf_pw1[l] = need_layer(p, "a.blk.%d.conv_pw1.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_pw2[l] = need_layer(p, "a.blk.%d.conv_pw2.weight", l, err, errcap)) < 0) return -1;
            p->a.lf_q[l] = p->a.lf_k[l] = p->a.lf_v[l] = p->a.lf_o[l] = -1;
            p->a.lf_qn[l] = p->a.lf_kn[l] = -1;
        } else {
            if ((p->a.lf_q[l] = need_layer(p, "a.blk.%d.attn_q.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_k[l] = need_layer(p, "a.blk.%d.attn_k.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_v[l] = need_layer(p, "a.blk.%d.attn_v.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_o[l] = need_layer(p, "a.blk.%d.attn_out.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_qn[l] = need_layer(p, "a.blk.%d.attn_q_norm.weight", l, err, errcap)) < 0) return -1;
            if ((p->a.lf_kn[l] = need_layer(p, "a.blk.%d.attn_k_norm.weight", l, err, errcap)) < 0) return -1;
            p->a.lf_pw1[l] = p->a.lf_pw2[l] = -1;
        }
    }
    const int OD = (int)p->g.tensors[p->a.mm3w].ne[1];
    if (g->audio_proj_dim && (int)g->audio_proj_dim != OD) {
        snprintf(err, errcap, "%s: audio_proj_dim is %u but the audio projector gives %d",
                 path, g->audio_proj_dim, OD);
        return -1;
    }
    if (p->type != MH_MMPROJ_NONE && p->out_dim != OD) {
        snprintf(err, errcap, "%s: the audio width %d differs from the vision width %d",
                 path, OD, p->out_dim);
        return -1;
    }
    p->a.out_dim = OD;
    if (p->type == MH_MMPROJ_NONE) p->out_dim = OD;
    return 0;
}

int mmproj_open(mh_mmproj *p, const char *path, char *err, size_t errcap)
{
    memset(p, 0, sizeof *p);
    p->ws.fd = -1;
    idx_clear(p);

    if (gguf_load(&p->g, path, err, errcap) != 0) return -1;
    snprintf(p->path, sizeof p->path, "%s", path);

    if (!p->g.has_vision && !p->g.has_audio) {
        snprintf(err, errcap, "%s: no vision or audio encoder in this file", path);
        goto fail;
    }
    p->type = MH_MMPROJ_NONE;
    p->type_name = p->g.mmproj_type[0] ? p->g.mmproj_type : "none";
    p->atype = MH_MMPROJ_AUDIO_NONE;
    p->atype_name = "none";
    if (!p->g.has_vision) goto open_audio;
    if (strcmp(p->type_name, "gemma4v") == 0) {
        p->type = MH_MMPROJ_GEMMA4V;
        if (open_gemma4v(p, path, err, errcap) != 0) goto fail;
        goto open_audio;
    }
    if (strcmp(p->type_name, "kimivl") == 0) {
        p->type = MH_MMPROJ_KIMIVL;
        if (open_kimivl(p, path, err, errcap) != 0) goto fail;
        goto open_audio;
    }
    if (strcmp(p->type_name, "lfm3vl") == 0) {
        p->type = MH_MMPROJ_LFM3VL;
        if (open_lfm3vl(p, path, err, errcap) != 0) goto fail;
        goto open_audio;
    }
    if (strcmp(p->type_name, "qwen3vl_merger") != 0) {
        if (!p->g.mmproj_type[0])
            snprintf(err, errcap, "%s: there is no clip.projector_type key, so this build "
                                  "cannot tell what the tower is; it runs qwen3vl_merger, "
                                  "gemma4v, kimivl and lfm3vl", path);
        else
            snprintf(err, errcap, "%s: projector \"%s\" is not supported yet; this build runs "
                                  "qwen3vl_merger, gemma4v, kimivl and lfm3vl", path, p->type_name);
        goto fail;
    }
    p->type = MH_MMPROJ_QWEN3VL;

    p->n_embd = (int)p->g.n_embd;
    p->n_ff = (int)p->g.n_ff;
    p->n_layer = (int)p->g.n_layer;
    p->n_head = (int)p->g.n_head;
    p->patch = (int)p->g.vision_patch;
    p->merge = (int)p->g.vision_merge;
    p->image_size = (int)p->g.vision_image_size;
    p->eps = p->g.vision_eps > 0.0f ? p->g.vision_eps : 1e-6f;
    for (int i = 0; i < 3; i++) {
        p->mean[i] = p->g.vision_mean[i];
        p->std[i] = p->g.vision_std[i] > 0.0f ? p->g.vision_std[i] : 1.0f;
    }
    if (p->n_embd <= 0 || p->n_ff <= 0 || p->n_layer <= 0 || p->n_head <= 0 ||
        p->n_layer > MH_MMPROJ_MAX_LAYER) {
        snprintf(err, errcap, "%s: the vision sizes are missing or too large (%d layers, "
                              "width %d, feed forward %d, %d heads)",
                 path, p->n_layer, p->n_embd, p->n_ff, p->n_head);
        goto fail;
    }
    if (p->n_embd % p->n_head) {
        snprintf(err, errcap, "%s: width %d does not divide into %d heads",
                 path, p->n_embd, p->n_head);
        goto fail;
    }
    p->hd = p->n_embd / p->n_head;
    if (p->patch <= 0 || p->merge <= 0) {
        snprintf(err, errcap, "%s: patch_size or spatial_merge_size is missing", path);
        goto fail;
    }

    if ((p->idx_patch0 = need(p, "v.patch_embd.weight", err, errcap)) < 0) goto fail;
    p->idx_patch1 = find(p, "v.patch_embd.weight.1");
    if ((p->idx_patch_b = need(p, "v.patch_embd.bias", err, errcap)) < 0) goto fail;
    if ((p->idx_pos = need(p, "v.position_embd.weight", err, errcap)) < 0) goto fail;
    if ((p->idx_post_ln = need(p, "v.post_ln.weight", err, errcap)) < 0) goto fail;
    if ((p->idx_post_ln_b = need(p, "v.post_ln.bias", err, errcap)) < 0) goto fail;
    if ((p->idx_mm0 = need(p, "mm.0.weight", err, errcap)) < 0) goto fail;
    if ((p->idx_mm0_b = need(p, "mm.0.bias", err, errcap)) < 0) goto fail;
    if ((p->idx_mm2 = need(p, "mm.2.weight", err, errcap)) < 0) goto fail;
    if ((p->idx_mm2_b = need(p, "mm.2.bias", err, errcap)) < 0) goto fail;

    for (int l = 0; l < p->n_layer; l++) {
        if ((p->idx_ln1[l] = need_layer(p, "v.blk.%d.ln1.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln1_b[l] = need_layer(p, "v.blk.%d.ln1.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2[l] = need_layer(p, "v.blk.%d.ln2.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_ln2_b[l] = need_layer(p, "v.blk.%d.ln2.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_qkv[l] = need_layer(p, "v.blk.%d.attn_qkv.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_qkv_b[l] = need_layer(p, "v.blk.%d.attn_qkv.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_out[l] = need_layer(p, "v.blk.%d.attn_out.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_out_b[l] = need_layer(p, "v.blk.%d.attn_out.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up[l] = need_layer(p, "v.blk.%d.ffn_up.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_up_b[l] = need_layer(p, "v.blk.%d.ffn_up.bias", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down[l] = need_layer(p, "v.blk.%d.ffn_down.weight", l, err, errcap)) < 0) goto fail;
        if ((p->idx_down_b[l] = need_layer(p, "v.blk.%d.ffn_down.bias", l, err, errcap)) < 0) goto fail;
    }

    /* the shapes that the tower's loops depend on */
    const mh_tensor *pt = &p->g.tensors[p->idx_patch0];
    if (pt->ne[0] != (uint64_t)p->patch || pt->ne[1] != (uint64_t)p->patch ||
        pt->ne[2] != 3 || pt->ne[3] != (uint64_t)p->n_embd) {
        snprintf(err, errcap, "%s: patch embedding is %llux%llux%llux%llu, not %dx%dx3x%d",
                 path, (unsigned long long)pt->ne[0], (unsigned long long)pt->ne[1],
                 (unsigned long long)pt->ne[2], (unsigned long long)pt->ne[3],
                 p->patch, p->patch, p->n_embd);
        goto fail;
    }
    if (p->idx_patch1 >= 0) {
        const mh_tensor *pt1 = &p->g.tensors[p->idx_patch1];
        if (pt1->ne[0] != pt->ne[0] || pt1->ne[1] != pt->ne[1] ||
            pt1->ne[2] != pt->ne[2] || pt1->ne[3] != pt->ne[3]) {
            snprintf(err, errcap, "%s: the second patch embedding has another shape", path);
            goto fail;
        }
    }
    const mh_tensor *qkv = &p->g.tensors[p->idx_qkv[0]];
    if (qkv->ne[0] != (uint64_t)p->n_embd || qkv->ne[1] != (uint64_t)(3 * p->n_embd)) {
        snprintf(err, errcap, "%s: attn_qkv is %llux%llu, not %dx%d",
                 path, (unsigned long long)qkv->ne[0], (unsigned long long)qkv->ne[1],
                 p->n_embd, 3 * p->n_embd);
        goto fail;
    }
    const mh_tensor *pos = &p->g.tensors[p->idx_pos];
    if (pos->ne[0] != (uint64_t)p->n_embd) {
        snprintf(err, errcap, "%s: position embedding is %llu wide, not %d",
                 path, (unsigned long long)pos->ne[0], p->n_embd);
        goto fail;
    }
    p->pos_count = (int)pos->ne[1];
    p->pos_side = (int)(sqrt((double)p->pos_count) + 0.5);
    if (p->pos_side <= 0 || (uint64_t)p->pos_side * (uint64_t)p->pos_side != pos->ne[1]) {
        snprintf(err, errcap, "%s: %d positions do not form a square grid", path, p->pos_count);
        goto fail;
    }
    const mh_tensor *mm0 = &p->g.tensors[p->idx_mm0];
    const mh_tensor *mm2 = &p->g.tensors[p->idx_mm2];
    if (mm0->ne[0] != (uint64_t)(p->n_embd * p->merge * p->merge)) {
        snprintf(err, errcap, "%s: mm.0 takes %llu values per row, not %d (a %dx%d merge)",
                 path, (unsigned long long)mm0->ne[0], p->n_embd * p->merge * p->merge,
                 p->merge, p->merge);
        goto fail;
    }
    p->merge_dim = (int)mm0->ne[1];
    if (mm2->ne[0] != (uint64_t)p->merge_dim) {
        snprintf(err, errcap, "%s: mm.2 takes %llu values per row, not %d",
                 path, (unsigned long long)mm2->ne[0], p->merge_dim);
        goto fail;
    }
    p->out_dim = (int)mm2->ne[1];
    if (p->g.vision_proj_dim && (int)p->g.vision_proj_dim != p->out_dim) {
        snprintf(err, errcap, "%s: projection_dim is %u but mm.2 gives %d rows per token",
                 path, p->g.vision_proj_dim, p->out_dim);
        goto fail;
    }

    /* deepstack: the layers whose output the text model also reads */
    p->n_deep = 0;
    for (int i = 0; i < p->g.n_tensors && p->n_deep < MH_MMPROJ_MAX_DEEP; i++) {
        const char *nm = p->g.tensors[i].name;
        if (strncmp(nm, "v.deepstack.", 12) != 0) continue;
        int layer = atoi(nm + 12);
        int seen = 0;
        for (int k = 0; k < p->n_deep; k++) if (p->deep_layer[k] == layer) seen = 1;
        if (seen || layer < 0 || layer >= p->n_layer) continue;
        int d = p->n_deep;
        char name[96];
        snprintf(name, sizeof name, "v.deepstack.%d.norm.weight", layer);
        p->idx_ds_norm[d] = find(p, name);
        snprintf(name, sizeof name, "v.deepstack.%d.norm.bias", layer);
        p->idx_ds_norm_b[d] = find(p, name);
        snprintf(name, sizeof name, "v.deepstack.%d.fc1.weight", layer);
        p->idx_ds_fc1[d] = find(p, name);
        snprintf(name, sizeof name, "v.deepstack.%d.fc1.bias", layer);
        p->idx_ds_fc1_b[d] = find(p, name);
        snprintf(name, sizeof name, "v.deepstack.%d.fc2.weight", layer);
        p->idx_ds_fc2[d] = find(p, name);
        snprintf(name, sizeof name, "v.deepstack.%d.fc2.bias", layer);
        p->idx_ds_fc2_b[d] = find(p, name);
        if (p->idx_ds_norm[d] < 0 || p->idx_ds_norm_b[d] < 0 || p->idx_ds_fc1[d] < 0 ||
            p->idx_ds_fc1_b[d] < 0 || p->idx_ds_fc2[d] < 0 || p->idx_ds_fc2_b[d] < 0) {
            snprintf(err, errcap, "%s: the deepstack merger of layer %d is incomplete",
                     path, layer);
            goto fail;
        }
        p->deep_layer[d] = layer;
        p->n_deep++;
    }
    if (p->n_deep && (int)p->g.n_deepstack && (int)p->g.n_deepstack != p->n_deep) {
        snprintf(err, errcap, "%s: %d deepstack mergers, but the text model asks for %u",
                 path, p->n_deep, p->g.n_deepstack);
        goto fail;
    }

open_audio:
    if (p->g.has_audio) {
        p->atype_name = p->g.audio_type[0] ? p->g.audio_type : "none";
        if (strcmp(p->atype_name, "gemma4a") == 0) {
            p->atype = MH_MMPROJ_GEMMA4A;
            if (open_gemma4a(p, path, err, errcap) != 0) goto fail;
        } else if (strcmp(p->atype_name, "lfm3a") == 0) {
            p->atype = MH_MMPROJ_LFM3A;
            if (open_lfm3a(p, path, err, errcap) != 0) goto fail;
        } else {
            snprintf(err, errcap, "%s: audio projector \"%s\" is not supported yet; "
                     "this build runs gemma4a and lfm3a", path, p->atype_name);
            goto fail;
        }
    }
    if (p->type == MH_MMPROJ_NONE && p->atype == MH_MMPROJ_AUDIO_NONE) {
        snprintf(err, errcap, "%s: no supported tower in this file", path);
        goto fail;
    }

    if (ws_open_second(&p->ws, path, 16u << 20) != 0) {
        snprintf(err, errcap, "%s: cannot open the weight store", path);
        goto fail;
    }
    p->open = 1;
    p->g.path[0] = 0;   /* the store owns the file now; the header is all we need */

    if (p->type != MH_MMPROJ_NONE) {
        if (p->ws.resident_bytes)
            MH_LOG("mmproj: %s, %s, %d layers, width %d, %d heads of %d, patch %d, merge %d, "
                   "%d deepstack, %d clamps, out %d, resident %.0f MiB",
                   path, p->type_name, p->n_layer, p->n_embd, p->n_head, p->hd, p->patch,
                   p->merge, p->n_deep, p->n_clamp, p->out_dim,
                   (double)p->ws.resident_bytes / 1048576.0);
        else
            MH_LOG("mmproj: %s, %s, %d layers, width %d, %d heads of %d, patch %d, merge %d, "
                   "%d deepstack, %d clamps, out %d, streamed from disk",
                   path, p->type_name, p->n_layer, p->n_embd, p->n_head, p->hd, p->patch,
                   p->merge, p->n_deep, p->n_clamp, p->out_dim);
    }
    if (p->atype != MH_MMPROJ_AUDIO_NONE)
        MH_LOG("mmproj audio: %s, %s, %d layers, width %d, %d heads of %d, %d mel bins, out %d",
               path, p->atype_name, p->a.n_layer, p->a.n_embd, p->a.n_head, p->a.hd,
               p->a.n_mel, p->a.out_dim);
    return 0;

fail:
    mmproj_close(p);
    return -1;
}

void mmproj_close(mh_mmproj *p)
{
    if (!p) return;
    if (p->ws.fd >= 0) ws_close(&p->ws);
    gguf_free(&p->g);
    memset(p, 0, sizeof *p);
    p->ws.fd = -1;
}
