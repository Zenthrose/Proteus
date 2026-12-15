#ifndef MH_REF_FORWARD_H
#define MH_REF_FORWARD_H

#include "model/gguf.h"

/* fully resident, fully double precision reference model */
typedef struct {
    int n_vocab, n_embd, n_layer, n_head, n_head_kv, hd, n_ff;
    double eps, theta, rope_scale;   /* rope_scale 0 or 1: position as given */
    int rope_adj;                    /* 1: adjacent pairs, the llama file layout */
    float *tok_embd;
    float *norm_out, *output;
    float **attn_norm, **norm_ffn, **wq, **wk, **wv, **wo, **w1, **w3, **w2;
    float **q_norm, **k_norm;   /* per head, NULL when the model has none */
    float **bq, **bk, **bv;     /* attention bias, NULL when the model has none */

    /* latent attention and routed experts (deepseek2). A plain llama block has
     * these zeroed, and every branch of the forward pass is chosen by them. */
    int is_mla, is_moe;
    int kv_lora, k_mla, v_mla, rd;             /* mla widths: nope = k_mla - rd */
    int n_expert, n_used, n_ff_exp, n_shared, n_dense;
    double expert_scale, expert_norm, gating;  /* gating 1 = softmax, 2 = sigmoid */
    float **kv_a, **kb, **vb, **kv_a_norm;     /* [layer]: kv_a [ne][kl+rd], k_b [nope][kl],
                                                * v_b [kl][nh*vm], norm [kl] */
    float **gate_inp, **gate_inp_bias;         /* [layer][E], bias [E] or NULL */
    float **gate_exps, **up_exps, **down_exps; /* [layer][E][fe][ne] and [E][ne][fe] */
    float **gate_sh, **up_sh, **down_sh;       /* [layer], shared experts */
    int base_layer;   /* the file layer in slot 0: nonzero when one layer is
                         resident at a time, and the dense/moe switch needs
                         the layer's real number, not its slot */

    /* gemma 4 (is_gemma): its own block, not a llama block with flags. Every
     * layer has a head width, an ffn width, a rope theta and a scalar; a run of
     * layers reads the k/v of an earlier one, some layers see a window, and a
     * per layer token embedding is gated into every layer. */
    int is_gemma;
    int n_layer_file;                 /* layers in the file (state rows) */
    int ple_dim, swa_window, n_swa;
    int *hd_l, *ff_l, *kv_src, *swa;  /* [layer], borrowed from the model */
    float *theta_l, *lscale;          /* [layer]: rope theta, layer scalar */
    float **post_attn, **post_ffw, **post_ple, **inp_gate, **proj;
    float logit_softcap;

    /* lfm3: a hybrid stack of gated short convolution layers and attention
     * layers with a per head gate. The per layer arrays tell them apart. */
    int is_lfm3;
    int ck, lfm_win, lfm_nswa, rot_pairs;   /* conv width, window, rope pairs */
    int *lfm_conv, *lfm_nkv, *lfm_swa;      /* [layer], borrowed from the model */
    float **w_in, **w_ck, **w_co;           /* [layer] the conv block, NULL on attention */
    float **w_ag;                           /* [layer] one gate per head, NULL on conv */
    float **post_a, **post_f;               /* [layer] sandwich norms */
} mh_ref_model;

typedef struct {
    double *k, *v;      /* plain k/v, one row per position per layer */
    double *lat, *kpe;  /* latent attention: the compressed values and the rope key */
    double *g_k, *g_v;  /* gemma: [layer][position][n_head_kv * max head width],
                         * indexed by the layer that owns the k/v */
    double *c_bx;       /* lfm3: [layer][position][n_embd], the b*x history of
                         * every conv layer, so a token run again reuses it */
    int g_kw, n_ctx;
} mh_ref_state;

void mh_ref_state_init(mh_ref_state *s, const mh_ref_model *m, int n_ctx);
void mh_ref_state_free(mh_ref_state *s);
void mh_ref_forward(const mh_ref_model *m, mh_ref_state *s, int token, int pos, double *logits);

/* one layer only, on a residual row the caller holds: this lets a model whose
 * weights do not fit as float go through the reference one layer at a time */
void mh_ref_layer_forward(const mh_ref_model *m, mh_ref_state *s, int l, int pos, double *x);

/* the final norm, the output matrix and the logit cap, for a row built by the
 * calls above */
void mh_ref_output_forward(const mh_ref_model *m, const double *x, double *logits);

/* one gemma layer over `np` residual rows, one per position, all on one set of
 * buffers. `ple` points at this layer's slice of position 0, with `ple_all`
 * values from one position to the next, or it is NULL to leave that block out */
void mh_ref_gemma_layer_rows(const mh_ref_model *m, mh_ref_state *s, int np,
                             double *rows, const double *ple, int ple_all);

/* the per layer token embedding rows of one token, as fwd_ple_prepare builds
 * them: `proj` is the projection of the token embedding, `tok` its own row,
 * both [n_layer * ple_dim]. `out` gets the same width, in double. */
void mh_ref_ple_row(int n_embd, double eps, int n_layer, int ple_dim, const float *norm,
                    const float *proj, const float *tok, double *out);

#endif
