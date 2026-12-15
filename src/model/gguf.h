#ifndef MH_GGUF_H
#define MH_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "math/math.h"

typedef struct {
    char     name[96];
    int      type;
    uint32_t n_dims;
    uint64_t ne[4];
    uint64_t offset;    /* absolute file offset of the tensor data */
    size_t   nbytes;
} mh_tensor;

typedef struct {
    char arch[32];
    char name[96];
    char path[512];
    uint32_t n_layer, n_embd, n_ff, n_head, n_head_kv, n_ctx;
    uint32_t key_length, value_length;   /* per head, 0 when the file omits them */
    /* latent attention and experts (deepseek2): all 0 in a plain dense file */
    uint32_t kv_lora, k_mla, v_mla, rope_dim;
    uint32_t n_expert, n_expert_used, n_ff_exp, n_expert_shared, n_dense;
    float    expert_scale;
    int      expert_norm, gating_func;   /* 1 softmax, 2 sigmoid */
    /* gemma: per layer embeddings, shared kv, sliding window */
    uint32_t swa_window, shared_kv, ple_dim, k_swa, v_swa, rd_swa;
    /* lfm3: a hybrid stack. head_count_kv may list one value per layer, with 0
     * for a gated short convolution layer, and shortconv is its kernel width. */
    uint32_t shortconv;
    int     *kv_head;                    /* [n_kv_head] per layer, 0 = conv */
    int      n_kv_head;
    uint32_t vision_head_kv;             /* clip.vision.attention.head_count_kv */
    float    rope_theta_swa, logit_softcap;
    int     *swa;                        /* [n_layer] 1 = sliding window layer */
    int      n_swa;
    float    eps, rope_theta, rope_scale;
    /* rope scaling: 0 none, 1 linear, 2 yarn, 3 llama3, 4 dynamic. factor and
     * original_context_length come from the file; the defaults below match
     * llama.cpp when a key is absent. */
    int      rope_type;
    float    rope_factor, rope_orig_ctx, rope_beta_fast, rope_beta_slow;
    float    rope_mscale, rope_mscale_all_dim, rope_attn_factor;
    float    rope_low_freq, rope_high_freq;
    int      rope_finetuned;
    char     rope_type_name[32];
    /* attention variants used by newer dense models */
    float    query_pre_attn_scalar;      /* >0: 1/sqrt(scalar) instead of 1/sqrt(head_dim) */
    float    attn_logit_softcap;         /* >0: tanh cap on attention scores */
    /* tokenizer.chat_template: the file's chat template, when it has one */
    char    *chat_template;
    /* a multimodal rope: one position stream per section, counts in pairs. all
     * zero for the plain rope every other model uses. */
    uint32_t rope_sect[4];
    /* deepstack: the text model takes extra image rows for its first layers */
    uint32_t n_deepstack;
    /* multimodal projector (arch "clip"): the vision tower of a VL model */
    char     mmproj_type[32];
    int      has_vision;
    int      has_audio;                  /* gemma keeps an audio tower too */
    char     audio_type[32];             /* clip.audio.projector_type */
    uint32_t audio_proj_dim, audio_embd, audio_ff, audio_layer, audio_head;
    uint32_t audio_head_kv, audio_n_mel, audio_window;
    float    audio_eps;
    /* lfm3a_gen speech decoder: projector type and sampling defaults */
    char     gen_audio_type[32];
    float    gen_temp, gen_penalty_repeat;
    int      gen_top_k, gen_penalty_last_n;
    uint32_t vision_image_size, vision_patch, vision_merge, vision_proj_dim;
    uint32_t vision_scale;               /* gemma4v: the pool window */
    float    vision_mean[3], vision_std[3], vision_eps;
    uint32_t alignment;
    int      n_tokens;
    char   **tokens;
    float   *scores;
    int     *tok_types;
    int      n_tok_types;               /* entries in tok_types */
    int      n_merges;
    char   **merges;
    int      bos, eos, add_bos;
    char     tok_model[32];
    char     tok_pre[32];               /* tokenizer.ggml.pre, empty when the file omits it */
    int      n_tensors;
    mh_tensor *tensors;
    uint64_t data_start;
} mh_gguf;

typedef struct {
    mh_gguf g;
    int n_vocab;
    int head_dim;
    int idx_tok_embd, idx_out_norm, idx_output;
    int *idx_attn_norm, *idx_attn_q, *idx_attn_k, *idx_attn_v, *idx_attn_out;
    int *idx_ffn_norm, *idx_ffn_gate, *idx_ffn_up, *idx_ffn_down;
    int has_bias;   /* qwen2 style attention biases */
    int *idx_bias_q, *idx_bias_k, *idx_bias_v;
    /* fused q/k/v projections: a layer with idx_attn_qkv[l] >= 0 reads q, k and
     * v as row slices of that one tensor instead of three separate matrices. */
    int *idx_attn_qkv;
    int *idx_bias_qkv;
    int  has_qkv;
    /* lfm3: 13 gated short convolution layers between the attention ones. The
     * conv layer has no k/v; nf_kv is the attention width of its own layer. */
    int is_lfm3;
    int *is_conv;        /* [layer] 1 = gated short convolution, not attention */
    int *nf_kv;          /* [layer] kv heads of its attention, 0 for a conv layer */
    int *idx_conv_in, *idx_conv_out, *idx_conv_k;   /* [layer] shortconv weights */
    int *idx_attn_gate;  /* [layer] one gate per head, before the out projection */
    int *idx_post_attn_norm, *idx_post_ffn_norm;    /* [layer] sandwich norms */
    int  rot_pairs;      /* rope pairs that turn on a global attention layer */

    int has_qk_norm; /* rmsnorm over each head of q and k, before rope */
    int *idx_q_norm, *idx_k_norm;
    int is_mla;      /* latent attention: one compressed k/v per position */
    int is_moe;      /* routed experts instead of, or after, a dense ffn */
    int q_dim;       /* width of the q matvec output */
    int *idx_kv_a, *idx_kb, *idx_vb, *idx_kv_a_norm;
    int *idx_gate_inp, *idx_gate_inp_bias, *idx_gate_exps, *idx_up_exps, *idx_down_exps;
    int *idx_gate_sh, *idx_up_sh, *idx_down_sh;

    /* gemma block: every layer has its own head width, ffn width and rope */
    int is_ple;                  /* per layer token embeddings */
    int *hd_layer, *ff_layer, *kv_src, *rd_layer;
    float *theta_layer, *layer_scale;
    int max_hd, max_ff, max_qdim;
    int idx_ple_tok, idx_ple_proj, idx_ple_norm, idx_rope_freqs;
    int *idx_layer_scale;
    int *idx_post_attn, *idx_post_ffw, *idx_post_ple, *idx_inp_gate, *idx_proj;
    float embd_scale, logit_softcap;
    float query_scale, attn_softcap;   /* 0: 1/sqrt(head_dim), and no cap */
    int act_gelu;
    int has_sandwich;                /* post-attn and post-ffn norms (gemma2/3 dense) */
    int rope_type;                   /* see mh_gguf.rope_type */
    float rope_factor, rope_orig_ctx, rope_beta_fast, rope_beta_slow;
    float rope_mscale, rope_attn_factor, rope_low_freq, rope_high_freq;
} mh_model;

int  gguf_load(mh_gguf *g, const char *path, char *err, size_t errcap);
void gguf_free(mh_gguf *g);
const mh_tensor *gguf_find(const mh_gguf *g, const char *name);

int  mh_model_load(mh_model *m, const char *path, char *err, size_t errcap);
void mh_model_free(mh_model *m);

/* our own GGUF writer, used to build the tiny test model */
/* style 0: a llama block. style 1: latent attention and routed experts, the
 * shape of deepseek2, so the new math meets the double reference too. */
int gguf_write_test_model(const char *path, uint32_t seed, int style, char *err, size_t errcap);

/* a tiny lfm3vl projector: a patchifier, one conv layer, one attention layer and
 * the 2x2 merge. It is not a language model and holds no tokenizer. */
int gguf_write_test_mmproj(const char *path, uint32_t seed, char *err, size_t errcap);

#endif
