#ifndef MH_FORWARD_H
#define MH_FORWARD_H

#include "math/math.h"
#include "model/gguf.h"
#include "model/weightstore.h"

/* Widest prompt slice. The forward pass indexes fixed per-token arrays with n,
 * so this is the one place that sets the limit. A slice is one pass over the
 * weights, so a wider slice means fewer reads for the same prompt. */
/* values that share one q8 scale in the compressed latent cache. A single
 * scale for a whole 512 value row lost too much: the largest logit error was
 * 1.3e-01. Blocks of 32 are the Q8_0 layout and fit the same idea. */
#define MH_KVQ_GROUP 32

typedef struct {
    const mh_model    *m;
    const mh_backend  *be;
    mh_ws             *ws;
    int n_ctx, n_embd, n_layer, n_head, n_head_kv, hd, n_ff, n_vocab;
    int q_size;
    int max_hd;         /* widest head: the per layer qk norms use this stride */
    size_t *kv_off;     /* [layer] first float of its k/v rows (widths differ) */
    int ple_dim;
    float *post_attn, *post_ffw, *post_ple;  /* [layer][n_embd], gemma only */
    float *ple_norm_w;                       /* [layer][ple_dim] */
    float *ple;                              /* [bat][layer][ple_dim] */
    float *ple_tok, *ple_proj;               /* [layer][ple_dim] scratch */
    /* the per layer input of a whole prompt slice: one read of the gate and of
     * the projection per layer, not one per token */
    float *ple_g;                            /* [MH_BATCH_MAX][ple_dim] */
    float *layer_scale;                      /* [layer] */
    int bat;            /* tokens per prompt slice, 1 means no batching */
    int keep_all_logits; /* 1 keeps every row of the slice (self-test only) */
    int max_dim;        /* widest vector, for the single token buffers */
    int bat_dim;        /* widest per token vector, for the batched buffers */
    float rope_theta, eps, rope_scale;
    int rope_adj;       /* 1: adjacent pairs (2j, 2j+1), the llama file layout */
    /* rope scaling metadata: 0 none, 1 linear, 2 yarn, 3 llama3, 4 dynamic */
    int rope_type;
    float rope_factor, rope_orig_ctx, rope_beta_fast, rope_beta_slow;
    float rope_mscale, rope_attn_factor, rope_low_freq, rope_high_freq;
    float attn_scale;      /* >0: 1/sqrt(query_pre_attn_scalar) */
    float attn_softcap;    /* >0: tanh cap on attention scores */
    /* multimodal rope: sections of the head, one position stream each. All zero
     * means the plain rope of the backend. pos3 is the current slice of
     * positions, three per token, or NULL for one position per token. */
    int mrope[4];
    int mrope_interleaved;   /* 1: streams interleave, 0: one block each */
    const int *pos3;

    float *k_cache, *v_cache;   /* [layer][kv_cap][n_head_kv*hd], per layer offsets */
    /* The same rows as 16-bit halves, on the dense path only: a long context
     * reads these rows for every token, and a half halves that read. The float
     * pointers above stay NULL while these are in use (BENCHMARK.md 9k). */
    uint16_t *k16, *v16;
    int       kv16;
    float    *kvrow;            /* one k or v row as float, for the dot product */
    int   *kvw;                 /* [layer] floats per token in its own k/v rows */
    int    kv_cap;              /* tokens the cache holds now; it grows as needed */
    size_t kv_bytes;            /* bytes of each cache at kv_cap */
    size_t mla_c_bytes, mla_kpe_bytes, mla_cs_bytes;
    float *norm_attn, *norm_ffn, *norm_out; /* small weights, kept resident */
    float *bias_q, *bias_k, *bias_v;        /* [layer][width], NULL when absent */
    float *q_norm, *k_norm;                 /* [layer][head_dim], NULL when absent */

    /* latent attention (deepseek2): the cache holds one compressed latent and
     * one rope key per position, not a k and a v per head. NULL otherwise. */
    float *mla_c, *mla_kpe;      /* [layer][ctx][kv_lora], [layer][ctx][rope_dim] */
    /* compressed latent cache: one int8 row and one float scale per position.
     * Used only when the float cache cannot hold the model's own context. */
    int     kv_q8;
    int8_t *mla_cq;              /* [layer][ctx][kv_lora] */
    float  *mla_cs;              /* [layer][ctx] scale of one row */
    float  *mla_deq;             /* [kv_lora] one row, dequantized */
    float  *mla_wh;              /* [n_head][kv_lora] weighted latent */
    float  *att_h;               /* [n_head][ctx] one attention row per head */
    float *mla_norm;             /* [layer][kv_lora], resident */
    float *qpe;                      /* the rope part of q, per head */
    float *mla_u, *mla_lat, *mla_w;  /* u = k_b . q_nope, latent norm, weighted latent */
    /* the same two products for a whole prompt slice, one weight read per head:
     * u for every token, then the weighted latent of every token. A streamed
     * file read k_b and v_b once per token, 111 times for a 111-token prompt. */
    float *mla_ub;               /* [MH_BATCH_MAX][n_head][kv_lora] */
    float *mla_wb;               /* [MH_BATCH_MAX][n_head][kv_lora] */

    /* routed experts: per token scratch */
    float *moe_g, *moe_w, *moe_ge, *moe_ue, *moe_ae, *moe_de;
    float *moe_d2, *moe_sg, *moe_su, *moe_sa, *moe_sd, *moe_bias, *moe_choice;
    unsigned char *moe_used;

    /* a prompt slice groups its tokens by expert, so each expert matrix is
     * read once per layer and every token that chose it arrives at once */
    float *moe_bg;                  /* [bat][E] router scores */
    float *moe_bw;                  /* [bat][K] weights */
    int   *moe_bsel;                /* [bat][K] chosen experts */
    float *moe_bacc;                /* [bat][n_embd] routed and shared sum */
    float *moe_bge, *moe_bue, *moe_bae;   /* [bat][n_ff_exp] */
    float *moe_bout;                /* [bat][n_embd] one expert's down result */
    float *moe_bsg, *moe_bsu, *moe_bsa;   /* [bat][shared width] */
    float *moe_bsd;                 /* [bat][n_embd] shared expert result */
    float **moe_bxs, **moe_bys;     /* [bat] pointers, gathered per expert */
    float *moe_bwt;                 /* [bat] weight of each gathered token */
    int   *moe_brow;                /* [bat] token index of each gathered row */

    /* lfm3: the gated short convolution keeps its last inputs per conv layer,
     * keyed by position, and the slice buffers the block reads. */
    float *lfm_bc;      /* [MH_BATCH_MAX][3 * n_embd], the in_proj rows */
    float *lfm_bx;      /* [MH_BATCH_MAX][n_embd], B * X */
    float *lfm_cy;      /* [MH_BATCH_MAX][n_embd], C * conv */
    float *conv_bx;     /* [layer][k-1][n_embd], the inputs before this token */
    int   *conv_pos;    /* [layer][k-1], their positions */
    int   *conv_n;      /* [layer], how many of them are valid */
    int    conv_k;      /* the kernel width */
    int    rot_pairs;   /* rope pairs that turn on a global attention layer */

    float *xb, *hn, *q, *kb, *vb, *att, *ao, *gate, *up, *act, *logits;
    float *xb_b, *hn_b, *q_b, *kb_b, *vb_b, *ao_b, *gate_b, *up_b, *act_b;
    float *logits_b;   /* [bat][n_vocab], one row per token of a slice */
    uint64_t scratch_bytes;
} mh_ctx;

/* Stop after this many layers, then run the output step (0 = all layers).
 * --refcheck uses it to compare one layer at a time against the double
 * reference; nothing else sets it, so the normal pass runs every layer. */
extern int g_fwd_layer_limit;

int  fwd_init(mh_ctx *c, const mh_model *m, mh_ws *ws, const mh_backend *be, int n_ctx);

/* rope with adjacent pairs (2j, 2j+1): the layout deepseek2's latent attention
 * asks for. The plain and multimodal ropes turn (j, j + half) instead. */
void mh_rope_pairs(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                   double pos, double theta);
/* Make room for token index pos. The cache grows as tokens arrive, and it may
 * take at most 60% of the memory that is free at that moment. The context
 * length itself is not reduced: this returns -1 only when even one more token
 * does not fit. */
int  fwd_kv_need(mh_ctx *c, int pos);
void fwd_free(mh_ctx *c);

/* Bytes of k/v cache that one token takes, from the model's own widths: the
 * latent and its rope key for deepseek2, or a k row and a v row otherwise.
 * This is what decides how long a context the memory plan can hold. */
size_t mh_kv_bytes_per_token(const mh_model *m);
/* How many tokens that many bytes hold. 0 when the model has no k/v cache. */
int    mh_kv_fit_tokens(const mh_model *m, size_t bytes);
/* The same, for a compressed latent row (deepseek2 only). */
size_t mh_kv_bytes_per_token_mode(const mh_model *m, int q8);
/* The same at one context length: half the bytes when the 16-bit store is on
 * there. This is what the memory plan counts. */
size_t mh_kv_bytes_per_token_ctx(const mh_model *m, int q8, int n_ctx);
/* The longest context the plan can hold, never past n_ctx_max. A length under
 * 128 tokens is refused: n_ctx_max stays and the cache grows until it meets the
 * ceiling. *per gets the bytes one token takes at the length returned. */
int    mh_kv_ctx_fit(const mh_model *m, int q8, size_t allowed, int n_ctx_max,
                     size_t *per);
/* Should the latent cache be compressed? Yes only for latent attention whose
 * float cache at the model's own limit does not fit the plan. MH_KV_Q8=0 or 1
 * forces the answer, for the comparison run. */
int    mh_kv_q8_wanted(const mh_model *m);
/* Should the dense k/v rows be kept as 16-bit halves? Decided from the model
 * shape and the context size; MH_KV16=0 or 1 forces the answer. */
int    mh_kv16_wanted(const mh_model *m, int n_ctx);
/* Forces the 16-bit rows, or keeps the float ones. A check that measures the
 * math itself (--refcheck) sets 0 before fwd_init. */
void   mh_kv_set16(int on);
/* The choice fwd_init reads. Set it before fwd_init, from mh_kv_q8_wanted. */
void   mh_kv_set_q8(int on);

/* What this file is, and how this build runs it: forward path, chunk, k/v
 * store. Both read the file's own metadata, never its name. `describe` gives
 * one line for the run log; `detail` prints the block --inspect shows, and
 * names any 2-D weight type the backend has no matvec for. */
void   mh_profile_describe(const mh_model *m, char *buf, size_t cap);
void   mh_profile_detail(const mh_model *m, const mh_backend *be, FILE *f);
/* Weight block size below which a matvec stays on one thread. Keyed by the
 * model's shape; MH_POOL_MIN_KB pins it, so each variant can be measured. */
size_t mh_profile_pool_min(const mh_model *m);
/* 1: the prompt tile with the prompt tokens in the lanes, 0: the 16-value tile */
int    mh_profile_tile_tokens(const mh_model *m);
/* 1: the prompt tile keeps a second int8 level on every plane of this file */
int    mh_profile_i8_level2(const mh_model *m);
/* Fewest tokens in a prompt slice that use the one-tile kernel. */
int    mh_profile_batch_min(const mh_model *m);
/* Tokens in one prompt slice, at most MH_BATCH_MAX. */
int    mh_profile_batch_max(const mh_model *m);
/* Threads for a weight chunk when the caller gives none. */
int    mh_profile_threads(const mh_model *m);
/* Extra input for a prompt slice that holds an image: rows to use instead of
 * the token embedding, three rope positions per row, and the deepstack rows
 * that the text model adds after its first layers. Any field may be NULL. */
typedef struct {
    const unsigned char *is_img;   /* [n] 1 = this row is an image row */
    const float         *embd;     /* [n][n_embd] the row to use */
    const int           *pos3;     /* [n][3] rope positions */
    const float *const  *deep;     /* [n_deep][n][n_embd] added after layer k */
    int                  n_deep;
} mh_fwd_vl;

/* runs one token at position pos; logits stay valid until the next call */
int  fwd_forward(mh_ctx *c, int token, int pos, float **logits_out);
/* the same slice runner with an image input, for a vision-language model */
int  fwd_forward_vl(mh_ctx *c, const int *tokens, int n, int pos,
                    const mh_fwd_vl *vl, float **logits_out);
/* The same slice runner, and the final row after the output norm (n_embd
 * floats). When want_logits is 0 the output matrix read is skipped. */
int  fwd_forward_vl_hidden(mh_ctx *c, const int *tokens, int n, int pos,
                           const mh_fwd_vl *vl, float **logits_out,
                           float *hidden_out, int want_logits);
/* runs n tokens that start at pos and share each weight read; returns the
 * logits of the last token. n must be 1..c.bat. */
int  fwd_forward_batch(mh_ctx *c, const int *tokens, int n, int pos, float **logits_out);
/* Prompt tokens in one slice for this prompt. The profile's width stays for a
 * file the store holds and for a dense model; a routed model whose weights
 * stream takes the whole prompt (at most MH_BATCH_MAX) in one slice. */
int  fwd_prompt_slice(const mh_ctx *c, int n_prompt);
/* tokens per slice; 1..MH_BATCH_MAX. Logits for every token of the slice go
 * to c.logits_b. A larger request is clamped, never accepted and overflowed. */
int  fwd_set_batch(mh_ctx *c, int n);
const float *fwd_logits_row(const mh_ctx *c, int i);

/* rope with one position stream per section, in pairs. For equal positions it
 * gives the same result as the backend rope. */
void mh_rope_multi(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                   const int pos[3], const int sect[4], int interleaved,
                   double scale, double theta);

/* rope scaling configuration and application. type is 0 none, 1 linear,
 * 2 yarn, 3 llama3, 4 dynamic. adjacent turns (2j, 2j+1) pairs instead of the
 * half-split (j, j + head_dim/2) layout. */
typedef struct {
    int    type;
    double factor, orig_ctx, beta_fast, beta_slow;
    double mscale, attn_factor, low_freq, high_freq;
} mh_rope_cfg;
void mh_rope_scaled(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                    double pos, double theta, const mh_rope_cfg *cfg, int adjacent);
/* Build the rope configuration of one model. */
void mh_rope_cfg_from_model(const mh_model *m, mh_rope_cfg *cfg);

#endif
