/* math.h - weight formats, backend table, dispatch, double reference. */
#ifndef MH_MATH_H
#define MH_MATH_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MH_QK   32   /* block size for Q4_0 / Q8_0 */
#define MH_QK_K 256  /* block size for Q4_K */

typedef struct {
    uint16_t d;
    uint8_t  qs[16];
} mh_block_q4_0;                 /* 18 bytes, 32 weights */

typedef struct {
    uint16_t d;
    int8_t   qs[32];
} mh_block_q8_0;                 /* 34 bytes, 32 weights */

/* K-quants: 256 weights per super block. The field order is the on-disk
 * GGUF/ggml layout, not a local choice. */
typedef struct {
    uint8_t  scales[16];             /* 16 groups of 16: low nibble scale, high nibble min */
    uint8_t  qs[64];                 /* 2 bits per weight */
    uint16_t d;                      /* super block scale */
    uint16_t dmin;                   /* super block min scale */
} mh_block_q2_k;                 /* 84 bytes, 256 weights */

typedef struct {
    uint8_t  hmask[32];              /* high bit of each 3-bit weight */
    uint8_t  qs[64];                 /* low 2 bits of each weight */
    uint8_t  scales[12];             /* 16 signed 6-bit scales, packed */
    uint16_t d;                      /* super block scale */
} mh_block_q3_k;                 /* 110 bytes, 256 weights */

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];             /* 8 groups of 32: 6-bit scale and min */
    uint8_t  qh[32];                 /* high bit of each 5-bit weight */
    uint8_t  qs[128];                /* 4 low bits per weight */
} mh_block_q5_k;                 /* 176 bytes, 256 weights */

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} mh_block_q4_k;                 /* 144 bytes, 256 weights */

typedef struct {
    uint16_t d;
    uint8_t  qh[4];              /* one high bit per weight */
    uint8_t  qs[16];             /* low nibbles */
} mh_block_q5_0;                 /* 22 bytes, 32 weights */

typedef struct {
    uint8_t  ql[128];            /* low 4 bits */
    uint8_t  qh[64];             /* high 2 bits */
    int8_t   scales[16];         /* one scale per 16 weights */
    uint16_t d;
} mh_block_q6_k;                 /* 210 bytes, 256 weights */

/* container tensor types (GGUF numbers) */
enum {
    MH_T_F32  = 0,
    MH_T_F16  = 1,
    MH_T_Q4_0 = 2,
    MH_T_Q5_0 = 6,
    MH_T_Q8_0 = 8,
    MH_T_Q2_K = 10,
    MH_T_Q3_K = 11,
    MH_T_Q4_K = 12,
    MH_T_Q5_K = 13,
    MH_T_Q6_K = 14,
    MH_T_BF16 = 30
};

/* --- exact float conversions ------------------------------------------------ */
static inline float mh_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 113;
            while (!(mant & 0x400u)) { mant <<= 1; e--; }
            bits = sign | ((uint32_t)e << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t mh_f32_to_f16(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t v = mant >> shift;
        /* round to nearest even */
        if ((mant >> (shift - 1)) & 1) v++;
        return (uint16_t)(sign | v);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) h++; /* round */
    return (uint16_t)h;
}

static inline float mh_bf16_to_f32(uint16_t b)
{
    uint32_t v = (uint32_t)b << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static inline uint16_t mh_f32_to_bf16(float f)
{
    uint32_t v;
    memcpy(&v, &f, 4);
    v += 0x7FFFu + ((v >> 16) & 1u);
    return (uint16_t)(v >> 16);
}

/* --- type helpers ---------------------------------------------------------- */
typedef struct {
    size_t      block_bytes;
    int         block_elems;
    const char *name;
} mh_type_info;

const mh_type_info *mh_type(int type);
size_t mh_type_row_bytes(int type, int n_elems);
int    mh_type_ok(int type, int n_elems);

/* --- backend table --------------------------------------------------------- */
/* Every backend implements every kernel. No backend calls another backend. */
typedef struct mh_backend {
    const char *name;
    const char *req;            /* feature string needed, for --isa and the bench table */

    void  (*rmsnorm)(float *out, const float *x, const float *w, int n, float eps);
    void  (*softmax)(float *x, int n);
    void  (*silu_mul)(float *out, const float *g, const float *u, int n);
    void  (*rope)(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                  double pos, float theta);
    void  (*vec_scale_add)(float *out, const float *a, float s, int n); /* out += a*s */

    float (*dot_f32)(const float *a, const float *b, int n);

    void (*matvec_f32)(float *y, const float *W, const float *x, int n_out, int n_in);
    void (*matvec_f16)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_bf16)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q4_0)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q5_0)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q8_0)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q4_k)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q2_k)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q3_k)(float *y, const void *W, const float *x, int n_out, int n_in);
    void (*matvec_q5_k)(float *y, const void *W, const float *x, int n_out, int n_in);
    /* Opt-in only, and only on a cpu with AVX-VNNI: int8 activations, about
     * 1e-3 relative error. NULL means the backend has no such kernel, and the
     * float kernel above keeps the 2e-5 rule. */
    void (*matvec_q4_k_i8)(float *y, const void *W, const float *x, int n_out, int n_in);
    /* The same kernel with the int8 activations prepared once and shared by
     * every worker of one matvec. NULL means the pool cannot share them and
     * each worker call quantizes its own copy. */
    void *(*i8_prep)(const float *x, int n_in);
    void  (*i8_prep_free)(void *prep);
        void (*matvec_q4_k_i8_pre)(float *y, const void *W, const void *prep,
                                int n_out, int n_in);
    /* The prompt tile of the same int8 kernel: n_tok tokens against one weight
     * block, so the block is read once for every token in the tile. NULL means
     * the prompt path keeps the float tile above. */
    void (*matvec_q4_k_i8_batch)(float *const *y, const void *W,
                                 const float *const *x, int n_tok, int n_out,
                                 int n_in);
    /* The same tile with the activations quantized once per matvec and shared
     * by every worker. The self-quantizing form above redoes that work in each
     * row block, which is 10,000 times a prefill. NULL means the backend has
     * no prepared form. */
    void *(*i8_batch_prep)(const float *const *x, int n_tok, int n_in);
    void  (*i8_batch_prep_free)(void *prep);
    void (*matvec_q4_k_i8_batch_pre)(float *const *y, const void *W, const void *prep,
                                     int n_tok, int n_out, int n_in);
    /* The same prompt tile for a Q4_0 file (gemma): one step per 16 values and
     * a second level, so the codes 0..15 go through vpdpbusd and the -8 centre
     * comes off as 8*sum(x). NULL means the Q4_0 file keeps the float pair
     * path on the prompt. */
    void *(*q4_0_i8_prep)(const float *const *x, int n_tok, int n_in);
    void (*matvec_q4_0_i8_batch_pre)(float *const *y, const void *W, const void *prep,
                                     int n_tok, int n_out, int n_in);
    /* How good this backend's int8 kernel is on this cpu: 2 when it carries
     * the second int8 level (the form that passed the logit gate on every
     * prompt), 1 when it runs the single-level form, 0 when it cannot run at
     * all. NULL means 1: the kernel needs no instruction beyond the backend's
     * own set, so it always can. The caller uses 2 by itself and needs the
     * --int8-act flag for 1. */
    int (*i8_ok)(void);
    void (*matvec_q6_k)(float *y, const void *W, const float *x, int n_out, int n_in);

    /* Two tokens, one weight decode: the codes are unpacked once and used
     * for both x vectors. NULL means the backend has no such kernel and the
     * caller runs matvec twice, once per token. */
    void (*matvec_f16_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_bf16_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q4_0_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q5_0_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q8_0_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q4_k_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q6_k_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q2_k_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q3_k_2)(float *, float *, const void *, const float *, const float *, int, int);
    void (*matvec_q5_k_2)(float *, float *, const void *, const float *, const float *, int, int);

    /* Four tokens, one weight decode. Same idea as the pair slot, one step
     * further: eight accumulator registers are live at once. */
    void (*matvec_q4_k_4)(float *, float *, float *, float *, const void *,
                          const float *, const float *, const float *, const float *, int, int);

    /* A whole prompt tile against one weight block: n_tok vectors, y[t] gets
     * n_out results, and the 4-bit codes are widened to float once for eight
     * tokens. NULL means the caller keeps the pair/quad path. */
    void (*matvec_q4_k_batch)(float *const *y, const void *W, const float *const *x,
                              int n_tok, int n_out, int n_in);

    /* The same batched idea for Q6_K: eight tokens per weight block. NULL
     * means the caller keeps the 2/4-token kernels. */
    void (*matvec_q6_k_batch)(float *const *y, const void *W, const float *const *x,
                              int n_tok, int n_out, int n_in);

    /* Q6_K with three weight rows live and four tokens. NULL means the 8-token
     * Q6_K tile above stays in use. */
    void (*matvec_q6_k_batch3)(float *const *y, const void *W, const float *const *x,
                               int n_tok, int n_out, int n_in);

    /* Three weight rows live and one x load feeding all three: four tokens per
     * tile, twelve accumulators plus three code vectors. NULL means the
     * single-row tiles above stay in use. */
    void (*matvec_q4_k_batch3)(float *const *y, const void *W, const float *const *x,
                               int n_tok, int n_out, int n_in);


    void (*dequant)(float *dst, const void *src, int n, int type);
} mh_backend;

extern const mh_backend mh_be_scalar;
extern const mh_backend mh_be_sse2;
extern const mh_backend mh_be_sse41;
extern const mh_backend mh_be_avx;
extern const mh_backend mh_be_avx2;
extern const mh_backend mh_be_avx512;

void              mh_dispatch_init(void);
const mh_backend *mh_backend_by_name(const char *name);
const mh_backend *mh_backend_best(void);
void              mh_backend_list(FILE *f);
int               mh_backend_usable(const mh_backend *b);
/* The int8 level this backend offers for Q4_K, by the rule the matvec
 * selection uses: 0 when the kernel is absent or the backend's own gate says
 * no, 1 for the single-level form, 2 when it can be the default. */
int               mh_backend_i8_level(const mh_backend *b);
extern const mh_backend *g_be;   /* active backend */
extern int g_int8_act;            /* int8 activations for Q4_K: 0 auto, 1 on, -1 off */
/* 1 when the loaded model is a mixture of experts. The int8 activation kernel
 * stays off for such a model unless --int8-act forces it: on Kimi-VL-A3B the top
 * 100 logits moved up to 8.5e-2, over the 2e-2 gate, and the change did not fall
 * as more planes were held in float, so no plane rule fixes it (BENCHMARK.md 7b). */
extern int g_i8_moe;
extern int mh_i8_calls;           /* int8 kernel calls; the tests reset it to
                                   * prove the kernel was really used */
extern int g_int8_prep;           /* 1: quantize the activations once per matvec */

/* Limits for the opt-in int8 activations. The float path must be within 2e-5
 * per op and 2e-4 per forward; int8 activations cannot reach that, so they
 * have their own numbers, checked at the op level and in the tiny model gate.
 * Logits below MH_I8_LOGIT_FLOOR times the row maximum are skipped: a relative
 * error means nothing where the value is close to zero. */
#define MH_I8_LOGIT_FLOOR 0.10
/* The tiny model forward gate uses the same max-rel bound as the op check:
 * the per-op error adds up over the layers, and 6e-2 is what the op check
 * already promises for this kernel. Measured on the tiny model: 2.3e-2. */
#define MH_I8_FWD_LIMIT   6e-2

/* src/simd/x86/avxvnni/kernels.c. That object is linked into every build, so
 * it carries its own check: mh_vnni_entry_ok() is plain scalar CPUID and
 * returns 0 when AVX-VNNI, AVX2 or the ymm OS state is missing. Ask it before
 * you point a table at these; each call asks it again and returns zeros if it
 * says no. */
int  mh_vnni_entry_ok(void);
/* 2 when the two-level int8 kernel can run on this cpu, else 0 */
int  mh_i8_levels(void);
/* the same test for the AVX-512 backend's int8 kernel */
int  mh_x512_entry_ok(void);
void mh_mv_q4_k_i8_vnni(float *y, const void *W, const float *x, int n_out, int n_in);
/* the same kernel with the activations prepared once and shared by the pool */
void *mh_i8_prep(const float *x, int n_in);
void  mh_i8_prep_free(void *prep);
void  mh_mv_q4_k_i8_pre(float *y, const void *W, const void *prep, int n_out, int n_in);
void  mh_mv_q4_k_i8_batch(float *const *y, const void *W, const float *const *x,
                          int n_tok, int n_out, int n_in);
/* the prompt tile with the activations quantized once per matvec */
void *mh_i8_batch_prep(const float *const *x, int n_tok, int n_in);
void  mh_i8_batch_prep_free(void *prep);
void  mh_mv_q4_k_i8_batch_pre(float *const *y, const void *W, const void *prep,
                              int n_tok, int n_out, int n_in);
/* the same tile for a Q4_0 file (gemma), with its own prepared activations */
void *mh_i8_q4_0_prep(const float *const *x, int n_tok, int n_in);
void  mh_mv_q4_0_i8_batch_pre(float *const *y, const void *W, const void *prep,
                              int n_tok, int n_out, int n_in);
/* 1: the prompt tile with the tokens in the lanes, 0: the 16-value tile */
void  mh_set_i8_tilet(int on);
/* 1: the prompt tile keeps a second int8 level on every plane of this file */
void  mh_set_i8_lv2(int on);

/* --- the eight-row prompt tile (§9r) ---------------------------------------
 * Codes repacked once into a byte per value with eight output rows
 * interleaved, so one prompt read serves eight rows. Built only for a weight
 * file the store holds whole: the copy is twice the size of the nibble blocks.
 * NULL from mh_i8_repack_q4_k means the shape or the cpu cannot use it. */
void *mh_i8_repack_q4_k(const void *W, int n_out, int n_in);
void  mh_i8_repack_free(void *rep);
int   mh_i8_repack_blocks(const void *rep);
void  mh_i8_tile8_block(float *const *y, const void *rep, const void *prep,
                        int n_tok, int n_in, int blk);

/* --- double precision reference (the truth) -------------------------------- */
double mh_ref_dot(const float *a, const float *b, int n);
void   mh_ref_rmsnorm(float *out, const float *x, const float *w, int n, double eps);
void   mh_ref_softmax(float *x, int n);
void   mh_ref_silu_mul(float *out, const float *g, const float *u, int n);
void   mh_ref_rope(float *q, float *k, int n_head, int n_head_kv, int head_dim,
                   double pos, double theta);
void   mh_ref_matvec(float *y, const float *W, const float *x, int n_out, int n_in);
void   mh_ref_dequant(float *dst, const void *src, int n, int type);

/* runs the full op test list for one backend; returns 0 when all pass */
int mh_ref_check_backend(const mh_backend *b, int verbose, char *msg, size_t msgcap);

/* int8 activation kernel: error against the double reference, and speed.
 * Returns the number of failed limits (0 when it passes). */
int mh_ref_check_q4_k_i8(const mh_backend *b, int speed, char *msg, size_t msgcap);
/* the Q4_0 prompt tile: error against the double reference, and speed */
int mh_ref_check_q4_0_i8(const mh_backend *b, int speed, char *msg, size_t msgcap);

#endif
