/* gguf_write.c - our own GGUF writer and block encoders. The encoder side is
 * shared by the tiny test model writer and the standalone quantizer. */
#include "model/gguf.h"
#include "model/gguf_write.h"

#include <math.h>

#include "core/core.h"

typedef struct {
    char name[96];
    int type;
    int n_dims;
    uint64_t ne[4];
    unsigned char *enc;
    size_t bytes;
} wtens;

typedef struct {
    unsigned char *p;
    size_t len, cap;
} buf_t;

static void bput(buf_t *b, const void *src, size_t n)
{
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 65536;
        while (cap < b->len + n) cap *= 2;
        b->p = mh_realloc(b->p, cap);
        b->cap = cap;
    }
    memcpy(b->p + b->len, src, n);
    b->len += n;
}

static void bu32(buf_t *b, uint32_t v) { bput(b, &v, 4); }
static void bu64(buf_t *b, uint64_t v) { bput(b, &v, 8); }
static void bstr(buf_t *b, const char *s)
{
    uint64_t n = strlen(s);
    bu64(b, n);
    bput(b, s, (size_t)n);
}

static uint32_t rng_next(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static float rnd(uint32_t *s)
{
    return (float)((rng_next(s) >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

/* --- quantizers (our own encoders) ---------------------------------------- */

static size_t enc_f32(unsigned char *dst, const float *x, int n)
{
    memcpy(dst, x, (size_t)n * 4);
    return (size_t)n * 4;
}

static size_t enc_f16(unsigned char *dst, const float *x, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t h = mh_f32_to_f16(x[i]);
        memcpy(dst + (size_t)i * 2, &h, 2);
    }
    return (size_t)n * 2;
}

static size_t enc_bf16(unsigned char *dst, const float *x, int n)
{
    for (int i = 0; i < n; i++) {
        uint16_t h = mh_f32_to_bf16(x[i]);
        memcpy(dst + (size_t)i * 2, &h, 2);
    }
    return (size_t)n * 2;
}

static size_t enc_q8_0(unsigned char *dst, const float *x, int n)
{
    int nb = n / MH_QK;
    mh_block_q8_0 *b = (mh_block_q8_0 *)dst;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < MH_QK; j++) amax = MH_MAX(amax, fabsf(x[i * MH_QK + j]));
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        for (int j = 0; j < MH_QK; j++) {
            float v = d > 0.0f ? x[i * MH_QK + j] / d : 0.0f;
            int q = (int)roundf(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            b[i].qs[j] = (int8_t)q;
        }
    }
    return (size_t)nb * sizeof(mh_block_q8_0);
}

static size_t enc_q4_0(unsigned char *dst, const float *x, int n)
{
    int nb = n / MH_QK;
    mh_block_q4_0 *b = (mh_block_q4_0 *)dst;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < MH_QK; j++) amax = MH_MAX(amax, fabsf(x[i * MH_QK + j]));
        /* decoded value = d * (nibble - 8), so d = amax/8 covers [-amax, amax] */
        float d = amax > 0.0f ? amax / 8.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        for (int j = 0; j < MH_QK / 2; j++) {
            int q0 = 8, q1 = 8;
            if (d > 0.0f) {
                q0 = (int)roundf(x[i * MH_QK + j] / d) + 8;
                q1 = (int)roundf(x[i * MH_QK + j + MH_QK / 2] / d) + 8;
            }
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            b[i].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    return (size_t)nb * sizeof(mh_block_q4_0);
}

/* Q4_K, packed the way mh_ref_dequant reads it: eight 32-value groups, one
 * 6-bit scale and one 6-bit min each, against a per-block d and dmin. */
static size_t enc_q4_k(unsigned char *dst, const float *x, int n)
{
    int nb = n / MH_QK_K;
    mh_block_q4_k *b = (mh_block_q4_k *)dst;
    for (int i = 0; i < nb; i++) {
        const float *v = x + (size_t)i * MH_QK_K;
        float sub_d[8], sub_m[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int s = 0; s < 8; s++) {
            float mn = v[s * 32], mx = v[s * 32];
            for (int l = 1; l < 32; l++) {
                if (v[s * 32 + l] < mn) mn = v[s * 32 + l];
                if (v[s * 32 + l] > mx) mx = v[s * 32 + l];
            }
            sub_d[s] = (mx - mn) / 15.0f;
            sub_m[s] = -mn;
            if (sub_d[s] > max_scale) max_scale = sub_d[s];
            if (sub_m[s] > max_min) max_min = sub_m[s];
        }
        float d = max_scale > 0.0f ? max_scale / 63.0f : 0.0f;
        float dm = max_min > 0.0f ? max_min / 63.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        b[i].dmin = mh_f32_to_f16(dm);
        int sc[8], mn6[8];
        for (int s = 0; s < 8; s++) {
            sc[s] = d > 0.0f ? (int)lroundf(sub_d[s] / d) : 0;
            mn6[s] = dm > 0.0f ? (int)lroundf(sub_m[s] / dm) : 0;
            if (sc[s] < 1 && sub_d[s] > 0.0f) sc[s] = 1;
            if (sc[s] > 63) sc[s] = 63;
            if (mn6[s] < 0) mn6[s] = 0;
            if (mn6[s] > 63) mn6[s] = 63;
        }
        /* bytes 0..3: scale 0..3 in the low 6 bits, high 2 of scale 4..7 on top;
         * bytes 4..7: min 0..3 in the low 6 bits, high 2 of min 4..7 on top;
         * bytes 8..11: low 4 bits of scale 4..7 and of min 4..7 */
        for (int j = 0; j < 4; j++) {
            b[i].scales[j] = (uint8_t)((sc[j] & 0x3F) | ((sc[j + 4] >> 4) << 6));
            b[i].scales[j + 4] = (uint8_t)((mn6[j] & 0x3F) | ((mn6[j + 4] >> 4) << 6));
            b[i].scales[j + 8] = (uint8_t)((sc[j + 4] & 0x0F) | ((mn6[j + 4] & 0x0F) << 4));
        }
        for (int s = 0; s < 8; s++) {
            float ds = d * (float)sc[s];
            float off = dm * (float)mn6[s];
            for (int l = 0; l < 32; l++) {
                int q = ds > 0.0f ? (int)lroundf((v[s * 32 + l] + off) / ds) : 0;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                uint8_t *p = &b[i].qs[(s / 2) * 32 + l];
                if (s % 2 == 0) *p = (uint8_t)q;
                else *p |= (uint8_t)(q << 4);
            }
        }
    }
    return (size_t)nb * sizeof(mh_block_q4_k);
}

/* Q5_K: eight 32-value groups, 5-bit codes with a per-group 6-bit scale and
 * min. The scale/min bytes use the same packed layout as Q4_K. */
static size_t enc_q5_k(unsigned char *dst, const float *x, int n)
{
    const int nb = n / MH_QK_K;
    mh_block_q5_k *b = (mh_block_q5_k *)dst;
    for (int i = 0; i < nb; i++) {
        const float *v = x + (size_t)i * MH_QK_K;
        float step[8], minabs[8], max_scale = 0.0f, max_min = 0.0f;
        for (int s = 0; s < 8; s++) {
            float lo = v[s * 32], hi = v[s * 32];
            for (int l = 1; l < 32; l++) {
                if (v[s * 32 + l] < lo) lo = v[s * 32 + l];
                if (v[s * 32 + l] > hi) hi = v[s * 32 + l];
            }
            if (lo > 0.0f) lo = 0.0f;
            step[s] = (hi - lo) / 31.0f;
            minabs[s] = -lo;
            if (step[s] > max_scale) max_scale = step[s];
            if (minabs[s] > max_min) max_min = minabs[s];
        }
        float d = max_scale > 0.0f ? max_scale / 63.0f : 0.0f;
        float dm = max_min > 0.0f ? max_min / 63.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        b[i].dmin = mh_f32_to_f16(dm);
        int ls[8], lm[8];
        for (int s = 0; s < 8; s++) {
            ls[s] = d > 0.0f ? (int)lroundf(step[s] / d) : 0;
            lm[s] = dm > 0.0f ? (int)lroundf(minabs[s] / dm) : 0;
            if (ls[s] > 63) ls[s] = 63;
            if (ls[s] < 0) ls[s] = 0;
            if (lm[s] > 63) lm[s] = 63;
            if (lm[s] < 0) lm[s] = 0;
        }
        memset(b[i].scales, 0, 12);
        for (int s = 0; s < 8; s++) {
            if (s < 4) { b[i].scales[s] = (uint8_t)ls[s]; b[i].scales[s + 4] = (uint8_t)lm[s]; }
            else {
                b[i].scales[s + 4] = (uint8_t)((ls[s] & 0xF) | ((lm[s] & 0xF) << 4));
                b[i].scales[s - 4] |= (uint8_t)((ls[s] >> 4) << 6);
                b[i].scales[s] |= (uint8_t)((lm[s] >> 4) << 6);
            }
        }
        int L[MH_QK_K];
        for (int s = 0; s < 8; s++) {
            float ds = d * (float)ls[s];
            float off = dm * (float)lm[s];
            for (int l = 0; l < 32; l++) {
                int q = ds > 0.0f ? (int)lroundf((v[s * 32 + l] + off) / ds) : 0;
                if (q < 0) q = 0;
                if (q > 31) q = 31;
                L[s * 32 + l] = q;
            }
        }
        memset(b[i].qh, 0, sizeof b[i].qh);
        uint8_t *qs = b[i].qs;
        uint8_t m1 = 1, m2 = 2;
        for (int nn = 0; nn < MH_QK_K; nn += 64) {
            for (int l = 0; l < 32; l++) {
                int l1 = L[nn + l];
                if (l1 > 15) { l1 -= 16; b[i].qh[l] |= m1; }
                int l2 = L[nn + l + 32];
                if (l2 > 15) { l2 -= 16; b[i].qh[l] |= m2; }
                qs[l] = (uint8_t)(l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
            qs += 32;
        }
    }
    return (size_t)nb * sizeof(mh_block_q5_k);
}

/* Q3_K: 16 groups of 16, signed 3-bit codes around zero and a 6-bit signed
 * scale per group. */
static size_t enc_q3_k(unsigned char *dst, const float *x, int n)
{
    const int nb = n / MH_QK_K;
    mh_block_q3_k *b = (mh_block_q3_k *)dst;
    for (int i = 0; i < nb; i++) {
        const float *v = x + (size_t)i * MH_QK_K;
        float step[16], max_scale = 0.0f;
        for (int g = 0; g < 16; g++) {
            float amax = 0.0f;
            for (int l = 0; l < 16; l++) {
                float a = fabsf(v[g * 16 + l]);
                if (a > amax) amax = a;
            }
            step[g] = amax / 3.0f;
            if (step[g] > max_scale) max_scale = step[g];
        }
        float d = max_scale > 0.0f ? max_scale / 31.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        int sv[16];
        for (int g = 0; g < 16; g++) {
            sv[g] = d > 0.0f ? (int)lroundf(step[g] / d) : 0;
            if (sv[g] < 0) sv[g] = 0;
            if (sv[g] > 31) sv[g] = 31;
        }
        memset(b[i].scales, 0, 12);
        for (int g = 0; g < 16; g++) {
            int l = sv[g] + 32;
            if (g < 8) b[i].scales[g] = (uint8_t)(l & 0xF);
            else b[i].scales[g - 8] |= (uint8_t)((l & 0xF) << 4);
            b[i].scales[g % 4 + 8] |= (uint8_t)(((l >> 4) & 3) << (2 * (g / 4)));
        }
        int L[MH_QK_K];
        for (int g = 0; g < 16; g++) {
            float ds = d * (float)sv[g];
            for (int l = 0; l < 16; l++) {
                int q = ds > 0.0f ? (int)lroundf(v[g * 16 + l] / ds) : 0;
                if (q < -4) q = -4;
                if (q > 3) q = 3;
                L[g * 16 + l] = q + 4;
            }
        }
        memset(b[i].hmask, 0, sizeof b[i].hmask);
        memset(b[i].qs, 0, sizeof b[i].qs);
        for (int g = 0; g < 16; g++) {
            const int nh = g / 8, gj = g % 8, j = gj / 2, second = gj & 1;
            const int bitpos = nh * 4 + j;
            for (int l = 0; l < 16; l++) {
                int code = L[g * 16 + l];
                int qi = nh * 32 + (second ? 16 : 0) + l;
                b[i].qs[qi] |= (uint8_t)((code & 3) << (2 * j));
                if (code & 4) {
                    int hi = (second ? 16 : 0) + l;
                    b[i].hmask[hi] |= (uint8_t)(1u << bitpos);
                }
            }
        }
    }
    return (size_t)nb * sizeof(mh_block_q3_k);
}

/* Q2_K: 16 groups of 16, affine 2-bit codes. */
static size_t enc_q2_k(unsigned char *dst, const float *x, int n)
{
    const int nb = n / MH_QK_K;
    mh_block_q2_k *b = (mh_block_q2_k *)dst;
    for (int i = 0; i < nb; i++) {
        const float *v = x + (size_t)i * MH_QK_K;
        float step[16], minabs[16], max_scale = 0.0f, max_min = 0.0f;
        for (int g = 0; g < 16; g++) {
            float lo = v[g * 16], hi = v[g * 16];
            for (int l = 1; l < 16; l++) {
                if (v[g * 16 + l] < lo) lo = v[g * 16 + l];
                if (v[g * 16 + l] > hi) hi = v[g * 16 + l];
            }
            if (lo > 0.0f) lo = 0.0f;
            step[g] = (hi - lo) / 3.0f;
            minabs[g] = -lo;
            if (step[g] > max_scale) max_scale = step[g];
            if (minabs[g] > max_min) max_min = minabs[g];
        }
        float d = max_scale > 0.0f ? max_scale / 15.0f : 0.0f;
        float dm = max_min > 0.0f ? max_min / 15.0f : 0.0f;
        b[i].d = mh_f32_to_f16(d);
        b[i].dmin = mh_f32_to_f16(dm);
        int sc[16], mnq[16];
        for (int g = 0; g < 16; g++) {
            sc[g] = d > 0.0f ? (int)lroundf(step[g] / d) : 0;
            mnq[g] = dm > 0.0f ? (int)lroundf(minabs[g] / dm) : 0;
            if (sc[g] < 0) sc[g] = 0;
            if (sc[g] > 15) sc[g] = 15;
            if (mnq[g] < 0) mnq[g] = 0;
            if (mnq[g] > 15) mnq[g] = 15;
            b[i].scales[g] = (uint8_t)((sc[g] & 15) | ((mnq[g] & 15) << 4));
        }
        int L[MH_QK_K];
        for (int g = 0; g < 16; g++) {
            float ds = d * (float)sc[g];
            float off = dm * (float)mnq[g];
            for (int l = 0; l < 16; l++) {
                int q = ds > 0.0f ? (int)lroundf((v[g * 16 + l] + off) / ds) : 0;
                if (q < 0) q = 0;
                if (q > 3) q = 3;
                L[g * 16 + l] = q;
            }
        }
        for (int j = 0; j < MH_QK_K; j += 128) {
            for (int l = 0; l < 32; l++) {
                b[i].qs[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) |
                                               (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }
    }
    return (size_t)nb * sizeof(mh_block_q2_k);
}

size_t mh_q_encode(unsigned char *dst, const float *x, int n, int type)
{
    if (!dst || !x || n <= 0) return 0;
    const mh_type_info *ti = mh_type(type);
    if (!ti || (n % ti->block_elems) != 0) return 0;
    switch (type) {
    case MH_T_F32: return enc_f32(dst, x, n);
    case MH_T_F16: return enc_f16(dst, x, n);
    case MH_T_BF16: return enc_bf16(dst, x, n);
    case MH_T_Q8_0: return enc_q8_0(dst, x, n);
    case MH_T_Q4_0: return enc_q4_0(dst, x, n);
    case MH_T_Q4_K: return enc_q4_k(dst, x, n);
    case MH_T_Q5_K: return enc_q5_k(dst, x, n);
    case MH_T_Q3_K: return enc_q3_k(dst, x, n);
    case MH_T_Q2_K: return enc_q2_k(dst, x, n);
    default: return 0;
    }
}

static size_t encode_tensor(unsigned char *dst, const float *x, int n, int type)
{
    return mh_q_encode(dst, x, n, type);
}

/* one tensor of the tiny model: ne1 or ne2 zero means fewer dimensions */
static void add_tensor_amp(wtens *t, int *nt, const char *name, int type,
                           uint64_t ne0, uint64_t ne1, uint64_t ne2, uint32_t *s,
                           float amp)
{
    wtens *tt = &t[(*nt)++];
    snprintf(tt->name, sizeof tt->name, "%s", name);
    tt->type = type;
    tt->n_dims = ne2 ? 3u : (ne1 ? 2u : 1u);
    tt->ne[0] = ne0;
    tt->ne[1] = ne1;
    tt->ne[2] = ne2;
    const size_t elems = (size_t)ne0 * (ne1 ? ne1 : 1) * (ne2 ? ne2 : 1);
    float *src = mh_alloc(sizeof(float) * elems);
    for (size_t i = 0; i < elems; i++) src[i] = rnd(s) * amp;
    /* a norm vector is all ones, so a matvec cannot hide a wrong scale */
    if (!ne1) for (size_t i = 0; i < elems; i++) src[i] = 0.9f + rnd(s) * 0.05f;
    tt->enc = mh_alloc(elems * 4 + 4096);
    tt->bytes = encode_tensor(tt->enc, src, (int)elems, type);
    free(src);
}

static void add_tensor(wtens *t, int *nt, const char *name, int type,
                       uint64_t ne0, uint64_t ne1, uint64_t ne2, uint32_t *s)
{
    add_tensor_amp(t, nt, name, type, ne0, ne1, ne2, s, 0.05f);
}

/* a four dimensional tensor: a patch embedding is [P][P][3][C] */
static void add_tensor4(wtens *t, int *nt, const char *name, int type,
                        uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3, uint32_t *s)
{
    wtens *tt = &t[(*nt)++];
    snprintf(tt->name, sizeof tt->name, "%s", name);
    tt->type = type;
    tt->n_dims = 4;
    tt->ne[0] = ne0;
    tt->ne[1] = ne1;
    tt->ne[2] = ne2;
    tt->ne[3] = ne3;
    const size_t elems = (size_t)ne0 * (size_t)ne1 * (size_t)ne2 * (size_t)ne3;
    float *src = mh_alloc(sizeof(float) * elems);
    for (size_t i = 0; i < elems; i++) src[i] = rnd(s) * 0.05f;
    tt->enc = mh_alloc(elems * 4 + 4096);
    tt->bytes = encode_tensor(tt->enc, src, (int)elems, type);
    free(src);
}

/* a tensor with the values the caller gives, for the rope table */
static void add_tensor_vals(wtens *t, int *nt, const char *name, int type,
                            uint64_t ne0, const float *vals)
{
    wtens *tt = &t[(*nt)++];
    snprintf(tt->name, sizeof tt->name, "%s", name);
    tt->type = type;
    tt->n_dims = 1;
    tt->ne[0] = ne0;
    tt->ne[1] = tt->ne[2] = 0;
    tt->enc = mh_alloc(sizeof(float) * (size_t)ne0 + 4096);
    tt->bytes = encode_tensor(tt->enc, vals, (int)ne0, type);
}

int gguf_write_test_model(const char *path, uint32_t seed, int style, char *err, size_t errcap)
{
    /* style 0 is a llama block; style 1 is deepseek2, with latent attention and
     * routed experts; style 2 is an lfm3 hybrid, with a gated short convolution
     * layer, a global attention layer and a windowed one, so every new op is
     * checked against the double reference */
    /* style 0 feeds a Q4_K plane, and a Q4_K row is a whole 256-value super
     * block, so its feed forward is 256 wide; the gate and up planes stay Q4_0
     * so both 4-bit kernels are in the same forward pass */
    const int n_vocab = 128, n_embd = 32, n_head = 4, n_ff = style ? 64 : 256;
    const int n_layer = style == 2 ? 3 : 2;   /* lfm3: conv, global, windowed */
    const int n_head_kv = style ? 1 : 2;
    const int ck = 3;          /* lfm3 shortconv kernel width */
    const int nkv_lfm = 2;     /* kv heads of an lfm3 attention layer */
    const int hd = n_embd / n_head;
    if (hd * n_head != n_embd) { snprintf(err, errcap, "bad test dims"); return -1; }

    /* mla widths: 32 values that carry no rope, 32 that do, one latent of 32,
     * and one value head of 32. Every row length is a multiple of 32 so the
     * quantized kernels run on them. */
    const int nope = 32, rd = 32, kl = 32, vm = 32, km = nope + rd;
    const int E = 4, K = 2, fe = 32, n_shared = 1, n_dense = 1;

    /* lfm3: 7 tensors on every layer, 3 more on the conv layer, 7 more on each
     * of the two attention layers, and the rope table */
    const int n_t = style == 2 ? (3 + 7 * n_layer + 3 + 7 * 2 + 1)
                  : style ? (3 + 8 * n_layer + 3 + 8)
                          : (3 + 11 * n_layer);
    wtens *t = mh_alloc(sizeof(wtens) * n_t);
    uint32_t s = seed | 1u;
    int nt = 0;

    add_tensor(t, &nt, "token_embd.weight", MH_T_Q8_0, n_embd, n_vocab, 0, &s);
    add_tensor(t, &nt, "output_norm.weight", MH_T_F32, n_embd, 0, 0, &s);
    add_tensor(t, &nt, "output.weight", MH_T_Q8_0, n_embd, n_vocab, 0, &s);
    if (style == 2) {
        /* a partial rope: the first half of the pairs turn, the rest stand still
         * because their factor is huge, as in the real file */
        float rf[64];
        for (int i = 0; i < hd / 2; i++) rf[i] = i < hd / 4 ? 1.0f : 1e30f;
        add_tensor_vals(t, &nt, "rope_freqs.weight", MH_T_F32, (uint64_t)(hd / 2), rf);
    }
    for (int l = 0; l < n_layer; l++) {
        char nm[96];
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, n_embd, 0, 0, &s);
        if (style == 2) {
            /* layer 0 is the gated short convolution, layers 1 and 2 are
             * attention, the first global and the second in a window */
            if (l == 0) {
                snprintf(nm, sizeof nm, "blk.%d.shortconv.in_proj.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, 3 * n_embd, 0, &s);
                /* the kernel is the op that was wrong once: give it full size
                 * values, so a wrong tap changes the logits */
                snprintf(nm, sizeof nm, "blk.%d.shortconv.conv.weight", l);
                add_tensor_amp(t, &nt, nm, MH_T_F32, (uint64_t)ck, n_embd, 0, &s, 1.0f);
                snprintf(nm, sizeof nm, "blk.%d.shortconv.out_proj.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_embd, 0, &s);
            } else {
                snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_head * hd, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, nkv_lfm * hd, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, nkv_lfm * hd, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_head * hd, n_embd, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", l);
                add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_head, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l);
                add_tensor(t, &nt, nm, MH_T_F32, hd, 0, 0, &s);
                snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", l);
                add_tensor(t, &nt, nm, MH_T_F32, hd, 0, 0, &s);
            }
            snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, n_embd, 0, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_ff, n_embd, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, n_embd, 0, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, n_embd, 0, 0, &s);
            continue;
        }
        if (style) {
            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_head * km, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_kv_a_mqa.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, kl + rd, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_kv_a_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, kl, 0, 0, &s);
            /* k_b holds one slab of kl rows per head: row m of slab h is the
             * vector that turns the latent into key value m of head h */
            snprintf(nm, sizeof nm, "blk.%d.attn_k_b.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, nope, kl, n_head, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_v_b.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, kl, n_head * vm, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_head * vm, n_embd, 0, &s);
        } else {
            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_embd, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_head_kv * hd, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_head_kv * hd, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_embd, 0, &s);
        }
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, n_embd, 0, 0, &s);
        if (!style) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q4_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q4_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q4_K, n_ff, n_embd, 0, &s);
            /* qk norm: one vector per head, so the per head path is checked
             * against the double reference like every other op */
            snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, hd, 0, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, hd, 0, 0, &s);
        } else if (l < n_dense) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, n_ff, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_ff, n_embd, 0, &s);
        } else {
            /* routed experts are one stacked tensor: expert e is rows
             * e*fe .. e*fe+fe-1 of the gate and up, and a whole slab of down */
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, fe, E, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, fe, E, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, fe, n_embd, E, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, E, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", l);
            add_tensor(t, &nt, nm, MH_T_F32, E, 0, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, fe * n_shared, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, n_embd, fe * n_shared, 0, &s);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", l);
            add_tensor(t, &nt, nm, MH_T_Q8_0, fe * n_shared, n_embd, 0, &s);
        }
    }
    if (nt != n_t) { snprintf(err, errcap, "tensor count mismatch"); free(t); return -1; }

    /* vocabulary: 3 specials + printable ASCII, then filler tokens.
     * The file says tokenizer model is gpt2, so bytes are written in the
     * printable code point form that byte level BPE vocabularies use. */
    char *tokens[128];
    char tokstore[128][8];
    int vt = 0;
    tokens[vt] = "<unk>"; vt++;
    tokens[vt] = "<s>"; vt++;
    tokens[vt] = "</s>"; vt++;
    for (int c = 32; c < 127 && vt < n_vocab; c++) {
        int cp = (c >= 0x21 && c <= 0x7E) ? c : 0;
        if (cp == 0) {
            int n = 0;
            for (int i = 0; i < c; i++)
                if (!(i >= 0x21 && i <= 0x7E)) n++;
            cp = 256 + n;
        }
        if (cp < 0x80) { tokstore[vt][0] = (char)cp; tokstore[vt][1] = 0; }
        else if (cp < 0x800) {
            tokstore[vt][0] = (char)(0xC0 | (cp >> 6));
            tokstore[vt][1] = (char)(0x80 | (cp & 0x3F));
            tokstore[vt][2] = 0;
        } else {
            tokstore[vt][0] = (char)(0xE0 | (cp >> 12));
            tokstore[vt][1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            tokstore[vt][2] = (char)(0x80 | (cp & 0x3F));
            tokstore[vt][3] = 0;
        }
        tokens[vt] = tokstore[vt];
        vt++;
    }
    static char filler[128][16];
    /* the last four slots are the media markers, so the tiny model can build
     * image and video prompts; a plain prompt never produces them */
    while (vt < n_vocab - 4 && vt < 128) {
        snprintf(filler[vt], sizeof filler[vt], "<f%d>", vt);
        tokens[vt] = filler[vt];
        vt++;
    }
    {
        static char vis[4][20] = { "<|vision_start|>", "<|image|>", "<|video|>",
                                   "<|vision_end|>" };
        for (int i = 0; i < 4 && vt < n_vocab; i++) tokens[vt++] = vis[i];
    }
    const char *merges[] = { "t h", "th e", "a n", "i n" };
    const int n_merges = 4;

    const uint32_t alignment = 32;
    buf_t b = { 0 };

    uint64_t *offs = mh_alloc(sizeof(uint64_t) * (uint64_t)n_t);
    uint64_t off = 0;
    for (int i = 0; i < n_t; i++) {
        uint64_t a = (off + alignment - 1) / alignment * alignment;
        offs[i] = a; /* relative to the start of the tensor data section */
        off = a + t[i].bytes;
    }

    {
        const char *arch = style == 2 ? "lfm3" : (style ? "deepseek2" : "llama");
        const int n_kv = style == 2 ? 20 : (style ? 28 : 16);
        char k[64];
        bput(&b, "GGUF", 4);
        bu32(&b, 3);
        bu64(&b, (uint64_t)n_t);
        bu64(&b, (uint64_t)n_kv); /* keep in step with the keys below */

        bstr(&b, "general.architecture"); bu32(&b, 8); bstr(&b, arch);
        bstr(&b, "general.alignment"); bu32(&b, 4); bu32(&b, alignment);
        snprintf(k, sizeof k, "%s.block_count", arch);
        bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)n_layer);
        snprintf(k, sizeof k, "%s.embedding_length", arch);
        bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)n_embd);
        snprintf(k, sizeof k, "%s.feed_forward_length", arch);
        bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)n_ff);
        snprintf(k, sizeof k, "%s.attention.head_count", arch);
        bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)n_head);
        snprintf(k, sizeof k, "%s.attention.head_count_kv", arch);
        bstr(&b, k);
        if (style == 2) {
            /* one count per layer, 0 for a conv layer: that is how the file
             * says which layers have no attention */
            bu32(&b, 9); bu32(&b, 5); bu64(&b, (uint64_t)n_layer);
            for (int l = 0; l < n_layer; l++) {
                int32_t v = l == 0 ? 0 : nkv_lfm;
                bput(&b, &v, 4);
            }
        } else {
            bu32(&b, 4); bu32(&b, (uint32_t)n_head_kv);
        }
        snprintf(k, sizeof k, "%s.context_length", arch);
        bstr(&b, k); bu32(&b, 4); bu32(&b, 512);
        snprintf(k, sizeof k, "%s.attention.layer_norm_rms_epsilon", arch);
        bstr(&b, k); bu32(&b, 6);
        { float e = 1e-5f; bput(&b, &e, 4); }
        snprintf(k, sizeof k, "%s.rope.freq_base", arch);
        bstr(&b, k); bu32(&b, 6); { float r = 10000.0f; bput(&b, &r, 4); }
        if (style == 2) {
#define U32KEY(NAME, V)                                                       \
            snprintf(k, sizeof k, "%s.%s", arch, NAME);                      \
            bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)(V))
            U32KEY("shortconv.l_cache", ck);
            U32KEY("attention.sliding_window", 2);
            snprintf(k, sizeof k, "%s.rope.freq_base_swa", arch);
            bstr(&b, k); bu32(&b, 6); { float f_ = 10000.0f; bput(&b, &f_, 4); }
            snprintf(k, sizeof k, "%s.attention.sliding_window_pattern", arch);
            bstr(&b, k); bu32(&b, 9); bu32(&b, 5); bu64(&b, (uint64_t)n_layer);
            for (int l = 0; l < n_layer; l++) {
                int32_t v = l > 0;   /* the two attention layers see a window */
                bput(&b, &v, 4);
            }
#undef U32KEY
        } else if (style) {
#define U32KEY(NAME, V)                                                       \
            snprintf(k, sizeof k, "%s.%s", arch, NAME);                      \
            bstr(&b, k); bu32(&b, 4); bu32(&b, (uint32_t)(V))
            U32KEY("attention.kv_lora_rank", kl);
            U32KEY("attention.key_length_mla", km);
            U32KEY("attention.value_length_mla", vm);
            U32KEY("rope.dimension_count", rd);
            U32KEY("expert_count", E);
            U32KEY("expert_used_count", K);
            U32KEY("expert_feed_forward_length", fe);
            U32KEY("expert_shared_count", n_shared);
            U32KEY("leading_dense_block_count", n_dense);
            U32KEY("expert_gating_func", 2);   /* 2 = sigmoid */
#undef U32KEY
            snprintf(k, sizeof k, "%s.expert_weights_scale", arch);
            bstr(&b, k); bu32(&b, 6); { float v = 2.5f; bput(&b, &v, 4); }
            snprintf(k, sizeof k, "%s.expert_weights_norm", arch);
            bstr(&b, k); bu32(&b, 7); { uint8_t v = 1; bput(&b, &v, 1); }
        }
        bstr(&b, "tokenizer.ggml.model"); bu32(&b, 8); bstr(&b, "gpt2");
        bstr(&b, "tokenizer.ggml.tokens"); bu32(&b, 9); bu32(&b, 8); bu64(&b, (uint64_t)n_vocab);
        for (int i = 0; i < n_vocab; i++) bstr(&b, tokens[i]);
        bstr(&b, "tokenizer.ggml.merges"); bu32(&b, 9); bu32(&b, 8); bu64(&b, (uint64_t)n_merges);
        for (int i = 0; i < n_merges; i++) bstr(&b, merges[i]);
        bstr(&b, "tokenizer.ggml.bos_token_id"); bu32(&b, 4); bu32(&b, 1);
        bstr(&b, "tokenizer.ggml.eos_token_id"); bu32(&b, 4); bu32(&b, 2);
        bstr(&b, "tokenizer.ggml.add_bos_token"); bu32(&b, 7); { uint8_t v = 1; bput(&b, &v, 1); }

        /* pad tensor info area with the same sizes so both passes agree */
        for (int i = 0; i < n_t; i++) {
            bstr(&b, t[i].name);
            bu32(&b, (uint32_t)t[i].n_dims);
            for (int d = 0; d < t[i].n_dims; d++) bu64(&b, t[i].ne[d]);
            bu32(&b, (uint32_t)t[i].type);
            bu64(&b, offs[i]);
        }
        size_t pad = (alignment - (b.len % alignment)) % alignment;
        for (size_t i = 0; i < pad; i++) { unsigned char z = 0; bput(&b, &z, 1); }
        const uint64_t data_start = b.len;
        for (int i = 0; i < n_t; i++) {
            if (b.len != data_start + offs[i]) {
                /* should not happen: layout is deterministic */
                snprintf(err, errcap, "writer layout mismatch at %s", t[i].name);
                mh_free(offs);
                free(b.p);
                return -1;
            }
            bput(&b, t[i].enc, t[i].bytes);
            size_t p = (alignment - (b.len % alignment)) % alignment;
            for (size_t k = 0; k < p; k++) { unsigned char z = 0; bput(&b, &z, 1); }
        }
    }

    int rc = mh_write_file(path, b.p, b.len);
    free(b.p);
    for (int i = 0; i < n_t; i++) free(t[i].enc);
    free(t);
    mh_free(offs);
    if (rc != 0) { snprintf(err, errcap, "cannot write %s", path); return -1; }
    return 0;
}

/* A tiny lfm3vl projector, for the test that runs the tower with no model file
 * on disk. Two layers: one gated 3x3 convolution and one grouped attention, so
 * both branches of the tower run, and a 2x2 merge into the text width. */
int gguf_write_test_mmproj(const char *path, uint32_t seed, char *err, size_t errcap)
{
    const int C = 8, FF = 16, LAY = 2, NH = 2, NKV = 1, P = 16, MERGE = 2, OUT = 32;
    const int HD = C / NH;              /* 4: the 2D rope needs a multiple of 4 */
    const int MD = C * MERGE * MERGE;   /* the merged token width, 32 */
    const int KW = C * 9;               /* the depthwise kernel, one 3x3 per channel */
    const int n_t = 9 + LAY * 5 + 3 + 6;
    wtens *t = mh_alloc(sizeof(wtens) * n_t);
    uint32_t s = seed | 1u;
    int nt = 0;
    char nm[96];

    add_tensor4(t, &nt, "v.patch_embd.weight", MH_T_F32, P, P, 3, C, &s);
    add_tensor4(t, &nt, "v.patch_embd.weight.1", MH_T_F32, P, P, 3, C, &s);
    add_tensor(t, &nt, "v.embedding_norm.weight", MH_T_F32, C, 0, 0, &s);
    for (int l = 0; l < LAY; l++) {
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, C, 0, 0, &s);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, C, 0, 0, &s);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_gate.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, C, FF, 0, &s);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, C, FF, 0, &s);
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l);
        add_tensor(t, &nt, nm, MH_T_F32, FF, C, 0, &s);
        if (l == 0) {
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_in_proj.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, C, 3 * C, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_spatial.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, KW, 0, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_out_proj.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, C, C, 0, &s);
        } else {
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, C, NH * HD, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, C, NKV * HD, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_v.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, C, NKV * HD, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, NH * HD, C, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, HD, 0, 0, &s);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k_norm.weight", l);
            add_tensor(t, &nt, nm, MH_T_F32, HD, 0, 0, &s);
        }
    }
    add_tensor(t, &nt, "mm.input_norm.weight", MH_T_F32, C, 0, 0, &s);
    add_tensor(t, &nt, "mm.input_norm.bias", MH_T_F32, C, 0, 0, &s);
    add_tensor(t, &nt, "mm.0.weight", MH_T_F32, MD, MD, 0, &s);
    add_tensor(t, &nt, "mm.0.bias", MH_T_F32, MD, 0, 0, &s);
    add_tensor(t, &nt, "mm.2.weight", MH_T_F32, MD, OUT, 0, &s);
    add_tensor(t, &nt, "mm.2.bias", MH_T_F32, OUT, 0, 0, &s);
    if (nt != n_t) { snprintf(err, errcap, "mmproj tensor count mismatch"); free(t); return -1; }

    const uint32_t alignment = 32;
    buf_t b = { 0 };
    uint64_t *offs = mh_alloc(sizeof(uint64_t) * (uint64_t)n_t);
    uint64_t off = 0;
    for (int i = 0; i < n_t; i++) {
        uint64_t a = (off + alignment - 1) / alignment * alignment;
        offs[i] = a;
        off = a + t[i].bytes;
    }

    bput(&b, "GGUF", 4);
    bu32(&b, 3);
    bu64(&b, (uint64_t)n_t);
    bu64(&b, 16);   /* keep in step with the keys below */

    bstr(&b, "general.architecture"); bu32(&b, 8); bstr(&b, "clip");
    bstr(&b, "general.alignment"); bu32(&b, 4); bu32(&b, alignment);
    bstr(&b, "clip.projector_type"); bu32(&b, 8); bstr(&b, "lfm3vl");
    bstr(&b, "clip.has_vision_encoder"); bu32(&b, 4); bu32(&b, 1);
#define U32KEY(NAME, V)                                                       \
    bstr(&b, "clip." NAME); bu32(&b, 4); bu32(&b, (uint32_t)(V))
    U32KEY("vision.block_count", LAY);
    U32KEY("vision.embedding_length", C);
    U32KEY("vision.feed_forward_length", FF);
    U32KEY("vision.attention.head_count", NH);
    U32KEY("vision.attention.head_count_kv", NKV);
    U32KEY("vision.patch_size", P);
    U32KEY("vision.image_size", 256);
    U32KEY("vision.spatial_merge_size", MERGE);
    U32KEY("vision.projection_dim", OUT);
#undef U32KEY
    bstr(&b, "clip.vision.image_mean"); bu32(&b, 9); bu32(&b, 6); bu64(&b, 3);
    { const float m[3] = { 0.5f, 0.5f, 0.5f }; bput(&b, m, sizeof m); }
    bstr(&b, "clip.vision.image_std"); bu32(&b, 9); bu32(&b, 6); bu64(&b, 3);
    { const float sd[3] = { 0.5f, 0.5f, 0.5f }; bput(&b, sd, sizeof sd); }
    bstr(&b, "clip.vision.attention.layer_norm_epsilon"); bu32(&b, 6);
    { const float e = 1e-6f; bput(&b, &e, 4); }

    for (int i = 0; i < n_t; i++) {
        bstr(&b, t[i].name);
        bu32(&b, (uint32_t)t[i].n_dims);
        for (int d = 0; d < t[i].n_dims; d++) bu64(&b, t[i].ne[d]);
        bu32(&b, (uint32_t)t[i].type);
        bu64(&b, offs[i]);
    }
    size_t pad = (alignment - (b.len % alignment)) % alignment;
    for (size_t i = 0; i < pad; i++) { unsigned char z = 0; bput(&b, &z, 1); }
    const uint64_t data_start = b.len;
    for (int i = 0; i < n_t; i++) {
        if (b.len != data_start + offs[i]) {
            snprintf(err, errcap, "mmproj layout mismatch at %s", t[i].name);
            mh_free(offs);
            free(b.p);
            return -1;
        }
        bput(&b, t[i].enc, t[i].bytes);
        size_t p = (alignment - (b.len % alignment)) % alignment;
        for (size_t k = 0; k < p; k++) { unsigned char z = 0; bput(&b, &z, 1); }
    }

    int rc = mh_write_file(path, b.p, b.len);
    free(b.p);
    for (int i = 0; i < n_t; i++) free(t[i].enc);
    free(t);
    mh_free(offs);
    if (rc != 0) { snprintf(err, errcap, "cannot write %s", path); return -1; }
    return 0;
}
