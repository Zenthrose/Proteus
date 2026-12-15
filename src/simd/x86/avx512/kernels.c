/* AVX-512 backend (F + BW + DQ). Compiles with those flags only. */
#include <immintrin.h>
#include <cpuid.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"

static float x_dot(const float *a, const float *b, int n)
{
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16)
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void x_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / __builtin_sqrtf(sum / (float)n + eps);
    __m512 vs = _mm512_set1_ps(scale);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i), vs);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(v, _mm512_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* q4_0 nibbles with 512-bit widening */
static void x_dec_q4_0(float *dst, const void *src, int n)
{
    const mh_block_q4_0 *blk = (const mh_block_q4_0 *)src;
    int nb = n / MH_QK;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off = _mm_set1_epi8(8);
    for (int i = 0; i < nb; i++) {
        float d = mh_f16_to_f32(blk[i].d);
        __m512 vd = _mm512_set1_ps(d);
        __m128i q = _mm_loadu_si128((const __m128i *)blk[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mask), off);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), off);
        float *row = dst + (size_t)i * MH_QK;
        __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
        __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
        _mm512_storeu_ps(row, _mm512_mul_ps(v0, vd));
        _mm512_storeu_ps(row + 16, _mm512_mul_ps(v1, vd));
    }
}

static void x_dequant(float *dst, const void *src, int n, int type)
{
    if (type == MH_T_Q4_0) { x_dec_q4_0(dst, src, n); return; }
    mh_dec_any(dst, src, n, type);
}

/* --- fused kernels, 16 floats per step ------------------------------------ */

/* 16 codes times 16 floats, scale folded in, added to acc */
static inline __m512 q16_fma(__m128i codes, const float *xp, __m512 acc, __m512 scale)
{
    return _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)), scale),
                           _mm512_loadu_ps(xp), acc);
}

static inline __m512 q16_fma_s(__m128i codes, const float *xp, __m512 acc, __m512 scale)
{
    return _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(codes)), scale),
                           _mm512_loadu_ps(xp), acc);
}

/* Q4_0: nibbles around a centre of 8, taken off as signed bytes */
static void x_mv_q4_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i off8 = _mm_set1_epi8(8);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[b].qs);
            __m512 vd = _mm512_set1_ps(mh_f16_to_f32(row[b].d));
            /* after the -8 the codes are signed bytes, so the widening must
             * sign extend: the unsigned form turns -3 into 253 and the result
             * is silently wrong */
            acc = q16_fma_s(_mm_sub_epi8(_mm_and_si128(qs, m0f), off8), xp, acc, vd);
            acc = q16_fma_s(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), m0f), off8), xp + 16, acc, vd);
        }
        y[r] = _mm512_reduce_add_ps(acc);
    }
}

/* one bit -> one byte of 0x10 / 0x00, for Q5_0 high bits */
static const uint8_t *bit_table512(void)
{
    static uint8_t tab[256][8];
    static int ready;
    if (!ready) {
        for (int b = 0; b < 256; b++)
            for (int i = 0; i < 8; i++)
                tab[b][i] = ((b >> i) & 1) ? 0x10 : 0x00;
        ready = 1;
    }
    return &tab[0][0];
}

/* Q5_0: 4 low bits in qs, 1 high bit in qh */
static void x_mv_q5_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q5_0 *w = (const mh_block_q5_0 *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, MH_QK);
    const uint8_t *bt = bit_table512();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q5_0 *row = w + (size_t)r * (size_t)nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m128i qs = _mm_loadu_si128((const __m128i *)row[b].qs);
            __m128i lo = _mm_and_si128(qs, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m0f);
            const uint8_t *qh = row[b].qh;
            __m128i b0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[0] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[1] * 8)));
            __m128i b1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(bt + qh[2] * 8)),
                                            _mm_loadl_epi64((const __m128i *)(bt + qh[3] * 8)));
            float d = mh_f16_to_f32(row[b].d);
            __m512 vd = _mm512_set1_ps(d);
            acc = q16_fma(_mm_or_si128(lo, b0), xp, acc, vd);
            acc = q16_fma(_mm_or_si128(hi, b1), xp + 16, acc, vd);
            bias += 16.0f * d * xs[b];
        }
        y[r] = _mm512_reduce_add_ps(acc) - bias;
    }
}

/* Q8_0: one scale per 32 signed bytes */
static void x_mv_q8_0(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK;
    const mh_block_q8_0 *w = (const mh_block_q8_0 *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q8_0 *row = w + (size_t)r * (size_t)nb;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK;
            __m512 vd = _mm512_set1_ps(mh_f16_to_f32(row[b].d));
            acc = q16_fma_s(_mm_loadu_si128((const __m128i *)row[b].qs), xp, acc, vd);
            acc = q16_fma_s(_mm_loadu_si128((const __m128i *)(row[b].qs + 16)), xp + 16, acc, vd);
        }
        y[r] = _mm512_reduce_add_ps(acc);
    }
}

/* Q4_K: 256 weights per block, sub-block scales and mins */
static void x_mv_q4_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 32);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        __m512 acc = _mm512_setzero_ps();
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *qs = row[b].qs;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            const float *xsb = xs + (size_t)b * 8;
            int is = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, m0, sc1, m1;
                mh_q4_k_scale_min(is + 0, row[b].scales, &sc0, &m0);
                mh_q4_k_scale_min(is + 1, row[b].scales, &sc1, &m1);
                __m128i qa = _mm_loadu_si128((const __m128i *)qs);
                __m128i qb = _mm_loadu_si128((const __m128i *)(qs + 16));
                __m512 v0 = _mm512_set1_ps(d * (float)sc0);
                __m512 v1 = _mm512_set1_ps(d * (float)sc1);
                const float *x0 = xp + (size_t)j * 64;
                acc = q16_fma(_mm_and_si128(qa, m0f), x0, acc, v0);
                acc = q16_fma(_mm_and_si128(qb, m0f), x0 + 16, acc, v0);
                acc = q16_fma(_mm_and_si128(_mm_srli_epi16(qa, 4), m0f), x0 + 32, acc, v1);
                acc = q16_fma(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f), x0 + 48, acc, v1);
                mins += (dm * (float)m0) * xsb[j * 2 + 0];
                mins += (dm * (float)m1) * xsb[j * 2 + 1];
                qs += 32;
                is += 2;
            }
        }
        y[r] = _mm512_reduce_add_ps(acc) - mins;
    }
}

/* Q6_K */
static void x_mv_q6_k(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K)) { mh_mv_zero(y, n_out); return; }
    const int nb = n_in / MH_QK_K;
    const mh_block_q6_k *w = (const mh_block_q6_k *)W;
    float xs[MH_FUSED_XS_MAX];
    mh_fused_xs(xs, x, n_in, 16);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q6_k *row = w + (size_t)r * (size_t)nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp = x + (size_t)b * MH_QK_K;
            const uint8_t *ql = row[b].ql;
            const uint8_t *qh = row[b].qh;
            const int8_t *sc = row[b].scales;
            float d = mh_f16_to_f32(row[b].d);
            const float *xsb = xs + (size_t)b * 16;
            for (int half = 0; half < 2; half++) {
                const float *xh = xp + (size_t)half * 128;
                __m128i ql01 = _mm_loadu_si128((const __m128i *)ql);
                __m128i ql23 = _mm_loadu_si128((const __m128i *)(ql + 16));
                __m128i ql45 = _mm_loadu_si128((const __m128i *)(ql + 32));
                __m128i ql67 = _mm_loadu_si128((const __m128i *)(ql + 48));
                __m128i h0 = _mm_loadu_si128((const __m128i *)qh);
                __m128i h1 = _mm_loadu_si128((const __m128i *)(qh + 16));
                __m128i lo01 = _mm_and_si128(ql01, m0f);
                __m128i lo23 = _mm_and_si128(ql23, m0f);
                __m128i lo45 = _mm_and_si128(ql45, m0f);
                __m128i lo67 = _mm_and_si128(ql67, m0f);
                __m128i hi01 = _mm_and_si128(_mm_srli_epi16(ql01, 4), m0f);
                __m128i hi23 = _mm_and_si128(_mm_srli_epi16(ql23, 4), m0f);
                __m128i hi45 = _mm_and_si128(_mm_srli_epi16(ql45, 4), m0f);
                __m128i hi67 = _mm_and_si128(_mm_srli_epi16(ql67, 4), m0f);
                __m128i c0a = _mm_or_si128(lo01, _mm_slli_epi16(_mm_and_si128(h0, m03), 4));
                __m128i c0b = _mm_or_si128(lo23, _mm_slli_epi16(_mm_and_si128(h1, m03), 4));
                __m128i c1a = _mm_or_si128(lo45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 2), m03), 4));
                __m128i c1b = _mm_or_si128(lo67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 2), m03), 4));
                __m128i c2a = _mm_or_si128(hi01, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 4), m03), 4));
                __m128i c2b = _mm_or_si128(hi23, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 4), m03), 4));
                __m128i c3a = _mm_or_si128(hi45, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 6), m03), 4));
                __m128i c3b = _mm_or_si128(hi67, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 6), m03), 4));
                for (int set = 0; set < 4; set++) {
                    const float *xv = xh + (size_t)set * 32;
                    int sub = half * 8 + set * 2;
                    float ds0 = d * (float)sc[sub];
                    float ds1 = d * (float)sc[sub + 1];
                    __m128i ca, cb;
                    switch (set) {
                    case 0: ca = c0a; cb = c0b; break;
                    case 1: ca = c1a; cb = c1b; break;
                    case 2: ca = c2a; cb = c2b; break;
                    default: ca = c3a; cb = c3b; break;
                    }
                    acc = q16_fma(ca, xv, acc, _mm512_set1_ps(ds0));
                    acc = q16_fma(cb, xv + 16, acc, _mm512_set1_ps(ds1));
                    /* q is stored around a centre of 32 */
                    bias += 32.0f * (ds0 * xsb[sub] + ds1 * xsb[sub + 1]);
                }
                ql += 64; qh += 32;
            }
        }
        y[r] = _mm512_reduce_add_ps(acc) - bias;
    }
}

/* F16: 16 halves to 16 floats. No F16C needed; the bits move by hand. */
static inline __m512 f16x16(const __m256i h, __mmask16 *special)
{
    const __m512i d = _mm512_cvtepu16_epi32(h);
    const __m512i mag = _mm512_and_si512(d, _mm512_set1_epi32(0x7FFF));
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(d, _mm512_set1_epi32(0x8000)), 16);
    __m512i bits = _mm512_or_si512(
        _mm512_slli_epi32(_mm512_add_epi32(mag, _mm512_set1_epi32(0x1C000)), 13), sign);
    __m512i exp = _mm512_and_si512(mag, _mm512_set1_epi32(0x7C00));
    *special = (__mmask16)(_mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512()) |
                           _mm512_cmpeq_epi32_mask(exp, _mm512_set1_epi32(0x7C00)));
    return _mm512_castsi512_ps(bits);
}

static void x_mv_f16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m256i h = _mm256_loadu_si256((const __m256i *)(row + i));
            __mmask16 odd;
            __m512 f = f16x16(h, &odd);
            if (odd) {
                float tmp[16];
                for (int k = 0; k < 16; k++) tmp[k] = mh_f16_to_f32(row[i + k]);
                f = _mm512_loadu_ps(tmp);
            }
            acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(x + i), acc);
        }
        float s = _mm512_reduce_add_ps(acc);
        for (; i < n_in; i++) s += mh_f16_to_f32(row[i]) * x[i];
        y[r] = s;
    }
}

/* BF16 is the top 16 bits of a float */
static void x_mv_bf16(float *y, const void *W, const float *x, int n_out, int n_in)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < n_out; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)n_in;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            __m256i h = _mm256_loadu_si256((const __m256i *)(row + i));
            __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(x + i), acc);
        }
        float s = _mm512_reduce_add_ps(acc);
        for (; i < n_in; i++) s += mh_bf16_to_f32(row[i]) * x[i];
        y[r] = s;
    }
}

MH_DEFINE_MATVEC_F32(x, x_dot)

/* --- int8 activations for Q4_K (AVX512-VNNI) -------------------------------
 *
 * Same math as the AVX-VNNI object: one step per 32 activations, an exact
 * integer dot through vpdpbusd, and the exact float sum of x for the dmin*min
 * term. Only the quantisation uses 512-bit registers: the dot stays 256 bits
 * wide, because the two halves of a 64-byte code vector belong to two
 * sub-blocks with two different scales, so a 512-bit dot would need a 16-lane
 * scale vector built for every pair, and that build costs more than the wider
 * dot saves.
 *
 * The file is compiled without VNNI, so every function that touches a VNNI
 * instruction carries the target attribute, and every entry checks the cpu
 * first: a wrong dispatch gets zeros, never an illegal instruction. */
#define MH_XVNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))

static int xq_vnni_ok(void)
{
    const char *off = getenv("MH_NO_VNNI");   /* test switch: act as if absent */
    if (off && *off && *off != '0') return 0;
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!(((c >> 27) & 1u) && ((c >> 28) & 1u))) return 0;   /* osxsave, avx */
    unsigned lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    if ((lo & 0xE6u) != 0xE6u) return 0;   /* opmask and the zmm state are on */
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    if (!((b >> 16) & 1u)) return 0;       /* avx512f */
    if (!((b >> 30) & 1u)) return 0;       /* avx512bw */
    if (!((c >> 11) & 1u)) return 0;       /* avx512_vnni */
    return 1;
}

static int xq_ok(void)
{
    static int ok = -1;
    if (ok < 0) ok = xq_vnni_ok();
    return ok;
}

/* The caller's test, like mh_vnni_entry_ok() in the AVX-VNNI object. 2: this
 * kernel has the second int8 level, so it can be the default.
 *
 * Off by default. The int8 kernel has never run on an AVX-512 machine here. The
 * one report from a machine that has it read a mismatch far past the gate (a
 * rel of 4.0 against the 0.06 limit); the cause was the quantiser, which read
 * 16 values per 32-value step and left the last eight bytes of every step at
 * zero. That is fixed, but only a run of --selftest on such a machine can prove
 * it, so an AVX-512 cpu keeps the float Q4_K kernel until someone does and sets
 * MH_I8_AVX512=1. */
int mh_x512_entry_ok(void)
{
    const char *on = getenv("MH_I8_AVX512");
    if (!on || !*on || *on == '0') return 0;
    return xq_ok() ? 2 : 0;
}

/* 16 int8 values out of one 512-bit vector of 16 int32 */
static MH_XVNNI void xq_store16(int8_t *q, __m512i i)
{
    _mm_storeu_si128((__m128i *)q, _mm512_cvtsepi32_epi8(i));
}

/* One step per 32 activations; the rounding is cvtps_epi32, as in the
 * AVX-VNNI object, so both backends produce the same quantised values. A
 * 512-bit register holds 16 int32, not 32, so a step is two of them, with one
 * amax shared by both halves: the int8 math wants one scale per 32 values, and
 * the dot reads all 32. The old code loaded 16 values and left q[24..31] at
 * zero, which is the mismatch seen on the first AVX-512 machine. */
static MH_XVNNI void xq_quant(int8_t *xq, float *dx, const float *x, int n)
{
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * 32;
        int8_t *q = xq + (size_t)b * 32;
        __m512 v0 = _mm512_loadu_ps(xp);
        __m512 v1 = _mm512_loadu_ps(xp + 16);
        float amax = _mm512_reduce_max_ps(_mm512_abs_ps(v0));
        const float amax1 = _mm512_reduce_max_ps(_mm512_abs_ps(v1));
        if (amax1 > amax) amax = amax1;
        if (!(amax > 0.0f)) {
            dx[b] = 0.0f;
            _mm256_storeu_si256((__m256i *)q, _mm256_setzero_si256());
            continue;
        }
        dx[b] = amax / 127.0f;
        const __m512 s = _mm512_set1_ps(127.0f / amax);
        xq_store16(q, _mm512_cvtps_epi32(_mm512_mul_ps(v0, s)));
        xq_store16(q + 16, _mm512_cvtps_epi32(_mm512_mul_ps(v1, s)));
    }
}

/* 32 values, two levels: the second one holds the part the first rounded away.
 * The second step is fixed at step1/128, so the row loop builds its scale from
 * the first with one multiply, and q2 = round(x*128/step1) - 128*q1 needs no
 * second amax pass. |q2| <= 64, so it always fits int8. */
static MH_XVNNI void xq_quant2(int8_t *xq, float *dx, int8_t *xq2, float *dx2,
                               const float *x, int n)
{
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * 32;
        int8_t *q = xq + (size_t)b * 32;
        int8_t *q2 = xq2 + (size_t)b * 32;
        __m512 v0 = _mm512_loadu_ps(xp);
        __m512 v1 = _mm512_loadu_ps(xp + 16);
        float amax = _mm512_reduce_max_ps(_mm512_abs_ps(v0));
        const float amax1 = _mm512_reduce_max_ps(_mm512_abs_ps(v1));
        if (amax1 > amax) amax = amax1;
        if (!(amax > 0.0f)) {
            dx[b] = 0.0f; dx2[b] = 0.0f;
            _mm256_storeu_si256((__m256i *)q, _mm256_setzero_si256());
            _mm256_storeu_si256((__m256i *)q2, _mm256_setzero_si256());
            continue;
        }
        const float s1 = amax / 127.0f;
        dx[b] = s1;
        dx2[b] = s1 * (1.0f / 128.0f);
        const __m512 s = _mm512_set1_ps(127.0f / amax);
        const __m512 s2 = _mm512_set1_ps(127.0f * 128.0f / amax);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, s));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, s));
        xq_store16(q, i0);
        xq_store16(q + 16, i1);
        xq_store16(q2, _mm512_sub_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, s2)),
                                        _mm512_slli_epi32(i0, 7)));
        xq_store16(q2 + 16, _mm512_sub_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, s2)),
                                             _mm512_slli_epi32(i1, 7)));
    }
}

/* per-thread scratch, grown once, as in the AVX-VNNI object */
static __thread int8_t *t_xq;
static __thread int8_t *t_xq2;
static __thread float *t_dx;
static __thread float *t_dx2;
static __thread float *t_xs;
static __thread size_t t_cap;

static int xq_grow(int8_t **q, int8_t **q2, float **d, float **d2, float **s, size_t n)
{
    int8_t *nq = realloc(*q, n);
    int8_t *nq2 = realloc(*q2, n);
    float *nd = realloc(*d, (n / 32 + 1) * sizeof(float));
    float *nd2 = realloc(*d2, (n / 32 + 1) * sizeof(float));
    float *ns = realloc(*s, n * sizeof(float));
    if (!nq || !nq2 || !nd || !nd2 || !ns) {
        free(nq); free(nq2); free(nd); free(nd2); free(ns);
        free(*q); free(*q2); free(*d); free(*d2); free(*s);
        *q = NULL; *q2 = NULL; *d = NULL; *d2 = NULL; *s = NULL;
        return -1;
    }
    *q = nq; *q2 = nq2; *d = nd; *d2 = nd2; *s = ns;
    return 0;
}

static int xq_scratch(size_t n)
{
    if (t_cap >= n) return 0;
    if (xq_grow(&t_xq, &t_xq2, &t_dx, &t_dx2, &t_xs, n) != 0) {
        t_cap = 0;
        return -1;
    }
    t_cap = n;
    return 0;
}

static MH_XVNNI float xq_hsum(__m256 v)
{
    return _mm512_reduce_add_ps(_mm512_zextps256_ps512(v));
}

/* 32 four-bit codes times 32 int8 activations, scale folded in. With lv the
 * same codes meet the second level of the activations as well, so a group
 * costs one more dot pair and one more multiply pair. */
static inline MH_XVNNI void xq_group(__m256 *acc, const uint8_t *qs32, const int8_t *xa,
                                     const int8_t *xa2, float f0, float f1,
                                     float g0, float g1, const int lv)
{
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i q = _mm256_loadu_si256((const __m256i *)qs32);
    __m256i lo = _mm256_and_si256(q, m0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    __m256i s0 = _mm256_dpbusd_epi32(zero, lo, _mm256_loadu_si256((const __m256i *)xa));
    __m256i s1 = _mm256_dpbusd_epi32(zero, hi, _mm256_loadu_si256((const __m256i *)(xa + 32)));
    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(f0), *acc);
    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(f1), *acc);
    if (lv) {
        s0 = _mm256_dpbusd_epi32(zero, lo, _mm256_loadu_si256((const __m256i *)xa2));
        s1 = _mm256_dpbusd_epi32(zero, hi, _mm256_loadu_si256((const __m256i *)(xa2 + 32)));
        *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(g0), *acc);
        *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(g1), *acc);
    }
}

/* the row loop, shared by the per-call kernel and the prepared one. xq2 and
 * dx2 hold the second level of the activations; NULL means one level. */
static MH_XVNNI void xq_rows(float *y, const void *W, const int8_t *xq, const float *dx,
                             const int8_t *xq2, const float *dx2, const float *xs,
                             int n_out, int n_in)
{
    const int nb = n_in / MH_QK_K;
    const int lv = (xq2 != NULL) && mh_i8_form() == 2;
    (void)dx2;   /* step2 follows from step1 */
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        /* four chains: one would stall on the fma latency of the add */
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qs = row[b].qs;
            const uint8_t *sc = row[b].scales;
            const int8_t *xqb = xq + (size_t)b * MH_QK_K;
            const int8_t *xq2b = lv ? xq2 + (size_t)b * MH_QK_K : NULL;
            const float *dxb = dx + (size_t)b * 8;
            const float *xsb = xs + (size_t)b * 8;
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t s[8], m[8];
            mh_q4_k_scales8(sc, s, m);
            /* the two scales of a call: one per group. The second level needs
             * its own pair, so it is read only when lv is on. */
#define XQ_GRP(ACC, P, G0, G1)                                                  \
            xq_group(&ACC, qs + (P) * 32, xqb + (P) * 64,                       \
                     lv ? xq2b + (P) * 64 : NULL,                               \
                     d * (float)s[G0] * dxb[G0], d * (float)s[G1] * dxb[G1],   \
                     lv ? d * (float)s[G0] * dxb[G0] * 0.0078125f : 0.0f,      \
                     lv ? d * (float)s[G1] * dxb[G1] * 0.0078125f : 0.0f, lv)
            XQ_GRP(a0, 0, 0, 1);
            XQ_GRP(a1, 1, 2, 3);
            XQ_GRP(a2, 2, 4, 5);
            XQ_GRP(a3, 3, 6, 7);
#undef XQ_GRP
            for (int k = 0; k < 8; k++) mins += (dm * (float)m[k]) * xsb[k];
        }
        y[r] = xq_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) - mins;
    }
}

static MH_XVNNI void x_mv_q4_k_i8(float *y, const void *W, const float *x,
                                  int n_out, int n_in)
{
    if (!xq_ok() || !mh_fused_ok(n_in, MH_QK_K) || xq_scratch((size_t)n_in) != 0) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    const int lv = mh_i8_form() == 2;
    if (lv) xq_quant2(t_xq, t_dx, t_xq2, t_dx2, x, n_in);
    else xq_quant(t_xq, t_dx, x, n_in);
    mh_fused_xs(t_xs, x, n_in, 32);
    xq_rows(y, W, t_xq, t_dx, lv ? t_xq2 : NULL, lv ? t_dx2 : NULL, t_xs, n_out, n_in);
}

/* --- prepared activations, shared by the pool ------------------------------ */
typedef struct {
    int     n_in;
    int     lv;
    int8_t *xq;
    int8_t *xq2;
    float  *dx;
    float  *dx2;
    float  *xs;
} xq_prep;

static __thread xq_prep t_prep;
static __thread size_t t_prep_cap;

static MH_XVNNI void *x_i8_prep(const float *x, int n_in)
{
    if (!xq_ok() || !x || n_in <= 0 || n_in % 32 != 0) return NULL;
    if (t_prep_cap < (size_t)n_in) {
        if (xq_grow(&t_prep.xq, &t_prep.xq2, &t_prep.dx, &t_prep.dx2,
                    &t_prep.xs, (size_t)n_in) != 0) {
            t_prep_cap = 0;
            return NULL;
        }
        t_prep_cap = (size_t)n_in;
    }
    t_prep.n_in = n_in;
    t_prep.lv = mh_i8_form() == 2;
    if (t_prep.lv) xq_quant2(t_prep.xq, t_prep.dx, t_prep.xq2, t_prep.dx2, x, n_in);
    else xq_quant(t_prep.xq, t_prep.dx, x, n_in);
    mh_fused_xs(t_prep.xs, x, n_in, 32);
    return &t_prep;
}

static MH_XVNNI void x_i8_prep_free(void *prep) { (void)prep; }

static MH_XVNNI void x_mv_q4_k_i8_pre(float *y, const void *W, const void *prep,
                                      int n_out, int n_in)
{
    const xq_prep *p = (const xq_prep *)prep;
    if (!xq_ok() || !p || p->n_in != n_in || !mh_fused_ok(n_in, MH_QK_K)) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    xq_rows(y, W, p->xq, p->dx, p->lv ? p->xq2 : NULL, p->lv ? p->dx2 : NULL,
            p->xs, n_out, n_in);
}

/* --- batched prompt: one weight block against eight tokens ----------------
 * The block is read once and feeds one vpdpbusd per token, so the prompt pays
 * for the weight bytes once instead of once per token. */
#define MH_XQ_TILE 8

static MH_XVNNI void x_mv_q4_k_i8_batch(float *const *y, const void *W,
                                        const float *const *x, int n_tok, int n_out,
                                        int n_in)
{
    if (!xq_ok() || n_tok <= 0 || !mh_fused_ok(n_in, MH_QK_K)) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 8;
    const int full = n_in / 32;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;

    int8_t *xq = mh_alloc((size_t)n_tok * (size_t)n_in);
    float  *dx = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)full);
    float  *xs = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    float  *sfl = mh_alloc(sizeof(float) * (size_t)ng);
    float  *mfl = mh_alloc(sizeof(float) * (size_t)ng);
    float  *sc = mh_alloc(sizeof(float) * (size_t)n_tok * (size_t)ng);
    if (!xq || !dx || !xs || !sfl || !mfl || !sc) {
        mh_free(xq); mh_free(dx); mh_free(xs); mh_free(sfl); mh_free(mfl); mh_free(sc);
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    for (int t = 0; t < n_tok; t++) {
        xq_quant(xq + (size_t)t * n_in, dx + (size_t)t * full, x[t], n_in);
        mh_fused_xs(xs + (size_t)t * ng, x[t], n_in, 32);
    }

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t s8[8], m8[8];
            mh_q4_k_scales8(row[b].scales, s8, m8);
            for (int g = 0; g < 8; g++) {
                sfl[b * 8 + g] = d * (float)s8[g];
                mfl[b * 8 + g] = dm * (float)m8[g];
            }
        }
        /* one step of the row times one step of the token, per group */
        for (int t = 0; t < n_tok; t++)
            for (int b = 0; b < nb; b++)
                _mm256_storeu_ps(sc + (size_t)t * ng + b * 8,
                                 _mm256_mul_ps(_mm256_loadu_ps(sfl + b * 8),
                                               _mm256_loadu_ps(dx + (size_t)t * ng + b * 8)));
        for (int t0 = 0; t0 < n_tok; t0 += MH_XQ_TILE) {
            const int nt = n_tok - t0 < MH_XQ_TILE ? n_tok - t0 : MH_XQ_TILE;
            __m256 acc[MH_XQ_TILE];
            for (int k = 0; k < MH_XQ_TILE; k++) acc[k] = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs = row[b].qs;
                for (int g = 0; g < 8; g++) {
                    const __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qs + (size_t)(g >> 1) * 32));
                    const __m256i q8 = (g & 1)
                        ? _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f)
                        : _mm256_and_si256(q, m0f);
                    for (int k = 0; k < nt; k++) {
                        const int8_t *xa = xq + (size_t)(t0 + k) * n_in +
                                           (size_t)b * MH_QK_K + (size_t)g * 32;
                        __m256i s32 = _mm256_dpbusd_epi32(
                            zero, q8, _mm256_loadu_si256((const __m256i *)xa));
                        acc[k] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(s32),
                            _mm256_set1_ps(sc[(size_t)(t0 + k) * ng + b * 8 + g]), acc[k]);
                    }
                }
            }
            for (int k = 0; k < nt; k++) {
                const float *sx = xs + (size_t)(t0 + k) * ng;
                __m256 nv = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++)
                    nv = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + b * 8),
                                         _mm256_loadu_ps(sx + b * 8), nv);
                y[t0 + k][r] = xq_hsum(acc[k]) - xq_hsum(nv);
            }
        }
    }
    mh_free(xq); mh_free(dx); mh_free(xs); mh_free(sfl); mh_free(mfl); mh_free(sc);
}

/* --- two, four and batched tokens, one weight block decode ---------------- */
static void x2_mv_q4_k(float *y0, float *y1, const void *W,
                       const float *x0, const float *x1, int n_out, int n_in)
{
    if (!mh_fused_ok(n_in, MH_QK_K) || (n_in / 32) > MH_FUSED_XS_MAX) {
        mh_mv_zero(y0, n_out); mh_mv_zero(y1, n_out); return;
    }
    const int nb = n_in / MH_QK_K;
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    float xs0[MH_FUSED_XS_MAX], xs1[MH_FUSED_XS_MAX];
    mh_fused_xs(xs0, x0, n_in, 32);
    mh_fused_xs(xs1, x1, n_in, 32);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        float mins0 = 0.0f, mins1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xp0 = x0 + (size_t)b * MH_QK_K;
            const float *xp1 = x1 + (size_t)b * MH_QK_K;
            const uint8_t *qs = row[b].qs;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            const float *xb0 = xs0 + (size_t)b * 8;
            const float *xb1 = xs1 + (size_t)b * 8;
            int is = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0, m0, sc1, m1;
                mh_q4_k_scale_min(is + 0, row[b].scales, &sc0, &m0);
                mh_q4_k_scale_min(is + 1, row[b].scales, &sc1, &m1);
                __m128i qa = _mm_loadu_si128((const __m128i *)qs);
                __m128i qb = _mm_loadu_si128((const __m128i *)(qs + 16));
                __m128i loa = _mm_and_si128(qa, m0f), lob = _mm_and_si128(qb, m0f);
                __m128i hia = _mm_and_si128(_mm_srli_epi16(qa, 4), m0f);
                __m128i hib = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
                __m512 v0 = _mm512_set1_ps(d * (float)sc0);
                __m512 v1 = _mm512_set1_ps(d * (float)sc1);
                const int o = j * 64;
                a0 = q16_fma(loa, xp0 + o, a0, v0);
                a1 = q16_fma(loa, xp1 + o, a1, v0);
                a0 = q16_fma(lob, xp0 + o + 16, a0, v0);
                a1 = q16_fma(lob, xp1 + o + 16, a1, v0);
                a0 = q16_fma(hia, xp0 + o + 32, a0, v1);
                a1 = q16_fma(hia, xp1 + o + 32, a1, v1);
                a0 = q16_fma(hib, xp0 + o + 48, a0, v1);
                a1 = q16_fma(hib, xp1 + o + 48, a1, v1);
                mins0 += (dm * (float)m0) * xb0[j * 2 + 0] + (dm * (float)m1) * xb0[j * 2 + 1];
                mins1 += (dm * (float)m0) * xb1[j * 2 + 0] + (dm * (float)m1) * xb1[j * 2 + 1];
                qs += 32;
                is += 2;
            }
        }
        y0[r] = _mm512_reduce_add_ps(a0) - mins0;
        y1[r] = _mm512_reduce_add_ps(a1) - mins1;
    }
}

#define X2_WRAP(NAME, FN)                                                     \
static void NAME(float *y0, float *y1, const void *W,                         \
                 const float *x0, const float *x1, int n_out, int n_in)       \
{ FN(y0, W, x0, n_out, n_in); FN(y1, W, x1, n_out, n_in); }
X2_WRAP(x2_mv_f16, x_mv_f16)
X2_WRAP(x2_mv_bf16, x_mv_bf16)
X2_WRAP(x2_mv_q4_0, x_mv_q4_0)
X2_WRAP(x2_mv_q5_0, x_mv_q5_0)
X2_WRAP(x2_mv_q8_0, x_mv_q8_0)
X2_WRAP(x2_mv_q6_k, x_mv_q6_k)
#undef X2_WRAP

static void x4_mv_q4_k(float *y0, float *y1, float *y2, float *y3, const void *W,
                       const float *x0, const float *x1, const float *x2,
                       const float *x3, int n_out, int n_in)
{
    x2_mv_q4_k(y0, y1, W, x0, x1, n_out, n_in);
    x2_mv_q4_k(y2, y3, W, x2, x3, n_out, n_in);
}

static void xb_mv_q4_k8(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    int t = 0;
    for (; t + 1 < n_tok; t += 2)
        x2_mv_q4_k(y[t], y[t + 1], W, x[t], x[t + 1], n_out, n_in);
    if (t < n_tok) x_mv_q4_k(y[t], W, x[t], n_out, n_in);
}
static void xb_mv_q4_k3(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    xb_mv_q4_k8(y, W, x, n_tok, n_out, n_in);
}
static void xb_mv_q6_k(float *const *y, const void *W, const float *const *x,
                       int n_tok, int n_out, int n_in)
{
    int t = 0;
    for (; t + 1 < n_tok; t += 2)
        x2_mv_q6_k(y[t], y[t + 1], W, x[t], x[t + 1], n_out, n_in);
    if (t < n_tok) x_mv_q6_k(y[t], W, x[t], n_out, n_in);
}
static void xb_mv_q6_k3(float *const *y, const void *W, const float *const *x,
                        int n_tok, int n_out, int n_in)
{
    xb_mv_q6_k(y, W, x, n_tok, n_out, n_in);
}

const mh_backend mh_be_avx512 = {
    .name = "avx512",
    .req = "avx512f+bw+dq",
    .rmsnorm = x_rmsnorm,
    .softmax = mh_softmax_plain,
    .silu_mul = mh_silu_mul_plain,
    .rope = mh_rope_plain,
    .vec_scale_add = mh_vec_scale_add_plain,
    .dot_f32 = x_dot,
    .matvec_f32 = x_mv_f32,
    .matvec_f16 = x_mv_f16,
    .matvec_bf16 = x_mv_bf16,
    .matvec_q4_0 = x_mv_q4_0,
    .matvec_q5_0 = x_mv_q5_0,
    .matvec_q8_0 = x_mv_q8_0,
    .matvec_q2_k = mh_mv_q2_k_fused,
    .matvec_q3_k = mh_mv_q3_k_fused,
    .matvec_q4_k = x_mv_q4_k,
    .matvec_q5_k = mh_mv_q5_k_fused,
    /* int8 activations: 512-bit quantisation, 256-bit dots. The kernels check
     * the cpu themselves, so a machine without AVX512-VNNI gets zeros here
     * only if the dispatch is wrong; the caller asks the same question. */
    .matvec_q4_k_i8 = x_mv_q4_k_i8,
    .i8_prep = x_i8_prep,
    .i8_prep_free = x_i8_prep_free,
    .matvec_q4_k_i8_pre = x_mv_q4_k_i8_pre,
    .matvec_q4_k_i8_batch = x_mv_q4_k_i8_batch,
    .i8_ok = mh_x512_entry_ok,
    .matvec_q6_k = x_mv_q6_k,
    .matvec_f16_2 = x2_mv_f16,
    .matvec_bf16_2 = x2_mv_bf16,
    .matvec_q4_0_2 = x2_mv_q4_0,
    .matvec_q5_0_2 = x2_mv_q5_0,
    .matvec_q8_0_2 = x2_mv_q8_0,
    .matvec_q4_k_2 = x2_mv_q4_k,
    .matvec_q6_k_2 = x2_mv_q6_k,
    .matvec_q2_k_2 = mh_mv_q2_k_2,
    .matvec_q3_k_2 = mh_mv_q3_k_2,
    .matvec_q5_k_2 = mh_mv_q5_k_2,
    .matvec_q4_k_4 = x4_mv_q4_k,
    .matvec_q4_k_batch = xb_mv_q4_k8,
    .matvec_q6_k_batch = xb_mv_q6_k,
    .matvec_q6_k_batch3 = xb_mv_q6_k3,
    .matvec_q4_k_batch3 = xb_mv_q4_k3,
    .dequant = x_dequant,
};
