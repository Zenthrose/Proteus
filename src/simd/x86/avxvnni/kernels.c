/* AVX-VNNI int8 activation kernel for Q4_K. Opt-in only, never the default.
 *
 * The float Q4_K kernels keep the 2e-5 rule. This kernel trades accuracy for
 * instruction count: the activations are quantized to int8 once per 32 values,
 * and vpdpbusd sums four products per lane in one instruction.
 *
 * A Q4_K value is  d*sc*q - dmin*m  with q in 0..15, so for one block
 *
 *   dot = d*sc*dx * sum(q*xq) - dmin*m * sum(x)
 *
 * The min term uses the exact float sum of x over each 32 group, which the
 * fused float path already computes. Only the q*x product is quantized, and
 * that is where the error comes from: about 1e-3 to 1e-2 relative, not 2e-5.
 * `--int8-check` measures it against the double reference.
 *
 * This file is compiled with -mavx2 -mfma -mno-avxvnni. No other file gets
 * those flags. The object is linked into every build, so it must be safe on a
 * cpu without AVX-VNNI:
 *
 *   1. only the leaf kernels carry the VNNI target attribute, and the file
 *      option is off, so the compiler cannot put a VNNI instruction in a plain
 *      function such as the entry check below;
 *   2. the three exported calls ask mh_vnni_entry_ok() first, and that runs
 *      plain scalar CPUID. A caller that got the dispatch wrong gets zeros,
 *      not an illegal instruction.
 */
#include <immintrin.h>
#include <cpuid.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"

/* VNNI only inside the functions that carry this. A function without it cannot
 * be inlined into one with it, or the other way round, so the boundary holds. */
#define MH_VNNI __attribute__((target("avx2,fma,avxvnni")))

/* The object's way in: plain scalar CPUID and XGETBV, no vector register. It
 * answers the one question a C entry point of this object can answer without
 * VNNI: is the instruction set usable here, OS state included. The dispatch in
 * ws_matvec.c asks it, and the calls below ask it again, because the object
 * must not trust its caller. */
int mh_vnni_entry_ok(void)
{
    const char *off = getenv("MH_NO_VNNI");   /* test switch: act as if absent */
    if (off && *off && *off != '0') return 0;

    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    const unsigned osxsave = (c >> 27) & 1u, avx = (c >> 28) & 1u;
    if (!osxsave || !avx) return 0;
    unsigned lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    if ((lo & 0x6u) != 0x6u) return 0;        /* the OS does not save ymm */
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    if (!((b >> 5) & 1u)) return 0;           /* avx2 */
    if (a < 1) return 0;                      /* leaf 7 has no subleaf 1 */
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return 0;
    if (!((a >> 4) & 1u)) return 0;           /* avx_vnni */
    return 1;
}

/* the answer cannot change inside one process */
static int vnni_ok(void)
{
    static int ok = -1;
    if (ok < 0) ok = mh_vnni_entry_ok();
    return ok;
}

/* int8 activations, one scale per 32 values.
 *
 * This runs once per call in every thread, and the pool calls one matvec per
 * row block, so a scalar loop here cost more than the kernel saved. The block
 * is 32 floats, four 256-bit vectors, and the rounding is cvtps_epi32 in the
 * current mode, the same rule as lrintf. */
static MH_VNNI void quant_act(int8_t *xq, float *dx, const float *x, int n)
{
    const __m256 mabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xp = x + (size_t)b * 32;
        __m256 v0 = _mm256_loadu_ps(xp);
        __m256 v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        __m256 a = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, mabs),
                                               _mm256_and_ps(v1, mabs)),
                                 _mm256_max_ps(_mm256_and_ps(v2, mabs),
                                               _mm256_and_ps(v3, mabs)));
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float amax = _mm_cvtss_f32(m);
        int8_t *q = xq + (size_t)b * 32;
        if (!(amax > 0.0f)) {
            dx[b] = 0.0f;
            _mm256_storeu_si256((__m256i *)q, _mm256_setzero_si256());
            continue;
        }
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        dx[b] = amax / 127.0f;
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i b8 = _mm256_packs_epi16(p01, p23);
        b8 = _mm256_permutevar8x32_epi32(b8, order);
        _mm256_storeu_si256((__m256i *)q, b8);
    }
}

/* Per-thread scratch, grown once. The width is a property of the tensor, and
 * the widest feed-forward plane here is 13824, so a fixed stack array sized by
 * 8192 overflowed on the 14B. */
static __thread int8_t *t_xq;
static __thread int8_t *t_xq2;
static __thread float *t_dx;
static __thread float *t_dx2;
static __thread float *t_xs;
static __thread size_t t_cap;

static int scratch_get(size_t n)
{
    if (t_cap >= n) return 0;
    int8_t *q = realloc(t_xq, n);
    int8_t *q2 = realloc(t_xq2, n);
    float *d = realloc(t_dx, (n / 16 + 2) * sizeof(float));   /* one per 16 is the finer step */
    float *d2 = realloc(t_dx2, (n / 16 + 2) * sizeof(float));
    float *s = realloc(t_xs, n * sizeof(float));
    if (!q || !q2 || !d || !d2 || !s) {
        free(q); free(q2); free(d); free(d2); free(s);
        t_xq = NULL; t_xq2 = NULL; t_dx = NULL; t_dx2 = NULL; t_xs = NULL; t_cap = 0;
        return -1;
    }
    t_xq = q; t_xq2 = q2; t_dx = d; t_dx2 = d2; t_xs = s; t_cap = n;
    return 0;
}

static inline MH_VNNI float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* one 32-value group: 32 four-bit codes times 32 int8 activations */
static inline MH_VNNI void i8_group(__m256 *acc, const uint8_t *qs32, const int8_t *xa,
                                    float f0, float f1, __m256i m0f, __m256i zero)
{
    __m256i q = _mm256_loadu_si256((const __m256i *)qs32);
    __m256i lo = _mm256_and_si256(q, m0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
    __m256i s0 = _mm256_dpbusd_epi32(zero, lo, _mm256_loadu_si256((const __m256i *)xa));
    __m256i s1 = _mm256_dpbusd_epi32(zero, hi, _mm256_loadu_si256((const __m256i *)(xa + 32)));
    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(f0), *acc);
    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(f1), *acc);
}

/* --- two accuracy knobs -----------------------------------------------------
 *
 * MH_I8_COLS=16 gives one step per 16 values instead of 32. One vpdpbusd lane
 * holds four consecutive weights, so lanes 0 to 3 of a group are the first 16
 * values and lanes 4 to 7 are the second 16: the scale of a group becomes a
 * vector of two halves, and no instruction is added.
 *
 * MH_I8_LEVELS=2 adds a second int8 level for the part the first one rounded
 * away: x = step1*q1 + step2*q2 + e, with e below step1/254. That one doubles
 * the dots of a group.
 *
 * Both are read once. 16 wins over 2 when both are set. */
/* levels this backend offers: 2 when the two-level kernel can run here */
int mh_i8_levels(void) { return vnni_ok() ? 2 : 0; }

/* 0: one step per 32, one level. 1: one step per 16. 2: two int8 levels.
 * mh_i8_form() is the one place that reads MH_I8_COLS and MH_I8_LEVELS, so
 * every backend moves with the same switch (simd/common.h). */
static int i8_mode(void) { return mh_i8_form(); }

static MH_VNNI float amax_p(const float *p, int n)
{
    const __m256 mabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 a = _mm256_setzero_ps();
    for (int i = 0; i + 8 <= n; i += 8)
        a = _mm256_max_ps(a, _mm256_and_ps(_mm256_loadu_ps(p + i), mabs));
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static MH_VNNI void pack32(int8_t *q, __m256i i0, __m256i i1, __m256i i2, __m256i i3)
{
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
    __m256i b8 = _mm256_packs_epi16(p01, p23);
    _mm256_storeu_si256((__m256i *)q, _mm256_permutevar8x32_epi32(b8, order));
}

/* 16 values, one step */
static MH_VNNI void quant16(int8_t *q, float *step, const float *xp)
{
    __m256 v0 = _mm256_loadu_ps(xp), v1 = _mm256_loadu_ps(xp + 8);
    float amax = amax_p(xp, 16);
    if (!(amax > 0.0f)) {
        *step = 0.0f;
        _mm_storeu_si128((__m128i *)q, _mm_setzero_si128());
        return;
    }
    *step = amax / 127.0f;
    const __m256 inv = _mm256_set1_ps(127.0f / amax);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
    __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    _mm_storeu_si128((__m128i *)q,
                     _mm_packs_epi16(_mm256_castsi256_si128(p),
                                     _mm256_extracti128_si256(p, 1)));
}

/* 4 values, one step. vpdpbusd sums four values per lane and the tile scales
 * each lane on its own, so a step per 4 values is the finest step the kernel
 * can use without an instruction in the inner loop. It keeps one large value
 * from setting the step of its three neighbours: on random data the step is
 * about 15% smaller than one per 16 values, and on real activations, which have
 * outliers, the gain is larger. The tile was over its limit on the 13824-wide
 * 14B plane with one step per 16 values. */
static MH_VNNI void quant4(int8_t *q, float *step, const float *xp)
{
    const __m128 v = _mm_loadu_ps(xp);
    __m128 m = _mm_andnot_ps(_mm_set1_ps(-0.0f), v);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    const float amax = _mm_cvtss_f32(m);
    if (!(amax > 0.0f)) {
        *step = 0.0f;
        const uint32_t z = 0;
        memcpy(q, &z, 4);
        return;
    }
    *step = amax / 127.0f;
    const __m128i i32 = _mm_cvtps_epi32(_mm_mul_ps(v, _mm_set1_ps(127.0f / amax)));
    const __m128i i16 = _mm_packs_epi32(i32, i32);
    const uint32_t u = (uint32_t)_mm_cvtsi128_si32(_mm_packs_epi16(i16, i16));
    memcpy(q, &u, 4);
}

/* 16 values, two levels: the second one holds the rounding residue of x, with
 * step2 = step1/128, so q2 = round(x*128/step1) - 128*q1 and |q2| <= 64. This
 * is the per-call kernel's second level, kept per 16 values so the tile's
 * scale vector still holds two scales per 32-value group. */
static MH_VNNI void quant16_2(int8_t *q1, int8_t *q2, float *step, const float *xp)
{
    __m256 v0 = _mm256_loadu_ps(xp), v1 = _mm256_loadu_ps(xp + 8);
    float amax = amax_p(xp, 16);
    if (!(amax > 0.0f)) {
        *step = 0.0f;
        _mm_storeu_si128((__m128i *)q1, _mm_setzero_si128());
        _mm_storeu_si128((__m128i *)q2, _mm_setzero_si128());
        return;
    }
    *step = amax / 127.0f;
    const __m256 inv = _mm256_set1_ps(127.0f / amax);
    const __m256 inv2 = _mm256_set1_ps(127.0f * 128.0f / amax);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
    __m256i r0 = _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv2)),
                                  _mm256_slli_epi32(i0, 7));
    __m256i r1 = _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, inv2)),
                                  _mm256_slli_epi32(i1, 7));
    __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    _mm_storeu_si128((__m128i *)q1,
                     _mm_packs_epi16(_mm256_castsi256_si128(p),
                                     _mm256_extracti128_si256(p, 1)));
    p = _mm256_permute4x64_epi64(_mm256_packs_epi32(r0, r1), 0xD8);
    _mm_storeu_si128((__m128i *)q2,
                     _mm_packs_epi16(_mm256_castsi256_si128(p),
                                     _mm256_extracti128_si256(p, 1)));
}

/* 32 values, two levels: the second one holds the rounding residue of x.
 *
 * The second step is fixed at step1/128 instead of amax2/127. Two gains:
 *
 *   1. step2 = step1/128, so the row loop builds its scale from the first one
 *      with a single multiply, not a second vector of four multiplies and a
 *      broadcast per group. On a narrow row (the 1.3B) that vector was most of
 *      the extra cost.
 *   2. q2 = round((x - step1*q1)/step2) = round(x*128/step1) - 128*q1, because
 *      128*q1 is an integer and rounding does not move under a whole shift.
 *      So there is no second amax pass over the residue.
 *
 * |x/step1| <= 127, so |x*128/step1| <= 16256 and |q2| = |128*(x/step1 - q1)|
 * <= 64: q2 always fits int8 and needs no clamp. The error is step1/256, the
 * same as the amax form gave (step1/254). */
static MH_VNNI void quant32_2(int8_t *q1, float *s1, int8_t *q2, float *s2,
                              const float *xp)
{
    __m256 v0 = _mm256_loadu_ps(xp), v1 = _mm256_loadu_ps(xp + 8);
    __m256 v2 = _mm256_loadu_ps(xp + 16), v3 = _mm256_loadu_ps(xp + 24);
    float amax = amax_p(xp, 32);
    if (!(amax > 0.0f)) {
        *s1 = 0.0f; *s2 = 0.0f;
        _mm256_storeu_si256((__m256i *)q1, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i *)q2, _mm256_setzero_si256());
        return;
    }
    *s1 = amax / 127.0f;
    *s2 = *s1 * (1.0f / 128.0f);
    const __m256 inv = _mm256_set1_ps(127.0f / amax);
    const __m256 inv2 = _mm256_set1_ps(127.0f * 128.0f / amax);   /* x*128/step1 */
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));
    pack32(q1, i0, i1, i2, i3);
    /* round(x*128/step1) - 128*q1, which is the residue in units of step1/128 */
    pack32(q2, _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv2)),
                                _mm256_slli_epi32(i0, 7)),
               _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, inv2)),
                                _mm256_slli_epi32(i1, 7)),
               _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv2)),
                                _mm256_slli_epi32(i2, 7)),
               _mm256_sub_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, inv2)),
                                _mm256_slli_epi32(i3, 7)));
}

/* quantize one activation vector in the mode the process chose */
static MH_VNNI void quant_mode(int8_t *xq, float *dx, int8_t *xq2, float *dx2,
                               const float *x, int n)
{
    switch (i8_mode()) {
    case 1:
        for (int i = 0; i < n / 16; i++) quant16(xq + (size_t)i * 16, dx + i, x + (size_t)i * 16);
        break;
    case 2:
        for (int i = 0; i < n / 32; i++)
            quant32_2(xq + (size_t)i * 32, dx + i, xq2 + (size_t)i * 32, dx2 + i,
                      x + (size_t)i * 32);
        break;
    default:
        quant_act(xq, dx, x, n);
        break;
    }
}

/* the row loop. mode is a literal at every call site and the function is
 * always_inline, so the step count and the second level fold away: a runtime
 * `if (steps == 16)` inside the group loop cost 30% when it was tried. */
static inline MH_VNNI __attribute__((always_inline)) void i8_rows_mode(
        float *y, const void *W, const int8_t *xq, const float *dx,
        const int8_t *xq2, const float *dx2, const float *xs,
        int n_out, int n_in, const int mode)
{
    const int nb = n_in / MH_QK_K;
    const int steps = (mode == 1) ? 16 : 8;   /* steps per block */
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256 r128 = _mm256_set1_ps(1.0f / 128.0f);   /* step2 / step1 */
    (void)dx2;   /* step2 follows from step1, so the second scale array is unused */

    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        /* No software prefetch here: the row loop walks the weights forward,
         * and the hardware prefetcher already covers that stream. Two rows
         * ahead cost 5% when it was measured on a 230 MB matvec, and eight rows
         * cost 6% (BENCHMARK.md §9c). */
        /* Four accumulators, one per 32-value group of the block. One chain
         * would make eight dependent adds per block, and every add waits four
         * cycles for the one before it, so the chain sets the speed. */
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        float mins = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *qs = row[b].qs;
            const uint8_t *sc = row[b].scales;
            const int8_t *xqb = xq + (size_t)b * MH_QK_K;
            const float *dxb = dx + (size_t)b * (size_t)steps;
            const int8_t *xq2b = xq2 ? xq2 + (size_t)b * MH_QK_K : NULL;
            const float *xsb = xs + (size_t)b * 8;
            float d = mh_f16_to_f32(row[b].d);
            float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t s[8], m[8];
            mh_q4_k_scales8(sc, s, m);
            /* One 32-byte code vector holds the low nibbles of one 32-value
             * group and the high nibbles of the next, so one step of this
             * macro feeds two groups. P is a literal and ACC is a register, so
             * the four chains stay in registers: an array of vectors spills
             * and cost 30% when it was tried. */
#define MH_I8_STEP(ACC, P)                                                      \
            do {                                                                \
                const __m256i q = _mm256_loadu_si256(                            \
                    (const __m256i *)(qs + (size_t)(P) * 32));                  \
                const __m256i lo = _mm256_and_si256(q, m0f);                     \
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f); \
                __m256 sl, sh;                                                  \
                if (steps == 16) {                                              \
                    const float f = d * (float)s[(P) * 2];                      \
                    const float h = d * (float)s[(P) * 2 + 1];                  \
                    const float l0 = f * dxb[(P) * 4 + 0], l1 = f * dxb[(P) * 4 + 1]; \
                    const float h0 = h * dxb[(P) * 4 + 2], h1 = h * dxb[(P) * 4 + 3]; \
                    sl = _mm256_setr_ps(l0, l0, l0, l0, l1, l1, l1, l1);        \
                    sh = _mm256_setr_ps(h0, h0, h0, h0, h1, h1, h1, h1);        \
                } else {                                                        \
                    sl = _mm256_set1_ps(d * (float)s[(P) * 2] * dxb[(P) * 2]);  \
                    sh = _mm256_set1_ps(d * (float)s[(P) * 2 + 1] * dxb[(P) * 2 + 1]); \
                }                                                               \
                __m256i t = _mm256_dpbusd_epi32(zero, lo,                        \
                    _mm256_loadu_si256((const __m256i *)(xqb + (size_t)(P) * 64))); \
                ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sl, ACC);          \
                t = _mm256_dpbusd_epi32(zero, hi,                               \
                    _mm256_loadu_si256((const __m256i *)(xqb + (size_t)(P) * 64 + 32))); \
                ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sh, ACC);          \
                if (mode == 2) {                                                \
                    /* step2 = step1/128, so one multiply of the first scale */ \
                    const __m256 sl2 = _mm256_mul_ps(sl, r128);                 \
                    const __m256 sh2 = _mm256_mul_ps(sh, r128);                 \
                    t = _mm256_dpbusd_epi32(zero, lo,                            \
                        _mm256_loadu_si256((const __m256i *)(xq2b + (size_t)(P) * 64))); \
                    ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sl2, ACC);      \
                    t = _mm256_dpbusd_epi32(zero, hi,                            \
                        _mm256_loadu_si256((const __m256i *)(xq2b + (size_t)(P) * 64 + 32))); \
                    ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sh2, ACC);      \
                }                                                               \
            } while (0)
            MH_I8_STEP(a0, 0);
            MH_I8_STEP(a1, 1);
            MH_I8_STEP(a2, 2);
            MH_I8_STEP(a3, 3);
#undef MH_I8_STEP
            mins += (dm * (float)m[0]) * xsb[0] + (dm * (float)m[1]) * xsb[1];
            mins += (dm * (float)m[2]) * xsb[2] + (dm * (float)m[3]) * xsb[3];
            mins += (dm * (float)m[4]) * xsb[4] + (dm * (float)m[5]) * xsb[5];
            mins += (dm * (float)m[6]) * xsb[6] + (dm * (float)m[7]) * xsb[7];
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        y[r] = hsum256_ps(sum) - mins;
    }
}

/* --- two output rows per activation read, two-level form --------------------
 * Decode reads the whole model for one token, and the row form reads the
 * quantized activation again for every output row. Two rows share that read
 * here. Each row keeps its own four chains and the same order of adds, so
 * every output value is the same bits as the row form.
 */
/* Measured on 12 December and not kept: two rows per read is slower on the
 * 1.3B (16.2 to 16.4 tok/s against 17.3 to 22.8 for one row) because decode is
 * bound by the weight stream, and two weight streams per thread give the
 * hardware prefetcher two strides. Bit-identical to the row form (checked on
 * the golden files). MH_I8_PAIR_DEC=1 runs it for an A/B. */
static int i8_pair_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("MH_I8_PAIR_DEC");
        on = (env && *env == '1') ? 1 : 0;
    }
    return on;
}

#define STEP1(ACC, QS, D, SCL, P)                                                \
    do {                                                                         \
        const __m256i qq = _mm256_loadu_si256(                                   \
            (const __m256i *)((QS) + (size_t)(P) * 32));                         \
        const __m256i lo = _mm256_and_si256(qq, m0f);                            \
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qq, 4), m0f);      \
        const float f = (D) * (float)(SCL)[(P) * 2];                             \
        const float h = (D) * (float)(SCL)[(P) * 2 + 1];                         \
        const __m256 sl = _mm256_set1_ps(f * dxb[(P) * 2]);                      \
        const __m256 sh = _mm256_set1_ps(h * dxb[(P) * 2 + 1]);                  \
        __m256i t = _mm256_dpbusd_epi32(zero, lo,                                 \
            _mm256_loadu_si256((const __m256i *)(xqb + (size_t)(P) * 64)));      \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sl, ACC);                   \
        t = _mm256_dpbusd_epi32(zero, hi,                                        \
            _mm256_loadu_si256((const __m256i *)(xqb + (size_t)(P) * 64 + 32))); \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), sh, ACC);                   \
        /* second level: the same scale vector times 1/128, folded into the      \
         * value so the loop keeps two fewer live vectors and does not spill */  \
        t = _mm256_dpbusd_epi32(zero, lo,                                        \
            _mm256_loadu_si256((const __m256i *)(xq2b + (size_t)(P) * 64)));     \
        ACC = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(t), r128), sl,    \
                              ACC);                                              \
        t = _mm256_dpbusd_epi32(zero, hi,                                        \
            _mm256_loadu_si256((const __m256i *)(xq2b + (size_t)(P) * 64 + 32)));\
        ACC = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(t), r128), sh,    \
                              ACC);                                              \
    } while (0)

static MH_VNNI void i8_pair2(float *y, const void *W, const int8_t *xq, const float *dx,
                             const int8_t *xq2, const float *xs, int n_out, int n_in)
{
    const int nb = n_in / MH_QK_K;
    const int steps = 8;                 /* mode 2: dx has 8 scales per block */
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256 r128 = _mm256_set1_ps(1.0f / 128.0f);
    int r = 0;
    for (; r + 1 < n_out; r += 2) {
        const mh_block_q4_k *r0 = w + (size_t)r * (size_t)nb;
        const mh_block_q4_k *r1 = r0 + nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        float m0 = 0.0f, m1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *q0 = r0[b].qs, *q1 = r1[b].qs;
            const int8_t *xqb = xq + (size_t)b * MH_QK_K;
            const int8_t *xq2b = xq2 + (size_t)b * MH_QK_K;
            const float *dxb = dx + (size_t)b * (size_t)steps;
            const float *xsb = xs + (size_t)b * 8;
            uint8_t s0[8], n0[8], s1[8], n1[8];
            const float d0 = mh_f16_to_f32(r0[b].d), dm0 = mh_f16_to_f32(r0[b].dmin);
            const float d1 = mh_f16_to_f32(r1[b].d), dm1 = mh_f16_to_f32(r1[b].dmin);
            mh_q4_k_scales8(r0[b].scales, s0, n0);
            mh_q4_k_scales8(r1[b].scales, s1, n1);
            STEP1(a0, q0, d0, s0, 0);
            STEP1(a1, q0, d0, s0, 1);
            STEP1(a2, q0, d0, s0, 2);
            STEP1(a3, q0, d0, s0, 3);
            STEP1(b0, q1, d1, s1, 0);
            STEP1(b1, q1, d1, s1, 1);
            STEP1(b2, q1, d1, s1, 2);
            STEP1(b3, q1, d1, s1, 3);
            m0 += (dm0 * (float)n0[0]) * xsb[0] + (dm0 * (float)n0[1]) * xsb[1];
            m0 += (dm0 * (float)n0[2]) * xsb[2] + (dm0 * (float)n0[3]) * xsb[3];
            m0 += (dm0 * (float)n0[4]) * xsb[4] + (dm0 * (float)n0[5]) * xsb[5];
            m0 += (dm0 * (float)n0[6]) * xsb[6] + (dm0 * (float)n0[7]) * xsb[7];
            m1 += (dm1 * (float)n1[0]) * xsb[0] + (dm1 * (float)n1[1]) * xsb[1];
            m1 += (dm1 * (float)n1[2]) * xsb[2] + (dm1 * (float)n1[3]) * xsb[3];
            m1 += (dm1 * (float)n1[4]) * xsb[4] + (dm1 * (float)n1[5]) * xsb[5];
            m1 += (dm1 * (float)n1[6]) * xsb[6] + (dm1 * (float)n1[7]) * xsb[7];
        }
        const __m256 s0v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        const __m256 s1v = _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3));
        y[r] = hsum256_ps(s0v) - m0;
        y[r + 1] = hsum256_ps(s1v) - m1;
    }
    if (r < n_out) {
        const size_t rb = sizeof(mh_block_q4_k) * (size_t)nb;
        i8_rows_mode(y + r, (const char *)W + (size_t)r * rb, xq, dx, xq2, NULL, xs,
                     1, n_in, 2);
    }
}

/* the row loop, shared by the per-call kernel and the prepared one */
static MH_VNNI void i8_rows(float *y, const void *W, const int8_t *xq, const float *dx,
                            const int8_t *xq2, const float *dx2, const float *xs,
                            int n_out, int n_in)
{
    switch (i8_mode()) {
    case 1:  i8_rows_mode(y, W, xq, dx, NULL, NULL, xs, n_out, n_in, 1); break;
    case 2:
        if (n_out >= 2 && i8_pair_on() && dx2 != NULL)
            i8_pair2(y, W, xq, dx, xq2, xs, n_out, n_in);
        else
            i8_rows_mode(y, W, xq, dx, xq2, dx2, xs, n_out, n_in, 2);
        break;
    default: i8_rows_mode(y, W, xq, dx, NULL, NULL, xs, n_out, n_in, 0); break;
    }
}

void mh_mv_q4_k_i8_vnni(float *y, const void *W, const float *x, int n_out, int n_in)
{
    if (!vnni_ok()) {   /* wrong dispatch: zeros, never a trap */
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    if (!mh_fused_ok(n_in, MH_QK_K) || scratch_get((size_t)n_in) != 0) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    quant_mode(t_xq, t_dx, t_xq2, t_dx2, x, n_in);
    mh_fused_xs(t_xs, x, n_in, 32);
    i8_rows(y, W, t_xq, t_dx, t_xq2, t_dx2, t_xs, n_out, n_in);
}

/* --- batched prompt: one weight block against eight tokens ----------------
 *
 * The code stays a byte vector and feeds vpdpbusd once per token, so a block
 * is read once for eight tokens. Every token costs one dot, one convert, one
 * multiply and one add per 32 weights, and the activations are read as one
 * 32-byte vector per token instead of four.
 *
 * The step is one per 4 values, the width of one vpdpbusd lane: the scale of a
 * 32-value group is already a vector of eight floats, so eight steps per group
 * cost no instruction in the loop. With one step per 16 values the tile read
 * 6.12e-02 at 13824 wide, over its 6e-2 ceiling; one per 4 reads 3.51e-02 there
 * and 3.72e-02 at 5632, and one large value no longer sets the step of its
 * neighbours. The token-in-lane form keeps the 16-value step, because its
 * scales are two per group by layout.
 *
 * The first version kept its accumulators in an array indexed by a variable
 * token number, so every add read and wrote memory. Eight named registers now
 * hold the tile, and the per-row scale matrix is gone: the row scale is one
 * broadcast per group and the token step is one vector built once per call.
 */
#define MH_I8_TILE 8

/* one 32-byte code group, one token: the dot, then the two scales */
#define MH_I8_TILE_STEP(ACC, XA, XA2, DXV, DXV2, SV, Q8)                        \
    do {                                                                         \
        __m256i d32 = _mm256_dpbusd_epi32(                                       \
            _mm256_setzero_si256(), (Q8),                                        \
            _mm256_loadu_si256((const __m256i *)(XA)));                          \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32),                         \
                                _mm256_mul_ps((SV), _mm256_loadu_ps(DXV)),       \
                                (ACC));                                         \
        if (XA2) {   /* the wide planes: add the second level, step1/128 */      \
            __m256i e32 = _mm256_dpbusd_epi32(                                   \
                _mm256_setzero_si256(), (Q8),                                    \
                _mm256_loadu_si256((const __m256i *)(XA2)));                     \
            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(e32),                     \
                                    _mm256_mul_ps((SV), _mm256_loadu_ps(DXV2)),  \
                                    (ACC));                                      \
        }                                                                        \
    } while (0)

/* The prompt of one matvec, quantized once and read by every worker. The row
 * blocks of one matvec are tiny (25 to 70 rows), so the self-quantizing form
 * used to redo this work in every block: 10,776 calls on one 1.3B prefill.
 *
 * One int8 level with a step per 16 values. vpdpbusd sums four values per
 * lane, so the step of a 32-value group is a vector of two halves and adds no
 * instruction, and 16 values is the form that held the logit gate (BENCHMARK.md
 * §8). This form is opt-in (--int8-tile): it changes the greedy text of the
 * devstral file, which the golden gate does not allow by default.
 */
typedef struct {
    int     n_tok, n_in, ng, stride;
    int8_t *xq;    /* n_tok rows, one step per 4 values, stride padded */
    int8_t *xq16;  /* the same prompt with one step per 16 values: the eight-row
                    * repacked tile and the token-in-lane form read two scales
                    * per 32-value group, so they need this copy */
    float  *dxv;   /* 8 floats per token and 32-value group */
    int8_t *xq2;   /* second level of xq, one step per 16 values, wider planes */
    float  *dxv2;  /* its scales, step1/128, 8 floats per token and group */
    float  *xs;    /* exact float sum per token and 32-value group */
    float  *xc;    /* rounding residue per token and group, or NULL */
    float  *bsc;   /* one scale per 16 values, token major, n_tok * ng * 2 */
    int8_t *xt4;   /* whole 8-token tiles, see i8_batch_rowsT */
    float  *dxg;   /* the same scales, token minor, per tile */
    float  *xsg;   /* the exact sums, token minor, per tile */
    int     ntile; /* whole 8-token tiles in xt4, dxg and xsg */
} i8_batch_prep;

static __thread i8_batch_prep t_bprep;
static __thread size_t t_bcap_xq, t_bcap_xq16, t_bcap_dxv, t_bcap_xq2, t_bcap_dxv2,
                      t_bcap_xs, t_bcap_xc, t_bcap_bsc, t_bcap_xt4, t_bcap_dxg, t_bcap_xsg;
static __thread float *t_xc;
/* the second level lives in its own buffers: the prep hands out NULL when the
 * width does not need it, and the buffer must stay for the next prep */
static __thread int8_t *t_xq2;
static __thread float  *t_dxv2;

/* Where the four-value step runs. The reference check measures the 16-value
 * step at 5.03e-02 at 5632 wide, under the 6e-2 ceiling, and 6.12e-02 at 13824,
 * over it. So a plane wider than MH_I8_STEP4_MIN takes the 4-value step, and no
 * width above MH_I8_STEP4_MAX does: the check does not cover one, and a form it
 * does not cover must not move a recorded reply (the 24B file has 32768
 * planes). The 14B has 5120 and 13824, so only its feed-forward planes change. */
#define MH_I8_STEP4_MIN 8192
#define MH_I8_STEP4_MAX 16384
static int tileT_on(void);   /* the token-in-lane form keeps the 16-value step */

/* The second level on every plane of the file, not only on a wide one. The
 * 24B is the one model whose one-level tile is over the 2e-2 text gate on its
 * 5120-wide planes as much as on its 32768-wide ones, so the profile turns
 * this on for it (mh_profile_i8_level2). */
static int g_lv2_all = -1;
static int lv2_all_on(void)
{
    if (g_lv2_all < 0) {
        const char *env = getenv("MH_I8_LEVEL2");
        g_lv2_all = (env && *env == '0') ? 0 : ((env && *env) ? 1 : 0);
    }
    return g_lv2_all;
}

void mh_set_i8_lv2(int on)
{
    /* the env already decided: a forced 0 wins over the profile */
    const char *env = getenv("MH_I8_LEVEL2");
    if (env && *env) { g_lv2_all = *env != '0'; return; }
    g_lv2_all = on ? 1 : 0;
}

/* The residue correction on one level: the int part uses codes q in 0..15,
 * whose mean is 7.5, so adding 7.5*sum(res) to each block leaves the error as
 * sum((q-7.5)*res) instead of sum(q*res). It costs one add per group, not a
 * second dot, and reads about half the error. The 8B keeps the second level
 * instead: this form still moved one top-1 token that sat on a tie.
 * MH_I8_CENTER=1 runs it for an A/B. */
static int center_on(void)
{
    const char *env = getenv("MH_I8_CENTER");
    return env && *env && *env != '0';
}

void *mh_i8_batch_prep(const float *const *x, int n_tok, int n_in)
{
    if (!vnni_ok() || !x || n_tok <= 0 || n_in <= 0 || n_in % 32 != 0) return NULL;
    const int nb = n_in / MH_QK_K;
    const int ng = nb * 8;
    const int nstep = n_in / 16;
    /* One step per 4 values for the default tile: the lane is four values wide,
     * so the scale vector carries eight steps per 32-value group at no cost in
     * the inner loop. The token-in-lane form reads two steps per group from bsc
     * and dxg, so it keeps the 16-value quantisation, and so does the prompt on
     * a run that pins it. */
    const char *s4 = getenv("MH_I8_STEP4");   /* A/B: 0 keeps the 16-value step */
    const char *l2 = getenv("MH_I8_LEVEL2");  /* A/B: 0 keeps one level */
    const int lv2 = (l2 && *l2 == '0') ? 0
                  : (!tileT_on() && (n_in > MH_I8_STEP4_MAX ||
                                     (l2 && *l2) || lv2_all_on()));
    const int quad = lv2 ? 0
                   : ((s4 && *s4 == '0') ? 0
                      : (!tileT_on() && n_in > MH_I8_STEP4_MIN &&
                         n_in <= MH_I8_STEP4_MAX));
    /* one level only: the second level is exact, so it takes no residue
     * correction. Every plane needs the term, not just the wide ones: with
     * it on the 12288-wide planes alone the prompt read 2.92e-02. */
    const int center = !lv2 && center_on();
    const int nq = quad ? n_in / 4 : 0;
    /* A plane wider than MH_I8_STEP4_MAX has no check behind the one-level
     * step: the 24B's 32768-wide planes read 5.8e-02 over the 2e-2 text gate.
     * There the tile takes the per-call kernel's second level, step1/128, and
     * --int8-check measures it at that width. The profile turns the same level
     * on for every plane of that file. MH_I8_LEVEL2=0 pins one level. */
    /* Pad the row stride by 64 bytes. Without the pad the eight rows of a
     * tile are 2048 or 4096 bytes apart, so eight loads of one group land in
     * one cache set and the tile waits on its own aliasing. */
    const int stride = (n_in + 64 + 63) & ~63;
    const size_t nxq = (size_t)n_tok * (size_t)stride;
    const size_t ndxv = (size_t)n_tok * (size_t)ng * 8;
    const size_t nxs = (size_t)n_tok * (size_t)ng;
    if (t_bcap_xq < nxq) {
        int8_t *q = realloc(t_bprep.xq, nxq);
        if (!q) return NULL;
        t_bprep.xq = q; t_bcap_xq = nxq;
    }
    if (t_bcap_xq16 < nxq) {
        int8_t *q = realloc(t_bprep.xq16, nxq);
        if (!q) return NULL;
        t_bprep.xq16 = q; t_bcap_xq16 = nxq;
    }
    if (t_bcap_dxv < ndxv) {
        float *d = realloc(t_bprep.dxv, sizeof(float) * ndxv);
        if (!d) return NULL;
        t_bprep.dxv = d; t_bcap_dxv = ndxv;
    }
    if (lv2) {
        if (t_bcap_xq2 < nxq) {
            int8_t *q = realloc(t_xq2, nxq);
            if (!q) return NULL;
            t_xq2 = q; t_bcap_xq2 = nxq;
        }
        if (t_bcap_dxv2 < ndxv) {
            float *d = realloc(t_dxv2, sizeof(float) * ndxv);
            if (!d) return NULL;
            t_dxv2 = d; t_bcap_dxv2 = ndxv;
        }
    }
    t_bprep.xq2 = lv2 ? t_xq2 : NULL;
    t_bprep.dxv2 = lv2 ? t_dxv2 : NULL;
    if (t_bcap_xs < nxs) {
        float *s = realloc(t_bprep.xs, sizeof(float) * nxs);
        if (!s) return NULL;
        t_bprep.xs = s; t_bcap_xs = nxs;
    }
    t_bprep.xc = NULL;
    if (center) {
        if (t_bcap_xc < nxs) {
            float *s = realloc(t_xc, sizeof(float) * nxs);
            if (!s) return NULL;
            t_xc = s; t_bcap_xc = nxs;
        }
        t_bprep.xc = t_xc;
    }
    const int ntile = quad ? 0 : n_tok / 8;
    t_bprep.ntile = ntile;
    if (t_bcap_bsc < (size_t)n_tok * (size_t)ng * 2) {
        const size_t n = (size_t)n_tok * (size_t)ng * 2;
        float *d = realloc(t_bprep.bsc, sizeof(float) * n);
        if (!d) return NULL;
        t_bprep.bsc = d; t_bcap_bsc = n;
    }
    if (ntile > 0) {
        const size_t nxt = (size_t)ntile * (size_t)ng * 256;
        const size_t ndg = (size_t)ntile * (size_t)ng * 16;
        const size_t nsg = (size_t)ntile * (size_t)ng * 8;
        if (t_bcap_xt4 < nxt) {
            int8_t *q = realloc(t_bprep.xt4, nxt);
            if (!q) return NULL;
            t_bprep.xt4 = q; t_bcap_xt4 = nxt;
        }
        if (t_bcap_dxg < ndg) {
            float *d = realloc(t_bprep.dxg, sizeof(float) * ndg);
            if (!d) return NULL;
            t_bprep.dxg = d; t_bcap_dxg = ndg;
        }
        if (t_bcap_xsg < nsg) {
            float *d = realloc(t_bprep.xsg, sizeof(float) * nsg);
            if (!d) return NULL;
            t_bprep.xsg = d; t_bcap_xsg = nsg;
        }
    }
    t_bprep.n_tok = n_tok; t_bprep.n_in = n_in; t_bprep.ng = ng;
    t_bprep.stride = stride;

    for (int t = 0; t < n_tok; t++) {
        int8_t *q = t_bprep.xq + (size_t)t * stride;
        int8_t *q16 = t_bprep.xq16 + (size_t)t * stride;
        const float *xt = x[t];
        float dx[1024];
        float *dall = NULL;
        float *dst = dx;
        const int need = quad ? nq : nstep;
        if (need > (int)(sizeof dx / sizeof dx[0])) {
            dall = malloc(sizeof(float) * (size_t)need);
            dst = dall;
        }
        if (!dst) return NULL;
        int8_t *q2 = lv2 ? t_bprep.xq2 + (size_t)t * stride : NULL;
        /* One step per 16 values always: the eight-row repacked tile and the
         * token-in-lane form read two scales per group from bsc, and they
         * decode xq16. On a wide plane the same pass also writes the second
         * level, with step1/128 for its scale. */
        if (lv2) {
            for (int s = 0; s < nstep; s++)
                quant16_2(q16 + (size_t)s * 16, q2 + (size_t)s * 16, dst + s,
                          xt + (size_t)s * 16);
        } else {
            for (int s = 0; s < nstep; s++)
                quant16(q16 + (size_t)s * 16, dst + s, xt + (size_t)s * 16);
        }
        memcpy(t_bprep.bsc + (size_t)t * ng * 2, dst, sizeof(float) * (size_t)ng * 2);
        if (quad) {
            for (int s = 0; s < nq; s++)
                quant4(q + (size_t)s * 4, dst + s, xt + (size_t)s * 4);
            /* dst is already in lane order: eight steps per 32-value group */
            memcpy(t_bprep.dxv + (size_t)t * ng * 8, dst, sizeof(float) * (size_t)nq);
        } else {
            memcpy(q, q16, (size_t)n_in);   /* one step per 16 values */
            for (int g = 0; g < ng; g++) {
                const float a = dst[2 * g], b = dst[2 * g + 1];
                _mm256_storeu_ps(t_bprep.dxv + ((size_t)t * ng + g) * 8,
                                 _mm256_setr_ps(a, a, a, a, b, b, b, b));
                if (lv2)
                    _mm256_storeu_ps(t_bprep.dxv2 + ((size_t)t * ng + g) * 8,
                                     _mm256_setr_ps(a * (1.0f / 128.0f), a * (1.0f / 128.0f),
                                                    a * (1.0f / 128.0f), a * (1.0f / 128.0f),
                                                    b * (1.0f / 128.0f), b * (1.0f / 128.0f),
                                                    b * (1.0f / 128.0f), b * (1.0f / 128.0f)));
            }
        }
        mh_fused_xs(t_bprep.xs + (size_t)t * ng, xt, n_in, 32);
        if (center) {
            /* res = x - step*q over each 32-value block, from the copy the
             * tile really reads: the 4-value quantisation inside the band,
             * the 16-value one outside it. The kernel adds 7.5*sum(res). */
            float *rs = t_bprep.xc + (size_t)t * ng;
            for (int g = 0; g < ng; g++) {
                __m128 acc = _mm_setzero_ps();
                const int w = quad ? 4 : 16;
                const int nc = 32 / w;
                for (int c = 0; c < nc; c++) {
                    const int s = g * (32 / w) + c;
                    const float step = dst[s];
                    const int8_t *qq = (quad ? q : q16) + (size_t)s * w;
                    for (int i = 0; i < w; i += 4) {
                        const __m128i qb = _mm_cvtsi32_si128(*(const int32_t *)(qq + i));
                        const __m128 qf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(qb));
                        acc = _mm_add_ps(acc, _mm_sub_ps(
                            _mm_loadu_ps(xt + (size_t)s * w + i),
                            _mm_mul_ps(qf, _mm_set1_ps(step))));
                    }
                }
                __m128 h = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
                h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
                rs[g] = _mm_cvtss_f32(h);
            }
        }
        free(dall);
    }
    /* The transposed copy for the token-in-lane tile: for every 8-token tile,
     * for every 32-value group and every 4-value chunk, one 32-byte vector
     * holds the four values of each of the eight tokens. The scales and the
     * exact sums get the same order, so a token is lane k of both. */
    for (int tile = 0; tile < ntile; tile++) {
        int8_t *xtr = t_bprep.xt4 + (size_t)tile * (size_t)ng * 256;
        float *dg = t_bprep.dxg + (size_t)tile * (size_t)ng * 16;
        float *sgx = t_bprep.xsg + (size_t)tile * (size_t)ng * 8;
        for (int g = 0; g < ng; g++) {
            for (int c = 0; c < 8; c++) {
                for (int k = 0; k < 8; k++)
                    memcpy(xtr + ((size_t)g * 8 + c) * 32 + k * 4,
                           t_bprep.xq16 + (size_t)(tile * 8 + k) * stride
                               + (size_t)g * 32 + c * 4, 4);
            }
            for (int h = 0; h < 2; h++)
                for (int k = 0; k < 8; k++)
                    dg[((size_t)g * 2 + h) * 8 + k] =
                        t_bprep.bsc[(size_t)(tile * 8 + k) * ng * 2 + g * 2 + h];
            for (int k = 0; k < 8; k++)
                sgx[(size_t)g * 8 + k] = t_bprep.xs[(size_t)(tile * 8 + k) * ng + g];
        }
    }
    return &t_bprep;
}

void mh_i8_batch_prep_free(void *prep) { (void)prep; }


static MH_VNNI void i8_batch_rows_from(float *const *y, const void *W,
                                       const i8_batch_prep *p, int n_out, int t_lo);

static MH_VNNI void i8_batch_rows(float *const *y, const void *W,
                                  const i8_batch_prep *p, int n_out)
{
    i8_batch_rows_from(y, W, p, n_out, 0);
}

static MH_VNNI void i8_batch_rows_from(float *const *y, const void *W,
                                       const i8_batch_prep *p, int n_out, int t_lo)
{
    const int nb = p->n_in / MH_QK_K;
    const int ng = p->ng;
    const float *xs = p->xs;
    const float *xc = p->xc;
    /* the widest plane in these files is 13824 values: 432 groups of 32 */
    float sfl[1024], mfl[1024];
    if (ng > (int)(sizeof sfl / sizeof sfl[0])) {
        for (int t = 0; t < p->n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_k *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float d = mh_f16_to_f32(row[b].d);
            const float dm = mh_f16_to_f32(row[b].dmin);
            uint8_t sc8[8], mn8[8];
            mh_q4_k_scales8(row[b].scales, sc8, mn8);
            for (int g = 0; g < 8; g++) {
                sfl[b * 8 + g] = d * (float)sc8[g];
                mfl[b * 8 + g] = dm * (float)mn8[g];
            }
        }
        for (int t0 = t_lo; t0 < p->n_tok; t0 += MH_I8_TILE) {
            const int nt = p->n_tok - t0 < MH_I8_TILE ? p->n_tok - t0 : MH_I8_TILE;
            /* the tail repeats the last token: its results are not stored, so
             * the tile always runs eight wide */
            const int8_t *xa[MH_I8_TILE];
            const float *dv[MH_I8_TILE];
            const int8_t *xa2[MH_I8_TILE];
            const float *dv2[MH_I8_TILE];
            for (int k = 0; k < MH_I8_TILE; k++) {
                const int t = t0 + (k < nt ? k : nt - 1);
                xa[k] = p->xq + (size_t)t * p->stride;
                dv[k] = p->dxv + (size_t)t * ng * 8;
                xa2[k] = p->xq2 ? p->xq2 + (size_t)t * p->stride : NULL;
                dv2[k] = p->dxv2 ? p->dxv2 + (size_t)t * ng * 8 : NULL;
            }
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const uint8_t *qs = row[b].qs;
                for (int g = 0; g < 8; g++) {
                    const __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qs + (size_t)(g >> 1) * 32));
                    const __m256i q8 = (g & 1)
                        ? _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f)
                        : _mm256_and_si256(q, m0f);
                    const __m256 sv = _mm256_set1_ps(sfl[b * 8 + g]);
                    const size_t off = (size_t)b * MH_QK_K + (size_t)g * 32;
                    const size_t doff = (size_t)(b * 8 + g) * 8;
                    MH_I8_TILE_STEP(a0, xa[0] + off, xa2[0] ? xa2[0] + off : NULL,
                                    dv[0] + doff, dv2[0] ? dv2[0] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a1, xa[1] + off, xa2[1] ? xa2[1] + off : NULL,
                                    dv[1] + doff, dv2[1] ? dv2[1] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a2, xa[2] + off, xa2[2] ? xa2[2] + off : NULL,
                                    dv[2] + doff, dv2[2] ? dv2[2] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a3, xa[3] + off, xa2[3] ? xa2[3] + off : NULL,
                                    dv[3] + doff, dv2[3] ? dv2[3] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a4, xa[4] + off, xa2[4] ? xa2[4] + off : NULL,
                                    dv[4] + doff, dv2[4] ? dv2[4] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a5, xa[5] + off, xa2[5] ? xa2[5] + off : NULL,
                                    dv[5] + doff, dv2[5] ? dv2[5] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a6, xa[6] + off, xa2[6] ? xa2[6] + off : NULL,
                                    dv[6] + doff, dv2[6] ? dv2[6] + doff : NULL, sv, q8);
                    MH_I8_TILE_STEP(a7, xa[7] + off, xa2[7] ? xa2[7] + off : NULL,
                                    dv[7] + doff, dv2[7] ? dv2[7] + doff : NULL, sv, q8);
                }
            }
            const __m256 acc[MH_I8_TILE] = { a0, a1, a2, a3, a4, a5, a6, a7 };
            for (int k = 0; k < nt; k++) {
                const float *sx = xs + (size_t)(t0 + k) * ng;
                const float *rx = xc ? xc + (size_t)(t0 + k) * ng : NULL;
                __m256 nv = _mm256_setzero_ps(), cv = _mm256_setzero_ps();
                for (int b = 0; b < nb; b++) {
                    nv = _mm256_fmadd_ps(_mm256_loadu_ps(mfl + b * 8),
                                         _mm256_loadu_ps(sx + b * 8), nv);
                    if (rx)
                        cv = _mm256_fmadd_ps(_mm256_loadu_ps(sfl + b * 8),
                                             _mm256_loadu_ps(rx + b * 8), cv);
                }
                y[t0 + k][r] = hsum256_ps(acc[k]) - hsum256_ps(nv) +
                               (rx ? 7.5f * hsum256_ps(cv) : 0.0f);
            }
        }
    }
}

/* Two output rows in one pass over a tile of four tokens. The row form reads
 * the whole quantized prompt again for every output row, so a prompt pass costs
 * rows x tokens x n_in activation bytes. Two rows share the read and the two
 * tiles still add up in the same order per row, so each output value is the
 * same bits as before. Eight accumulators, the same number as the one-row form,
 * so nothing spills; four tokens instead of eight keeps the tile of one thread
 * at 22 KiB, inside a 32 KiB L1. */
#define MH_I8_RT 4

static MH_VNNI void i8_rows2(float *const *y, const mh_block_q4_k *row0,
                             const mh_block_q4_k *row1, const i8_batch_prep *p,
                             int r0, int r1, int nb, int ng)
{
    const float *xs = p->xs;
    const float *xc = p->xc;
    float s0[1024], t0[1024], s1[1024], t1[1024];
    for (int b = 0; b < nb; b++) {
        uint8_t sc8[8], mn8[8];
        float d = mh_f16_to_f32(row0[b].d), dm = mh_f16_to_f32(row0[b].dmin);
        mh_q4_k_scales8(row0[b].scales, sc8, mn8);
        for (int g = 0; g < 8; g++) {
            s0[b * 8 + g] = d * (float)sc8[g];
            t0[b * 8 + g] = dm * (float)mn8[g];
        }
        d = mh_f16_to_f32(row1[b].d);
        dm = mh_f16_to_f32(row1[b].dmin);
        mh_q4_k_scales8(row1[b].scales, sc8, mn8);
        for (int g = 0; g < 8; g++) {
            s1[b * 8 + g] = d * (float)sc8[g];
            t1[b * 8 + g] = dm * (float)mn8[g];
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int i0 = 0; i0 < p->n_tok; i0 += MH_I8_RT) {
        const int nt = p->n_tok - i0 < MH_I8_RT ? p->n_tok - i0 : MH_I8_RT;
        const int8_t *xa[MH_I8_RT];
        const float *dv[MH_I8_RT];
        const int8_t *xa2[MH_I8_RT];
        const float *dv2[MH_I8_RT];
        for (int k = 0; k < MH_I8_RT; k++) {
            const int tt = i0 + (k < nt ? k : nt - 1);
            xa[k] = p->xq + (size_t)tt * p->stride;
            dv[k] = p->dxv + (size_t)tt * ng * 8;
            xa2[k] = p->xq2 ? p->xq2 + (size_t)tt * p->stride : NULL;
            dv2[k] = p->dxv2 ? p->dxv2 + (size_t)tt * ng * 8 : NULL;
        }
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const uint8_t *q0 = row0[b].qs, *q1 = row1[b].qs;
            for (int g = 0; g < 8; g++) {
                const __m256i w0 = _mm256_loadu_si256(
                    (const __m256i *)(q0 + (size_t)(g >> 1) * 32));
                const __m256i w1 = _mm256_loadu_si256(
                    (const __m256i *)(q1 + (size_t)(g >> 1) * 32));
                const __m256i c0 = (g & 1)
                    ? _mm256_and_si256(_mm256_srli_epi16(w0, 4), m0f)
                    : _mm256_and_si256(w0, m0f);
                const __m256i c1 = (g & 1)
                    ? _mm256_and_si256(_mm256_srli_epi16(w1, 4), m0f)
                    : _mm256_and_si256(w1, m0f);
                const __m256 sv0 = _mm256_set1_ps(s0[b * 8 + g]);
                const __m256 sv1 = _mm256_set1_ps(s1[b * 8 + g]);
                const size_t off = (size_t)b * MH_QK_K + (size_t)g * 32;
                const size_t doff = (size_t)(b * 8 + g) * 8;
                MH_I8_TILE_STEP(a0, xa[0] + off, xa2[0] ? xa2[0] + off : NULL,
                                dv[0] + doff, dv2[0] ? dv2[0] + doff : NULL, sv0, c0);
                MH_I8_TILE_STEP(a1, xa[1] + off, xa2[1] ? xa2[1] + off : NULL,
                                dv[1] + doff, dv2[1] ? dv2[1] + doff : NULL, sv0, c0);
                MH_I8_TILE_STEP(a2, xa[2] + off, xa2[2] ? xa2[2] + off : NULL,
                                dv[2] + doff, dv2[2] ? dv2[2] + doff : NULL, sv0, c0);
                MH_I8_TILE_STEP(a3, xa[3] + off, xa2[3] ? xa2[3] + off : NULL,
                                dv[3] + doff, dv2[3] ? dv2[3] + doff : NULL, sv0, c0);
                MH_I8_TILE_STEP(b0, xa[0] + off, xa2[0] ? xa2[0] + off : NULL,
                                dv[0] + doff, dv2[0] ? dv2[0] + doff : NULL, sv1, c1);
                MH_I8_TILE_STEP(b1, xa[1] + off, xa2[1] ? xa2[1] + off : NULL,
                                dv[1] + doff, dv2[1] ? dv2[1] + doff : NULL, sv1, c1);
                MH_I8_TILE_STEP(b2, xa[2] + off, xa2[2] ? xa2[2] + off : NULL,
                                dv[2] + doff, dv2[2] ? dv2[2] + doff : NULL, sv1, c1);
                MH_I8_TILE_STEP(b3, xa[3] + off, xa2[3] ? xa2[3] + off : NULL,
                                dv[3] + doff, dv2[3] ? dv2[3] + doff : NULL, sv1, c1);
            }
        }
        const __m256 ac0[MH_I8_RT] = { a0, a1, a2, a3 };
        const __m256 ac1[MH_I8_RT] = { b0, b1, b2, b3 };
        for (int k = 0; k < nt; k++) {
            const float *sx = xs + (size_t)(i0 + k) * (size_t)ng;
            const float *rx = xc ? xc + (size_t)(i0 + k) * (size_t)ng : NULL;
            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
            __m256 w0 = _mm256_setzero_ps(), w1 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                const __m256 gs = _mm256_loadu_ps(sx + b * 8);
                v0 = _mm256_fmadd_ps(_mm256_loadu_ps(t0 + b * 8), gs, v0);
                v1 = _mm256_fmadd_ps(_mm256_loadu_ps(t1 + b * 8), gs, v1);
                if (rx) {
                    const __m256 rs = _mm256_loadu_ps(rx + b * 8);
                    w0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + b * 8), rs, w0);
                    w1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + b * 8), rs, w1);
                }
            }
            float y0 = hsum256_ps(ac0[k]) - hsum256_ps(v0);
            float y1 = hsum256_ps(ac1[k]) - hsum256_ps(v1);
            if (rx) {   /* q in 0..15 has mean 7.5: add 7.5*sum(res) */
                y0 += 7.5f * hsum256_ps(w0);
                y1 += 7.5f * hsum256_ps(w1);
            }
            y[i0 + k][r0] = y0;
            y[i0 + k][r1] = y1;
        }
    }
}

/* --- eight rows in the lanes -------------------------------------------------
 *
 * The 16-value tile reads the quantized prompt once per two output rows. Here
 * the lanes hold eight output rows and four prompt tokens go through per pass,
 * so the prompt is read once per eight rows. A prompt chunk is one 4-byte load
 * broadcast to all eight lanes: one byte per value.
 *
 * The codes are repacked once per tensor into a byte per value with eight rows
 * interleaved, plus a float vector of the eight row scales and one of the eight
 * row mins per 32-value group. That is twice the bytes of the nibble blocks,
 * so it is built only for a file the store holds whole. The sums are the same
 * products in a different order, so the text gate decides (BENCHMARK.md §9r).
 */
typedef struct {
    int      n_out, nb, ng, nblk;
    uint8_t *codes;   /* [blk][group][chunk][lane][4] = 256 bytes per block and group */
    float   *scl;     /* [blk][group][8] row scale */
    float   *mins;    /* [blk][group][8] row min scale */
} mh_rep8;

void *mh_i8_repack_q4_k(const void *W, int n_out, int n_in)
{
    if (!vnni_ok() || !W || n_out < 8 || n_in <= 0 || n_in % MH_QK_K != 0) return NULL;
    const int nb = n_in / MH_QK_K, ng = nb * 8, nblk = n_out / 8;
    mh_rep8 *r = malloc(sizeof *r);
    if (!r) return NULL;
    r->n_out = n_out; r->nb = nb; r->ng = ng; r->nblk = nblk;
    r->codes = malloc((size_t)nblk * (size_t)ng * 256);
    r->scl = malloc(sizeof(float) * (size_t)nblk * (size_t)ng * 8);
    r->mins = malloc(sizeof(float) * (size_t)nblk * (size_t)ng * 8);
    if (!r->codes || !r->scl || !r->mins) {
        free(r->codes); free(r->scl); free(r->mins); free(r);
        return NULL;
    }
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    for (int blk = 0; blk < nblk; blk++)
        for (int gb = 0; gb < ng; gb++) {
            const int b = gb / 8, g = gb % 8;
            uint8_t *dst = r->codes + ((size_t)blk * (size_t)ng + gb) * 256;
            for (int rr = 0; rr < 8; rr++) {
                const mh_block_q4_k *row = w + (size_t)(blk * 8 + rr) * (size_t)nb;
                const uint8_t *qs = row[b].qs + (size_t)(g >> 1) * 32;
                for (int c = 0; c < 8; c++)
                    for (int j = 0; j < 4; j++) {
                        const uint8_t byte = qs[c * 4 + j];
                        dst[c * 32 + rr * 4 + j] = (g & 1) ? (uint8_t)(byte >> 4)
                                                          : (uint8_t)(byte & 0x0F);
                    }
                const float d = mh_f16_to_f32(row[b].d);
                const float dm = mh_f16_to_f32(row[b].dmin);
                uint8_t sc8[8], mn8[8];
                mh_q4_k_scales8(row[b].scales, sc8, mn8);
                r->scl[((size_t)blk * (size_t)ng + gb) * 8 + rr] = d * (float)sc8[g];
                r->mins[((size_t)blk * (size_t)ng + gb) * 8 + rr] = dm * (float)mn8[g];
            }
        }
    return r;
}

void mh_i8_repack_free(void *rep)
{
    mh_rep8 *r = (mh_rep8 *)rep;
    if (!r) return;
    free(r->codes); free(r->scl); free(r->mins); free(r);
}

int mh_i8_repack_blocks(const void *rep)
{
    const mh_rep8 *r = (const mh_rep8 *)rep;
    return r ? r->nblk : 0;
}

/* one block: eight output rows, four prompt tokens per pass */
MH_VNNI void mh_i8_tile8_block(float *const *y, const void *rep, const void *prep,
                       int n_tok, int n_in, int blk)
{
    (void)n_in;
    const mh_rep8 *r = (const mh_rep8 *)rep;
    const i8_batch_prep *p = (const i8_batch_prep *)prep;
    if (!r || !p || blk < 0 || blk >= r->nblk || n_tok <= 0) return;
    const int ng = r->ng;
    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int nt = n_tok - t0 < 4 ? n_tok - t0 : 4;
        /* the eight-row tile scales two halves of each group, so it reads the
         * 16-value copy, never the 4-value one */
        const int8_t *x0 = p->xq16 + (size_t)(t0 + 0) * p->stride;
        const int8_t *x1 = p->xq16 + (size_t)(t0 + (1 < nt ? 1 : nt - 1)) * p->stride;
        const int8_t *x2 = p->xq16 + (size_t)(t0 + (2 < nt ? 2 : nt - 1)) * p->stride;
        const int8_t *x3 = p->xq16 + (size_t)(t0 + (3 < nt ? 3 : nt - 1)) * p->stride;
        const float *p0 = p->bsc + (size_t)(t0 + 0) * ng * 2;
        const float *p1 = p->bsc + (size_t)(t0 + (1 < nt ? 1 : nt - 1)) * ng * 2;
        const float *p2 = p->bsc + (size_t)(t0 + (2 < nt ? 2 : nt - 1)) * ng * 2;
        const float *p3 = p->bsc + (size_t)(t0 + (3 < nt ? 3 : nt - 1)) * ng * 2;
        const float *sx0 = p->xs + (size_t)(t0 + 0) * ng;
        const float *sx1 = p->xs + (size_t)(t0 + (1 < nt ? 1 : nt - 1)) * ng;
        const float *sx2 = p->xs + (size_t)(t0 + (2 < nt ? 2 : nt - 1)) * ng;
        const float *sx3 = p->xs + (size_t)(t0 + (3 < nt ? 3 : nt - 1)) * ng;
        __m256 acc[4], na[4];
        for (int k = 0; k < 4; k++) acc[k] = na[k] = _mm256_setzero_ps();
        const uint8_t *codes = r->codes + (size_t)blk * (size_t)ng * 256;
        const float *scl = r->scl + (size_t)blk * (size_t)ng * 8;
        const float *mins = r->mins + (size_t)blk * (size_t)ng * 8;
        for (int gb = 0; gb < ng; gb++) {
            const uint8_t *wv = codes + (size_t)gb * 256;
            const float *sc = scl + (size_t)gb * 8;
            const float *mn = mins + (size_t)gb * 8;
            const int8_t *a0 = x0 + (size_t)gb * 32, *a1 = x1 + (size_t)gb * 32;
            const int8_t *a2 = x2 + (size_t)gb * 32, *a3 = x3 + (size_t)gb * 32;
            __m256i sA0 = _mm256_setzero_si256(), sA1 = sA0, sA2 = sA0, sA3 = sA0;
            __m256i sB0 = sA0, sB1 = sA0, sB2 = sA0, sB3 = sA0;
            for (int c = 0; c < 4; c++) {
                const __m256i w = _mm256_loadu_si256((const __m256i *)(wv + c * 32));
                sA0 = _mm256_dpbusd_epi32(sA0, w, _mm256_set1_epi32(*(const int32_t *)(a0 + c * 4)));
                sA1 = _mm256_dpbusd_epi32(sA1, w, _mm256_set1_epi32(*(const int32_t *)(a1 + c * 4)));
                sA2 = _mm256_dpbusd_epi32(sA2, w, _mm256_set1_epi32(*(const int32_t *)(a2 + c * 4)));
                sA3 = _mm256_dpbusd_epi32(sA3, w, _mm256_set1_epi32(*(const int32_t *)(a3 + c * 4)));
            }
            for (int c = 4; c < 8; c++) {
                const __m256i w = _mm256_loadu_si256((const __m256i *)(wv + c * 32));
                sB0 = _mm256_dpbusd_epi32(sB0, w, _mm256_set1_epi32(*(const int32_t *)(a0 + c * 4)));
                sB1 = _mm256_dpbusd_epi32(sB1, w, _mm256_set1_epi32(*(const int32_t *)(a1 + c * 4)));
                sB2 = _mm256_dpbusd_epi32(sB2, w, _mm256_set1_epi32(*(const int32_t *)(a2 + c * 4)));
                sB3 = _mm256_dpbusd_epi32(sB3, w, _mm256_set1_epi32(*(const int32_t *)(a3 + c * 4)));
            }
            const __m256 rowsc = _mm256_loadu_ps(sc);
            const __m256 rowmn = _mm256_loadu_ps(mn);
            const __m256 lo0 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p0[gb * 2 + 0]));
            const __m256 hi0 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p0[gb * 2 + 1]));
            const __m256 lo1 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p1[gb * 2 + 0]));
            const __m256 hi1 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p1[gb * 2 + 1]));
            const __m256 lo2 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p2[gb * 2 + 0]));
            const __m256 hi2 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p2[gb * 2 + 1]));
            const __m256 lo3 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p3[gb * 2 + 0]));
            const __m256 hi3 = _mm256_mul_ps(rowsc, _mm256_set1_ps(p3[gb * 2 + 1]));
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sA0), lo0, acc[0]);
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sB0), hi0, acc[0]);
            acc[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sA1), lo1, acc[1]);
            acc[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sB1), hi1, acc[1]);
            acc[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sA2), lo2, acc[2]);
            acc[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sB2), hi2, acc[2]);
            acc[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sA3), lo3, acc[3]);
            acc[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sB3), hi3, acc[3]);
            na[0] = _mm256_fmadd_ps(rowmn, _mm256_set1_ps(sx0[gb]), na[0]);
            na[1] = _mm256_fmadd_ps(rowmn, _mm256_set1_ps(sx1[gb]), na[1]);
            na[2] = _mm256_fmadd_ps(rowmn, _mm256_set1_ps(sx2[gb]), na[2]);
            na[3] = _mm256_fmadd_ps(rowmn, _mm256_set1_ps(sx3[gb]), na[3]);
        }
        float a[4][8], n[4][8];
        for (int k = 0; k < 4; k++) {
            _mm256_storeu_ps(a[k], acc[k]);
            _mm256_storeu_ps(n[k], na[k]);
        }
        for (int k = 0; k < nt; k++)
            for (int rr = 0; rr < 8; rr++)
                y[t0 + k][blk * 8 + rr] = a[k][rr] - n[k][rr];
    }
}

/* --- the prompt tile with the prompt tokens in the lanes -------------------
 *
 * llama.cpp gets its prompt rate from the same idea as this kernel: one scale
 * factor serves many output rows, because the lanes of a vector hold rows.
 * Here the lanes hold the eight prompt tokens and one pass is four output rows
 * deep. One weight vector gives four values to every token, so a dpbusd holds
 * four values of all eight tokens, and one multiply covers 128 products where
 * the 16-value tile needs eight. The weight read is the same nibble blocks, so
 * no wider copy of the weights is needed.
 *
 * A token's sum runs in the same order as the 16-value tile: one add per 16
 * values, groups ascending, every int part exact. Only the fold of the float
 * lanes at the end differs, so the last bits can move. It is gated on the
 * logits like every other lossy path.
 */
#define MH_I8_DP(C, V, XT, GID, ACC)                                            \
    (ACC) = _mm256_dpbusd_epi32((ACC),                                          \
        _mm256_permutevar8x32_epi32((V), _mm256_set1_epi32(C)),                  \
        _mm256_loadu_si256((const __m256i *)((XT) +                             \
                             ((size_t)(GID) * 8 + (C)) * 32)))

/* one 16-value half of a group for one row: four chunks, two int chains */
#define MH_I8_THALF(ACC, V, XT, GID, C0, KV)                                    \
    do {                                                                         \
        __m256i ua = _mm256_setzero_si256(), ub = _mm256_setzero_si256();        \
        MH_I8_DP((C0) + 0, V, XT, GID, ua);                                      \
        MH_I8_DP((C0) + 1, V, XT, GID, ua);                                      \
        MH_I8_DP((C0) + 2, V, XT, GID, ub);                                      \
        MH_I8_DP((C0) + 3, V, XT, GID, ub);                                      \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(ua, ub)),    \
                                (KV), (ACC));                                    \
    } while (0)

static MH_VNNI void i8_batch_rowsT(float *const *y, const void *W,
                                   const i8_batch_prep *p, int n_out)
{
    const int nb = p->n_in / MH_QK_K;
    const int ng = p->ng;
    const int ntile = p->ntile;
    const float *xs = p->xs;
    static __thread float sf[4][1024], mf[4][1024];
    if (ng > 1024) {
        for (int t = 0; t < p->n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int r0 = 0; r0 < n_out; r0 += 4) {
        const int nr = n_out - r0 < 4 ? n_out - r0 : 4;
        const mh_block_q4_k *R0 = w + (size_t)(r0 + 0) * (size_t)nb;
        const mh_block_q4_k *R1 = w + (size_t)(r0 + (1 < nr ? 1 : nr - 1)) * (size_t)nb;
        const mh_block_q4_k *R2 = w + (size_t)(r0 + (2 < nr ? 2 : nr - 1)) * (size_t)nb;
        const mh_block_q4_k *R3 = w + (size_t)(r0 + (3 < nr ? 3 : nr - 1)) * (size_t)nb;
        const mh_block_q4_k *RR[4] = { R0, R1, R2, R3 };
        for (int k = 0; k < 4; k++)
            for (int b = 0; b < nb; b++) {
                const float d = mh_f16_to_f32(RR[k][b].d);
                const float dm = mh_f16_to_f32(RR[k][b].dmin);
                uint8_t sc8[8], mn8[8];
                mh_q4_k_scales8(RR[k][b].scales, sc8, mn8);
                for (int g = 0; g < 8; g++) {
                    sf[k][b * 8 + g] = d * (float)sc8[g];
                    mf[k][b * 8 + g] = dm * (float)mn8[g];
                }
            }
        for (int tile = 0; tile < ntile; tile++) {
            const int8_t *xt = p->xt4 + (size_t)tile * (size_t)ng * 256;
            const float *dg = p->dxg + (size_t)tile * (size_t)ng * 16;
            __m256 A0 = _mm256_setzero_ps(), A1 = _mm256_setzero_ps();
            __m256 A2 = _mm256_setzero_ps(), A3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; b++) {
                /* 128 bytes of codes are eight 32-value groups: four loads */
                for (int h = 0; h < 4; h++) {
                    const __m256i w0 = _mm256_loadu_si256((const __m256i *)(R0[b].qs + h * 32));
                    const __m256i w1 = _mm256_loadu_si256((const __m256i *)(R1[b].qs + h * 32));
                    const __m256i w2 = _mm256_loadu_si256((const __m256i *)(R2[b].qs + h * 32));
                    const __m256i w3 = _mm256_loadu_si256((const __m256i *)(R3[b].qs + h * 32));
                    for (int gg = 0; gg < 2; gg++) {
                        const int g = h * 2 + gg;
                        const int gb = b * 8 + g;   /* group index in the whole row */
                        const __m256i v0 = gg ? _mm256_and_si256(_mm256_srli_epi16(w0, 4), m0f)
                                              : _mm256_and_si256(w0, m0f);
                        const __m256i v1 = gg ? _mm256_and_si256(_mm256_srli_epi16(w1, 4), m0f)
                                              : _mm256_and_si256(w1, m0f);
                        const __m256i v2 = gg ? _mm256_and_si256(_mm256_srli_epi16(w2, 4), m0f)
                                              : _mm256_and_si256(w2, m0f);
                        const __m256i v3 = gg ? _mm256_and_si256(_mm256_srli_epi16(w3, 4), m0f)
                                              : _mm256_and_si256(w3, m0f);
                        const __m256 dl = _mm256_loadu_ps(dg + (size_t)(gb * 2) * 8);
                        const __m256 dh = _mm256_loadu_ps(dg + (size_t)(gb * 2 + 1) * 8);
                        const __m256 k0l = _mm256_mul_ps(_mm256_set1_ps(sf[0][gb]), dl);
                        const __m256 k1l = _mm256_mul_ps(_mm256_set1_ps(sf[1][gb]), dl);
                        const __m256 k2l = _mm256_mul_ps(_mm256_set1_ps(sf[2][gb]), dl);
                        const __m256 k3l = _mm256_mul_ps(_mm256_set1_ps(sf[3][gb]), dl);
                        const __m256 k0h = _mm256_mul_ps(_mm256_set1_ps(sf[0][gb]), dh);
                        const __m256 k1h = _mm256_mul_ps(_mm256_set1_ps(sf[1][gb]), dh);
                        const __m256 k2h = _mm256_mul_ps(_mm256_set1_ps(sf[2][gb]), dh);
                        const __m256 k3h = _mm256_mul_ps(_mm256_set1_ps(sf[3][gb]), dh);
                        MH_I8_THALF(A0, v0, xt, gb, 0, k0l);
                        MH_I8_THALF(A0, v0, xt, gb, 4, k0h);
                        MH_I8_THALF(A1, v1, xt, gb, 0, k1l);
                        MH_I8_THALF(A1, v1, xt, gb, 4, k1h);
                        MH_I8_THALF(A2, v2, xt, gb, 0, k2l);
                        MH_I8_THALF(A2, v2, xt, gb, 4, k2h);
                        MH_I8_THALF(A3, v3, xt, gb, 0, k3l);
                        MH_I8_THALF(A3, v3, xt, gb, 4, k3h);
                    }
                }
            }
            float acc[4][8];
            _mm256_storeu_ps(acc[0], A0);
            _mm256_storeu_ps(acc[1], A1);
            _mm256_storeu_ps(acc[2], A2);
            _mm256_storeu_ps(acc[3], A3);
            for (int k = 0; k < nr; k++) {
                for (int t = 0; t < 8; t++) {
                    const float *sx = xs + (size_t)(tile * 8 + t) * ng;
                    __m256 nv = _mm256_setzero_ps();
                    for (int b = 0; b < nb; b++)
                        nv = _mm256_fmadd_ps(_mm256_loadu_ps(mf[k] + b * 8),
                                             _mm256_loadu_ps(sx + b * 8), nv);
                    y[tile * 8 + t][r0 + k] = acc[k][t] - hsum256_ps(nv);
                }
            }
        }
    }
}

/* The transposed tile is off by default: it is 1.5x faster in the kernel when
 * the activation stays in L2, but it reads eight bytes per value it quantized,
 * and on a wide plane that turns a 5 s matvec into a 15 s one (§9q). The
 * 16-value tile is the default. MH_I8_TILET=1 pins this one for a run. */
static int g_tileT = -1;
static int tileT_on(void)
{
    const char *env = getenv("MH_I8_TILET");
    if (env && *env) return *env == '1';
    return g_tileT < 0 ? 0 : g_tileT;
}

void mh_set_i8_tilet(int on) { g_tileT = on; }

MH_VNNI void mh_mv_q4_k_i8_batch_pre(float *const *y, const void *W, const void *prep,
                                     int n_tok, int n_out, int n_in)
{
    const i8_batch_prep *p = (const i8_batch_prep *)prep;
    if (!vnni_ok() || !p || p->n_in != n_in || n_tok > p->n_tok) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = p->n_in / MH_QK_K, ng = p->ng;
    static int pair_on = -1;
    if (pair_on < 0) {
        const char *env = getenv("MH_I8_PAIR");
        pair_on = (env && *env == '0') ? 0 : 1;
    }
    if (tileT_on() && p->ntile > 0) {
        i8_batch_rowsT(y, W, p, n_out);
        /* the last tile of a prompt rarely holds eight tokens: the rest go
         * through the 16-value loop, or they would keep an old value */
        const int done = p->ntile * 8;
        if (done < p->n_tok) i8_batch_rows_from(y, W, p, n_out, done);
        return;
    }
    if (!pair_on || ng > 1024 || p->n_tok > 512) { i8_batch_rows(y, W, p, n_out); return; }
    const mh_block_q4_k *w = (const mh_block_q4_k *)W;
    int r = 0;
    for (; r + 1 < n_out; r += 2)
        i8_rows2(y, w + (size_t)r * (size_t)nb, w + (size_t)(r + 1) * (size_t)nb, p, r, r + 1,
                 nb, ng);
    if (r < n_out) {
        float *yt[512];
        for (int t = 0; t < p->n_tok; t++) yt[t] = y[t] + r;
        i8_batch_rows(yt, w + (size_t)r * (size_t)nb, p, 1);
    }
}

MH_VNNI void mh_mv_q4_k_i8_batch(float *const *y, const void *W, const float *const *x,
                                 int n_tok, int n_out, int n_in)
{
    void *p = mh_i8_batch_prep(x, n_tok, n_in);
    if (!p) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    mh_mv_q4_k_i8_batch_pre(y, W, p, n_tok, n_out, n_in);
}

/* --- prepared activations ---------------------------------------------------
 *
 * The pool splits one matvec by rows, so every worker used to quantize the same
 * x again: eight threads did eight times the quantization work for one result.
 * This prepares it once for the whole matvec and hands the pool a read-only
 * buffer: n_in int8 values, one scale per 32, and the exact float sum per 32
 * for the min term. The arithmetic is unchanged, so the two paths agree. */
typedef struct {
    int     n_in;
    int8_t *xq;
    int8_t *xq2;   /* second level, or NULL */
    float  *dx;
    float  *dx2;
    float  *xs;
} i8_act_prep;

/* One buffer per thread, grown once, like the per-call scratch above: the
 * prepared copy is written by the thread that starts the matvec and only read
 * by the workers, and a malloc/free pair per matvec would cost more than the
 * quantization it saves. */
static __thread i8_act_prep t_prep;
static __thread size_t t_prep_cap;

void *mh_i8_prep(const float *x, int n_in)
{
    if (!vnni_ok()) return NULL;
    if (!x || n_in <= 0 || n_in % 32 != 0) return NULL;
    if (t_prep_cap < (size_t)n_in) {
        int8_t *q = realloc(t_prep.xq, (size_t)n_in);
        int8_t *q2 = realloc(t_prep.xq2, (size_t)n_in);
        float *d = realloc(t_prep.dx, sizeof(float) * (size_t)(n_in / 16 + 2));
        float *d2 = realloc(t_prep.dx2, sizeof(float) * (size_t)(n_in / 16 + 2));
        float *s = realloc(t_prep.xs, sizeof(float) * (size_t)n_in);
        if (!q || !q2 || !d || !d2 || !s) {
            free(q); free(q2); free(d); free(d2); free(s);
            t_prep.xq = NULL; t_prep.xq2 = NULL; t_prep.dx = NULL; t_prep.dx2 = NULL;
            t_prep.xs = NULL; t_prep_cap = 0;
            return NULL;
        }
        t_prep.xq = q; t_prep.xq2 = q2; t_prep.dx = d; t_prep.dx2 = d2;
        t_prep.xs = s; t_prep_cap = (size_t)n_in;
    }
    t_prep.n_in = n_in;
    quant_mode(t_prep.xq, t_prep.dx, t_prep.xq2, t_prep.dx2, x, n_in);
    mh_fused_xs(t_prep.xs, x, n_in, 32);
    return &t_prep;
}

void mh_i8_prep_free(void *prep) { (void)prep; }

void mh_mv_q4_k_i8_pre(float *y, const void *W, const void *prep, int n_out, int n_in)
{
    if (!vnni_ok()) {   /* wrong dispatch: zeros, never a trap */
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    mh_i8_calls++;
    const i8_act_prep *p = (const i8_act_prep *)prep;
    if (!p || p->n_in != n_in || !mh_fused_ok(n_in, MH_QK_K)) {
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;
        return;
    }
    i8_rows(y, W, p->xq, p->dx, i8_mode() == 2 ? p->xq2 : NULL,
            i8_mode() == 2 ? p->dx2 : NULL, p->xs, n_out, n_in);
}

/* --- Q4_0: int8 activations on the prompt ----------------------------------
 *
 * A Q4_0 value is d*(q-8) with q in 0..15. The 16 code bytes of one 32-value
 * block hold the low nibbles of values 0..15 and the high nibbles of values
 * 16..31, so two masks and one 256-bit build give the 32 codes in x order.
 * The dot is
 *
 *   d * (sum(q*x) - 8*sum(x))
 *
 * and only the q*x product is quantized: the min term keeps the exact float
 * sum of x per block. One vpdpbusd sums four codes per lane, so the scale of
 * a lane is d times the activation step of its four values.
 *
 * gemma's file is Q4_0, so before this the whole model ran the float kernel.
 * The tile keeps one int8 level with a step per 4 values, the width of a
 * vpdpbusd lane, and reads one 16-byte weight block once for eight tokens.
 *
 * One plain level read 2.59e-02 on the worst prompt (top-1 moved), over the
 * 2e-2 text gate. The fix costs nothing in the row loop: the prep adds the
 * rounding residue of each 32-value block to the exact sum that the -8 centre
 * already uses. With S = sum(x - step*q) over the block, the final value
 * becomes true - sum((q-8)*res) instead of true - sum(q*res), so the large
 * constant part of q cancels. On the gate that reads at most 1.0e-02, and the
 * row loop still does one dot per block.
 */
typedef struct {
    int     n_tok, n_in, nb, stride;
    int8_t *xq;    /* one step per 4 values */
    float  *sc;    /* eight steps per 32-value block, token major */
    float  *xs;    /* exact sum per block, minus the rounding residue */
} q0_prep;

static __thread q0_prep t_q0;
static __thread size_t t_q0_cap_xq, t_q0_cap_sc, t_q0_cap_xs;

void *mh_i8_q4_0_prep(const float *const *x, int n_tok, int n_in)
{
    if (!vnni_ok() || !x || n_tok <= 0 || n_in <= 0 || n_in % MH_QK != 0) return NULL;
    const int nb = n_in / MH_QK;
    /* the same 64-byte pad as the Q4_K prep: eight token rows of one group
     * would otherwise land in one cache set */
    const int stride = (n_in + 64 + 63) & ~63;
    const size_t nxq = (size_t)n_tok * (size_t)stride;
    const size_t nsc = (size_t)n_tok * (size_t)nb * 8;
    const size_t nxs = (size_t)n_tok * (size_t)nb;
    if (t_q0_cap_xq < nxq) {
        int8_t *q = realloc(t_q0.xq, nxq);
        if (!q) return NULL;
        t_q0.xq = q; t_q0_cap_xq = nxq;
    }
    if (t_q0_cap_sc < nsc) {
        float *d = realloc(t_q0.sc, sizeof(float) * nsc);
        if (!d) return NULL;
        t_q0.sc = d; t_q0_cap_sc = nsc;
    }
    if (t_q0_cap_xs < nxs) {
        float *s = realloc(t_q0.xs, sizeof(float) * nxs);
        if (!s) return NULL;
        t_q0.xs = s; t_q0_cap_xs = nxs;
    }
    t_q0.n_tok = n_tok; t_q0.n_in = n_in; t_q0.nb = nb; t_q0.stride = stride;
    for (int t = 0; t < n_tok; t++) {
        int8_t *q = t_q0.xq + (size_t)t * stride;
        const float *xt = x[t];
        float *st = t_q0.sc + (size_t)t * nb * 8;
        float *sm = t_q0.xs + (size_t)t * nb;
        mh_fused_xs(sm, xt, n_in, 32);
        for (int b = 0; b < nb; b++) {
            float res = 0.0f;
            for (int j = 0; j < 8; j++) {
                const int s = b * 8 + j;
                int8_t *qs = q + (size_t)s * 4;
                quant4(qs, st + s, xt + (size_t)s * 4);
                const float step = st[s];
                for (int i = 0; i < 4; i++)
                    res += xt[(size_t)s * 4 + i] - step * (float)qs[i];
            }
            sm[b] -= res;   /* the -8 term then adds 8*res back */
        }
    }
    return &t_q0;
}

/* one 32-value block, one token: the codes are built once per block and the
 * nine values of a block (16 code bytes and d) serve eight tokens. */
#define MH_Q0_TILE_STEP(ACC, K)                                                 \
    do {                                                                        \
        const __m256 kv = _mm256_mul_ps(_mm256_set1_ps(d),                      \
                                        _mm256_loadu_ps(sc[K] + so));          \
        const __m256i t = _mm256_dpbusd_epi32(zero, c,                          \
            _mm256_loadu_si256((const __m256i *)(xa[K] + off)));                \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), kv, (ACC));              \
    } while (0)

MH_VNNI void mh_mv_q4_0_i8_batch_pre(float *const *y, const void *W, const void *prep,
                                     int n_tok, int n_out, int n_in)
{
    const q0_prep *p = (const q0_prep *)prep;
    if (!vnni_ok() || !p || p->n_in != n_in || n_tok > p->n_tok) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const int nb = p->nb;
    /* d of one block per row, for the min term. 1024 covers a 32768-wide
     * plane; a wider one keeps the float path. */
    static __thread float dv[1024];
    if (nb > (int)(sizeof dv / sizeof dv[0])) {
        for (int t = 0; t < n_tok; t++)
            for (int r = 0; r < n_out; r++) y[t][r] = 0.0f;
        return;
    }
    const mh_block_q4_0 *w = (const mh_block_q4_0 *)W;
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256 zv = _mm256_setzero_ps();
    mh_i8_calls++;

    for (int r = 0; r < n_out; r++) {
        const mh_block_q4_0 *row = w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) dv[b] = mh_f16_to_f32(row[b].d);
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nt = n_tok - t0 < 8 ? n_tok - t0 : 8;
            /* a full eight-token tile always runs; the tail repeats the last
             * token and its values are not stored */
            const int8_t *xa[8];
            const float *sc[8];
            const float *sx[8];
            for (int k = 0; k < 8; k++) {
                const int t = t0 + (k < nt ? k : nt - 1);
                xa[k] = p->xq + (size_t)t * p->stride;
                sc[k] = p->sc + (size_t)t * nb * 8;
                sx[k] = p->xs + (size_t)t * nb;
            }
            __m256 a0 = zv, a1 = zv, a2 = zv, a3 = zv;
            __m256 a4 = zv, a5 = zv, a6 = zv, a7 = zv;
            for (int b = 0; b < nb; b++) {
                const __m128i q = _mm_loadu_si128((const __m128i *)row[b].qs);
                const __m128i lo = _mm_and_si128(q, m0f128);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f128);
                const __m256i c = _mm256_set_m128i(hi, lo);
                const float d = dv[b];
                const size_t off = (size_t)b * MH_QK;
                const size_t so = (size_t)b * 8;
                MH_Q0_TILE_STEP(a0, 0);
                MH_Q0_TILE_STEP(a1, 1);
                MH_Q0_TILE_STEP(a2, 2);
                MH_Q0_TILE_STEP(a3, 3);
                MH_Q0_TILE_STEP(a4, 4);
                MH_Q0_TILE_STEP(a5, 5);
                MH_Q0_TILE_STEP(a6, 6);
                MH_Q0_TILE_STEP(a7, 7);
            }
            const __m256 acc[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
            for (int k = 0; k < nt; k++) {
                const float *sxk = sx[k];
                __m256 bv = zv;
                int b = 0;
                for (; b + 8 <= nb; b += 8)
                    bv = _mm256_fmadd_ps(_mm256_loadu_ps(dv + b),
                                         _mm256_loadu_ps(sxk + b), bv);
                float bias = hsum256_ps(bv);
                for (; b < nb; b++) bias += dv[b] * sxk[b];
                /* d*(q*x) - d*8*sum(x) */
                y[t0 + k][r] = hsum256_ps(acc[k]) - 8.0f * bias;
            }
        }
    }
}
#undef MH_Q0_TILE_STEP

