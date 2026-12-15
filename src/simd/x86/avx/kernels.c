/* AVX backend (no FMA, no AVX2). Compiles with -mavx only. */
#include <immintrin.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"
#include "simd/x86/fused_avx.h"
#include "simd/x86/fused_i8_sse.h"

static float x_dot(const float *a, const float *b, int n)
{
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
    }
    for (; i + 8 <= n; i += 8)
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(2, 3, 0, 1)));
    float s = _mm_cvtss_f32(s4);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void x_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(2, 3, 0, 1)));
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / __builtin_sqrtf(sum / (float)n + eps);
    __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vs);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * scale * w[i];
}

MH_DEFINE_MATVEC_F32(x, x_dot)

const mh_backend mh_be_avx = {
    .name = "avx",
    .req = "avx",
    .rmsnorm = x_rmsnorm,
    .softmax = mh_softmax_plain,
    .silu_mul = mh_silu_mul_plain,
    .rope = mh_rope_plain,
    .vec_scale_add = mh_vec_scale_add_plain,
    .dot_f32 = x_dot,
    .matvec_f32 = x_mv_f32,
    .matvec_f16 = mh_avx_mv_f16,
    .matvec_bf16 = mh_avx_mv_bf16,
    .matvec_q4_0 = mh_avx_mv_q4_0,
    .matvec_q5_0 = mh_avx_mv_q5_0,
    .matvec_q8_0 = mh_avx_mv_q8_0,
    .matvec_q2_k = mh_mv_q2_k_fused,
    .matvec_q3_k = mh_mv_q3_k_fused,
    .matvec_q4_k = mh_avx_mv_q4_k,
    .matvec_q5_k = mh_mv_q5_k_fused,
    /* int8 activations: AVX has no 256-bit integer path, so this is the same
     * 128-bit pmaddubsw kernel the sse4.1 backend uses. Reached through
     * g_int8_act. */
    .matvec_q4_k_i8 = mh_i8s_mv,
    .i8_prep = mh_i8s_prep_make,
    .i8_prep_free = mh_i8s_prep_drop,
    .matvec_q4_k_i8_pre = mh_i8s_mv_pre,
    .matvec_q4_k_i8_batch = mh_i8s_mv_batch,
    .i8_ok = mh_i8s_levels,
    .matvec_q6_k = mh_avx_mv_q6_k,
    .matvec_f16_2 = mh_avx_mv_f16_2,
    .matvec_bf16_2 = mh_avx_mv_bf16_2,
    .matvec_q4_0_2 = mh_avx_mv_q4_0_2,
    .matvec_q5_0_2 = mh_avx_mv_q5_0_2,
    .matvec_q8_0_2 = mh_avx_mv_q8_0_2,
    .matvec_q4_k_2 = mh_avx_mv_q4_k_2,
    .matvec_q6_k_2 = mh_avx_mv_q6_k_2,
    .matvec_q2_k_2 = mh_mv_q2_k_2,
    .matvec_q3_k_2 = mh_mv_q3_k_2,
    .matvec_q5_k_2 = mh_mv_q5_k_2,
    .dequant = mh_dec_any,
};
