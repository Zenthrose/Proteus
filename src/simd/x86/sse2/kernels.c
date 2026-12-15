/* SSE2 backend. Compiles with -msse2 only. */
#include <emmintrin.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"
#include "simd/x86/fused_sse.h"

static float x_dot(const float *a, const float *b, int n)
{
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8)));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4)
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    __m128 acc = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(2, 3, 0, 1)));
    float s = _mm_cvtss_f32(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void x_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    __m128 acc = _mm_setzero_ps();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(v, v));
    }
    acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(2, 3, 0, 1)));
    float sum = _mm_cvtss_f32(acc);
    for (; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / __builtin_sqrtf(sum / (float)n + eps);
    i = 0;
    __m128 vs = _mm_set1_ps(scale);
    for (; i + 4 <= n; i += 4) {
        __m128 v = _mm_mul_ps(_mm_loadu_ps(x + i), vs);
        _mm_storeu_ps(out + i, _mm_mul_ps(v, _mm_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * scale * w[i];
}

MH_DEFINE_MATVEC_F32(x, x_dot)

const mh_backend mh_be_sse2 = {
    .name = "sse2",
    .req = "sse2",
    .rmsnorm = x_rmsnorm,
    .softmax = mh_softmax_plain,
    .silu_mul = mh_silu_mul_plain,
    .rope = mh_rope_plain,
    .vec_scale_add = mh_vec_scale_add_plain,
    .dot_f32 = x_dot,
    .matvec_f32 = x_mv_f32,
    .matvec_f16 = mh_sse_mv_f16,
    .matvec_bf16 = mh_sse_mv_bf16,
    .matvec_q4_0 = mh_sse_mv_q4_0,
    .matvec_q5_0 = mh_sse_mv_q5_0,
    .matvec_q8_0 = mh_sse_mv_q8_0,
    .matvec_q2_k = mh_mv_q2_k_fused,
    .matvec_q3_k = mh_mv_q3_k_fused,
    .matvec_q4_k = mh_sse_mv_q4_k,
    .matvec_q5_k = mh_mv_q5_k_fused,
    .matvec_q6_k = mh_sse_mv_q6_k,
    .matvec_f16_2 = mh_sse_mv_f16_2,
    .matvec_bf16_2 = mh_sse_mv_bf16_2,
    .matvec_q4_0_2 = mh_sse_mv_q4_0_2,
    .matvec_q5_0_2 = mh_sse_mv_q5_0_2,
    .matvec_q8_0_2 = mh_sse_mv_q8_0_2,
    .matvec_q4_k_2 = mh_sse_mv_q4_k_2,
    .matvec_q6_k_2 = mh_sse_mv_q6_k_2,
    .matvec_q2_k_2 = mh_mv_q2_k_2,
    .matvec_q3_k_2 = mh_mv_q3_k_2,
    .matvec_q5_k_2 = mh_mv_q5_k_2,
    .dequant = mh_dec_any,
};
