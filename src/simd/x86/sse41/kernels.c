/* SSE4.1 backend. Compiles with -msse4.1 only. */
#include <smmintrin.h>

#include "core/core.h"
#include "math/math.h"
#include "simd/common.h"
#include "simd/matvec.h"
#include "simd/x86/fused_sse.h"
#include "simd/x86/fused_i8_sse.h"

static float x_dot(const float *a, const float *b, int n)
{
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps();
    int i = 0;
    for (; i + 12 <= n; i += 12) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8)));
    }
    for (; i + 4 <= n; i += 4)
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    __m128 acc = _mm_add_ps(_mm_add_ps(acc0, acc1), acc2);
    acc = _mm_hadd_ps(acc, acc);
    acc = _mm_hadd_ps(acc, acc);
    float s = _mm_cvtss_f32(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

MH_DEFINE_MATVEC_F32(x, x_dot)

const mh_backend mh_be_sse41 = {
    .name = "sse41",
    .req = "sse4.1",
    .rmsnorm = mh_rmsnorm_plain,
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
    /* int8 activations: pmaddubsw pairs a code with an activation, so one
     * instruction pair covers 16 weights instead of two converts and two
     * multiplies. Reached through g_int8_act. */
    .matvec_q4_k_i8 = mh_i8s_mv,
    .i8_prep = mh_i8s_prep_make,
    .i8_prep_free = mh_i8s_prep_drop,
    .matvec_q4_k_i8_pre = mh_i8s_mv_pre,
    .matvec_q4_k_i8_batch = mh_i8s_mv_batch,
    .i8_ok = mh_i8s_levels,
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
