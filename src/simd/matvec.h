/* Shared macros: typed matvec built on a backend's own dot. Inlined per backend. */
#ifndef MH_SIMD_MATVEC_H
#define MH_SIMD_MATVEC_H

#include "simd/common.h"

#define MH_DEFINE_MATVEC_TYPED(P, DOT)                                                \
static void P##_typed(float *y, const void *W, const float *x, int n_out, int n_in,   \
                      int type)                                                       \
{                                                                                     \
    const mh_type_info *ti = mh_type(type);                                           \
    const size_t rb = mh_type_row_bytes(type, n_in);                                  \
    if (!ti || rb == 0) {                                                             \
        for (int i = 0; i < n_out; i++) y[i] = 0.0f;                                  \
        return;                                                                       \
    }                                                                                 \
    const int be = ti->block_elems;                                                   \
    const size_t bb = ti->block_bytes;                                                \
    float tmp[256];                                                                   \
    int nb = n_in / be;                                                               \
    for (int r = 0; r < n_out; r++) {                                                 \
        const unsigned char *row = (const unsigned char *)W + (size_t)r * rb;         \
        double acc = 0.0;                                                             \
        for (int b = 0; b < nb; b++) {                                                \
            mh_dec_any(tmp, row + (size_t)b * bb, be, type);                          \
            acc += (double)DOT(tmp, x + (size_t)b * be, be);                          \
        }                                                                             \
        y[r] = (float)acc;                                                            \
    }                                                                                 \
}

/* Quantized formats use the fused kernels: no decode buffer, no call per block. */
#define MH_DEFINE_MV_WRAPPERS(P)                                                      \
static void P##_mv_f16 (float*y,const void*W,const float*x,int no,int ni){P##_typed(y,W,x,no,ni,MH_T_F16);}  \
static void P##_mv_bf16(float*y,const void*W,const float*x,int no,int ni){P##_typed(y,W,x,no,ni,MH_T_BF16);}

#define MH_DEFINE_MATVEC_F32(P, DOT)                                                  \
static void P##_mv_f32(float *y, const float *W, const float *x, int n_out, int n_in) \
{                                                                                     \
    for (int r = 0; r < n_out; r++)                                                   \
        y[r] = DOT(W + (size_t)r * n_in, x, n_in);                                    \
}

#endif
