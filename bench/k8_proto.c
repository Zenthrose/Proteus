/* k8_proto.c - standalone prototype, not part of the build.
 *
 * Eight output rows in the lanes, four prompt tokens per pass, so the prompt is
 * read once per eight output rows instead of once per two. The codes are
 * repacked once into a byte per value with the eight rows interleaved.
 *
 * Build and run by hand:
 *   cc -O2 -std=c11 -D_GNU_SOURCE -mavx2 -mfma -mf16c -mavxvnni -Isrc \
 *      -o /tmp/k8 bench/k8_proto.c -lm
 *   taskset -c 0 /tmp/k8 2048 5632 59 10      # ffn down shape, 59 tokens
 *   taskset -c 0 /tmp/k8 5632 2048 59 10      # ffn gate or up shape
 *
 * Measured on one fast core, 10 or more runs: 123.8 GFLOP/s at 8 tokens and
 * 140.8 at 59 for the 2048 x 5632 shape, against 103.9 and 119.3 for the
 * 16-value tile in kernels.c; 153.9 against 118.7 for 5632 x 2048; and 58.8
 * against 31.8 on a small core. BENCHMARK.md §9r has the table.
 */
/* prototype: eight output rows in the lanes, four prompt tokens per pass,
 * the prompt read once per eight rows. Repacked codes and per-row scales. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include "math/math.h"
#include "simd/common.h"

static uint32_t rs = 7;
static uint32_t nx(void) { rs = rs * 1103515245u + 12345u; return rs; }

/* 16-value int8 quantization, one scale per 16 values */
static void q16(int8_t *q, float *sc, const float *x, int n)
{
    for (int s = 0; s < n / 16; s++) {
        const float *p = x + s * 16;
        float a = 0.0f;
        for (int i = 0; i < 16; i++) { float v = fabsf(p[i]); if (v > a) a = v; }
        if (!(a > 0.0f)) { sc[s] = 0.0f; memset(q + s * 16, 0, 16); continue; }
        sc[s] = a / 127.0f;
        const float inv = 127.0f / a;
        for (int i = 0; i < 16; i++) q[s * 16 + i] = (int8_t)lrintf(p[i] * inv);
    }
}

typedef struct { uint8_t *codes; float *scl; float *mins; int ng; } rep8;

static rep8 repack(const mh_block_q4_k *w, int n_out, int nb, int ng)
{
    rep8 r;
    r.ng = ng;
    const int nblk = n_out / 8;
    r.codes = malloc((size_t)nblk * ng * 256);
    r.scl = malloc(sizeof(float) * (size_t)nblk * ng * 8);
    r.mins = malloc(sizeof(float) * (size_t)nblk * ng * 8);
    for (int blk = 0; blk < nblk; blk++)
        for (int gb = 0; gb < ng; gb++) {
            const int b = gb / 8, g = gb % 8;
            uint8_t *dst = r.codes + ((size_t)blk * ng + gb) * 256;
            for (int rr = 0; rr < 8; rr++) {
                const mh_block_q4_k *row = w + (size_t)(blk * 8 + rr) * (size_t)nb;
                const uint8_t *qs = row[b].qs + (size_t)(g >> 1) * 32;
                for (int c = 0; c < 8; c++)
                    for (int j = 0; j < 4; j++) {
                        const int idx = c * 4 + j;
                        const uint8_t byte = qs[idx];
                        dst[c * 32 + rr * 4 + j] = (g & 1) ? (uint8_t)(byte >> 4)
                                                           : (uint8_t)(byte & 0x0F);
                    }
                const float d = mh_f16_to_f32(row[b].d);
                const float dm = mh_f16_to_f32(row[b].dmin);
                uint8_t sc8[8], mn8[8];
                mh_q4_k_scales8(row[b].scales, sc8, mn8);
                r.scl[((size_t)blk * ng + gb) * 8 + rr] = d * (float)sc8[g];
                r.mins[((size_t)blk * ng + gb) * 8 + rr] = dm * (float)mn8[g];
            }
        }
    return r;
}

/* eight rows in the lanes, four tokens per pass */
static void mv8(float *const *y, const rep8 *r, int n_out, int n_tok, int n_in,
                const int8_t *xq, int stride, const float *s16, const float *xs32)
{
    const int ng = r->ng;
    for (int blk = 0; blk < n_out / 8; blk++) {
        for (int t0 = 0; t0 < n_tok; t0 += 4) {
            const int nt = n_tok - t0 < 4 ? n_tok - t0 : 4;
            __m256 acc[4], na[4];
            for (int k = 0; k < 4; k++) acc[k] = na[k] = _mm256_setzero_ps();
            for (int gb = 0; gb < ng; gb++) {
                const uint8_t *wv = r->codes + ((size_t)blk * ng + gb) * 256;
                const float *sc = r->scl + ((size_t)blk * ng + gb) * 8;
                const float *mn = r->mins + ((size_t)blk * ng + gb) * 8;
                __m256i sA[4], sB[4];
                for (int k = 0; k < 4; k++) sA[k] = sB[k] = _mm256_setzero_si256();
                const int8_t *x0 = xq + (size_t)(t0 + 0) * stride + (size_t)gb * 32;
                const int8_t *x1 = xq + (size_t)(t0 + (1 < nt ? 1 : nt - 1)) * stride + (size_t)gb * 32;
                const int8_t *x2 = xq + (size_t)(t0 + (2 < nt ? 2 : nt - 1)) * stride + (size_t)gb * 32;
                const int8_t *x3 = xq + (size_t)(t0 + (3 < nt ? 3 : nt - 1)) * stride + (size_t)gb * 32;
                for (int c = 0; c < 4; c++) {
                    const __m256i w = _mm256_loadu_si256((const __m256i *)(wv + c * 32));
                    sA[0] = _mm256_dpbusd_epi32(sA[0], w, _mm256_set1_epi32(*(const int32_t *)(x0 + c * 4)));
                    sA[1] = _mm256_dpbusd_epi32(sA[1], w, _mm256_set1_epi32(*(const int32_t *)(x1 + c * 4)));
                    sA[2] = _mm256_dpbusd_epi32(sA[2], w, _mm256_set1_epi32(*(const int32_t *)(x2 + c * 4)));
                    sA[3] = _mm256_dpbusd_epi32(sA[3], w, _mm256_set1_epi32(*(const int32_t *)(x3 + c * 4)));
                }
                for (int c = 4; c < 8; c++) {
                    const __m256i w = _mm256_loadu_si256((const __m256i *)(wv + c * 32));
                    sB[0] = _mm256_dpbusd_epi32(sB[0], w, _mm256_set1_epi32(*(const int32_t *)(x0 + c * 4)));
                    sB[1] = _mm256_dpbusd_epi32(sB[1], w, _mm256_set1_epi32(*(const int32_t *)(x1 + c * 4)));
                    sB[2] = _mm256_dpbusd_epi32(sB[2], w, _mm256_set1_epi32(*(const int32_t *)(x2 + c * 4)));
                    sB[3] = _mm256_dpbusd_epi32(sB[3], w, _mm256_set1_epi32(*(const int32_t *)(x3 + c * 4)));
                }
                for (int k = 0; k < 4; k++) {
                    const int t = t0 + (k < nt ? k : nt - 1);
                    const float *p = s16 + (size_t)t * ng * 2 + gb * 2;
                    const __m256 lo = _mm256_mul_ps(_mm256_loadu_ps(sc), _mm256_set1_ps(p[0]));
                    const __m256 hi = _mm256_mul_ps(_mm256_loadu_ps(sc), _mm256_set1_ps(p[1]));
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sA[k]), lo, acc[k]);
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sB[k]), hi, acc[k]);
                    na[k] = _mm256_fmadd_ps(_mm256_loadu_ps(mn),
                                            _mm256_set1_ps(xs32[(size_t)t * ng + gb]), na[k]);
                }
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
}

int main(int argc, char **argv)
{
    const int n_out = atoi(argv[1]), n_in = atoi(argv[2]);
    const int n_tok = atoi(argv[3]), rep = argc > 4 ? atoi(argv[4]) : 10;
    const int nb = n_in / MH_QK_K, ng = nb * 8;
    const int stride = (n_in + 64 + 63) & ~63;
    mh_block_q4_k *W = malloc((size_t)n_out * nb * sizeof(mh_block_q4_k));
    for (size_t i = 0; i < (size_t)n_out * nb; i++) {
        W[i].d = _cvtss_sh(0.02f, 0);
        W[i].dmin = _cvtss_sh(0.01f, 0);
        for (int k = 0; k < 12; k++) W[i].scales[k] = (uint8_t)nx();
        for (int k = 0; k < 128; k++) W[i].qs[k] = (uint8_t)nx();
    }
    float *x = malloc(sizeof(float) * (size_t)n_tok * n_in);
    for (size_t i = 0; i < (size_t)n_tok * n_in; i++)
        x[i] = (float)((int)(nx() % 2001) - 1000) / 1000.0f;
    int8_t *xq = malloc((size_t)n_tok * stride);
    float *s16 = malloc(sizeof(float) * (size_t)n_tok * ng * 2);
    float *xs32 = malloc(sizeof(float) * (size_t)n_tok * ng);
    for (int t = 0; t < n_tok; t++) {
        q16(xq + (size_t)t * stride, s16 + (size_t)t * ng * 2, x + (size_t)t * n_in, n_in);
        for (int g = 0; g < ng; g++) {
            float s = 0.0f;
            for (int i = 0; i < 32; i++) s += x[(size_t)t * n_in + g * 32 + i];
            xs32[(size_t)t * ng + g] = s;
        }
    }
    float *y = malloc(sizeof(float) * (size_t)n_tok * n_out);
    float *yp[512];
    for (int t = 0; t < n_tok; t++) yp[t] = y + (size_t)t * n_out;
    rep8 r = repack(W, n_out, nb, ng);
    mv8(yp, &r, n_out, n_tok, n_in, xq, stride, s16, xs32);
    /* scalar check against the same quantized values: row 0, token 0 */
    {
        double ref = 0.0;
        for (int gb = 0; gb < ng; gb++) {
            const int b = gb / 8, g = gb % 8;
            for (int rr = 0; rr < 1; rr++) {
                const mh_block_q4_k *row = W + (size_t)rr * (size_t)nb;
                const uint8_t *qs = row[b].qs + (size_t)(g >> 1) * 32;
                double sd = 0.0, sx = 0.0;
                for (int v = 0; v < 32; v++) {
                    const uint8_t byte = qs[v & 31];
                    const int code = (g & 1) ? (byte >> 4) : (byte & 0x0F);
                    const int idx = gb * 32 + v;
                    sd += (double)code * (double)xq[idx];
                    sx += (double)x[idx];
                }
                uint8_t sc8[8], mn8[8];
                mh_q4_k_scales8(row[b].scales, sc8, mn8);
                const double sA = (double)mh_f16_to_f32(row[b].d) * sc8[g];
                const double sB = (double)mh_f16_to_f32(row[b].dmin) * mn8[g];
                ref += sd * sA - sx * sB;
            }
        }
        printf("check y[0][0]=%.6f ref=%.6f rel=%.2e\n", y[0], ref,
               fabs((double)y[0] - ref) / (fabs(ref) + 1e-9));
    }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < rep; i++) mv8(yp, &r, n_out, n_tok, n_in, xq, stride, s16, xs32);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double sec = (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec);
    double fl = 2.0 * (double)n_out * (double)n_in * (double)n_tok * (double)rep;
    printf("eight rows, four tokens: out %5d in %5d tok %2d: %8.3f ms %6.1f GFLOP/s\n",
           n_out, n_in, n_tok, 1000.0 * sec / rep, fl / sec / 1e9);
    return 0;
}
