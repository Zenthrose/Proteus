/* cpu.h - independent feature detection. One flag per feature, no implication. */
#ifndef MH_CPU_H
#define MH_CPU_H

#include <stdio.h>

typedef struct {
    char vendor[16];
    char brand[64];
    int  n_cores;

    /* x86-64 */
    int sse2, sse3, ssse3, sse4_1, sse4_2;
    int avx, avx2, fma, avx_vnni;
    int avx512f, avx512bw, avx512dq, avx512_cd, avx512_vl;
    int avx512_vnni, avx512_bf16, avx512_fp16;
    int amx_tile, amx_bf16, amx_int8;

    /* OS support for the register state, checked separately from the CPU bits */
    int os_avx, os_avx512, os_amx;

    /* arm64 / riscv */
    int neon, dotprod, i8mm, sve, sve2;
    int rvv;
} mh_cpuinfo;

extern mh_cpuinfo g_cpu;

void mh_cpu_detect(void);
void mh_cpu_print(FILE *f);
const char *mh_cpu_arch(void);

#endif
