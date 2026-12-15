#include "core/cpu.h"

#include <string.h>
#include <unistd.h>

mh_cpuinfo g_cpu;

static void set_arch_defaults(void)
{
    memset(&g_cpu, 0, sizeof g_cpu);
    g_cpu.n_cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
}

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>

static void cpuid_raw(unsigned leaf, unsigned sub, unsigned out[4])
{
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
}

static unsigned long long xgetbv0(void)
{
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
}

void mh_cpu_detect(void)
{
    set_arch_defaults();
    unsigned r[4] = { 0, 0, 0, 0 };

    cpuid_raw(0, 0, r);
    unsigned max_leaf = r[0];
    memcpy(g_cpu.vendor + 0, &r[1], 4);
    memcpy(g_cpu.vendor + 4, &r[3], 4);
    memcpy(g_cpu.vendor + 8, &r[2], 4);
    g_cpu.vendor[12] = 0;

    /* the brand lives in the extended leaves, so ask leaf 0x80000000 for the
     * widest extended leaf; the basic maximum says nothing about them */
    unsigned emax = 0;
    cpuid_raw(0x80000000u, 0, r);
    emax = r[0];
    if (emax >= 0x80000004) {
        unsigned b[4];
        for (unsigned i = 0; i < 3; i++) {
            cpuid_raw(0x80000002u + i, 0, b);
            memcpy(g_cpu.brand + i * 16, b, 16);
        }
        g_cpu.brand[48] = 0;
        char *p = g_cpu.brand;
        while (*p == ' ') p++;
        if (p != g_cpu.brand) memmove(g_cpu.brand, p, strlen(p) + 1);
    }

    if (max_leaf >= 1) {
        cpuid_raw(1, 0, r);
        g_cpu.sse3   = (r[2] >> 0) & 1;
        g_cpu.ssse3  = (r[2] >> 9) & 1;
        g_cpu.sse4_1 = (r[2] >> 19) & 1;
        g_cpu.sse4_2 = (r[2] >> 20) & 1;
        g_cpu.fma    = (r[2] >> 12) & 1;
        g_cpu.avx    = (r[2] >> 28) & 1;
        /* OSXSAVE tells us XGETBV is legal */
        int osxsave = (r[2] >> 27) & 1;
        if (osxsave) {
            unsigned long long xcr0 = xgetbv0();
            g_cpu.os_avx    = ((xcr0 & 0x6) == 0x6);
            g_cpu.os_avx512 = ((xcr0 & 0xE6) == 0xE6);
            g_cpu.os_amx    = g_cpu.os_avx512 && ((xcr0 & 0x18000) == 0x18000);
        }
        /* AVX is only usable when the OS saves the YMM state */
        if (!g_cpu.os_avx) g_cpu.avx = 0;
        g_cpu.sse2 = 1; /* architectural on x86-64 */
    }

    if (max_leaf >= 7) {
        cpuid_raw(7, 0, r);
        unsigned ebx = r[1], ecx = r[2], edx = r[3];
        g_cpu.avx2   = (ebx >> 5) & 1;
        g_cpu.avx512f  = (ebx >> 16) & 1;
        g_cpu.avx512dq = (ebx >> 17) & 1;
        g_cpu.avx512_cd = (ebx >> 28) & 1;
        g_cpu.avx512bw = (ebx >> 30) & 1;
        g_cpu.avx512_vl = (ebx >> 31) & 1;
        g_cpu.avx512_vnni = (ecx >> 11) & 1;
        /* AVX-VNNI, AVX512 BF16 and AVX512 FP16 are in subleaf 1 of leaf 7.
         * Subleaf 0 EAX is the highest subleaf number, so it says nothing
         * about them. */
        g_cpu.avx_vnni = g_cpu.avx512_bf16 = g_cpu.avx512_fp16 = 0;
        if (r[0] >= 1) {
            unsigned r1[4] = { 0, 0, 0, 0 };
            cpuid_raw(7, 1, r1);
            g_cpu.avx_vnni    = (r1[0] >> 4) & 1;
            g_cpu.avx512_bf16 = (r1[0] >> 5) & 1;
            g_cpu.avx512_fp16 = (r1[0] >> 23) & 1;
        }
        g_cpu.amx_bf16 = (edx >> 22) & 1;
        g_cpu.amx_tile = (edx >> 24) & 1;
        g_cpu.amx_int8 = (edx >> 25) & 1;
        if (!g_cpu.os_avx512) {
            g_cpu.avx512f = g_cpu.avx512bw = g_cpu.avx512dq = 0;
            g_cpu.avx512_cd = g_cpu.avx512_vl = 0;
            g_cpu.avx512_vnni = g_cpu.avx512_bf16 = g_cpu.avx512_fp16 = 0;
        }
        if (!g_cpu.os_amx) {
            g_cpu.amx_tile = g_cpu.amx_bf16 = g_cpu.amx_int8 = 0;
        }
        /* amx needs tile state; keep the CPU bit visible but mark usability */
    }
}

const char *mh_cpu_arch(void) { return "x86_64"; }

#elif defined(__aarch64__)

void mh_cpu_detect(void)
{
    set_arch_defaults();
    g_cpu.neon = 1; /* architectural on aarch64 */
#if defined(__ARM_FEATURE_DOTPROD)
    g_cpu.dotprod = 1;
#endif
    /* HWCAP reading is done in the ARM64 bring-up stage (M1c). */
}

const char *mh_cpu_arch(void) { return "aarch64"; }

#elif defined(__riscv)

void mh_cpu_detect(void) { set_arch_defaults(); }
const char *mh_cpu_arch(void) { return "riscv64"; }

#else

void mh_cpu_detect(void) { set_arch_defaults(); }
const char *mh_cpu_arch(void) { return "unknown"; }

#endif

#define FLAG(f) ((f) ? "yes" : "-")
void mh_cpu_print(FILE *f)
{
    fprintf(f, "arch:       %s\n", mh_cpu_arch());
    fprintf(f, "cpu:        %s\n", g_cpu.brand[0] ? g_cpu.brand : "unknown");
    fprintf(f, "vendor:     %s\n", g_cpu.vendor[0] ? g_cpu.vendor : "unknown");
    fprintf(f, "cores:      %d\n", g_cpu.n_cores);
    fprintf(f, "os avx:     %s\n", FLAG(g_cpu.os_avx));
    fprintf(f, "os avx512:  %s\n", FLAG(g_cpu.os_avx512));
    fprintf(f, "os amx:     %s\n", FLAG(g_cpu.os_amx));
    fprintf(f, "sse2:%s sse3:%s ssse3:%s sse4.1:%s sse4.2:%s\n",
            FLAG(g_cpu.sse2), FLAG(g_cpu.sse3), FLAG(g_cpu.ssse3),
            FLAG(g_cpu.sse4_1), FLAG(g_cpu.sse4_2));
    fprintf(f, "avx:%s avx2:%s fma:%s avx_vnni:%s\n",
            FLAG(g_cpu.avx), FLAG(g_cpu.avx2), FLAG(g_cpu.fma), FLAG(g_cpu.avx_vnni));
    fprintf(f, "avx512f:%s bw:%s dq:%s cd:%s vl:%s vnni:%s bf16:%s fp16:%s\n",
            FLAG(g_cpu.avx512f), FLAG(g_cpu.avx512bw), FLAG(g_cpu.avx512dq),
            FLAG(g_cpu.avx512_cd), FLAG(g_cpu.avx512_vl), FLAG(g_cpu.avx512_vnni),
            FLAG(g_cpu.avx512_bf16), FLAG(g_cpu.avx512_fp16));
    fprintf(f, "amx tile:%s bf16:%s int8:%s\n",
            FLAG(g_cpu.amx_tile), FLAG(g_cpu.amx_bf16), FLAG(g_cpu.amx_int8));
    fprintf(f, "neon:%s dotprod:%s i8mm:%s sve:%s sve2:%s rvv:%s\n",
            FLAG(g_cpu.neon), FLAG(g_cpu.dotprod), FLAG(g_cpu.i8mm),
            FLAG(g_cpu.sve), FLAG(g_cpu.sve2), FLAG(g_cpu.rvv));
}
