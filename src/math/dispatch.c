#include "core/core.h"
#include "core/cpu.h"
#include "math/math.h"

const mh_backend *g_be = &mh_be_scalar;
int g_int8_act = 0;
int mh_i8_calls = 0;
int g_int8_prep = 1;

static const mh_type_info k_types[] = {
    [MH_T_F32]  = { 4,                     1,   "F32"  },
    [MH_T_F16]  = { 2,                     1,   "F16"  },
    [MH_T_Q4_0] = { sizeof(mh_block_q4_0), MH_QK,   "Q4_0" },
    [MH_T_Q5_0] = { sizeof(mh_block_q5_0), MH_QK,   "Q5_0" },
    [MH_T_Q8_0] = { sizeof(mh_block_q8_0), MH_QK,   "Q8_0" },
    [MH_T_Q2_K] = { sizeof(mh_block_q2_k), MH_QK_K, "Q2_K" },
    [MH_T_Q3_K] = { sizeof(mh_block_q3_k), MH_QK_K, "Q3_K" },
    [MH_T_Q4_K] = { sizeof(mh_block_q4_k), MH_QK_K, "Q4_K" },
    [MH_T_Q5_K] = { sizeof(mh_block_q5_k), MH_QK_K, "Q5_K" },
    [MH_T_Q6_K] = { sizeof(mh_block_q6_k), MH_QK_K, "Q6_K" },
    [MH_T_BF16] = { 2,                     1,   "BF16" },
};

const mh_type_info *mh_type(int type)
{
    if (type < 0 || type > MH_T_BF16) return NULL;
    if (k_types[type].block_bytes == 0) return NULL;
    return &k_types[type];
}

size_t mh_type_row_bytes(int type, int n_elems)
{
    const mh_type_info *t = mh_type(type);
    if (!t || n_elems <= 0) return 0;
    if (n_elems % t->block_elems) return 0;
    return (size_t)(n_elems / t->block_elems) * t->block_bytes;
}

int mh_type_ok(int type, int n_elems)
{
    const mh_type_info *t = mh_type(type);
    if (!t || n_elems <= 0) return 0;
    return n_elems % t->block_elems == 0;
}

int mh_backend_usable(const mh_backend *b)
{
    if (!b) return 0;
    if (b == &mh_be_scalar) return 1;
    if (b == &mh_be_sse2) return g_cpu.sse2;
    if (b == &mh_be_sse41) return g_cpu.sse4_1;
    if (b == &mh_be_avx) return g_cpu.avx && g_cpu.os_avx;
    if (b == &mh_be_avx2) return g_cpu.avx2 && g_cpu.fma && g_cpu.os_avx;
    if (b == &mh_be_avx512) return g_cpu.avx512f && g_cpu.avx512bw && g_cpu.avx512dq && g_cpu.os_avx512;
    return 0;
}

static const mh_backend *const k_all[] = {
    &mh_be_scalar, &mh_be_sse2, &mh_be_sse41, &mh_be_avx, &mh_be_avx2, &mh_be_avx512
};

const mh_backend *mh_backend_by_name(const char *name)
{
    if (!name) return NULL;
    for (int i = 0; i < MH_ARRAY_LEN(k_all); i++)
        if (strcmp(k_all[i]->name, name) == 0) return k_all[i];
    return NULL;
}

const mh_backend *mh_backend_best(void)
{
    for (int i = MH_ARRAY_LEN(k_all) - 1; i >= 0; i--)
        if (mh_backend_usable(k_all[i])) return k_all[i];
    return &mh_be_scalar;
}

/* One rule for every caller that wants to know whether the int8 kernel will
 * run: the matvec selection, the run line, --int8-check and the self-tests. A
 * backend that turns its own kernel off for this cpu (avx512 until it passes
 * there) answers 0, so no test drives a kernel that inference refuses. */
int mh_backend_i8_level(const mh_backend *b)
{
    if (!b || !b->matvec_q4_k_i8) return 0;
    if (b->i8_ok) {
        int lv = b->i8_ok();
        return lv > 0 ? lv : 0;
    }
    return 1;
}

void mh_backend_list(FILE *f)
{
    for (int i = 0; i < MH_ARRAY_LEN(k_all); i++) {
        const mh_backend *b = k_all[i];
        fprintf(f, "  %-8s %-8s %s\n", b->name, b->req,
                mh_backend_usable(b) ? "usable on this cpu" : "compiled, not usable here");
    }
}

void mh_dispatch_init(void)
{
    mh_cpu_detect();
    g_be = mh_backend_best();
}
