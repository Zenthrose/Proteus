/* profile.c - what this file is, and how this build runs it.
 *
 * Each model asks for a different forward path, weight chunk and k/v store.
 * Those choices used to sit in separate places as constants; they are worked
 * out here from the file's own metadata, and --inspect prints them before a
 * run. The model is identified by what its tensors and keys say, not by its
 * file name. */
#include <stdio.h>
#include <stdlib.h>

#include "core/core.h"
#include "infer/forward.h"

/* does this backend have the matvec a 2-D tensor of this type needs? */
static int has_matvec(const mh_backend *be, int type)
{
    if (!be) return 0;
    switch (type) {
    case MH_T_F32:  return be->matvec_f32 != NULL;
    case MH_T_F16:  return be->matvec_f16 != NULL;
    case MH_T_BF16: return be->matvec_bf16 != NULL;
    case MH_T_Q4_0: return be->matvec_q4_0 != NULL;
    case MH_T_Q5_0: return be->matvec_q5_0 != NULL;
    case MH_T_Q8_0: return be->matvec_q8_0 != NULL;
    case MH_T_Q2_K: return be->matvec_q2_k != NULL;
    case MH_T_Q3_K: return be->matvec_q3_k != NULL;
    case MH_T_Q4_K: return be->matvec_q4_k != NULL;
    case MH_T_Q5_K: return be->matvec_q5_k != NULL;
    case MH_T_Q6_K: return be->matvec_q6_k != NULL;
    default:        return 0;
    }
}

static void shape_text(const mh_model *m, char *att, size_t acap,
                       char *ffn, size_t fcap)
{
    if (m->is_lfm3) {
        int nconv = 0, nat = 0;
        for (int l = 0; l < (int)m->g.n_layer; l++)
            if (m->is_conv[l]) nconv++; else nat++;
        snprintf(att, acap, "hybrid (%d gated short convolution layers, %d attention "
                            "layers of %u kv heads of %d)",
                 nconv, nat, m->g.n_head_kv, m->head_dim);
        snprintf(ffn, fcap, "dense feed forward (%u)", m->g.n_ff);
        return;
    }
    if (m->is_mla)
        snprintf(att, acap, "latent attention (%u values per position per layer)",
                 m->g.kv_lora + m->g.rope_dim);
    else
        snprintf(att, acap, "grouped attention (%u kv heads of %d)",
                 m->g.n_head_kv, m->head_dim);
    if (m->is_moe)
        snprintf(ffn, fcap, "routed experts (%u of %u per token, %u shared)",
                 m->g.n_expert_used, m->g.n_expert, m->g.n_expert_shared);
    else
        snprintf(ffn, fcap, "dense feed forward (%u)", m->g.n_ff);
}

/* the forward pass file that runs this block */
static const char *forward_file(const mh_model *m)
{
    if (m->is_lfm3) return "fwd_lfm.c";
    if (m->is_ple) return "fwd_gemma.c";
    if (m->is_mla) return m->is_moe ? "fwd_mla.c + fwd_moe.c" : "fwd_mla.c";
    return m->is_moe ? "fwd_layer.c + fwd_moe.c" : "fwd_layer.c";
}

/* Which prompt tile this file uses. One for all six files today: the 16-value
 * tile, because the token-in-lane form costs eight bytes of activation read
 * per value and loses on a wide plane (§9p, §9q). MH_I8_TILET pins a form. */
int mh_profile_tile_tokens(const mh_model *m)
{
    (void)m;
    const char *env = getenv("MH_I8_TILET");
    if (env && *env) return *env == '1';
    return 0;
}

size_t mh_profile_pool_min(const mh_model *m)
{
    const char *env = getenv("MH_POOL_MIN_KB");
    if (env && *env) return (size_t)atol(env) << 10;
    if (!m) return 2u << 20;
    /* The key is the shape of the matvecs, not the file. A routed model reads
     * 1.4 to 1.7 MB expert rows, and splitting one used to cost more than it
     * saved; it pays now that the pool steals and wakes faster. A dense model with
     * narrow heads has many rows per block and gains from the pool down to
     * 128 KiB (DeepSeek-Coder-1.3B: 1.62 s against 1.98 s for 8 tokens). A
     * dense model with wide heads is the other way: its 512-wide q/k/v blocks
     * are slower split, so it keeps 512 KiB (gemma 4: 4.06 s against 4.41 s).
     * Measurements are in BENCHMARK.md 7b. */
    /* A routed model reads 1.4 to 1.7 MB expert rows. Two MiB kept them off the
     * pool; work stealing made a split pay: Kimi's kernel fell from 5.42 s to
     * 4.24 s for 16 tokens, and the run from 1.47 to 1.58 tok/s (BENCHMARK 9j).
     * 1 MiB splits an expert and leaves a small one whole. */
    if (m->is_moe) return 1u << 20;
    if (m->head_dim <= 128) return 128u << 10;
    return 512u << 10;
}

/* Which files run the tile's second level on every plane.
 *
 * The one-level tile is over the 2e-2 text gate on the 24B: 2.2e-2 to 8.9e-2 on
 * six prompts, and its 5120-wide planes carry that error as much as its
 * 32768-wide ones. With the second level on every plane the same gate run is
 * 2.9e-03 at worst, and the prompt costs the same as one level (31.3 s against
 * 33.1 s on a 90-token prompt, inside the disk noise). The 14B keeps one level:
 * its tile reads 1.07e-2 at worst. The key is the file, not the width, because
 * both have 5120-wide planes.
 *
 * The 8B is the second file. Its 12288-wide planes take the 4-value step and
 * read 1.70e-02 at worst on the six prompts, close to the 2e-2 gate, and one
 * top-1 token sat on a tie that the residue correction (MH_I8_CENTER) still
 * moved on one prompt. The second level reads 2e-04 to 3e-04 and keeps every
 * prompt, so that file pays for it. The 14B has the same class of width
 * (13824) and one level is enough there, so the rule names the file by its
 * feed-forward width, not a range. */
int mh_profile_i8_level2(const mh_model *m)
{
    if (!m) return 0;
    return m->g.n_ff == 12288 ||   /* the 8B's feed forward */
           m->g.n_ff > 16384;      /* the 24B's 32768-wide feed forward */
}

int mh_profile_batch_min(const mh_model *m)
{
    const char *env = getenv("MH_BATCH_MIN");
    if (env && *env) return atoi(env);
    (void)m;
    /* 2 for a routed model was tried on 14 December: its expert calls carry 2
     * to 30 rows, so the tile looked the better kernel there. A pinned A/B on
     * Kimi said no: 4.29 s of kernel against 4.04 s with 8, three pairs each.
     * A tile of three live rows pads a call of four tokens to twelve rows' worth
     * of weight passes, and the expert calls are short enough to feel it. */
    return 8;   /* every model used this before the profile existed */
}

int mh_profile_threads(const mh_model *m)
{
    const char *env = getenv("MH_THREADS");
    if (env && *env) return atoi(env);
    (void)m;
    /* 0 means every cpu this process may run on; ws_set_threads reads the
     * affinity mask and never starts more threads than there are cpus. A
     * fixed number per shape was wrong on every machine but the one it was
     * measured on: a 6-cpu laptop, a 24-cpu server and a taskset of 4 cpus all
     * need a different count, and the mask already carries it. The pool still
     * weights a small core at a third of a fast core and caps how many small
     * cores join, so the count follows the machine and the split follows the
     * chip. --threads and MH_THREADS pin it. */
    return 0;
}

int mh_profile_batch_max(const mh_model *m)
{
    const char *env = getenv("MH_BATCH_MAX");
    if (env && *env) return atoi(env);
    (void)m;
    return 64;  /* every model used this before the profile existed */
}

/* "8 threads" when the caller pinned a number, "all 12 cpus" when the count
 * comes from the machine */
static void threads_text(const mh_model *m, char *out, size_t cap)
{
    int t = mh_profile_threads(m);
    if (t > 0) snprintf(out, cap, "%d threads", t);
    else snprintf(out, cap, "all %d cpus", ws_avail_cpus());
}

void mh_profile_describe(const mh_model *m, char *buf, size_t cap)
{
    if (!m || !buf || !cap) return;
    char att[128], ffn[128], th[32];
    shape_text(m, att, sizeof att, ffn, sizeof ffn);
    threads_text(m, th, sizeof th);
    snprintf(buf, cap, "profile: %s, %s, forward %s, %s, "
             "pool min %zu KiB, slice %d, tile at %d tokens",
             att, ffn, forward_file(m), th,
             mh_profile_pool_min(m) >> 10,
             mh_profile_batch_max(m), mh_profile_batch_min(m));
}

void mh_profile_detail(const mh_model *m, const mh_backend *be, FILE *f)
{
    if (!m || !f) return;
    const mh_gguf *g = &m->g;
    char att[128], ffn[128];
    shape_text(m, att, sizeof att, ffn, sizeof ffn);

    fprintf(f, "  profile: %s\n", att);
    fprintf(f, "  profile: %s\n", ffn);
    fprintf(f, "  forward: %s, backend %s\n", forward_file(m), be ? be->name : "?");

    char th[32];
    threads_text(m, th, sizeof th);
    fprintf(f, "  run:     chunk %.1f MiB, %s, pool min %zu KiB, "
            "slice %d tokens, tile at %d tokens, k/v %.1f KiB per token",
            (double)ws_default_chunk(g) / 1048576.0, th,
            mh_profile_pool_min(m) >> 10, mh_profile_batch_max(m),
            mh_profile_batch_min(m),
            (double)mh_kv_bytes_per_token(m) / 1024.0);
    if (m->is_mla) {
        fprintf(f, ", q8 latent %.1f KiB",
                (double)mh_kv_bytes_per_token_mode(m, 1) / 1024.0);
        if (g->kv_lora % MH_KVQ_GROUP)
            fprintf(f, " (no q8: width %u is not a multiple of %d)",
                    g->kv_lora, MH_KVQ_GROUP);
    }
    fprintf(f, "\n");

    /* the 2-D weights are the ones a matvec reads; a norm vector is not */
    int seen[32] = { 0 };
    for (int i = 0; i < g->n_tensors; i++)
        if (g->tensors[i].n_dims >= 2 && g->tensors[i].type < 32)
            seen[g->tensors[i].type]++;
    fprintf(f, "  kernels:");
    int any = 0, missing = 0;
    for (int t = 0; t < 32; t++) {
        if (!seen[t]) continue;
        const mh_type_info *ti = mh_type(t);
        const int ok = has_matvec(be, t);
        fprintf(f, " %s %d (%s)", ti ? ti->name : "?", seen[t], ok ? "yes" : "MISSING");
        any = 1;
        if (!ok) missing = 1;
    }
    if (!any) fprintf(f, " no 2-D weights");
    fprintf(f, "%s\n", missing ? " - this backend cannot run one of these types" : "");
}
