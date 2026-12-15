/* agentcheck - the checks for the part of the harness a user talks to.
 *
 * The engine has --selftest and --selftest-model. The app had nothing, so every
 * change to the tools, the k/v growth or the compression was proved by hand
 * once and then trusted. This runs on the tiny model that --selftest-model
 * already generates, so it costs a second and needs no model file. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "app/agent.h"
#include "app/agentcheck.h"
#include "app/session.h"
#include "core/core.h"
#include "core/memplan.h"
#include "infer/forward.h"
#include "math/math.h"
#include "model/gguf.h"
#include "model/weightstore.h"

/* --- the k/v cache may grow at any token, and the result must not change ---- */

static int check_growth(const char *model_path, int *fails)
{
    mh_model m;
    char err[512] = { 0 };
    if (mh_model_load(&m, model_path, err, sizeof err) != 0) {
        printf("  agent check: FAIL cannot load the tiny model: %s\n", err);
        (*fails)++;
        return -1;
    }
    mh_ws ws;
    if (ws_open(&ws, model_path, 1u << 20, 0, 0) != 0) {
        printf("  agent check: FAIL cannot open the tiny weights\n");
        mh_model_free(&m);
        (*fails)++;
        return -1;
    }

    const mh_backend *be = mh_backend_best();
    const int n_ctx = 384, n_tok = 300;
    mh_ctx a, b;
    int ok = 0;
    if (fwd_init(&a, &m, &ws, be, n_ctx) != 0 || fwd_init(&b, &m, &ws, be, n_ctx) != 0) {
        printf("  agent check: FAIL cannot make a context\n");
        (*fails)++;
    } else {
        /* A makes room for every token first; B grows in the middle of the run
         * at token 256. Same tokens in, same logits out, or the copy lost data. */
        ok = fwd_kv_need(&a, n_tok - 1) == 0 && a.kv_cap >= n_tok;
        float *la = NULL, *lb = NULL;
        for (int i = 0; ok && i < n_tok; i++) {
            int id = (i * 7 + 3) % m.n_vocab;
            if (fwd_forward(&a, id, i, &la) != 0) ok = 0;
            if (ok && fwd_forward(&b, id, i, &lb) != 0) ok = 0;
        }
        if (!ok) {
            printf("  agent check: FAIL the forward pass failed\n");
            (*fails)++;
        } else if (b.kv_cap < n_tok) {
            printf("  agent check: FAIL the cache never grew (%d of %d tokens)\n", b.kv_cap, n_tok);
            (*fails)++;
        } else if (memcmp(la, lb, sizeof(float) * (size_t)m.n_vocab) != 0) {
            printf("  agent check: FAIL growth changed the logits\n");
            (*fails)++;
        } else if (fwd_kv_need(&a, n_ctx) != -1) {
            printf("  agent check: FAIL growth past the context was allowed\n");
            (*fails)++;
        } else {
            printf("  agent check: ok   k/v growth, %d tokens, one grow early against one in the middle\n",
                   n_tok);
        }
        fwd_free(&a);
        fwd_free(&b);
    }
    ws_close(&ws);
    mh_model_free(&m);
    return 0;
}

/* --- one memory plan: the three shares divide one total ------------------- */

static void check_plan(int *fails)
{
    const size_t mib = 1u << 20;
    const size_t total = 256 * mib;
    mh_mem_plan_reset();
    mh_mem_plan_set_total(total);

    size_t big = 200 * mib;              /* over half of the total */
    size_t fits = 120 * mib;             /* under it */
    size_t no_res = mh_mem_plan_take_resident(big);
    /* the plan says this file fits, but only 64 MiB is free now: it must
     * stream. This is the check that keeps a later OOM away. */
    setenv("MH_MEM_FREE_MB", "64", 1);
    size_t tight = mh_mem_plan_take_resident(fits);
    unsetenv("MH_MEM_FREE_MB");
    size_t res = mh_mem_plan_take_resident(fits);
    size_t blk = mh_mem_plan_take_block(fits, MH_MEM_PLAN_AUTO);
    size_t want = mh_mem_plan_take_block(fits, 4096 * mib);   /* an ask past the plan */
    size_t kv = mh_mem_plan_kv_allowed();
    /* a known k/v need limits selective residency to the room left after it */
    mh_mem_plan_reset();
    mh_mem_plan_set_total(total);
    mh_mem_plan_set_kv_need(200 * mib);
    size_t partial = mh_mem_plan_resident_partial_avail();
    mh_mem_plan_set_kv_need(0);

    int ok = no_res == 0 && tight == 0 && res == fits && blk > 0 && blk <= total / 4 &&
             blk <= total - res && want <= total - res && kv > 0 &&
             res + blk + kv <= total && partial <= 56 * mib;
    if (ok)
        printf("  agent check: ok   memory plan: of %zu MiB, resident %zu, block %zu, "
               "k/v %zu, a 4 GiB ask was cut to %zu, and a fitting file streamed "
               "when only 64 MiB was free\n", total >> 20, res >> 20,
               blk >> 20, kv >> 20, want >> 20);
    else {
        printf("  agent check: FAIL memory plan: resident %zu (want 0 for a big file, %zu "
               "for a fitting one), fitting file with 64 MiB free %zu (want 0), block "
               "%zu, ask cut to %zu, k/v %zu, of %zu MiB\n",
               no_res, fits, tight, blk, want, kv, total >> 20);
        (*fails)++;
    }

    mh_mem_plan_set_total(0);   /* back to what /proc says for the rest of the run */
    mh_mem_plan_reset();
}

int run_agentcheck(void)
{
    int fails = 0;
    char err[512] = { 0 };
    /* the pid keeps two runs apart: a shared name in /tmp lets another process
     * pre-create the file or swap it for a link */
    char mpath[256];
    snprintf(mpath, sizeof mpath, "/tmp/mh_agentcheck_%ld.gguf", (long)getpid());
    printf("== agent check: tools, k/v growth, chat compression, memory plan ==\n");
    check_plan(&fails);

    if (agent_call_selftest(err, sizeof err) == 0)
        printf("  agent check: ok   call reader: a fenced example is not a call, an inline one is\n");
    else {
        printf("  agent check: FAIL call reader: %s\n", err);
        fails++;
    }
    if (gguf_write_test_model(mpath, 4242, 0, err, sizeof err) != 0) {
        printf("  agent check: FAIL cannot write the tiny model: %s\n", err);
        return 1;
    }

    /* the tools run in a throwaway folder, the way the agent runs them in a project */
    {
        char dir[] = "/tmp/mh_agent_XXXXXX";
        char old[4096];
        if (!getcwd(old, sizeof old) || !mkdtemp(dir) || chdir(dir) != 0) {
            printf("  agent check: FAIL cannot make a work folder\n");
            fails++;
        } else {
            if (agent_tool_selftest(err, sizeof err) == 0)
                printf("  agent check: ok   tools: write then read back, a link out is refused, "
                       "list_dir sees the file\n");
            else {
                printf("  agent check: FAIL tools: %s\n", err);
                fails++;
            }
            unlink("note.txt");
            unlink("out");
            if (chdir(old) != 0) { /* nothing to do, the check ends here */ }
            rmdir(dir);
        }
    }

    if (agent_memory_selftest(err, sizeof err) == 0)
        printf("  agent check: ok   memory vaults: a note written and read back, "
               "a .. path, an absolute path, a link and a command refused\n");
    else {
        printf("  agent check: FAIL memory vaults: %s\n", err);
        fails++;
    }

    if (agent_approve_selftest(err, sizeof err) == 0)
        printf("  agent check: ok   approval: a refused write leaves the file alone, a "
               "refused command does not run, and a yes lets each one through\n");
    else {
        printf("  agent check: FAIL approval: %s\n", err);
        fails++;
    }

    check_growth(mpath, &fails);

    /* compression: a log of nine messages must get shorter, and keep the goal */
    {
        mh_session *s = session_open(mpath, 512, 2, err, sizeof err);
        if (!s) {
            printf("  agent check: FAIL cannot open a session: %s\n", err);
            fails++;
        } else {
            if (agent_compact_selftest(s, err, sizeof err) == 0)
                printf("  agent check: ok   compression shortened the log and kept the goal\n");
            else {
                printf("  agent check: FAIL compression: %s\n", err);
                fails++;
            }
            session_close(s);
        }
    }

    unlink(mpath);
    printf("  agent check: %s\n", fails ? "FAIL" : "pass");
    return fails;
}
