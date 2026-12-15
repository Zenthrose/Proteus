/* memplan.c - the one memory budget: resident weights, block cache, k/v cache.
 *
 * The three shares are computed one after the other, and each one sees what the
 * earlier ones took, so they cannot add up past the total. A single session at
 * a time uses this, so the shares need no lock.
 *
 * The total is a share of free memory, less a reserve that stays with the
 * system. The process also gets a hard cap on its address space, so an
 * allocation past the plan fails with a message here and never pushes the
 * machine into the OOM killer.
 */
#include "core/memplan.h"

#include <sys/resource.h>

#include "core/core.h"

#include <stdlib.h>

/* Percent of MemAvailable that is the total. A 4.7 GiB model fits in the 15 GiB
 * machine here, and a smaller share put it past the resident half, so it
 * streamed at 0.82 tok/s instead of 2.29 resident (BENCHMARK.md 9j). The
 * reserve below keeps the system's own share, so this stays inside the plan. */
#define PLAN_SHARE      85   /* percent of MemAvailable that is the total */
#define PLAN_RESERVE_MB 2048 /* kept free for the desktop and the page cache */
#define PLAN_FLOOR_MB   512  /* the total is never smaller than this */
#define RESIDENT_SHARE  50   /* percent of the total a resident file may take */
#define BLOCK_SHARE     25   /* percent of the total the block cache may take */
#define GUARD_SLACK_MB  512  /* metadata, tokenizer and thread stacks */
#define ROOM_RESERVE_MB 512  /* kept free when a new allocation is checked */
/* A small model, or --selftest-model, needs a few MiB of cache even when the
 * machine is nearly full. Without a floor the plan gave 0, the first forward
 * stopped at token 0, and a test read logits that were never written. 8 MiB is
 * far inside the 2 GiB reserve, so it cannot push the desktop out. */
#define KV_FLOOR_MB     8

static size_t g_total;          /* the one total */
static size_t g_pinned_total;   /* tests and --mem: fixed total */
static int    g_have_total;
static size_t g_resident;       /* taken by the resident copy */
static size_t g_block;          /* taken by the block cache */
static size_t g_kv_need;        /* reserved for the requested/default context */
static size_t g_cap;            /* the address-space cap, once it is set */
static int    g_warned_room;    /* the free-memory refusal was already logged */

static size_t page_round(size_t n) { return n & ~(size_t)4095; }

static size_t free_now(void)
{
    long kb = mh_avail_ram();
    return kb > 0 ? (size_t)kb : 0;
}

/* Free memory now, less a reserve: the ceiling for one new allocation. The
 * plan total is fixed at the first call, so this is the second check, for the
 * memory another program took after the plan was drawn. MH_MEM_FREE_MB pins it,
 * so a test can put the rule under pressure without filling the machine. */
size_t mh_mem_plan_room(void)
{
    const char *pin = getenv("MH_MEM_FREE_MB");
    if (pin && atol(pin) > 0) return (size_t)atol(pin) << 20;
    size_t avail = free_now();
    size_t keep = (size_t)ROOM_RESERVE_MB << 20;
    if (avail <= keep) return 0;
    return page_round(avail - keep);
}

size_t mh_mem_plan_total(void)
{
    if (g_pinned_total) return g_pinned_total;
    if (g_have_total) return g_total;
    size_t avail = free_now();
    if (!avail) return 0;
    size_t total = page_round(avail / 100 * PLAN_SHARE);
    /* the machine keeps a reserve: a plan that fills every free byte makes the
     * kernel swap or kill a process, and this process must never do that */
    long ram = mh_total_ram();
    if (ram > 0) {
        size_t keep = (size_t)PLAN_RESERVE_MB << 20;
        size_t cap = (size_t)ram > keep ? (size_t)ram - keep : 0;
        if (total > cap) total = cap;
    }
    size_t floor_bytes = (size_t)PLAN_FLOOR_MB << 20;
    if (total < floor_bytes) total = floor_bytes;
    const char *pin = getenv("MH_MEM_ALLOW_MB");
    if (pin && atol(pin) > 0) total = (size_t)atol(pin) << 20;
    g_total = total;
    g_have_total = 1;
    return g_total;
}

size_t mh_mem_plan_take_resident(size_t file_bytes)
{
    size_t total = mh_mem_plan_total();
    size_t take = 0;
    /* the file may stay in ram only if it leaves room for the k/v cache and the
     * working buffers: at most half of the total */
    if (file_bytes && total && file_bytes <= total / 100 * RESIDENT_SHARE) take = file_bytes;
    /* The plan was drawn from the memory free at load. Another program may have
     * taken some since, so a second check asks what is free now. A file that no
     * longer fits streams instead: the run gets slower, the machine stays up. */
    size_t room = mh_mem_plan_room();
    if (take > room) {
        if (!g_warned_room && file_bytes >= ((size_t)1 << 30)) {
            MH_LOG("resident copy skipped: %zu MiB free now, the file needs %zu MiB; "
                   "the weights stream", room >> 20, file_bytes >> 20);
            g_warned_room = 1;
        }
        take = 0;
    }
    g_resident = page_round(take);
    return take;
}

size_t mh_mem_plan_take_resident_more(size_t file_bytes)
{
    size_t total = mh_mem_plan_total();
    if (!file_bytes || !total) return 0;
    size_t used = g_resident + g_block;
    size_t left = total > used ? total - used : 0;
    /* half of what is left stays for the k/v cache and the working buffers */
    if (file_bytes > left / 2) return 0;
    if (file_bytes > mh_mem_plan_room()) return 0;
    g_resident += page_round(file_bytes);
    return file_bytes;
}

void mh_mem_plan_set_kv_need(size_t bytes)
{
    g_kv_need = page_round(bytes);
}

/* Selective resident memory is capped like the whole-file rule: at most half
 * of the plan. It must also leave room after the block cache for the k/v cache
 * to grow into: at least the reserved context need, or a tenth of the total. */
size_t mh_mem_plan_resident_partial_avail(void)
{
    size_t total = mh_mem_plan_total();
    if (!total) return 0;
    size_t cap_res = total / 100 * RESIDENT_SHARE;
    size_t left_res = cap_res > g_resident ? cap_res - g_resident : 0;
    size_t used = g_resident + g_block;
    size_t left_total = total > used ? total - used : 0;
    size_t keep = total / 100 * 10;
    if (g_kv_need > keep) keep = g_kv_need;
    size_t left_kv = left_total > keep ? left_total - keep : 0;
    size_t allow = left_res < left_kv ? left_res : left_kv;
    size_t room = mh_mem_plan_room();
    if (room < allow) allow = room;
    return page_round(allow);
}

size_t mh_mem_plan_take_resident_partial(size_t want)
{
    size_t avail = mh_mem_plan_resident_partial_avail();
    size_t take = want < avail ? want : avail;
    take = page_round(take);
    if (!take) return 0;
    g_resident += take;
    return take;
}

void mh_mem_plan_return_resident(size_t bytes)
{
    bytes = page_round(bytes);
    g_resident = bytes >= g_resident ? 0 : g_resident - bytes;
}

size_t mh_mem_plan_take_block(size_t file_bytes, size_t asked)
{
    size_t total = mh_mem_plan_total();
    size_t left = total > g_resident ? total - g_resident : 0;
    if (asked == 0 || left == 0) { g_block = 0; return 0; }

    /* The cache the plan picks keeps a quarter of the total; the k/v cache and
     * the working buffers keep the rest. A size the user asks for goes past
     * that share: the user made the choice, and the k/v cache grows on demand,
     * so a short context can give the cache more. It stays inside what the plan
     * leaves, the file size, and the memory free now. */
    size_t want;
    if (asked == MH_MEM_PLAN_AUTO) {
        want = total / 100 * BLOCK_SHARE;
        if (file_bytes && file_bytes <= want) want = file_bytes;   /* keep it all */
        if (want > left) want = left;
    } else {
        want = asked;
        if (file_bytes && want > file_bytes) want = file_bytes;
        /* a tenth of the total stays for the k/v cache and the buffers */
        size_t keep = total / 100 * 10;
        size_t allow = left > keep ? left - keep : 0;
        if (want > allow) want = allow;
        size_t room = mh_mem_plan_room();
        if (want > room) want = room;
    }
    if (want > ((size_t)4096 << 20)) want = (size_t)4096 << 20;
    g_block = page_round(want);
    return g_block;
}

size_t mh_mem_plan_kv_allowed(void)
{
    size_t avail = free_now();
    size_t free85 = avail ? page_round(avail / 100 * PLAN_SHARE) : 0;
    size_t total = mh_mem_plan_total();
    size_t taken = g_resident + g_block;
    size_t left = total > taken ? total - taken : 0;
    /* the plan can only lower the free-memory rule, never raise it */
    if (free85) left = MH_MIN(left, free85);
    /* last check: a growth may never take memory that is no longer free */
    size_t allowed = MH_MIN(left, mh_mem_plan_room());
    const size_t floor_bytes = (size_t)KV_FLOOR_MB << 20;
    if (allowed < floor_bytes) allowed = MH_MIN(floor_bytes, total ? total : floor_bytes);
    return allowed;
}

size_t mh_mem_plan_guard(void)
{
    size_t total = mh_mem_plan_total();
    if (!total) return 0;
    size_t cap = total + ((size_t)GUARD_SLACK_MB << 20);
    struct rlimit rl;
    if (getrlimit(RLIMIT_AS, &rl) != 0) return 0;
    /* a limit already in place stays, when it is the tighter one */
    if (rl.rlim_cur != RLIM_INFINITY && (size_t)rl.rlim_cur <= cap) return (size_t)rl.rlim_cur;
    rlim_t want = (rlim_t)cap;
    if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
    struct rlimit nr = rl;
    nr.rlim_cur = want;
    if (setrlimit(RLIMIT_AS, &nr) != 0) return 0;
    g_cap = (size_t)want;
    return (size_t)want;
}

size_t mh_mem_plan_cap(void)
{
    return g_cap;
}

void mh_mem_plan_report(void)
{
    size_t total = mh_mem_plan_total();
    if (!total) return;
    size_t cap = mh_mem_plan_guard();
    MH_LOG("memory plan: total %zu MiB (%d%% of free, less a %d MiB reserve), resident "
           "%zu MiB, block cache %zu MiB, k/v up to %zu MiB (reserved %zu MiB), "
           "hard cap %zu MiB",
           total >> 20, PLAN_SHARE, PLAN_RESERVE_MB, g_resident >> 20, g_block >> 20,
           mh_mem_plan_kv_allowed() >> 20, g_kv_need >> 20, cap >> 20);
}

void mh_mem_plan_reset(void)
{
    g_resident = 0;
    g_block = 0;
    g_kv_need = 0;
    g_warned_room = 0;
}

void mh_mem_plan_set_total(size_t bytes)
{
    g_pinned_total = bytes;
    g_total = bytes;
    g_have_total = bytes != 0;
}
