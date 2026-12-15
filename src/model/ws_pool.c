/* ws_pool.c - the compute pool. It splits one weight chunk across threads by
 * rows; the caller works on the first share and the helpers take the rest. */
#include <dirent.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include "core/core.h"
#include "model/ws_internal.h"

/* --- how fast is one cpu? --------------------------------------------------
 * On a hybrid Intel cpu the fast (P) cores and the small (E) cores share one
 * thread pool. An equal row split then makes every P core idle while the E
 * cores finish, so the rows are split by speed and every worker is pinned to
 * one cpu. On an older cpu all scores come out equal and nothing changes. */

static int cpu_score(int cpu)
{
    char p[160];
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/core_type", cpu);
    FILE *f = fopen(p, "r");
    if (f) {
        int t = 0;
        int ok = fscanf(f, "%d", &t) == 1 && (t == 1 || t == 2);
        fclose(f);
        if (ok) return t == 2 ? 2 : 1;   /* 2 core, 1 atom */
    }
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    f = fopen(p, "r");
    if (f) {
        int khz = 0;
        int ok = fscanf(f, "%d", &khz) == 1 && khz > 0;
        fclose(f);
        if (ok) return khz / 100000;     /* units of 100 MHz */
    }
    return 0;   /* cannot rank this cpu */
}

/* package and core of a cpu, so the second thread of a hyperthreading core can
 * be left out: it only fights the first one for the same execution units */
static int cpu_core_key(int cpu, unsigned *pkg, unsigned *core)
{
    char p[160];
    int ok = 0;
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    FILE *f = fopen(p, "r");
    if (f) { ok = fscanf(f, "%u", pkg) == 1; fclose(f); }
    if (!ok) return 0;
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
    f = fopen(p, "r");
    if (!f) return 0;
    ok = fscanf(f, "%u", core) == 1;
    fclose(f);
    return ok;
}

/* --- how fast is this cpu, really? ----------------------------------------
 * The clock is not enough. On a hybrid cpu the small core runs at about 0.33 of
 * the fast core but its clock is only 0.8 as high, so a split by frequency gave
 * the small cores three times too many rows and every pass waited for them
 * (0.29 s against 0.13 s for one 1.3B weight pass, BENCHMARK.md 7b). Class the
 * cpus by clock and weight a small one at 0.33. */
#define MH_SMALL_CORE 0.33f

typedef struct { void *ws; int me; } par_arg;

/* --- work stealing ---------------------------------------------------------
 * A pass is cut into row blocks and every worker takes the next block with one
 * atomic add, instead of a fixed share from the speed table. A fixed share
 * makes each pass wait for its slowest share: a small core slower than its
 * weight, or a desktop that steals part of one cpu, holds the pass back, and a
 * token has 189 passes. With stealing a fast core simply takes more blocks and
 * the pass ends when the rows run out. */
/* Blocks per worker: a pass is cut into this many blocks for each thread, so a
 * block is about one thread's work divided by the number. Eight was the fastest
 * of 2, 4, 8, 16 and 32 on the 1.3B, at 4 and at 10 threads (BENCHMARK.md 9g):
 * 10 threads gave 15.7 to 16.3 against 15.1 to 15.5 with four blocks, and two
 * blocks were worst of all at 9.9. */
#define MH_STEAL_BLOCKS 8


static int steal_step(const mh_ws *ws, int rows)
{
    int per = rows / (ws->n_threads * MH_STEAL_BLOCKS);
    if (per < 8) per = 8;                   /* a smaller block is all overhead */
    if (per > rows) per = rows;
    return per;
}

/* --- measure only ---------------------------------------------------------
 * MH_POOL_STAT=1 counts where a pooled pass spends its time: the caller's own
 * rows, the caller waiting for the workers, and each worker's own rows. There
 * is no hardware counter to ask on this machine (perf is blocked), so the
 * report also reads the kernel's own numbers: the time a task was ready but not
 * running, from the per-task schedstat files in /proc/self/task, and page faults. */

static struct {
    int    on;
    int    threads;
    long   passes;
    double bytes;    /* weight bytes that went through the pool */
    double wake;     /* caller: lock, setup, wakeup */
    double caller;   /* caller: its own rows */
    double barrier;  /* caller: waiting for the workers */
    double worker[MH_MAX_THREADS + 1];   /* each worker's own rows */
    double lag;      /* worker start minus the caller's pass start */
    double tail;     /* pass end minus each worker's last row */
    double wend[MH_MAX_THREADS + 1];
    long   wgen[MH_MAX_THREADS + 1];
    long   pass_no;
    double pass_t0;
    double sched;    /* ready but not running, over the whole run */
    double sched0;
    int    tasks;    /* how many tasks schedstat was read for */
    double first, last;
} g_st;

static inline double st_t(void) { return g_st.on ? mh_now() : 0.0; }

static inline void st_add(double *slot, double t0)
{
    if (t0 > 0.0) *slot += mh_now() - t0;
}

static void st_begin(mh_ws *ws, int rows, size_t rb)
{
    if (!g_st.on) return;
    if (g_st.passes == 0) g_st.first = mh_now();
    g_st.passes++;
    g_st.threads = ws->n_threads;
    g_st.bytes += (double)rows * (double)rb;
}

/* AnonHugePages of this process, in MiB, from the kernel's own smaps */
static double st_huge_mb(void)
{
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return 0.0;
    double kb = 0.0;
    char line[256];
    while (fgets(line, sizeof line, f))
        if (strncmp(line, "AnonHugePages:", 14) == 0) {
            double v = 0.0;
            if (sscanf(line + 14, "%lf", &v) == 1) kb += v;
        }
    fclose(f);
    return kb / 1024.0;
}

/* ready but not running, in seconds, summed over every task of this process */
static double st_sched_wait(int *n_task)
{
    double sum = 0.0;
    int n = 0;
    DIR *d = opendir("/proc/self/task");
    if (!d) return 0.0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char path[320];
        int k = snprintf(path, sizeof path, "/proc/self/task/%s/schedstat", e->d_name);
        if (k < 0 || (size_t)k >= sizeof path) continue;
        FILE *f = fopen(path, "r");
        if (!f) continue;
        unsigned long long run = 0, wait = 0, slices = 0;
        if (fscanf(f, "%llu %llu %llu", &run, &wait, &slices) == 3) {
            sum += (double)wait / 1e9;
            n++;
        }
        fclose(f);
    }
    closedir(d);
    if (n_task) *n_task = n;
    return sum;
}

static void st_report(void)
{
    if (!g_st.on || g_st.passes < 1) return;
    const int nwrk = g_st.threads > 1 ? g_st.threads - 1 : 0;
    double busy = 0.0;
    for (int i = 1; i <= MH_MAX_THREADS; i++) busy += g_st.worker[i];
    const double wall = g_st.last - g_st.first;
    const double gb = g_st.bytes / 1e9;
    const double busy_avg = nwrk > 0 ? busy / nwrk : 0.0;
    /* The caller takes rows of its own, so its busy time belongs in the rate.
     * With the workers alone the rate came out too high: two threads printed
     * 12.0 GB/s against the 10.2 the run did. */
    const double busy_all = busy + g_st.caller;
    const double nthreads = (double)(nwrk + 1);
    const double rate = busy_all > 0.0 ? gb / busy_all : 0.0;   /* one thread, busy */
    struct rusage ru;
    memset(&ru, 0, sizeof ru);
    getrusage(RUSAGE_SELF, &ru);
    const double wait_s = g_st.sched;
    const int nt = g_st.tasks;

    fprintf(stderr, "pool stat: %ld passes, %.2f GB through the pool, span %.2f s\n",
            g_st.passes, gb, wall);
    fprintf(stderr, "  caller: own rows %.2f s, barrier %.2f s, setup %.2f s\n",
            g_st.caller, g_st.barrier, g_st.wake);
    if (nwrk > 0) {
        fprintf(stderr, "  workers: busy %.2f s each of %.2f s (%.0f%%), idle %.2f s each\n",
                busy_avg, wall, wall > 0.0 ? 100.0 * busy_avg / wall : 0.0,
                wall - busy_avg);
        fprintf(stderr, "    idle split: late start %.2f s, tail of the pass %.2f s each\n",
                g_st.lag / nwrk, g_st.tail / nwrk);
        fprintf(stderr, "  rate: %.2f GB/s per thread while busy, %.2f GB/s with all "
                        "%d busy, %.2f GB/s over the run\n",
                rate, rate * nthreads, nwrk + 1, wall > 0.0 ? gb / wall : 0.0);
    } else {
        fprintf(stderr, "  rate: %.2f GB/s on one thread\n", wall > 0.0 ? gb / wall : 0.0);
    }
    fprintf(stderr, "  kernel: ready but not running %.2f s over %d tasks,"
                    " faults %ld minor %ld major, huge pages %.0f MiB\n",
            wait_s, nt, ru.ru_minflt, ru.ru_majflt, st_huge_mb());
}

/* take the next block; -1 when the rows are gone */
static int steal_next(mh_ws *ws)
{
    int r0 = __atomic_fetch_add(&ws->par_next, ws->par_step, __ATOMIC_RELAXED);
    return r0 < ws->par_rows ? r0 : -1;
}

/* A pass is short: a token has 189 of them and a worker that sleeps between two
 * pays 40 to 50 us to wake. llama.cpp spins in its barrier for the same reason.
 * Spin for a bounded time, then sleep: the spin is only a hint, the lock below
 * is what decides, so a wake that arrives during the spin is not lost. */
#define MH_SPIN 500


static inline void cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    sched_yield();
#endif
}

static void *par_worker(void *a)
{
    par_arg *pa = (par_arg *)a;
    mh_ws *ws = (mh_ws *)pa->ws;
    const int me = pa->me + 1;   /* pinned cpu, not a row share any more */
    int seen = 0;
    if (ws->th_cpu[me] >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(ws->th_cpu[me], &set);
        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    pthread_mutex_lock(&ws->par_mu);
    for (;;) {
        if (ws->par_gen == seen && !ws->par_quit) {
            /* spin with the lock free: a worker that held it while waiting
             * would stop every other thread, the caller included */
            pthread_mutex_unlock(&ws->par_mu);
            for (int spin = 0; spin < MH_SPIN &&
                                __atomic_load_n(&ws->par_gen, __ATOMIC_ACQUIRE) == seen; spin++)
                cpu_relax();
            pthread_mutex_lock(&ws->par_mu);
            while (ws->par_gen == seen && !ws->par_quit)
                pthread_cond_wait(&ws->par_cv, &ws->par_mu);
        }
        if (ws->par_quit) break;
        seen = ws->par_gen;
        mh_mv_fn fn = ws->par_mv;
        mh_mv2_fn fn2 = ws->par_mv2;
        mh_mv4_fn fn4 = ws->par_mv4;
        mh_mv_batch_fn fnb = ws->par_mvb;
        mh_mv_batch_pre_fn fnbp = ws->par_mvbp;
        mh_mv_pre_fn fnp = ws->par_mvpre;
        void (*fnmap)(void *, int) = ws->par_mapfn;
        void *maparg = ws->par_maparg;
        const void *prep = ws->par_pre;
        const float *const *xtok = ws->par_xtok;
        float *const *ytok = ws->par_ytok;
        const int ntok = ws->par_ntok;
        const float *xp = ws->par_x;
        const float *x2p = ws->par_x2;
        const float *x3p = ws->par_x3;
        const float *x4p = ws->par_x4;
        float *yp = ws->par_y;
        float *y2p = ws->par_y2;
        float *y3p = ws->par_y3;
        float *y4p = ws->par_y4;
        const void *blk = ws->par_blk;
        const size_t rb = ws->par_rb;
        const int ni = ws->par_n_in;
        pthread_mutex_unlock(&ws->par_mu);
        const double st_w0 = st_t();
        if (g_st.on) g_st.lag += st_w0 - g_st.pass_t0;
        for (;;) {
            int r0 = steal_next(ws);
            if (r0 < 0) break;
            int r1 = r0 + ws->par_step;
            if (r1 > ws->par_rows) r1 = ws->par_rows;
            if (fnp)
                fnp(yp + r0, (const char *)blk + (size_t)r0 * rb, prep, r1 - r0, ni);
            else if (fnbp) {
                float *yt[MH_BATCH_MAX];
                int n = ntok < MH_BATCH_MAX ? ntok : MH_BATCH_MAX;
                for (int t = 0; t < n; t++) yt[t] = ytok[t] + ws->par_yoff + r0;
                fnbp(yt, (const char *)blk + (size_t)r0 * rb, prep, n, r1 - r0, ni);
            } else if (fnb) {
                /* one prompt tile on this share of the rows: the result pointers
                 * carry both the chunk offset and this share */
                float *yt[MH_BATCH_MAX];
                int n = ntok < MH_BATCH_MAX ? ntok : MH_BATCH_MAX;
                for (int t = 0; t < n; t++) yt[t] = ytok[t] + ws->par_yoff + r0;
                fnb(yt, (const char *)blk + (size_t)r0 * rb, xtok, n, r1 - r0, ni);
            } else if (fn4)
                fn4(yp + r0, y2p + r0, y3p + r0, y4p + r0, (const char *)blk + (size_t)r0 * rb,
                    xp, x2p, x3p, x4p, r1 - r0, ni);
            else if (fn2)
                fn2(yp + r0, y2p + r0, (const char *)blk + (size_t)r0 * rb, xp, x2p, r1 - r0, ni);
            else if (fnmap) {
                for (int i = r0; i < r1; i++) fnmap(maparg, i);
            } else
                fn(yp + r0, (const char *)blk + (size_t)r0 * rb, xp, r1 - r0, ni);
        }
        st_add(&g_st.worker[me], st_w0);
        if (g_st.on) {
            g_st.wend[me] = mh_now();
            g_st.wgen[me] = g_st.pass_no;
        }
        pthread_mutex_lock(&ws->par_mu);
        if (++ws->par_ready == ws->n_threads - 1) pthread_cond_signal(&ws->par_done);
    }
    pthread_mutex_unlock(&ws->par_mu);
    return NULL;
}

/* A block smaller than this is faster on the caller alone: waking the pool and
 * waiting for it costs more than the rows it splits. The value comes from the
 * model's profile, because the size of its blocks does: an expert matrix of a
 * routed model is about 1.6 MiB, a feed forward plane of a dense 14B is 16 MiB.
 * 2 MiB is what every model used before the profile existed. */
size_t g_pool_min_bytes = 2u << 20;

void ws_set_pool_min(size_t bytes)
{
    g_pool_min_bytes = bytes;
}

static int too_small(const mh_ws *ws, int rows, size_t rb)
{
    return ws->n_threads <= 1 || (size_t)rows * rb < g_pool_min_bytes;
}

/* split one chunk by rows; falls back to one thread when the chunk is small */
void ws_pool_run(mh_ws *ws, mh_mv_fn fn, const void *blk, const float *x, float *y,
                 int rows, int n_in, size_t rb)
{
    if (too_small(ws, rows, rb)) {
        fn(y, blk, x, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = fn;
    ws->par_mv2 = NULL;
    ws->par_mv4 = NULL;
    ws->par_mvb = NULL;
    ws->par_mvbp = NULL;
    ws->par_mapfn = NULL;
    ws->par_mvpre = NULL;
    ws->par_blk = blk;
    ws->par_x = x;
    ws->par_y = y;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        fn(y + r0, (const char *)blk + (size_t)r0 * rb, x, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* one matvec, activations prepared once and shared by every thread. The int8
 * kernel used to quantize the same x in each worker; now the pool reads one
 * read-only copy. */
void ws_pool_run_pre(mh_ws *ws, mh_mv_pre_fn fn, const void *blk, const void *prep,
                     float *y, int rows, int n_in, size_t rb)
{
    if (too_small(ws, rows, rb)) {
        fn(y, blk, prep, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = NULL;
    ws->par_mv2 = NULL;
    ws->par_mv4 = NULL;
    ws->par_mvb = NULL;
    ws->par_mvbp = NULL;
    ws->par_mapfn = NULL;
    ws->par_mvpre = fn;
    ws->par_pre = prep;
    ws->par_blk = blk;
    ws->par_y = y;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        fn(y + r0, (const char *)blk + (size_t)r0 * rb, prep, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* same split, but one weight decode feeds two token vectors */
void ws_pool_run2(mh_ws *ws, mh_mv2_fn fn2, mh_mv_fn fn, const void *blk,
                  const float *x, const float *x2, float *y, float *y2,
                  int rows, int n_in, size_t rb)
{
    if (too_small(ws, rows, rb)) {
        fn2(y, y2, blk, x, x2, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = fn;
    ws->par_mv2 = fn2;
    ws->par_mv4 = NULL;
    ws->par_mvb = NULL;
    ws->par_mvbp = NULL;
    ws->par_mapfn = NULL;
    ws->par_mvpre = NULL;
    ws->par_blk = blk;
    ws->par_x = x;
    ws->par_x2 = x2;
    ws->par_y = y;
    ws->par_y2 = y2;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        fn2(y + r0, y2 + r0, (const char *)blk + (size_t)r0 * rb, x, x2, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* same split, one weight decode feeding four token vectors */
void ws_pool_run4(mh_ws *ws, mh_mv4_fn fn4, const void *blk,
                  const float *x, const float *x2, const float *x3, const float *x4,
                  float *y, float *y2, float *y3, float *y4,
                  int rows, int n_in, size_t rb)
{
    if (too_small(ws, rows, rb)) {
        fn4(y, y2, y3, y4, blk, x, x2, x3, x4, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = NULL;
    ws->par_mv2 = NULL;
    ws->par_mv4 = fn4;
    ws->par_mvb = NULL;
    ws->par_mvbp = NULL;
    ws->par_mapfn = NULL;
    ws->par_mvpre = NULL;
    ws->par_blk = blk;
    ws->par_x = x;
    ws->par_x2 = x2;
    ws->par_x3 = x3;
    ws->par_x4 = x4;
    ws->par_y = y;
    ws->par_y2 = y2;
    ws->par_y3 = y3;
    ws->par_y4 = y4;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        fn4(y + r0, y2 + r0, y3 + r0, y4 + r0, (const char *)blk + (size_t)r0 * rb,
            x, x2, x3, x4, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* a whole prompt tile on one chunk: the weights are decoded once for every
 * token in the tile, so the chunk is worth more work per byte than a plain
 * matvec and the thread split pays off at a smaller size */
void ws_pool_run_batch(mh_ws *ws, mh_mv_batch_fn fn, const void *blk,
                       const float *const *x, float *const *y, int y_off,
                       int n_tok, int rows, int n_in, size_t rb)
{
    if (ws->n_threads <= 1 || (size_t)rows * rb * (size_t)n_tok < g_pool_min_bytes ||
        n_tok > MH_BATCH_MAX) {
        float *yt[MH_BATCH_MAX];
        int n = n_tok < MH_BATCH_MAX ? n_tok : MH_BATCH_MAX;
        for (int t = 0; t < n; t++) yt[t] = y[t] + y_off;
        fn(yt, blk, x, n, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = NULL;
    ws->par_mv2 = NULL;
    ws->par_mv4 = NULL;
    ws->par_mvb = fn;
    ws->par_mvbp = NULL;
    ws->par_mvpre = NULL;
    ws->par_xtok = x;
    ws->par_ytok = y;
    ws->par_ntok = n_tok;
    ws->par_yoff = y_off;
    ws->par_blk = blk;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        float *yt[MH_BATCH_MAX];
        for (int t = 0; t < n_tok; t++) yt[t] = y[t] + y_off + r0;
        fn(yt, (const char *)blk + (size_t)r0 * rb, x, n_tok, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* the same tile pass, with activations already quantized and shared. Only the
 * per-row work runs in a worker, so a prefill does not quantize its prompt once
 * per row block (that was 10,000 times over on the 1.3B). */
void ws_pool_run_batch_pre(mh_ws *ws, mh_mv_batch_pre_fn fn, const void *prep,
                           const void *blk, float *const *y, int y_off,
                           int n_tok, int rows, int n_in, size_t rb)
{
    if (ws->n_threads <= 1 || (size_t)rows * rb * (size_t)n_tok < g_pool_min_bytes ||
        n_tok > MH_BATCH_MAX) {
        float *yt[MH_BATCH_MAX];
        int n = n_tok < MH_BATCH_MAX ? n_tok : MH_BATCH_MAX;
        for (int t = 0; t < n; t++) yt[t] = y[t] + y_off;
        fn(yt, blk, prep, n, rows, n_in);
        return;
    }
    const double st_t0 = st_t();
    st_begin(ws, rows, rb);
    g_st.pass_t0 = st_t0;
    g_st.pass_no = g_st.passes;
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = NULL;
    ws->par_mv2 = NULL;
    ws->par_mv4 = NULL;
    ws->par_mvb = NULL;
    ws->par_mvbp = fn;
    ws->par_mvpre = NULL;
    ws->par_pre = prep;
    ws->par_ytok = y;
    ws->par_ntok = n_tok;
    ws->par_yoff = y_off;
    ws->par_blk = blk;
    ws->par_rows = rows;
    ws->par_step = steal_step(ws, rows);
    ws->par_next = 0;
    ws->par_n_in = n_in;
    ws->par_rb = rb;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.wake, st_t0);
    const double st_t1 = st_t();

    for (;;) {
        int r0 = steal_next(ws);
        if (r0 < 0) break;
        int r1 = r0 + ws->par_step;
        if (r1 > rows) r1 = rows;
        float *yt[MH_BATCH_MAX];
        for (int t = 0; t < n_tok; t++) yt[t] = y[t] + y_off + r0;
        fn(yt, (const char *)blk + (size_t)r0 * rb, prep, n_tok, r1 - r0, n_in);
    }

    st_add(&g_st.caller, st_t1);
    const double st_t2 = st_t();
    for (int i = 0; i < MH_SPIN &&
                    __atomic_load_n(&ws->par_ready, __ATOMIC_ACQUIRE) < ws->n_threads - 1; i++)
        cpu_relax();
    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
    st_add(&g_st.barrier, st_t2);
    if (g_st.on) {
        const double t3 = mh_now();
        for (int i = 1; i < ws->n_threads; i++)
            if (g_st.wgen[i] == g_st.pass_no) g_st.tail += t3 - g_st.wend[i];
        g_st.last = t3;
    }
}

/* One item of a job per step, with the caller as share 0. The attention of a
 * prompt slice is the user: it is O(tokens²) and was one serial loop, so a 986
 * token prefill spent 21 of its 35 s there. */
void ws_pool_map(mh_ws *ws, void (*fn)(void *arg, int i), void *arg, int n)
{
    if (!ws || !fn || n <= 0) return;
    if (ws->n_threads <= 1) {
        for (int i = 0; i < n; i++) fn(arg, i);
        return;
    }
    pthread_mutex_lock(&ws->par_mu);
    ws->par_mv = NULL;
    ws->par_mv2 = NULL;
    ws->par_mv4 = NULL;
    ws->par_mvb = NULL;
    ws->par_mvbp = NULL;
    ws->par_mvpre = NULL;
    ws->par_mapfn = fn;
    ws->par_maparg = arg;
    ws->par_rows = n;
    ws->par_step = n > ws->n_threads * 4 ? (n + ws->n_threads * 8 - 1) / (ws->n_threads * 8) : 1;
    ws->par_next = 0;
    ws->par_ready = 0;
    ws->par_gen++;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);

    for (;;) {
        int i0 = steal_next(ws);
        if (i0 < 0) break;
        int i1 = i0 + ws->par_step;
        if (i1 > n) i1 = n;
        for (int i = i0; i < i1; i++) fn(arg, i);
    }

    pthread_mutex_lock(&ws->par_mu);
    while (ws->par_ready < ws->n_threads - 1) pthread_cond_wait(&ws->par_done, &ws->par_mu);
    pthread_mutex_unlock(&ws->par_mu);
}

void ws_pool_stop(mh_ws *ws)
{
    if (!ws->th_up) return;
    if (g_st.on && g_st.sched0 > 0.0) {
        double now = st_sched_wait(&g_st.tasks);
        if (now > g_st.sched0) g_st.sched = now - g_st.sched0;
    }
    pthread_mutex_lock(&ws->par_mu);
    ws->par_quit = 1;
    pthread_cond_broadcast(&ws->par_cv);
    pthread_mutex_unlock(&ws->par_mu);
    for (int i = 0; i < ws->th_up; i++) pthread_join(ws->th[i], NULL);
    pthread_cond_destroy(&ws->par_done);
    pthread_cond_destroy(&ws->par_cv);
    pthread_mutex_destroy(&ws->par_mu);
    ws->th_up = 0;
    ws->n_threads = 1;
}

void ws_set_batch(mh_ws *ws, int on)
{
    ws->no_batch = on ? 0 : 1;
}

/* The mask this process may run on, read once and then kept. The pool pins its
 * caller to one cpu, so a later read of the calling thread's mask would answer
 * one cpu, and a second store (the image tower) would start with one thread.
 * The first read happens before any pinning, so it carries the whole mask a
 * taskset or a container gave us. */
static cpu_set_t g_mask;
static int g_mask_ok;

static void mask_process(cpu_set_t *set)
{
    if (!g_mask_ok) {
        CPU_ZERO(&g_mask);
        if (sched_getaffinity(0, sizeof g_mask, &g_mask) == 0) g_mask_ok = 1;
    }
    *set = g_mask;
}

/* How many cpus this process may run on: the affinity mask, not the count of
 * online cpus. A taskset, a container or a desktop can give us fewer, and a
 * thread count above that number only makes every share smaller and leaves the
 * extra workers with nothing to do. */
int ws_avail_cpus(void)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    int n = 0;
    mask_process(&set);
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &set)) n++;
    if (n < 1) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        n = cpus > 0 ? (int)cpus : 1;
    }
    return n;
}

void ws_set_threads(mh_ws *ws, int n)
{
    if (!g_st.on && getenv("MH_POOL_STAT")) {
        g_st.on = 1;
        g_st.threads = ws->n_threads;
        atexit(st_report);
    }
    /* no number asked for: every cpu that exists, and not one more. The
     * automatic count also never adds the second thread of a core while
     * another core is still free: on this chip that is 4 fast threads and 6
     * small ones, where 2 fast threads and the same small ones are faster
     * (BENCHMARK.md §9m). */
    const int automatic = n <= 0;
    if (n <= 0) n = ws_avail_cpus();
    if (n > MH_MAX_THREADS) n = MH_MAX_THREADS;
    if (n < 1) n = 1;
    if (ws->th_up && ws->th_req == n) return;
    ws_pool_stop(ws);
    ws->th_req = n;
    ws->n_threads = n;

    /* Rank the cpus we may run on, fastest first, and pin one thread to each.
     * The rows are stolen block by block, so the ranking no longer sets a row
     * share: it decides which cpus join and how many small ones may. */
    for (int i = 0; i <= MH_MAX_THREADS; i++) ws->th_cum[i] = 0.0f;
    for (int i = 0; i < MH_MAX_THREADS; i++) ws->th_cpu[i] = -1;
    if (n > 1 && !getenv("MH_NOAFF")) {
        int cpus[MH_MAX_THREADS];
        float w[MH_MAX_THREADS];
        int nc = 0;
        cpu_set_t set;
        CPU_ZERO(&set);
        mask_process(&set);
        for (int c = 0; c < CPU_SETSIZE && nc < MH_MAX_THREADS; c++) {
            if (!CPU_ISSET(c, &set)) continue;
            int s = cpu_score(c);
            cpus[nc] = c;
            w[nc] = s > 0 ? (float)s : 1.0f;
            nc++;
        }
        /* the mask is the truth: a smaller machine, or a caller with fewer
         * cpus, gets fewer threads than it asked for, never more */
        if (nc > 0 && n > nc) {
            n = nc;
            ws->th_req = n;
            ws->n_threads = n;
        }
        if (nc >= n) {
            for (int i = 0; i < nc; i++)
                for (int j = i + 1; j < nc; j++)
                    if (w[j] > w[i]) {
                        float tw = w[i]; w[i] = w[j]; w[j] = tw;
                        int tc = cpus[i]; cpus[i] = cpus[j]; cpus[j] = tc;
                    }
            /* keep one cpu per physical core, fastest core first */
            int     pick[MH_MAX_THREADS];
            float   pw[MH_MAX_THREADS];
            unsigned pkg[MH_MAX_THREADS], core[MH_MAX_THREADS];
            int np = 0;
            for (int i = 0; i < nc && np < MH_MAX_THREADS; i++) {
                unsigned p = 0, c = 0;
                int have = cpu_core_key(cpus[i], &p, &c), dup = 0;
                if (have)
                    for (int j = 0; j < np; j++)
                        if (pkg[j] == p && core[j] == c) { dup = 1; break; }
                if (dup) continue;
                pkg[np] = p; core[np] = c; pick[np] = cpus[i]; pw[np] = w[i]; np++;
            }
            if (np >= n || (automatic && np > 2)) {
                /* One thread per physical core. An automatic call stops at the
                 * core count even when it asked for more, because a second
                 * thread of a fast core takes issue slots from its sibling
                 * while the small cores are idle (BENCHMARK.md §9m). */
                if (automatic && np < n) {
                    n = np;
                    /* the pool must agree with the number of workers it starts,
                     * or the join waits for threads that were never created */
                    ws->n_threads = n;
                    ws->th_req = n;
                }
                for (int i = 0; i < n; i++) { cpus[i] = pick[i]; w[i] = pw[i]; }
                nc = n;
            }
            /* Two cores or fewer: their second threads are the only spare
             * parallelism there is, so an automatic call keeps them. */
            /* Class by clock, then correct the ratio: a cpu that clocks well
             * under the fastest one is a small core, and it needs a third of
             * the rows that its clock alone would give it. */
            float mx = 0.0f;
            for (int i = 0; i < n; i++) if (w[i] > mx) mx = w[i];
            const char *sc = getenv("MH_SMALL_CORE");
            float small = sc && *sc ? (float)atof(sc) : MH_SMALL_CORE;
            for (int i = 0; i < n; i++)
                w[i] = (mx > 0.0f && w[i] < 0.85f * mx) ? small : 1.0f;
            /* A small core that joins a chunk costs more wall time than it
             * gives: measured on 2 fast and 8 small cores, 8 threads (2 + 6)
             * ran 0.55 s and 10 threads (2 + 8) ran 0.67 to 1.10 s. The extra
             * small cores share one L3 and one memory path with the rest, so
             * the cap is three small cores per fast core. */
            int nb = 0, ns = 0;
            for (int i = 0; i < n; i++) {
                if (w[i] >= 1.0f) nb++; else ns++;
            }
            /* the cap counts fast cores, not fast threads: two threads of one
             * hyperthreading core are one core's worth of work */
            unsigned kp[MH_MAX_THREADS], kc[MH_MAX_THREADS];
            int nfp = 0;
            for (int i = 0; i < n; i++) {
                if (w[i] < 1.0f) continue;
                unsigned p = 0, c = 0;
                if (!cpu_core_key(cpus[i], &p, &c)) { nfp++; continue; }
                int seen = 0;
                for (int j = 0; j < nfp; j++)
                    if (kp[j] == p && kc[j] == c) { seen = 1; break; }
                if (!seen) { kp[nfp] = p; kc[nfp] = c; nfp++; }
            }
            const char *cp = getenv("MH_SMALL_CAP");
            int cap = cp && *cp ? atoi(cp) : 3;
            const int keep = cap * (nfp > 0 ? nfp : nb);
            if (cap > 0 && ns > keep) {
                n = nb + keep;
                if (n > nc) n = nc;
                ws->n_threads = n;   /* the pool starts with the smaller set */
            }
            float total = 0.0f;
            for (int i = 0; i < n; i++) total += w[i];
            for (int i = 0; i < n; i++) {
                ws->th_cum[i + 1] = ws->th_cum[i] + w[i] / total;
                ws->th_cpu[i] = cpus[i];
            }
            ws->th_cum[n] = 1.0f;
            /* the caller runs share 0, so pin it to the fastest cpu too */
            CPU_ZERO(&set);
            CPU_SET(cpus[0], &set);
            sched_setaffinity(0, sizeof set, &set);
        }
    }
    if (ws->th_cum[n] == 0.0f) {
        for (int i = 0; i < n; i++) ws->th_cum[i + 1] = ws->th_cum[i] + 1.0f / (float)n;
        ws->th_cum[n] = 1.0f;
    }
    if (getenv("MH_POOL_DEBUG")) {
        fprintf(stderr, "pool: %d threads, cpus", n);
        for (int i = 0; i < n; i++) fprintf(stderr, " %d", ws->th_cpu[i]);
        fprintf(stderr, "\n");
    }
    if (n <= 1) return;
    pthread_mutex_init(&ws->par_mu, NULL);
    pthread_cond_init(&ws->par_cv, NULL);
    pthread_cond_init(&ws->par_done, NULL);
    for (int i = 0; i < n - 1; i++) {
        ws->th_arg[i].ws = ws;
        ws->th_arg[i].me = i;
        if (pthread_create(&ws->th[i], NULL, par_worker, &ws->th_arg[i]) != 0) break;
        ws->th_up++;
    }
    if (ws->th_up != n - 1) ws_pool_stop(ws);
    if (g_st.on) g_st.sched0 = st_sched_wait(NULL);
}

int ws_threads(const mh_ws *ws) { return ws->n_threads; }
