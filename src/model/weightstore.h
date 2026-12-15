#ifndef MH_WEIGHTSTORE_H
#define MH_WEIGHTSTORE_H

#include <pthread.h>
#include <stdint.h>

#define MH_MAX_THREADS 16
#define MH_BATCH_MAX   256  /* tokens in one batched prompt slice; --batch picks */
#define MH_IO_SLOTS    6    /* async pread slots, no extra staging memory */
#define MH_WS_CW_SLOTS 8    /* cache lookahead entries, in-flight or queued */
typedef void (*mh_mv_fn)(float *, const void *, const float *, int, int);
/* two tokens share one weight decode */
typedef void (*mh_mv2_fn)(float *, float *, const void *, const float *, const float *, int, int);
/* four tokens share one weight decode */
typedef void (*mh_mv4_fn)(float *, float *, float *, float *, const void *,
                          const float *, const float *, const float *, const float *, int, int);
/* a whole prompt tile against one weight block: y[t] gets n_out results */
typedef void (*mh_mv_batch_fn)(float *const *, const void *, const float *const *,
                               int, int, int);
/* the same tile with the activations prepared once and shared by the pool */
typedef void (*mh_mv_batch_pre_fn)(float *const *, const void *, const void *,
                                   int, int, int);
/* one matvec with activations already prepared and shared by the pool */
typedef void (*mh_mv_pre_fn)(float *, const void *, const void *, int, int);

/* 1 keeps the three-row prompt tile out, so the 8-token tile runs (for A/B) */
extern int g_no_batch3;
extern int g_int8_tile;   /* A/B: run the prompt tile on the int8 kernel */
/* Fewest tokens in a slice that use the one-tile kernel. The model profile
 * sets it; a slice under it runs the pair or quad kernel instead. */
extern int g_batch_min;
/* Tokens in one prompt slice, at most MH_BATCH_MAX. The model profile sets it. */
extern int g_batch_max;
/* 1 drops the Q6_K tensors back to the 2/4-token kernels (for A/B) */
extern int g_no_batch_q6;

#include "math/math.h"
#include "model/gguf.h"

typedef struct {
    int      fd;
    char     path[512];
    int      direct;      /* O_DIRECT is in use */
        size_t          chunk;       /* bytes of weights held at one time */
    int             no_batch;    /* 1 turns the batched prompt path off (A/B) */
    /* four chunk buffers: one being computed, two on the device, one holding
     * the first chunk of the next tensor. Each has MH_ALIGN bytes of slack so
     * an O_DIRECT read can land in place, with no bounce buffer. */
    void    *stage;
    void    *stage2;
    void    *stage3;
    void    *pre_buf[2];   /* two lookaheads: the tensor being computed keeps
                            * one while the next one is already on its way */
    /* A model that fits in spare ram is read once into this buffer. Every block
     * is then a pointer into it: no cache, no copy and no disk for the rest of
     * the run. Streaming is only for the files that do not fit. */
    unsigned char *resident;
    size_t         resident_bytes;
    /* Selective resident segments: when the whole file does not fit, the hot
     * tensors are held here while the rest still streams. Static segments from
     * ws_plan_model point into one arena; hot routed-expert segments own their
     * buffers and can be replaced by LRU. */
    struct mh_ws_seg {
        uint64_t off;
        size_t   n;
        unsigned char *ptr;
        int      hot;      /* 1: dynamically pinned slice, evictable */
        int      adaptive; /* 1: promoted from matvec feedback */
        uint64_t stamp;    /* LRU clock for hot segments */
        uint64_t epoch;    /* forward pass when last used */
    } *seg;
    int            n_seg, cap_seg;
    unsigned char *seg_arena;
    size_t         seg_bytes;      /* bytes held by selective resident segments */
    size_t         seg_bytes_total; /* arena bytes, for the free below */
    int            second;         /* ws_open_second: vision projector */
    int            layout_done;    /* ws_plan_model ran */
    size_t         hot_budget;     /* bytes reserved for hot expert slices */
    size_t         hot_bytes;
    uint64_t       hot_clock;
    struct {
        uint64_t off;
        size_t   n;
        uint32_t hits;
        uint64_t last;
    } hot_seen[8192];   /* must cover one pass: large MoE layers touch many slices */
    int            hot_seen_n;
    /* Adaptive residency: a streamed whole tensor seen again with real disk
     * wait is promoted into the hot budget; a promoted tensor unused for a few
     * passes is demoted. This is the feedback layer on top of the static plan. */
    struct {
        uint64_t off;
        size_t   n;
        uint16_t hits;
        uint8_t  promoted;
        uint64_t last;
        double   wait_s;
    } *adapt;
    int            adapt_n, adapt_cap;
    uint64_t       adapt_epoch;
    uint64_t       adapt_promoted, adapt_demoted;
    size_t         adapt_pass_bytes;   /* promotion copy limit per pass */
    int            adapt_segments;
    /* pending cross-layer/tensor lookaheads, in request order */
    struct {
        uint64_t off;
        size_t   n;
    } wq[8];
    int            wq_n;
    /* The page cache state of the file at the moment it was opened, before any
     * read of this run: how much of it the kernel already held. A warm file
     * reads at memory speed and a cold one at disk speed, so a streamed bench
     * row records this and two rows are only comparable when it matches. */
    size_t         file_bytes;
    size_t         cached_bytes;
    /* the first chunk of a later tensor: recorded when the forward pass asks
     * for it, issued into pre_buf as soon as that buffer is free */
    struct {
        int      valid;
        uint64_t off;
        size_t   n;
    } req;
    struct {
        int      valid;
        int      busy;    /* pre_buf[s] is the block being computed */
        int      job;
        uint64_t off;
        size_t   n;
    } pre[2];
    /* A block inside the cache window takes the same early read, straight into
     * its cache slot, so it needs no staging buffer. Several entries, because
     * the request for the next tensor arrives before the last one is claimed. */
    struct {
        int      valid;
        int      job;
        uint64_t off;
        size_t   n;
        size_t   slot;
    } cw[MH_WS_CW_SLOTS];
    uint64_t bytes_read;   /* every block served, from disk or from ram */
    uint64_t reads;
    /* the same traffic, split by where the bytes came from: a real pread, or
     * the resident buffer / a cache hit. A resident run does no disk reads at
     * all, and the stats must say so. */
    /* one repacked copy per Q4_K tensor, built on first use, for a file the
     * store holds whole: the eight-row prompt tile reads it instead of the
     * nibble blocks (BENCHMARK.md §9r). Empty for a streamed file. */
    struct { uint64_t off; void *rep; } *rep8;
    int    rep8_n, rep8_cap;
    size_t rep8_bytes;

    uint64_t bytes_disk, disk_reads;
    uint64_t bytes_ram, ram_blocks;
    uint64_t bytes_resident, resident_blocks; /* bytes served from resident segments */
    uint64_t bytes_cache, cache_blocks;       /* bytes served from cache hits */

    /* bounded cache of raw weight blocks: the first `cache_slots` chunk sized
     * blocks read are kept, the rest always come from disk. Never the whole
     * file: the request is capped at half the file size. */
    size_t         cache_bytes;
    size_t         cache_slots;
    /* Cache slots that hold a read ws_block_prep gave out but that no settle
     * has claimed yet: slot + 1, 0 means free. A lookahead must not read into
     * one of them, or it overwrites data a matvec is about to use. */
    int            pend_slot[4];
    size_t         cache_fill;
    size_t         cache_map_bytes;  /* the lazy mapping, for munmap */
    unsigned char *cache;
    uint64_t      *cache_key;   /* offset + 1, 0 means free */
    size_t        *cache_len;
    uint64_t       cache_hits, cache_misses;
    double         read_seconds;    /* total time inside pread, overlapped */
    double         compute_seconds; /* time inside the matvec kernel */
    double         wait_seconds;    /* time the caller blocked on a read */
    double         io_rate;         /* bytes per second, smoothed */
    int            io_sync_now;     /* reads are fast: skip the overlap */

    /* three read slots, one helper thread each: two chunks are read ahead of
     * the kernel and one slot is kept for the next tensor's first chunk */
    pthread_t       io_tid[MH_IO_SLOTS];
    pthread_mutex_t io_mu;
    pthread_cond_t  io_cv;
    int             io_on;      /* the helper threads are running */
    int             io_workers;
    int             io_async;   /* reads are overlapped with the kernel */
    int             io_quit;
    struct {
        uint64_t off;
        size_t   n;
        void    *dst;
        int      state;         /* 0 free, 1 queued, 2 taken, 3 done, 4 failed */
                int             err;
        double          dt;
    } io[MH_IO_SLOTS];

    /* a small pool that splits one weight chunk across threads, row by row */
    int             n_threads;   /* 1 means the caller does all the work */
    pthread_t       th[MH_MAX_THREADS];
    struct { void *ws; int me; } th_arg[MH_MAX_THREADS];
    int             th_up;
    /* Rows are split by how fast each core is, not equally: on a hybrid cpu an
     * equal split makes every fast core wait for the slow ones. Share 0 is the
     * caller. th_cpu[i] is the cpu worker i is pinned to, -1 for none. */
    int             th_req;
    int             th_cpu[MH_MAX_THREADS];
    float           th_cum[MH_MAX_THREADS + 1];
    pthread_mutex_t par_mu;
    pthread_cond_t  par_cv;
    pthread_cond_t  par_done;
    int             par_gen;
    int             par_ready;
    int             par_quit;
    mh_mv_fn        par_mv;
    mh_mv2_fn       par_mv2;   /* set means: two tokens per row block */
    mh_mv4_fn       par_mv4;   /* set means: four tokens per row block */
    mh_mv_batch_fn  par_mvb;   /* set means: a prompt tile per row block */
    mh_mv_batch_pre_fn par_mvbp; /* set means: the same, activations shared */
    mh_mv_pre_fn    par_mvpre; /* set means: prepared activations, shared */
    void          (*par_mapfn)(void *arg, int i); /* set means: one item of a job */
    void           *par_maparg;
    const void     *par_pre;
    const float *const *par_xtok;
    float *const       *par_ytok;
    int             par_ntok;
    int             par_yoff;
    const void     *par_blk;
    const float    *par_x;
    float          *par_y;
    const float    *par_x2;
    float          *par_y2;
    const float    *par_x3;
    const float    *par_x4;
    float          *par_y3;
    float          *par_y4;
    int             par_rows;
    int             par_step;   /* rows in one work-stealing block */
    int             par_next;   /* next block, taken with one atomic add */
    int             par_n_in;
    size_t          par_rb;
} mh_ws;

/* 1 before ws_open forces the streaming path even when the file would fit.
 * The selftest uses it to run both branches on one small file. */
extern int mh_ws_no_resident;

/* the resident rule: a file is held whole when it is at most the spare the plan
 * gives it. Exposed so a test can check the boundary without a huge file. */
int  ws_resident_fits(size_t file_bytes, size_t spare_bytes);

/* Plan selective residency for a model that does not fit whole. Called before
 * the first token (fwd_batch calls it): small hot tensors (output/token
 * embedding, attention/conv, shared experts and router) go into a resident
 * arena, and a share of the plan is kept for hot routed-expert slices that the
 * matvec path pins on repeated use. No-op when the file is already held whole,
 * mh_ws_no_resident is set, or no layout is known. */
void ws_plan_model(mh_ws *ws, const mh_gguf *g);
/* 1 when the store holds selective resident segments (still streams the rest) */
int  ws_partial_resident(const mh_ws *ws);

int  ws_open(mh_ws *ws, const char *path, size_t chunk, int direct, size_t cache_bytes);
/* Same, and `routed` says the file is a mixture of experts. Such a model reads a
 * part of its file per token, so a file that fits in memory goes through the
 * page cache; a dense model reads all of it and keeps O_DIRECT. */
int  ws_open_model(mh_ws *ws, const char *path, size_t chunk, int direct,
                   size_t cache_bytes, int routed);
/* A second weight file: the vision projector of a VL model. Its resident copy
 * is added to the plan's resident share, so the two files cannot exceed it.
 * Direct reads are picked from the size, and no block cache is taken. */
int  ws_open_second(mh_ws *ws, const char *path, size_t chunk);
void ws_close(mh_ws *ws);
/* 1 when every block comes from the file as the run goes, 0 when the store
 * holds the whole file. A streamed run pays one pass over the file for every
 * prompt slice, so its slice is the whole prompt when that fits. */
int  ws_streams(const mh_ws *ws);
int  ws_read(mh_ws *ws, uint64_t off, void *dst, size_t n);
/* returns a pointer to the bytes: a cache slot on a hit, the stage buffer
 * otherwise. The pointer stays valid until the next call. No copy is made. */
const void *ws_span(mh_ws *ws, uint64_t off, size_t n);
void ws_prefetch(mh_ws *ws, uint64_t off, size_t n);
/* 0 turns the overlapped read off, for A/B measurement */
void ws_set_overlap(mh_ws *ws, int on);
/* threads used for one weight chunk; 0 means pick from the cpu count */
void ws_set_threads(mh_ws *ws, int n);
/* cpus this process may run on, from the affinity mask */
int  ws_avail_cpus(void);
/* A weight block smaller than this stays on the calling thread: waking the pool
 * costs more than the rows it would split. The model profile sets it, because
 * a routed expert block and a dense feed forward plane differ by 10x. */
void ws_set_pool_min(size_t bytes);
/* Fewest tokens in a prompt slice that go to the one-tile kernel. */
void ws_set_batch_min(int n);
/* Tokens in one prompt slice, at most MH_BATCH_MAX. */
void ws_set_batch_max(int n);
/* 0 turns the batched prompt path off, for A/B measurement */
void ws_set_batch(mh_ws *ws, int on);
int  ws_threads(const mh_ws *ws);
void ws_stats(const mh_ws *ws, uint64_t *bytes, uint64_t *reads);
/* the same totals split by source: real disk reads, and blocks served from
 * ram (the resident buffer or a cache hit). Any pointer may be NULL. */
void ws_stats_io(const mh_ws *ws, uint64_t *disk_bytes, uint64_t *disk_reads,
                 uint64_t *ram_bytes, uint64_t *ram_blocks);
/* One snapshot for streaming quality metrics: where the weight bytes came
 * from, how fast the engine's reads ran, how much is held resident, and how
 * many adaptive promotions or demotions happened. */
typedef struct {
    uint64_t disk_bytes, disk_reads;
    uint64_t resident_bytes, resident_blocks;
    uint64_t cache_bytes, cache_blocks;
    uint64_t bytes_read, reads;
    double   read_s, wait_s, compute_s;
    size_t   held_resident, held_hot, held_cache, hot_budget;
    int      resident_segments, hot_segments, adaptive_segments, adapt_entries;
    uint64_t adapt_promoted, adapt_demoted;
} mh_stream_stats;
void ws_stream_stats(const mh_ws *ws, mh_stream_stats *out);

/* streaming ops: read only the rows that are computed, then drop them */
int ws_matvec(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
              const float *x, float *y);
/* same, but n_tok tokens share each read: the weights are read once and used
 * n_tok times, which is what makes prompt processing cheap */
int ws_matvec_batch(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                    const float *const *x, int n_tok, float *const *y);
/* one slice of a tensor's rows, read and computed the same way: an expert
 * inside a stacked tensor, or one head of a three dimensional matrix */
int ws_matvec_rows(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                   int row0, int n_rows, const float *x, float *y);
/* a slice of rows for n_tok tokens: each expert matrix is read once and used
 * by every token that chose that expert */
int ws_matvec_rows_batch(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                         int row0, int n_rows, const float *const *x, int n_tok,
                         float *const *y);
/* start the read of the first chunk of a tensor now, so it lands while the
 * current matvec still runs. The next matvec that asks for that block takes
 * the buffer over instead of reading it again. */
void ws_warm(mh_ws *ws, const mh_tensor *t);
/* same, for a slice of rows: one expert inside a stacked tensor */
void ws_warm_rows(mh_ws *ws, const mh_tensor *t, int row0);
/* hot routed experts: mark one row slice as used; pins it on repeated use */
void ws_hot_touch(mh_ws *ws, uint64_t off, size_t n);
/* drop a lookahead that no matvec claimed (end of a pass) */
void ws_warm_flush(mh_ws *ws);
/* cache size to use when the user gives none: the memory plan decides, and the
 * plan keeps it inside one total shared with the k/v cache */
size_t ws_default_cache(void);
/* Chunk size to use when the user gives none. A routed model reads 6 of 64
 * experts per layer, so its blocks are small and a 2 MiB chunk keeps far more
 * of them in the same cache. Measured on Kimi: 16 MiB 0.79 tok/s, 2 MiB 0.97,
 * 1 MiB 0.75 (the extra reads cost more than the hits gain). */
static inline size_t ws_default_chunk(const mh_gguf *g)
{
    return (g && g->n_expert > 0) ? (2u << 20) : (16u << 20);
}
/* the same rule, but it first measures the disk, so a slow disk gets a bigger
 * chunk for a routed file. mb_s_out may be NULL; 0 means the probe failed. */
size_t ws_pick_chunk(const char *path, const mh_gguf *g, int *mb_s_out);
int ws_read_vector(mh_ws *ws, const mh_backend *be, const mh_tensor *t, float *dst);
int ws_read_row(mh_ws *ws, const mh_backend *be, const mh_tensor *t, int row, float *dst);
int ws_load_full(mh_ws *ws, const mh_backend *be, const mh_tensor *t, float *dst);

#endif
