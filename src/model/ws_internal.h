/* ws_internal.h - the parts of the streaming store that its own files share.
 * weightstore.h is the public API. This header is between the files that do
 * one job each: raw reads, the block cache and lookahead, the compute pool and
 * the matvec scheduler. */
#ifndef MH_WS_INTERNAL_H
#define MH_WS_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "model/weightstore.h"

#define MH_WS_ALIGN 4096               /* O_DIRECT block size we align to */
#define MH_CACHE_MIN_READ (256u << 10) /* smaller reads are not cached */

/* one chunk of a matvec: a cache hit needs no read, a miss is issued right away
 * so it runs under the kernel that works on the other buffer */
typedef struct {
    const void *ptr;
    int         job;      /* read slot, -1 when the data is already here */
    int         hit;
    int         slot;     /* cache slot */
    uint64_t    off;
    size_t      n;
} ws_block;

/* --- ws_read.c: raw reads and the read slots --- */
ssize_t ws_pread_full(int fd, void *dst, size_t n, uint64_t off);
ssize_t ws_read_into(mh_ws *ws, uint64_t off, void *dst, size_t n);
int  ws_io_start(mh_ws *ws);
void ws_io_stop(mh_ws *ws);
int  ws_io_issue(mh_ws *ws, uint64_t off, size_t n, void *dst);
int  ws_io_wait(mh_ws *ws, int j, size_t *n_out, double *dt_out);
void ws_io_rate_note(mh_ws *ws, size_t n, double dt);
/* queue one cache slot read ahead of the matvec; skip a cache slot already in
 * use by the three current matvec blocks */
void ws_prefetch_chunk(mh_ws *ws, uint64_t off, size_t n,
                       const int *skip_slots, int n_skip);
/* feedback layer: note one whole-tensor matvec and its disk wait */
void ws_adapt_note(mh_ws *ws, const mh_tensor *t, double wait_s);

/* --- ws_block.c: cache slots, lookahead, one block of a matvec --- */
ws_block ws_block_prep(mh_ws *ws, uint64_t off, size_t n, int buf);
int  ws_block_settle(mh_ws *ws, ws_block *b);
/* forget the cache slots that prepared reads hold; a matvec calls this when it
 * starts, because a failed one can leave a block unsettled */
void ws_pend_clear(mh_ws *ws);
void ws_warm_pump(mh_ws *ws);
/* selective resident segment lookup: pointer when [off, off+n) is held */
const void *ws_resident_ptr(const mh_ws *ws, uint64_t off, size_t n);
/* cache home slot and keyed lookup over the whole file */
size_t ws_cache_home(const mh_ws *ws, uint64_t off);
int    ws_cache_find(const mh_ws *ws, uint64_t off, size_t n);
/* select a cache slot to evict for `off`; -1 when it must bypass to staging */
size_t ws_cache_claim(mh_ws *ws, uint64_t off, size_t n);
void   ws_hot_release_one(mh_ws *ws, size_t need);
/* read a range into a caller buffer in chunk-sized aligned pieces */
int    ws_load_range(mh_ws *ws, uint64_t off, void *dst, size_t n);

/* --- ws_pool.c: compute threads that split one chunk by rows --- */
void ws_pool_run_pre(mh_ws *ws, mh_mv_pre_fn fn, const void *blk, const void *prep,
                     float *y, int rows, int n_in, size_t rb);
void ws_pool_run(mh_ws *ws, mh_mv_fn fn, const void *blk, const float *x, float *y,
                 int rows, int n_in, size_t rb);
void ws_pool_run2(mh_ws *ws, mh_mv2_fn fn2, mh_mv_fn fn, const void *blk,
                  const float *x, const float *x2, float *y, float *y2,
                  int rows, int n_in, size_t rb);
void ws_pool_run_batch(mh_ws *ws, mh_mv_batch_fn fn, const void *blk,
                       const float *const *x, float *const *y, int y_off,
                       int n_tok, int rows, int n_in, size_t rb);
void ws_pool_run_batch_pre(mh_ws *ws, mh_mv_batch_pre_fn fn, const void *prep,
                           const void *blk, float *const *y, int y_off,
                           int n_tok, int rows, int n_in, size_t rb);
void ws_pool_run4(mh_ws *ws, mh_mv4_fn fn4, const void *blk,
                  const float *x, const float *x2, const float *x3, const float *x4,
                  float *y, float *y2, float *y3, float *y4,
                  int rows, int n_in, size_t rb);
void ws_pool_stop(mh_ws *ws);
/* Run fn(arg, i) for every i in [0, n) over the pool. For work that is not a
 * matvec, such as the attention of a prompt slice: it was one serial loop and
 * cost 21 s of a 35 s prefill on a 986 token prompt (BENCHMARK.md §9n). */
void ws_pool_map(mh_ws *ws, void (*fn)(void *arg, int i), void *arg, int n);

#endif
