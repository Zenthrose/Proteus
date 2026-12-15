/* ws_read.c - the raw read path: pread, O_DIRECT alignment, and the read slots
 * that let two chunks sit on the device while the kernel works. No cache policy
 * and no scheduling here. */
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include "core/core.h"
#include "model/ws_internal.h"

ssize_t ws_pread_full(int fd, void *dst, size_t n, uint64_t off)
{
    size_t done = 0;
    while (done < n) {
        ssize_t got = pread(fd, (char *)dst + done, n - done, (off_t)(off + done));
        if (got < 0) { if (errno == EINTR) continue; return -1; }
        if (got == 0) break;
        done += (size_t)got;
    }
    return (ssize_t)done;
}

/* O_DIRECT: read the aligned window that covers [off, off+n) straight into the
 * destination, then shift the bytes down. Every destination is a chunk buffer
 * with MH_WS_ALIGN bytes of slack, so the window always fits and no separate
 * bounce buffer is needed. */
static ssize_t read_direct(mh_ws *ws, uint64_t off, void *dst, size_t n)
{
    uint64_t start = off & ~(uint64_t)(MH_WS_ALIGN - 1);
    size_t lead = (size_t)(off - start);
    size_t total = ((lead + n + MH_WS_ALIGN - 1) / MH_WS_ALIGN) * MH_WS_ALIGN;
    int fits = total <= ws->chunk + MH_WS_ALIGN &&
               ((uintptr_t)dst & (MH_WS_ALIGN - 1)) == 0;
    if (lead == 0 && total == n && fits) return ws_pread_full(ws->fd, dst, n, off);
    if (fits) {
        if (ws_pread_full(ws->fd, dst, total, start) < (ssize_t)(lead + n)) return -1;
        if (lead) memmove(dst, (unsigned char *)dst + lead, n);
        return (ssize_t)n;
    }
    unsigned char *tmp = mh_alloc_aligned(total, MH_WS_ALIGN);
    if (!tmp) return -1;
    ssize_t got = ws_pread_full(ws->fd, tmp, total, start);
    if (got >= (ssize_t)(lead + n)) { memcpy(dst, tmp + lead, n); got = (ssize_t)n; }
    else got = -1;
    free(tmp);
    return got;
}

ssize_t ws_read_into(mh_ws *ws, uint64_t off, void *dst, size_t n)
{
    return ws->direct ? read_direct(ws, off, dst, n) : ws_pread_full(ws->fd, dst, n, off);
}

/* --- read slots ------------------------------------------------------------ */

/* one reader thread per slot: each takes a queued read and does it on its own
 * destination, so two preads are on the device at the same time */
static void *io_worker(void *arg)
{
    mh_ws *ws = (mh_ws *)arg;
    pthread_mutex_lock(&ws->io_mu);
    for (;;) {
        int j = -1;
        for (;;) {
            if (ws->io_quit) { pthread_mutex_unlock(&ws->io_mu); return NULL; }
            for (int i = 0; i < MH_IO_SLOTS; i++)
                if (ws->io[i].state == 1) { j = i; ws->io[i].state = 2; break; }
            if (j >= 0) break;
            pthread_cond_wait(&ws->io_cv, &ws->io_mu);
        }
        uint64_t off = ws->io[j].off;
        size_t n = ws->io[j].n;
        void *dst = ws->io[j].dst;
        pthread_mutex_unlock(&ws->io_mu);
        double t0 = mh_now();
        ssize_t got = ws_read_into(ws, off, dst, n);
        double dt = mh_now() - t0;
        pthread_mutex_lock(&ws->io_mu);
        ws->read_seconds += dt;
        ws->io[j].dt = dt;
        ws->io[j].err = got == (ssize_t)n ? 0 : -1;
        ws->io[j].state = got == (ssize_t)n ? 3 : 4;
        pthread_cond_broadcast(&ws->io_cv);
    }
}

int ws_io_start(mh_ws *ws)
{
    pthread_mutex_init(&ws->io_mu, NULL);
    pthread_cond_init(&ws->io_cv, NULL);
    if (!ws->stage || !ws->stage2 || !ws->stage3 || !ws->pre_buf[0] || !ws->pre_buf[1]) return -1;
    for (int i = 0; i < MH_IO_SLOTS; i++)
        if (pthread_create(&ws->io_tid[i], NULL, io_worker, ws) == 0) ws->io_workers++;
    if (ws->io_workers > 0) {
        ws->io_on = 1;
        ws->io_async = 1;
    }
    return ws->io_on ? 0 : -1;
}

void ws_io_stop(mh_ws *ws)
{
    ws->io_async = 0;
    if (!ws->io_on) return;
    pthread_mutex_lock(&ws->io_mu);
    ws->io_quit = 1;
    pthread_cond_broadcast(&ws->io_cv);
    pthread_mutex_unlock(&ws->io_mu);
    for (int i = 0; i < ws->io_workers; i++) pthread_join(ws->io_tid[i], NULL);
    pthread_cond_destroy(&ws->io_cv);
    pthread_mutex_destroy(&ws->io_mu);
    ws->io_on = 0;
    ws->io_workers = 0;
}

/* hand a read to a free slot; -1 means all slots are still busy */
int ws_io_issue(mh_ws *ws, uint64_t off, size_t n, void *dst)
{
    int j = -1;
    pthread_mutex_lock(&ws->io_mu);
    for (int i = 0; i < MH_IO_SLOTS; i++)
        if (ws->io[i].state == 0) { j = i; break; }
    if (j >= 0) {
        ws->io[j].off = off;
        ws->io[j].n = n;
        ws->io[j].dst = dst;
        ws->io[j].err = 0;
        ws->io[j].dt = 0.0;
        ws->io[j].state = 1;
        pthread_cond_broadcast(&ws->io_cv);
    }
    pthread_mutex_unlock(&ws->io_mu);
    return j;
}

int ws_io_wait(mh_ws *ws, int j, size_t *n_out, double *dt_out)
{
    double t0 = mh_now();
    pthread_mutex_lock(&ws->io_mu);
    while (ws->io[j].state == 1 || ws->io[j].state == 2)
        pthread_cond_wait(&ws->io_cv, &ws->io_mu);
    int err = ws->io[j].err;
    if (n_out) *n_out = ws->io[j].n;
    if (dt_out) *dt_out = ws->io[j].dt;
    ws->io[j].state = 0;
    pthread_mutex_unlock(&ws->io_mu);
    ws->wait_seconds += mh_now() - t0;
    return err;
}

/* A read that comes from the page cache is cheap, and overlapping it only
 * competes with the kernel for cores and memory. Above this rate the read is
 * taken on the caller's thread; below it the reader thread hides the disk. */
#define MH_IO_FAST (3.0e9)

void ws_io_rate_note(mh_ws *ws, size_t n, double dt)
{
    if (n == 0 || dt <= 0.0) return;
    double rate = (double)n / dt;
    ws->io_rate = ws->io_rate > 0.0 ? ws->io_rate * 0.7 + rate * 0.3 : rate;
    if (ws->io_rate > MH_IO_FAST * 1.2) ws->io_sync_now = 1;
    else if (ws->io_rate < MH_IO_FAST * 0.7) ws->io_sync_now = 0;
}

/* --- one piece of a tensor, through the cache when it is covered ---------- */

const void *ws_span(mh_ws *ws, uint64_t off, size_t n)
{
    if (n == 0) return NULL;
    const void *rp = ws_resident_ptr(ws, off, n);
    if (rp) {
        ws->bytes_read += n;
        ws->reads++;
        ws->bytes_ram += n;
        ws->ram_blocks++;
        ws->bytes_resident += n;
        ws->resident_blocks++;
        return rp;
    }
    int cache_slot = -1;
    if (ws->cache && n >= MH_CACHE_MIN_READ && n <= ws->chunk) {
        int hi = ws_cache_find(ws, off, n);
        if (hi < 0) {
            cache_slot = (int)ws_cache_home(ws, off);
            ws->cache_misses++;
        } else {
            cache_slot = hi;
            ws->cache_hits++;
            ws->bytes_read += n;
            ws->reads++;
            ws->bytes_ram += n;
            ws->ram_blocks++;
            ws->bytes_cache += n;
            ws->cache_blocks++;
            return ws->cache + (size_t)hi * (ws->chunk + MH_WS_ALIGN);
        }
    }
    /* the read lands in the slot itself, so a cached block is never copied */
    unsigned char *dst = cache_slot >= 0
        ? ws->cache + (size_t)cache_slot * (ws->chunk + MH_WS_ALIGN)
        : (unsigned char *)ws->stage;
    {
        double t0 = mh_now();
        ssize_t got = ws_read_into(ws, off, dst, n);
        double dt = mh_now() - t0;
        pthread_mutex_lock(&ws->io_mu);   /* the reader threads share this count */
        ws->read_seconds += dt;
        pthread_mutex_unlock(&ws->io_mu);
        if (got != (ssize_t)n) return NULL;
    }
    ws->bytes_read += n;
    ws->reads++;
    ws->bytes_disk += n;
    ws->disk_reads++;
    if (cache_slot >= 0) {
        ws->cache_key[cache_slot] = off + 1;
        ws->cache_len[cache_slot] = n;
        ws->cache_fill++;
    }
    return dst;
}

int ws_read(mh_ws *ws, uint64_t off, void *dst, size_t n)
{
    if (n == 0) return 0;
    const void *p = ws_span(ws, off, n);
    if (!p) return -1;
    if (p != dst) memcpy(dst, p, n);
    return 0;
}

void ws_set_overlap(mh_ws *ws, int on)
{
    ws->io_async = on && ws->io_on;
}

void ws_prefetch(mh_ws *ws, uint64_t off, size_t n)
{
#ifdef POSIX_FADV_WILLNEED
    if (!ws->direct && n)
        posix_fadvise(ws->fd, (off_t)off, (off_t)n, POSIX_FADV_WILLNEED);
#else
    (void)ws;
    (void)off;
    (void)n;
#endif
}

void ws_stats(const mh_ws *ws, uint64_t *bytes, uint64_t *reads)
{
    if (bytes) *bytes = ws->bytes_read;
    if (reads) *reads = ws->reads;
}

void ws_stats_io(const mh_ws *ws, uint64_t *disk_bytes, uint64_t *disk_reads,
                 uint64_t *ram_bytes, uint64_t *ram_blocks)
{
    if (disk_bytes) *disk_bytes = ws->bytes_disk;
    if (disk_reads) *disk_reads = ws->disk_reads;
    if (ram_bytes) *ram_bytes = ws->bytes_ram;
    if (ram_blocks) *ram_blocks = ws->ram_blocks;
}

void ws_stream_stats(const mh_ws *ws, mh_stream_stats *out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!ws) return;
    out->disk_bytes = ws->bytes_disk;
    out->disk_reads = ws->disk_reads;
    out->resident_bytes = ws->bytes_resident;
    out->resident_blocks = ws->resident_blocks;
    out->cache_bytes = ws->bytes_cache;
    out->cache_blocks = ws->cache_blocks;
    out->bytes_read = ws->bytes_read;
    out->reads = ws->reads;
    out->read_s = ws->read_seconds;
    out->wait_s = ws->wait_seconds;
    out->compute_s = ws->compute_seconds;
    out->held_resident = ws->resident_bytes + ws->seg_bytes + ws->hot_bytes;
    out->held_hot = ws->hot_bytes;
    out->hot_budget = ws->hot_budget;
    out->held_cache = ws->cache_bytes;
    out->adapt_entries = ws->adapt_n;
    out->resident_segments = ws->n_seg - ws->adapt_segments;
    out->adaptive_segments = ws->adapt_segments;
    out->hot_segments = ws->n_seg;
    out->adapt_promoted = ws->adapt_promoted;
    out->adapt_demoted = ws->adapt_demoted;
}
