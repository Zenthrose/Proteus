/* ws_open.c - open and close policy: which read path to use, how big the block
 * cache may be, and the one fixed set of buffers the store owns. */
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/core.h"
#include "core/memplan.h"
#include "model/ws_internal.h"

/* the whole file in one go: the buffer is already aligned, so O_DIRECT works.
 * An O_DIRECT read needs a length on the block size, and a weight file is
 * rarely a whole number of blocks: the tail goes through one aligned bounce
 * read. Without that the tail read failed with EINVAL and the whole file fell
 * back to streaming (measured: resident 833 MiB, RSS 951.7 MiB against
 * 118.6 MiB once the read worked). */
static int load_all(mh_ws *ws, size_t n)
{
    size_t aligned = n;
    if (ws->direct && n % MH_WS_ALIGN) aligned = n / MH_WS_ALIGN * MH_WS_ALIGN;
    size_t done = 0;
    while (done < aligned) {
        ssize_t got = pread(ws->fd, ws->resident + done, aligned - done, (off_t)done);
        if (got <= 0) return -1;
        done += (size_t)got;
    }
    if (done == n) return 0;
    unsigned char *tmp = mh_alloc_aligned(MH_WS_ALIGN, MH_WS_ALIGN);
    if (!tmp) return -1;
    /* the last block starts at `done`; the file may end inside it, so a short
     * read is the tail and not an error */
    const ssize_t got = pread(ws->fd, tmp, MH_WS_ALIGN, (off_t)done);
    int rc = -1;
    if (got > 0 && (size_t)got >= n - done) {
        memcpy(ws->resident + done, tmp, n - done);
        rc = 0;
    }
    free(tmp);
    return rc;
}

int mh_ws_no_resident = 0;

/* How much of the file the kernel already holds, taken before this run reads a
 * byte of it: one mincore call over a read-only map, one byte of answer per
 * page. Nothing is read and nothing is evicted, so a bench row can say whether
 * the disk or the memory held the weights when the clock started. */
static void note_cache_state(mh_ws *ws, size_t file_bytes)
{
    ws->file_bytes = file_bytes;
    ws->cached_bytes = 0;
    if (!file_bytes || ws->fd < 0) return;
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return;
    const size_t pages = (file_bytes + (size_t)ps - 1) / (size_t)ps;
    unsigned char *vec = malloc(pages);
    if (!vec) return;
    void *map = mmap(NULL, file_bytes, PROT_READ, MAP_SHARED, ws->fd, 0);
    if (map == MAP_FAILED) { free(vec); return; }
    if (mincore(map, file_bytes, vec) == 0) {
        size_t in = 0;
        for (size_t i = 0; i < pages; i++) if (vec[i] & 1) in++;
        ws->cached_bytes = in * (size_t)ps;
        if (ws->cached_bytes > file_bytes) ws->cached_bytes = file_bytes;
    }
    munmap(map, file_bytes);
    free(vec);
}

int ws_resident_fits(size_t file_bytes, size_t spare_bytes)
{
    return spare_bytes > 0 && file_bytes <= spare_bytes;
}

static int ws_open_ex(mh_ws *ws, const char *path, size_t chunk, int direct,
                      size_t cache_bytes, int second, int routed)
{
    memset(ws, 0, sizeof *ws);
    snprintf(ws->path, sizeof ws->path, "%s", path);
    int flags = O_RDONLY | O_CLOEXEC;
    if (direct > 0) flags |= O_DIRECT;
    ws->fd = open(path, flags);
    if (ws->fd < 0 && direct > 0) {
        ws->fd = open(path, O_RDONLY | O_CLOEXEC);
        direct = 0;
    }
    if (ws->fd < 0) return -1;
    ws->direct = direct > 0;   /* -1 means pick from the file size below */
    ws->chunk = chunk ? chunk : (16u << 20);
    ws->chunk = (ws->chunk + MH_WS_ALIGN - 1) / MH_WS_ALIGN * MH_WS_ALIGN;
    const size_t bsz = ws->chunk + MH_WS_ALIGN;   /* slack for an unaligned read */
    ws->stage = mh_alloc_aligned(bsz, MH_WS_ALIGN);   /* chunk c: computing */
    ws->stage2 = mh_alloc_aligned(bsz, MH_WS_ALIGN);  /* chunk c+1: on the device */
    ws->stage3 = mh_alloc_aligned(bsz, MH_WS_ALIGN);  /* chunk c+2: on the device */
    ws->pre_buf[0] = mh_alloc_aligned(bsz, MH_WS_ALIGN); /* next tensor's first chunk */
    ws->pre_buf[1] = mh_alloc_aligned(bsz, MH_WS_ALIGN); /* and the one after that */

    struct stat st;
    memset(&st, 0, sizeof st);
    size_t file_bytes = 0;
    if (fstat(ws->fd, &st) == 0 && st.st_size > 0) file_bytes = (size_t)st.st_size;
    note_cache_state(ws, file_bytes);

    /* One memory plan serves the whole engine: the resident copy of the weights,
     * the block cache and the k/v cache all come out of one total. A second
     * file adds to the resident share and takes no block cache. */
    if (second) cache_bytes = 0;
    if (file_bytes) {
        size_t take = 0;
        if (!mh_ws_no_resident)
            take = second ? mh_mem_plan_take_resident_more(file_bytes)
                          : mh_mem_plan_take_resident(file_bytes);
        if (take) {
            /* read it once, then serve every block from memory. Re-reading a
             * file that already fits is the cost this engine exists to avoid. */
            ws->io_sync_now = 1;
            ws->resident = mh_alloc_aligned(take, MH_WS_ALIGN);
            if (ws->resident && load_all(ws, take) != 0) {
                free(ws->resident);
                ws->resident = NULL;
            }
            if (ws->resident) ws->resident_bytes = take;
        }
        /* Pick the read path when the caller gave none. A file that fits in the
         * memory free now is read through the page cache: the kernel keeps it
         * at DRAM rate and it costs no RSS of ours (Kimi: 1.17 against 0.95
         * tok/s). A file that does not fit would push the cache out and lose its
         * read-ahead, so it goes through O_DIRECT instead (14B: 0.16 against
         * 0.25 tok/s through the cache). */
        if (direct < 0 && !ws->resident) {
            /* Current free memory alone is not enough to decide this: the page
             * cache counts as available, so one warm file makes the next one
             * look small. A file also has to fit the machine with a 3 GiB
             * margin, which is what keeps a 13 GiB file on O_DIRECT even when
             * free memory looks large because of an earlier model. */
            size_t ram = (size_t)mh_total_ram();   /* bytes */
            const size_t margin = (size_t)3 << 30;
            size_t room = mh_mem_plan_room();
            /* Only a routed model gains: it reads 6 of 64 experts per token, so
             * its per-token set is smaller than the file and the cache can keep
             * it. A dense model reads its whole file every token and would push
             * the cache out; measured 14B: 0.25 against 0.16 tok/s. */
            int cache_holds = routed && ram > margin && file_bytes <= ram - margin &&
                              file_bytes <= room;
            if (!cache_holds) {
                int fd2 = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
                if (fd2 >= 0) {
                    close(ws->fd);
                    ws->fd = fd2;
                    ws->direct = 1;
                }
            }
        }
    }

    if (!second && (!cache_bytes || ws->resident)) mh_mem_plan_take_block(0, 0);
    if (cache_bytes && !ws->resident) {   /* a resident file needs no cache */
        size_t cb = mh_mem_plan_take_block(file_bytes, cache_bytes);
        size_t slots = cb / ws->chunk;
        if (slots > 4096) slots = 4096;
        if (slots >= 2) {
            /* lazy: a slot is committed by its first read, so a large cache costs
             * nothing until it is used. The mapping is page aligned, which is the
             * alignment O_DIRECT asks for. */
            ws->cache = mh_alloc_lazy(slots * bsz);
            ws->cache_key = mh_alloc(sizeof(uint64_t) * slots);
            ws->cache_len = mh_alloc(sizeof(size_t) * slots);
            if (ws->cache && ws->cache_key && ws->cache_len) {
                size_t bytes = slots * bsz;
                for (size_t i = 0; i < slots; i++) { ws->cache_key[i] = 0; ws->cache_len[i] = 0; }
                ws->cache_slots = slots;
                ws->cache_bytes = slots * ws->chunk;
                ws->cache_map_bytes = bytes;
            } else {
                mh_free_lazy(ws->cache, slots * bsz);
                free(ws->cache_key); free(ws->cache_len);
                ws->cache = NULL; ws->cache_key = NULL; ws->cache_len = NULL;
            }
        }
    }
    /* A missing buffer is fatal: ws_block_prep would read into NULL. No reader
     * thread is not: every read then runs inline, which is slower and correct. */
    if (!ws->stage || !ws->stage2 || !ws->stage3 || !ws->pre_buf[0] || !ws->pre_buf[1])
        return -1;
    ws_io_start(ws);
    return 0;
}

int ws_open_model(mh_ws *ws, const char *path, size_t chunk, int direct,
                  size_t cache_bytes, int routed)
{
    return ws_open_ex(ws, path, chunk, direct, cache_bytes, 0, routed);
}

int ws_open(mh_ws *ws, const char *path, size_t chunk, int direct, size_t cache_bytes)
{
    return ws_open_ex(ws, path, chunk, direct, cache_bytes, 0, 1);
}

int ws_open_second(mh_ws *ws, const char *path, size_t chunk)
{
    return ws_open_ex(ws, path, chunk, -1, 0, 1, 0);
}

/* 1 when every block comes from the file as the run goes */
int ws_streams(const mh_ws *ws)
{
    return ws && !ws->resident;
}

void ws_close(mh_ws *ws)
{
    ws_pool_stop(ws);
    ws_io_stop(ws);
    if (ws->fd >= 0) close(ws->fd);
    free(ws->stage);
    free(ws->stage2);
    free(ws->stage3);
    free(ws->pre_buf[0]);
    free(ws->pre_buf[1]);
    free(ws->resident);
    for (int i = 0; i < ws->rep8_n; i++) mh_i8_repack_free(ws->rep8[i].rep);
    free(ws->rep8);
    mh_free_lazy(ws->cache, ws->cache_map_bytes);
    free(ws->cache_key);
    free(ws->cache_len);
    memset(ws, 0, sizeof *ws);
    ws->fd = -1;
}

size_t ws_default_cache(void)
{
    /* the plan sets the block cache: it is the share left after the resident
     * copy of the weights, within one total that the k/v cache also uses */
    return MH_MEM_PLAN_AUTO;
}

/* Read speed of the disk that holds the model, in MiB/s: one 4 MiB read, with
 * O_DIRECT when the file system takes it. 0 means it could not be measured, and
 * then the fast-disk rule stays in place. */
static int disk_mb_s(const char *path)
{
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    /* Best of three: the first read can be a cold one, and one slow sample would
     * move a routed file from the 2 MiB rule to the 8 MiB one. */
    const size_t n = 4u << 20;
    void *buf = mh_alloc_aligned(n, MH_WS_ALIGN);
    if (!buf) { close(fd); return 0; }
    int best = 0;
    for (int i = 0; i < 3; i++) {
        const double t0 = mh_now();
        const ssize_t got = pread(fd, buf, n, (off_t)((size_t)i * n));
        const double dt = mh_now() - t0;
        if (got != (ssize_t)n || dt <= 0.0) continue;
        const int mb = (int)(4.0 / dt);
        if (mb > best) best = mb;
    }
    free(buf);
    close(fd);
    return best;
}

/* The chunk to use when the user gives none. A fast disk keeps the measured
 * rule: 2 MiB for a routed file, 16 MiB for a dense one. A routed file on a
 * disk under 300 MB/s gets 8 MiB, because a seek there costs more than the
 * cache hits a smaller chunk wins. That slow-disk value is a reasoned guess,
 * not a measurement: this machine has one NVMe disk, and the probe picks the
 * measured rule on it. */
size_t ws_pick_chunk(const char *path, const mh_gguf *g, int *mb_s_out)
{
    const int routed = g && g->n_expert > 0;
    const int mb = path ? disk_mb_s(path) : 0;
    if (mb_s_out) *mb_s_out = mb;
    if (routed && mb > 0 && mb < 300) return 8u << 20;
    return routed ? (2u << 20) : (16u << 20);
}
