/* ws_block.c - one block of weights at a time: the cache window, the lookahead
 * that reads a tensor's first chunk early, and the settle that waits for a
 * read. Nothing here knows about matvecs or threads. */
#include "core/core.h"
#include "model/ws_internal.h"

/* give up one cache lookahead: its block is read again when it is wanted */
static void cw_drop(mh_ws *ws, int k)
{
    size_t n = 0;
    double dt = 0.0;
    if (ws->cw[k].job >= 0) ws_io_wait(ws, ws->cw[k].job, &n, &dt);
    ws_io_rate_note(ws, n, dt);
    ws->cw[k].valid = 0;
    ws->cw[k].job = -1;
}

static int cw_pending_slot(const mh_ws *ws, size_t slot)
{
    for (int k = 0; k < MH_WS_CW_SLOTS; k++)
        if (ws->cw[k].valid && ws->cw[k].slot == slot) return k;
    return -1;
}

static void adapt_sweep(mh_ws *ws);

/* a cache slot that a prepared, unsettled block holds */
static int pend_has(const mh_ws *ws, size_t slot)
{
    for (int i = 0; i < 4; i++)
        if (ws->pend_slot[i] == (int)slot + 1) return 1;
    return 0;
}

static void pend_add(mh_ws *ws, size_t slot)
{
    if (pend_has(ws, slot)) return;
    for (int i = 0; i < 4; i++)
        if (!ws->pend_slot[i]) { ws->pend_slot[i] = (int)slot + 1; return; }
}

static void pend_drop(mh_ws *ws, size_t slot)
{
    for (int i = 0; i < 4; i++)
        if (ws->pend_slot[i] == (int)slot + 1) ws->pend_slot[i] = 0;
}

void ws_pend_clear(mh_ws *ws)
{
    for (int i = 0; i < 4; i++) ws->pend_slot[i] = 0;
}

/* a lookahead slot is free when it holds nothing and nothing computes from it */
static int pre_free(const mh_ws *ws, int s)
{
    return !ws->pre[s].valid && !ws->pre[s].busy;
}

/* start one early read into a free slot; 0 when every slot or read is busy */
static int pre_issue(mh_ws *ws, uint64_t off, size_t n)
{
    for (int s = 0; s < 2; s++) {
        if (!pre_free(ws, s)) continue;
        int j = ws_io_issue(ws, off, n, ws->pre_buf[s]);
        if (j < 0) return 0;   /* no free read slot now: keep it for later */
        ws->pre[s].valid = 1;
        ws->pre[s].job = j;
        ws->pre[s].off = off;
        ws->pre[s].n = n;
        ws->bytes_read += n;   /* counted here, the block adds nothing */
        ws->reads++;
        ws->bytes_disk += n;   /* an early read is still a disk read */
        ws->disk_reads++;
        return 1;
    }
    return 0;
}

/* issue recorded requests into lookahead buffers, in request order, while one
 * is free. This lets the forward pass name the next layer and the next tensor
 * before the current one has finished. */
void ws_warm_pump(mh_ws *ws)
{
    if (!ws->io_on || !ws->io_async || ws->io_sync_now) {
        ws->req.valid = 0;
        ws->wq_n = 0;
        return;
    }
    if (ws->req.valid) {
        if (!pre_issue(ws, ws->req.off, ws->req.n)) return;
        ws->req.valid = 0;
    }
    while (ws->wq_n > 0) {
        if (!pre_issue(ws, ws->wq[0].off, ws->wq[0].n)) break;
        for (int i = 1; i < ws->wq_n; i++) ws->wq[i - 1] = ws->wq[i];
        ws->wq_n--;
    }
}

void ws_warm_flush(mh_ws *ws)
{
    for (int k = 0; k < MH_WS_CW_SLOTS; k++) cw_drop(ws, k);
    for (int s = 0; s < 2; s++) {
        if (!ws->pre[s].valid) continue;
        size_t n = 0;
        double dt = 0.0;
        ws_io_wait(ws, ws->pre[s].job, &n, &dt);
        ws_io_rate_note(ws, n, dt);
        ws->pre[s].valid = 0;
        ws->pre[s].job = -1;
    }
    ws->req.valid = 0;
    ws->wq_n = 0;
    /* one pass is over: the adaptive layer ages segments it did not see */
    ws->adapt_epoch++;
    ws->adapt_pass_bytes = 0;
    adapt_sweep(ws);
}

/* --- keyed cache policy ---------------------------------------------------
 * The old cache only covered offsets below cache_bytes, so on a file larger
 * than the cache the tail could never stay. A block now maps to a slot by its
 * chunk position modulo the slot count, and every slot is searched by exact
 * (offset, length) key. This keeps a hot working set (routed experts, for one)
 * anywhere in the file, while the direct home rule still gives the small test
 * cache deterministic slots. */
size_t ws_cache_home(const mh_ws *ws, uint64_t off)
{
    if (!ws || !ws->cache_slots) return 0;
    return (size_t)((off / ws->chunk) % ws->cache_slots);
}

int ws_cache_find(const mh_ws *ws, uint64_t off, size_t n)
{
    if (!ws || !ws->cache || !ws->cache_slots) return -1;
    for (size_t i = 0; i < ws->cache_slots; i++)
        if (ws->cache_key[i] == off + 1 && ws->cache_len[i] == n) return (int)i;
    return -1;
}

size_t ws_cache_claim(mh_ws *ws, uint64_t off, size_t n)
{
    (void)n;
    if (!ws || !ws->cache || !ws->cache_slots) return (size_t)-1;
    size_t i = ws_cache_home(ws, off);
    if (pend_has(ws, i)) return (size_t)-1;   /* a prepared block owns it */
    int other = cw_pending_slot(ws, i);
    if (other >= 0) cw_drop(ws, other);
    ws->cache_key[i] = 0;
    ws->cache_len[i] = 0;
    return i;
}

/* --- hot routed-expert slices ---------------------------------------------
 * The static resident arena holds the tensors that run every token. A routed
 * expert is used only when the router picks it, so a slice is copied into the
 * hot budget after it is seen twice; the LRU set keeps the specialists that
 * repeat and drops the rest. */
static size_t hot_need(size_t n)
{
    return (n + MH_WS_ALIGN - 1) / MH_WS_ALIGN * MH_WS_ALIGN + MH_WS_ALIGN;
}

/* Forget the adaptive feedback state for an evicted segment, so it must show
 * two fresh uses and a stall before it can be promoted again. */
static void adapt_evicted(mh_ws *ws, uint64_t off, size_t n)
{
    for (int i = 0; i < ws->adapt_n; i++) {
        if (ws->adapt[i].off == off && ws->adapt[i].n == n) {
            ws->adapt[i].promoted = 0;
            ws->adapt[i].hits = 0;
            ws->adapt[i].wait_s = 0.0;
            break;
        }
    }
}

void ws_hot_release_one(mh_ws *ws, size_t need)
{
    (void)need;
    if (!ws) return;
    int victim = -1;
    uint64_t oldest = ~(uint64_t)0;
    for (int i = 0; i < ws->n_seg; i++) {
        if (!ws->seg[i].hot) continue;
        if (ws->seg[i].stamp < oldest) { oldest = ws->seg[i].stamp; victim = i; }
    }
    if (victim < 0) return;
    struct mh_ws_seg s = ws->seg[victim];
    const size_t used = hot_need(s.n) <= ws->hot_bytes ? hot_need(s.n) : ws->hot_bytes;
    if (s.adaptive) {
        adapt_evicted(ws, s.off, s.n);
        if (ws->adapt_segments > 0) ws->adapt_segments--;
    }
    free(s.ptr);
    ws->hot_bytes -= used;
    ws->seg[victim] = ws->seg[--ws->n_seg];
}

/* Demote promoted whole tensors that no forward pass has touched for eight
 * passes. Expert slices keep their own LRU rule in ws_hot_release_one. */
static void adapt_sweep(mh_ws *ws)
{
    if (!ws || ws->adapt_epoch < 9) return;
    const uint64_t stale = ws->adapt_epoch - 8;
    for (int i = 0; i < ws->n_seg; ) {
        struct mh_ws_seg *s = &ws->seg[i];
        if (!s->adaptive || s->epoch >= stale) { i++; continue; }
        struct mh_ws_seg v = *s;
        const size_t used = hot_need(v.n) <= ws->hot_bytes ? hot_need(v.n) : ws->hot_bytes;
        adapt_evicted(ws, v.off, v.n);
        free(v.ptr);
        ws->hot_bytes -= used;
        if (ws->adapt_segments > 0) ws->adapt_segments--;
        ws->adapt_demoted++;
        ws->seg[i] = ws->seg[--ws->n_seg];
    }
}

/* Feedback-driven selective residency for streamed tensors that the static
 * priority list could not fit. A tensor is promoted only after two uses and
 * only when the observed disk wait is real; a page-cache hit with no wait is
 * already fast and stays streamed. */
void ws_adapt_note(mh_ws *ws, const mh_tensor *t, double wait_s)
{
    if (!ws || !t || !ws->hot_budget || ws->resident || !t->nbytes) return;
    if (wait_s < 0.0) wait_s = 0.0;
    for (int i = 0; i < ws->n_seg; i++) {
        struct mh_ws_seg *s = &ws->seg[i];
        if (t->offset >= s->off && t->offset - s->off <= s->n &&
            t->nbytes <= s->n - (size_t)(t->offset - s->off)) {
            s->stamp = ++ws->hot_clock;
            s->epoch = ws->adapt_epoch;
            return;
        }
    }
    int at = -1;
    for (int i = 0; i < ws->adapt_n; i++)
        if (ws->adapt[i].off == t->offset && ws->adapt[i].n == t->nbytes) { at = i; break; }
    if (at < 0) {
        if (ws->adapt_n < ws->adapt_cap) at = ws->adapt_n++;
        else if (ws->adapt_cap > 0) {
            at = 0;
            for (int i = 1; i < ws->adapt_n; i++)
                if (ws->adapt[i].hits < ws->adapt[at].hits ||
                    (ws->adapt[i].hits == ws->adapt[at].hits &&
                     ws->adapt[i].last < ws->adapt[at].last)) at = i;
        } else {
            /* Room for every dense tensor of a large model: a smaller table
             * thrashes on the sequential layer scan and never sees a reuse. */
            int cap = 1024;
            void *p = realloc(ws->adapt, (size_t)cap * sizeof *ws->adapt);
            if (!p) return;
            ws->adapt = p;
            ws->adapt_cap = cap;
            ws->adapt_n = 1;
            at = 0;
        }
        if (!ws->adapt) return;
        ws->adapt[at].off = t->offset;
        ws->adapt[at].n = t->nbytes;
        ws->adapt[at].hits = 0;
        ws->adapt[at].promoted = 0;
        ws->adapt[at].last = 0;
        ws->adapt[at].wait_s = 0.0;
    }
    if (ws->adapt[at].hits < 0xffffu) ws->adapt[at].hits++;
    ws->adapt[at].last = ++ws->hot_clock;
    ws->adapt[at].wait_s += wait_s;
    if (ws->adapt[at].promoted || ws->adapt[at].hits < 2 ||
        ws->adapt[at].wait_s < 0.002) return;
    /* Do not copy a large batch of tensors in one token: at most 128 MiB of
     * promotions per forward pass, so the stall is spread over a few tokens. */
    if (ws->adapt_pass_bytes + t->nbytes > ((size_t)128 << 20)) return;
    const size_t need = hot_need(t->nbytes);
    if (need > ws->hot_budget || ws->hot_bytes + need > ws->hot_budget) return;
    unsigned char *buf = mh_alloc_aligned(t->nbytes + MH_WS_ALIGN, MH_WS_ALIGN);
    if (!buf) return;
    if (ws_load_range(ws, t->offset, buf, t->nbytes) != 0) { free(buf); return; }
    if (ws->n_seg == ws->cap_seg) {
        int cap = ws->cap_seg ? ws->cap_seg * 2 : 16;
        void *p = realloc(ws->seg, (size_t)cap * sizeof *ws->seg);
        if (!p) { free(buf); return; }
        ws->seg = p;
        ws->cap_seg = cap;
    }
    struct mh_ws_seg *s = &ws->seg[ws->n_seg++];
    s->off = t->offset;
    s->n = t->nbytes;
    s->ptr = buf;
    s->hot = 1;
    s->adaptive = 1;
    s->stamp = ++ws->hot_clock;
    s->epoch = ws->adapt_epoch;
    ws->hot_bytes += need;
    ws->adapt_pass_bytes += t->nbytes;
    ws->adapt_segments++;
    ws->adapt_promoted++;
    ws->adapt[at].promoted = 1;
    ws->adapt[at].hits = 0;
    ws->adapt[at].wait_s = 0.0;
}

void ws_hot_touch(mh_ws *ws, uint64_t off, size_t n)
{
    if (!ws || !ws->hot_budget || !n) return;
    for (int i = 0; i < ws->n_seg; i++) {
        struct mh_ws_seg *s = &ws->seg[i];
        if (!s->hot) continue;
        if (off >= s->off && off - s->off <= s->n && n <= s->n - (size_t)(off - s->off)) {
            s->stamp = ++ws->hot_clock;
            s->epoch = ws->adapt_epoch;
            return;
        }
    }
    int seen = -1;
    for (int i = 0; i < ws->hot_seen_n; i++)
        if (ws->hot_seen[i].off == off && ws->hot_seen[i].n == n) { seen = i; break; }
    if (seen < 0) {
        if (ws->hot_seen_n < (int)(sizeof ws->hot_seen / sizeof ws->hot_seen[0]))
            seen = ws->hot_seen_n++;
        else {
            int victim = 0;
            for (int i = 1; i < ws->hot_seen_n; i++)
                if (ws->hot_seen[i].hits < ws->hot_seen[victim].hits ||
                    (ws->hot_seen[i].hits == ws->hot_seen[victim].hits &&
                     ws->hot_seen[i].last < ws->hot_seen[victim].last)) victim = i;
            seen = victim;
        }
        ws->hot_seen[seen].off = off;
        ws->hot_seen[seen].n = n;
        ws->hot_seen[seen].hits = 0;
        ws->hot_seen[seen].last = 0;
    }
    ws->hot_seen[seen].last = ++ws->hot_clock;
    if (ws->hot_seen[seen].hits < 255) ws->hot_seen[seen].hits++;
    if (ws->hot_seen[seen].hits < 2) return;

    const size_t need = hot_need(n);
    if (need > ws->hot_budget) return;
    while (ws->hot_bytes + need > ws->hot_budget) {
        size_t segs0 = (size_t)ws->n_seg;
        ws_hot_release_one(ws, need);
        if ((size_t)ws->n_seg == segs0) return;
    }
    if (ws->n_seg == ws->cap_seg) {
        const int cap = ws->cap_seg ? ws->cap_seg * 2 : 16;
        void *p = realloc(ws->seg, (size_t)cap * sizeof *ws->seg);
        if (!p) return;
        ws->seg = p;
        ws->cap_seg = cap;
    }
    unsigned char *buf = mh_alloc_aligned(n + MH_WS_ALIGN, MH_WS_ALIGN);
    if (!buf) return;
    if (ws_load_range(ws, off, buf, n) != 0) { free(buf); return; }
    struct mh_ws_seg *s = &ws->seg[ws->n_seg++];
    s->off = off;
    s->n = n;
    s->ptr = buf;
    s->hot = 1;
    s->adaptive = 0;
    s->stamp = ++ws->hot_clock;
    s->epoch = ws->adapt_epoch;
    ws->hot_bytes += need;
}

void ws_warm(mh_ws *ws, const mh_tensor *t)
{
    ws_warm_rows(ws, t, 0);
}

void ws_warm_rows(mh_ws *ws, const mh_tensor *t, int row0)
{
    if (ws_resident_ptr(ws, t->offset + (uint64_t)(row0 > 0 ? row0 : 0) *
                        mh_type_row_bytes(t->type, (int)t->ne[0]), 1)) return;
    if (!ws->io_on || !ws->io_async || ws->io_sync_now) return;
    const int n_in = (int)t->ne[0], n_out = (int)t->ne[1];
    size_t rb = mh_type_row_bytes(t->type, n_in);
    if (!rb || n_out <= 0) return;
    size_t rows = ws->chunk / rb;
    if (rows < 1) rows = 1;
    if (rows > (size_t)n_out) rows = (size_t)n_out;
    size_t n = rows * rb;
    uint64_t off = t->offset + (uint64_t)(row0 > 0 ? row0 : 0) * rb;
    /* A cache block is read early into its own slot, anywhere in the file,
     * so it costs no staging buffer and still lands before its matvec. */
    if (ws->cache && ws->cache_slots && n >= MH_CACHE_MIN_READ && n <= ws->chunk) {
        if (ws_cache_find(ws, off, n) >= 0) return;  /* there */
        size_t i = ws_cache_home(ws, off);
        if (pend_has(ws, i)) return;   /* a matvec block is already on its way */
        for (int j = 0; j < MH_WS_CW_SLOTS; j++)
            if (ws->cw[j].valid && ws->cw[j].off == off) return;   /* already warm */
        int k = -1;
        for (int j = 0; j < MH_WS_CW_SLOTS; j++)
            if (!ws->cw[j].valid && k < 0) k = j;
        if (k < 0) { cw_drop(ws, 0); k = 0; }   /* all taken: give up the oldest */
        /* two reads must never share one cache slot */
        {
            int other = cw_pending_slot(ws, i);
            if (other >= 0 && other != k) cw_drop(ws, other);
        }
        int jj = ws_io_issue(ws, off, n, ws->cache + i * (ws->chunk + MH_WS_ALIGN));
        if (jj < 0) return;
        /* the read overwrites whatever this slot held */
        ws->cache_key[i] = 0;
        ws->cache_len[i] = 0;
        ws->cw[k].valid = 1;
        ws->cw[k].job = jj;
        ws->cw[k].off = off;
        ws->cw[k].n = n;
        ws->cw[k].slot = i;
        ws->bytes_read += n;   /* counted here, the block adds nothing */
        ws->reads++;
        ws->bytes_disk += n;
        ws->disk_reads++;
        return;
    }
    for (int s = 0; s < 2; s++)
        if (ws->pre[s].off == off && (ws->pre[s].valid || ws->pre[s].busy)) return;
    if (ws->req.valid && ws->req.off == off) return;
    for (int i = 0; i < ws->wq_n; i++)
        if (ws->wq[i].off == off && ws->wq[i].n == n) return;
    /* Enqueue and let the pump fill a free lookahead buffer, so several
     * cross-layer requests can wait in order. */
    if (ws->wq_n < (int)(sizeof ws->wq / sizeof ws->wq[0])) {
        ws->wq[ws->wq_n].off = off;
        ws->wq[ws->wq_n].n = n;
        ws->wq_n++;
    }
    ws_warm_pump(ws);
}

/* Queue one chunk into its cache slot before its matvec asks for it. The
 * prefill path calls this several chunks ahead, so the disk queue keeps more
 * sequential work in flight without adding staging buffers. It never evicts
 * another lookahead to make room: if every slot is busy the chunk waits. */
void ws_prefetch_chunk(mh_ws *ws, uint64_t off, size_t n,
                       const int *skip_slots, int n_skip)
{
    if (!ws || !ws->cache || ws->cache_slots < 8) return;
    if (!ws->io_on || !ws->io_async || ws->io_sync_now) return;
    if (n < MH_CACHE_MIN_READ || n > ws->chunk) return;
    if (ws_resident_ptr(ws, off, 1)) return;
    if (ws_cache_find(ws, off, n) >= 0) return;
    size_t i = ws_cache_home(ws, off);
    if (pend_has(ws, i) || cw_pending_slot(ws, i) >= 0) return;
    for (int s = 0; s < n_skip; s++)
        if (skip_slots && skip_slots[s] >= 0 && (size_t)skip_slots[s] == i) return;
    for (int k = 0; k < MH_WS_CW_SLOTS; k++)
        if (ws->cw[k].valid && ws->cw[k].off == off && ws->cw[k].n == n) return;
    int k = -1;
    for (int j = 0; j < MH_WS_CW_SLOTS; j++)
        if (!ws->cw[j].valid && k < 0) k = j;
    if (k < 0) return;
    int jj = ws_io_issue(ws, off, n, ws->cache + i * (ws->chunk + MH_WS_ALIGN));
    if (jj < 0) return;
    ws->cache_key[i] = 0;
    ws->cache_len[i] = 0;
    ws->cw[k].valid = 1;
    ws->cw[k].job = jj;
    ws->cw[k].off = off;
    ws->cw[k].n = n;
    ws->cw[k].slot = i;
    ws->bytes_read += n;
    ws->reads++;
    ws->bytes_disk += n;
    ws->disk_reads++;
}

ws_block ws_block_prep(mh_ws *ws, uint64_t off, size_t n, int buf)
{
    ws_block b = { NULL, -1, 0, -1, off, n };
    const void *rp = ws_resident_ptr(ws, off, n);
    if (rp) {
        b.ptr = rp;   /* already in ram: nothing to wait for */
        b.hit = 1;
        ws->bytes_read += n;
        ws->reads++;
        ws->bytes_ram += n;
        ws->ram_blocks++;
        ws->bytes_resident += n;
        ws->resident_blocks++;
        return b;
    }
    for (int s = 0; s < 2; s++) {
        if (!ws->pre[s].valid || off != ws->pre[s].off || n != ws->pre[s].n) continue;
        size_t pn = 0;
        double pdt = 0.0;
        int err = ws_io_wait(ws, ws->pre[s].job, &pn, &pdt);
        ws_io_rate_note(ws, pn, pdt);
        ws->pre[s].valid = 0;
        ws->pre[s].job = -1;
        if (err != 0) { b.ptr = NULL; return b; }
        b.ptr = ws->pre_buf[s];
        b.hit = 1;    /* already counted when the lookahead was issued */
        ws->pre[s].busy = 1;
        return b;
    }
    for (int k = 0; k < MH_WS_CW_SLOTS; k++) {
        if (!ws->cw[k].valid || off != ws->cw[k].off || n != ws->cw[k].n) continue;
        /* Hand the still-running lookahead to this block instead of waiting
         * now: the caller settles it when the chunk is actually needed, so
         * the chunks ahead stay in flight while the kernel works. */
        size_t i = ws->cw[k].slot;
        b.ptr = ws->cache + i * (ws->chunk + MH_WS_ALIGN);
        b.job = ws->cw[k].job;
        b.hit = 1;    /* bytes already counted when the read was issued */
        b.slot = (int)i;
        ws->cw[k].valid = 0;
        ws->cw[k].job = -1;
        ws->cache_key[i] = off + 1;
        ws->cache_len[i] = n;
        ws->cache_fill++;
        return b;
    }
    if (ws->cache && ws->cache_slots && n >= MH_CACHE_MIN_READ && n <= ws->chunk) {
        int hi = ws_cache_find(ws, off, n);
        if (hi >= 0) {
            ws->cache_hits++;
            ws->bytes_read += n;
            ws->reads++;
            ws->bytes_ram += n;
            ws->ram_blocks++;
            ws->bytes_cache += n;
            ws->cache_blocks++;
            b.ptr = ws->cache + (size_t)hi * (ws->chunk + MH_WS_ALIGN);
            b.hit = 1;   /* already counted here */
            return b;
        }
        ws->cache_misses++;
        size_t i = ws_cache_claim(ws, off, n);
        if (i == (size_t)-1) {
            /* a prepared block that no settle has claimed owns the home slot:
             * never read over it, and use a staging buffer instead */
            b.ptr = buf == 1 ? ws->stage2 : (buf == 2 ? ws->stage3 : ws->stage);
        } else {
            b.slot = (int)i;
            b.ptr = ws->cache + i * (ws->chunk + MH_WS_ALIGN);
            pend_add(ws, i);
        }
    } else {
        b.ptr = buf == 1 ? ws->stage2 : (buf == 2 ? ws->stage3 : ws->stage);
    }
    if (ws->io_on && ws->io_async && !ws->io_sync_now) {
        int j = ws_io_issue(ws, off, n, (void *)b.ptr);
        if (j >= 0) { b.job = j; return b; }
    }
    {
        double t0 = mh_now();
        ssize_t got = ws_read_into(ws, off, (void *)b.ptr, n);
        double dt = mh_now() - t0;
        pthread_mutex_lock(&ws->io_mu);   /* the reader threads share this count */
        ws->read_seconds += dt;
        pthread_mutex_unlock(&ws->io_mu);
        ws->wait_seconds += dt;   /* this mode blocks in the read itself */
        ws_io_rate_note(ws, n, dt);
        if (got != (ssize_t)n) { b.ptr = NULL; return b; }
        b.job = -1;   /* already in the buffer, nothing to wait for */
    }
    return b;
}

int ws_block_settle(mh_ws *ws, ws_block *b)
{
    if (b->hit) {
        if (b->job >= 0) {
            size_t last_n = 0;
            double last_dt = 0.0;
            if (ws_io_wait(ws, b->job, &last_n, &last_dt) != 0) return -1;
            b->job = -1;
            ws_io_rate_note(ws, last_n, last_dt);
        }
        return 0;
    }
    if (b->job >= 0) {
        size_t last_n = 0;
        double last_dt = 0.0;
        if (ws_io_wait(ws, b->job, &last_n, &last_dt) != 0) return -1;
        b->job = -1;
        ws_io_rate_note(ws, last_n, last_dt);
    }
    ws->bytes_read += b->n;
    ws->reads++;
    ws->bytes_disk += b->n;   /* this block waited for a real read */
    ws->disk_reads++;
    if (b->slot >= 0) {
        ws->cache_key[b->slot] = b->off + 1;
        ws->cache_len[b->slot] = b->n;
        ws->cache_fill++;
        pend_drop(ws, (size_t)b->slot);
    }
    return 0;
}
