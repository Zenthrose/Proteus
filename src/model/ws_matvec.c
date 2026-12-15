/* ws_matvec.c - the chunk scheduler. It walks one tensor chunk by chunk, keeps
 * two reads ahead of the kernel, and runs the pair or quad kernel when the
 * caller has that many tokens. */
#include "core/core.h"
#include "core/cpu.h"
#include "model/ws_internal.h"


/* A plane can be held back from the int8 kernel by name, with a comma list in
 * MH_I8_SKIP. It is a measurement switch first: the router and the expert
 * planes of a mixture-of-experts model are the suspects when that model misses
 * the logit gate, and each one has to be tested on its own before a rule can be
 * written for it. A name that matches gets the float kernel. */
/* set by the loader from the model's metadata, see math.h */
int g_i8_moe = 0;

static int i8_skip_plane(const char *name)
{
    const char *list = getenv("MH_I8_SKIP");
    if (!list || !*list || !name) return 0;
    char tok[64];
    while (*list) {
        const char *e = strchr(list, ',');
        size_t n = e ? (size_t)(e - list) : strlen(list);
        if (n > 0 && n < sizeof tok) {
            memcpy(tok, list, n);
            tok[n] = '\0';
            if (strstr(name, tok)) return 1;
        }
        if (!e) break;
        list = e + 1;
    }
    return 0;
}

static void *matvec_fn(const mh_backend *be, const mh_tensor *t)
{
    const int type = t->type;
    /* The int8 activation kernel for Q4_K. Each backend answers for its own
     * instruction set through i8_ok, so every cpu gets its own fast path. The
     * two-level form passed the logit gate on the dense models, so it runs by
     * default (g_int8_act 0 = auto); the single-level form needs --int8-act,
     * and --no-int8 turns the whole path off. */
    if (type == MH_T_Q4_K && g_int8_act >= 0 && be->matvec_q4_k_i8 &&
        !i8_skip_plane(t->name) && !(g_int8_act == 0 && g_i8_moe)) {
        const int lv = be->i8_ok ? be->i8_ok() : 1;
        if (lv > 0 && (g_int8_act > 0 || lv >= 2))
            return (void *)be->matvec_q4_k_i8;
    }
    switch (type) {
    case MH_T_F32:  return (void *)be->matvec_f32;
    case MH_T_F16:  return (void *)be->matvec_f16;
    case MH_T_BF16: return (void *)be->matvec_bf16;
    case MH_T_Q4_0: return (void *)be->matvec_q4_0;
    case MH_T_Q5_0: return (void *)be->matvec_q5_0;
    case MH_T_Q8_0: return (void *)be->matvec_q8_0;
    case MH_T_Q4_K: return (void *)be->matvec_q4_k;
    case MH_T_Q6_K: return (void *)be->matvec_q6_k;
    case MH_T_Q2_K: return (void *)be->matvec_q2_k;
    case MH_T_Q3_K: return (void *)be->matvec_q3_k;
    case MH_T_Q5_K: return (void *)be->matvec_q5_k;
    default: return NULL;
    }
}

/* Below this many tokens a pair or quad kernel is the better fit: its two
 * accumulator chains beat a tile that is mostly padding. The profile sets the
 * value, because a short follow-up prompt is the common case in chat and the
 * agent, and a wide dense model pads a tile less than it costs. */
int g_batch_min = 8;

/* Tokens in one prompt slice. The profile sets it. It never passes
 * MH_BATCH_MAX: the context buffers are arrays of that size. */
int g_batch_max = MH_BATCH_MAX;

void ws_set_batch_max(int n)
{
    g_batch_max = (n > 0 && n <= MH_BATCH_MAX) ? n : MH_BATCH_MAX;
}

void ws_set_batch_min(int n)
{
    g_batch_min = n > 0 ? n : 8;
}

/* Any slice up to the buffer cap runs on one tile: each tile kernel takes a
 * tail of its own width, so n_tok does not have to divide it. The gate used to
 * be the profile's slice width, so a slice the caller raised above 64 fell back
 * to the 4-token kernels: on the streamed 14B that was 290 ms a token against
 * 122 (BENCHMARK.md 9w). */
static int tile_ok(int n_tok)
{
    return n_tok >= g_batch_min && n_tok <= MH_BATCH_MAX;
}

/* 1 keeps the three-row tile out of the prompt path (for A/B) */
int g_no_batch3 = 0;

/* The int8 tile for the prompt path. Its first form lost on a long prompt
 * (BENCHMARK.md §8) because it quantized the whole prompt again in every row
 * block, and a matvec has one block per worker per slice. With the activations
 * prepared once per matvec and shared by the pool, and eight named accumulator
 * registers, it is 7% faster on the 1.3B and 12% on the 14B, level on the 8B
 * (§9l). It is the default; --no-int8-tile keeps the float tile for A/B. */
int g_int8_tile = 1;

/* 1 drops the Q6_K tensors back to the 2/4-token kernels (for A/B) */
int g_no_batch_q6 = 0;

/* the prompt tiles a backend may offer for one chunk. A single-token caller
 * passes NULL and never looks at them. */
typedef struct {
    mh_mv_batch_fn t8;   /* eight tokens, one weight row */
    mh_mv_batch_fn t3;   /* three rows live, four tokens */
    mh_mv_batch_fn ti8;  /* eight tokens, int8 activations (off by default) */
    mh_mv_batch_pre_fn ti8p; /* the same tile, activations shared by the pool */
} mh_tile_sel;

/* Queue chunk `c` of this matvec into its cache slot. Prefill issues several
 * chunks ahead; decode keeps a shorter queue. */
static void prefetch_chunk_index(mh_ws *ws, uint64_t base, size_t rb,
                                 size_t rows_per, int n_out, int c,
                                 const int *skip, int n_skip)
{
    const uint64_t r0 = (uint64_t)c * (uint64_t)rows_per;
    if (r0 >= (uint64_t)n_out) return;
    size_t rows = (size_t)n_out - (size_t)r0;
    if (rows > rows_per) rows = rows_per;
    ws_prefetch_chunk(ws, base + r0 * rb, rows * rb, skip, n_skip);
}

static int matvec_run(mh_ws *ws, const mh_tensor *t,
                      void (*mv)(float *, const void *, const float *, int, int),
                      mh_mv2_fn mv2, mh_mv4_fn mv4, const mh_tile_sel *sel,
                      const void *prep, mh_mv_pre_fn mvpre, const void *tprep,
                      int row0, int n_rows,
                      const float *const *xs, int n_tok, float *const *ys)
{
    const int n_in = (int)t->ne[0];
    const size_t rb = mh_type_row_bytes(t->type, n_in);
    if (!rb) return -1;
    /* a slice of the rows: an expert of a stacked tensor, or one head of a
     * three dimensional attention matrix */
    const uint64_t base = t->offset + (uint64_t)(row0 > 0 ? row0 : 0) * rb;
    const int n_out = n_rows > 0 ? n_rows : (int)t->ne[1];
    if (n_out <= 0) return -1;
    size_t rows_per = ws->chunk / rb;
    if (rows_per < 1) rows_per = 1;
    if (rows_per > (size_t)n_out) rows_per = (size_t)n_out;

    const int n_chunks = (n_out + (int)rows_per - 1) / (int)rows_per;
    /* a matvec that ended on an error must not leave the lookahead buffer
     * marked as busy, or every later warm would be skipped */
    ws->pre[0].busy = 0;
    ws->pre[1].busy = 0;
    /* a block this call prepares and then never settles (an error path) would
     * keep its cache slot pinned for the rest of the run */
    ws_pend_clear(ws);

    /* three buffers, two reads in flight: chunk c is computed while c+1 and
     * c+2 sit on the device, so the queue is never empty. Four and six chunks
     * were measured and did not cut the wait: the disk is already saturated,
     * so the depth is not the limit (BENCHMARK.md §8). */
    int r0 = 0, rows = (int)rows_per;
    if (rows > n_out) rows = n_out;
    ws_block cur = ws_block_prep(ws, base, (size_t)rows * rb, 0);
    if (!cur.ptr || ws_block_settle(ws, &cur) != 0) return -1;

    int r1 = r0 + rows;
    int n1 = n_out - r1;
    if (n1 > (int)rows_per) n1 = (int)rows_per;
    ws_block blk1 = { NULL, -1, 0, -1, 0, 0 };
    if (n1 > 0) {
        blk1 = ws_block_prep(ws, base + (uint64_t)r1 * rb, (size_t)n1 * rb, 1);
        if (!blk1.ptr) return -1;
    }
    int r2 = r1 + n1;
    int n2 = n_out - r2;
    if (n2 > (int)rows_per) n2 = (int)rows_per;
    ws_block blk2 = { NULL, -1, 0, -1, 0, 0 };
    if (n2 > 0) {
        blk2 = ws_block_prep(ws, base + (uint64_t)r2 * rb, (size_t)n2 * rb, 2);
        if (!blk2.ptr) return -1;
    }

    /* Prefill benefits from a deeper read-ahead queue than decode. The extra
     * reads go into existing cache slots, so they add no staging memory and
     * still obey the same cache budget. */
    const int pf_depth = n_tok > 1 ? 4 : 2;
    int pf_next = n_chunks;
    if (ws->cache && ws->cache_slots >= 8 && ws->io_on && ws->io_async &&
        !ws->io_sync_now) {
        const int skip[3] = { cur.slot, blk1.slot, blk2.slot };
        for (int c3 = 3; c3 < 3 + pf_depth; c3++)
            prefetch_chunk_index(ws, base, rb, rows_per, n_out, c3, skip, 3);
        pf_next = 3 + pf_depth;
    }

    for (int c = 0; c < n_chunks; c++) {
        if (pf_next < n_chunks) {
            const int skip[3] = { cur.slot, blk1.slot, blk2.slot };
            const int want = c + 2 + pf_depth;
            for (; pf_next < n_chunks && pf_next <= want; pf_next++)
                prefetch_chunk_index(ws, base, rb, rows_per, n_out, pf_next, skip, 3);
        }
        double t0 = mh_now();
        /* one call per group of tokens over the whole chunk. Tiling the chunk
         * by rows was measured too: it cut the wait a little but cost the
         * kernel more, because the kernel is bound by its own instructions,
         * not by the memory traffic. */
        if (mvpre && n_tok == 1) {
            /* one matvec, activations prepared once and read by every worker */
            ws_pool_run_pre(ws, mvpre, cur.ptr, prep, ys[0] + r0, rows, n_in, rb);
        } else if (sel && sel->ti8p && !ws->no_batch && tile_ok(n_tok)) {
            ws_pool_run_batch_pre(ws, sel->ti8p, tprep, cur.ptr, ys, r0, n_tok, rows, n_in, rb);
        } else if (sel && sel->ti8 && !ws->no_batch && tile_ok(n_tok)) {
            ws_pool_run_batch(ws, sel->ti8, cur.ptr, xs, ys, r0, n_tok, rows, n_in, rb);
        } else if (sel && sel->t8 && !ws->no_batch && tile_ok(n_tok)) {
            /* the whole prompt slice against this chunk, one tile kernel for
             * all of it. The three-row tile feeds three multiplies with one x
             * load and won on both models for Q4_K (BENCHMARK.md §7), so it is what a slice
             * of more than one tile uses; --no-batch3 keeps the 8-token tile
             * for A/B. */
            mh_mv_batch_fn fn = sel->t8;
            if (sel->t3 && !g_no_batch3 && n_tok > 8) fn = sel->t3;
            ws_pool_run_batch(ws, fn, cur.ptr, xs, ys, r0, n_tok, rows, n_in, rb);
        } else
        for (int k = 0; k < n_tok; ) {
            if (mv4 && k + 3 < n_tok) {
                ws_pool_run4(ws, mv4, cur.ptr, xs[k], xs[k + 1], xs[k + 2], xs[k + 3],
                             ys[k] + r0, ys[k + 1] + r0, ys[k + 2] + r0, ys[k + 3] + r0,
                             rows, n_in, rb);
                k += 4;
            } else if (mv2 && k + 1 < n_tok) {
                ws_pool_run2(ws, mv2, mv, cur.ptr, xs[k], xs[k + 1],
                             ys[k] + r0, ys[k + 1] + r0, rows, n_in, rb);
                k += 2;
            } else {
                ws_pool_run(ws, mv, cur.ptr, xs[k], ys[k] + r0, rows, n_in, rb);
                k++;
            }
        }
        ws->compute_seconds += mh_now() - t0;
        /* the lookahead buffer is free once the chunk it held is computed */
        for (int s = 0; s < 2; s++)
            if (ws->pre[s].busy && cur.ptr == ws->pre_buf[s]) ws->pre[s].busy = 0;
        ws_warm_pump(ws);
        if (c + 1 >= n_chunks) break;
        if (ws_block_settle(ws, &blk1) != 0) return -1;
        cur = blk1;
        r0 = r1;
        rows = n1;
        /* the buffer the compute just freed takes chunk c+3 */
        blk1 = blk2;
        r1 = r2;
        n1 = n2;
        int r3 = r1 + n1;
        int n3 = n_out - r3;
        if (n3 > (int)rows_per) n3 = (int)rows_per;
        r2 = r3;
        n2 = n3;
        if (n3 > 0) {
            blk2 = ws_block_prep(ws, base + (uint64_t)r3 * rb, (size_t)n3 * rb, (c + 3) % 3);
            if (!blk2.ptr) return -1;
        } else {
            blk2.ptr = NULL;
            blk2.job = -1;
        }
    }
    ws_warm_pump(ws);
    return 0;
}

int ws_matvec(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
              const float *x, float *y)
{
    typedef void (*mv_t)(float *, const void *, const float *, int, int);
    mv_t mv = (mv_t)matvec_fn(be, t);
    if (!mv) return -1;
    if (g_int8_prep && mv == (mv_t)be->matvec_q4_k_i8 && be->i8_prep &&
        be->i8_prep_free && be->matvec_q4_k_i8_pre) {
        void *prep = be->i8_prep(x, (int)t->ne[0]);
        if (!prep) return -1;
        int rc = matvec_run(ws, t, mv, NULL, NULL, NULL, prep,
                            be->matvec_q4_k_i8_pre, NULL, 0, 0, &x, 1, &y);
        be->i8_prep_free(prep);
        return rc;
    }
    return matvec_run(ws, t, mv, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, &x, 1, &y);
}

int ws_matvec_rows(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                   int row0, int n_rows, const float *x, float *y)
{
    typedef void (*mv_t)(float *, const void *, const float *, int, int);
    mv_t mv = (mv_t)matvec_fn(be, t);
    if (!mv || n_rows <= 0) return -1;
    /* the rows of a three dimensional tensor are ne[1] per stack entry, so an
     * expert or a head is addressed past ne[1], not inside it */
    uint64_t total = t->ne[1] * (t->ne[2] ? t->ne[2] : 1) * (t->ne[3] ? t->ne[3] : 1);
    if (row0 < 0 || (uint64_t)(row0 + n_rows) > total) return -1;
    if (g_int8_prep && mv == (mv_t)be->matvec_q4_k_i8 && be->i8_prep &&
        be->i8_prep_free && be->matvec_q4_k_i8_pre) {
        void *prep = be->i8_prep(x, (int)t->ne[0]);
        if (!prep) return -1;
        int rc = matvec_run(ws, t, mv, NULL, NULL, NULL, prep,
                            be->matvec_q4_k_i8_pre, NULL, row0, n_rows, &x, 1, &y);
        be->i8_prep_free(prep);
        return rc;
    }
    return matvec_run(ws, t, mv, NULL, NULL, NULL, NULL, NULL, NULL, row0, n_rows, &x, 1, &y);
}

/* one read of the weights, n_tok tokens, optionally only rows row0..row0+n_rows */
/* --- the eight-row tile over a resident file (BENCHMARK.md §9r) -----------
 * The tile reads a repacked copy of each Q4_K tensor with eight output rows in
 * the lanes, so the prompt is read once per eight rows instead of once per two.
 * The copy is one byte per value, twice the nibble bytes. That fits only a file
 * the store holds whole, and it is capped so a large resident model cannot use
 * up the machine.
 */
#define MH_REP8_CAP ((size_t)3 << 30)

static int wp8_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MH_REP8");
        on = !(e && *e == '0');
    }
    return on;
}

/* the copy of one tensor, built the first time it is asked for */
static void *wp8_get(mh_ws *ws, const mh_tensor *t)
{
    if (!wp8_on()) return NULL;
    const int n_out = (int)t->ne[1], n_in = (int)t->ne[0];
    if (n_out <= 0 || n_in <= 0 || (n_out % 8) || ((uint64_t)n_in % 256)) return NULL;
    const uint64_t bytes = t->offset + (uint64_t)n_out * (uint64_t)n_in / 2;
    if (bytes > ws->resident_bytes) return NULL;
    for (int i = 0; i < ws->rep8_n; i++)
        if (ws->rep8[i].off == t->offset) return ws->rep8[i].rep;
    const size_t need = (size_t)n_out * (size_t)n_in;
    if (ws->rep8_bytes + need > MH_REP8_CAP) return NULL;
    /* never take the copy out of the memory the rest of the run needs: a
     * larger resident file would otherwise fill ram and get the run killed */
    if (need + ((size_t)1536 << 20) > (size_t)mh_avail_ram() * 1024) return NULL;
    void *rep = mh_i8_repack_q4_k(ws->resident + t->offset, n_out, n_in);
    if (!rep) return NULL;
    if (ws->rep8_n == ws->rep8_cap) {
        const int cap = ws->rep8_cap ? ws->rep8_cap * 2 : 32;
        void *p = realloc(ws->rep8, (size_t)cap * sizeof *ws->rep8);
        if (!p) { mh_i8_repack_free(rep); return NULL; }
        ws->rep8 = p;
        ws->rep8_cap = cap;
    }
    ws->rep8[ws->rep8_n].off = t->offset;
    ws->rep8[ws->rep8_n].rep = rep;
    ws->rep8_n++;
    ws->rep8_bytes += need;
    return rep;
}

typedef struct {
    const void *rep, *prep;
    float *const *y;
    int n_tok, n_in;
} wp8_arg;

static void wp8_block(void *arg, int i)
{
    const wp8_arg *a = (const wp8_arg *)arg;
    mh_i8_tile8_block(a->y, a->rep, a->prep, a->n_tok, a->n_in, i);
}

/* the whole tensor, or one chunk of it, one block per pass over the pool */
static void wp8_run(mh_ws *ws, const void *rep, const void *prep,
                    float *const *y, int y_off, int n_tok, int n_in)
{
    const int nblk = mh_i8_repack_blocks(rep);
    if (nblk <= 0) return;
    float *yt[MH_BATCH_MAX];
    const int n = n_tok < MH_BATCH_MAX ? n_tok : MH_BATCH_MAX;
    for (int t = 0; t < n; t++) yt[t] = y[t] + y_off;
    wp8_arg a = { rep, prep, yt, n, n_in };
    ws_pool_map(ws, wp8_block, &a, nblk);
}


static int matvec_multi(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                        int row0, int n_rows,
                        const float *const *x, int n_tok, float *const *y)
{
    typedef void (*mv_t)(float *, const void *, const float *, int, int);
    mv_t mv = (mv_t)matvec_fn(be, t);
    if (!mv || n_tok <= 0) return -1;
    mh_mv2_fn mv2 = NULL;
    mh_mv4_fn mv4 = (t->type == MH_T_Q4_K) ? be->matvec_q4_k_4 : NULL;
    mh_tile_sel sel = { 0, 0, 0, 0 };
    if (t->type == MH_T_Q4_K) {
        sel.t8 = be->matvec_q4_k_batch;
        sel.t3 = be->matvec_q4_k_batch3;
        if (g_int8_tile && mv == (mv_t)be->matvec_q4_k_i8) {
            if (be->matvec_q4_k_i8_batch_pre && be->i8_batch_prep)
                sel.ti8p = be->matvec_q4_k_i8_batch_pre;
            else
                sel.ti8 = be->matvec_q4_k_i8_batch;
        }
    } else if (t->type == MH_T_Q4_0 && g_int8_act >= 0 && g_int8_tile &&
               be->matvec_q4_0_i8_batch_pre && be->q4_0_i8_prep &&
               (!be->i8_ok || be->i8_ok() > 0)) {
        /* gemma's file is Q4_0: one int8 tile for the whole prompt, two
         * levels, against the float pair path the file used before */
        sel.ti8p = be->matvec_q4_0_i8_batch_pre;
    } else if (t->type == MH_T_Q6_K && !g_no_batch_q6) {
        sel.t8 = be->matvec_q6_k_batch;
        sel.t3 = be->matvec_q6_k_batch3;
    }
    switch (t->type) {
    case MH_T_F16:  mv2 = be->matvec_f16_2; break;
    case MH_T_BF16: mv2 = be->matvec_bf16_2; break;
    case MH_T_Q4_0: mv2 = be->matvec_q4_0_2; break;
    case MH_T_Q5_0: mv2 = be->matvec_q5_0_2; break;
    case MH_T_Q8_0: mv2 = be->matvec_q8_0_2; break;
    case MH_T_Q4_K: mv2 = be->matvec_q4_k_2; break;
    case MH_T_Q6_K: mv2 = be->matvec_q6_k_2; break;
    case MH_T_Q2_K: mv2 = be->matvec_q2_k_2; break;
    case MH_T_Q3_K: mv2 = be->matvec_q3_k_2; break;
    case MH_T_Q5_K: mv2 = be->matvec_q5_k_2; break;
    default: break;
    }
    /* one token: the int8 kernel would quantize the same x in every worker, so
     * prepare it once here and let the pool share the one copy. The forward
     * pass reaches this path for every matvec, including a decode step. */
    void *prep = NULL;
    mh_mv_pre_fn mvpre = NULL;
    if (n_tok == 1 && g_int8_prep && mv == (mv_t)be->matvec_q4_k_i8 && be->i8_prep &&
        be->i8_prep_free && be->matvec_q4_k_i8_pre) {
        prep = be->i8_prep(x[0], (int)t->ne[0]);
        if (!prep) return -1;
        mvpre = be->matvec_q4_k_i8_pre;
    }
    /* a prompt tile with a prepared form: quantize the prompt once, not once
     * per row block. Every worker only reads this copy. */
    void *tprep = NULL;
    if (sel.ti8p && tile_ok(n_tok)) {
        if (t->type == MH_T_Q4_0) {
            tprep = be->q4_0_i8_prep(x, n_tok, (int)t->ne[0]);
            if (!tprep) sel.ti8p = NULL;   /* keep the float pair path */
        } else {
            tprep = be->i8_batch_prep(x, n_tok, (int)t->ne[0]);
            if (!tprep) {
                sel.ti8p = NULL;
                sel.ti8 = be->matvec_q4_k_i8_batch;
            }
        }
    }
    /* The eight-row tile, when the store holds the file whole and the caller
     * wants the whole tensor: it reads the repacked copy, so it skips the
     * chunk loop and the reads with it. A streamed file has no copy and keeps
     * the 16-value tile below. */
    if (sel.ti8p && tprep && t->type == MH_T_Q4_K && ws->resident && row0 == 0 &&
        (n_rows == 0 || (uint64_t)n_rows == (uint64_t)t->ne[1]) &&
        (t->ne[2] ? t->ne[2] : 1) == 1 && (t->ne[3] ? t->ne[3] : 1) == 1) {
        void *rep = wp8_get(ws, t);
        if (rep) {
            const double t8 = mh_now();
            wp8_run(ws, rep, tprep, y, 0, n_tok, (int)t->ne[0]);
            ws->compute_seconds += mh_now() - t8;
            be->i8_batch_prep_free(tprep);
            return 0;
        }
    }
    /* A routed expert slice is seen layer after layer and token after token.
     * Mark it; after two uses the store pins a copy in the hot budget. */
    if (strstr(t->name, "_exps") && row0 >= 0 && n_rows > 0) {
        const size_t erb = mh_type_row_bytes(t->type, (int)t->ne[0]);
        if (erb) ws_hot_touch(ws, t->offset + (uint64_t)row0 * erb,
                             (size_t)n_rows * erb);
    }
    const double wait0 = ws->wait_seconds;
    int rc = matvec_run(ws, t, mv, mv2, mv4, &sel, prep, mvpre, tprep,
                        row0, n_rows, x, n_tok, y);
    if (prep) be->i8_prep_free(prep);
    if (tprep) be->i8_batch_prep_free(tprep);
    /* Whole-tensor feedback for adaptive selective residency. Expert slices
     * keep their own hot_touch rule and are not fed through this path. */
    if (rc == 0 && row0 == 0 && n_rows == 0 && ws->hot_budget && !ws->resident &&
        !strstr(t->name, "_exps"))
        ws_adapt_note(ws, t, ws->wait_seconds - wait0);
    return rc;
}

int ws_matvec_batch(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                    const float *const *x, int n_tok, float *const *y)
{
    return matvec_multi(ws, be, t, 0, 0, x, n_tok, y);
}

int ws_matvec_rows_batch(mh_ws *ws, const mh_backend *be, const mh_tensor *t,
                         int row0, int n_rows, const float *const *x, int n_tok,
                         float *const *y)
{
    if (n_rows <= 0 || row0 < 0) return -1;
    /* the rows of a stacked tensor are ne[1] per stack entry */
    uint64_t total = t->ne[1] * (t->ne[2] ? t->ne[2] : 1) * (t->ne[3] ? t->ne[3] : 1);
    if ((uint64_t)(row0 + n_rows) > total) return -1;
    return matvec_multi(ws, be, t, row0, n_rows, x, n_tok, y);
}
