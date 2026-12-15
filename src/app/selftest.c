#include "app/selftest.h"

#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>

#include "core/core.h"
#include "core/cpu.h"
#include "core/memplan.h"
#include "infer/forward.h"
#include "math/math.h"
#include "math/ref_forward.h"
#include "model/gguf.h"
#include "model/grammar.h"
#include "model/reason.h"
#include "model/sampler.h"
#include "model/tokenizer.h"
#include "model/chat_template.h"
#include "model/weightstore.h"
#include "model/ws_internal.h"
#include "vision/mmproj.h"
#include "vision/vision.h"
#include "vision/vlprompt.h"
#include "vision/vlvideo.h"
#include "vision/lfm3gen.h"
#include "app/session.h"

/* the resident float copy of a model, and the reference pass that uses it;
 * --refcheck sits above their definitions and needs to name them first */
static int  ref_model_from(const mh_model *m, mh_ws *ws, const mh_backend *be,
                           mh_ref_model *rm, int layers, int only_layer);
static int  ref_output_from(const mh_model *m, mh_ws *ws, const mh_backend *be, mh_ref_model *rm);
/* one tensor as float, as a whole: --refcheck and the tiny model both use it */
static float *load_full(mh_ws *ws, const mh_backend *be, const mh_model *m, int idx);
static void ref_model_free(mh_ref_model *rm, int layers);

/* M0 measurement: how fast this disk can hand us weights */
static void bench_io(void)
{
    const char *dir = getenv("MH_IO_DIR");
    if (!dir || !dir[0]) dir = "/var/tmp";
    char path[512];
    snprintf(path, sizeof path, "%s/mh_iobench.bin", dir);
    const size_t total = 64u << 20, chunk = 1u << 20;
    unsigned char *buf = mh_alloc_aligned(total, 4096);
    for (size_t i = 0; i < total; i++) buf[i] = (unsigned char)(i * 31u);
    if (mh_write_file(path, buf, total) != 0) {
        printf("  io bench skipped: cannot write %s (set MH_IO_DIR)\n", path);
        free(buf);
        return;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        double t0 = mh_now();
        size_t got_total = 0;
        for (size_t off = 0; off < total; off += chunk) {
            ssize_t got = pread(fd, buf, chunk, (off_t)off);
            if (got <= 0) break;
            got_total += (size_t)got;
        }
        double dt = mh_now() - t0;
        if (dt > 0) printf("  buffered read:  %6.0f MiB/s (page cache warm)\n",
                           (double)got_total / dt / 1048576.0);
        close(fd);
    }

    int fdd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fdd >= 0) {
        double t0 = mh_now();
        size_t got_total = 0;
        for (size_t off = 0; off < total; off += chunk) {
            ssize_t got = pread(fdd, buf, chunk, (off_t)off);
            if (got <= 0) break;
            got_total += (size_t)got;
        }
        double dt = mh_now() - t0;
        if (dt > 0) printf("  O_DIRECT read:  %6.0f MiB/s (device, cache bypassed)\n",
                           (double)got_total / dt / 1048576.0);
        close(fdd);
    } else {
        printf("  O_DIRECT read:  not available on %s\n", dir);
    }
    unlink(path);
    free(buf);
}

/* --- weight store: the resident branch and the streaming branch ------------
 *
 * Holding a file that fits in one buffer made the 1.3B 4.8x faster, and it is
 * the kind of branch that rots without a test: the model still runs, only
 * slower, and the counters are the only thing that says so. This check puts
 * one small file through both branches and looks at where the bytes came from,
 * not only at the bytes themselves. */
static int selftest_store(void)
{
    printf("== weight store: resident and streaming branches ==\n");
    char path[256];
    snprintf(path, sizeof path, "/tmp/mh_store_%ld.gguf", (long)getpid());
    char err[256] = { 0 };
    if (gguf_write_test_model(path, 77, 0, err, sizeof err) != 0) {
        MH_ERR("store test model: %s", err);
        return 1;
    }
    const size_t off = 12345, n = 8192;   /* off is not aligned on purpose */
    size_t flen = 0;
    unsigned char *truth = (unsigned char *)mh_read_file(path, &flen);
    if (!truth || flen < off + n) {
        MH_ERR("store test: cannot read the file back (%zu bytes)", flen);
        mh_free(truth);
        unlink(path);
        return 1;
    }
    int failures = 0;
    unsigned char *got = mh_alloc(n);
    const size_t spare = mh_mem_plan_total() / 2;
    printf("  file %.1f KiB, spare ram %.1f MiB (half of the memory plan)\n",
           (double)flen / 1024.0, (double)spare / 1048576.0);

    /* 1. a file this small is held whole, and every block is that buffer */
    mh_ws_no_resident = 0;
    mh_ws ws;
    if (ws_open(&ws, path, 64u << 10, 0, 0) != 0) {
        MH_ERR("store test: cannot open the file");
        mh_free(truth); mh_free(got);
        unlink(path);
        return 1;
    }
    int held = ws.resident != NULL && ws.resident_bytes == flen;
    int served = held && ws_read(&ws, off, got, n) == 0 && memcmp(got, truth + off, n) == 0;
    if (ws_span(&ws, off, n) != (const void *)(ws.resident + off)) served = 0;
    uint64_t db = 0, dr = 0, rb = 0, rn = 0;
    ws_stats_io(&ws, &db, &dr, &rb, &rn);
    int ok_hold = held && served && db == 0 && dr == 0 && rb == 2 * n && rn == 2;
    printf("  resident: buffer %s, served from it %s, disk %llu reads, ram %llu blocks -> %s\n",
           held ? "yes" : "no", served ? "yes" : "no",
           (unsigned long long)dr, (unsigned long long)rn, ok_hold ? "pass" : "FAIL");
    if (!ok_hold) failures++;
    ws_close(&ws);

    /* 2. the same file with the resident rule off: real reads, no buffer */
    mh_ws_no_resident = 1;
    int ok_stream = 0;
    if (ws_open(&ws, path, 64u << 10, 0, 0) != 0) {
        MH_ERR("store test: cannot open the file for streaming");
    } else {
        int bytes_ok = ws.resident == NULL &&
                       ws_read(&ws, off, got, n) == 0 && memcmp(got, truth + off, n) == 0;
        ws_stats_io(&ws, &db, &dr, &rb, &rn);
        ok_stream = bytes_ok && db == n && dr == 1 && rb == 0;
        printf("  streamed: buffer %s, disk %.1f KiB in %llu reads, ram %llu blocks -> %s\n",
               ws.resident ? "yes" : "no", (double)db / 1024.0,
               (unsigned long long)dr, (unsigned long long)rn,
               ok_stream ? "pass" : "FAIL");
        ws_close(&ws);
    }
    if (!ok_stream) failures++;
    mh_ws_no_resident = 0;

    /* 3. the rule itself: the boundary is the spare the plan hands over */
    int edge = ws_resident_fits(spare > 0 ? spare - 1 : 1, spare) &&
               !ws_resident_fits(spare + 1, spare) &&
               !ws_resident_fits(1, 0);
    printf("  rule: fits at the spare - 1 byte, streams at the spare + 1 byte -> %s\n",
           edge ? "pass" : "FAIL");
    if (!edge) failures++;

    mh_free(truth);
    mh_free(got);
    unlink(path);
    return failures;
}

/* --- the block cache pin: a prepared block owns its slot until settle ------
 *
 * A matvec prepares one block and settles it at the top of the next chunk.
 * Between those two calls a lookahead, or a second miss that maps to the same
 * cache slot, must not read into it: the matvec computes from those bytes.
 * This is a fault injection with a small chunk, so several slots exist and a
 * slot is easy to collide on. The pin array holds four slots, so two are pinned
 * at the same time: anything that holds only one would fail the second probe.
 * Part 1 is the async path: prepare a block in slot 1 and one in slot 2, then
 * ask for a lookahead into each; neither lookahead may issue a read. Part 2 is
 * the sync path, so the injection cannot race a live reader: prepare the two
 * blocks again, then ask for a second read for each slot; each read must go to
 * a staging buffer and both slots must keep their own bytes. Then both pins are
 * cleared by hand, the same two reads take their slots and the bytes change:
 * that is the defect the pins prevent. */
static int selftest_slot_pin(void)
{
    printf("== block cache: a prepared block pins its slot until settle ==\n");
    const size_t chunk = 512u << 10;      /* small on purpose: several slots */
    const size_t bytes = 8u << 20;
    char path[256];
    snprintf(path, sizeof path, "/tmp/mh_pin_%ld.bin", (long)getpid());
    unsigned char *truth = mh_alloc(bytes);
    int failures = 0;
    if (!truth) { MH_ERR("slot pin: out of memory"); return 1; }
    /* an LCG has no short period: an offset by one block must change the
     * bytes, or the overwrite check below cannot see a change */
    uint32_t s = 20261213u;
    for (size_t i = 0; i < bytes; i++) {
        s = s * 1664525u + 1013904223u;
        truth[i] = (unsigned char)(s >> 24);
    }
    if (mh_write_file(path, truth, bytes) != 0) {
        MH_ERR("slot pin: cannot write %s", path);
        mh_free(truth);
        return 1;
    }

    mh_ws ws;
    mh_ws_no_resident = 1;
    const int opened = ws_open(&ws, path, chunk, 0, 4 * chunk) == 0;
    mh_ws_no_resident = 0;
    mh_mem_plan_take_block(0, 0);   /* this check leaves no share behind */
    if (!opened) {
        MH_ERR("slot pin: cannot open %s", path);
        mh_free(truth);
        unlink(path);
        return 1;
    }
    if (!ws.cache || ws.cache_slots < 3 || !ws.io_async) {
        printf("  cache: %zu slots of %.0f KiB, async %s (three slots and async "
               "reads are needed) -> FAIL\n",
               ws.cache_slots, (double)ws.chunk / 1024.0, ws.io_async ? "on" : "off");
        ws_close(&ws);
        mh_free(truth);
        unlink(path);
        return 1;
    }
    const size_t bsz = ws.chunk + MH_WS_ALIGN;
    const size_t n = chunk - MH_WS_ALIGN;
    const size_t off1 = 1 * chunk + MH_WS_ALIGN;
    const size_t off2 = 2 * chunk + MH_WS_ALIGN;
    mh_tensor t;
    memset(&t, 0, sizeof t);
    t.type = MH_T_F32;
    t.ne[0] = 1024;                 /* 4 KiB rows: 128 rows fill one chunk */
    t.ne[1] = bytes / 4096;

    /* --- part 1: slots 1 and 2 pinned at once, in the async path ---------- */
    ws.io_sync_now = 0;             /* the async path, on purpose */
    ws_block a = ws_block_prep(&ws, off1, n, 0);
    ws_block b = ws_block_prep(&ws, off2, n, 0);
    const int both = a.slot == 1 && b.slot == 2 && !a.hit && !b.hit &&
                     a.ptr == (const void *)(ws.cache + 1 * bsz) &&
                     b.ptr == (const void *)(ws.cache + 2 * bsz);
    const uint64_t reads0 = ws.reads;
    t.offset = off1;
    ws_warm_rows(&ws, &t, 0);       /* wants slot 1 */
    t.offset = off2;
    ws_warm_rows(&ws, &t, 0);       /* wants slot 2 */
    const uint64_t reads1 = ws.reads;
    int quiet = reads1 == reads0 && ws.cache_key[1] == 0 && ws.cache_key[2] == 0;
    for (int k = 0; k < MH_WS_CW_SLOTS; k++)
        if (ws.cw[k].valid && (ws.cw[k].slot == 1 || ws.cw[k].slot == 2)) quiet = 0;
    const int sett = ws_block_settle(&ws, &a) == 0 && ws_block_settle(&ws, &b) == 0;
    const int intactA = sett && ws.cache_key[1] == off1 + 1 &&
                        ws.cache_key[2] == off2 + 1 &&
                        memcmp(ws.cache + 1 * bsz, truth + off1, n) == 0 &&
                        memcmp(ws.cache + 2 * bsz, truth + off2, n) == 0;
    const int okA = both && quiet && intactA;
    printf("  async: slots 1 and 2 pinned together %s, a lookahead for either "
           "issued %s (%llu reads), settle kept %s -> %s\n",
           both ? "yes" : "NO", quiet ? "nothing" : "A READ",
           (unsigned long long)(reads1 - reads0),
           intactA ? "both byte ranges" : "WRONG bytes", okA ? "pass" : "FAIL");
    if (!okA) failures++;

    /* the control: with both pins gone the same two warms each issue a read.
     * Without it the silence above could be a warm that never reached the
     * cache branch for either slot. */
    ws.io_sync_now = 0;             /* the settle above may set the inline rule */
    const uint64_t readsC = ws.reads;
    t.offset = off1;
    ws_warm_rows(&ws, &t, 0);
    t.offset = off2;
    ws_warm_rows(&ws, &t, 0);
    int cw2 = 0;
    for (int k = 0; k < MH_WS_CW_SLOTS; k++)
        if (ws.cw[k].valid && (ws.cw[k].slot == 1 || ws.cw[k].slot == 2)) cw2++;
    const int control = ws.reads == readsC + 2 && cw2 == 2;
    ws_warm_flush(&ws);
    printf("  control: with both settled the same two warms each issued one read "
           "(reads +%llu, cache lookaheads %d) -> %s\n",
           (unsigned long long)(ws.reads - readsC), cw2, control ? "pass" : "FAIL");
    if (!control) failures++;

    /* --- part 2: the same two slots pinned in line, then both pins cleared - */
    ws.io_sync_now = 1;
    const size_t off1b = off1 + MH_WS_ALIGN;
    const size_t off2b = off2 + MH_WS_ALIGN;
    const size_t nb = n - MH_WS_ALIGN;
    ws_block c = ws_block_prep(&ws, off1b, nb, 0);
    ws_block d = ws_block_prep(&ws, off2b, nb, 0);
    const int held = c.slot == 1 && d.slot == 2 && c.job == -1 && d.job == -1 &&
                     memcmp(c.ptr, truth + off1b, nb) == 0 &&
                     memcmp(d.ptr, truth + off2b, nb) == 0;
    printf("  sync: after the settle the next misses took slots 1 and 2 %s, each "
           "holds its own bytes %s -> %s\n",
           c.slot == 1 && d.slot == 2 ? "again" : "NOT again",
           held ? "yes" : "NO", held ? "pass" : "FAIL");
    if (!held) failures++;

    const size_t off1c = off1 + 2 * MH_WS_ALIGN;
    const size_t off2c = off2 + 2 * MH_WS_ALIGN;
    const size_t nc = nb - MH_WS_ALIGN;
    const ws_block e = ws_block_prep(&ws, off1c, nc, 0);   /* second read */
    const ws_block f = ws_block_prep(&ws, off2c, nc, 1);   /* and another */
    const int staged = e.slot == -1 && f.slot == -1 &&
                       e.ptr == ws.stage && f.ptr == ws.stage2;
    const int intactB = staged &&
                        memcmp(ws.cache + 1 * bsz, truth + off1b, nb) == 0 &&
                        memcmp(ws.cache + 2 * bsz, truth + off2b, nb) == 0;
    printf("  sync: second reads for slot 1 and slot 2 went to the two staging "
           "buffers %s, both slots kept their bytes %s -> %s\n",
           staged ? "yes" : "NO", intactB ? "yes" : "NO",
           (staged && intactB) ? "pass" : "FAIL");
    if (!(staged && intactB)) failures++;

    ws_pend_clear(&ws);             /* the two guards a matvec adds are missing */
    ws_block g = ws_block_prep(&ws, off1c, nc, 0);
    ws_block h = ws_block_prep(&ws, off2c, nc, 1);
    const int reused = g.slot == 1 && h.slot == 2;
    const int changed = reused &&
                        memcmp(ws.cache + 1 * bsz, truth + off1b, nb) != 0 &&
                        memcmp(ws.cache + 2 * bsz, truth + off2b, nb) != 0 &&
                        memcmp(ws.cache + 1 * bsz, truth + off1c, nc) == 0 &&
                        memcmp(ws.cache + 2 * bsz, truth + off2c, nc) == 0;
    if (g.slot >= 0) ws_block_settle(&ws, &g);
    if (h.slot >= 0) ws_block_settle(&ws, &h);
    printf("  fault injection: with both pins cleared the same two reads take "
           "their slots %s and change their bytes %s -> %s\n",
           reused ? "yes" : "NO", changed ? "yes" : "NO",
           (reused && changed) ? "pass" : "FAIL");
    if (!(reused && changed)) failures++;

    ws_close(&ws);
    mh_free(truth);
    unlink(path);
    return failures;
}

/* --- adaptive residency: promotion, demotion and the budget cap ------------
 *
 * The adaptive layer is driven by matvec feedback: a streamed whole tensor is
 * promoted only after it shows reuse plus real disk wait, and a promoted tensor
 * is demoted after eight unused passes. These paths were only covered by real
 * model smoke runs before. This check drives ws_adapt_note and ws_warm_flush
 * directly on a small streaming file so the conditions are deterministic.
 * It also checks that promotion stops at hot_budget and at the 128 MiB copy cap
 * for one pass, and that a demoted tensor can be promoted again after reset. */
static int selftest_adapt(void)
{
    printf("== adaptive residency: promotion, demotion and budget cap ==\n");
    const size_t chunk = 64u << 10;
    const size_t file_bytes = 512u << 10;
    const size_t n = 64u << 10;
    const uint64_t off1 = 64u << 10, off2 = 192u << 10;
    char path[256];
    snprintf(path, sizeof path, "/tmp/mh_adapt_%ld.bin", (long)getpid());

    unsigned char *truth = mh_alloc(file_bytes);
    if (!truth) { MH_ERR("adaptive test: out of memory"); return 1; }
    uint32_t s = 20261215u;
    for (size_t i = 0; i < file_bytes; i++) {
        s = s * 1664525u + 1013904223u;
        truth[i] = (unsigned char)(s >> 24);
    }
    if (mh_write_file(path, truth, file_bytes) != 0) {
        MH_ERR("adaptive test: cannot write %s", path);
        mh_free(truth);
        return 1;
    }

    mh_ws ws;
    mh_ws_no_resident = 1;
    const int opened = ws_open(&ws, path, chunk, 0, 0) == 0;
    mh_ws_no_resident = 0;
    if (!opened) {
        MH_ERR("adaptive test: cannot open %s", path);
        mh_free(truth);
        unlink(path);
        return 1;
    }

    mh_tensor t1, t2;
    memset(&t1, 0, sizeof t1);
    memset(&t2, 0, sizeof t2);
    t1.type = t2.type = MH_T_F32;
    t1.ne[0] = t2.ne[0] = n / sizeof(float);
    t1.ne[1] = t2.ne[1] = 1;
    t1.offset = off1;
    t2.offset = off2;
    t1.nbytes = t2.nbytes = n;
    snprintf(t1.name, sizeof t1.name, "blk.0.ffn_gate.weight");
    snprintf(t2.name, sizeof t2.name, "blk.1.ffn_gate.weight");

    int failures = 0;
    ws.hot_budget = (size_t)1 << 20;

    /* two uses below the 2 ms wait threshold do not promote yet */
    ws_adapt_note(&ws, &t1, 0.0005);
    ws_adapt_note(&ws, &t1, 0.0005);
    const int below_wait = ws.adapt_promoted == 0 && ws.adapt_segments == 0 &&
                           ws_resident_ptr(&ws, off1, n) == NULL;
    /* the next use crosses the threshold and copies the tensor */
    ws_adapt_note(&ws, &t1, 0.01);
    const void *p1 = ws_resident_ptr(&ws, off1, n);
    const int promoted = below_wait && p1 != NULL &&
                         memcmp(p1, truth + off1, n) == 0 &&
                         ws.adapt_promoted == 1 && ws.adapt_segments == 1 &&
                         ws.n_seg == 1 && ws.seg[0].adaptive && ws.seg[0].hot &&
                         ws.hot_bytes > 0 && ws.hot_bytes <= ws.hot_budget;
    printf("  promotion: weak wait stays streamed %s, two uses with wait copied "
           "the tensor %s, held %zu of %zu KiB -> %s\n",
           below_wait ? "yes" : "NO", promoted ? "yes" : "NO",
           ws.hot_bytes >> 10, ws.hot_budget >> 10, promoted ? "pass" : "FAIL");
    if (!promoted) failures++;

    /* fill the adaptive budget exactly, then a second tensor must not fit */
    const size_t held1 = ws.hot_bytes;
    ws.hot_budget = held1;
    ws_adapt_note(&ws, &t2, 0.01);
    ws_adapt_note(&ws, &t2, 0.01);
    const int full_cap = ws.adapt_promoted == 1 && ws.adapt_segments == 1 &&
                         ws.hot_bytes == held1 &&
                         ws_resident_ptr(&ws, off2, n) == NULL;
    printf("  budget cap: second tensor rejected with no room left "
           "(%zu of %zu KiB held) -> %s\n",
           ws.hot_bytes >> 10, ws.hot_budget >> 10, full_cap ? "pass" : "FAIL");
    if (!full_cap) failures++;

    /* eight unused passes keep it; the next flush runs the sweep */
    for (int i = 0; i < 8; i++) ws_warm_flush(&ws);
    const int kept = ws.adapt_segments == 1 && ws.adapt_demoted == 0 &&
                     ws_resident_ptr(&ws, off1, n) != NULL;
    ws_warm_flush(&ws);
    mh_stream_stats st;
    ws_stream_stats(&ws, &st);
    int reset = 0;
    for (int i = 0; i < ws.adapt_n; i++)
        if (ws.adapt[i].off == off1 && ws.adapt[i].n == n)
            reset = !ws.adapt[i].promoted && ws.adapt[i].hits == 0 &&
                    ws.adapt[i].wait_s == 0.0;
    const int demoted = kept && ws.adapt_demoted == 1 && ws.adapt_segments == 0 &&
                        ws.hot_bytes == 0 && ws.n_seg == 0 &&
                        ws_resident_ptr(&ws, off1, n) == NULL && reset &&
                        st.adapt_promoted == 1 && st.adapt_demoted == 1 &&
                        st.adaptive_segments == 0 && st.held_hot == 0;
    printf("  demotion: kept after eight unused passes %s, removed on the sweep "
           "%s, counters and feedback reset %s -> %s\n",
           kept ? "yes" : "NO", demoted ? "yes" : "NO", reset ? "yes" : "NO",
           demoted ? "pass" : "FAIL");
    if (!demoted) failures++;

    /* a tensor larger than the whole adaptive budget is rejected */
    ws.hot_budget = 4096;
    ws_adapt_note(&ws, &t2, 0.01);
    ws_adapt_note(&ws, &t2, 0.01);
    const int too_big = ws.adapt_promoted == 1 && ws.hot_bytes == 0 &&
                        ws_resident_ptr(&ws, off2, n) == NULL;
    printf("  budget cap: tensor larger than budget rejected %s -> %s\n",
           too_big ? "yes" : "NO", too_big ? "pass" : "FAIL");
    if (!too_big) failures++;

    /* the per-pass copy limit blocks one large promotion until the next pass */
    ws.hot_budget = (size_t)1 << 20;
    ws.adapt_pass_bytes = ((size_t)128 << 20) - n + 1;
    ws_adapt_note(&ws, &t2, 0.01);
    const int pass_cap = ws.adapt_promoted == 1 && ws.hot_bytes == 0 &&
                         ws_resident_ptr(&ws, off2, n) == NULL;
    ws.adapt_pass_bytes = 0;
    ws_adapt_note(&ws, &t2, 0.0);
    const void *p2 = ws_resident_ptr(&ws, off2, n);
    const int resumed = p2 != NULL && memcmp(p2, truth + off2, n) == 0 &&
                        ws.adapt_promoted == 2 && ws.adapt_segments == 1 &&
                        ws.hot_bytes <= ws.hot_budget;
    printf("  copy cap: 128 MiB pass limit blocks copy %s, next pass promotes %s "
           "-> %s\n", pass_cap ? "yes" : "NO", resumed ? "yes" : "NO",
           (pass_cap && resumed) ? "pass" : "FAIL");
    if (!(pass_cap && resumed)) failures++;

    ws_close(&ws);
    mh_free(truth);
    unlink(path);
    return failures;
}

/* --- --refcheck: a real model, a few layers at a time, against double ------ */

/* gemma: the per layer token embedding rows of every prompt position, as
 * fwd_ple_prepare builds them (projection of the token embedding, then the
 * token's own row, normed and scaled). The reference needs them in double, and
 * one layer at a time only reads its own slice. */
static double *gemma_ple_rows(mh_ws *ws, const mh_backend *be, const mh_model *m,
                              const int *ids, int np, const double *rows)
{
    const int L = (int)m->g.n_layer, pd = (int)m->g.ple_dim, ne = (int)m->g.n_embd;
    const size_t all = (size_t)L * (size_t)pd;
    float *proj_m = load_full(ws, be, m, m->idx_ple_proj);
    float *norm = load_full(ws, be, m, m->idx_ple_norm);
    float *x = mh_alloc(sizeof(float) * (size_t)ne);
    float *proj = mh_alloc(sizeof(float) * all);
    float *tok = mh_alloc(sizeof(float) * all);
    double *out = mh_alloc(sizeof(double) * all * (size_t)np);
    int ok = proj_m && norm && x && proj && tok && out;
    for (int i = 0; i < np && ok; i++) {
        for (int j = 0; j < ne; j++) x[j] = (float)rows[(size_t)i * (size_t)ne + j];
        if (ws_matvec(ws, be, &m->g.tensors[m->idx_ple_proj], x, proj) != 0) { ok = 0; break; }
        if (ws_read_row(ws, be, &m->g.tensors[m->idx_ple_tok], ids[i], tok) != 0) { ok = 0; break; }
        mh_ref_ple_row(ne, (double)m->g.eps, L, pd, norm, proj, tok,
                       out + (size_t)i * all);
    }
    mh_free(proj_m); mh_free(norm); mh_free(x); mh_free(proj); mh_free(tok);
    if (!ok) { mh_free(out); return NULL; }
    return out;
}

int run_refcheck(const char *path, int layers)
{
    char err[512] = { 0 };
    mh_model m;
    if (mh_model_load(&m, path, err, sizeof err) != 0) { MH_ERR("%s", err); return 1; }
    const int all = (int)m.g.n_layer;
    int L = layers > 0 ? layers : all;
    if (L > all) L = all;
    const int ne = (int)m.g.n_embd, nv = m.n_vocab;

    /* A model with a sliding window gets a prompt longer than the window, or the
     * window branch never runs. That is cheap only while a few layers are
     * checked, so a full depth run keeps the short prompt of 12 tokens. */
    /* every repetition carries its own number, so the tokens do not merge into
     * a few long ones and the prompt really passes the window */
    const int window_run = m.g.swa_window > 0 && L <= 4;
    const int reps = window_run ? ((int)m.g.swa_window + 40) / 11 + 2 : 0;
    char text[8192];
    size_t tl = 0;
    text[0] = 0;
    if (!window_run) {
        /* the short prompt the other models have always been checked with */
        snprintf(text, sizeof text, "What is the capital of France? Answer with one word.");
        tl = strlen(text);
    }
    for (int i = 0; i < reps && tl + 96 < sizeof text; i++)
        tl += (size_t)snprintf(text + tl, sizeof text - tl,
                               "Question %d: what is the capital of France? ", i + 1);
    mh_tokenizer *tok = tok_init(&m.g);
    int ids[2048];
    int np = tok ? tok_encode(tok, text, ids, window_run ? 2048 : 64) : 0;
    if (np <= 0) {
        MH_ERR("cannot tokenize the check text");
        if (tok) tok_free(tok);
        mh_model_free(&m);
        return 1;
    }
    int n_ctx = np + 8;
    if (n_ctx < 64) n_ctx = 64;
    if (n_ctx > 2048) n_ctx = 2048;

    mh_ws ws;
    if (ws_open(&ws, path, 16u << 20, -1, 0) != 0) {
        MH_ERR("cannot open the weights");
        mh_model_free(&m);
        return 1;
    }
    const mh_backend *be = g_be ? g_be : mh_backend_best();
    mh_ctx c;
    /* this check measures the math, so the k/v rows stay float: the 16-bit
     * cache has its own gate (the logit compare against the float run) */
    mh_kv_set16(0);
    if (fwd_init(&c, &m, &ws, be, n_ctx) != 0) {
        MH_ERR("cannot initialise the context");
        ws_close(&ws);
        mh_model_free(&m);
        return 1;
    }

    if (m.g.swa_window)
        printf("== reference check: %s, layers %d of %d, %d prompt tokens, window %u ==\n",
               m.g.arch, L, all, np, m.g.swa_window);
    else
        printf("== reference check: %s, layers %d of %d, %d prompt tokens ==\n",
               m.g.arch, L, all, np);
    printf("   one layer resident at a time, backend %s, rss %.0f MiB\n",
           be->name, (double)mh_rss_bytes() / 1048576.0);
    if (window_run && np <= (int)m.g.swa_window)
        printf("   note: the prompt is shorter than the window, so nothing was cut\n");

    int rc = 1, bad = 0;
    float  *fast = NULL;
    double *rows = NULL;
    double *rlog = NULL;
    double *ple = NULL;      /* gemma: the per layer rows of every position */
    int ple_all = 0;
    mh_ref_state gs;         /* gemma: the k/v of every layer, kept in order */
    int have_gs = 0;


    /* the fast path over the same positions: its logits, kept per position */
    fast = mh_alloc(sizeof(float) * (size_t)np * (size_t)nv);
    g_fwd_layer_limit = L;
    for (int pos = 0; pos < np && !bad; pos++) {
        float *lg = NULL;
        if (fwd_forward(&c, ids[pos], pos, &lg) != 0) bad = 1;
        else memcpy(fast + (size_t)pos * nv, lg, sizeof(float) * (size_t)nv);
    }
    g_fwd_layer_limit = 0;
    if (bad) { MH_ERR("the fast path failed"); goto done; }

    /* the same positions as double rows, then one layer at a time: a Kimi MoE
     * layer is 2.2 GiB as float and the model would need 64 GiB at once */
    rows = mh_alloc(sizeof(double) * (size_t)np * (size_t)ne);
    {
        float *rowf = mh_alloc(sizeof(float) * (size_t)ne);
        for (int pos = 0; pos < np && !bad; pos++) {
            if (ws_read_row(&ws, be, &m.g.tensors[m.idx_tok_embd], ids[pos], rowf) != 0) {
                MH_ERR("cannot read an embedding row");
                bad = 1;
                break;
            }
            for (int j = 0; j < ne; j++)
                rows[(size_t)pos * ne + j] = (double)rowf[j] * (double)m.embd_scale;
        }
        mh_free(rowf);
    }
    if (bad) goto done;

    if (m.is_ple) {
        ple = gemma_ple_rows(&ws, be, &m, ids, np, rows);
        if (!ple) { MH_ERR("cannot build the per layer token rows"); bad = 1; goto done; }
        ple_all = (int)m.g.n_layer * (int)m.g.ple_dim;
    }

    for (int l = 0; l < L; l++) {
        mh_ref_model rm;
        if (ref_model_from(&m, &ws, be, &rm, 1, l) != 0) {
            MH_ERR("cannot hold layer %d as float", l);
            ref_model_free(&rm, 1);
            bad = 1;
            break;
        }
        /* gemma shares k/v across layers, so its state must outlive one layer;
         * every other model needs only the caches of the layer in the slot */
        mh_ref_state rs;
        mh_ref_state *sp = &rs;
        if (m.is_ple) {
            if (!have_gs) { mh_ref_state_init(&gs, &rm, n_ctx); have_gs = 1; }
            sp = &gs;
            if (!gs.g_k || !gs.g_v) {
                MH_ERR("cannot hold the k/v rows");
                ref_model_free(&rm, 1);
                bad = 1;
                break;
            }
        } else {
            mh_ref_state_init(&rs, &rm, n_ctx);
        }
        if (m.is_ple)
            mh_ref_gemma_layer_rows(&rm, sp, np, rows,
                                    ple ? ple + (size_t)l * (size_t)m.g.ple_dim : NULL,
                                    ple_all);
        else
            for (int pos = 0; pos < np; pos++)
                mh_ref_layer_forward(&rm, sp, 0, pos, rows + (size_t)pos * (size_t)ne);
        if (!m.is_ple) mh_ref_state_free(&rs);
        ref_model_free(&rm, 1);
        if ((l + 1) % 5 == 0 || l + 1 == L)
            printf("   layers %d of %d done, rss %.0f MiB\n", l + 1, L,
                   (double)mh_rss_bytes() / 1048576.0);
    }
    if (bad) goto done;

    {
        mh_ref_model ro;
        if (ref_output_from(&m, &ws, be, &ro) != 0) {
            MH_ERR("cannot hold the output matrix as float");
            ref_model_free(&ro, 0);
            goto done;
        }
        rlog = mh_alloc(sizeof(double) * (size_t)nv);
        double worst_rel = 0.0, worst_abs_of_max = 0.0;
        int top1_diff = 0;
        for (int pos = 0; pos < np && !bad; pos++) {
            mh_ref_output_forward(&ro, rows + (size_t)pos * ne, rlog);
            const float *flog = fast + (size_t)pos * nv;
            double diff = 0.0, refmax = 0.0, wrel = 0.0;
            int ftop = 0, rtop = 0;
            for (int i = 0; i < nv; i++) {
                if (!isfinite(flog[i])) { bad = 1; break; }
                if (flog[i] > flog[ftop]) ftop = i;
                if (rlog[i] > rlog[rtop]) rtop = i;
                double a = fabs(rlog[i]);
                if (a > refmax) refmax = a;
                double d = fabs((double)flog[i] - rlog[i]);
                if (d > diff) diff = d;
                double e = d / (a > 1e-9 ? a : 1.0);
                if (e > wrel) wrel = e;
            }
            if (bad) break;
            if (ftop != rtop) top1_diff++;
            if (wrel > worst_rel) worst_rel = wrel;
            double of_max = refmax > 0.0 ? diff / refmax : 0.0;
            if (of_max > worst_abs_of_max) worst_abs_of_max = of_max;
            /* one line per position for the short prompt; a long window prompt
             * prints only where the two differ */
            if (np <= 64 || ftop != rtop || of_max > 1e-4)
                printf("   pos %2d: top-1 %s (%d vs %d), max logit %.1f, worst diff "
                       "%.2e = %.2e of max\n",
                       pos, ftop == rtop ? "same" : "DIFFERS", ftop, rtop, refmax, diff,
                       of_max);
        }
        printf("   worst over %d positions: %.2e of the largest logit (rel %.2e), top-1 %s\n",
               np, worst_abs_of_max, worst_rel,
               top1_diff ? "differs at some position" : "same everywhere");
        rc = (bad || worst_abs_of_max > 2e-4 || top1_diff) ? 1 : 0;
        printf("   %s\n", rc ? "FAIL" : "pass");
        ref_model_free(&ro, 0);
    }

done:
    if (have_gs) mh_ref_state_free(&gs);
    mh_free(ple);
    mh_free(rlog);
    mh_free(rows);
    mh_free(fast);
    if (tok) tok_free(tok);
    fwd_free(&c);
    ws_close(&ws);
    mh_model_free(&m);
    return rc;
}

/* The sampler decides every non-greedy token, and nothing else in the suite
 * called it. These three cases are the ones that were wrong: the anchor of the
 * softmax, the side of the nucleus cut, and the repeat penalty. */
static int selftest_sampler(void)
{
    int bad = 0;
    printf("\n== sampler ==\n");
    /* low temperature: the strongest logit must win, not the runner up */
    {
        int top = 0;
        for (int t = 0; t < 200; t++) {
            float lg[5] = { 2.0f, 1.9f, 0.0f, 0.0f, 0.0f };
            mh_sampler s;
            sampler_init(&s, (uint32_t)t + 1u);
            s.temp = 0.02f; s.top_p = 0.9f; s.top_k = 5;
            if (sampler_pick(&s, lg, 5, NULL, 0) == 0) top++;
        }
        printf("  temperature 0.02: id 0 taken %d of 200 %s\n", top,
               top == 200 ? "pass" : "FAIL");
        if (top != 200) bad = 1;
    }
    /* top_p 0.5 leaves only the strongest token of this spread */
    {
        int top = 0;
        for (int t = 0; t < 200; t++) {
            float lg[5] = { 4.0f, 3.5f, 3.0f, 2.5f, 0.0f };
            mh_sampler s;
            sampler_init(&s, (uint32_t)t + 1u);
            s.temp = 0.8f; s.top_p = 0.5f; s.top_k = 5;
            if (sampler_pick(&s, lg, 5, NULL, 0) == 0) top++;
        }
        printf("  top_p 0.5: id 0 taken %d of 200 %s\n", top,
               top == 200 ? "pass" : "FAIL");
        if (top != 200) bad = 1;
    }
    /* the penalty must be able to push a used token below a fresh one */
    {
        float lg[3] = { 0.5f, 2.0f, 0.1f };
        const int recent[1] = { 1 };
        mh_sampler s;
        sampler_init(&s, 7u);
        s.temp = 0.0f;
        s.repeat_penalty = 10.0f;
        const int id = sampler_pick(&s, lg, 3, recent, 1);
        printf("  repeat penalty 10 on a used token: id %d %s\n", id,
               id == 0 ? "pass" : "FAIL");
        if (id != 0) bad = 1;
    }
    return bad;
}

static int selftest_grammar(void)
{
    int bad = 0;
    printf("\n== grammar and chat template ==\n");
    char err[256] = { 0 };
    if (chat_template_selftest(err, sizeof err) != 0) {
        printf("  chat template: FAIL %s\n", err);
        bad = 1;
    } else {
        printf("  chat template: ok\n");
    }
    mh_grammar *g = mh_grammar_parse_gbnf(
        "root ::= \"{\" \"\\\"ok\\\"\" \":\" (\"true\" | \"false\") \"}\"", NULL, err, sizeof err);
    if (!g) {
        printf("  gbnf parse: FAIL %s\n", err);
        return 1;
    }
    int ok1 = mh_grammar_advance_text(g, "{\"ok\":true}", 11) == 0 && mh_grammar_accepts_eos(g);
    mh_grammar_free(g);
    g = mh_grammar_parse_gbnf(
        "root ::= \"{\" \"\\\"ok\\\"\" \":\" (\"true\" | \"false\") \"}\"", NULL, err, sizeof err);
    int bad1 = g && mh_grammar_advance_text(g, "{\"ok\":nope}", 11) != 0;
    if (g) mh_grammar_free(g);
    g = mh_grammar_from_json_schema(
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},"
        "\"required\":[\"a\"],\"additionalProperties\":false}", err, sizeof err);
    int ok2 = g && mh_grammar_advance_text(g, "{\"a\":12}", 8) == 0 && mh_grammar_accepts_eos(g);
    if (g) mh_grammar_free(g);
    printf("  gbnf accept/reject/json schema: %s %s %s\n",
           ok1 ? "ok" : "FAIL", bad1 ? "ok" : "FAIL", ok2 ? "ok" : "FAIL");
    if (!ok1 || !bad1 || !ok2) bad = 1;
    return bad;
}

typedef struct {
    char r[256], c[256];
    size_t rn, cn;
} reason_check;

static void reason_check_emit(void *ud, int reasoning, const char *t, size_t n)
{
    reason_check *k = ud;
    char *dst = reasoning ? k->r : k->c;
    size_t *len = reasoning ? &k->rn : &k->cn;
    if (*len + n < 255) {
        memcpy(dst + *len, t, n);
        *len += n;
        dst[*len] = 0;
    }
}

static int reason_case(const char *in, size_t chunk, const char *want_r, const char *want_c)
{
    mh_reason r;
    reason_check k;
    memset(&k, 0, sizeof k);
    mh_reason_init(&r);
    const size_t len = strlen(in);
    for (size_t i = 0; i < len; i += chunk) {
        size_t n = len - i < chunk ? len - i : chunk;
        mh_reason_feed(&r, in + i, n, reason_check_emit, &k);
    }
    mh_reason_finish(&r, reason_check_emit, &k);
    return strcmp(k.r, want_r) == 0 && strcmp(k.c, want_c) == 0;
}

static int selftest_reason(void)
{
    int bad = 0;
    printf("\n== reasoning splitter ==\n");
    struct { const char *in; size_t chunk; const char *r, *c; } cs[] = {
        { "Hello", 2, "", "Hello" },
        { "<think>one two</think>\nAnswer", 1, "one two", "\nAnswer" },
        { "\xe2\x97\x81" "think" "\xe2\x96\xb7" "why"
          "\xe2\x97\x81" "/think" "\xe2\x96\xb7" "yes", 2, "why", "yes" },
        { "  \n<think>x</think>", 1, "x", "" },
        { "hello <think>", 3, "", "hello <think>" },
        { "<think>unfinished", 1, "unfinished", "" },
        { " \n\nanswer", 1, "", " \n\nanswer" },
        { "abc<thi", 2, "", "abc<thi" },
    };
    for (size_t i = 0; i < MH_ARRAY_LEN(cs); i++) {
        if (!reason_case(cs[i].in, cs[i].chunk, cs[i].r, cs[i].c)) {
            printf("  case %zu: FAIL\n", i);
            bad = 1;
        }
    }
    printf("  markers, whitespace, chunks: %s\n", bad ? "FAIL" : "pass");
    {
        struct { const char *p, *in; size_t chunk; const char *r, *c; } ps[] = {
            { "ask <think>", "step one</think>answer", 1, "step one", "answer" },
            { "<think></think>", "plain", 2, "", "plain" },
            { "<|im_assistant|>assistant<|im_middle|>\xe2\x97\x81" "think" "\xe2\x96\xb7",
              "reason\xe2\x97\x81" "/think" "\xe2\x96\xb7" "done", 2, "reason", "done" },
            { "ask <think>", "no close yet", 1, "no close yet", "" },
            { "<think>x</think> question", "answer", 1, "", "answer" },
        };
        int pbad = 0;
        for (size_t i = 0; i < MH_ARRAY_LEN(ps); i++) {
            mh_reason r;
            reason_check k;
            memset(&k, 0, sizeof k);
            mh_reason_from_prompt(&r, ps[i].p);
            const size_t len = strlen(ps[i].in);
            for (size_t j = 0; j < len; j += ps[i].chunk) {
                size_t n = len - j < ps[i].chunk ? len - j : ps[i].chunk;
                mh_reason_feed(&r, ps[i].in + j, n, reason_check_emit, &k);
            }
            mh_reason_finish(&r, reason_check_emit, &k);
            if (strcmp(k.r, ps[i].r) != 0 || strcmp(k.c, ps[i].c) != 0) {
                printf("  prompt case %zu: FAIL\n", i);
                pbad = 1;
            }
        }
        printf("  prompt-opened think blocks: %s\n", pbad ? "FAIL" : "pass");
        bad |= pbad;
    }
    return bad;
}

int run_selftest(void)
{
    printf("== cpu ==\n");
    mh_cpu_print(stdout);
    printf("\n== memory ==\n");
    printf("total ram:  %.1f GiB\n", (double)mh_total_ram() / 1073741824.0);
    printf("avail ram:  %.1f GiB\n", (double)mh_avail_ram() / 1073741824.0);

    printf("\n== backends ==\n");
    mh_backend_list(stdout);

    printf("\n== op checks against the double reference ==\n");
    const mh_backend *all[] = { &mh_be_scalar, &mh_be_sse2, &mh_be_sse41,
                                &mh_be_avx, &mh_be_avx2, &mh_be_avx512 };
    int failures = 0, ran = 0;
    for (int i = 0; i < MH_ARRAY_LEN(all); i++) {
        const mh_backend *b = all[i];
        if (!mh_backend_usable(b)) {
            printf("  %-8s skipped: %s not usable on this cpu\n", b->name, b->req);
            continue;
        }
        char msg[256];
        int f = mh_ref_check_backend(b, 1, msg, sizeof msg);
        printf("  %-8s %s\n", b->name, msg);
        failures += f;
        ran++;
    }
    printf("\n== int8 activation kernel for Q4_K (opt-in, own error limit) ==\n");
    /* the same question the matvec selection asks. A backend that keeps its
     * int8 kernel off on this cpu is skipped, not failed: the kernel is not
     * in use, so a failure here would say nothing about the engine. */
    const mh_backend *bi = mh_backend_best();
    if (mh_backend_i8_level(bi) <= 0) {
        if (bi == &mh_be_avx512)
            printf("  skipped: backend avx512 keeps its int8 kernel off until it "
                   "passes here (MH_I8_AVX512=1 turns it on)\n");
        else
            printf("  skipped: backend %s has no int8 kernel this cpu can run\n", bi->name);
    } else {
        char msg[256];
        failures += mh_ref_check_q4_k_i8(bi, 0, msg, sizeof msg);
        printf("  %s\n", msg);
    }

    failures += selftest_store();
    failures += selftest_slot_pin();
    failures += selftest_adapt();
    failures += selftest_sampler();
    failures += selftest_grammar();
    failures += selftest_reason();

    printf("\n== disk (weight streaming speed) ==\n");
    bench_io();
    printf("\nrss now: %.1f MiB\n", (double)mh_rss_bytes() / 1048576.0);

    printf("\n%d backend(s) ran, %d failure(s)\n", ran, failures);
    return failures;
}

static double bench_dot(const mh_backend *b, int n, int iters)
{
    float *a = mh_alloc(sizeof(float) * n), *c = mh_alloc(sizeof(float) * n);
    for (int i = 0; i < n; i++) { a[i] = (float)(i % 17) * 0.01f; c[i] = (float)(i % 13) * 0.02f; }
    volatile float sink = 0.0f;
    double t0 = mh_now();
    for (int it = 0; it < iters; it++) sink += b->dot_f32(a, c, n);
    double dt = mh_now() - t0;
    free(a); free(c);
    return (double)iters * n * 2.0 / dt / 1e9; /* GFLOP/s */
}

static double bench_matvec(const mh_backend *b, int n_out, int n_in, int iters)
{
    float *W = mh_alloc(sizeof(float) * (size_t)n_out * n_in);
    float *x = mh_alloc(sizeof(float) * n_in);
    float *y = mh_alloc(sizeof(float) * n_out);
    for (int i = 0; i < n_out * n_in; i++) W[i] = (float)(i % 29) * 0.001f;
    for (int i = 0; i < n_in; i++) x[i] = (float)(i % 11) * 0.01f;
    double t0 = mh_now();
    for (int it = 0; it < iters; it++) b->matvec_f32(y, W, x, n_out, n_in);
    double dt = mh_now() - t0;
    double bytes = (double)n_out * n_in * sizeof(float) * iters;
    free(W); free(x); free(y);
    return bytes / dt / 1e9; /* GB/s of weight traffic */
}

/* one quantized matvec, GB/s of weight bytes. Shape 5632x2048 is the size the
 * 7B..14B feed-forward matrices use, so a kernel regression shows here. */
/* one matvec, or one two-token matvec when pair is set, in GB/s of the
 * weight bytes the kernel reads (the pair kernel still reads them once) */
static double bench_fmt_x(const mh_backend *b, int type, int n_out, int n_in, int pair)
{
    size_t rb = mh_type_row_bytes(type, n_in);
    if (!rb) return -1.0;
    void (*mv)(float *, const void *, const float *, int, int) = NULL;
    void (*mv2)(float *, float *, const void *, const float *, const float *, int, int) = NULL;
    switch (type) {
    case MH_T_F16:  mv = b->matvec_f16;  mv2 = b->matvec_f16_2;  break;
    case MH_T_BF16: mv = b->matvec_bf16; mv2 = b->matvec_bf16_2; break;
    case MH_T_Q4_0: mv = b->matvec_q4_0; mv2 = b->matvec_q4_0_2; break;
    case MH_T_Q5_0: mv = b->matvec_q5_0; mv2 = b->matvec_q5_0_2; break;
    case MH_T_Q8_0: mv = b->matvec_q8_0; mv2 = b->matvec_q8_0_2; break;
    case MH_T_Q4_K: mv = b->matvec_q4_k; mv2 = b->matvec_q4_k_2; break;
    case MH_T_Q6_K: mv = b->matvec_q6_k; mv2 = b->matvec_q6_k_2; break;
    case MH_T_Q2_K: mv = b->matvec_q2_k; mv2 = b->matvec_q2_k_2; break;
    case MH_T_Q3_K: mv = b->matvec_q3_k; mv2 = b->matvec_q3_k_2; break;
    case MH_T_Q5_K: mv = b->matvec_q5_k; mv2 = b->matvec_q5_k_2; break;
    }
    if (pair ? !mv2 : !mv) return -1.0;
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *x = mh_alloc(sizeof(float) * (size_t)n_in);
    float *x2 = mh_alloc(sizeof(float) * (size_t)n_in);
    float *y = mh_alloc(sizeof(float) * (size_t)n_out);
    float *y2 = mh_alloc(sizeof(float) * (size_t)n_out);
    if (type == MH_T_F16 || type == MH_T_BF16) {
        /* plain values, not the random bytes the packed formats take */
        const uint16_t one = type == MH_T_F16 ? 0x3C00u : 0x3F80u;
        for (size_t k = 0; k + 1 < rb * (size_t)n_out; k += 2) memcpy(W + k, &one, 2);
    } else {
        for (size_t i = 0; i < rb * (size_t)n_out; i++) W[i] = (unsigned char)(i * 37u);
    }
    for (int i = 0; i < n_in; i++) x[i] = 0.01f * (float)(i % 7);
    for (int i = 0; i < n_in; i++) x2[i] = 0.013f * (float)(i % 5);
    /* a working set bigger than L3 comes from memory, so a big matrix needs
     * fewer passes to give a stable number */
    const int big = rb * (size_t)n_out > (16u << 20);
    const int iters = big ? 3 : 8;
    const int reps  = big ? 6 : 5;
    double best = 0.0;
    for (int rpt = 0; rpt < reps; rpt++) {
        double t0 = mh_now();
        if (pair)
            for (int it = 0; it < iters; it++) mv2(y, y2, W, x, x2, n_out, n_in);
        else
            for (int it = 0; it < iters; it++) mv(y, W, x, n_out, n_in);
        double dt = mh_now() - t0;
        double g = (double)rb * (size_t)n_out * (double)iters / dt / 1e9;
        if (g > best) best = g;
    }
    free(W); free(x); free(x2); free(y); free(y2);
    return best;
}

/* four tokens on one Q4_K decode, in GB/s of weight bytes */
static double bench_q4_k4(const mh_backend *b, int n_out, int n_in)
{
    if (!b->matvec_q4_k_4) return -1.0;
    size_t rb = mh_type_row_bytes(MH_T_Q4_K, n_in);
    if (!rb) return -1.0;
    unsigned char *W = mh_alloc(rb * (size_t)n_out);
    float *x[4], *y[4];
    for (int k = 0; k < 4; k++) {
        x[k] = mh_alloc(sizeof(float) * (size_t)n_in);
        y[k] = mh_alloc(sizeof(float) * (size_t)n_out);
        for (int i = 0; i < n_in; i++) x[k][i] = 0.01f * (float)((i + k) % 7);
    }
    for (size_t i = 0; i < rb * (size_t)n_out; i++) W[i] = (unsigned char)(i * 37u);
    double best = 0.0;
    for (int rpt = 0; rpt < 6; rpt++) {
        double t0 = mh_now();
        for (int it = 0; it < 3; it++)
            b->matvec_q4_k_4(y[0], y[1], y[2], y[3], W, x[0], x[1], x[2], x[3], n_out, n_in);
        double dt = mh_now() - t0;
        double g = (double)rb * (size_t)n_out * 3.0 / dt / 1e9;
        if (g > best) best = g;
    }
    for (int k = 0; k < 4; k++) { free(x[k]); free(y[k]); }
    free(W);
    return best;
}

static void bench_formats(void)
{
    const int types[] = { MH_T_F16, MH_T_BF16, MH_T_Q4_0, MH_T_Q4_K, MH_T_Q6_K,
                          MH_T_Q8_0, MH_T_Q5_0, MH_T_Q2_K, MH_T_Q3_K, MH_T_Q5_K };
    const int n_in = 5632, n_out = 2048;
    printf("\n== quantized matvec, %dx%d, best of 5 (GB/s of weight bytes) ==\n", n_in, n_out);
    const mh_backend *all[] = { &mh_be_scalar, &mh_be_sse2, &mh_be_sse41,
                                &mh_be_avx, &mh_be_avx2, &mh_be_avx512 };
    /* the pair table uses a matrix bigger than L3, because that is the case a
     * prompt slice meets: the second token would otherwise read the same
     * weights from memory again */
    const int n_in2 = 5632, n_out2 = 8192;
    double one[8][16], two[8][16], base[8][16];
    for (int i = 0; i < (int)MH_ARRAY_LEN(all); i++) {
        const mh_backend *b = all[i];
        for (int t = 0; t < (int)MH_ARRAY_LEN(types); t++) {
            one[i][t] = two[i][t] = base[i][t] = -1.0;
            if (!mh_backend_usable(b)) continue;
            one[i][t] = bench_fmt_x(b, types[t], n_out, n_in, 0);
            two[i][t] = bench_fmt_x(b, types[t], n_out2, n_in2, 1);
            if (two[i][t] >= 0.0) base[i][t] = bench_fmt_x(b, types[t], n_out2, n_in2, 0);
        }
    }
    for (int table = 0; table < 3; table++) {
        if (table == 1)
            printf("\n== two tokens per decode, %dx%d (bigger than L3), best of 3 (GB/s of weight bytes) ==\n",
                   n_in2, n_out2);
        if (table == 2)
            printf("\n== pair gain per token at %dx%d (percent, more is better) ==\n",
                   n_in2, n_out2);
        printf("%-8s", "backend");
        for (int t = 0; t < (int)MH_ARRAY_LEN(types); t++)
            printf(" %7s", mh_type(types[t])->name);
        printf("\n");
        for (int i = 0; i < (int)MH_ARRAY_LEN(all); i++) {
            const mh_backend *b = all[i];
            printf("%-8s", b->name);
            if (!mh_backend_usable(b)) {
                for (int t = 0; t < (int)MH_ARRAY_LEN(types); t++) printf(" %7s", "-");
                printf("  not usable\n");
                continue;
            }
            for (int t = 0; t < (int)MH_ARRAY_LEN(types); t++) {
                double a = one[i][t], c = two[i][t];
                if (table == 0) printf(" %7.2f", a);
                else if (table == 1) {
                    if (c < 0.0) printf(" %7s", "-");
                    else printf(" %7.2f", c);
                } else {
                    double s = base[i][t];
                    if (c < 0.0 || s <= 0.0) printf(" %6s", "-");
                    else printf(" %6.0f%%", 100.0 * (2.0 * c / s - 1.0));
                }
            }
            printf("\n");
        }
    }
    printf("note: GB/s counts the packed weight bytes the kernel reads.\n");
    printf("      The pair kernel does two tokens on one read of the weights, so\n");
    printf("      its GB/s is per read, not per token: the gain line already applies\n");
    printf("      that. 100%% means the second token added no time at all.\n");
    printf("      F16 and BF16 are fused too: the 2 bytes become a float inside the dot loop.\n");

    /* a fourth token: does one more vector pay for eight live accumulators? */
    printf("\n== Q4_K four tokens per decode, %dx%d, best of 6 ==\n", n_in2, n_out2);
    printf("%-8s %10s %10s %11s\n", "backend", "2 tok GB/s", "4 tok GB/s", "gain/token");
    for (int i = 0; i < (int)MH_ARRAY_LEN(all); i++) {
        const mh_backend *b = all[i];
        double g2 = two[i][3];   /* types[3] is Q4_K */
        double g4 = mh_backend_usable(b) ? bench_q4_k4(b, n_out2, n_in2) : -1.0;
        if (g4 < 0.0 || g2 <= 0.0) {
            printf("%-8s %10s %10s %11s\n", b->name, "-", "-", "-");
            continue;
        }
        printf("%-8s %10.2f %10.2f %10.0f%%\n", b->name, g2, g4, 100.0 * (2.0 * g4 / g2 - 1.0));
    }
    printf("note: gain/token compares the four-token kernel with the two-token one;\n");
    printf("      100%% means the last two tokens added no time.\n");
}

int run_bench(void)
{
    printf("== per backend throughput (this cpu only) ==\n");
    printf("%-8s %-12s %-12s\n", "backend", "dot GFLOP/s", "matvec GB/s");
    const mh_backend *all[] = { &mh_be_scalar, &mh_be_sse2, &mh_be_sse41,
                                &mh_be_avx, &mh_be_avx2, &mh_be_avx512 };
    for (int i = 0; i < MH_ARRAY_LEN(all); i++) {
        if (!mh_backend_usable(all[i])) {
            printf("%-8s %-12s %-12s\n", all[i]->name, "(not usable)", "(not usable)");
            continue;
        }
        double g = 0.0, gb = 0.0;
        for (int rpt = 0; rpt < 3; rpt++) {
            double x = bench_dot(all[i], 4096, 8000);
            if (x > g) g = x;
        }
        for (int rpt = 0; rpt < 2; rpt++) {
            double x = bench_matvec(all[i], 512, 2048, 100);
            if (x > gb) gb = x;
        }
        printf("%-8s %-12.2f %-12.2f\n", all[i]->name, g, gb);
    }
    printf("\nnote: matvec GB/s is weight bytes read per second from cache, not disk.\n");
    bench_formats();
    return 0;
}

/* --- tiny model end to end ------------------------------------------------- */

static float *load_full(mh_ws *ws, const mh_backend *be, const mh_model *m, int idx)
{
    const mh_tensor *t = &m->g.tensors[idx];
    /* the expert tensors are three dimensional, so every axis counts here */
    size_t n = (size_t)t->ne[0] * (t->ne[1] ? t->ne[1] : 1) *
               (t->ne[2] ? t->ne[2] : 1) * (t->ne[3] ? t->ne[3] : 1);
    float *p = mh_alloc(sizeof(float) * n);
    if (ws_load_full(ws, be, t, p) != 0) { free(p); return NULL; }
    return p;
}

static void free_paths(float **p, int L)
{
    if (!p) return;
    for (int l = 0; l < L; l++) mh_free(p[l]);
    mh_free(p);
}

static void ref_model_free(mh_ref_model *rm, int L)
{
    mh_free(rm->tok_embd);
    mh_free(rm->norm_out);
    mh_free(rm->output);
    for (int l = 0; l < L; l++) {
        mh_free(rm->attn_norm[l]); mh_free(rm->norm_ffn[l]);
        mh_free(rm->wq[l]); mh_free(rm->wk[l]); mh_free(rm->wv[l]); mh_free(rm->wo[l]);
        mh_free(rm->w1[l]); mh_free(rm->w3[l]); mh_free(rm->w2[l]);
    }
    if (rm->q_norm)
        for (int l = 0; l < L; l++) { mh_free(rm->q_norm[l]); mh_free(rm->k_norm[l]); }
    if (rm->bq)
        for (int l = 0; l < L; l++) { mh_free(rm->bq[l]); mh_free(rm->bk[l]); mh_free(rm->bv[l]); }
    if (rm->post_attn)
        for (int l = 0; l < L; l++) {
            mh_free(rm->post_attn[l]); mh_free(rm->post_ffw[l]); mh_free(rm->post_ple[l]);
            mh_free(rm->inp_gate[l]); mh_free(rm->proj[l]);
        }
    mh_free(rm->post_attn); mh_free(rm->post_ffw); mh_free(rm->post_ple);
    mh_free(rm->inp_gate); mh_free(rm->proj); mh_free(rm->lscale);
    free_paths(rm->w_in, L); free_paths(rm->w_ck, L); free_paths(rm->w_co, L);
    free_paths(rm->w_ag, L); free_paths(rm->post_a, L); free_paths(rm->post_f, L);
    mh_free(rm->attn_norm); mh_free(rm->norm_ffn);
    mh_free(rm->wq); mh_free(rm->wk); mh_free(rm->wv); mh_free(rm->wo);
    mh_free(rm->w1); mh_free(rm->w3); mh_free(rm->w2);
    mh_free(rm->q_norm); mh_free(rm->k_norm);
    mh_free(rm->bq); mh_free(rm->bk); mh_free(rm->bv);
    free_paths(rm->kv_a, L); free_paths(rm->kb, L);
    free_paths(rm->vb, L); free_paths(rm->kv_a_norm, L);
    free_paths(rm->gate_inp, L); free_paths(rm->gate_inp_bias, L);
    free_paths(rm->gate_exps, L); free_paths(rm->up_exps, L); free_paths(rm->down_exps, L);
    free_paths(rm->gate_sh, L); free_paths(rm->up_sh, L); free_paths(rm->down_sh, L);
    memset(rm, 0, sizeof *rm);
}

/* only the final norm and the output matrix, as float: the last step of a
 * check that keeps one layer at a time */
static int ref_output_from(const mh_model *m, mh_ws *ws, const mh_backend *be, mh_ref_model *rm)
{
    memset(rm, 0, sizeof *rm);
    rm->n_vocab = m->n_vocab;
    rm->n_embd = (int)m->g.n_embd;
    rm->eps = (double)m->g.eps;
    rm->norm_out = load_full(ws, be, m, m->idx_out_norm);
    rm->output = load_full(ws, be, m, m->idx_output);
    rm->logit_softcap = m->logit_softcap;
    return (rm->norm_out && rm->output) ? 0 : -1;
}

/* `only_layer` >= 0 loads that one layer into slot 0 and leaves the common
 * tensors out, so a model whose weights never fit as float can still go
 * through the reference a layer at a time */
static int ref_model_from(const mh_model *m, mh_ws *ws, const mh_backend *be, mh_ref_model *rm,
                          int layers, int only_layer)
{
    memset(rm, 0, sizeof *rm);
    int L = only_layer >= 0 ? 1
          : (layers > 0 && layers < (int)m->g.n_layer) ? layers : (int)m->g.n_layer;
    rm->base_layer = only_layer > 0 ? only_layer : 0;
    rm->n_vocab = m->n_vocab;
    rm->n_embd = (int)m->g.n_embd;
    rm->n_layer = L;
    rm->n_head = (int)m->g.n_head;
    rm->n_head_kv = (int)m->g.n_head_kv;
    rm->hd = m->head_dim;
    rm->n_ff = (int)m->g.n_ff;
    rm->eps = (double)m->g.eps;
    rm->theta = (double)m->g.rope_theta;
    rm->rope_scale = (double)m->g.rope_scale;
    rm->rope_adj = strcmp(m->g.arch, "llama") == 0;

    if (only_layer < 0) {
        rm->tok_embd = load_full(ws, be, m, m->idx_tok_embd);
        rm->norm_out = load_full(ws, be, m, m->idx_out_norm);
        rm->output = load_full(ws, be, m, m->idx_output);
    }
    rm->attn_norm = mh_alloc(sizeof(float *) * L);
    rm->norm_ffn = mh_alloc(sizeof(float *) * L);
    rm->wq = mh_alloc(sizeof(float *) * L);
    rm->wk = mh_alloc(sizeof(float *) * L);
    rm->wv = mh_alloc(sizeof(float *) * L);
    rm->wo = mh_alloc(sizeof(float *) * L);
    rm->w1 = mh_alloc(sizeof(float *) * L);
    rm->w3 = mh_alloc(sizeof(float *) * L);
    rm->w2 = mh_alloc(sizeof(float *) * L);
    rm->q_norm = m->has_qk_norm ? mh_alloc(sizeof(float *) * L) : NULL;
    rm->k_norm = m->has_qk_norm ? mh_alloc(sizeof(float *) * L) : NULL;
    rm->bq = m->has_bias ? mh_alloc(sizeof(float *) * L) : NULL;
    rm->bk = m->has_bias ? mh_alloc(sizeof(float *) * L) : NULL;
    rm->bv = m->has_bias ? mh_alloc(sizeof(float *) * L) : NULL;

    /* gemma 4: own block. The layer widths, the k/v source, the window and the
     * rope theta come from the model; the norms, the gate and the projection of
     * the per layer input are loaded per layer like every other tensor. */
    if (m->is_ple) {
        rm->is_gemma = 1;
        rm->n_layer_file = (int)m->g.n_layer;
        rm->hd = m->max_hd;
        rm->n_ff = m->max_ff;
        rm->ple_dim = (int)m->g.ple_dim;
        rm->swa_window = (int)m->g.swa_window;
        rm->n_swa = m->g.n_swa;
        rm->swa = m->g.swa;
        rm->hd_l = m->hd_layer;
        rm->ff_l = m->ff_layer;
        rm->kv_src = m->kv_src;
        rm->theta_l = m->theta_layer;
        rm->logit_softcap = m->logit_softcap;
        rm->post_attn = mh_alloc(sizeof(float *) * L);
        rm->post_ffw = mh_alloc(sizeof(float *) * L);
        rm->post_ple = mh_alloc(sizeof(float *) * L);
        rm->inp_gate = mh_alloc(sizeof(float *) * L);
        rm->proj = mh_alloc(sizeof(float *) * L);
        rm->lscale = mh_alloc(sizeof(float) * L);
        if (!rm->post_attn || !rm->post_ffw || !rm->post_ple || !rm->inp_gate ||
            !rm->proj || !rm->lscale) return -1;
        /* the tensors are loaded below, with the rest of the layer */
        for (int l = 0; l < L; l++) rm->lscale[l] = 1.0f;
    }

    /* lfm3: a hybrid stack. A conv layer has no q/k/v at all, so only the
     * sandwich norms and the feed forward are common to every layer. */
    if (m->is_lfm3) {
        rm->is_lfm3 = 1;
        rm->ck = (int)m->g.shortconv;
        rm->lfm_win = (int)m->g.swa_window;
        rm->lfm_nswa = m->g.n_swa;
        rm->lfm_conv = m->is_conv;
        rm->lfm_nkv = m->nf_kv;
        rm->lfm_swa = m->g.swa;
        rm->theta_l = m->theta_layer;
        rm->rot_pairs = rm->hd / 2;
        if (m->idx_rope_freqs >= 0) {
            float *f = load_full(ws, be, m, m->idx_rope_freqs);
            if (!f) return -1;
            int pairs = 0;
            for (int i = 0; i < rm->hd / 2; i++) if (f[i] < 1e9f) pairs++;
            mh_free(f);
            if (pairs > 0 && pairs <= rm->hd / 2) rm->rot_pairs = pairs;
        }
        rm->w_in = mh_alloc(sizeof(float *) * L);
        rm->w_ck = mh_alloc(sizeof(float *) * L);
        rm->w_co = mh_alloc(sizeof(float *) * L);
        rm->w_ag = mh_alloc(sizeof(float *) * L);
        rm->post_a = mh_alloc(sizeof(float *) * L);
        rm->post_f = mh_alloc(sizeof(float *) * L);
        if (!rm->w_in || !rm->w_ck || !rm->w_co || !rm->w_ag || !rm->post_a || !rm->post_f)
            return -1;
        for (int l = 0; l < L; l++)
            rm->w_in[l] = rm->w_ck[l] = rm->w_co[l] = NULL;
        for (int l = 0; l < L; l++) rm->w_ag[l] = rm->post_a[l] = rm->post_f[l] = NULL;
    }

    /* the two new blocks carry their own settings, and the reference picks its
     * branches from them exactly like the fast path does */
    rm->is_mla = m->is_mla;
    rm->is_moe = m->is_moe;
    if (m->is_mla) {
        rm->kv_lora = (int)m->g.kv_lora;
        rm->k_mla = (int)m->g.k_mla;
        rm->v_mla = (int)m->g.v_mla;
        rm->rd = (int)m->g.rope_dim;
        rm->kv_a = mh_alloc(sizeof(float *) * L);
        rm->kb = mh_alloc(sizeof(float *) * L);
        rm->vb = mh_alloc(sizeof(float *) * L);
        rm->kv_a_norm = mh_alloc(sizeof(float *) * L);
        if (!rm->kv_a || !rm->kb || !rm->vb || !rm->kv_a_norm) return -1;
        for (int l = 0; l < L; l++) {
            const int src = only_layer >= 0 ? only_layer : l;
            rm->kv_a[l] = load_full(ws, be, m, m->idx_kv_a[src]);
            rm->kb[l] = load_full(ws, be, m, m->idx_kb[src]);
            rm->vb[l] = load_full(ws, be, m, m->idx_vb[src]);
            rm->kv_a_norm[l] = load_full(ws, be, m, m->idx_kv_a_norm[src]);
            if (!rm->kv_a[l] || !rm->kb[l] || !rm->vb[l] || !rm->kv_a_norm[l]) return -1;
        }
    }
    if (m->is_moe) {
        rm->n_expert = (int)m->g.n_expert;
        rm->n_used = (int)m->g.n_expert_used;
        rm->n_ff_exp = (int)m->g.n_ff_exp;
        rm->n_shared = (int)m->g.n_expert_shared;
        rm->n_dense = (int)m->g.n_dense;
        rm->expert_scale = (double)m->g.expert_scale;
        rm->expert_norm = (double)m->g.expert_norm;
        rm->gating = (double)m->g.gating_func;
        rm->gate_inp = mh_alloc(sizeof(float *) * L);
        rm->gate_inp_bias = mh_alloc(sizeof(float *) * L);
        rm->gate_exps = mh_alloc(sizeof(float *) * L);
        rm->up_exps = mh_alloc(sizeof(float *) * L);
        rm->down_exps = mh_alloc(sizeof(float *) * L);
        rm->gate_sh = mh_alloc(sizeof(float *) * L);
        rm->up_sh = mh_alloc(sizeof(float *) * L);
        rm->down_sh = mh_alloc(sizeof(float *) * L);
        if (!rm->gate_inp || !rm->gate_inp_bias || !rm->gate_exps || !rm->up_exps ||
            !rm->down_exps || !rm->gate_sh || !rm->up_sh || !rm->down_sh) return -1;
        for (int l = 0; l < L; l++) {
            const int src = only_layer >= 0 ? only_layer : l;
            rm->gate_inp[l] = rm->gate_inp_bias[l] = NULL;
            rm->gate_exps[l] = rm->up_exps[l] = rm->down_exps[l] = NULL;
            rm->gate_sh[l] = rm->up_sh[l] = rm->down_sh[l] = NULL;
            if (src < rm->n_dense) continue;
            rm->gate_inp[l] = load_full(ws, be, m, m->idx_gate_inp[src]);
            rm->gate_exps[l] = load_full(ws, be, m, m->idx_gate_exps[src]);
            rm->up_exps[l] = load_full(ws, be, m, m->idx_up_exps[src]);
            rm->down_exps[l] = load_full(ws, be, m, m->idx_down_exps[src]);
            if (!rm->gate_inp[l] || !rm->gate_exps[l] || !rm->up_exps[l] || !rm->down_exps[l])
                return -1;
            if (m->idx_gate_inp_bias[src] >= 0) {
                rm->gate_inp_bias[l] = load_full(ws, be, m, m->idx_gate_inp_bias[src]);
                if (!rm->gate_inp_bias[l]) return -1;
            }
            if (rm->n_shared > 0) {
                rm->gate_sh[l] = load_full(ws, be, m, m->idx_gate_sh[src]);
                rm->up_sh[l] = load_full(ws, be, m, m->idx_up_sh[src]);
                rm->down_sh[l] = load_full(ws, be, m, m->idx_down_sh[src]);
                if (!rm->gate_sh[l] || !rm->up_sh[l] || !rm->down_sh[l]) return -1;
            }
        }
    }
    /* start empty, so a half loaded model can still be freed */
    if (rm->attn_norm && rm->norm_ffn && rm->wq && rm->wk && rm->wv && rm->wo &&
        rm->w1 && rm->w3 && rm->w2)
        for (int l = 0; l < L; l++) {
            rm->attn_norm[l] = rm->norm_ffn[l] = NULL;
            rm->wq[l] = rm->wk[l] = rm->wv[l] = rm->wo[l] = NULL;
            rm->w1[l] = rm->w3[l] = rm->w2[l] = NULL;
            if (rm->q_norm) { rm->q_norm[l] = NULL; rm->k_norm[l] = NULL; }
            if (rm->bq) { rm->bq[l] = rm->bk[l] = rm->bv[l] = NULL; }
            if (rm->post_attn) {
                rm->post_attn[l] = rm->post_ffw[l] = rm->post_ple[l] = NULL;
                rm->inp_gate[l] = rm->proj[l] = NULL;
            }
        }
    for (int l = 0; l < L; l++) {
        const int src = only_layer >= 0 ? only_layer : l;
        rm->attn_norm[l] = load_full(ws, be, m, m->idx_attn_norm[src]);
        rm->norm_ffn[l] = load_full(ws, be, m, m->idx_ffn_norm[src]);
        rm->wq[l] = m->idx_attn_q[src] >= 0 ? load_full(ws, be, m, m->idx_attn_q[src]) : NULL;
        rm->wo[l] = m->idx_attn_out[src] >= 0 ? load_full(ws, be, m, m->idx_attn_out[src]) : NULL;
        rm->wk[l] = m->idx_attn_k[src] >= 0 ? load_full(ws, be, m, m->idx_attn_k[src]) : NULL;
        rm->wv[l] = m->idx_attn_v[src] >= 0 ? load_full(ws, be, m, m->idx_attn_v[src]) : NULL;
        rm->w1[l] = m->idx_ffn_gate[src] >= 0 ? load_full(ws, be, m, m->idx_ffn_gate[src]) : NULL;
        rm->w3[l] = m->idx_ffn_up[src] >= 0 ? load_full(ws, be, m, m->idx_ffn_up[src]) : NULL;
        rm->w2[l] = m->idx_ffn_down[src] >= 0 ? load_full(ws, be, m, m->idx_ffn_down[src]) : NULL;
        if (rm->q_norm && m->idx_q_norm[src] >= 0) {
            rm->q_norm[l] = load_full(ws, be, m, m->idx_q_norm[src]);
            /* a gemma layer that shares its k/v has no k to norm */
            rm->k_norm[l] = m->idx_k_norm[src] >= 0
                              ? load_full(ws, be, m, m->idx_k_norm[src]) : NULL;
            if (!rm->q_norm[l] || (!m->is_ple && !rm->k_norm[l])) return -1;
        }
        if (rm->bq) {
            rm->bq[l] = load_full(ws, be, m, m->idx_bias_q[src]);
            rm->bk[l] = load_full(ws, be, m, m->idx_bias_k[src]);
            rm->bv[l] = load_full(ws, be, m, m->idx_bias_v[src]);
            if (!rm->bq[l] || !rm->bk[l] || !rm->bv[l]) return -1;
        }
        if (rm->is_lfm3) {
            const int conv = m->is_conv[src];
            rm->w_in[l] = conv ? load_full(ws, be, m, m->idx_conv_in[src]) : NULL;
            rm->w_ck[l] = conv ? load_full(ws, be, m, m->idx_conv_k[src]) : NULL;
            rm->w_co[l] = conv ? load_full(ws, be, m, m->idx_conv_out[src]) : NULL;
            rm->w_ag[l] = conv ? NULL : load_full(ws, be, m, m->idx_attn_gate[src]);
            rm->post_a[l] = load_full(ws, be, m, m->idx_post_attn_norm[src]);
            rm->post_f[l] = load_full(ws, be, m, m->idx_post_ffn_norm[src]);
            if ((conv && (!rm->w_in[l] || !rm->w_ck[l] || !rm->w_co[l])) ||
                (!conv && !rm->w_ag[l]) || !rm->post_a[l] || !rm->post_f[l]) return -1;
        }
        if (rm->post_attn) {
            rm->post_attn[l] = load_full(ws, be, m, m->idx_post_attn[src]);
            rm->post_ffw[l] = load_full(ws, be, m, m->idx_post_ffw[src]);
            rm->post_ple[l] = load_full(ws, be, m, m->idx_post_ple[src]);
            rm->inp_gate[l] = load_full(ws, be, m, m->idx_inp_gate[src]);
            rm->proj[l] = load_full(ws, be, m, m->idx_proj[src]);
            if (!rm->post_attn[l] || !rm->post_ffw[l] || !rm->post_ple[l] ||
                !rm->inp_gate[l] || !rm->proj[l]) return -1;
            if (m->idx_layer_scale[src] >= 0) {
                float *ls = load_full(ws, be, m, m->idx_layer_scale[src]);
                if (!ls) return -1;
                rm->lscale[l] = ls[0];
                mh_free(ls);
            }
        }
        if (!rm->attn_norm[l] || !rm->norm_ffn[l]) return -1;
        /* a conv layer of lfm3 has neither q nor an output matrix */
        if (!(rm->is_lfm3 && m->is_conv[src]) && (!rm->wq[l] || !rm->wo[l])) return -1;
    }
    return 0;
}

/* the tiny lfm3vl tower, in double precision: the same order as vlfm3.c, so a
 * stride, a gate or a norm that drifts shows as a number that does not match */

static float *vis_tensor(mh_mmproj *p, int idx)
{
    if (idx < 0) return NULL;
    const mh_tensor *t = &p->g.tensors[idx];
    size_t n = (size_t)t->ne[0] * (size_t)(t->ne[1] ? t->ne[1] : 1) *
               (size_t)(t->ne[2] ? t->ne[2] : 1) * (size_t)(t->ne[3] ? t->ne[3] : 1);
    float *v = mh_alloc(sizeof(float) * n);
    if (!v) return NULL;
    if (ws_load_full(&p->ws, mh_backend_best(), t, v) != 0) { free(v); return NULL; }
    return v;
}

static void vis_rms(double *o, const double *x, const float *w, int n, double eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const double r = 1.0 / sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * (w ? (double)w[i] : 1.0);
}

static void vis_ln(double *o, const double *x, const float *w, const float *b, int n, double eps)
{
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (double)n;
    for (int i = 0; i < n; i++) { const double d = x[i] - mean; var += d * d; }
    var /= (double)n;
    const double inv = 1.0 / sqrt(var + eps);
    for (int i = 0; i < n; i++) o[i] = (x[i] - mean) * inv * (double)w[i] + (double)b[i];
}

static void vis_mv(double *y, const float *w, int rows, const double *x, int n)
{
    for (int r = 0; r < rows; r++) {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += (double)w[(size_t)r * (size_t)n + (size_t)i] * x[i];
        y[r] = s;
    }
}

static void vis_rope2d(double *v, int n_head, int hd, int py, int px)
{
    const int half = hd / 2, q = hd / 4;
    for (int h = 0; h < n_head; h++) {
        double *x = v + (size_t)h * (size_t)hd;
        for (int j = 0; j < half; j++) {
            const int use_row = j < q;
            const int k = use_row ? j : j - q;
            const double f = pow(1.0e6, -2.0 * (double)k / (double)half);
            const double a = (double)(use_row ? py : px) * f;
            const double c = cos(a), s = sin(a);
            const double x0 = x[j], x1 = x[j + half];
            x[j] = x0 * c - x1 * s;
            x[j + half] = x0 * s + x1 * c;
        }
    }
}

static void vis_softmax(double *a, int n)
{
    double mx = -1e30;
    for (int i = 0; i < n; i++) if (a[i] > mx) mx = a[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { a[i] = exp(a[i] - mx); sum += a[i]; }
    for (int i = 0; i < n; i++) a[i] /= sum;
}

static int ref_vision_lfm3(mh_mmproj *p, const mh_image *img, double **rows_out, int *n_out)
{
    const int C = p->n_embd, FF = p->n_ff, NH = p->n_head, NKV = p->n_head_kv, HD = p->hd;
    const int P = p->patch, MG = p->merge;
    if (C <= 0 || NH <= 0 || P <= 0 || MG <= 0) return -1;

    /* the same default the tower uses: 768 x 768 pixels is the budget */
    int tw = 0, th = 0;
    if (vision_target_size(img->w, img->h, P * MG, 768 * 768, &tw, &th) != 0) return -1;
    mh_image fit;
    memset(&fit, 0, sizeof fit);
    const mh_image *src = img;
    if (tw != img->w || th != img->h) {
        char e[256] = { 0 };
        if (mh_image_resize(img, tw, th, &fit, e, sizeof e) != 0) return -1;
        src = &fit;
    }
    const int gw = tw / P, gh = th / P, n = gw * gh;
    const int mw = gw / MG, mh = gh / MG, m = mw * mh;
    const int MD = p->merge_dim, OUT = p->out_dim;
    const int pv = 3 * P * P;
    const double eps = p->eps;

    double *x = mh_alloc(sizeof(double) * (size_t)n * C);
    double *hn = mh_alloc(sizeof(double) * (size_t)n * C);
    double *bc = mh_alloc(sizeof(double) * (size_t)n * 3 * C);
    double *cy = mh_alloc(sizeof(double) * (size_t)n * C);
    double *q = mh_alloc(sizeof(double) * (size_t)n * C);
    double *kb = mh_alloc(sizeof(double) * (size_t)n * C);
    double *vb = mh_alloc(sizeof(double) * (size_t)n * C);
    double *ao = mh_alloc(sizeof(double) * (size_t)n * C);
    double *gt = mh_alloc(sizeof(double) * (size_t)n * FF);
    double *up = mh_alloc(sizeof(double) * (size_t)n * FF);
    double *ac = mh_alloc(sizeof(double) * (size_t)n * FF);
    double *mg = mh_alloc(sizeof(double) * (size_t)m * MD);
    double *act = mh_alloc(sizeof(double) * MD);
    double *tmp = mh_alloc(sizeof(double) * (size_t)(FF > C ? FF : C));
    double *patch = mh_alloc(sizeof(double) * pv);
    double *sc = mh_alloc(sizeof(double) * (size_t)n);
    double *rows = mh_alloc(sizeof(double) * (size_t)m * OUT);
    float *w0 = vis_tensor(p, p->idx_patch0);
    float *w1 = vis_tensor(p, p->idx_patch1);
    float *en = vis_tensor(p, p->idx_emb_norm);
    float *mmnw = vis_tensor(p, p->idx_mm_in_n);
    float *mmnb = vis_tensor(p, p->idx_mm_in_nb);
    float *mm0 = vis_tensor(p, p->idx_mm0);
    float *mm0b = vis_tensor(p, p->idx_mm0_b);
    float *mm2 = vis_tensor(p, p->idx_mm2);
    float *mm2b = vis_tensor(p, p->idx_mm2_b);
    int rc = -1;
    if (!x || !hn || !bc || !cy || !q || !kb || !vb || !ao || !gt || !up || !ac ||
        !mg || !act || !tmp || !patch || !sc || !rows || !w0 || !en || !mmnw || !mmnb ||
        !mm0 || !mm0b || !mm2 || !mm2b)
        goto out;

    /* the patchifier: both temporal kernels apply to a still image */
    for (int py = 0; py < gh; py++) {
        for (int px = 0; px < gw; px++) {
            for (int c = 0; c < 3; c++)
                for (int ky = 0; ky < P; ky++)
                    for (int kx = 0; kx < P; kx++) {
                        const int y = py * P + ky, xx = px * P + kx;
                        const double u = (double)src->rgb[((size_t)y * (size_t)src->w + (size_t)xx) * 3 + (size_t)c];
                        patch[(size_t)c * (size_t)P * P + (size_t)ky * P + (size_t)kx] =
                            (u - (double)p->mean[c]) / (double)p->std[c];
                    }
            double *row = x + ((size_t)py * (size_t)gw + (size_t)px) * C;
            vis_mv(row, w0, C, patch, pv);
            if (w1) { vis_mv(tmp, w1, C, patch, pv); for (int i = 0; i < C; i++) row[i] += tmp[i]; }
        }
    }
    for (int i = 0; i < n; i++) vis_rms(x + (size_t)i * C, x + (size_t)i * C, en, C, eps);

    for (int l = 0; l < p->n_layer; l++) {
        float *ln1 = vis_tensor(p, p->idx_ln1[l]);
        float *ln2 = vis_tensor(p, p->idx_ln2[l]);
        float *wg = vis_tensor(p, p->idx_gate[l]);
        float *wu = vis_tensor(p, p->idx_up[l]);
        float *wd = vis_tensor(p, p->idx_down[l]);
        if (!ln1 || !ln2 || !wg || !wu || !wd) { free(ln1); free(ln2); free(wg); free(wu); free(wd); goto out; }

        for (int i = 0; i < n; i++) vis_rms(hn + (size_t)i * C, x + (size_t)i * C, ln1, C, eps);

        if (p->idx_conv_in[l] >= 0) {
            float *wi = vis_tensor(p, p->idx_conv_in[l]);
            float *sp = vis_tensor(p, p->idx_conv_sp[l]);
            float *wo = vis_tensor(p, p->idx_conv_out[l]);
            if (!wi || !sp || !wo) { free(wi); free(sp); free(wo); free(ln1); free(ln2); free(wg); free(wu); free(wd); goto out; }
            for (int i = 0; i < n; i++) vis_mv(bc + (size_t)i * 3 * C, wi, 3 * C, hn + (size_t)i * C, C);
            for (int py = 0; py < gh; py++) {
                for (int px = 0; px < gw; px++) {
                    const int i = py * gw + px;
                    for (int c = 0; c < C; c++) {
                        double acc = 0.0;
                        for (int dy = -1; dy <= 1; dy++) {
                            const int yy = py + dy;
                            if (yy < 0 || yy >= gh) continue;
                            for (int dx = -1; dx <= 1; dx++) {
                                const int xx = px + dx;
                                if (xx < 0 || xx >= gw) continue;
                                const int j = yy * gw + xx;
                                const double gv = bc[(size_t)j * 3 * C + c] *
                                                  bc[(size_t)j * 3 * C + 2 * C + c];
                                acc += (double)sp[(size_t)c * 9 + (size_t)(dy + 1) * 3 + (size_t)(dx + 1)] * gv;
                            }
                        }
                        cy[(size_t)i * C + c] = bc[(size_t)i * 3 * C + C + c] * acc;
                    }
                }
            }
            for (int i = 0; i < n; i++) vis_mv(hn + (size_t)i * C, wo, C, cy + (size_t)i * C, C);
            free(wi); free(sp); free(wo);
        } else {
            float *wq = vis_tensor(p, p->idx_q[l]);
            float *wk = vis_tensor(p, p->idx_k[l]);
            float *wv = vis_tensor(p, p->idx_v[l]);
            float *wo = vis_tensor(p, p->idx_out[l]);
            float *qn = vis_tensor(p, p->idx_qn[l]);
            float *kn = vis_tensor(p, p->idx_kn[l]);
            if (!wq || !wk || !wv || !wo || !qn || !kn) {
                free(wq); free(wk); free(wv); free(wo); free(qn); free(kn);
                free(ln1); free(ln2); free(wg); free(wu); free(wd);
                goto out;
            }
            for (int i = 0; i < n; i++) {
                vis_mv(q + (size_t)i * C, wq, NH * HD, hn + (size_t)i * C, C);
                vis_mv(kb + (size_t)i * C, wk, NKV * HD, hn + (size_t)i * C, C);
                vis_mv(vb + (size_t)i * C, wv, NKV * HD, hn + (size_t)i * C, C);
            }
            for (int i = 0; i < n; i++) {
                const int py = i / gw, px = i % gw;
                for (int h = 0; h < NH; h++)
                    vis_rms(q + (size_t)i * C + (size_t)h * HD, q + (size_t)i * C + (size_t)h * HD,
                            qn, HD, eps);
                for (int h = 0; h < NKV; h++)
                    vis_rms(kb + (size_t)i * C + (size_t)h * HD, kb + (size_t)i * C + (size_t)h * HD,
                            kn, HD, eps);
                vis_rope2d(q + (size_t)i * C, NH, HD, py, px);
                vis_rope2d(kb + (size_t)i * C, NKV, HD, py, px);
            }
            const int group = NH / NKV;
            const double scale = 1.0 / sqrt((double)HD);
            for (int i = 0; i < n; i++) {
                for (int h = 0; h < NH; h++) {
                    const int g = h / group;
                    const double *qh = q + (size_t)i * C + (size_t)h * HD;
                    for (int t2 = 0; t2 < n; t2++) {
                        const double *kt = kb + (size_t)t2 * C + (size_t)g * HD;
                        double s = 0.0;
                        for (int d = 0; d < HD; d++) s += qh[d] * kt[d];
                        sc[t2] = s * scale;
                    }
                    vis_softmax(sc, n);
                    double *out = ao + (size_t)i * C + (size_t)h * HD;
                    for (int d = 0; d < HD; d++) out[d] = 0.0;
                    for (int t2 = 0; t2 < n; t2++) {
                        const double *vt = vb + (size_t)t2 * C + (size_t)g * HD;
                        for (int d = 0; d < HD; d++) out[d] += sc[t2] * vt[d];
                    }
                }
            }
            for (int i = 0; i < n; i++) vis_mv(hn + (size_t)i * C, wo, C, ao + (size_t)i * C, NH * HD);
            free(wq); free(wk); free(wv); free(wo); free(qn); free(kn);
        }
        for (int i = 0; i < n * C; i++) x[i] += hn[i];

        for (int i = 0; i < n; i++) vis_rms(hn + (size_t)i * C, x + (size_t)i * C, ln2, C, eps);
        for (int i = 0; i < n; i++) {
            vis_mv(gt + (size_t)i * FF, wg, FF, hn + (size_t)i * C, C);
            vis_mv(up + (size_t)i * FF, wu, FF, hn + (size_t)i * C, C);
        }
        for (int i = 0; i < n * FF; i++) {
            const double g = gt[i];
            ac[i] = (g / (1.0 + exp(-g))) * up[i];
        }
        for (int i = 0; i < n; i++) vis_mv(hn + (size_t)i * C, wd, C, ac + (size_t)i * FF, FF);
        for (int i = 0; i < n * C; i++) x[i] += hn[i];
        free(ln1); free(ln2); free(wg); free(wu); free(wd);
    }

    /* the projector: layer norm, 2x2 merge, one matvec, GELU, one matvec */
    const double peps = 1e-6;
    for (int ty = 0; ty < mh; ty++) {
        for (int tx = 0; tx < mw; tx++) {
            double *o = mg + ((size_t)ty * (size_t)mw + (size_t)tx) * (size_t)MD;
            for (int dy = 0; dy < MG; dy++) {
                for (int dx = 0; dx < MG; dx++) {
                    const int i = (ty * MG + dy) * gw + (tx * MG + dx);
                    vis_ln(o + ((size_t)(dy * MG + dx)) * C, x + (size_t)i * C, mmnw, mmnb, C, peps);
                }
            }
        }
    }
    for (int i = 0; i < m; i++) {
        vis_mv(act, mm0, MD, mg + (size_t)i * MD, MD);
        for (int c = 0; c < MD; c++) act[c] = 0.5 * (act[c] + (double)mm0b[c]) *
            (1.0 + erf((act[c] + (double)mm0b[c]) * 0.7071067811865476));
        vis_mv(rows + (size_t)i * OUT, mm2, OUT, act, MD);
        for (int c = 0; c < OUT; c++) rows[(size_t)i * OUT + c] += (double)mm2b[c];
    }

    *rows_out = rows;
    *n_out = m;
    rows = NULL;
    rc = 0;

out:
    free(x); free(hn); free(bc); free(cy); free(q); free(kb); free(vb); free(ao);
    free(gt); free(up); free(ac); free(mg); free(act); free(tmp); free(patch); free(sc);
    free(rows); free(w0); free(w1); free(en); free(mmnw); free(mmnb);
    free(mm0); free(mm0b); free(mm2); free(mm2b);
    if (fit.rgb) mh_image_free(&fit);
    return rc;
}

/* an image of four colored quarters, or one flat color, built in memory */
static void vis_image(mh_image *img, int w, int h, int flat)
{
    img->w = w;
    img->h = h;
    img->rgb = mh_alloc(sizeof(float) * (size_t)w * (size_t)h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float *o = img->rgb + ((size_t)y * (size_t)w + (size_t)x) * 3;
            /* byte values over 255, so the PPM file holds exactly these numbers
             * and the prompt path sees the same pixels as the tower test */
            static const unsigned char q[4][3] = {
                { 230, 40, 30 }, { 40, 200, 50 }, { 40, 30, 220 }, { 230, 200, 30 } };
            if (flat) { o[0] = o[1] = o[2] = 90.0f / 255.0f; continue; }
            const int left = x < w / 2, top = y < h / 2;
            const int k = top ? (left ? 0 : 1) : (left ? 2 : 3);
            o[0] = (float)q[k][0] / 255.0f;
            o[1] = (float)q[k][1] / 255.0f;
            o[2] = (float)q[k][2] / 255.0f;
        }
    }
}

/* the same pixels as a P6 file, for the prompt path, which reads a path */
static void vis_ppm(const char *path, int w, int h)
{
    mh_image img;
    vis_image(&img, w, h, 0);
    const size_t n = (size_t)w * (size_t)h * 3;
    char *buf = mh_alloc(32 + n);
    const int hdr = snprintf(buf, 32, "P6\n%d %d\n255\n", w, h);
    for (size_t i = 0; i < n; i++) {
        float v = img.rgb[i];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        buf[hdr + i] = (char)(int)(v * 255.0f + 0.5f);
    }
    mh_write_file(path, buf, (size_t)hdr + n);
    mh_free(buf);
    mh_image_free(&img);
}

/* --- PNG chunks ------------------------------------------------------------ *
 *
 * A PNG carries its pixels in one or more IDAT chunks, and a chunk may hold no
 * bytes at all. The decoder grows its buffer only for a chunk with bytes, so the
 * first empty chunk left that buffer at NULL and the copy on the next line was
 * NULL plus a zero length, which is undefined even when nothing is copied. These
 * cases pin what a reader sees around that path: empty chunks change no pixel,
 * and a file with nothing but empty chunks is refused with a message. */

typedef struct {
    unsigned char *p;
    size_t len, cap;
} pngbuf;

static void pb_add(pngbuf *b, const void *src, size_t n)
{
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n) cap *= 2;
        unsigned char *np = b->p ? realloc(b->p, cap) : malloc(cap);
        if (!np) { free(b->p); b->p = NULL; b->len = b->cap = 0; return; }
        b->p = np;
        b->cap = cap;
    }
    memcpy(b->p + b->len, src, n);
    b->len += n;
}

static void pb_be32(pngbuf *b, unsigned v)
{
    const unsigned char t[4] = { (unsigned char)(v >> 24), (unsigned char)(v >> 16),
                                 (unsigned char)(v >> 8), (unsigned char)v };
    pb_add(b, t, 4);
}

static unsigned long png_crc(const unsigned char *p, size_t n)
{
    unsigned long c = 0xFFFFFFFFUL;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c & 1) ? (c >> 1) ^ 0xEDB88320UL : c >> 1;
    }
    return c ^ 0xFFFFFFFFUL;
}

/* one chunk: its length, its type, its data, then the crc over type and data */
static void pb_chunk(pngbuf *b, const char *ty, const unsigned char *data, size_t n)
{
    pb_be32(b, (unsigned)n);
    const size_t at = b->len;
    pb_add(b, ty, 4);
    if (n) pb_add(b, data, n);
    pb_be32(b, (unsigned)png_crc(b->p + at, 4 + n));
}

/* the rows as deflate stored blocks inside a zlib stream: no Huffman table, so
 * the test builds its own data without a compressor */
static size_t png_stored(unsigned char *out, const unsigned char *raw, size_t n)
{
    size_t o = 0, made = 0;
    unsigned long a = 1, s2 = 0;
    out[o++] = 0x78;   /* deflate, 32K window */
    out[o++] = 0x01;   /* no dictionary, fastest; 0x7801 % 31 == 0 */
    do {
        const size_t take = n - made > 65535 ? 65535 : n - made;
        const unsigned char last = (unsigned char)(made + take == n ? 1 : 0);
        out[o++] = last;   /* final block, type 0 (stored) */
        out[o++] = (unsigned char)(take & 0xFF);
        out[o++] = (unsigned char)(take >> 8);
        out[o++] = (unsigned char)(~take & 0xFF);
        out[o++] = (unsigned char)((~take >> 8) & 0xFF);
        memcpy(out + o, raw + made, take);
        o += take;
        made += take;
    } while (made < n);
    for (size_t i = 0; i < n; i++) {
        a = (a + raw[i]) % 65521;
        s2 = (s2 + a) % 65521;
    }
    out[o++] = (unsigned char)(s2 >> 8);
    out[o++] = (unsigned char)s2;
    out[o++] = (unsigned char)(a >> 8);
    out[o++] = (unsigned char)a;
    return o;
}

/* an empty IDAT chunk before the real one, and a file of only empty ones */
static int selftest_png_chunks(void)
{
    /* two rows of a 2x2 image: a filter byte of none, then two RGB pixels */
    static const unsigned char rows[14] = {
        0, 230, 40, 30, 40, 200, 50,
        0, 40, 30, 220, 230, 200, 30,
    };
    const unsigned char ihdr[13] = { 0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0 };
    const unsigned char sig[8] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
    unsigned char z[64];
    const size_t zn = png_stored(z, rows, sizeof rows);
    char path[128];
    snprintf(path, sizeof path, "/tmp/mh_selftest_%ld_png.png", (long)getpid());

    int failures = 0, npix = 0;
    float *first = NULL;
    static const int empty_counts[3] = { 0, 1, 3 };

    for (int c = 0; c < 4; c++) {
        const int empties = c < 3 ? empty_counts[c] : 0;
        const int with_data = c != 3;   /* the last file has no pixel bytes */
        pngbuf b = { 0 };
        pb_add(&b, sig, sizeof sig);
        pb_chunk(&b, "IHDR", ihdr, sizeof ihdr);
        for (int i = 0; i < empties; i++) pb_chunk(&b, "IDAT", NULL, 0);
        if (with_data) pb_chunk(&b, "IDAT", z, zn);
        pb_chunk(&b, "IEND", NULL, 0);

        mh_image img;
        memset(&img, 0, sizeof img);
        char err[256] = { 0 };
        mh_write_file(path, b.p, b.len);
        const int rc = mh_image_load(path, &img, err, sizeof err);
        unlink(path);
        free(b.p);

        if (!with_data) {
            if (rc == 0) {
                printf("  png chunks: FAIL a file with no bytes in any IDAT was read as"
                       " a %dx%d image\n", img.w, img.h);
                failures++;
            } else if (!strstr(err, "no image data")) {
                printf("  png chunks: FAIL the empty file failed for the wrong reason: %s\n",
                       err);
                failures++;
            } else {
                printf("  png chunks: ok   a file with no bytes in any IDAT is refused: %s\n",
                       err);
            }
            mh_image_free(&img);
            continue;
        }

        if (rc != 0) {
            printf("  png chunks: FAIL %d empty IDAT chunk(s) broke the read: %s\n",
                   empties, err);
            failures++;
            mh_image_free(&img);
            continue;
        }
        if (img.w != 2 || img.h != 2) {
            printf("  png chunks: FAIL %d empty IDAT chunk(s) gave a %dx%d image\n",
                   empties, img.w, img.h);
            failures++;
            mh_image_free(&img);
            continue;
        }
        npix = img.w * img.h;
        if (c == 0) {
            /* the numbers the decoder must reach from the bytes above */
            const float want[12] = { 230.0f, 40.0f, 30.0f, 40.0f, 200.0f, 50.0f,
                                     40.0f, 30.0f, 220.0f, 230.0f, 200.0f, 30.0f };
            int bad = 0;
            for (int i = 0; i < 12; i++)
                if (fabs((double)img.rgb[i] - (double)want[i] / 255.0) > 1e-6) bad = 1;
            if (bad) {
                printf("  png chunks: FAIL the decoded pixels are not the ones written\n");
                failures++;
            }
            first = mh_alloc(sizeof(float) * (size_t)img.w * (size_t)img.h * 3);
            memcpy(first, img.rgb, sizeof(float) * (size_t)img.w * (size_t)img.h * 3);
            if (!bad)
                printf("  png chunks: ok   %d pixels from one IDAT chunk, filter none\n", npix);
        } else {
            if (memcmp(first, img.rgb, sizeof(float) * (size_t)img.w * (size_t)img.h * 3) != 0) {
                printf("  png chunks: FAIL %d empty IDAT chunk(s) changed a pixel\n", empties);
                failures++;
            } else {
                printf("  png chunks: ok   %d empty IDAT chunk(s) before the data changed"
                       " no pixel\n", empties);
            }
        }
        mh_image_free(&img);
    }
    mh_free(first);
    printf("  png chunks: %s\n", failures ? "FAIL" : "pass");
    return failures;
}


/* audio and video frontends: WAV decode, resample, both mel frontends, and the
 * y4m and frame-folder loaders. No model file is needed. */
static void st_w16(unsigned char *p, unsigned v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
}

static void st_w32(unsigned char *p, unsigned v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

static int selftest_media(void)
{
    char w16p[256], w44p[256], y4p[256], err[256] = { 0 };
    snprintf(w16p, sizeof w16p, "/tmp/mh_selftest_%ld_a16.wav", (long)getpid());
    snprintf(w44p, sizeof w44p, "/tmp/mh_selftest_%ld_a44.wav", (long)getpid());
    snprintf(y4p, sizeof y4p, "/tmp/mh_selftest_%ld_v.y4m", (long)getpid());
    int failures = 0;

    printf("== audio and video frontends: WAV, mel, Y4M, frames ==\n");
    /* 1 s 440 Hz PCM16 mono at 16 kHz */
    {
        const int rate = 16000, ch = 1, n = 16000;
        const size_t data = (size_t)n * (size_t)ch * 2, total = 44 + data;
        unsigned char *b = malloc(total);
        if (!b) return 1;
        memset(b, 0, total);
        memcpy(b, "RIFF", 4); st_w32(b + 4, (unsigned)(36 + data));
        memcpy(b + 8, "WAVEfmt ", 8); st_w32(b + 16, 16);
        st_w16(b + 20, 1); st_w16(b + 22, (unsigned)ch);
        st_w32(b + 24, (unsigned)rate); st_w32(b + 28, (unsigned)(rate * ch * 2));
        st_w16(b + 32, (unsigned)(ch * 2)); st_w16(b + 34, 16);
        memcpy(b + 36, "data", 4); st_w32(b + 40, (unsigned)data);
        for (int i = 0; i < n; i++) {
            const int v = (int)(12000.0 * sin(2.0 * 3.141592653589793 * 440.0 * i / rate));
            st_w16(b + 44 + (size_t)i * 2, (unsigned)(short)v);
        }
        mh_write_file(w16p, b, total);
        free(b);

        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        if (mh_wav_load(w16p, &pcm, err, sizeof err) != 0) {
            MH_ERR("WAV load: %s", err);
            failures++;
        } else {
            int ok = abs(pcm.n - 16000) <= 8 && fabs(pcm.seconds - 1.0) < 0.02;
            for (int i = 0; i < pcm.n; i++)
                if (!isfinite(pcm.samples[i]) || fabsf(pcm.samples[i]) > 1.01f) ok = 0;
            printf("  WAV 16 kHz mono: %d samples, %.3f s: %s\n", pcm.n, pcm.seconds,
                   ok ? "ok" : "FAIL");
            if (!ok) failures++;

            mh_mel_set ms;
            memset(&ms, 0, sizeof ms);
            if (mh_mel_gemma4a(&pcm, 128, &ms, err, sizeof err) != 0 || ms.n_chunks < 1 ||
                ms.chunks[0].n_mel != 128 || ms.chunks[0].n_frames < 50) {
                MH_ERR("gemma4a mel: %s", err[0] ? err : "bad shape");
                failures++;
            } else {
                const int nf = ms.chunks[0].n_frames;
                int good = 1;
                for (int i = 0; i < 128 * nf; i++)
                    if (!isfinite(ms.chunks[0].data[i])) good = 0;
                const int tok = mh_mel_tokens_gemma4a(nf);
                printf("  gemma4a mel: 128 x %d frames, %d tokens: %s\n", nf, tok,
                       good && tok > 0 ? "ok" : "FAIL");
                if (!good || tok <= 0) failures++;
            }
            mh_mel_set_free(&ms);

            mh_mel lm;
            memset(&lm, 0, sizeof lm);
            if (mh_mel_lfm3a(&pcm, 128, &lm, err, sizeof err) != 0 ||
                lm.n_mel != 128 || lm.n_frames < 50) {
                MH_ERR("lfm3a mel: %s", err[0] ? err : "bad shape");
                failures++;
            } else {
                int good = 1;
                for (int i = 0; i < 128 * lm.n_frames; i++)
                    if (!isfinite(lm.data[i])) good = 0;
                const int tok = mh_mel_tokens_lfm3a(lm.n_frames);
                printf("  lfm3a mel: 128 x %d frames, %d tokens: %s\n", lm.n_frames, tok,
                       good && tok > 0 ? "ok" : "FAIL");
                if (!good || tok <= 0) failures++;
            }
            mh_mel_free(&lm);
            mh_pcm_free(&pcm);
        }
    }

    /* 1 s 660 Hz PCM16 stereo at 44.1 kHz: mix down and resample to 16 kHz */
    {
        const int rate = 44100, ch = 2, n = 44100;
        const size_t data = (size_t)n * (size_t)ch * 2, total = 44 + data;
        unsigned char *b = malloc(total);
        if (!b) return 1;
        memset(b, 0, total);
        memcpy(b, "RIFF", 4); st_w32(b + 4, (unsigned)(36 + data));
        memcpy(b + 8, "WAVEfmt ", 8); st_w32(b + 16, 16);
        st_w16(b + 20, 1); st_w16(b + 22, (unsigned)ch);
        st_w32(b + 24, (unsigned)rate); st_w32(b + 28, (unsigned)(rate * ch * 2));
        st_w16(b + 32, (unsigned)(ch * 2)); st_w16(b + 34, 16);
        memcpy(b + 36, "data", 4); st_w32(b + 40, (unsigned)data);
        for (int i = 0; i < n; i++) {
            const int l = (int)(12000.0 * sin(2.0 * 3.141592653589793 * 660.0 * i / rate));
            const int r = l / 2;
            st_w16(b + 44 + (size_t)i * 4, (unsigned)(short)l);
            st_w16(b + 44 + (size_t)i * 4 + 2, (unsigned)(short)r);
        }
        mh_write_file(w44p, b, total);
        free(b);
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        if (mh_wav_load(w44p, &pcm, err, sizeof err) != 0) {
            MH_ERR("WAV 44.1 kHz stereo: %s", err);
            failures++;
        } else {
            const int ok = abs(pcm.n - 16000) <= 16 && fabs(pcm.seconds - 1.0) < 0.02;
            printf("  WAV 44.1 kHz stereo -> mono 16 kHz: %d samples, %.3f s: %s\n",
                   pcm.n, pcm.seconds, ok ? "ok" : "FAIL");
            if (!ok) failures++;
            mh_pcm_free(&pcm);
        }
    }

    /* two frames of 4x4 8-bit 420 Y4M */
    {
        unsigned char yb[256];
        size_t off = 0;
        const char *hdr = "YUV4MPEG2 W4 H4 F25:1 Ip A0:0 C420jpeg\n";
        memcpy(yb, hdr, strlen(hdr));
        off = strlen(hdr);
        for (int f = 0; f < 2; f++) {
            memcpy(yb + off, "FRAME\n", 6);
            off += 6;
            for (int i = 0; i < 16; i++) yb[off++] = (unsigned char)(128 + f * 40);
            for (int i = 0; i < 8; i++) yb[off++] = 128;
        }
        mh_write_file(y4p, yb, off);
        mh_video v;
        memset(&v, 0, sizeof v);
        if (mh_video_load(y4p, &v, err, sizeof err) != 0) {
            MH_ERR("Y4M load: %s", err);
            failures++;
        } else {
            int good = v.n_frames == 2 && v.frames[0].w == 4 && v.frames[0].h == 4;
            for (int f2 = 0; f2 < v.n_frames && good; f2++)
                for (int i = 0; i < 3 * v.frames[f2].w * v.frames[f2].h; i++) {
                    const float c = v.frames[f2].rgb[i];
                    if (!isfinite(c) || c < 0.0f || c > 1.0f) good = 0;
                }
            printf("  Y4M: %d frames of %dx%d: %s\n", v.n_frames,
                   v.frames ? v.frames[0].w : 0, v.frames ? v.frames[0].h : 0,
                   good ? "ok" : "FAIL");
            if (!good) failures++;
            mh_video_free(&v);
        }
    }

    /* a folder of two PPM frames in name order, and one image as one frame */
    {
        char dir[] = "/tmp/mh_selftest_media_XXXXXX";
        if (!mkdtemp(dir)) {
            MH_ERR("cannot make a temp frame folder");
            failures++;
        } else {
            char p0[256], p1[256];
            snprintf(p0, sizeof p0, "%s/000.ppm", dir);
            snprintf(p1, sizeof p1, "%s/001.ppm", dir);
            const char *ppm0 = "P6\n2 2\n255\n\xff\x00\x00\xff\x00\x00\xff\x00\x00\xff\x00\x00";
            const char *ppm1 = "P6\n2 2\n255\n\x00\x00\xff\x00\x00\xff\x00\x00\xff\x00\x00\xff";
            mh_write_file(p0, ppm0, 15 + 12);
            mh_write_file(p1, ppm1, 15 + 12);
            mh_video v;
            memset(&v, 0, sizeof v);
            if (mh_video_load(dir, &v, err, sizeof err) != 0) {
                MH_ERR("frame folder: %s", err);
                failures++;
            } else {
                const int good = v.n_frames == 2 && v.frames[0].w == 2 &&
                                 v.frames[0].rgb[0] > 0.9f && v.frames[0].rgb[2] < 0.1f &&
                                 v.frames[1].rgb[0] < 0.1f && v.frames[1].rgb[2] > 0.9f;
                printf("  frame folder: %d frames, name order: %s\n", v.n_frames,
                       good ? "ok" : "FAIL");
                if (!good) failures++;
                mh_video_free(&v);
            }
            memset(&v, 0, sizeof v);
            if (mh_video_load(p0, &v, err, sizeof err) != 0 || v.n_frames != 1) {
                MH_ERR("one image as a video: %s", err[0] ? err : "wrong frame count");
                failures++;
            } else {
                printf("  single image as video: 1 frame: ok\n");
            }
            mh_video_free(&v);
            unlink(p0); unlink(p1); rmdir(dir);
        }
    }
    unlink(w16p); unlink(w44p); unlink(y4p);
    return failures ? 1 : 0;
}


/* hardened media input: unusual WAV encodings, malformed files, long audio,
 * and frame sampling/timing metadata. */
static int selftest_media_hardening(void)
{
    char err[256] = { 0 };
    int failures = 0;
    printf("== media hardening: encodings, limits, segments, sampling ==\n");
    const long pid = (long)getpid();
    char p[256];

    /* WAVE_FORMAT_EXTENSIBLE with PCM subformat */
    snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_ext.wav", pid);
    {
        const int rate = 16000, n = 8000;
        const size_t data = (size_t)n * 2, fmt_sz = 40, total = 12 + 8 + (8 + fmt_sz) + 8 + data;
        unsigned char *b = calloc(1, total);
        size_t o = 0;
        memcpy(b + o, "RIFF", 4); st_w32(b + o + 4, (unsigned)(total - 8)); o += 8;
        memcpy(b + o, "WAVE", 4); o += 4;
        memcpy(b + o, "fmt ", 4); st_w32(b + o + 4, (unsigned)fmt_sz); o += 8;
        st_w16(b + o, 0xFFFE); st_w16(b + o + 2, 1);
        st_w32(b + o + 4, (unsigned)rate); st_w32(b + o + 8, (unsigned)(rate * 2));
        st_w16(b + o + 12, 2); st_w16(b + o + 14, 16); st_w16(b + o + 16, 22);
        st_w16(b + o + 18, 16); st_w32(b + o + 20, 4);
        st_w16(b + o + 24, 1); /* PCM subformat GUID starts here */
        o += fmt_sz;
        memcpy(b + o, "data", 4); st_w32(b + o + 4, (unsigned)data); o += 8;
        mh_write_file(p, b, total);
        free(b);
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        const int rc = mh_wav_load(p, &pcm, err, sizeof err);
        const int ok = rc == 0 && abs(pcm.n - n) <= 4;
        printf("  WAVE_FORMAT_EXTENSIBLE PCM: %s\n", ok ? "ok" : "FAIL");
        if (!ok) { failures++; MH_ERR("  %s", err); }
        mh_pcm_free(&pcm);
        unlink(p);
    }

    /* u-law and A-law 8-bit */
    for (int fmt = 6; fmt <= 7; fmt++) {
        snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_law%d.wav", pid, fmt);
        const int rate = 8000, n = 4000;
        const size_t data = (size_t)n, total = 44 + data;
        unsigned char *b = malloc(total);
        memset(b, 0, total);
        memcpy(b, "RIFF", 4); st_w32(b + 4, (unsigned)(36 + data));
        memcpy(b + 8, "WAVEfmt ", 8); st_w32(b + 16, 16);
        st_w16(b + 20, (unsigned)fmt); st_w16(b + 22, 1);
        st_w32(b + 24, (unsigned)rate); st_w32(b + 28, (unsigned)rate);
        st_w16(b + 32, 1); st_w16(b + 34, 8);
        memcpy(b + 36, "data", 4); st_w32(b + 40, (unsigned)data);
        for (int i = 0; i < n; i++) b[44 + i] = (unsigned char)(i * 7 + 13);
        mh_write_file(p, b, total);
        free(b);
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        const int rc = mh_wav_load(p, &pcm, err, sizeof err);
        const int ok = rc == 0 && pcm.n > 7000 && isfinite(pcm.samples[0]);
        printf("  %s: %s\n", fmt == 6 ? "mu-law" : "A-law", ok ? "ok" : "FAIL");
        if (!ok) { failures++; MH_ERR("  %s", err); }
        mh_pcm_free(&pcm);
        unlink(p);
    }

    /* raw PCM16 mono 16 kHz */
    snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_raw.pcm", pid);
    {
        const int n = 4000;
        unsigned char *b = calloc(1, (size_t)n * 2);
        for (int i = 0; i < n; i++) st_w16(b + i * 2, (unsigned)(short)(i % 1000));
        mh_write_file(p, b, (size_t)n * 2);
        free(b);
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        const int rc = mh_wav_load(p, &pcm, err, sizeof err);
        const int ok = rc == 0 && pcm.n == n;
        printf("  raw PCM16: %s\n", ok ? "ok" : "FAIL");
        if (!ok) failures++;
        mh_pcm_free(&pcm);
        unlink(p);
    }

    /* malformed WAV and Y4M */
    snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_bad.wav", pid);
    {
        const char *bad = "RIFF\x10\x00\x00\x00WAVEfmt ";
        mh_write_file(p, bad, 16);
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        err[0] = 0;
        const int rc = mh_wav_load(p, &pcm, err, sizeof err);
        const int ok = rc != 0 && err[0] != 0;
        printf("  malformed WAV refused: %s\n", ok ? "ok" : "FAIL");
        if (!ok) failures++;
        unlink(p);
    }
    snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_bad.y4m", pid);
    {
        const char *bad = "YUV4MPEG2 W4 H4 F25:1 C420\nFRAME\nxx";
        mh_write_file(p, bad, strlen(bad));
        mh_video v;
        memset(&v, 0, sizeof v);
        err[0] = 0;
        const int rc = mh_video_load(p, &v, err, sizeof err);
        const int ok = rc != 0 && err[0] != 0;
        printf("  truncated Y4M refused: %s\n", ok ? "ok" : "FAIL");
        if (!ok) failures++;
        mh_video_free(&v);
        unlink(p);
    }

    /* 31 s of audio: gemma4a makes two 30 s chunks */
    {
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        pcm.n = 31 * 16000;
        pcm.seconds = 31.0;
        pcm.samples = calloc((size_t)pcm.n, sizeof(float));
        mh_mel_set ms;
        memset(&ms, 0, sizeof ms);
        const int rc = pcm.samples ? mh_mel_gemma4a(&pcm, 128, &ms, err, sizeof err) : -1;
        const int ok = rc == 0 && ms.n_chunks == 2 &&
                       ms.chunks[0].n_frames > 2900 && ms.chunks[1].n_frames > 50;
        printf("  long audio 31 s -> %d mel chunks: %s\n", ms.n_chunks,
               ok ? "ok" : "FAIL");
        if (!ok) { failures++; if (err[0]) MH_ERR("  %s", err); }
        mh_mel_set_free(&ms);
        free(pcm.samples);
    }

    /* 10-frame Y4M sampled down to 3 evenly spaced frames with fps kept */
    snprintf(p, sizeof p, "/tmp/mh_selftest_%ld_sample.y4m", pid);
    {
        unsigned char b[4096];
        size_t o = 0;
        const char *hdr = "YUV4MPEG2 W4 H4 F25:1 Ip A0:0 C420jpeg\n";
        memcpy(b, hdr, strlen(hdr)); o = strlen(hdr);
        for (int f = 0; f < 10; f++) {
            memcpy(b + o, "FRAME\n", 6); o += 6;
            for (int i = 0; i < 16; i++) b[o++] = (unsigned char)(40 + f * 20);
            for (int i = 0; i < 8; i++) b[o++] = 128;
        }
        mh_write_file(p, b, o);
        mh_video_opts vo;
        memset(&vo, 0, sizeof vo);
        vo.max_frames = 3;
        vo.max_pixels = 4 * 4;
        mh_video v;
        memset(&v, 0, sizeof v);
        const int rc = mh_video_load_ex(p, &vo, &v, err, sizeof err);
        int ok = rc == 0 && v.n_frames == 3 && v.fps > 24.9 && v.fps < 25.1 &&
                 v.times && v.times[0] == 0.0 && v.times[1] > 0.1 &&
                 v.times[2] > v.times[1];
        if (ok) {
            /* frames 0, 4 and 9 are picked: brightness rises */
            float a = v.frames[0].rgb[0], c = v.frames[2].rgb[0];
            if (!(c > a)) ok = 0;
        }
        printf("  video sampling 10 -> 3 evenly, fps/times kept: %s\n",
               ok ? "ok" : "FAIL");
        if (!ok) { failures++; MH_ERR("  %s", err); }
        mh_video_free(&v);
        unlink(p);
    }
    return failures ? 1 : 0;
}

/* the tower and the prompt glue, on a projector of our own: no model file */
static int selftest_vision(void)
{
    char mpath[256], tpath[256], ipath[256], ypath[256];
    snprintf(mpath, sizeof mpath, "/tmp/mh_selftest_%ld_mm.gguf", (long)getpid());
    snprintf(tpath, sizeof tpath, "/tmp/mh_selftest_%ld_txt.gguf", (long)getpid());
    snprintf(ipath, sizeof ipath, "/tmp/mh_selftest_%ld_img.ppm", (long)getpid());
    snprintf(ypath, sizeof ypath, "/tmp/mh_selftest_%ld_vid.y4m", (long)getpid());
    char err[256] = { 0 };
    int failures = 0;

    printf("== tiny vision tower: projector, image, prompt ==\n");
    if (gguf_write_test_mmproj(mpath, 2027, err, sizeof err) != 0) {
        MH_ERR("mmproj writer: %s", err);
        return 1;
    }
    mh_mmproj p;
    if (mmproj_open(&p, mpath, err, sizeof err) != 0) {
        MH_ERR("mmproj open: %s", err);
        unlink(mpath);
        return 1;
    }
    printf("  projector: %s, %d layers, width %d, %d heads of %d, patch %d, merge %d\n",
           p.type_name, p.n_layer, p.n_embd, p.n_head, p.hd, p.patch, p.merge);

    mh_image img;
    vis_image(&img, 256, 256, 0);
    mh_vision_out vo;
    memset(&vo, 0, sizeof vo);
    if (vision_encode(&p, &img, 0, &vo, err, sizeof err) != 0) {
        MH_ERR("vision encode: %s", err);
        failures++;
    } else if (vo.n_patches != 256 || vo.grid_w != 8 || vo.grid_h != 8 ||
               vo.n_tokens != 64 || vo.n_embd != p.out_dim) {
        MH_ERR("the tower made %d patches and %d rows of %d, not 256 patches and 64 rows",
               vo.n_patches, vo.n_tokens, vo.n_embd);
        failures++;
    } else {
        printf("  tower: %d patches, %dx%d merged tokens, %d wide\n",
               vo.n_patches, vo.grid_w, vo.grid_h, vo.n_embd);
        int bad = 0;
        for (int i = 0; i < vo.n_tokens * vo.n_embd; i++)
            if (!isfinite(vo.embd[i])) bad = 1;

        /* the same image twice must give the same rows */
        mh_vision_out vo2;
        memset(&vo2, 0, sizeof vo2);
        if (vision_encode(&p, &img, 0, &vo2, err, sizeof err) != 0 ||
            memcmp(vo.embd, vo2.embd, sizeof(float) * (size_t)vo.n_tokens * (size_t)vo.n_embd) != 0) {
            MH_ERR("the tower gave two answers for one image");
            bad = 1;
        }
        vision_free(&vo2);

        /* another image must give other rows */
        mh_image img2;
        vis_image(&img2, 256, 256, 1);
        mh_vision_out vo3;
        memset(&vo3, 0, sizeof vo3);
        if (vision_encode(&p, &img2, 0, &vo3, err, sizeof err) != 0 ||
            memcmp(vo.embd, vo3.embd, sizeof(float) * (size_t)vo.n_tokens * (size_t)vo.n_embd) == 0) {
            MH_ERR("a flat image gave the same rows as a picture of four quarters");
            bad = 1;
        }
        vision_free(&vo3);
        mh_image_free(&img2);

        /* the numbers, against the double reference */
        double *rr = NULL;
        int rn = 0;
        if (ref_vision_lfm3(&p, &img, &rr, &rn) != 0) {
            MH_ERR("cannot run the vision reference");
            bad = 1;
        } else if (rn != vo.n_tokens) {
            MH_ERR("the reference made %d rows, the tower %d", rn, vo.n_tokens);
            bad = 1;
        } else {
            double worst = 0.0;
            for (int i = 0; i < rn; i++) {
                double rowmax = 0.0;
                for (int c = 0; c < vo.n_embd; c++)
                    rowmax = MH_MAX(rowmax, fabs(rr[(size_t)i * (size_t)vo.n_embd + c]));
                if (rowmax < 1e-3) rowmax = 1e-3;
                for (int c = 0; c < vo.n_embd; c++) {
                    const double got = vo.embd[(size_t)i * (size_t)vo.n_embd + c];
                    const double ref = rr[(size_t)i * (size_t)vo.n_embd + c];
                    const double e = fabs(got - ref) / rowmax;
                    if (!isfinite(got) || e > worst) worst = isfinite(got) ? e : 1e9;
                }
            }
            printf("  tower: worst value rel err vs double: %.2e\n", worst);
            if (worst > 1e-6) {
                MH_ERR("the tower does not match the double reference");
                bad = 1;
            }
            free(rr);
        }
        if (bad) failures++;
    }

    /* the prompt: markers, one token per merged patch, plain positions, and the
     * rows of the tower in the image tokens */
    if (gguf_write_test_model(tpath, 2027, 2, err, sizeof err) != 0) {
        MH_ERR("text writer: %s", err);
        failures++;
    } else {
        mh_model tm;
        if (mh_model_load(&tm, tpath, err, sizeof err) != 0) {
            MH_ERR("text load: %s", err);
            failures++;
        } else {
            mh_tokenizer *tok = tok_init(&tm.g);
            vis_ppm(ipath, 256, 256);
            const int id_vs = tok ? tok_lookup(tok, "<|vision_start|>") : -1;
            const int id_im = tok ? tok_lookup(tok, "<|image|>") : -1;
            const int id_ve = tok ? tok_lookup(tok, "<|vision_end|>") : -1;
            mh_vl_prompt q;
            memset(&q, 0, sizeof q);
            if (!tok || id_vs < 0 || id_im < 0 || id_ve < 0) {
                MH_ERR("the tiny vocabulary has no image markers");
                failures++;
            } else if (mh_vl_prompt_build(&p, tok, "<image> a red square", ipath, NULL, NULL, 0, 0,
                                          &q, err, sizeof err) != 0) {
                MH_ERR("prompt build: %s", err);
                failures++;
            } else {
                int tb[32];
                const int nt = tok_encode(tok, " a red square", tb, 32);
                int ok = nt > 0 && q.n_tokens == 64 && q.n == nt + 64 + 2;
                ok = ok && q.ids[0] == id_vs;
                for (int i = 1; i <= 64; i++) ok = ok && q.ids[i] == id_im && q.is_img[i];
                ok = ok && q.ids[65] == id_ve && !q.is_img[0] && !q.is_img[65];
                for (int i = 0; i < q.n; i++) ok = ok && q.pos3[3 * i] == i;
                printf("  prompt: %d tokens, %d image rows, positions 0..%d\n",
                       q.n, q.n_tokens, q.n - 1);
                if (!ok) {
                    MH_ERR("the image prompt is not the expected marker, rows and positions");
                    failures++;
                } else if (vo.embd) {
                    /* the rows in the prompt are the rows of the tower */
                    for (int t2 = 0; t2 < vo.n_tokens; t2++)
                        if (memcmp(q.embd + (size_t)(t2 + 1) * (size_t)p.out_dim,
                                   vo.embd + (size_t)t2 * (size_t)p.out_dim,
                                   sizeof(float) * (size_t)p.out_dim) != 0) {
                            MH_ERR("the prompt rows are not the rows of the tower");
                            failures++;
                            break;
                        }
                }
                mh_vl_prompt_free(&q);
                /* numbered asset references and malformed markers */
                mh_media_list ml;
                memset(&ml, 0, sizeof ml);
                for (int k = 0; k < 2; k++) {
                    ml.refs[ml.n].kind = MH_MEDIA_IMAGE;
                    snprintf(ml.refs[ml.n].path, sizeof ml.refs[ml.n].path, "%s", ipath);
                    ml.n++;
                }
                if (mh_vl_prompt_build_assets(&p, tok, "<image:2> and <image>", &ml, 0,
                                              4, 0, &q, err, sizeof err) != 0) {
                    MH_ERR("numbered image prompt: %s", err);
                    failures++;
                } else {
                    int n_img = 0, second_vs = 0;
                    for (int i = 0; i < q.n; i++) n_img += q.is_img[i] ? 1 : 0;
                    for (int i = 66; i < q.n; i++)
                        if (q.ids[i] == id_vs) { second_vs = 1; break; }
                    const int ok2 = q.n_tokens == 128 && n_img == 128 &&
                                    q.ids[0] == id_vs && q.ids[65] == id_ve &&
                                    second_vs;
                    printf("  prompt: numbered asset references (%d rows): %s\n",
                           q.n_tokens, ok2 ? "ok" : "FAIL");
                    if (!ok2) failures++;
                    mh_vl_prompt_free(&q);
                }
                err[0] = 0;
                if (mh_vl_prompt_build_assets(&p, tok, "<image:3>", &ml, 0, 4, 0,
                                              &q, err, sizeof err) == 0) {
                    MH_ERR("missing asset 3 was accepted");
                    failures++;
                    mh_vl_prompt_free(&q);
                } else {
                    printf("  prompt: missing asset is refused: ok\n");
                }
                err[0] = 0;
                if (mh_vl_prompt_build_assets(&p, tok, "<audio:1>", &ml, 0, 4, 0,
                                              &q, err, sizeof err) == 0) {
                    MH_ERR("audio marker without audio tower was accepted");
                    failures++;
                    mh_vl_prompt_free(&q);
                } else {
                    printf("  prompt: missing kind is refused: ok\n");
                }

                /* video timing, segment markers, per-asset segments and errors */
                {
                    const int vw = 256, vh = 256, nvf = 4;
                    const size_t ysz = (size_t)vw * (size_t)vh;
                    const size_t csz = (size_t)(vw / 2) * (size_t)(vh / 2);
                    const size_t fsz = ysz + 2 * csz;
                    unsigned char *ybuf = malloc(fsz);
                    FILE *yf = ybuf ? fopen(ypath, "wb") : NULL;
                    int made = yf != NULL;
                    if (made) {
                        if (fputs("YUV4MPEG2 W256 H256 F10:1 Ip A0:0 C420jpeg\n", yf) < 0)
                            made = 0;
                        for (int f = 0; f < nvf && made; f++) {
                            memset(ybuf, 64 + f * 32, ysz);
                            memset(ybuf + ysz, 128, 2 * csz);
                            if (fputs("FRAME\n", yf) < 0 || fwrite(ybuf, 1, fsz, yf) != fsz)
                                made = 0;
                        }
                        if (fclose(yf) != 0) made = 0;
                    }
                    free(ybuf);
                    mh_vision_out vv;
                    memset(&vv, 0, sizeof vv);
                    if (!made) {
                        MH_ERR("cannot make the tiny test video");
                        failures++;
                    } else if (vision_encode_video_path(&p, ypath, 0, 4, &vv, err, sizeof err) != 0) {
                        MH_ERR("video encode: %s", err);
                        failures++;
                    } else {
                        const int okv = vv.n_slices == 2 && vv.n_slice_times == 2 &&
                            vv.slice_tokens > 0 && vv.n_tokens == 2 * vv.slice_tokens &&
                            vv.slice_t0 && vv.slice_t1 &&
                            fabs(vv.slice_t0[0]) < 1e-9 && fabs(vv.slice_t1[0] - 0.2) < 1e-6 &&
                            fabs(vv.slice_t0[1] - 0.2) < 1e-6 && fabs(vv.slice_t1[1] - 0.4) < 1e-6;
                        printf("  video timing: %d slices of %d tokens, [%g,%g) [%g,%g): %s\n",
                               vv.n_slices, vv.slice_tokens,
                               vv.slice_t0 ? vv.slice_t0[0] : -1.0, vv.slice_t1 ? vv.slice_t1[0] : -1.0,
                               vv.slice_t0 ? vv.slice_t0[1] : -1.0, vv.slice_t1 ? vv.slice_t1[1] : -1.0,
                               okv ? "ok" : "FAIL");
                        if (!okv) failures++;
                        if (okv) {
                            const int id_vid = tok_lookup(tok, "<|video|>");
                            mh_media_list vml, iml, aml;
                            memset(&vml, 0, sizeof vml);
                            vml.refs[0].kind = MH_MEDIA_VIDEO;
                            snprintf(vml.refs[0].path, sizeof vml.refs[0].path, "%s", ypath);
                            vml.n = 1;
                            memset(&iml, 0, sizeof iml);
                            iml.refs[0].kind = MH_MEDIA_IMAGE;
                            snprintf(iml.refs[0].path, sizeof iml.refs[0].path, "%s", ipath);
                            iml.n = 1;
                            memset(&aml, 0, sizeof aml);
                            aml.refs[0].kind = MH_MEDIA_AUDIO;
                            snprintf(aml.refs[0].path, sizeof aml.refs[0].path, "%s", ipath);
                            aml.n = 1;
                            mh_vl_prompt vq;
                            memset(&vq, 0, sizeof vq);
                            int okp = id_vid >= 0 &&
                                mh_vl_prompt_build_assets(&p, tok, "<video>", &vml, 0, 4, 0,
                                                          &vq, err, sizeof err) == 0 &&
                                vq.n_tokens == vv.n_tokens && vq.n == vv.n_tokens + 2 &&
                                vq.ids[0] == id_vs && vq.ids[vq.n - 1] == id_ve;
                            if (okp)
                                for (int k = 0; k < vq.n_tokens; k++)
                                    if (vq.ids[1 + k] != id_vid || !vq.is_img[1 + k] ||
                                        memcmp(vq.embd + (size_t)(1 + k) * (size_t)p.out_dim,
                                               vv.embd + (size_t)k * (size_t)p.out_dim,
                                               sizeof(float) * (size_t)p.out_dim) != 0) {
                                        okp = 0;
                                        break;
                                    }
                            printf("  prompt: full video (%d rows): %s\n", vv.n_tokens,
                                   okp ? "ok" : "FAIL");
                            if (!okp) failures++;
                            mh_vl_prompt_free(&vq);

                            memset(&vq, 0, sizeof vq);
                            int oks = mh_vl_prompt_build_assets(&p, tok, "<video:1:0.25-0.35>",
                                                                 &vml, 0, 4, 0, &vq, err,
                                                                 sizeof err) == 0 &&
                                vq.n_tokens == vv.slice_tokens &&
                                vq.n == vv.slice_tokens + 2 && vq.ids[0] == id_vs &&
                                vq.ids[1] == id_vid && vq.ids[vq.n - 1] == id_ve;
                            if (oks)
                                for (int k = 0; k < vq.n_tokens; k++)
                                    if (memcmp(vq.embd + (size_t)(1 + k) * (size_t)p.out_dim,
                                               vv.embd + (size_t)(vv.slice_tokens + k) * (size_t)p.out_dim,
                                               sizeof(float) * (size_t)p.out_dim) != 0) {
                                        oks = 0;
                                        break;
                                    }
                            printf("  prompt: video segment 0.25-0.35 picks slice 2 (%d rows): %s\n",
                                   vv.slice_tokens, oks ? "ok" : "FAIL");
                            if (!oks) failures++;
                            mh_vl_prompt_free(&vq);

                            vml.refs[0].start = 0.25;
                            vml.refs[0].end = 0.35;
                            memset(&vq, 0, sizeof vq);
                            int oka = mh_vl_prompt_build_assets(&p, tok, "<video>", &vml, 0, 4, 0,
                                                                 &vq, err, sizeof err) == 0 &&
                                vq.n_tokens == vv.slice_tokens &&
                                vq.n == vv.slice_tokens + 2;
                            if (oka)
                                for (int k = 0; k < vq.n_tokens; k++)
                                    if (memcmp(vq.embd + (size_t)(1 + k) * (size_t)p.out_dim,
                                               vv.embd + (size_t)(vv.slice_tokens + k) * (size_t)p.out_dim,
                                               sizeof(float) * (size_t)p.out_dim) != 0) {
                                        oka = 0;
                                        break;
                                    }
                            printf("  prompt: video asset segment 0.25-0.35 picks slice 2: %s\n",
                                   oka ? "ok" : "FAIL");
                            if (!oka) failures++;
                            mh_vl_prompt_free(&vq);
                            vml.refs[0].start = 0;
                            vml.refs[0].end = 0;

                            struct {
                                const char *text;
                                const mh_media_list *med;
                                const char *want;
                                const char *name;
                            } cases[] = {
                                { "<video:1:0.3-0.2>", &vml, "segment end must be after its start",
                                  "video segment end before start" },
                                { "<image:1:0-1>", &iml, "time segments are supported only on",
                                  "image segment" },
                                { "<video:1:5-6>", &vml, "selects no frames",
                                  "video segment with no frames" },
                                { "<video:1:0.1-0.2x>", &vml, "malformed media marker",
                                  "malformed video segment" },
                                { "<video:2>", &vml, "not attached", "missing video asset index" },
                                { "<audio:1:2-1>", &aml,
                                  "segment end must be after its start",
                                  "audio segment end before start" },
                            };
                            for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
                                memset(&vq, 0, sizeof vq);
                                err[0] = 0;
                                int rc = mh_vl_prompt_build_assets(&p, tok, cases[ci].text,
                                                                    cases[ci].med, 0, 4, 0,
                                                                    &vq, err, sizeof err);
                                int ok = rc != 0 && err[0] &&
                                    strstr(err, cases[ci].want) != NULL;
                                printf("  prompt: %s refused: %s\n", cases[ci].name,
                                       ok ? "ok" : "FAIL");
                                if (!ok) {
                                    failures++;
                                    if (err[0]) printf("    error: %s\n", err);
                                }
                                if (rc == 0) mh_vl_prompt_free(&vq);
                            }
                        }
                        vision_free(&vv);
                    }
                    unlink(ypath);
                }
            }
            if (tok) tok_free(tok);
            mh_model_free(&tm);
        }
    }

    /* speech decoder availability and argument checks */
    {
        mh_lfm3_gen *gen = (mh_lfm3_gen *)1;
        err[0] = 0;
        int rc = lfm3_gen_open(&p, 32, &gen, err, sizeof err);
        int ok = !mmproj_has_lfm3_gen(&p) && rc != 0 && gen == NULL && err[0] &&
                 strstr(err, "lfm3a_gen") != NULL;
        printf("  speech: projector without lfm3a_gen is refused: %s\n",
               ok ? "ok" : "FAIL");
        if (!ok) failures++;
        int codes12[12] = { 0 }, eos = 0;
        float row4[4] = { 0 };
        err[0] = 0;
        ok = lfm3_gen_sample(NULL, row4, codes12, &eos, err, sizeof err) != 0 &&
             lfm3_gen_feedback(NULL, codes12, row4, err, sizeof err) != 0 &&
             lfm3_gen_decode(NULL, codes12, err, sizeof err) != 0 &&
             lfm3_gen_flush(NULL, err, sizeof err) != 0;
        int pn = -1;
        const float *ppcm = lfm3_gen_pcm(NULL, &pn);
        ok = ok && ppcm == NULL && pn == 0 && lfm3_gen_rate(NULL) == 24000;
        printf("  speech: null generator arguments are refused: %s\n",
               ok ? "ok" : "FAIL");
        if (!ok) failures++;
        err[0] = 0;
        rc = session_speak(NULL, "hi", "female", "en", "/tmp/mh_speech_test.wav",
                           1, 0.4f, 1, err, sizeof err);
        ok = rc != 0 && err[0] && strstr(err, "speech needs") != NULL;
        printf("  speech: missing session is refused: %s\n", ok ? "ok" : "FAIL");
        if (!ok) failures++;
    }

    vision_free(&vo);
    mh_image_free(&img);
    mmproj_close(&p);
    unlink(mpath);
    unlink(tpath);
    unlink(ipath);
    unlink(ypath);
    return failures ? 1 : 0;
}

/* one tiny model, end to end. style 0 is a llama block, style 1 is latent
 * attention with routed experts, so every new op meets the same check. */
static int selftest_model_style(uint32_t seed, int style)
{
    char path[256];
    /* the pid keeps two runs apart: a shared name in /tmp lets another process
     * pre-create the file or swap it for a link */
    snprintf(path, sizeof path, "/tmp/mh_selftest_%ld_%u_%d.gguf",
             (long)getpid(), seed, style);
    char err[256] = { 0 };
    static const char *what[] = { "(llama block)",
                                  "(latent attention + routed experts)",
                                  "(hybrid: gated shortconv + gated attention)" };
    printf("== tiny model %s: write, parse, stream, forward ==\n",
           what[style >= 0 && style <= 2 ? style : 0]);
    if (gguf_write_test_model(path, seed, style, err, sizeof err) != 0) {
        MH_ERR("writer: %s", err);
        return 1;
    }

    mh_model m;
    if (mh_model_load(&m, path, err, sizeof err) != 0) {
        MH_ERR("load: %s", err);
        unlink(path);
        return 1;
    }
    printf("  arch %s, vocab %d, embd %u, layers %u, heads %u/%u, ff %u\n",
           m.g.arch, m.n_vocab, m.g.n_embd, m.g.n_layer, m.g.n_head, m.g.n_head_kv, m.g.n_ff);

    int failures = 0;
    mh_tokenizer *tok = tok_init(&m.g);
    if (!tok) { MH_ERR("tokenizer init failed"); failures++; }
    else {
        /* tokenizer: encode and decode back */
        int ids[64];
        int n = tok_encode(tok, "the cat sat", ids, 64);
        char text[128] = { 0 };
        for (int i = 0; i < n; i++) {
            char buf[64];
            tok_text(tok, ids[i], buf, sizeof buf);
            strncat(text, buf, sizeof text - strlen(text) - 1);
        }
        printf("  tokenizer: \"the cat sat\" -> %d tokens -> \"%s\"\n", n, text);
        if (strcmp(text, "the cat sat") != 0) { MH_ERR("tokenizer round trip mismatch"); failures++; }
    }

    mh_ws ws;
    if (ws_open(&ws, path, 1u << 16, 0, 0) != 0) { MH_ERR("cannot open weights"); failures++; }
    else {
        const mh_backend *be = mh_backend_best();
        mh_ctx c;
        int n_ctx = 32;
        if (fwd_init(&c, &m, &ws, be, n_ctx) != 0) { MH_ERR("fwd_init failed"); failures++; }
        else {
            mh_ref_model rm;
            mh_ref_state rs;
            if (ref_model_from(&m, &ws, be, &rm, (int)m.g.n_layer, -1) != 0) {
                MH_ERR("cannot load reference weights");
                ref_model_free(&rm, (int)m.g.n_layer);
                failures++;
            } else {
                mh_ref_state_init(&rs, &rm, n_ctx);
                double *rlog = mh_alloc(sizeof(double) * (size_t)m.n_vocab);
                float *flog = NULL;
                double worst = 0.0;
                int good = 1;
                for (int pos = 0; pos < 4; pos++) {
                    int token = (pos * 7) % m.n_vocab;
                    if (fwd_forward(&c, token, pos, &flog) != 0) { good = 0; break; }
                    mh_ref_forward(&rm, &rs, token, pos, rlog);
                    for (int i = 0; i < m.n_vocab; i++) {
                        if (!isfinite(flog[i])) { good = 0; break; }
                        double denom = fabs(rlog[i]) > 1e-9 ? fabs(rlog[i]) : 1.0;
                        double e = fabs((double)flog[i] - rlog[i]) / denom;
                        if (e > worst) worst = e;
                    }
                }
                printf("  forward: best backend %s, worst logit rel err vs double: %.2e\n", be->name, worst);
                if (!good || worst > 2e-4) { MH_ERR("forward does not match the double reference"); failures++; }

                /* the opt-in int8 kernel runs in the same forward pass as the
                 * float one, over the same tokens, against the same double
                 * reference, but with its own limit */
                int q4k_planes = 0;
                for (int ti = 0; ti < m.g.n_tensors; ti++)
                    if (m.g.tensors[ti].type == MH_T_Q4_K) q4k_planes++;
                if (q4k_planes == 0) {
                    /* style 1 has none by design; the op check covers the kernel */
                    printf("  forward int8: no Q4_K plane in this shape\n");
                    if (!style) {
                        MH_ERR("no Q4_K plane in the tiny model: the int8 path is not exercised");
                        failures++;
                    }
                } else if (mh_backend_i8_level(be) > 0) {
                    mh_ctx ci;
                    int user_i8 = g_int8_act;
                    g_int8_act = 1;
                    mh_i8_calls = 0;
                    if (fwd_init(&ci, &m, &ws, be, n_ctx) != 0) {
                        MH_ERR("cannot start a forward pass with int8 activations");
                        failures++;
                    } else {
                        mh_ref_state rsi;
                        mh_ref_state_init(&rsi, &rm, n_ctx);
                        float *ilog = NULL;
                        double iworst = 0.0;
                        int ibad = 0;
                        for (int pos = 0; pos < 4 && !ibad; pos++) {
                            int token = (pos * 7) % m.n_vocab;
                            if (fwd_forward(&ci, token, pos, &ilog) != 0) { ibad = 1; break; }
                            mh_ref_forward(&rm, &rsi, token, pos, rlog);
                            double refmax = 0.0;
                            for (int i = 0; i < m.n_vocab; i++)
                                refmax = MH_MAX(refmax, fabs(rlog[i]));
                            for (int i = 0; i < m.n_vocab; i++) {
                                if (!isfinite(ilog[i])) { ibad = 1; break; }
                                if (fabs(rlog[i]) < MH_I8_LOGIT_FLOOR * refmax) continue;
                                double e = fabs((double)ilog[i] - rlog[i]) / fabs(rlog[i]);
                                if (e > iworst) iworst = e;
                            }
                        }
                        printf("  forward int8: %d Q4_K planes, %d int8 kernel calls, "
                               "worst logit rel err vs double: %.2e (limit %.0e)\n",
                               q4k_planes, mh_i8_calls, iworst, MH_I8_FWD_LIMIT);
                        if (mh_i8_calls == 0) {
                            MH_ERR("int8 activations were on, but the int8 kernel never ran");
                            failures++;
                        }
                        if (ibad || iworst > MH_I8_FWD_LIMIT) {
                            MH_ERR("int8 forward does not match the double reference%s",
                                   ibad ? " (bad value or not finite)" : "");
                            failures++;
                        }
                        mh_ref_state_free(&rsi);
                        fwd_free(&ci);
                    }
                    g_int8_act = user_i8;
                } else {
                    printf("  forward int8: skipped (needs avx_vnni and an int8 kernel; the op check covers it)\n");
                }

                /* a prompt slice must give the same logits as one token at a time */
                {
                    mh_ctx c3, c4;
                    int have3 = fwd_init(&c3, &m, &ws, be, n_ctx) == 0;
                    int have4 = fwd_init(&c4, &m, &ws, be, n_ctx) == 0;
                    int toks[4];
                    for (int i = 0; i < 4; i++) toks[i] = (i * 13 + 3) % m.n_vocab;
                    float *a = NULL, *b = NULL;
                    float *rows[4] = { NULL, NULL, NULL, NULL };
                    int ok = have3 && have4;
                    /* keep every row, so each token of the slice is checked, not
                     * only the last one */
                    for (int i = 0; ok && i < 4; i++) {
                        if (fwd_forward(&c3, toks[i], i, &a) != 0) { ok = 0; break; }
                        rows[i] = mh_alloc(sizeof(float) * (size_t)m.n_vocab);
                        memcpy(rows[i], a, sizeof(float) * (size_t)m.n_vocab);
                    }
                    c4.keep_all_logits = 1;   /* every row is compared below */
                    if (ok && fwd_forward_batch(&c4, toks, 4, 0, &b) != 0) ok = 0;
                    /* compare only logits that carry weight: a relative error
                     * means nothing where the logit is near zero */
                    double dmax = 0.0;
                    if (ok)
                        for (int r = 0; r < 4; r++) {
                            const float *got = fwd_logits_row(&c4, r);
                            if (!got) { ok = 0; break; }
                            double rowmax = 0.0;
                            for (int i = 0; i < m.n_vocab; i++)
                                rowmax = MH_MAX(rowmax, fabs((double)rows[r][i]));
                            for (int i = 0; i < m.n_vocab; i++) {
                                if (fabs((double)rows[r][i]) < MH_I8_LOGIT_FLOOR * rowmax) continue;
                                double den = fabs((double)rows[r][i]);
                                dmax = MH_MAX(dmax, fabs((double)rows[r][i] - got[i]) / den);
                            }
                        }
                    for (int i = 0; i < 4; i++) free(rows[i]);
                    printf("  prompt slice vs one by one: %.2e (all %d rows)\n", dmax, 4);
                    if (!ok || dmax > 1e-5) {
                        MH_ERR("batched prompt does not match one token at a time");
                        failures++;
                    }
                    if (have3) fwd_free(&c3);
                    if (have4) fwd_free(&c4);
                }

                /* cross backend: scalar vs best must agree */
                mh_ctx c2;
                if (fwd_init(&c2, &m, &ws, &mh_be_scalar, n_ctx) == 0) {
                    float *f1 = NULL, *f2 = NULL;
                    /* measured against the largest logit, the scale the forward
                     * check uses: a logit near zero makes a plain ratio say
                     * nothing about how far the two backends really are */
                    double xmax = 0.0, amax = 0.0, fmax = 0.0;
                    int xok = 1;
                    for (int pos = 0; pos < 3; pos++) {
                        int token = (pos * 5 + 3) % m.n_vocab;
                        /* a forward can stop, when the memory plan leaves no room
                         * for the k/v cache: the logits stay NULL, so the compare
                         * below must not run (that was a crash) */
                        if (fwd_forward(&c, token, pos, &f1) != 0 ||
                            fwd_forward(&c2, token, pos, &f2) != 0) { xok = 0; break; }
                        for (int i = 0; i < m.n_vocab; i++) {
                            double a1 = fabs((double)f1[i]);
                            double d = fabs((double)f1[i] - f2[i]);
                            if (a1 > fmax) fmax = a1;
                            if (d > amax) amax = d;
                            double denom = a1 > 1e-9 ? a1 : 1.0;
                            xmax = MH_MAX(xmax, d / denom);
                        }
                    }
                    if (!xok) {
                        MH_ERR("the cross backend check could not run: the forward stopped");
                        failures++;
                    } else {
                    printf("  cross backend %s vs scalar: %.2e of the largest logit "
                           "(worst ratio %.2e)\n", be->name,
                           fmax > 0.0 ? amax / fmax : 0.0, xmax);
                    if (fmax > 0.0 && amax > 2e-4 * fmax) {
                        MH_ERR("backends disagree");
                        failures++;
                    }
                    }
                    fwd_free(&c2);
                }

                /* greedy loop must not diverge */
                mh_sampler s;
                sampler_init(&s, 7);
                s.temp = 0.0f;
                float *logits = NULL;
                int ids[8];
                int pos = 0;
                for (int step = 0; step < 8; step++) {
                    int token = step == 0 ? 5 : ids[step - 1];
                    if (fwd_forward(&c, token, pos++, &logits) != 0) { failures++; break; }
                    ids[step] = sampler_pick(&s, logits, m.n_vocab, NULL, 0);
                    if (ids[step] < 0 || ids[step] >= m.n_vocab) { failures++; break; }
                }
                printf("  greedy tokens:");
                for (int i = 0; i < 8; i++) printf(" %d", ids[i]);
                printf("\n");

                uint64_t db = 0, dr = 0, rb = 0, rn = 0;
                ws_stats_io(&ws, &db, &dr, &rb, &rn);
                printf("  weights: disk %.1f KiB in %llu reads, RAM %.1f KiB in %llu blocks, "
                       "peak rss %.1f MiB\n",
                       (double)db / 1024.0, (unsigned long long)dr,
                       (double)rb / 1024.0, (unsigned long long)rn,
                       (double)mh_rss_bytes() / 1048576.0);
                mh_free(rlog);
                mh_ref_state_free(&rs);
                ref_model_free(&rm, (int)m.g.n_layer);
            }
            fwd_free(&c);
        }
        ws_close(&ws);
    }
    tok_free(tok);
    mh_model_free(&m);
    unlink(path);
    printf("%s\n", failures ? "MODEL SELFTEST FAILED" : "model selftest passed");
    return failures;
}

int run_selftest_model(void)
{
    /* The float gate runs with int8 off, whatever the command line asked for:
     * it holds the float path to 2e-4. The int8 kernel is switched on inside
     * selftest_model_style for its own pass, with its own limit, so it cannot
     * hide behind the model gate or rot unnoticed. */
    int user_i8 = g_int8_act;
    g_int8_act = -1;   /* -1 is "off"; 0 would mean auto, which is on */
    int failures = selftest_model_style(2024, 0);
    failures += selftest_model_style(2025, 1);
    failures += selftest_model_style(2026, 2);
    failures += selftest_png_chunks();
    failures += selftest_media();
    failures += selftest_media_hardening();
    failures += selftest_vision();
    g_int8_act = user_i8;
    return failures;
}
