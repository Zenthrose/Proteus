/* ws_vectors.c - the small reads: one norm vector, one embedding row, or a
 * whole tensor when a test needs it. These go through the span path, not the
 * chunk scheduler. */
#include <limits.h>

#include "core/core.h"
#include "model/ws_internal.h"

int ws_read_vector(mh_ws *ws, const mh_backend *be, const mh_tensor *t, float *dst)
{
    int n = (int)(t->ne[0] * (t->ne[1] ? t->ne[1] : 1));
    if ((size_t)n * sizeof(float) > ws->chunk) return -1;
    if (ws_read(ws, t->offset, ws->stage, t->nbytes) != 0) return -1;
    be->dequant(dst, ws->stage, n, t->type);
    return 0;
}

int ws_read_row(mh_ws *ws, const mh_backend *be, const mh_tensor *t, int row, float *dst)
{
    int n_in = (int)t->ne[0];
    size_t rb = mh_type_row_bytes(t->type, n_in);
    if (!rb) return -1;
    /* the row is read into the staging buffer, which is chunk + 4096 bytes: a
     * file whose row is wider than that would be copied past its end */
    if (rb > ws->chunk) return -1;
    if (ws_read(ws, t->offset + (uint64_t)row * rb, ws->stage, rb) != 0) return -1;
    be->dequant(dst, ws->stage, n_in, t->type);
    return 0;
}

int ws_load_full(mh_ws *ws, const mh_backend *be, const mh_tensor *t, float *dst)
{
    /* the count is kept in size_t until it is known to fit: a tensor whose dims
     * multiply past INT_MAX would otherwise become a small or negative count */
    size_t ne = (size_t)t->ne[0] * (t->ne[1] ? t->ne[1] : 1) *
                (t->ne[2] ? t->ne[2] : 1) * (t->ne[3] ? t->ne[3] : 1);
    if (ne > INT_MAX) return -1;
    int n = (int)ne;
    const mh_type_info *ti = mh_type(t->type);
    if (!ti) return -1;
    int be_elems = ti->block_elems;
    size_t bb = ti->block_bytes;
    int done = 0;
    while (done < n) {
        int elems = n - done;
        size_t bytes = (size_t)(elems / be_elems) * bb;
        if (bytes > ws->chunk) bytes = ws->chunk / bb * bb;
        elems = (int)(bytes / bb) * be_elems;
        if (ws_read(ws, t->offset + (uint64_t)done / be_elems * bb, ws->stage, bytes) != 0) return -1;
        be->dequant(dst + done, ws->stage, elems, t->type);
        done += elems;
    }
    return 0;
}
