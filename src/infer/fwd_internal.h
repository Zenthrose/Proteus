/* fwd_internal.h - what the forward pass files share: one prompt slice of per
 * token vectors, and the three steps that work on it. */
#ifndef MH_FWD_INTERNAL_H
#define MH_FWD_INTERNAL_H

#include "core/core.h"
#include "infer/forward.h"

/* one slice: n tokens, each with its own row in every buffer */
typedef struct {
    float *xb[MH_BATCH_MAX], *hn[MH_BATCH_MAX], *q[MH_BATCH_MAX], *kb[MH_BATCH_MAX];
    float *vb[MH_BATCH_MAX], *ao[MH_BATCH_MAX], *gate[MH_BATCH_MAX];
    float *up[MH_BATCH_MAX], *act[MH_BATCH_MAX];
    int n;
} fwd_slice;

static inline const mh_tensor *fwd_tensor(const mh_ctx *c, int idx)
{
    return &c->m->g.tensors[idx];
}

static inline int fwd_mv_op(mh_ctx *c, int idx, float *const *x, float *const *y, int n,
                            int op)
{
    if (!mh_op_on)
        return ws_matvec_batch(c->ws, c->be, fwd_tensor(c, idx), (const float *const *)x, n, y);
    const double t0 = mh_now();
    const int rc = ws_matvec_batch(c->ws, c->be, fwd_tensor(c, idx),
                                   (const float *const *)x, n, y);
    mh_op_add(op, mh_now() - t0);
    return rc;
}

static inline int fwd_mv_many(mh_ctx *c, int idx, float *const *x, float *const *y, int n)
{
    return fwd_mv_op(c, idx, x, y, n, MH_OP_OTHER);
}

/* start the next tensor's first chunk now: it lands while this matvec runs */
static inline void fwd_warm(mh_ctx *c, int idx)
{
    if (idx >= 0) ws_warm(c->ws, fwd_tensor(c, idx));
}

/* same, for one expert inside a stacked tensor: the slice that the next
 * matvec will ask for, not the start of the tensor */
static inline void fwd_warm_rows(mh_ctx *c, int idx, int row0)
{
    if (idx >= 0) ws_warm_rows(c->ws, fwd_tensor(c, idx), row0);
}

/* point the per token arrays at the rows of the batched buffers */
void fwd_slice_make(mh_ctx *c, int n, fwd_slice *s);
/* attention block and feed forward block of one layer, for every token of the
 * slice. pos is the position of the first token of the slice. */
int  fwd_layer_run(mh_ctx *c, int layer, int pos, fwd_slice *s);
/* output norm, one output matvec, and the logits row of the last token */
int  fwd_output_run(mh_ctx *c, fwd_slice *s, float **logits_out);
/* the dense feed forward, also used by the first layers of a routed model */
int  fwd_ffn_dense(mh_ctx *c, int layer, fwd_slice *s);
/* one layer of an lfm3 hybrid stack: short convolution or gated attention */
int  fwd_lfm_layer(mh_ctx *c, int layer, int pos, fwd_slice *s);

#endif
