/* fwd_logits.c - the last step: output norm, one read of the output matrix,
 * and the logits rows. One row per token of the slice. */
#include "fwd_internal.h"

#include <math.h>

int fwd_output_run(mh_ctx *c, fwd_slice *s, float **logits_out)
{
    const int n = s->n, n_embd = c->n_embd;
    float *row[MH_BATCH_MAX];
    /* Only the last row is ever returned, so a prompt slice reads the output
     * matrix for that one token. keep_all_logits is for the self-test, which
     * compares every row of the slice. */
    const int first = c->keep_all_logits ? 0 : n - 1;
    for (int i = first; i < n; i++) {
        c->be->rmsnorm(s->hn[i], s->xb[i], c->norm_out, n_embd, c->eps);
        row[i] = c->logits_b + (size_t)i * (size_t)c->n_vocab;
    }
    if (fwd_mv_op(c, c->m->idx_output, s->hn + first, row + first, n - first,
                  MH_OP_LOGITS) != 0) return -1;
    /* gemma caps the logits; without this the tail of the distribution is flat */
    if (c->m->logit_softcap > 0.0f) {
        const double cap = (double)c->m->logit_softcap;
        for (int i = first; i < n; i++)
            for (int j = 0; j < c->n_vocab; j++)
                row[i][j] = (float)(cap * tanh((double)row[i][j] / cap));
    }
    ws_warm_flush(c->ws);   /* nothing of this pass is still wanted */
    *logits_out = row[n - 1];
    return 0;
}

const float *fwd_logits_row(const mh_ctx *c, int i)
{
    if (!c->logits_b || i < 0 || i >= c->bat) return NULL;
    return c->logits_b + (size_t)i * (size_t)c->n_vocab;
}
