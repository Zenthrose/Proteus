#ifndef MH_SELFTEST_H
#define MH_SELFTEST_H

int run_selftest(void);
/* Compare the first `layers` layers of a real model against the double
 * reference: logits after that layer, per prompt position. */
int run_refcheck(const char *model, int layers);         /* math, every usable backend, against double reference */
int run_selftest_model(void);   /* tiny model: parse, stream, forward, compare to double */
int run_bench(void);            /* per-backend throughput table */

#endif
