/* core.h - logging, memory, files, time. No external dependency. */
#ifndef MH_CORE_H
#define MH_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MH_LOG(...) do { fprintf(stderr, "[proteus] "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)
#define MH_ERR(...) do { fprintf(stderr, "[proteus] error: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)
#define MH_FATAL(...) do { fprintf(stderr, "[proteus] fatal: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

#define MH_MIN(a, b) ((a) < (b) ? (a) : (b))
#define MH_MAX(a, b) ((a) > (b) ? (a) : (b))
#define MH_ARRAY_LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* --- time and memory --- */
double mh_now(void);                 /* monotonic seconds */

/* Where the time goes, with --profile on. The forward pass times each matvec
 * and adds it to one bucket; off means no clock calls at all. */
enum { MH_OP_QKV, MH_OP_ATTN_OUT, MH_OP_FFN_GATE_UP, MH_OP_FFN_DOWN,
       MH_OP_LOGITS, MH_OP_OTHER, MH_OP_N };
extern int    mh_logits_all;   /* A/B: output matvec for every row of a slice */
extern int    mh_op_on;
extern int    mh_diag_on;      /* --diag: time tokenizer, sampling and I/O */
extern double mh_op_sec[MH_OP_N];
extern double mh_attn_sec;   /* time in the attention block, not a matvec */
extern double mh_layer_sec;  /* whole layer bodies, matvecs and glue together */
extern double mh_norm_sec;   /* the norms and rope inside a layer, no matvec */
/* the attention block split into its three parts, for MH_OP */
void mh_attn_parts(double *score, double *soft, double *val);
extern long   mh_op_calls[MH_OP_N];
static inline void mh_op_add(int op, double dt)
{
    mh_op_sec[op] += dt;
    mh_op_calls[op]++;
}
long   mh_rss_bytes(void);           /* resident set size, -1 on failure */
long   mh_total_ram(void);
long   mh_avail_ram(void);

void *mh_alloc(size_t n);            /* 64-byte aligned, zeroed */
/* Reserved without committing pages: the memory is only taken as it is
 * touched. For a cache that fills over time, like the k/v rows. NULL when the
 * kernel refuses the reservation. */
void *mh_alloc_lazy(size_t n);
void  mh_free_lazy(void *p, size_t n);
void *mh_alloc_aligned(size_t n, size_t align);
void *mh_realloc(void *p, size_t n);
void  mh_free(void *p);

/* --- files --- */
char  *mh_read_file(const char *path, size_t *out_len); /* whole file, only for config/state */
int    mh_write_file(const char *path, const void *data, size_t len);
int    mh_ensure_dir(const char *path);

uint64_t mh_hash_str(const char *s);
uint64_t mh_hash_bytes(const void *p, size_t n);

/* --- arena --- */
typedef struct mh_arena mh_arena;
mh_arena *mh_arena_new(size_t block_size);
void     *mh_arena_alloc(mh_arena *a, size_t n);
char     *mh_arena_strdup(mh_arena *a, const char *s);
void      mh_arena_free(mh_arena *a);

#endif
