/* memplan.h - one memory budget for the whole engine.
 *
 * The resident copy of the weights, the block cache and the k/v cache used to
 * pick a share of free memory each, so together they could add up to more than
 * the machine has. They now come out of one total, and each one asks this plan
 * for its share.
 *
 * The total is 60% of MemAvailable at the first call, less a 2 GiB reserve that
 * stays with the system. MH_MEM_ALLOW_MB pins it to a fixed size, for tests.
 * Every big allocation also checks the memory free at that moment, so memory
 * another program takes later cannot start the OOM killer.
 */
#ifndef MH_MEMPLAN_H
#define MH_MEMPLAN_H

#include <stddef.h>

#define MH_MEM_PLAN_AUTO ((size_t)-1)   /* "the plan decides this share" */

/* The one total, in bytes. 0 when /proc cannot be read. */
size_t mh_mem_plan_total(void);

/* May the whole file stay in ram? Returns the bytes to take: the file when it
 * fits inside the resident share, else 0. Records the choice for the others. */
size_t mh_mem_plan_take_resident(size_t file_bytes);
/* A second file (the vision projector) is added to the resident share. It may
 * stay in ram only when it leaves half of what is left for the k/v cache. */
size_t mh_mem_plan_take_resident_more(size_t file_bytes);
/* How much selective resident memory the plan can still give (up to half the
 * total, inside the memory free now, and leaving a tenth for the k/v cache). */
size_t mh_mem_plan_resident_partial_avail(void);
/* Reserve bytes for the k/v cache before selective residency is planned. The
 * residency share then leaves at least this much room (or the old tenth of the
 * plan, when this is smaller). 0 forgets the reservation. */
void   mh_mem_plan_set_kv_need(size_t bytes);
/* Take up to `want` bytes of selective resident memory; returns what it took. */
size_t mh_mem_plan_take_resident_partial(size_t want);
/* Give back selective resident bytes when the allocation failed. */
void   mh_mem_plan_return_resident(size_t bytes);

/* How much the block cache may have. `asked` is MH_MEM_PLAN_AUTO for "as much
 * as the plan can spare" (a quarter of the total), 0 for no cache, or a byte
 * count from the user. A user count goes past the quarter: it is capped only by
 * the plan left after the resident share, the file size, and the memory free
 * now, so a tenth of the plan stays for the k/v cache. */
size_t mh_mem_plan_take_block(size_t file_bytes, size_t asked);

/* What the k/v cache may take: 60% of what is free right now, but never more
 * than the plan has left after the resident and block shares, and never more
 * than is free now less a small reserve. */
size_t mh_mem_plan_kv_allowed(void);

/* Memory free right now, less a 512 MiB reserve. The plan total is fixed at
 * load; this is the second check, for memory another program took since.
 * MH_MEM_FREE_MB pins it, so a test can hold the rule under pressure. */
size_t mh_mem_plan_room(void);

/* Cap the address space at the plan total plus a small slack, so an allocation
 * past the plan fails here instead of feeding the OOM killer. Returns the cap,
 * or 0 when the kernel refuses or a tighter limit is already in place. */
size_t mh_mem_plan_guard(void);
/* The cap the guard set, or 0. The allocator names it when it runs out. */
size_t mh_mem_plan_cap(void);

/* One line to stderr: the total and the three shares. */
void mh_mem_plan_report(void);

/* tests: forget the taken shares, and pin the total (0 reads /proc again) */
void mh_mem_plan_reset(void);
void mh_mem_plan_set_total(size_t bytes);

#endif
