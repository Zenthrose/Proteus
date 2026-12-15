#ifndef MH_SANDBOX_H
#define MH_SANDBOX_H

#include <stddef.h>

/* Confines this process and every child it starts to the project folder:
 * reads and writes inside root, reads of the system folders a program needs to
 * run (/usr, /lib, /etc and so on), writes in /tmp and /dev only. /proc, /sys
 * and /run are denied: they show the host (processes, cpu, serial numbers,
 * sessions, the DNS stub), and /proc holds files that never end. Everything
 * else on the disk becomes unreachable, for reads as well.
 *
 * Uses Landlock, which needs no privilege and no helper program. Call it in the
 * child, after fork and before exec: it cannot be undone. Returns 0 on success,
 * -1 with a reason in err when the kernel cannot do it. */
int mh_sandbox_apply(const char *root, char *err, size_t cap);

#endif
