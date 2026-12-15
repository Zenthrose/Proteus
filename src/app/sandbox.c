/* Confine a command to the project with Landlock.
 *
 * run_command runs a shell, and a shell can open any file the user can open, so
 * checking its arguments would not contain anything. Landlock is a kernel rule
 * set that a process puts on itself: after it, open() fails outside the paths we
 * name, and no child can take the rule off. It needs no root and no helper.
 *
 * The rule set is an allow list, so what a normal program needs to start is
 * named here: the system folders for reading and executing, /tmp and /dev for
 * scratch files and /dev/null, and the project folder for everything. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "app/sandbox.h"

#ifdef __NR_landlock_create_ruleset
#include <linux/landlock.h>

#ifndef LANDLOCK_ACCESS_FS_REFER
#define LANDLOCK_ACCESS_FS_REFER (1ULL << 13)
#endif
#ifndef LANDLOCK_ACCESS_FS_TRUNCATE
#define LANDLOCK_ACCESS_FS_TRUNCATE (1ULL << 14)
#endif
#ifndef LANDLOCK_ACCESS_FS_IOCTL_DEV
#define LANDLOCK_ACCESS_FS_IOCTL_DEV (1ULL << 15)
#endif

#define RO_RIGHTS (LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | \
                   LANDLOCK_ACCESS_FS_READ_DIR)

/* network rights, added to Landlock in ABI 4. The header may be older than the
 * kernel, so the values are written here too. */
#ifndef LANDLOCK_ACCESS_NET_BIND_TCP
#define LANDLOCK_ACCESS_NET_BIND_TCP (1ULL << 0)
#endif
#ifndef LANDLOCK_ACCESS_NET_CONNECT_TCP
#define LANDLOCK_ACCESS_NET_CONNECT_TCP (1ULL << 1)
#endif

/* Add one rule. 0: the rule is in. 1: the path is not here, so there is
 * nothing to allow; an optional folder such as /lib64 is missing on some
 * systems, and that is not an error. -1: the rule is not in, and errno says
 * why. The caller reports that, because a cage with a hole in it is not the
 * cage this function promises. */
static int allow(int ruleset, const char *path, __u64 rights)
{
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        if (e == ENOENT || e == ENOTDIR) return 1;
        errno = e;
        return -1;
    }
    struct landlock_path_beneath_attr pb;
    memset(&pb, 0, sizeof pb);
    pb.allowed_access = rights;
    pb.parent_fd = fd;
    int rc = (int)syscall(__NR_landlock_add_rule, ruleset, LANDLOCK_RULE_PATH_BENEATH, &pb, 0);
    int e = errno;
    close(fd);
    if (rc != 0) { errno = e; return -1; }
    return 0;
}
#endif

int mh_sandbox_apply(const char *root, char *err, size_t cap)
{
    if (err && cap) err[0] = 0;
    if (!root || !*root) { snprintf(err, cap, "no project folder"); return -1; }

#ifdef __NR_landlock_create_ruleset
    int abi = (int)syscall(__NR_landlock_create_ruleset, NULL, 0,
                           LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 1) { snprintf(err, cap, "this kernel has no Landlock"); return -1; }

    __u64 all = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE |
                LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
                LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE |
                LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_DIR |
                LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK |
                LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK |
                LANDLOCK_ACCESS_FS_MAKE_SYM;
    if (abi >= 2) all |= LANDLOCK_ACCESS_FS_REFER;
    if (abi >= 3) all |= LANDLOCK_ACCESS_FS_TRUNCATE;
    if (abi >= 5) all |= LANDLOCK_ACCESS_FS_IOCTL_DEV;

    /* The rule set is named here with both fields, so an older header that
     * lacks handled_access_net still compiles. The kernel gets the size it
     * understands: the network part only from ABI 4 on. */
    struct {
        __u64 fs;
        __u64 net;
    } ra;
    memset(&ra, 0, sizeof ra);
    ra.fs = all;
    /* An empty TCP rule list denies every TCP connect and bind: a command
     * cannot reach a host and cannot listen for one. Landlock does not cover
     * UDP, so DNS still works; this stops a leaked secret in a page fetch. */
    if (abi >= 4) ra.net = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP;
    size_t ra_sz = abi >= 4 ? sizeof ra : sizeof ra.fs;
    int ruleset = (int)syscall(__NR_landlock_create_ruleset, &ra, ra_sz, 0);
    if (ruleset < 0) { snprintf(err, cap, "cannot make a rule set: %s", strerror(errno)); return -1; }

    /* Every rule the cage promises must be in place, so a refusal from the
     * kernel is reported by path and errno. A missing optional folder is
     * skipped by allow() and is not an error. */
    int bad = 0;
    /* the project: read, write, run. A root that cannot be opened at all is a
     * failure even when it is missing, because the command then runs nowhere. */
    if (allow(ruleset, root, all) != 0) {
        snprintf(err, cap, "cannot allow the project folder %s: %s", root, strerror(errno));
        bad = 1;
    }
    /* scratch space and /dev/null, which almost every command touches */
    static const char *rw[] = { "/tmp", "/dev" };
    for (size_t i = 0; !bad && i < sizeof rw / sizeof rw[0]; i++)
        if (allow(ruleset, rw[i], all) < 0) {
            snprintf(err, cap, "cannot allow %s: %s", rw[i], strerror(errno));
            bad = 1;
        }
    /* What a program needs to start, read and run only. Three folders are not
     * here on purpose:
     *   /proc  other processes, memory, and files that never end (/proc/kmsg)
     *   /sys   the host itself: cpu set, DMI serial numbers, MAC addresses
     *   /run   the sessions of the machine, and the DNS stub that
     *          /etc/resolv.conf points at here
     * A look in /run found sockets and no fifo, and an open on a socket fails at
     * once: no file there is known to block a command. /run goes because of the
     * host state it shows, and the DNS stub, which is in line with the denied
     * TCP rules. A program starts without all three, and the tools work in the
     * project with /tmp and /dev. --toolcheck holds this line. */
    static const char *sys[] = { "/usr", "/lib", "/lib64", "/bin", "/sbin",
                                 "/etc", "/opt" };
    for (size_t i = 0; !bad && i < sizeof sys / sizeof sys[0]; i++)
        if (allow(ruleset, sys[i], RO_RIGHTS) < 0) {
            snprintf(err, cap, "cannot allow %s: %s", sys[i], strerror(errno));
            bad = 1;
        }
    if (bad) { close(ruleset); return -1; }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        snprintf(err, cap, "cannot set no_new_privs: %s", strerror(errno));
        close(ruleset);
        return -1;
    }
    if (syscall(__NR_landlock_restrict_self, ruleset, 0) != 0) {
        snprintf(err, cap, "cannot put the rule set on: %s", strerror(errno));
        close(ruleset);
        return -1;
    }
    close(ruleset);
    return 0;
#else
    snprintf(err, cap, "this build has no Landlock syscalls");
    return -1;
#endif
}
