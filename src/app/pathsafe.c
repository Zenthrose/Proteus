/* Keep a tool path inside the project, symlinks included, and hand back the
 * resolved path the tool then opens.
 *
 * Two earlier holes are closed here. A text-only check let a link reach any
 * file on the disk. A resolved check that the tool did not use still left a
 * gap: a link swapped between the check and the open was followed anyway. So
 * this function returns the one path the tool must open, and that path has no
 * link left in it. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "app/pathsafe.h"

#define PSZ 4096

/* root itself or something below it, and not a sibling like /root2 */
static int under(const char *root, const char *path)
{
    size_t n = strlen(root);
    if (n == 0 || strncmp(path, root, n) != 0) return 0;
    return path[n] == 0 || path[n] == '/';
}

/* A path part that is exactly "..": that is what steps out of the project. A
 * name that merely contains two dots, such as notes..md, is allowed. */
static int has_dotdot(const char *path)
{
    for (const char *p = path; *p; ) {
        const char *e = strchr(p, '/');
        const size_t n = e ? (size_t)(e - p) : strlen(p);
        if (n == 2 && p[0] == '.' && p[1] == '.') return 1;
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

int mh_resolve_inside(const char *root, const char *path, char *out, size_t cap)
{
    char base[PSZ], real[PSZ], dir[PSZ], rest[PSZ], tmp[PSZ], cand[PSZ];

    if (!root || !*root || !path || !*path || !out || cap == 0) return 0;
    if (path[0] == '/') return 0;
    if (has_dotdot(path)) return 0;
    if (!realpath(root, base)) return 0;

    /* a relative tool path is relative to the project root, so the answer does
     * not depend on where the process happens to stand */
    if (snprintf(cand, sizeof cand, "%s/%s", base, path) >= (int)sizeof cand) return 0;

    /* the file is there: this is the file the kernel would open */
    if (realpath(cand, real)) {
        if (!under(base, real)) return 0;
        if ((size_t)snprintf(out, cap, "%s", real) >= cap) return 0;
        return 1;
    }

    /* not there yet: resolve the deepest folder that does exist, then join the
     * rest of the name to it. A write then lands in that folder, whatever
     * happens to the links afterwards. */
    if (snprintf(dir, sizeof dir, "%s", cand) >= (int)sizeof dir) return 0;
    rest[0] = 0;
    for (;;) {
        char *slash = strrchr(dir, '/');
        if (!slash) {
            if (snprintf(tmp, sizeof tmp, "%s%s%s", dir, *rest ? "/" : "", rest) >= (int)sizeof tmp) return 0;
            if (snprintf(rest, sizeof rest, "%s", tmp) >= (int)sizeof rest) return 0;
            if (snprintf(dir, sizeof dir, ".") >= (int)sizeof dir) return 0;
            break;
        }
        if (snprintf(tmp, sizeof tmp, "%s%s%s", slash + 1, *rest ? "/" : "", rest) >= (int)sizeof tmp) return 0;
        if (snprintf(rest, sizeof rest, "%s", tmp) >= (int)sizeof rest) return 0;
        *slash = 0;
        if (!*dir) {
            if (snprintf(dir, sizeof dir, ".") >= (int)sizeof dir) return 0;
            break;
        }
        if (realpath(dir, real)) break;
    }
    if (!realpath(dir, real)) return 0;
    if (!under(base, real)) return 0;
    if ((size_t)snprintf(out, cap, "%s/%s", real, rest) >= cap) return 0;
    return 1;
}

/* The check above still leaves one gap: between resolving a folder and opening
 * the file, that folder can be replaced by a link to somewhere else. The open
 * below has no such gap. It starts from a handle on the project folder and
 * walks the parts with openat, each one with O_NOFOLLOW, so each step is
 * relative to a folder this process already holds. A link anywhere in the path
 * fails the open instead of being followed. */
int mh_open_inside(const char *root, const char *path, int flags, mode_t mode)
{
    char base[PSZ], rel[PSZ];
    if (!root || !*root || !path || !*path) return -1;
    if (path[0] == '/') return -1;
    if (!realpath(root, base)) return -1;
    if (snprintf(rel, sizeof rel, "%s", path) >= (int)sizeof rel) return -1;

    int dfd = open(base, O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    int fd = -1;
    char *p = rel;
    for (int part = 0; part < 64; part++) {
        char *slash = strchr(p, '/');
        if (slash) *slash = 0;
        if (*p == 0 || strcmp(p, ".") == 0) {
            if (!slash) {   /* a trailing slash: the folder itself */
                fd = openat(dfd, ".", (flags & ~(O_CREAT | O_EXCL | O_TRUNC)) | O_CLOEXEC, mode);
                break;
            }
            p = slash + 1;
            continue;
        }
        if (strcmp(p, "..") == 0) break;   /* never step up */
        if (!slash) {
            fd = openat(dfd, p, flags | O_NOFOLLOW | O_CLOEXEC, mode);
            break;
        }
        int next = openat(dfd, p, O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        close(dfd);
        dfd = -1;
        if (next < 0) return -1;
        dfd = next;
        p = slash + 1;
    }
    if (dfd >= 0) close(dfd);
    return fd;
}
