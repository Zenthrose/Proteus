#ifndef MH_PATHSAFE_H
#define MH_PATHSAFE_H

#include <stddef.h>

/* 1 when path, after every symlink is resolved, lands inside root, and out gets
 * the path the tool must open. For a file that does not exist yet, out is the
 * resolved folder joined with the rest of the name. 0 means refuse.
 *
 * The tools open the string in out, not the text the model sent. A link that is
 * swapped after this call cannot change where the open goes, because out has no
 * links left in it. */
int mh_resolve_inside(const char *root, const char *path, char *out, size_t cap);

/* Open a tool path the safe way: the folder chain is walked from an open handle
 * on root with openat and O_NOFOLLOW, so a folder swapped for a link after any
 * check is not followed, and ".." or an absolute path is refused. Takes the
 * flags and mode of the open() it replaces (O_NOFOLLOW and O_CLOEXEC are added).
 * Returns the handle, or -1. */
#include <sys/types.h>
int mh_open_inside(const char *root, const char *path, int flags, mode_t mode);

#endif
