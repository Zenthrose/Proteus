/* memory.c - the vault list: a name, a folder, and the prompt block that tells
 * the model which notes it may read and write. */
#include "app/memory.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

void memory_init(mh_memory *m)
{
    if (m) memset(m, 0, sizeof *m);
}

static int good_name(const char *s)
{
    size_t n = s ? strlen(s) : 0;
    if (n < 1 || n >= MH_MEMORY_NAME) return 0;
    for (size_t i = 0; i < n; i++) {
        const char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'))
            return 0;
    }
    return 1;
}

static int memory_find(const mh_memory *m, const char *name)
{
    if (!m || !name) return -1;
    for (int i = 0; i < m->n; i++)
        if (strcmp(m->name[i], name) == 0) return i;
    return -1;
}

int memory_add(mh_memory *m, const char *name, const char *path)
{
    if (!m || !good_name(name) || !path || !*path) return MEMORY_BAD;
    /* the stored path has no ".." and no links left in it, so every tool call
     * resolves against the same folder that was checked here */
    char real[PATH_MAX];
    struct stat st;
    if (!realpath(path, real) || stat(real, &st) != 0 || !S_ISDIR(st.st_mode)) return MEMORY_BAD;
    if (strlen(real) >= MH_MEMORY_PATH) return MEMORY_BAD;

    /* a name that is in the list keeps its folder: the caller says so */
    if (memory_find(m, name) >= 0) return MEMORY_DUP;
    if (m->n >= MH_MEMORY_MAX) return MEMORY_BAD;
    snprintf(m->name[m->n], sizeof m->name[m->n], "%s", name);
    snprintf(m->path[m->n], sizeof m->path[m->n], "%s", real);
    m->n++;
    return MEMORY_OK;
}

void memory_remove(mh_memory *m, int i)
{
    if (!m || i < 0 || i >= m->n) return;
    for (int k = i; k + 1 < m->n; k++) {
        memcpy(m->name[k], m->name[k + 1], sizeof m->name[k]);
        memcpy(m->path[k], m->path[k + 1], sizeof m->path[k]);
    }
    m->n--;
}

const char *memory_root(const mh_memory *m, const char *name)
{
    int i = memory_find(m, name);
    return i < 0 ? NULL : m->path[i];
}

/* one line into buf at offset o, stopped when the room is gone */
static void put(char *buf, size_t cap, size_t *o, const char *fmt, const char *a, const char *b)
{
    if (*o >= cap - 1) return;
    int wrote = snprintf(buf + *o, cap - *o, fmt, a, b);
    if (wrote > 0) *o += (size_t)wrote;
    if (*o >= cap) *o = cap - 1;
}

void memory_prompt(const mh_memory *m, char *buf, size_t cap)
{
    if (buf && cap) buf[0] = 0;
    if (!m || m->n <= 0 || !buf || cap < 2) return;
    size_t o = 0;
    put(buf, cap, &o, "\nMemory vaults (folders of .md notes, outside the project; "
                      "add \"vault\": \"<name>\" to a tool call to work in one):\n%s%s",
        "", "");
    for (int i = 0; i < m->n; i++) put(buf, cap, &o, "  %s  %s\n", m->name[i], m->path[i]);
    put(buf, cap, &o, "Example, a note in the vault %s:\n"
                      "TOOL_CALL {\"tool\":\"read_file\",\"args\":{\"vault\":\"%s\","
                      "\"path\":\"index.md\"}}\n", m->name[0], m->name[0]);
    put(buf, cap, &o,
        "Before a task that may build on earlier work, list a vault and read "
        "its index note. When you learn something that is worth keeping, write a "
        "short note in a vault, one note per topic. A path alone is always in the "
        "project, so name the vault in the call.\n%s%s", "", "");
}
