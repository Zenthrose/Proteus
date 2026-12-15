/* memory.h - Obsidian vaults as long-term memory, kept by the harness itself.
 *
 * A vault is a folder of plain .md notes. It is not part of the project, so the
 * command cage never covers it: only the note tools reach a vault, and only
 * when the tool call names one ("vault": "notes"). A tool call with no vault
 * stays inside the project, as before.
 */
#ifndef MH_MEMORY_H
#define MH_MEMORY_H

#include <stddef.h>

#define MH_MEMORY_MAX  4      /* enough for a few areas of work */
#define MH_MEMORY_NAME 32
#define MH_MEMORY_PATH 1024

/* what memory_add() reports */
#define MEMORY_OK   0
#define MEMORY_BAD -1   /* bad name, no such folder, or the list is full */
#define MEMORY_DUP -2   /* that name is in the list already */

typedef struct {
    int  n;
    char name[MH_MEMORY_MAX][MH_MEMORY_NAME];
    char path[MH_MEMORY_MAX][MH_MEMORY_PATH];   /* the resolved folder */
} mh_memory;

void memory_init(mh_memory *m);

/* Add one vault. The name is 1..31 characters of a-z, 0-9, _ or -, and the path
 * must be an existing folder; it is stored as realpath() resolves it. A name
 * that is in the list already is not taken over by a new folder: the call says
 * MEMORY_DUP and the list is unchanged. */
int  memory_add(mh_memory *m, const char *name, const char *path);
void memory_remove(mh_memory *m, int i);
/* the resolved folder of that name, or NULL */
const char *memory_root(const mh_memory *m, const char *name);

/* The block the agent system prompt adds, written into buf as far as cap allows,
 * and an empty buf when there is no vault. Room for about 400 bytes, plus 110
 * per vault, holds every vault. */
void memory_prompt(const mh_memory *m, char *buf, size_t cap);

#endif
