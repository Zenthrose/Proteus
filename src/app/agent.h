/* agent.h - the tool loop: the model proposes a step, the harness runs it. */
#ifndef MH_AGENT_H
#define MH_AGENT_H

#include <stddef.h>

#include "app/memory.h"
#include "app/session.h"

typedef struct {
    /* one line of thought, streamed as it is generated */
    void (*on_text)(void *ud, const char *text);
    void (*on_step)(void *ud, int n, int max);
    void (*on_tool)(void *ud, const char *name, const char *args);
    void (*on_result)(void *ud, const char *name, int ok, const char *output);
    void (*on_done)(void *ud, const char *text, int steps, const mh_stats *st);
    int  (*cancelled)(void *ud);
    /* Asked before a write or a command when o->approve is set. `what` is one
     * line that says what the call will do. 1 allows it, 0 refuses it. */
    int  (*on_approve)(void *ud, const char *what);
    void *ud;
} agent_cb;

typedef struct {
    int   max_steps;      /* 1..12 */
    int   allow_write;    /* 0: read_file and list_dir only */
    int   allow_command;  /* 0: run_command is off, writes may still be on */
    int   max_tokens;     /* per step */
    float temp, top_p;
    int   greedy;
    int   n_ctx;          /* the session's context, for prompt trimming */
    int   compress;       /* 1: summarize the older steps when the log gets long */
    int   approve;        /* 1: a person must say yes before a write or a command */
    /* the memory vaults a tool call may name; NULL when there are none */
    const mh_memory *mem;
} agent_opts;

/* Runs the loop. final_text gets the answer of the last step. Returns 0, -3 on
 * cancel, -1 on error. */
int agent_run(mh_session *s, const char *task, const agent_opts *o,
              const agent_cb *cb, char *final_text, size_t cap,
              char *err, size_t errcap);

/* the system prompt, also shown in the GUI so the user can see what the model
 * was told; buffer may be NULL to just measure */
size_t agent_system_prompt(int allow_write, int allow_command, char *buf, size_t cap);
/* the same, with the memory vaults named in it */
size_t agent_system_prompt_mem(int allow_write, int allow_command, const mh_memory *mem,
                               char *buf, size_t cap);

/* --- test hooks, for --agentcheck ----------------------------------------- */
/* the four tools in the current folder: write, read back, a link out, list_dir */
int agent_tool_selftest(char *err, size_t errcap);
/* the call line reader: a fenced example is not a call, an inline one is */
int agent_call_selftest(char *err, size_t errcap);
/* squeeze a made-up log of nine messages and check what is left */
int agent_compact_selftest(mh_session *s, char *err, size_t errcap);
/* a note written in a vault, read back, and a path that leaves the vault */
int agent_memory_selftest(char *err, size_t errcap);
/* the approval step: a refused write does not touch the file, a refused command
 * does not run, and a yes lets each one through */
int agent_approve_selftest(char *err, size_t errcap);

#endif
