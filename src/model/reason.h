/* reason.h - split a model reply into its reasoning block and final answer.
 *
 * Some chat models open their reply with a plain-text think marker such as
 * <think> or the Kimi marker and close it before the answer. The parser watches
 * only the start of a generated reply, so text inside an answer is not changed.
 */
#ifndef MH_REASON_H
#define MH_REASON_H

#include <stddef.h>

typedef void (*mh_reason_emit_fn)(void *ud, int reasoning, const char *text, size_t len);

typedef struct {
    int    state;       /* internal parser state */
    int    kind;        /* marker family: 0 <think>, 1 Kimi triangles */
    char   pend[128];   /* bytes held while a marker can still match */
    size_t npend;
} mh_reason;

void mh_reason_init(mh_reason *r);
/* Start in reasoning state when the prompt leaves a think block open, so the
 * reply starts with reasoning text and ends with the matching close marker. */
void mh_reason_from_prompt(mh_reason *r, const char *prompt);
/* Feed generated text. Calls emit with reasoning=1 for a think block and
 * reasoning=0 for the visible answer. Returns 0 on success. */
int mh_reason_feed(mh_reason *r, const char *text, size_t len,
                   mh_reason_emit_fn emit, void *ud);
/* Flush held bytes at the end of a reply. Returns 0 on success. */
int mh_reason_finish(mh_reason *r, mh_reason_emit_fn emit, void *ud);

#endif
