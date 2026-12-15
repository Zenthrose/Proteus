/* reason.c - split a generated reply into reasoning and visible content. */
#include "model/reason.h"

#include <string.h>

enum { R_DETECT = 0, R_REASON = 1, R_CONTENT = 2 };

static const char OPEN_THINK[]  = "<think>";
static const char CLOSE_THINK[] = "</" "think>";
static const char OPEN_KIMI[]   = "\xe2\x97\x81" "think" "\xe2\x96\xb7";
static const char CLOSE_KIMI[]  = "\xe2\x97\x81" "/think" "\xe2\x96\xb7";

static const char *const opens[] = { OPEN_THINK, OPEN_KIMI };
static const char *const closes[] = { CLOSE_THINK, CLOSE_KIMI };
static const size_t open_lens[]  = { sizeof OPEN_THINK - 1, sizeof OPEN_KIMI - 1 };
static const size_t close_lens[] = { sizeof CLOSE_THINK - 1, sizeof CLOSE_KIMI - 1 };

static int is_ws(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static void emit_safe(mh_reason_emit_fn emit, void *ud, int reasoning,
                      const char *text, size_t len)
{
    if (emit && len) emit(ud, reasoning, text, len);
}

void mh_reason_init(mh_reason *r)
{
    if (!r) return;
    memset(r, 0, sizeof *r);
    r->state = R_DETECT;
}

static const char *last_occ(const char *s, const char *needle)
{
    const char *best = NULL;
    for (const char *p = strstr(s, needle); p; p = strstr(p + 1, needle))
        best = p;
    return best;
}

void mh_reason_from_prompt(mh_reason *r, const char *prompt)
{
    if (!r) return;
    mh_reason_init(r);
    if (!prompt) return;
    const char *best = NULL;
    int kind = -1;
    for (int k = 0; k < 2; k++) {
        const char *op = last_occ(prompt, opens[k]);
        if (op && (!best || op > best)) { best = op; kind = k; }
        const char *cl = last_occ(prompt, closes[k]);
        if (cl && (!best || cl > best)) { best = cl; kind = -1; }
    }
    if (kind >= 0) {
        r->state = R_REASON;
        r->kind = kind;
    }
}

/* Look for the close marker of the open block. Return 1 and set *used when it
 * is found, so the caller can emit the bytes after it as content. */
static int feed_reason(mh_reason *r, const char *s, size_t n,
                       mh_reason_emit_fn emit, void *ud, size_t *used)
{
    const char *close = closes[r->kind];
    const size_t clen = close_lens[r->kind];
    size_t i = 0;
    while (i < n) {
        if (r->npend == 0) {
            const char *p = memchr(s + i, (unsigned char)close[0], n - i);
            if (!p) {
                emit_safe(emit, ud, 1, s + i, n - i);
                i = n;
                break;
            }
            size_t skip = (size_t)(p - (s + i));
            if (skip) {
                emit_safe(emit, ud, 1, s + i, skip);
                i += skip;
            }
        }
        if (r->npend < sizeof r->pend) r->pend[r->npend++] = s[i];
        i++;
        while (r->npend > 0) {
            size_t cm = r->npend < clen ? r->npend : clen;
            if (memcmp(r->pend, close, cm) == 0) {
                if (r->npend == clen) {
                    r->npend = 0;
                    r->state = R_CONTENT;
                    *used = i;
                    return 1;
                }
                break;
            }
            emit_safe(emit, ud, 1, r->pend, 1);
            memmove(r->pend, r->pend + 1, r->npend - 1);
            r->npend--;
        }
    }
    *used = i;
    return 0;
}

int mh_reason_feed(mh_reason *r, const char *text, size_t len,
                   mh_reason_emit_fn emit, void *ud)
{
    if (!r) return -1;
    if (!text || !len) return 0;
    size_t i = 0;
    while (i < len) {
        if (r->state == R_CONTENT) {
            emit_safe(emit, ud, 0, text + i, len - i);
            break;
        }
        if (r->state == R_REASON) {
            size_t used = 0;
            int closed = feed_reason(r, text + i, len - i, emit, ud, &used);
            i += used;
            if (closed && i < len) emit_safe(emit, ud, 0, text + i, len - i);
            break;
        }
        /* R_DETECT: hold leading whitespace and a possible opening marker. */
        if (r->npend + 1 >= sizeof r->pend) {
            emit_safe(emit, ud, 0, r->pend, r->npend);
            r->npend = 0;
            r->state = R_CONTENT;
            continue;
        }
        r->pend[r->npend++] = text[i++];
        size_t ws = 0;
        while (ws < r->npend && is_ws((unsigned char)r->pend[ws])) ws++;
        if (ws == r->npend) continue;
        const char *p = r->pend + ws;
        const size_t plen = r->npend - ws;
        int matched = -1, prefix = 0;
        for (int k = 0; k < 2; k++) {
            const size_t ol = open_lens[k];
            const size_t cm = plen < ol ? plen : ol;
            if (memcmp(p, opens[k], cm) == 0) {
                if (plen == ol) { matched = k; break; }
                prefix = 1;
            }
        }
        if (matched >= 0) {
            r->state = R_REASON;
            r->kind = matched;
            r->npend = 0;
            continue;
        }
        if (prefix) continue;
        emit_safe(emit, ud, 0, r->pend, r->npend);
        r->npend = 0;
        r->state = R_CONTENT;
    }
    return 0;
}

int mh_reason_finish(mh_reason *r, mh_reason_emit_fn emit, void *ud)
{
    if (!r) return -1;
    if (r->npend) {
        emit_safe(emit, ud, r->state == R_REASON ? 1 : 0, r->pend, r->npend);
        r->npend = 0;
    }
    return 0;
}
