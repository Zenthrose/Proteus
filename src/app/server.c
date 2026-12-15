/* server.c - optional local HTTP API with streaming. See server.h.
 *
 * Plain C11 sockets, one model session, one request at a time. The parsing is
 * deliberately small and strict: a request body is capped at 2 MiB and a
 * header block at 64 KiB. Streaming uses Server-Sent Events (SSE) and flushes
 * every token with send().
 */
#include "app/server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "core/core.h"

#define S_MAX_HEADER   (64u * 1024u)
#define S_MAX_BODY     (2u * 1024u * 1024u)
#define S_MAX_MESSAGES 128
#define S_RECV_TIMEOUT 30
#define S_SEND_TIMEOUT 120

/* --- growable string ------------------------------------------------------ */

typedef struct {
    char *p;
    size_t len, cap;
    int bad;
} sbuf;

static void sb_reserve(sbuf *b, size_t add)
{
    if (b->bad) return;
    if (add > SIZE_MAX - b->len - 1) { b->bad = 1; return; }
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    char *p = realloc(b->p, cap);
    if (!p) { b->bad = 1; return; }
    b->p = p;
    b->cap = cap;
    if (b->len == 0) b->p[0] = 0;
}

static void sb_add(sbuf *b, const char *s, size_t n)
{
    sb_reserve(b, n);
    if (b->bad) return;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}

static void sb_puts(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }

static void sb_putc(sbuf *b, char c) { sb_add(b, &c, 1); }

static void sb_printf(sbuf *b, const char *fmt, ...)
{
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) { b->bad = 1; va_end(ap2); return; }
    sb_reserve(b, (size_t)n);
    if (!b->bad) vsnprintf(b->p + b->len, b->cap - b->len, fmt, ap2);
    b->len += (size_t)n;
    va_end(ap2);
}

/* JSON string, quoted, with control characters and escapes handled. */
static void sb_json_str(sbuf *b, const char *s)
{
    sb_putc(b, '"');
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        unsigned char c = *p;
        switch (c) {
        case '"':  sb_puts(b, "\\\""); break;
        case '\\': sb_puts(b, "\\\\"); break;
        case '\b': sb_puts(b, "\\b"); break;
        case '\f': sb_puts(b, "\\f"); break;
        case '\n': sb_puts(b, "\\n"); break;
        case '\r': sb_puts(b, "\\r"); break;
        case '\t': sb_puts(b, "\\t"); break;
        default:
            if (c < 0x20) sb_printf(b, "\\u%04x", (unsigned)c);
            else sb_putc(b, (char)c);
        }
    }
    sb_putc(b, '"');
}

/* --- small JSON reader ---------------------------------------------------- */

typedef struct {
    const char *s;
    size_t n, i;
} jc;

static void jw(jc *c)
{
    while (c->i < c->n) {
        char ch = c->s[c->i];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->i++;
        else break;
    }
}

static int jhex(const char *p, unsigned *out)
{
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char h = p[i];
        v <<= 4;
        if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
        else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static void sb_utf8(sbuf *b, unsigned cp)
{
    if (cp < 0x80) sb_putc(b, (char)cp);
    else if (cp < 0x800) {
        sb_putc(b, (char)(0xC0 | (cp >> 6)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        sb_putc(b, (char)(0xE0 | (cp >> 12)));
        sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    } else {
        sb_putc(b, (char)(0xF0 | (cp >> 18)));
        sb_putc(b, (char)(0x80 | ((cp >> 12) & 0x3F)));
        sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sb_putc(b, (char)(0x80 | (cp & 0x3F)));
    }
}

/* Decode one JSON string. Returns malloc'd text or NULL. */
static char *jstring(jc *c)
{
    jw(c);
    if (c->i >= c->n || c->s[c->i] != '"') return NULL;
    c->i++;
    sbuf b = { 0 };
    while (c->i < c->n) {
        unsigned char ch = (unsigned char)c->s[c->i++];
        if (ch == '"') {
            if (b.bad) { free(b.p); return NULL; }
            if (!b.p) b.p = strdup("");
            return b.p;
        }
        if (ch < 0x20) { free(b.p); return NULL; }
        if (ch != '\\') { sb_putc(&b, (char)ch); continue; }
        if (c->i >= c->n) { free(b.p); return NULL; }
        char e = c->s[c->i++];
        switch (e) {
        case '"': sb_putc(&b, '"'); break;
        case '\\': sb_putc(&b, '\\'); break;
        case '/': sb_putc(&b, '/'); break;
        case 'b': sb_putc(&b, '\b'); break;
        case 'f': sb_putc(&b, '\f'); break;
        case 'n': sb_putc(&b, '\n'); break;
        case 'r': sb_putc(&b, '\r'); break;
        case 't': sb_putc(&b, '\t'); break;
        case 'u': {
            if (c->i + 4 > c->n) { free(b.p); return NULL; }
            unsigned cp = 0;
            if (jhex(c->s + c->i, &cp) != 0) { free(b.p); return NULL; }
            c->i += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && c->i + 6 <= c->n &&
                c->s[c->i] == '\\' && c->s[c->i + 1] == 'u') {
                unsigned lo = 0;
                if (jhex(c->s + c->i + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    c->i += 6;
                }
            }
            sb_utf8(&b, cp);
            break;
        }
        default: free(b.p); return NULL;
        }
    }
    free(b.p);
    return NULL;
}

static int jskip_string(jc *c)
{
    jw(c);
    if (c->i >= c->n || c->s[c->i] != '"') return -1;
    c->i++;
    while (c->i < c->n) {
        char ch = c->s[c->i++];
        if (ch == '"') return 0;
        if (ch == '\\') {
            if (c->i >= c->n) return -1;
            c->i++;
        }
    }
    return -1;
}

static int jskip_val(jc *c, int depth);

static int jskip_container(jc *c, char open, char close, int depth)
{
    c->i++;
    jw(c);
    if (c->i < c->n && c->s[c->i] == close) { c->i++; return 0; }
    for (;;) {
        if (open == '{') {
            if (jskip_string(c) != 0) return -1;
            jw(c);
            if (c->i >= c->n || c->s[c->i] != ':') return -1;
            c->i++;
        }
        if (jskip_val(c, depth + 1) != 0) return -1;
        jw(c);
        if (c->i >= c->n) return -1;
        if (c->s[c->i] == ',') { c->i++; continue; }
        if (c->s[c->i] == close) { c->i++; return 0; }
        return -1;
    }
}

static int jskip_val(jc *c, int depth)
{
    if (depth > 32) return -1;
    jw(c);
    if (c->i >= c->n) return -1;
    char ch = c->s[c->i];
    if (ch == '"') return jskip_string(c);
    if (ch == '{') return jskip_container(c, '{', '}', depth);
    if (ch == '[') return jskip_container(c, '[', ']', depth);
    if (ch == 't' && c->n - c->i >= 4 && memcmp(c->s + c->i, "true", 4) == 0) {
        c->i += 4; return 0;
    }
    if (ch == 'f' && c->n - c->i >= 5 && memcmp(c->s + c->i, "false", 5) == 0) {
        c->i += 5; return 0;
    }
    if (ch == 'n' && c->n - c->i >= 4 && memcmp(c->s + c->i, "null", 4) == 0) {
        c->i += 4; return 0;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        size_t s = c->i++;
        while (c->i < c->n) {
            char q = c->s[c->i];
            if ((q >= '0' && q <= '9') || q == '.' || q == 'e' || q == 'E' ||
                q == '+' || q == '-') c->i++;
            else break;
        }
        return c->i > s ? 0 : -1;
    }
    return -1;
}

/* Find a top-level key and return its raw value span. */
static int jfind(const char *json, size_t len, const char *key,
                 const char **val, size_t *vlen)
{
    jc c = { json, len, 0 };
    jw(&c);
    if (c.i >= c.n || c.s[c.i] != '{') return -1;
    c.i++;
    jw(&c);
    if (c.i < c.n && c.s[c.i] == '}') return -1;
    for (;;) {
        jw(&c);
        char *k = jstring(&c);
        if (!k) return -1;
        jw(&c);
        if (c.i >= c.n || c.s[c.i] != ':') { free(k); return -1; }
        c.i++;
        jw(&c);
        size_t s = c.i;
        if (jskip_val(&c, 0) != 0) { free(k); return -1; }
        size_t e = c.i;
        if (strcmp(k, key) == 0) {
            free(k);
            if (val) *val = json + s;
            if (vlen) *vlen = e - s;
            return 0;
        }
        free(k);
        jw(&c);
        if (c.i >= c.n) return -1;
        if (c.s[c.i] == ',') { c.i++; continue; }
        if (c.s[c.i] == '}') return -1;
        return -1;
    }
}

static int jval_str(const char *v, size_t n, char **out)
{
    jc c = { v, n, 0 };
    char *s = jstring(&c);
    if (!s) return -1;
    jw(&c);
    if (c.i != c.n) { free(s); return -1; }
    *out = s;
    return 0;
}

static void trim_span(const char **v, size_t *n)
{
    while (*n && ((*v)[0] == ' ' || (*v)[0] == '\t' || (*v)[0] == '\n' || (*v)[0] == '\r')) {
        (*v)++; (*n)--;
    }
    while (*n && ((*v)[*n - 1] == ' ' || (*v)[*n - 1] == '\t' ||
                  (*v)[*n - 1] == '\n' || (*v)[*n - 1] == '\r')) (*n)--;
}

static int jval_num(const char *v, size_t n, double *out)
{
    trim_span(&v, &n);
    if (n == 0 || n >= 126) return -1;
    char buf[128];
    memcpy(buf, v, n);
    buf[n] = 0;
    char *end = NULL;
    errno = 0;
    double d = strtod(buf, &end);
    if (errno || !end || *end != 0 || !isfinite(d)) return -1;
    *out = d;
    return 0;
}

static int jval_int(const char *v, size_t n, long long *out)
{
    trim_span(&v, &n);
    if (n == 0 || n >= 126) return -1;
    char buf[128];
    memcpy(buf, v, n);
    buf[n] = 0;
    char *end = NULL;
    errno = 0;
    long long x = strtoll(buf, &end, 10);
    if (errno || !end || *end != 0) return -1;
    *out = x;
    return 0;
}

static int jval_bool(const char *v, size_t n, int *out)
{
    trim_span(&v, &n);
    if (n == 4 && memcmp(v, "true", 4) == 0) { *out = 1; return 0; }
    if (n == 5 && memcmp(v, "false", 5) == 0) { *out = 0; return 0; }
    return -1;
}

/* Content may be a string or an array of text parts. */
static int jval_content(const char *v, size_t n, char **out)
{
    jc c = { v, n, 0 };
    jw(&c);
    if (c.i < c.n && c.s[c.i] == '"') {
        char *s = jstring(&c);
        if (!s) return -1;
        jw(&c);
        if (c.i != c.n) { free(s); return -1; }
        *out = s;
        return 0;
    }
    if (c.i >= c.n || c.s[c.i] != '[') return -1;
    c.i++;
    sbuf b = { 0 };
    jw(&c);
    if (c.i < c.n && c.s[c.i] == ']') {
        c.i++;
        *out = strdup("");
        return *out ? 0 : -1;
    }
    for (;;) {
        jw(&c);
        size_t s = c.i;
        if (jskip_val(&c, 0) != 0) { free(b.p); return -1; }
        size_t e = c.i;
        const char *item = v + s;
        size_t in = e - s;
        if (in > 0 && item[0] == '"') {
            char *t = NULL;
            if (jval_str(item, in, &t) != 0) { free(b.p); return -1; }
            sb_puts(&b, t);
            free(t);
        } else if (in > 0 && item[0] == '{') {
            const char *tv = NULL;
            size_t tn = 0;
            if (jfind(item, in, "text", &tv, &tn) == 0) {
                char *t = NULL;
                if (jval_str(tv, tn, &t) == 0) { sb_puts(&b, t); free(t); }
            }
        }
        jw(&c);
        if (c.i >= c.n) { free(b.p); return -1; }
        if (c.s[c.i] == ',') { c.i++; continue; }
        if (c.s[c.i] == ']') { c.i++; break; }
        free(b.p);
        return -1;
    }
    jw(&c);
    if (c.i != c.n || b.bad) { free(b.p); return -1; }
    *out = b.p ? b.p : strdup("");
    return *out ? 0 : -1;
}

/* --- request fields ------------------------------------------------------- */

typedef struct {
    char *prompt;
    char *model;
    int max_tokens;
    double temp, top_p;
    long long top_k;
    long long seed;
    double repeat_penalty;
    int greedy;
    int stream;
} req_t;

static int get_str_field(const char *json, size_t jlen, const char *key, char **out)
{
    const char *v;
    size_t n;
    if (jfind(json, jlen, key, &v, &n) != 0) return 1;   /* absent */
    if (jval_str(v, n, out) != 0) return -1;
    return 0;
}

static int get_num_field(const char *json, size_t jlen, const char *key, double *out)
{
    const char *v;
    size_t n;
    if (jfind(json, jlen, key, &v, &n) != 0) return 1;
    if (jval_num(v, n, out) != 0) return -1;
    return 0;
}

static int get_int_field(const char *json, size_t jlen, const char *key, long long *out)
{
    const char *v;
    size_t n;
    if (jfind(json, jlen, key, &v, &n) != 0) return 1;
    if (jval_int(v, n, out) != 0) return -1;
    return 0;
}

static int get_bool_field(const char *json, size_t jlen, const char *key, int *out)
{
    const char *v;
    size_t n;
    if (jfind(json, jlen, key, &v, &n) != 0) return 1;
    if (jval_bool(v, n, out) == 0) return 0;
    /* tolerate 0/1 as some clients send numbers */
    long long x;
    if (jval_int(v, n, &x) == 0 && (x == 0 || x == 1)) { *out = (int)x; return 0; }
    return -1;
}

static int parse_common(const char *json, size_t jlen, req_t *r,
                        char *err, size_t errcap)
{
    memset(r, 0, sizeof *r);
    r->max_tokens = 256;
    r->temp = 0.7;
    r->top_p = 0.95;

    int rc;
    double d;
    long long x;
    int b;

    if ((rc = get_str_field(json, jlen, "model", &r->model)) < 0) {
        snprintf(err, errcap, "model must be a string"); return -1;
    }
    if ((rc = get_num_field(json, jlen, "temperature", &d)) < 0 || (rc == 0 && (d < 0 || d > 5))) {
        snprintf(err, errcap, "temperature must be 0 to 5"); return -1;
    }
    if (rc == 0) r->temp = d;
    if ((rc = get_num_field(json, jlen, "top_p", &d)) < 0 || (rc == 0 && (d <= 0 || d > 1))) {
        snprintf(err, errcap, "top_p must be over 0 and at most 1"); return -1;
    }
    if (rc == 0) r->top_p = d;
    if ((rc = get_int_field(json, jlen, "top_k", &x)) < 0 || (rc == 0 && (x < 0 || x > 1000000))) {
        snprintf(err, errcap, "top_k must be a non-negative integer"); return -1;
    }
    if (rc == 0) r->top_k = x;
    if ((rc = get_int_field(json, jlen, "seed", &x)) < 0 || (rc == 0 && x < 0)) {
        snprintf(err, errcap, "seed must be a non-negative integer"); return -1;
    }
    if (rc == 0) r->seed = x;
    if ((rc = get_num_field(json, jlen, "repeat_penalty", &d)) < 0 ||
        (rc == 0 && (d <= 0 || d > 100))) {
        snprintf(err, errcap, "repeat_penalty must be over 0"); return -1;
    }
    if (rc == 0) r->repeat_penalty = d;
    if ((rc = get_bool_field(json, jlen, "greedy", &b)) < 0) {
        snprintf(err, errcap, "greedy must be true or false"); return -1;
    }
    if (rc == 0) r->greedy = b;
    if ((rc = get_bool_field(json, jlen, "stream", &b)) < 0) {
        snprintf(err, errcap, "stream must be true or false"); return -1;
    }
    if (rc == 0) r->stream = b;

    x = LLONG_MIN;
    if ((rc = get_int_field(json, jlen, "max_tokens", &x)) < 0 ||
        (rc == 0 && (x < 0 || x > 8192))) {
        snprintf(err, errcap, "max_tokens must be 0 to 8192"); return -1;
    }
    if (rc != 0) {
        if ((rc = get_int_field(json, jlen, "n_predict", &x)) < 0 ||
            (rc == 0 && x < -1)) {
            snprintf(err, errcap, "n_predict must be -1 or more"); return -1;
        }
        if (rc != 0) {
            if ((rc = get_int_field(json, jlen, "max_completion_tokens", &x)) < 0 ||
                (rc == 0 && x < 0)) {
                snprintf(err, errcap, "max_completion_tokens must be a non-negative integer");
                return -1;
            }
        }
    }
    if (rc == 0 && x >= 0) r->max_tokens = x > 8192 ? 8192 : (int)x;
    if (r->temp == 0.0) r->greedy = 1;
    return 0;
}

/* Build the chat prompt in the model's own template. System messages are
 * passed separately, as session_render expects. */
static int build_chat_prompt(mh_session *s, const char *json, size_t jlen,
                             char **prompt_out, char *err, size_t errcap)
{
    const char *mv;
    size_t mn;
    if (jfind(json, jlen, "messages", &mv, &mn) != 0) {
        snprintf(err, errcap, "messages is required");
        return -1;
    }
    jc c = { mv, mn, 0 };
    jw(&c);
    if (c.i >= c.n || c.s[c.i] != '[') {
        snprintf(err, errcap, "messages must be an array");
        return -1;
    }
    c.i++;
    jw(&c);
    if (c.i < c.n && c.s[c.i] == ']') {
        snprintf(err, errcap, "messages must not be empty");
        return -1;
    }

    mh_msg msgs[S_MAX_MESSAGES];
    char *owned[S_MAX_MESSAGES * 2];
    int n = 0, no = 0;
    sbuf sys = { 0 };
    size_t total = 0;
    char *bad = NULL;

    for (;;) {
        jw(&c);
        size_t os = c.i;
        if (jskip_val(&c, 0) != 0) { snprintf(err, errcap, "bad message object"); goto fail; }
        size_t oe = c.i;
        const char *obj = mv + os;
        size_t on = oe - os;
        jw(&c);
        if (on == 0 || obj[0] != '{') { snprintf(err, errcap, "each message must be an object"); goto fail; }

        const char *rv = NULL, *cv = NULL;
        size_t rn = 0, cn = 0;
        char *role = NULL, *content = NULL;
        if (jfind(obj, on, "role", &rv, &rn) == 0) {
            if (jval_str(rv, rn, &role) != 0) { snprintf(err, errcap, "bad message role"); goto fail; }
        } else {
            role = strdup("user");
        }
        if (!role) { snprintf(err, errcap, "out of memory"); goto fail; }
        if (jfind(obj, on, "content", &cv, &cn) == 0) {
            if (jval_content(cv, cn, &content) != 0) {
                free(role);
                snprintf(err, errcap, "bad message content");
                goto fail;
            }
        } else {
            content = strdup("");
        }
        if (!content) { free(role); snprintf(err, errcap, "out of memory"); goto fail; }
        total += strlen(content) + (size_t)n * 32 + 128;

        if (strcmp(role, "system") == 0) {
            if (sys.len) sb_puts(&sys, "\n\n");
            sb_puts(&sys, content);
            free(role);
            free(content);
        } else {
            if (n >= S_MAX_MESSAGES) {
                free(role); free(content);
                snprintf(err, errcap, "too many messages");
                goto fail;
            }
            owned[no++] = role;
            owned[no++] = content;
            msgs[n].role = role;
            msgs[n].content = content;
            n++;
        }
        jw(&c);
        if (c.i >= c.n) { snprintf(err, errcap, "bad messages array"); goto fail; }
        if (c.s[c.i] == ',') { c.i++; continue; }
        if (c.s[c.i] == ']') { c.i++; break; }
        snprintf(err, errcap, "bad messages array");
        goto fail;
    }
    jw(&c);
    if (c.i != c.n || n == 0 || n > S_MAX_MESSAGES) {
        snprintf(err, errcap, n == 0 ? "messages has no user or assistant message" : "bad messages array");
        goto fail;
    }
    if (sys.bad) { snprintf(err, errcap, "out of memory"); goto fail; }
    {
        size_t cap = total + 4096 + sys.len + (size_t)n * 64;
        if (cap > S_MAX_BODY * 2) cap = S_MAX_BODY * 2;
        char *prompt = calloc(1, cap);
        if (!prompt) { snprintf(err, errcap, "out of memory"); goto fail; }
        session_render(s, sys.len ? sys.p : NULL, msgs, n, prompt, cap);
        if (prompt[0] == 0) {
            free(prompt);
            snprintf(err, errcap, "the chat prompt is empty");
            goto fail;
        }
        *prompt_out = prompt;
    }
    for (int i = 0; i < no; i++) free(owned[i]);
    free(sys.p);
    return 0;

fail:
    (void)bad;
    for (int i = 0; i < no; i++) free(owned[i]);
    free(sys.p);
    return -1;
}

/* --- sockets -------------------------------------------------------------- */

static int send_all(int fd, const char *p, size_t n)
{
    while (n) {
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (k == 0) return -1;
        p += (size_t)k;
        n -= (size_t)k;
    }
    return 0;
}

static const char *status_text(int code)
{
    switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Error";
    }
}

static int send_http(int fd, int status, const char *ctype,
                     const char *body, size_t len)
{
    char hdr[256];
    int n = snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n"
                     "Cache-Control: no-cache\r\n\r\n",
                     status, status_text(status), ctype, len);
    if (n < 0 || (size_t)n >= sizeof hdr) return -1;
    if (send_all(fd, hdr, (size_t)n) != 0) return -1;
    return send_all(fd, body, len);
}

static void send_error(int fd, int status, const char *msg)
{
    sbuf b = { 0 };
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, msg);
    sb_puts(&b, ",\"type\":\"invalid_request_error\"}}");
    if (!b.bad) send_http(fd, status, "application/json", b.p, b.len);
    free(b.p);
}

static int send_sse_start(int fd)
{
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n\r\n";
    return send_all(fd, hdr, sizeof hdr - 1);
}

static int sse_payload(int fd, const char *data, size_t len)
{
    sbuf b = { 0 };
    sb_puts(&b, "data: ");
    sb_add(&b, data, len);
    sb_puts(&b, "\n\n");
    int rc = b.bad ? -1 : send_all(fd, b.p, b.len);
    free(b.p);
    return rc;
}

/* Find the end of a header block: returns offset after the blank line, or 0. */
static size_t find_header_end(const char *buf, size_t len)
{
    for (size_t i = 0; i + 3 < len; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' &&
            buf[i + 2] == '\r' && buf[i + 3] == '\n') return i + 4;
    }
    for (size_t i = 0; i + 1 < len; i++) {
        if (buf[i] == '\n' && buf[i + 1] == '\n') return i + 2;
    }
    return 0;
}

/* Read one HTTP request. Returns 0, or -1 with *status set (0 means just close). */
static int read_request(int fd, char **body_out, char method[16],
                        char path[1024], int *status)
{
    *status = 400;
    sbuf raw = { 0 };
    size_t hdr_end = 0;
    size_t head_len = 0;
    char tmp[4096];

    while (!hdr_end) {
        ssize_t k = recv(fd, tmp, sizeof tmp, 0);
        if (k < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) { *status = 408; free(raw.p); return -1; }
            *status = 0;
            free(raw.p);
            return -1;
        }
        if (k == 0) { *status = 0; free(raw.p); return -1; }
        sb_add(&raw, tmp, (size_t)k);
        if (raw.bad) { *status = 500; free(raw.p); return -1; }
        hdr_end = find_header_end(raw.p, raw.len);
        if (!hdr_end && raw.len > S_MAX_HEADER) {
            *status = 413;
            free(raw.p);
            return -1;
        }
    }
    /* the header block ends before the blank line */
    if (hdr_end >= 4 && raw.p[hdr_end - 4] == '\r') head_len = hdr_end - 4;
    else head_len = hdr_end >= 2 ? hdr_end - 2 : 0;

    char *head = strndup(raw.p, head_len);
    if (!head) { *status = 500; free(raw.p); return -1; }

    char *line = head;
    char *nl = strchr(line, '\n');
    if (nl) { *nl = 0; if (nl > line && nl[-1] == '\r') nl[-1] = 0; }
    char proto[16] = { 0 };
    if (sscanf(line, "%15s %1023s %15s", method, path, proto) != 3) {
        free(head); free(raw.p); *status = 400; return -1;
    }
    if (strncmp(proto, "HTTP/", 5) != 0) {
        free(head); free(raw.p); *status = 400; return -1;
    }
    /* drop a query string */
    char *q = strchr(path, '?');
    if (q) *q = 0;

    size_t content_len = 0;
    int have_len = 0, expect_100 = 0, chunked = 0;
    char *h = nl ? nl + 1 : NULL;
    while (h && *h) {
        char *e = strchr(h, '\n');
        if (e) { *e = 0; if (e > h && e[-1] == '\r') e[-1] = 0; }
        if (strncasecmp(h, "Content-Length:", 15) == 0) {
            const char *v = h + 15;
            while (*v == ' ' || *v == '\t') v++;
            char *end = NULL;
            errno = 0;
            unsigned long long cl = strtoull(v, &end, 10);
            if (errno || end == v || (*end && *end != ' ' && *end != '\t')) {
                free(head); free(raw.p); *status = 400; return -1;
            }
            if (cl > S_MAX_BODY) {
                free(head); free(raw.p); *status = 413; return -1;
            }
            content_len = (size_t)cl;
            have_len = 1;
        } else if (strncasecmp(h, "Transfer-Encoding:", 18) == 0) {
            if (strcasestr(h + 18, "chunked")) chunked = 1;
        } else if (strncasecmp(h, "Expect:", 7) == 0) {
            if (strcasestr(h + 7, "100-continue")) expect_100 = 1;
        }
        if (!e) break;
        h = e + 1;
    }
    free(head);
    if (chunked) {
        free(raw.p);
        *status = 400;
        return -1;
    }
    if (strcmp(method, "POST") == 0 && !have_len) {
        free(raw.p);
        *status = 411;
        return -1;
    }

    if (expect_100 && content_len > 0) {
        if (send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25) != 0) {
            free(raw.p);
            *status = 0;
            return -1;
        }
    }

    size_t need = hdr_end + content_len;
    if (need > S_MAX_HEADER + S_MAX_BODY) {
        free(raw.p);
        *status = 413;
        return -1;
    }
    while (raw.len < need) {
        ssize_t k = recv(fd, tmp, sizeof tmp, 0);
        if (k < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) { *status = 408; free(raw.p); return -1; }
            *status = 0;
            free(raw.p);
            return -1;
        }
        if (k == 0) { *status = 400; free(raw.p); return -1; }
        sb_add(&raw, tmp, (size_t)k);
        if (raw.bad) { *status = 500; free(raw.p); return -1; }
    }
    char *body = malloc(content_len + 1);
    if (!body) { *status = 500; free(raw.p); return -1; }
    memcpy(body, raw.p + hdr_end, content_len);
    body[content_len] = 0;
    free(raw.p);
    *body_out = body;
    *status = 0;
    return 0;
}

/* --- generation and responses -------------------------------------------- */

typedef struct {
    int fd;
    int stream;
    int chat;
    int gone;
    mh_session *s;
    const char *model;
    const char *id;
    long long created;
} gctx;

static int client_alive(int fd)
{
    char c;
    ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return 0;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 0;
    return 1;
}

static void emit_token(gctx *g, const char *tok)
{
    if (g->gone) return;
    if (!client_alive(g->fd)) {
        g->gone = 1;
        session_cancel(g->s);
        return;
    }
    if (!g->stream) return;

    sbuf b = { 0 };
    if (!g->chat) {
        sb_puts(&b, "{\"content\":");
        sb_json_str(&b, tok);
        sb_puts(&b, ",\"stop\":false,\"model\":");
        sb_json_str(&b, g->model);
        sb_putc(&b, '}');
    } else {
        sb_puts(&b, "{\"id\":");
        sb_json_str(&b, g->id);
        sb_puts(&b, ",\"object\":\"chat.completion.chunk\",\"created\":");
        sb_printf(&b, "%lld", g->created);
        sb_puts(&b, ",\"model\":");
        sb_json_str(&b, g->model);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        sb_json_str(&b, tok);
        sb_puts(&b, "},\"finish_reason\":null}]}");
    }
    if (b.bad || sse_payload(g->fd, b.p, b.len) != 0) {
        g->gone = 1;
        session_cancel(g->s);
    }
    free(b.p);
}

static void token_cb(void *ud, const char *text)
{
    emit_token((gctx *)ud, text ? text : "");
}

static void emit_reasoning(gctx *g, const char *tok)
{
    if (g->gone) return;
    if (!client_alive(g->fd)) {
        g->gone = 1;
        session_cancel(g->s);
        return;
    }
    if (!g->stream) return;
    sbuf b = { 0 };
    if (!g->chat) {
        sb_puts(&b, "{\"content\":\"\",\"reasoning_content\":");
        sb_json_str(&b, tok);
        sb_puts(&b, ",\"stop\":false,\"model\":");
        sb_json_str(&b, g->model);
        sb_putc(&b, '}');
    } else {
        sb_puts(&b, "{\"id\":");
        sb_json_str(&b, g->id);
        sb_puts(&b, ",\"object\":\"chat.completion.chunk\",\"created\":");
        sb_printf(&b, "%lld", g->created);
        sb_puts(&b, ",\"model\":");
        sb_json_str(&b, g->model);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        sb_json_str(&b, tok);
        sb_puts(&b, "},\"finish_reason\":null}]}");
    }
    if (b.bad || sse_payload(g->fd, b.p, b.len) != 0) {
        g->gone = 1;
        session_cancel(g->s);
    }
    free(b.p);
}

static void reason_cb(void *ud, const char *text)
{
    emit_reasoning((gctx *)ud, text ? text : "");
}

/* finish_reason: "stop" or "length" etc */
static void finish_stream(gctx *g, const mh_stats *st, const char *finish)
{
    if (g->gone) return;
    sbuf b = { 0 };
    if (!g->chat) {
        sb_puts(&b, "{\"content\":\"\",\"stop\":true,\"model\":");
        sb_json_str(&b, g->model);
        sb_printf(&b, ",\"tokens_evaluated\":%d,\"tokens_predicted\":%d,"
                      "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,"
                      "\"predicted_n\":%d,\"predicted_ms\":%.3f}}",
                  st->n_prompt, st->n_tokens, st->n_prompt, st->prefill_s * 1000.0,
                  st->n_tokens, st->decode_s * 1000.0);
        if (b.bad || sse_payload(g->fd, b.p, b.len) != 0) g->gone = 1;
    } else {
        sb_puts(&b, "{\"id\":");
        sb_json_str(&b, g->id);
        sb_puts(&b, ",\"object\":\"chat.completion.chunk\",\"created\":");
        sb_printf(&b, "%lld", g->created);
        sb_puts(&b, ",\"model\":");
        sb_json_str(&b, g->model);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
        sb_json_str(&b, finish);
        sb_puts(&b, "}]}");
        if (b.bad || sse_payload(g->fd, b.p, b.len) != 0) g->gone = 1;
        if (!g->gone) sse_payload(g->fd, "[DONE]", 6);
    }
    free(b.p);
}

static void send_nonstream(gctx *g, const char *reply, const mh_stats *st,
                           const char *reasoning)
{
    sbuf b = { 0 };
    if (!g->chat) {
        sb_puts(&b, "{\"model\":");
        sb_json_str(&b, g->model);
        sb_puts(&b, ",\"content\":");
        sb_json_str(&b, reply);
        if (reasoning && *reasoning) {
            sb_puts(&b, ",\"reasoning_content\":");
            sb_json_str(&b, reasoning);
        }
        sb_puts(&b, ",\"stop\":true,\"tokens_evaluated\":");
        sb_printf(&b, "%d", st->n_prompt);
        sb_puts(&b, ",\"tokens_predicted\":");
        sb_printf(&b, "%d", st->n_tokens);
        sb_puts(&b, ",\"timings\":{\"prompt_n\":");
        sb_printf(&b, "%d,\"prompt_ms\":%.3f,\"predicted_n\":%d,\"predicted_ms\":%.3f}}",
                  st->n_prompt, st->prefill_s * 1000.0, st->n_tokens,
                  st->decode_s * 1000.0);
    } else {
        int total = st->n_prompt + st->n_tokens;
        sb_puts(&b, "{\"id\":");
        sb_json_str(&b, g->id);
        sb_puts(&b, ",\"object\":\"chat.completion\",\"created\":");
        sb_printf(&b, "%lld", g->created);
        sb_puts(&b, ",\"model\":");
        sb_json_str(&b, g->model);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        sb_json_str(&b, reply);
        if (reasoning && *reasoning) {
            sb_puts(&b, ",\"reasoning_content\":");
            sb_json_str(&b, reasoning);
        }
        sb_puts(&b, "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
        sb_printf(&b, "%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                  st->n_prompt, st->n_tokens, total);
    }
    if (b.bad) {
        send_error(g->fd, 500, "out of memory");
    } else if (send_http(g->fd, 200, "application/json", b.p, b.len) != 0) {
        g->gone = 1;
    }
    free(b.p);
}

static unsigned long g_req_seq;

static void make_id(char *buf, size_t cap, int chat)
{
    snprintf(buf, cap, "%s-%ld-%lu", chat ? "chatcmpl" : "cmpl",
             (long)getpid(), ++g_req_seq);
}

static int run_generation(mh_session *s, int fd, const req_t *r,
                          const char *prompt, const char *default_model,
                          int chat)
{
    char id[96];
    make_id(id, sizeof id, chat);
    const char *model = r->model && *r->model ? r->model : default_model;
    gctx g;
    memset(&g, 0, sizeof g);
    g.fd = fd;
    g.stream = r->stream;
    g.chat = chat;
    g.s = s;
    g.model = model;
    g.id = id;
    g.created = (long long)time(NULL);

    if (r->stream) {
        if (send_sse_start(fd) != 0) return -1;
    }

    size_t cap = (size_t)r->max_tokens * 8u + 4096u;
    if (cap < 4096) cap = 4096;
    char *reply = calloc(1, cap);
    if (!reply) {
        if (r->stream) {
            sbuf e = { 0 };
            sb_puts(&e, "{\"error\":{\"message\":\"out of memory\"}}");
            if (!e.bad) sse_payload(fd, e.p, e.len);
            free(e.p);
        } else {
            send_error(fd, 500, "out of memory");
        }
        return -1;
    }
    if (r->top_k > 0 || r->seed > 0 || r->repeat_penalty > 0.0)
        session_set_turn_sampling(s, (int)r->top_k,
                                  (float)(r->repeat_penalty > 0.0 ? r->repeat_penalty : 0.0f),
                                  (unsigned)r->seed);
    mh_gen_cb cb = { token_cb, NULL, &g, reason_cb };
    mh_stats st;
    memset(&st, 0, sizeof st);
    char err[512] = { 0 };
    int rc = session_ask(s, prompt, r->max_tokens,
                         r->greedy ? 0.0f : (float)r->temp,
                         (float)r->top_p, r->greedy, &cb, &st, reply, cap,
                         err, sizeof err);
    if (g.gone || rc == -3) {
        free(reply);
        return 0;
    }
    if (rc != 0) {
        const char *msg = err[0] ? err : "generation failed";
        if (r->stream) {
            sbuf e = { 0 };
            sb_puts(&e, "{\"error\":{\"message\":");
            sb_json_str(&e, msg);
            sb_puts(&e, ",\"type\":\"server_error\"}}");
            if (!e.bad) sse_payload(fd, e.p, e.len);
            free(e.p);
            if (chat) sse_payload(fd, "[DONE]", 6);
        } else {
            send_error(fd, rc == -2 ? 400 : 500, msg);
        }
        free(reply);
        return -1;
    }
    const char *reasoning = session_last_reasoning(s);
    if (r->stream) finish_stream(&g, &st, "stop");
    else send_nonstream(&g, reply, &st, reasoning);
    free(reply);
    return 0;
}

/* --- endpoint handlers ---------------------------------------------------- */

static void handle_health(int fd)
{
    static const char body[] = "{\"status\":\"ok\"}";
    send_http(fd, 200, "application/json", body, sizeof body - 1);
}

static void handle_models(mh_session *s, int fd, const char *model_name)
{
    sbuf b = { 0 };
    sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sb_json_str(&b, model_name);
    sb_puts(&b, ",\"object\":\"model\",\"created\":");
    sb_printf(&b, "%lld", (long long)time(NULL));
    sb_puts(&b, ",\"owned_by\":\"proteus\",\"context_length\":");
    sb_printf(&b, "%d", session_ctx(s));
    sb_puts(&b, "}]}");
    if (b.bad) send_error(fd, 500, "out of memory");
    else send_http(fd, 200, "application/json", b.p, b.len);
    free(b.p);
}

static void handle_completion(mh_session *s, int fd, const char *body,
                              const char *model_name)
{
    size_t jlen = strlen(body);
    req_t r;
    char err[256] = { 0 };
    if (parse_common(body, jlen, &r, err, sizeof err) != 0) {
        send_error(fd, 400, err);
        return;
    }
    const char *pv;
    size_t pn;
    char *prompt = NULL;
    if (jfind(body, jlen, "prompt", &pv, &pn) != 0) {
        free(r.model);
        send_error(fd, 400, "prompt is required");
        return;
    }
    if (jval_str(pv, pn, &prompt) != 0) {
        free(r.model);
        send_error(fd, 400, "prompt must be a string");
        return;
    }
    /* top_k, seed and repeat_penalty are accepted for API compatibility. The
     * session pins them at open; per-turn setters are outside this file. */
    (void)r.top_k; (void)r.seed; (void)r.repeat_penalty;
    run_generation(s, fd, &r, prompt, model_name, 0);
    free(prompt);
    free(r.model);
}

static void handle_chat(mh_session *s, int fd, const char *body,
                        const char *model_name)
{
    size_t jlen = strlen(body);
    req_t r;
    char err[256] = { 0 };
    if (parse_common(body, jlen, &r, err, sizeof err) != 0) {
        send_error(fd, 400, err);
        return;
    }
    char *prompt = NULL;
    if (build_chat_prompt(s, body, jlen, &prompt, err, sizeof err) != 0) {
        free(r.model);
        send_error(fd, 400, err);
        return;
    }
    (void)r.top_k; (void)r.seed; (void)r.repeat_penalty;
    run_generation(s, fd, &r, prompt, model_name, 1);
    free(prompt);
    free(r.model);
}

static void handle_client(mh_session *s, int fd, const char *model_name)
{
    char method[16] = { 0 }, path[1024] = { 0 };
    char *body = NULL;
    int status = 0;
    if (read_request(fd, &body, method, path, &status) != 0) {
        if (status) send_error(fd, status, status_text(status));
        return;
    }
    if (strcmp(method, "GET") == 0) {
        if (strcmp(path, "/health") == 0) handle_health(fd);
        else if (strcmp(path, "/v1/models") == 0) handle_models(s, fd, model_name);
        else if (strcmp(path, "/completion") == 0 ||
                 strcmp(path, "/v1/chat/completions") == 0) {
            send_error(fd, 405, "use POST for this endpoint");
        } else send_error(fd, 404, "no such endpoint");
    } else if (strcmp(method, "POST") == 0) {
        if (strcmp(path, "/completion") == 0) handle_completion(s, fd, body, model_name);
        else if (strcmp(path, "/v1/chat/completions") == 0) handle_chat(s, fd, body, model_name);
        else if (strcmp(path, "/health") == 0 || strcmp(path, "/v1/models") == 0) {
            send_error(fd, 405, "use GET for this endpoint");
        } else send_error(fd, 404, "no such endpoint");
    } else {
        send_error(fd, 405, "method not allowed");
    }
    free(body);
}

/* --- server loop ---------------------------------------------------------- */

int server_run(const char *model_path, int port, const mh_session_opts *opts,
               char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!model_path || !*model_path) {
        snprintf(err, errcap, "server needs a model path");
        return -1;
    }
    if (port <= 0) port = 8080;
    if (port > 65535) {
        snprintf(err, errcap, "port must be 1 to 65535");
        return -1;
    }
    mh_session_opts local;
    if (opts) local = *opts;
    else memset(&local, 0, sizeof local);

    mh_session *s = session_open_opts(model_path, &local, err, errcap);
    if (!s) return -1;

    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        snprintf(err, errcap, "cannot make a server socket: %s", strerror(errno));
        session_close(s);
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
        snprintf(err, errcap, "cannot set the loopback address");
        close(fd);
        session_close(s);
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        snprintf(err, errcap, "cannot bind 127.0.0.1:%d: %s", port, strerror(errno));
        close(fd);
        session_close(s);
        return -1;
    }
    if (listen(fd, 8) != 0) {
        snprintf(err, errcap, "cannot listen on 127.0.0.1:%d: %s", port, strerror(errno));
        close(fd);
        session_close(s);
        return -1;
    }

    const char *mp = session_model(s);
    const char *base = strrchr(mp ? mp : "", '/');
    base = base ? base + 1 : (mp ? mp : "");
    char model_name[256];
    snprintf(model_name, sizeof model_name, "%s", base[0] ? base : mp);

    MH_LOG("http server on http://127.0.0.1:%d (model %s)", port, model_name);
    for (;;) {
        struct sockaddr_in peer;
        socklen_t plen = sizeof peer;
        int cfd = accept(fd, (struct sockaddr *)&peer, &plen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            snprintf(err, errcap, "accept failed: %s", strerror(errno));
            close(fd);
            session_close(s);
            return -1;
        }
        struct timeval rt = { S_RECV_TIMEOUT, 0 };
        struct timeval wt = { S_SEND_TIMEOUT, 0 };
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt);
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &wt, sizeof wt);
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        handle_client(s, cfd, model_name);
        close(cfd);
    }
}
