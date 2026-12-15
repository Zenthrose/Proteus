/* chat_template.c - a small, safe renderer for GGUF chat_template strings.
 *
 * This is not a general Jinja2 engine. It covers what chat templates use for a
 * normal text conversation: {{ expr }}, {% if/elif/else %}, {% for %},
 * {% set %}, whitespace trim markers, message fields, loop fields, common
 * filters and tests. Unsupported syntax fails with an error so the caller can
 * fall back to its built-in template.
 */
#include "model/chat_template.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- small arena ---------------------------------------------------------- */

typedef struct ct_chunk {
    struct ct_chunk *next;
    size_t used, cap;
    unsigned char data[];
} ct_chunk;

typedef struct {
    ct_chunk *head;
    int oom;
} ct_arena;

static void *ct_alloc(ct_arena *a, size_t n)
{
    n = (n + 7u) & ~(size_t)7u;
    if (n == 0) n = 8;
    ct_chunk *ch = a->head;
    if (!ch || ch->used + n > ch->cap) {
        size_t cap = 65536;
        if (n + sizeof(ct_chunk) > cap) cap = n + sizeof(ct_chunk);
        ch = malloc(sizeof(ct_chunk) + cap);
        if (!ch) { a->oom = 1; return NULL; }
        ch->next = a->head;
        ch->used = 0;
        ch->cap = cap;
        a->head = ch;
    }
    void *p = ch->data + ch->used;
    ch->used += n;
    memset(p, 0, n);
    return p;
}

static void ct_arena_free(ct_arena *a)
{
    ct_chunk *ch = a->head;
    while (ch) {
        ct_chunk *nx = ch->next;
        free(ch);
        ch = nx;
    }
    a->head = NULL;
}

static char *ct_strndup(ct_arena *a, const char *s, size_t n)
{
    char *p = ct_alloc(a, n + 1);
    if (!p) return NULL;
    if (n) memcpy(p, s, n);
    p[n] = 0;
    return p;
}

static char *ct_strdup(ct_arena *a, const char *s)
{
    if (!s) s = "";
    return ct_strndup(a, s, strlen(s));
}

/* --- values --------------------------------------------------------------- */

typedef enum {
    CT_UNDEF, CT_NULL, CT_BOOL, CT_INT, CT_STR, CT_LIST, CT_OBJ
} ct_kind;

typedef struct ct_val ct_val;
struct ct_val {
    ct_kind kind;
    int b;
    long long i;
    char *s;
    size_t slen;
    ct_val **items;
    const char **keys;
    ct_val **vals;
    int n, cap;
};

typedef struct ct_scope {
    struct ct_scope *parent;
    int n;
    const char *name[64];
    ct_val *val[64];
} ct_scope;

#define CT_ERR 512

typedef struct {
    ct_arena arena;
    char *out;
    size_t outcap, outlen;
    int failed;
    char err[CT_ERR];
    ct_scope *scope;
} ct_ctx;

static void ct_fail(ct_ctx *c, const char *fmt, ...)
{
    if (c->failed) return;
    c->failed = 1;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof c->err, fmt, ap);
    va_end(ap);
}

static ct_val *v_new(ct_ctx *c, ct_kind k)
{
    ct_val *v = ct_alloc(&c->arena, sizeof *v);
    if (!v) { ct_fail(c, "out of memory"); return NULL; }
    v->kind = k;
    return v;
}

static ct_val *v_undef(ct_ctx *c) { return v_new(c, CT_UNDEF); }
static ct_val *v_null(ct_ctx *c) { return v_new(c, CT_NULL); }

static ct_val *v_bool(ct_ctx *c, int b)
{
    ct_val *v = v_new(c, CT_BOOL);
    if (v) v->b = b ? 1 : 0;
    return v;
}

static ct_val *v_int(ct_ctx *c, long long i)
{
    ct_val *v = v_new(c, CT_INT);
    if (v) v->i = i;
    return v;
}

static ct_val *v_strn(ct_ctx *c, const char *s, size_t n)
{
    ct_val *v = v_new(c, CT_STR);
    if (!v) return NULL;
    v->s = ct_strndup(&c->arena, s ? s : "", n);
    if (!v->s) { ct_fail(c, "out of memory"); return NULL; }
    v->slen = n;
    return v;
}

static ct_val *v_str(ct_ctx *c, const char *s)
{
    if (!s) s = "";
    return v_strn(c, s, strlen(s));
}

static ct_val *v_list(ct_ctx *c, int cap)
{
    ct_val *v = v_new(c, CT_LIST);
    if (!v) return NULL;
    if (cap < 1) cap = 1;
    v->items = ct_alloc(&c->arena, sizeof(ct_val *) * (size_t)cap);
    if (!v->items) { ct_fail(c, "out of memory"); return NULL; }
    v->cap = cap;
    return v;
}

static ct_val *v_obj(ct_ctx *c, int cap)
{
    ct_val *v = v_new(c, CT_OBJ);
    if (!v) return NULL;
    if (cap < 1) cap = 1;
    v->keys = ct_alloc(&c->arena, sizeof(char *) * (size_t)cap);
    v->vals = ct_alloc(&c->arena, sizeof(ct_val *) * (size_t)cap);
    if (!v->keys || !v->vals) { ct_fail(c, "out of memory"); return NULL; }
    v->cap = cap;
    return v;
}

static void v_list_add(ct_ctx *c, ct_val *l, ct_val *v)
{
    if (!l || l->kind != CT_LIST) return;
    if (l->n >= l->cap) {
        int cap = l->cap ? l->cap * 2 : 4;
        ct_val **ni = ct_alloc(&c->arena, sizeof(ct_val *) * (size_t)cap);
        if (!ni) { ct_fail(c, "out of memory"); return; }
        memcpy(ni, l->items, sizeof(ct_val *) * (size_t)l->n);
        l->items = ni;
        l->cap = cap;
    }
    l->items[l->n++] = v;
}

static ct_val *v_obj_get(const ct_val *o, const char *key)
{
    if (!o || o->kind != CT_OBJ || !key) return NULL;
    size_t kl = strlen(key);
    for (int i = 0; i < o->n; i++)
        if (strlen(o->keys[i]) == kl && memcmp(o->keys[i], key, kl) == 0)
            return o->vals[i];
    return NULL;
}

static void v_obj_set(ct_ctx *c, ct_val *o, const char *key, ct_val *v)
{
    if (!o || o->kind != CT_OBJ || !key) return;
    size_t kl = strlen(key);
    for (int i = 0; i < o->n; i++)
        if (strlen(o->keys[i]) == kl && memcmp(o->keys[i], key, kl) == 0) {
            o->vals[i] = v;
            return;
        }
    if (o->n >= o->cap) {
        int cap = o->cap ? o->cap * 2 : 4;
        const char **nk = ct_alloc(&c->arena, sizeof(char *) * (size_t)cap);
        ct_val **nv = ct_alloc(&c->arena, sizeof(ct_val *) * (size_t)cap);
        if (!nk || !nv) { ct_fail(c, "out of memory"); return; }
        memcpy(nk, o->keys, sizeof(char *) * (size_t)o->n);
        memcpy(nv, o->vals, sizeof(ct_val *) * (size_t)o->n);
        o->keys = nk;
        o->vals = nv;
        o->cap = cap;
    }
    o->keys[o->n] = ct_strdup(&c->arena, key);
    o->vals[o->n] = v;
    o->n++;
}

static int ct_truthy(const ct_val *v)
{
    if (!v) return 0;
    switch (v->kind) {
    case CT_UNDEF: case CT_NULL: return 0;
    case CT_BOOL: return v->b;
    case CT_INT: return v->i != 0;
    case CT_STR: return v->slen > 0;
    case CT_LIST: return v->n > 0;
    case CT_OBJ: return v->n > 0;
    }
    return 0;
}

/* --- dynamic string buffer for output and filters ------------------------- */

typedef struct { char *p; size_t len, cap; } sbuf;

static int sb_add(ct_ctx *c, sbuf *b, const char *s, size_t n)
{
    if (c->failed) return -1;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 128;
        while (cap < b->len + n + 1) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) { ct_fail(c, "out of memory"); return -1; }
        b->p = p;
        b->cap = cap;
    }
    if (n) memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

static int sb_puts(ct_ctx *c, sbuf *b, const char *s)
{
    return sb_add(c, b, s, strlen(s));
}

static void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->len = b->cap = 0; }

static int is_ws_byte(int ch)
{
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
           ch == '\v' || ch == '\f';
}

static int is_ident_start(int ch)
{
    return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch == '_';
}

static int is_ident_ch(int ch)
{
    return is_ident_start(ch) || (ch >= '0' && ch <= '9');
}

/* JSON representation, also used by the tojson filter and to stringify an
 * object printed by accident (chat templates normally print strings only). */
static void val_tojson_buf(ct_ctx *c, sbuf *b, const ct_val *v)
{
    char tmp[64];
    if (c->failed) return;
    ct_val nullv = { .kind = CT_NULL };
    if (!v) v = &nullv;
    switch (v->kind) {
    case CT_UNDEF:
    case CT_NULL:
        sb_puts(c, b, "null");
        break;
    case CT_BOOL:
        sb_puts(c, b, v->b ? "true" : "false");
        break;
    case CT_INT:
        snprintf(tmp, sizeof tmp, "%lld", v->i);
        sb_puts(c, b, tmp);
        break;
    case CT_STR:
        sb_add(c, b, "\"", 1);
        for (size_t i = 0; i < v->slen; i++) {
            unsigned char ch = (unsigned char)v->s[i];
            switch (ch) {
            case '"': sb_puts(c, b, "\\\""); break;
            case '\\': sb_puts(c, b, "\\\\"); break;
            case '\b': sb_puts(c, b, "\\b"); break;
            case '\f': sb_puts(c, b, "\\f"); break;
            case '\n': sb_puts(c, b, "\\n"); break;
            case '\r': sb_puts(c, b, "\\r"); break;
            case '\t': sb_puts(c, b, "\\t"); break;
            case '<': sb_puts(c, b, "\\u003c"); break;
            case '>': sb_puts(c, b, "\\u003e"); break;
            case '&': sb_puts(c, b, "\\u0026"); break;
            case '\'': sb_puts(c, b, "\\u0027"); break;
            default:
                if (ch < 0x20) {
                    snprintf(tmp, sizeof tmp, "\\u%04x", ch);
                    sb_puts(c, b, tmp);
                } else {
                    sb_add(c, b, (const char *)&ch, 1);
                }
                break;
            }
        }
        sb_add(c, b, "\"", 1);
        break;
    case CT_LIST:
        sb_add(c, b, "[", 1);
        for (int i = 0; i < v->n; i++) {
            if (i) sb_add(c, b, ", ", 2);
            val_tojson_buf(c, b, v->items[i]);
        }
        sb_add(c, b, "]", 1);
        break;
    case CT_OBJ:
        sb_add(c, b, "{", 1);
        for (int i = 0; i < v->n; i++) {
            if (i) sb_add(c, b, ", ", 2);
            ct_val k = { .kind = CT_STR, .s = (char *)v->keys[i],
                         .slen = strlen(v->keys[i]) };
            val_tojson_buf(c, b, &k);
            sb_add(c, b, ": ", 2);
            val_tojson_buf(c, b, v->vals[i]);
        }
        sb_add(c, b, "}", 1);
        break;
    }
}

static char *val_tostr(ct_ctx *c, const ct_val *v, size_t *lenp)
{
    if (!v) {
        if (lenp) *lenp = 0;
        return "";
    }
    if (v->kind == CT_STR) {
        if (lenp) *lenp = v->slen;
        return v->s;
    }
    if (v->kind == CT_UNDEF || v->kind == CT_NULL) {
        if (lenp) *lenp = 0;
        return "";
    }
    if (v->kind == CT_BOOL) {
        const char *s = v->b ? "True" : "False";
        if (lenp) *lenp = strlen(s);
        return (char *)s;
    }
    if (v->kind == CT_INT) {
        char tmp[64];
        int n = snprintf(tmp, sizeof tmp, "%lld", v->i);
        char *s = ct_strndup(&c->arena, tmp, (size_t)(n > 0 ? n : 0));
        if (!s) { ct_fail(c, "out of memory"); if (lenp) *lenp = 0; return (char *)""; }
        if (lenp) *lenp = strlen(s);
        return s;
    }
    sbuf b = { 0 };
    val_tojson_buf(c, &b, v);
    if (c->failed) { sb_free(&b); if (lenp) *lenp = 0; return (char *)""; }
    char *s = ct_strndup(&c->arena, b.p ? b.p : "", b.len);
    if (lenp) *lenp = b.len;
    sb_free(&b);
    if (!s) { ct_fail(c, "out of memory"); if (lenp) *lenp = 0; return (char *)""; }
    return s;
}

static int val_eq(const ct_val *a, const ct_val *b)
{
    ct_val ua = { .kind = CT_UNDEF }, ub = { .kind = CT_UNDEF };
    if (!a) a = &ua;
    if (!b) b = &ub;
    if (a->kind == CT_UNDEF || b->kind == CT_UNDEF)
        return a->kind == b->kind;
    if (a->kind == CT_NULL || b->kind == CT_NULL)
        return a->kind == b->kind;
    if (a->kind == CT_BOOL && b->kind == CT_BOOL) return a->b == b->b;
    if (a->kind == CT_INT && b->kind == CT_INT) return a->i == b->i;
    if (a->kind == CT_STR && b->kind == CT_STR)
        return a->slen == b->slen && memcmp(a->s, b->s, a->slen) == 0;
    if (a->kind == CT_LIST && b->kind == CT_LIST && a->n == b->n) {
        for (int i = 0; i < a->n; i++)
            if (!val_eq(a->items[i], b->items[i])) return 0;
        return 1;
    }
    return a == b;
}

static long long val_int(const ct_val *v, int *ok)
{
    *ok = 0;
    if (!v) return 0;
    if (v->kind == CT_INT) { *ok = 1; return v->i; }
    if (v->kind == CT_BOOL) { *ok = 1; return v->b; }
    if (v->kind == CT_STR) {
        char *end = NULL;
        long long x = strtoll(v->s, &end, 10);
        if (end && end != v->s) { *ok = 1; return x; }
    }
    return 0;
}

/* --- scope ---------------------------------------------------------------- */

static ct_val *scope_lookup(ct_ctx *c, const char *name, size_t n)
{
    for (ct_scope *s = c->scope; s; s = s->parent) {
        for (int i = s->n - 1; i >= 0; i--) {
            if (strlen(s->name[i]) == n && memcmp(s->name[i], name, n) == 0)
                return s->val[i];
        }
    }
    return v_undef(c);
}

static void scope_set(ct_ctx *c, const char *name, ct_val *v)
{
    if (!c->scope) { ct_fail(c, "internal: no scope"); return; }
    ct_scope *s = c->scope;
    for (int i = s->n - 1; i >= 0; i--) {
        if (strcmp(s->name[i], name) == 0) {
            s->val[i] = v;
            return;
        }
    }
    if (s->n >= (int)(sizeof s->name / sizeof s->name[0])) {
        ct_fail(c, "too many template variables");
        return;
    }
    s->name[s->n] = ct_strdup(&c->arena, name);
    s->val[s->n] = v;
    s->n++;
}

/* --- expression parser ---------------------------------------------------- */

typedef struct {
    ct_ctx *c;
    const char *s;
    size_t len, pos;
} ep_t;

typedef struct {
    ct_val *pos[16];
    int npos;
    const char *kw[16];
    ct_val *kwv[16];
    int nkw;
} callargs;

static void ep_ws(ep_t *e)
{
    while (e->pos < e->len && is_ws_byte((unsigned char)e->s[e->pos])) e->pos++;
}

static int ep_word(ep_t *e, const char *w)
{
    size_t p = e->pos, n = strlen(w);
    if (p + n > e->len || memcmp(e->s + p, w, n) != 0) return 0;
    if (p + n < e->len && is_ident_ch((unsigned char)e->s[p + n])) return 0;
    e->pos = p + n;
    return 1;
}

static ct_val *ep_expr(ep_t *e);

static void ep_fail(ep_t *e, const char *fmt, ...)
{
    if (e->c->failed) return;
    char msg[CT_ERR];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    ct_fail(e->c, "chat template expression: %s (near \"%.40s\")",
            msg, e->s + (e->pos < e->len ? e->pos : e->len));
    e->pos = e->len;
}

static ct_val *ep_primary(ep_t *e);

static int ep_call_args(ep_t *e, callargs *a)
{
    memset(a, 0, sizeof *a);
    ep_ws(e);
    if (e->pos >= e->len || e->s[e->pos] != '(') return -1;
    e->pos++;
    for (;;) {
        ep_ws(e);
        if (e->pos >= e->len) { ep_fail(e, "unclosed call"); return -1; }
        if (e->s[e->pos] == ')') { e->pos++; break; }
        size_t save = e->pos;
        int is_kw = 0;
        if (is_ident_start((unsigned char)e->s[e->pos])) {
            size_t p = e->pos;
            while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
            size_t q = p;
            while (q < e->len && is_ws_byte((unsigned char)e->s[q])) q++;
            if (q < e->len && e->s[q] == '=' &&
                (q + 1 >= e->len || e->s[q + 1] != '=')) is_kw = 1;
        }
        if (is_kw) {
            size_t p = e->pos;
            while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
            const char *name = ct_strndup(&e->c->arena, e->s + e->pos, p - e->pos);
            if (!name) { ep_fail(e, "out of memory"); return -1; }
            e->pos = p;
            ep_ws(e);
            if (e->pos >= e->len || e->s[e->pos] != '=') { ep_fail(e, "expected ="); return -1; }
            e->pos++;
            ct_val *v = ep_expr(e);
            if (e->c->failed) return -1;
            if (a->nkw >= (int)(sizeof a->kw / sizeof a->kw[0])) {
                ep_fail(e, "too many keyword arguments"); return -1;
            }
            a->kw[a->nkw] = name;
            a->kwv[a->nkw] = v;
            a->nkw++;
        } else {
            e->pos = save;
            ct_val *v = ep_expr(e);
            if (e->c->failed) return -1;
            if (a->npos >= (int)(sizeof a->pos / sizeof a->pos[0])) {
                ep_fail(e, "too many arguments"); return -1;
            }
            a->pos[a->npos++] = v;
        }
        ep_ws(e);
        if (e->pos < e->len && e->s[e->pos] == ',') { e->pos++; continue; }
        if (e->pos < e->len && e->s[e->pos] == ')') { e->pos++; break; }
        ep_fail(e, "expected , or )");
        return -1;
    }
    return 0;
}

static ct_val *apply_filter(ep_t *e, const char *name, ct_val *v, callargs *a);
static ct_val *call_builtin(ep_t *e, const char *name, callargs *a);

static ct_val *ep_primary(ep_t *e)
{
    ct_ctx *c = e->c;
    ep_ws(e);
    if (e->pos >= e->len) { ep_fail(e, "expected value"); return v_undef(c); }
    char ch = e->s[e->pos];
    if (ch == '\'' || ch == '"') {
        char q = ch;
        e->pos++;
        size_t cap = e->len - e->pos + 2;
        char *buf = ct_alloc(&c->arena, cap);
        if (!buf) { ep_fail(e, "out of memory"); return v_undef(c); }
        size_t n = 0;
        while (e->pos < e->len && e->s[e->pos] != q) {
            unsigned char x = (unsigned char)e->s[e->pos++];
            if (x == '\\' && e->pos < e->len) {
                unsigned char y = (unsigned char)e->s[e->pos++];
                switch (y) {
                case 'n': x = '\n'; break;
                case 'r': x = '\r'; break;
                case 't': x = '\t'; break;
                case 'b': x = '\b'; break;
                case 'f': x = '\f'; break;
                case '\\': x = '\\'; break;
                case '\'': x = '\''; break;
                case '"': x = '"'; break;
                case 'x': {
                    if (e->pos + 2 <= e->len) {
                        char h[3] = { e->s[e->pos], e->s[e->pos + 1], 0 };
                        char *end = NULL;
                        long hv = strtol(h, &end, 16);
                        if (end && *end == 0) { x = (unsigned char)hv; e->pos += 2; }
                    }
                    break;
                }
                default: x = y; break;
                }
            }
            buf[n++] = (char)x;
        }
        if (e->pos >= e->len || e->s[e->pos] != q) {
            ep_fail(e, "unclosed string");
            return v_undef(c);
        }
        e->pos++;
        return v_strn(c, buf, n);
    }
    if (ch >= '0' && ch <= '9') {
        size_t p = e->pos;
        while (p < e->len && e->s[p] >= '0' && e->s[p] <= '9') p++;
        long long x = 0;
        for (size_t k = e->pos; k < p; k++) x = x * 10 + (e->s[k] - '0');
        e->pos = p;
        return v_int(c, x);
    }
    if (is_ident_start((unsigned char)ch)) {
        size_t p = e->pos;
        while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
        char *name = ct_strndup(&c->arena, e->s + e->pos, p - e->pos);
        if (!name) { ep_fail(e, "out of memory"); return v_undef(c); }
        e->pos = p;
        if (strcmp(name, "true") == 0 || strcmp(name, "True") == 0) return v_bool(c, 1);
        if (strcmp(name, "false") == 0 || strcmp(name, "False") == 0) return v_bool(c, 0);
        if (strcmp(name, "none") == 0 || strcmp(name, "None") == 0 ||
            strcmp(name, "null") == 0) return v_null(c);
        size_t save = e->pos;
        ep_ws(e);
        if (e->pos < e->len && e->s[e->pos] == '(') {
            e->pos = save;
            callargs a;
            if (ep_call_args(e, &a) != 0) return v_undef(c);
            return call_builtin(e, name, &a);
        }
        e->pos = save;
        return scope_lookup(c, name, strlen(name));
    }
    if (ch == '(') {
        e->pos++;
        ct_val *v = ep_expr(e);
        ep_ws(e);
        if (e->pos >= e->len || e->s[e->pos] != ')') {
            ep_fail(e, "expected )");
            return v_undef(c);
        }
        e->pos++;
        return v;
    }
    if (ch == '[') {
        e->pos++;
        ct_val *l = v_list(c, 4);
        ep_ws(e);
        if (e->pos < e->len && e->s[e->pos] == ']') { e->pos++; return l; }
        for (;;) {
            ct_val *v = ep_expr(e);
            if (c->failed) return v_undef(c);
            v_list_add(c, l, v);
            ep_ws(e);
            if (e->pos < e->len && e->s[e->pos] == ',') { e->pos++; continue; }
            if (e->pos < e->len && e->s[e->pos] == ']') { e->pos++; break; }
            ep_fail(e, "expected , or ]");
            return v_undef(c);
        }
        return l;
    }
    if (ch == '{') {
        e->pos++;
        ct_val *o = v_obj(c, 4);
        ep_ws(e);
        if (e->pos < e->len && e->s[e->pos] == '}') { e->pos++; return o; }
        for (;;) {
            ep_ws(e);
            ct_val *k = ep_primary(e);
            if (c->failed) return v_undef(c);
            size_t kl = 0;
            char *ks = val_tostr(c, k, &kl);
            ep_ws(e);
            if (e->pos >= e->len || e->s[e->pos] != ':') { ep_fail(e, "expected :"); return v_undef(c); }
            e->pos++;
            ct_val *v = ep_expr(e);
            if (c->failed) return v_undef(c);
            v_obj_set(c, o, ks, v);
            ep_ws(e);
            if (e->pos < e->len && e->s[e->pos] == ',') { e->pos++; continue; }
            if (e->pos < e->len && e->s[e->pos] == '}') { e->pos++; break; }
            ep_fail(e, "expected , or }");
            return v_undef(c);
        }
        return o;
    }
    ep_fail(e, "unexpected character '%c'", ch);
    return v_undef(c);
}

static ct_val *ep_postfix(ep_t *e)
{
    ct_ctx *c = e->c;
    ct_val *v = ep_primary(e);
    while (!c->failed) {
        size_t save = e->pos;
        ep_ws(e);
        if (e->pos >= e->len) { e->pos = save; break; }
        char ch = e->s[e->pos];
        if (ch == '.') {
            e->pos++;
            ep_ws(e);
            size_t p = e->pos;
            if (p >= e->len || !is_ident_start((unsigned char)e->s[p])) {
                ep_fail(e, "expected attribute name");
                break;
            }
            while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
            char *name = ct_strndup(&c->arena, e->s + e->pos, p - e->pos);
            if (!name) { ep_fail(e, "out of memory"); break; }
            e->pos = p;
            if (v && v->kind == CT_OBJ) {
                ct_val *nx = v_obj_get(v, name);
                v = nx ? nx : v_undef(c);
            } else if (v && v->kind == CT_STR) {
                if (strcmp(name, "length") == 0) v = v_int(c, (long long)v->slen);
                else v = v_undef(c);
            } else {
                v = v_undef(c);
            }
        } else if (ch == '[') {
            e->pos++;
            ep_ws(e);
            ct_val *idx = NULL;
            int is_slice = 0;
            if (e->pos < e->len && e->s[e->pos] == ':') {
                is_slice = 1;
            } else {
                idx = ep_expr(e);
                if (c->failed) break;
                ep_ws(e);
                if (e->pos < e->len && e->s[e->pos] == ':') is_slice = 1;
            }
            if (is_slice) {
                if (e->pos >= e->len || e->s[e->pos] != ':') { ep_fail(e, "expected :"); break; }
                e->pos++;
                ep_ws(e);
                ct_val *stopv = NULL;
                if (e->pos < e->len && e->s[e->pos] != ']') {
                    stopv = ep_expr(e);
                    if (c->failed) break;
                    ep_ws(e);
                }
                if (e->pos >= e->len || e->s[e->pos] != ']') { ep_fail(e, "expected ]"); break; }
                e->pos++;
                if (!v) { v = v_undef(c); continue; }
                long long total = v->kind == CT_LIST ? v->n :
                                  v->kind == CT_STR ? (long long)v->slen : 0;
                int ok = 1;
                long long st = idx ? val_int(idx, &ok) : 0;
                if (!ok) { ep_fail(e, "slice start is not a number"); break; }
                long long en = stopv ? val_int(stopv, &ok) : total;
                if (!ok) { ep_fail(e, "slice end is not a number"); break; }
                if (st < 0) st += total;
                if (en < 0) en += total;
                if (st < 0) st = 0;
                if (en > total) en = total;
                if (en < st) en = st;
                if (v->kind == CT_LIST) {
                    ct_val *l = v_list(c, (int)(en - st > 0 ? en - st : 1));
                    for (long long k = st; k < en; k++) v_list_add(c, l, v->items[k]);
                    v = l;
                } else if (v->kind == CT_STR) {
                    v = v_strn(c, v->s + st, (size_t)(en - st));
                } else {
                    v = v_undef(c);
                }
                continue;
            }
            if (c->failed) break;
            ep_ws(e);
            if (e->pos >= e->len || e->s[e->pos] != ']') { ep_fail(e, "expected ]"); break; }
            e->pos++;
            if (!v) { v = v_undef(c); continue; }
            if (v->kind == CT_LIST) {
                int ok = 0;
                long long i = val_int(idx, &ok);
                if (ok && i >= 0 && i < v->n) v = v->items[i];
                else v = v_undef(c);
            } else if (v->kind == CT_OBJ) {
                size_t kl = 0;
                char *ks = val_tostr(c, idx, &kl);
                ct_val *nx = v_obj_get(v, ks);
                v = nx ? nx : v_undef(c);
            } else if (v->kind == CT_STR) {
                int ok = 0;
                long long i = val_int(idx, &ok);
                if (ok && i >= 0 && (size_t)i < v->slen) v = v_strn(c, v->s + i, 1);
                else v = v_undef(c);
            } else {
                v = v_undef(c);
            }
        } else if (ch == '|') {
            e->pos++;
            ep_ws(e);
            size_t p = e->pos;
            if (p >= e->len || !is_ident_start((unsigned char)e->s[p])) {
                ep_fail(e, "expected filter name");
                break;
            }
            while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
            char *name = ct_strndup(&c->arena, e->s + e->pos, p - e->pos);
            if (!name) { ep_fail(e, "out of memory"); break; }
            e->pos = p;
            size_t fs = e->pos;
            ep_ws(e);
            callargs a;
            memset(&a, 0, sizeof a);
            if (e->pos < e->len && e->s[e->pos] == '(') {
                if (ep_call_args(e, &a) != 0) break;
            } else {
                e->pos = fs;
            }
            v = apply_filter(e, name, v, &a);
        } else {
            e->pos = save;
            break;
        }
    }
    return v ? v : v_undef(c);
}

static ct_val *ep_unary(ep_t *e);

static ct_val *ep_mul(ep_t *e)
{
    ct_val *v = ep_unary(e);
    while (!e->c->failed) {
        ep_ws(e);
        if (e->pos >= e->len) break;
        char ch = e->s[e->pos];
        if (ch == '*') {
            e->pos++;
            ct_val *r = ep_unary(e);
            int ok1 = 0, ok2 = 0;
            long long a = val_int(v, &ok1), b = val_int(r, &ok2);
            if (ok1 && ok2) v = v_int(e->c, a * b);
            else { ep_fail(e, "unsupported *"); break; }
        } else if (ch == '/') {
            ep_fail(e, "unsupported operator /");
            break;
        } else break;
    }
    return v;
}

static ct_val *ep_add(ep_t *e)
{
    ct_val *v = ep_mul(e);
    while (!e->c->failed) {
        ep_ws(e);
        if (e->pos >= e->len) break;
        char ch = e->s[e->pos];
        if (ch != '+' && ch != '-') break;
        e->pos++;
        ct_val *r = ep_mul(e);
        if (ch == '-') {
            int ok1 = 0, ok2 = 0;
            long long a = val_int(v, &ok1), b = val_int(r, &ok2);
            if (ok1 && ok2) v = v_int(e->c, a - b);
            else { ep_fail(e, "unsupported -"); break; }
        } else {
            if (v && r && v->kind == CT_INT && r->kind == CT_INT)
                v = v_int(e->c, v->i + r->i);
            else if (v && r && v->kind == CT_LIST && r->kind == CT_LIST) {
                ct_val *l = v_list(e->c, v->n + r->n);
                for (int i = 0; i < v->n; i++) v_list_add(e->c, l, v->items[i]);
                for (int i = 0; i < r->n; i++) v_list_add(e->c, l, r->items[i]);
                v = l;
            } else {
                size_t l1 = 0, l2 = 0;
                char *s1 = val_tostr(e->c, v, &l1);
                char *s2 = val_tostr(e->c, r, &l2);
                char *buf = ct_alloc(&e->c->arena, l1 + l2 + 1);
                if (!buf) { ep_fail(e, "out of memory"); break; }
                memcpy(buf, s1, l1);
                memcpy(buf + l1, s2, l2);
                buf[l1 + l2] = 0;
                v = v_strn(e->c, buf, l1 + l2);
            }
        }
    }
    return v;
}

static ct_val *ep_unary(ep_t *e)
{
    ep_ws(e);
    if (e->pos < e->len && e->s[e->pos] == 'n' && ep_word(e, "not")) {
        ct_val *v = ep_unary(e);
        return v_bool(e->c, !ct_truthy(v));
    }
    if (e->pos < e->len && e->s[e->pos] == '-') {
        e->pos++;
        ct_val *v = ep_unary(e);
        int ok = 0;
        long long x = val_int(v, &ok);
        if (!ok) { ep_fail(e, "unary - on non-number"); return v_undef(e->c); }
        return v_int(e->c, -x);
    }
    if (e->pos < e->len && e->s[e->pos] == '+') {
        e->pos++;
        return ep_unary(e);
    }
    return ep_postfix(e);
}

static int ep_test(ep_t *e, const ct_val *v, const char *name)
{
    if (strcmp(name, "defined") == 0) return v && v->kind != CT_UNDEF;
    if (strcmp(name, "undefined") == 0) return !v || v->kind == CT_UNDEF;
    if (strcmp(name, "string") == 0) return v && v->kind == CT_STR;
    if (strcmp(name, "number") == 0) return v && v->kind == CT_INT;
    if (strcmp(name, "integer") == 0) return v && v->kind == CT_INT;
    if (strcmp(name, "boolean") == 0) return v && v->kind == CT_BOOL;
    if (strcmp(name, "mapping") == 0) return v && v->kind == CT_OBJ;
    if (strcmp(name, "iterable") == 0)
        return v && (v->kind == CT_LIST || v->kind == CT_OBJ || v->kind == CT_STR);
    if (strcmp(name, "sequence") == 0)
        return v && (v->kind == CT_LIST || v->kind == CT_STR);
    if (strcmp(name, "none") == 0) return v && v->kind == CT_NULL;
    if (strcmp(name, "true") == 0) return v && v->kind == CT_BOOL && v->b;
    if (strcmp(name, "false") == 0) return v && v->kind == CT_BOOL && !v->b;
    ep_fail(e, "unsupported test \"%s\"", name);
    return 0;
}

static int val_in(const ct_val *needle, const ct_val *hay)
{
    if (!needle || !hay) return 0;
    if (hay->kind == CT_OBJ) {
        if (needle->kind != CT_STR) return 0;
        return v_obj_get(hay, needle->s) != NULL;
    }
    if (hay->kind == CT_LIST) {
        for (int i = 0; i < hay->n; i++)
            if (val_eq(needle, hay->items[i])) return 1;
        return 0;
    }
    return 0;
}

static int ep_in(ep_t *e, ct_val *lhs, ct_val *rhs)
{
    if (rhs && rhs->kind == CT_STR) {
        size_t nl = 0;
        char *ns = val_tostr(e->c, lhs, &nl);
        if (e->c->failed) return 0;
        if (nl == 0) return 1;
        for (size_t i = 0; i + nl <= rhs->slen; i++)
            if (memcmp(rhs->s + i, ns, nl) == 0) return 1;
        return 0;
    }
    return val_in(lhs, rhs);
}

static ct_val *ep_cmp(ep_t *e)
{
    ct_val *v = ep_add(e);
    while (!e->c->failed) {
        ep_ws(e);
        if (e->pos >= e->len) break;
        size_t save = e->pos;
        int op = 0;
        if (e->pos + 1 < e->len && e->s[e->pos] == '=' && e->s[e->pos + 1] == '=') { op = 1; e->pos += 2; }
        else if (e->pos + 1 < e->len && e->s[e->pos] == '!' && e->s[e->pos + 1] == '=') { op = 2; e->pos += 2; }
        else if (e->pos + 1 < e->len && e->s[e->pos] == '<' && e->s[e->pos + 1] == '=') { op = 3; e->pos += 2; }
        else if (e->pos + 1 < e->len && e->s[e->pos] == '>' && e->s[e->pos + 1] == '=') { op = 4; e->pos += 2; }
        else if (e->s[e->pos] == '<') { op = 5; e->pos++; }
        else if (e->s[e->pos] == '>') { op = 6; e->pos++; }
        else if (ep_word(e, "not")) {
            ep_ws(e);
            if (ep_word(e, "in")) op = 8;
            else { e->pos = save; break; }
        } else if (ep_word(e, "in")) op = 7;
        else if (ep_word(e, "is")) {
            ep_ws(e);
            int neg = ep_word(e, "not");
            if (neg) ep_ws(e);
            size_t p = e->pos;
            if (p >= e->len || !is_ident_start((unsigned char)e->s[p])) {
                ep_fail(e, "expected test name");
                break;
            }
            while (p < e->len && is_ident_ch((unsigned char)e->s[p])) p++;
            char *name = ct_strndup(&e->c->arena, e->s + e->pos, p - e->pos);
            if (!name) { ep_fail(e, "out of memory"); break; }
            e->pos = p;
            int r = ep_test(e, v, name);
            v = v_bool(e->c, neg ? !r : r);
            if (e->c->failed) break;
            continue;
        } else break;
        ct_val *r = ep_add(e);
        if (e->c->failed) break;
        if (op == 1) v = v_bool(e->c, val_eq(v, r));
        else if (op == 2) v = v_bool(e->c, !val_eq(v, r));
        else if (op == 7) v = v_bool(e->c, ep_in(e, v, r));
        else if (op == 8) v = v_bool(e->c, !ep_in(e, v, r));
        else {
            int ok1 = 0, ok2 = 0;
            long long a = val_int(v, &ok1), b = val_int(r, &ok2);
            if (!ok1 || !ok2) {
                if ((v && v->kind == CT_STR) && (r && r->kind == CT_STR)) {
                    int cmp = strcmp(v->s, r->s);
                    int res = op == 3 ? cmp <= 0 : op == 4 ? cmp >= 0 :
                              op == 5 ? cmp < 0 : cmp > 0;
                    v = v_bool(e->c, res);
                    continue;
                }
                ep_fail(e, "comparison on values that are not numbers or strings");
                break;
            }
            int res = op == 3 ? a <= b : op == 4 ? a >= b : op == 5 ? a < b : a > b;
            v = v_bool(e->c, res);
        }
    }
    return v;
}

static ct_val *ep_and(ep_t *e)
{
    ct_val *v = ep_cmp(e);
    while (!e->c->failed) {
        ep_ws(e);
        size_t save = e->pos;
        if (!ep_word(e, "and")) { e->pos = save; break; }
        ct_val *r = ep_cmp(e);
        v = v_bool(e->c, ct_truthy(v) && ct_truthy(r));
    }
    return v;
}

static ct_val *ep_or(ep_t *e)
{
    ct_val *v = ep_and(e);
    while (!e->c->failed) {
        ep_ws(e);
        size_t save = e->pos;
        if (!ep_word(e, "or")) { e->pos = save; break; }
        ct_val *r = ep_and(e);
        v = v_bool(e->c, ct_truthy(v) || ct_truthy(r));
    }
    return v;
}

static ct_val *ep_expr(ep_t *e)
{
    ct_val *v = ep_or(e);
    if (e->c->failed) return v;
    ep_ws(e);
    size_t save = e->pos;
    if (ep_word(e, "if")) {
        ct_val *cond = ep_or(e);
        if (e->c->failed) return v;
        ep_ws(e);
        int have_else = 0;
        ct_val *alt = NULL;
        save = e->pos;
        if (ep_word(e, "else")) {
            have_else = 1;
            alt = ep_expr(e);
            if (e->c->failed) return v;
        } else {
            e->pos = save;
        }
        if (ct_truthy(cond)) return v;
        if (have_else) return alt;
        return v_undef(e->c);
    }
    e->pos = save;
    return v;
}

/* --- filters and functions ------------------------------------------------ */

static char *simple_filter_str(ct_ctx *c, const char *s, size_t n, int mode)
{
    char *p = ct_alloc(&c->arena, n + 1);
    if (!p) { ct_fail(c, "out of memory"); return NULL; }
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        if (mode == 0 && ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch - 'A' + 'a');
        else if (mode == 1 && ch >= 'a' && ch <= 'z') ch = (unsigned char)(ch - 'a' + 'A');
        p[i] = (char)ch;
    }
    p[n] = 0;
    return p;
}

static size_t str_codepoints(const char *s, size_t n)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        if ((((unsigned char)s[i]) & 0xC0) != 0x80) k++;
    return k;
}

static ct_val *ep_arg(callargs *a, int i)
{
    if (i >= 0 && i < a->npos) return a->pos[i];
    return NULL;
}

static ct_val *apply_filter(ep_t *e, const char *name, ct_val *v, callargs *a)
{
    ct_ctx *c = e->c;
    size_t n = 0;
    char *s = val_tostr(c, v, &n);
    if (c->failed) return v_undef(c);
    if (strcmp(name, "lower") == 0 || strcmp(name, "upper") == 0) {
        char *p = simple_filter_str(c, s, n, name[0] == 'l' ? 0 : 1);
        return p ? v_strn(c, p, n) : v_undef(c);
    }
    if (strcmp(name, "strip") == 0 || strcmp(name, "trim") == 0) {
        size_t b = 0, end = n;
        while (b < end && is_ws_byte((unsigned char)s[b])) b++;
        while (end > b && is_ws_byte((unsigned char)s[end - 1])) end--;
        return v_strn(c, s + b, end - b);
    }
    if (strcmp(name, "capitalize") == 0) {
        char *p = simple_filter_str(c, s, n, 0);
        if (p && n && p[0] >= 'a' && p[0] <= 'z') p[0] = (char)(p[0] - 'a' + 'A');
        return p ? v_strn(c, p, n) : v_undef(c);
    }
    if (strcmp(name, "title") == 0) {
        char *p = simple_filter_str(c, s, n, 0);
        int start = 1;
        for (size_t i = 0; p && i < n; i++) {
            unsigned char ch = (unsigned char)p[i];
            if (ch >= 'a' && ch <= 'z' && start) p[i] = (char)(ch - 'a' + 'A');
            start = !((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                      (ch >= '0' && ch <= '9'));
        }
        return p ? v_strn(c, p, n) : v_undef(c);
    }
    if (strcmp(name, "length") == 0 || strcmp(name, "count") == 0) {
        if (v && v->kind == CT_LIST) return v_int(c, v->n);
        if (v && v->kind == CT_OBJ) return v_int(c, v->n);
        return v_int(c, (long long)str_codepoints(s, n));
    }
    if (strcmp(name, "default") == 0 || strcmp(name, "d") == 0) {
        ct_val *def = ep_arg(a, 0);
        if (!def) def = v_null(c);
        int use_falsy = 0;
        if (a->npos >= 2) {
            int ok = 0;
            use_falsy = val_int(a->pos[1], &ok) != 0;
        }
        if ((!v || v->kind == CT_UNDEF) || (use_falsy && !ct_truthy(v))) return def;
        return v;
    }
    if (strcmp(name, "join") == 0) {
        if (!v || v->kind != CT_LIST) return v;
        size_t sepn = 0;
        ct_val *sv = ep_arg(a, 0);
        char *sep = sv ? val_tostr(c, sv, &sepn) : (char *)"";
        sbuf b = { 0 };
        for (int i = 0; i < v->n; i++) {
            if (i && sepn) sb_add(c, &b, sep, sepn);
            size_t il = 0;
            char *is = val_tostr(c, v->items[i], &il);
            sb_add(c, &b, is, il);
        }
        if (c->failed) { sb_free(&b); return v_undef(c); }
        ct_val *r = v_strn(c, b.p ? b.p : "", b.len);
        sb_free(&b);
        return r;
    }
    if (strcmp(name, "replace") == 0) {
        ct_val *ov = ep_arg(a, 0), *nv = ep_arg(a, 1);
        if (!ov || !nv) { ep_fail(e, "replace needs two arguments"); return v_undef(c); }
        size_t on = 0, nn = 0;
        char *os = val_tostr(c, ov, &on), *ns = val_tostr(c, nv, &nn);
        int limit = -1;
        if (a->npos >= 3) {
            int ok = 0;
            limit = (int)val_int(a->pos[2], &ok);
            if (!ok) limit = -1;
        }
        if (on == 0) return v;
        sbuf b = { 0 };
        size_t i = 0;
        int done = 0;
        while (i < n) {
            if (!done && limit != 0 && i + on <= n && memcmp(s + i, os, on) == 0) {
                sb_add(c, &b, ns, nn);
                i += on;
                if (limit > 0) limit--;
                continue;
            }
            sb_add(c, &b, s + i, 1);
            i++;
        }
        if (c->failed) { sb_free(&b); return v_undef(c); }
        ct_val *r = v_strn(c, b.p ? b.p : "", b.len);
        sb_free(&b);
        return r;
    }
    if (strcmp(name, "tojson") == 0) {
        sbuf b = { 0 };
        val_tojson_buf(c, &b, v);
        if (c->failed) { sb_free(&b); return v_undef(c); }
        ct_val *r = v_strn(c, b.p ? b.p : "", b.len);
        sb_free(&b);
        return r;
    }
    if (strcmp(name, "safe") == 0 || strcmp(name, "string") == 0) return v;
    if (strcmp(name, "int") == 0) {
        int ok = 0;
        long long x = val_int(v, &ok);
        return ok ? v_int(c, x) : v_int(c, 0);
    }
    if (strcmp(name, "first") == 0 || strcmp(name, "last") == 0) {
        int first = name[0] == 'f';
        if (v && v->kind == CT_LIST) {
            if (!v->n) return v_undef(c);
            return first ? v->items[0] : v->items[v->n - 1];
        }
        if (n == 0) return v_undef(c);
        return v_strn(c, first ? s : s + n - 1, 1);
    }
    if (strcmp(name, "list") == 0) {
        if (v && v->kind == CT_LIST) return v;
        ct_val *l = v_list(c, 4);
        if (v && v->kind == CT_OBJ) {
            for (int i = 0; i < v->n; i++)
                v_list_add(c, l, v_str(c, v->keys[i]));
        } else if (n) {
            size_t i = 0;
            while (i < n) {
                size_t j = i + 1;
                while (j < n && (((unsigned char)s[j]) & 0xC0) == 0x80) j++;
                v_list_add(c, l, v_strn(c, s + i, j - i));
                i = j;
            }
        }
        return l;
    }
    ep_fail(e, "unsupported filter \"%s\"", name);
    return v_undef(c);
}

static ct_val *call_builtin(ep_t *e, const char *name, callargs *a)
{
    ct_ctx *c = e->c;
    if (strcmp(name, "namespace") == 0) {
        ct_val *o = v_obj(c, a->nkw > 0 ? a->nkw : 2);
        for (int i = 0; i < a->nkw; i++) v_obj_set(c, o, a->kw[i], a->kwv[i]);
        return o;
    }
    if (strcmp(name, "dict") == 0) {
        ct_val *o = v_obj(c, a->nkw > 0 ? a->nkw : 2);
        for (int i = 0; i < a->nkw; i++) v_obj_set(c, o, a->kw[i], a->kwv[i]);
        return o;
    }
    if (strcmp(name, "range") == 0) {
        int ok = 1;
        long long start = 0, stop = 0, step = 1;
        if (a->npos == 1) stop = val_int(a->pos[0], &ok);
        else if (a->npos >= 2) {
            start = val_int(a->pos[0], &ok);
            stop = val_int(a->pos[1], &ok);
            if (a->npos >= 3) step = val_int(a->pos[2], &ok);
        } else ok = 0;
        if (!ok || step == 0) { ep_fail(e, "range needs numbers and non-zero step"); return v_undef(c); }
        long long count = 0;
        if (step > 0) count = stop > start ? (stop - start + step - 1) / step : 0;
        else count = stop < start ? (start - stop + (-step) - 1) / (-step) : 0;
        if (count > 100000) { ep_fail(e, "range is too large"); return v_undef(c); }
        ct_val *l = v_list(c, (int)(count > 0 ? count : 1));
        for (long long x = start; step > 0 ? x < stop : x > stop; x += step)
            v_list_add(c, l, v_int(c, x));
        return l;
    }
    if (strcmp(name, "raise_exception") == 0) {
        size_t ml = 0;
        char *msg = a->npos > 0 ? val_tostr(c, a->pos[0], &ml) : (char *)"template error";
        ct_fail(c, "chat template raised: %s", msg ? msg : "");
        return v_undef(c);
    }
    if (strcmp(name, "strftime_now") == 0) {
        return v_str(c, "1970-01-01");
    }
    ep_fail(e, "unsupported function \"%s\"", name);
    return v_undef(c);
}

static ct_val *eval_expr(ct_ctx *c, const char *expr, int *ok)
{
    ep_t e = { c, expr, strlen(expr), 0 };
    ct_val *v = ep_expr(&e);
    ep_ws(&e);
    if (!c->failed && e.pos != e.len)
        ct_fail(c, "chat template: trailing text in expression \"%s\"",
                e.s + e.pos);
    *ok = !c->failed;
    return v;
}

/* --- lexer ---------------------------------------------------------------- */

enum { TK_TEXT, TK_OUT, TK_STMT };

typedef struct {
    int kind;
    char *text;
    size_t len;
    int line;
} ttoken;

typedef struct {
    ttoken *a;
    int n, cap;
} tvec;

typedef struct { char *p; size_t len, cap; } tbuf;

static int tb_put(tbuf *b, const char *s, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 128;
        while (cap < b->len + n + 1) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) return -1;
        b->p = p;
        b->cap = cap;
    }
    if (n) memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

static int tv_push(tvec *tv, int kind, const char *s, size_t n, int line)
{
    if (tv->n >= tv->cap) {
        int cap = tv->cap ? tv->cap * 2 : 16;
        ttoken *a = realloc(tv->a, sizeof *a * (size_t)cap);
        if (!a) return -1;
        tv->a = a;
        tv->cap = cap;
    }
    char *p = malloc(n + 1);
    if (!p) return -1;
    if (n) memcpy(p, s, n);
    p[n] = 0;
    tv->a[tv->n].kind = kind;
    tv->a[tv->n].text = p;
    tv->a[tv->n].len = n;
    tv->a[tv->n].line = line;
    tv->n++;
    return 0;
}

static void tv_free(tvec *tv)
{
    for (int i = 0; i < tv->n; i++) free(tv->a[i].text);
    free(tv->a);
    tv->a = NULL;
    tv->n = tv->cap = 0;
}

static void tb_trim_right(tbuf *b)
{
    while (b->len > 0 && is_ws_byte((unsigned char)b->p[b->len - 1])) b->len--;
    if (b->p) b->p[b->len] = 0;
}

static int lex_template(ct_ctx *c, const char *tpl, tvec *tv, int *line_io)
{
    tbuf tb = { 0 };
    size_t len = strlen(tpl);
    /* Jinja's default lexer drops one trailing newline from the template
     * source (keep_trailing_newline is false), as llama.cpp does. */
    if (len > 0 && tpl[len - 1] == '\n') len--;
    int line = 1, text_line = 1, skip_ws = 0;
    size_t i = 0;
    while (i < len) {
        if (tpl[i] == '{' && i + 1 < len &&
            (tpl[i + 1] == '{' || tpl[i + 1] == '%' || tpl[i + 1] == '#')) {
            char open2 = tpl[i + 1];
            char close1 = open2 == '{' ? '}' : open2 == '%' ? '%' : '#';
            size_t start = i;
            i += 2;
            int trim_left = 0, trim_right = 0;
            if (i < len && (tpl[i] == '-' || tpl[i] == '+')) {
                trim_left = tpl[i] == '-';
                i++;
            }
            if (trim_left) tb_trim_right(&tb);
            if (tb.len > 0) {
                if (tv_push(tv, TK_TEXT, tb.p, tb.len, text_line) != 0) {
                    ct_fail(c, "out of memory"); free(tb.p); return -1;
                }
                tb.len = 0;
                if (tb.p) tb.p[0] = 0;
            }
            size_t inner_start = i;
            size_t close_pos = len;
            if (open2 == '#') {
                for (size_t j = i; j + 1 < len; j++) {
                    if (tpl[j] == '\n') line++;
                    if (tpl[j] == '#' && tpl[j + 1] == '}') { close_pos = j; break; }
                }
            } else {
                char quote = 0;
                for (size_t j = i; j + 1 < len; j++) {
                    char ch = tpl[j];
                    if (quote) {
                        if (ch == '\\' && j + 1 < len) { j++; continue; }
                        if (ch == quote) quote = 0;
                    } else if (ch == '\'' || ch == '"') {
                        quote = ch;
                    } else if (ch == '\n') {
                        line++;
                    } else if (ch == close1 && tpl[j + 1] == '}') {
                        close_pos = j;
                        break;
                    }
                }
            }
            (void)start;
            if (close_pos >= len) {
                ct_fail(c, "chat template: unclosed tag at line %d", line);
                free(tb.p);
                return -1;
            }
            size_t inner_end = close_pos;
            if (inner_end > inner_start && tpl[inner_end - 1] == '-') {
                trim_right = 1;
                inner_end--;
            } else if (inner_end > inner_start && tpl[inner_end - 1] == '+') {
                inner_end--;
            }
            if (trim_right) skip_ws = 1;
            /* count newlines inside the tag so the error line stays useful */
            for (size_t k = inner_start; k < inner_end; k++)
                if (tpl[k] == '\n') line++;
            if (open2 != '#') {
                int kind = open2 == '{' ? TK_OUT : TK_STMT;
                if (tv_push(tv, kind, tpl + inner_start, inner_end - inner_start, line) != 0) {
                    ct_fail(c, "out of memory"); free(tb.p); return -1;
                }
            }
            i = close_pos + 2;
            text_line = line;
            continue;
        }
        char ch = tpl[i++];
        if (skip_ws) {
            if (is_ws_byte((unsigned char)ch)) {
                if (ch == '\n') { line++; text_line = line; }
                continue;
            }
            skip_ws = 0;
        }
        if (tb_put(&tb, &ch, 1) != 0) {
            ct_fail(c, "out of memory"); free(tb.p); return -1;
        }
        if (ch == '\n') { line++; text_line = line; }
    }
    if (tb.len > 0) {
        if (tv_push(tv, TK_TEXT, tb.p, tb.len, text_line) != 0) {
            ct_fail(c, "out of memory"); free(tb.p); return -1;
        }
    }
    free(tb.p);
    *line_io = line;
    return 0;
}

/* --- AST parser ----------------------------------------------------------- */

enum {
    N_TEXT, N_OUT, N_IF, N_FOR, N_SET, N_EVAL
};

enum {
    K_IF, K_ELIF, K_ELSE, K_ENDIF, K_FOR, K_ENDFOR, K_SET, K_EVAL, K_OTHER
};

#define STOP_BIT(k) (1u << (k))

typedef struct ct_node ct_node;
typedef struct ct_branch {
    char *cond;
    ct_node *body;
    struct ct_branch *next;
} ct_branch;

struct ct_node {
    int type;
    ct_node *next;
    char *text;
    size_t len;
    char *name;
    char *expr;
    ct_branch *branches;
    ct_node *body;
    ct_node *else_body;
};

typedef struct {
    ct_ctx *c;
    ttoken *toks;
    int nt, ip;
    int stop_kind;
    char *stop_arg;
    int stop_line;
} ct_parser;

static char *trim_dup(ct_ctx *c, const char *s, size_t n)
{
    while (n > 0 && is_ws_byte((unsigned char)*s)) { s++; n--; }
    while (n > 0 && is_ws_byte((unsigned char)s[n - 1])) n--;
    return ct_strndup(&c->arena, s, n);
}

static ct_node *node_new(ct_parser *p, int type)
{
    ct_node *n = ct_alloc(&p->c->arena, sizeof *n);
    if (!n) { ct_fail(p->c, "out of memory"); return NULL; }
    n->type = type;
    return n;
}

static void read_keyword(const char *s, size_t n, char *kw, size_t kwcap, size_t *rest)
{
    size_t i = 0;
    while (i < n && is_ws_byte((unsigned char)s[i])) i++;
    size_t k = 0;
    while (i < n && (is_ident_ch((unsigned char)s[i]) || s[i] == '.')) {
        if (k + 1 < kwcap) kw[k++] = s[i];
        i++;
    }
    kw[k] = 0;
    *rest = i;
}

static int keyword_kind(const char *kw)
{
    if (strcmp(kw, "if") == 0) return K_IF;
    if (strcmp(kw, "elif") == 0) return K_ELIF;
    if (strcmp(kw, "else") == 0) return K_ELSE;
    if (strcmp(kw, "endif") == 0) return K_ENDIF;
    if (strcmp(kw, "for") == 0) return K_FOR;
    if (strcmp(kw, "endfor") == 0) return K_ENDFOR;
    if (strcmp(kw, "set") == 0) return K_SET;
    if (strcmp(kw, "raise_exception") == 0) return K_EVAL;
    return K_OTHER;
}

static size_t find_top_eq(const char *s, size_t n)
{
    int depth = 0;
    char quote = 0;
    for (size_t i = 0; i < n; i++) {
        char ch = s[i];
        if (quote) {
            if (ch == '\\' && i + 1 < n) { i++; continue; }
            if (ch == quote) quote = 0;
            continue;
        }
        if (ch == '\'' || ch == '"') { quote = ch; continue; }
        if (ch == '(' || ch == '[' || ch == '{') depth++;
        else if (ch == ')' || ch == ']' || ch == '}') { if (depth > 0) depth--; }
        else if (ch == '=' && depth == 0) {
            if (i + 1 < n && s[i + 1] == '=') { i++; continue; }
            return i;
        }
    }
    return (size_t)-1;
}

static ct_node *parse_body(ct_parser *p, unsigned allowed);

static ct_node *parse_statement(ct_parser *p, ttoken *t)
{
    ct_ctx *c = p->c;
    const char *s = t->text;
    size_t n = t->len, rest = 0;
    char kw[64];
    read_keyword(s, n, kw, sizeof kw, &rest);
    int kind = keyword_kind(kw);
    /* caller handles stops before calling this for block openers; handle them
     * here only to report unexpected ones */
    if (kind == K_ELIF || kind == K_ELSE || kind == K_ENDIF || kind == K_ENDFOR) {
        ct_fail(c, "chat template: unexpected %s at line %d", kw, t->line);
        return NULL;
    }
    if (kind == K_IF) {
        ct_node *node = node_new(p, N_IF);
        if (!node) return NULL;
        ct_branch **bt = &node->branches;
        char *cond = trim_dup(c, s + rest, n - rest);
        for (;;) {
            if (!cond) return NULL;
            ct_branch *b = ct_alloc(&c->arena, sizeof *b);
            if (!b) { ct_fail(c, "out of memory"); return NULL; }
            b->cond = cond;
            *bt = b;
            bt = &b->next;
            b->body = parse_body(p, STOP_BIT(K_ELIF) | STOP_BIT(K_ELSE) | STOP_BIT(K_ENDIF));
            if (c->failed) return NULL;
            if (p->stop_kind == K_ELIF) {
                cond = p->stop_arg;
                continue;
            }
            if (p->stop_kind == K_ELSE) {
                node->else_body = parse_body(p, STOP_BIT(K_ENDIF));
                if (c->failed) return NULL;
                if (p->stop_kind != K_ENDIF) {
                    ct_fail(c, "chat template: missing endif for if at line %d", t->line);
                    return NULL;
                }
            } else if (p->stop_kind != K_ENDIF) {
                ct_fail(c, "chat template: missing endif for if at line %d", t->line);
                return NULL;
            }
            break;
        }
        return node;
    }
    if (kind == K_FOR) {
        const char *r = s + rest;
        size_t rn = n - rest;
        while (rn > 0 && is_ws_byte((unsigned char)*r)) { r++; rn--; }
        size_t vp = 0;
        if (vp >= rn || !is_ident_start((unsigned char)r[vp])) {
            ct_fail(c, "chat template: for needs a loop variable at line %d", t->line);
            return NULL;
        }
        size_t vs = vp;
        while (vp < rn && is_ident_ch((unsigned char)r[vp])) vp++;
        char *var = ct_strndup(&c->arena, r + vs, vp - vs);
        while (vp < rn && is_ws_byte((unsigned char)r[vp])) vp++;
        if (vp + 2 > rn || memcmp(r + vp, "in", 2) != 0 ||
            (vp + 2 < rn && is_ident_ch((unsigned char)r[vp + 2]))) {
            ct_fail(c, "chat template: for syntax is 'for name in list' at line %d", t->line);
            return NULL;
        }
        vp += 2;
        char *expr = trim_dup(c, r + vp, rn - vp);
        if (!var || !expr) return NULL;
        ct_node *node = node_new(p, N_FOR);
        if (!node) return NULL;
        node->name = var;
        node->expr = expr;
        node->branches = NULL;
        node->else_body = NULL;
        node->body = parse_body(p, STOP_BIT(K_ENDFOR));
        if (c->failed) return NULL;
        if (p->stop_kind != K_ENDFOR) {
            ct_fail(c, "chat template: missing endfor for for at line %d", t->line);
            return NULL;
        }
        return node;
    }
    if (kind == K_SET) {
        const char *r = s + rest;
        size_t rn = n - rest;
        size_t eq = find_top_eq(r, rn);
        if (eq == (size_t)-1) {
            ct_fail(c, "chat template: set needs '=' at line %d", t->line);
            return NULL;
        }
        char *target = trim_dup(c, r, eq);
        char *val = trim_dup(c, r + eq + 1, rn - eq - 1);
        if (!target || !val) return NULL;
        if (!*target || !is_ident_start((unsigned char)target[0])) {
            ct_fail(c, "chat template: bad set target at line %d", t->line);
            return NULL;
        }
        for (char *q = target; *q; q++)
            if (!is_ident_ch((unsigned char)*q) && *q != '.') {
                ct_fail(c, "chat template: bad set target '%.40s'", target);
                return NULL;
            }
        ct_node *node = node_new(p, N_SET);
        if (!node) return NULL;
        node->name = target;
        node->expr = val;
        return node;
    }
    if (kind == K_EVAL) {
        ct_node *node = node_new(p, N_EVAL);
        if (!node) return NULL;
        node->expr = trim_dup(c, s + rest, n - rest);
        return node;
    }
    if (strcmp(kw, "macro") == 0 || strcmp(kw, "endmacro") == 0 ||
        strcmp(kw, "include") == 0 || strcmp(kw, "import") == 0 ||
        strcmp(kw, "from") == 0 || strcmp(kw, "filter") == 0 ||
        strcmp(kw, "block") == 0 || strcmp(kw, "call") == 0 ||
        strcmp(kw, "with") == 0 || strcmp(kw, "do") == 0 ||
        strcmp(kw, "break") == 0 || strcmp(kw, "continue") == 0) {
        ct_fail(c, "chat template: unsupported statement '%s' at line %d", kw, t->line);
        return NULL;
    }
    ct_fail(c, "chat template: unsupported statement at line %d (near \"%.40s\")",
            t->line, s);
    return NULL;
}

static ct_node *parse_body(ct_parser *p, unsigned allowed)
{
    ct_ctx *c = p->c;
    ct_node *head = NULL, **tail = &head;
    while (p->ip < p->nt) {
        ttoken *t = &p->toks[p->ip];
        if (t->kind == TK_TEXT) {
            ct_node *n = node_new(p, N_TEXT);
            if (!n) return NULL;
            n->text = ct_strndup(&c->arena, t->text, t->len);
            n->len = t->len;
            *tail = n;
            tail = &n->next;
            p->ip++;
            continue;
        }
        if (t->kind == TK_OUT) {
            ct_node *n = node_new(p, N_OUT);
            if (!n) return NULL;
            n->expr = trim_dup(c, t->text, t->len);
            *tail = n;
            tail = &n->next;
            p->ip++;
            continue;
        }
        /* statement: check block terminators first */
        const char *s = t->text;
        size_t n = t->len, rest = 0;
        char kw[64];
        read_keyword(s, n, kw, sizeof kw, &rest);
        int kind = keyword_kind(kw);
        if ((kind == K_ELIF || kind == K_ELSE || kind == K_ENDIF || kind == K_ENDFOR) &&
            (allowed & STOP_BIT(kind))) {
            p->stop_kind = kind;
            p->stop_arg = trim_dup(c, s + rest, n - rest);
            p->stop_line = t->line;
            p->ip++;
            return head;
        }
        p->ip++;
        ct_node *node = NULL;
        if (kind == K_IF || kind == K_FOR || kind == K_SET || kind == K_EVAL) {
            node = parse_statement(p, t);
        } else {
            parse_statement(p, t);
        }
        if (c->failed) return NULL;
        if (!node) continue;
        *tail = node;
        tail = &node->next;
    }
    if (allowed != 0) {
        ct_fail(c, "chat template: unclosed block at end of template");
        return NULL;
    }
    return head;
}

/* --- AST execution -------------------------------------------------------- */

static void exec_nodes(ct_ctx *c, ct_node *n);

static void out_add(ct_ctx *c, const char *s, size_t n)
{
    if (c->failed) return;
    if (c->outlen + n + 1 > c->outcap) {
        ct_fail(c, "chat template: output does not fit (%zu bytes needed)", c->outlen + n);
        return;
    }
    if (n) memcpy(c->out + c->outlen, s, n);
    c->outlen += n;
    c->out[c->outlen] = 0;
}

static ct_val *make_loop_obj(ct_ctx *c, int i, int n, ct_val *list)
{
    ct_val *o = v_obj(c, 10);
    v_obj_set(c, o, "index", v_int(c, i + 1));
    v_obj_set(c, o, "index0", v_int(c, i));
    v_obj_set(c, o, "revindex", v_int(c, n - i));
    v_obj_set(c, o, "revindex0", v_int(c, n - i - 1));
    v_obj_set(c, o, "first", v_bool(c, i == 0));
    v_obj_set(c, o, "last", v_bool(c, i == n - 1));
    v_obj_set(c, o, "length", v_int(c, n));
    v_obj_set(c, o, "previtem", i > 0 ? list->items[i - 1] : v_undef(c));
    v_obj_set(c, o, "nextitem", i + 1 < n ? list->items[i + 1] : v_undef(c));
    return o;
}

static void exec_nodes(ct_ctx *c, ct_node *n)
{
    for (; n && !c->failed; n = n->next) {
        if (n->type == N_TEXT) {
            out_add(c, n->text, n->len);
        } else if (n->type == N_OUT) {
            int ok = 0;
            ct_val *v = eval_expr(c, n->expr, &ok);
            if (!ok) return;
            size_t len = 0;
            char *s = val_tostr(c, v, &len);
            if (c->failed) return;
            out_add(c, s, len);
        } else if (n->type == N_IF) {
            int done = 0;
            for (ct_branch *b = n->branches; b; b = b->next) {
                int ok = 0;
                ct_val *v = eval_expr(c, b->cond, &ok);
                if (!ok) return;
                if (ct_truthy(v)) {
                    exec_nodes(c, b->body);
                    done = 1;
                    break;
                }
            }
            if (!done && n->else_body) exec_nodes(c, n->else_body);
        } else if (n->type == N_FOR) {
            int ok = 0;
            ct_val *v = eval_expr(c, n->expr, &ok);
            if (!ok) return;
            if (!v || v->kind == CT_UNDEF || v->kind == CT_NULL) continue;
            if (v->kind != CT_LIST) {
                /* a string iterable is not used by chat templates; refuse so a
                 * template that means something else fails cleanly */
                ct_fail(c, "chat template: for expects a list");
                return;
            }
            int count = v->n;
            for (int i = 0; i < count && !c->failed; i++) {
                ct_scope inner;
                memset(&inner, 0, sizeof inner);
                inner.parent = c->scope;
                c->scope = &inner;
                scope_set(c, n->name, v->items[i]);
                scope_set(c, "loop", make_loop_obj(c, i, count, v));
                exec_nodes(c, n->body);
                c->scope = inner.parent;
            }
        } else if (n->type == N_SET) {
            int ok = 0;
            ct_val *v = eval_expr(c, n->expr, &ok);
            if (!ok) return;
            char *dot = strchr(n->name, '.');
            if (dot) {
                size_t rl = (size_t)(dot - n->name);
                ct_val *root = scope_lookup(c, n->name, rl);
                if (!root || root->kind != CT_OBJ) {
                    ct_fail(c, "chat template: set member on a value that is not an object");
                    return;
                }
                if (strchr(dot + 1, '.')) {
                    ct_fail(c, "chat template: nested set target is unsupported");
                    return;
                }
                v_obj_set(c, root, dot + 1, v);
            } else {
                scope_set(c, n->name, v);
            }
        } else if (n->type == N_EVAL) {
            int ok = 0;
            (void)eval_expr(c, n->expr, &ok);
            if (!ok) return;
        }
    }
}

/* --- public entry --------------------------------------------------------- */

int chat_template_render(const char *tpl, const char *system,
                         const mh_chat_msg *msgs, int n_msgs,
                         int add_generation_prompt,
                         const char *bos, const char *eos,
                         char *out, size_t outcap,
                         char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!tpl || !*tpl) {
        if (err && errcap) snprintf(err, errcap, "chat template is empty");
        return -1;
    }
    if (!out || outcap == 0) {
        if (err && errcap) snprintf(err, errcap, "chat template output buffer is empty");
        return -1;
    }
    if (n_msgs < 0) n_msgs = 0;

    ct_ctx c;
    memset(&c, 0, sizeof c);
    c.out = out;
    c.outcap = outcap;
    out[0] = 0;

    int line = 1;
    tvec tv = { 0 };
    if (lex_template(&c, tpl, &tv, &line) != 0) goto fail;

    ct_parser p;
    memset(&p, 0, sizeof p);
    p.c = &c;
    p.toks = tv.a;
    p.nt = tv.n;
    p.ip = 0;
    ct_node *root = parse_body(&p, 0);
    if (c.failed) goto fail;

    /* build the messages list */
    int sys_prepend = system && *system &&
        (n_msgs == 0 || !msgs[0].role || strcmp(msgs[0].role, "system") != 0);
    int total = n_msgs + (sys_prepend ? 1 : 0);
    ct_val *list = v_list(&c, total > 0 ? total : 1);
    for (int i = 0; i < total; i++) {
        const char *role, *content;
        if (sys_prepend && i == 0) { role = "system"; content = system; }
        else {
            int k = sys_prepend ? i - 1 : i;
            role = (msgs[k].role && *msgs[k].role) ? msgs[k].role : "user";
            content = msgs[k].content ? msgs[k].content : "";
        }
        ct_val *m = v_obj(&c, 2);
        v_obj_set(&c, m, "role", v_str(&c, role));
        v_obj_set(&c, m, "content", v_str(&c, content));
        v_list_add(&c, list, m);
    }
    ct_scope root_scope;
    memset(&root_scope, 0, sizeof root_scope);
    c.scope = &root_scope;
    scope_set(&c, "messages", list);
    scope_set(&c, "tools", v_undef(&c));
    scope_set(&c, "system", v_str(&c, system ? system : ""));
    scope_set(&c, "bos_token", v_str(&c, bos ? bos : ""));
    scope_set(&c, "eos_token", v_str(&c, eos ? eos : ""));
    scope_set(&c, "unk_token", v_str(&c, ""));
    scope_set(&c, "pad_token", v_str(&c, ""));
    scope_set(&c, "add_generation_prompt", v_bool(&c, add_generation_prompt));

    exec_nodes(&c, root);
    if (c.failed) goto fail;
    out[c.outlen] = 0;
    tv_free(&tv);
    ct_arena_free(&c.arena);
    return 0;

fail:
    tv_free(&tv);
    if (err && errcap)
        snprintf(err, errcap, "%s", c.err[0] ? c.err : "chat template failed");
    ct_arena_free(&c.arena);
    return -1;
}

/* --- self check ----------------------------------------------------------- */

static int ck_eq(const char *name, const char *got, const char *want,
                 char *err, size_t errcap)
{
    if (strcmp(got, want) == 0) return 1;
    if (err && errcap)
        snprintf(err, errcap, "chat template selftest %s: got \"%s\", wanted \"%s\"",
                 name, got, want);
    return 0;
}

int chat_template_selftest(char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    char out[1024], e[256] = { 0 };
    mh_chat_msg msgs[] = {
        { "user", "Hi" },
        { "assistant", "Hello" },
        { "user", "Bye" },
    };
    const char *t1 =
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>"
        "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}";
    if (chat_template_render(t1, "Sys", msgs, 3, 1, "<s>", "</s>", out, sizeof out,
                             e, sizeof e) != 0)
        goto fail;
    if (!ck_eq("roles-and-loop", out,
               "<system>Sys</system><user>Hi</user><assistant>Hello</assistant>"
               "<user>Bye</user><assistant>", err, errcap)) return -1;

    const char *t2 =
        "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}"
        "U:{{ m.content | strip }}{% elif m.role == 'assistant' %}"
        "A:{{ m.content }}{% else %}S:{{ m.content }}{% endif %}"
        "{% if not loop.last %}\n{% endif %}{% endfor %}{{ eos_token }}";
    if (chat_template_render(t2, NULL, msgs, 3, 0, "<bos>", "<eos>", out, sizeof out,
                             e, sizeof e) != 0)
        goto fail;
    if (!ck_eq("elif-last-trim", out,
               "<bos>U:Hi\nA:Hello\nU:Bye<eos>", err, errcap)) return -1;

    const char *t3 =
        "{%- set count = namespace(value=0) -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}"
        "{%- set count.value = count.value + 1 -%}"
        "[{{ loop.index }}/{{ loop.length }}:{{ count.value }}]"
        "{%- endif -%}"
        "{%- endfor -%}";
    if (chat_template_render(t3, NULL, msgs, 3, 0, "", "", out, sizeof out,
                             e, sizeof e) != 0)
        goto fail;
    if (!ck_eq("namespace-and-trim", out, "[1/3:1][3/3:2]", err, errcap)) return -1;

    const char *t4 =
        "{{ x | default('none') }}|{{ 'A,B' | lower | replace(',', '-') }}|"
        "{% if 'lu' in 'blue' and 2 < 3 %}yes{% else %}no{% endif %}|"
        "{{ messages | length }}";
    if (chat_template_render(t4, NULL, msgs, 3, 0, "", "", out, sizeof out,
                             e, sizeof e) != 0)
        goto fail;
    if (!ck_eq("filters-default-test", out, "none|a-b|yes|3", err, errcap)) return -1;

    const char *t5 = "{% if messages[0].content is defined and messages[0].role == 'user' %}"
                     "ok{% endif %}";
    if (chat_template_render(t5, NULL, msgs, 3, 0, "", "", out, sizeof out,
                             e, sizeof e) != 0)
        goto fail;
    if (!ck_eq("tests-and-index", out, "ok", err, errcap)) return -1;

    const char *t6 = "{% macro bad() %}x{% endmacro %}";
    if (chat_template_render(t6, NULL, msgs, 3, 0, "", "", out, sizeof out,
                             e, sizeof e) == 0) {
        if (err && errcap) snprintf(err, errcap, "unsupported macro did not fail");
        return -1;
    }
    const char *t7 = "{% if true %}no endif";
    if (chat_template_render(t7, NULL, msgs, 3, 0, "", "", out, sizeof out,
                             e, sizeof e) == 0) {
        if (err && errcap) snprintf(err, errcap, "unclosed if did not fail");
        return -1;
    }
    return 0;
fail:
    if (err && errcap && !err[0]) snprintf(err, errcap, "chat template selftest failed");
    return -1;
}
