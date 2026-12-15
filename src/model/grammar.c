/* grammar.c - GBNF and JSON-schema grammar engine. See grammar.h. */
#include "model/grammar.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G_MAX_CONF   256
#define G_MAX_DEPTH  64
#define G_MAX_WORK   16384
#define G_MAX_CODE   200000
#define G_MAX_RANGES 1024

enum {
    G_OP_CHAR = 1,
    G_OP_CLASS,
    G_OP_ANY,
    G_OP_SPLIT,
    G_OP_JMP,
    G_OP_CALL,
    G_OP_RET,
    G_OP_MATCH
};

typedef struct { uint8_t op; uint32_t a, b; } gins;
typedef struct { uint32_t lo, hi; } grange;
typedef struct { grange *r; int n; int neg; } gclass;
typedef struct { uint32_t pc; int32_t frame; } gconf;
typedef struct { int32_t ret; int32_t prev; } gframe;

typedef struct {
    gconf c[G_MAX_CONF];
    int n;
    int accept;
} gstate;

struct mh_grammar {
    gins *code;
    int ncode, capcode;
    gclass *cls;
    int ncls, capcls;
    gframe *frames;
    int nframes, capframes;
    gconf *work;
    int nwork, capwork;
    gstate cur;
    int pending_n;
    unsigned char pending[4];

    int ntok;
    char **tok_text;
    int *tok_len;
};

static void gerr(char *err, size_t cap, const char *fmt, ...)
{
    if (!err || !cap) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void *grow_array(void *p, int *cap, int need, size_t elem)
{
    if (need <= *cap) return p;
    int nc = *cap ? *cap : 64;
    while (nc < need) {
        if (nc > 1 << 24) return NULL;
        nc *= 2;
    }
    void *q = realloc(p, (size_t)nc * elem);
    if (!q) return NULL;
    *cap = nc;
    return q;
}

static char *xstrdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

/* --- dynamic string -------------------------------------------------------- */

typedef struct { char *p; size_t len, cap; } sbuf;

static int sb_addn(sbuf *b, const char *s, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        size_t c = b->cap ? b->cap : 256;
        while (c < b->len + n + 1) c *= 2;
        char *q = realloc(b->p, c);
        if (!q) return -1;
        b->p = q;
        b->cap = c;
    }
    if (n) memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

static int sb_add(sbuf *b, const char *s) { return sb_addn(b, s, strlen(s)); }

static int sb_printf(sbuf *b, const char *fmt, ...)
{
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    if ((size_t)n >= sizeof tmp) return -1;
    return sb_addn(b, tmp, (size_t)n);
}

/* --- UTF-8 ----------------------------------------------------------------- */

/* Read one UTF-8 code point. Returns 1 and advances, 0 at end, -1 on bad bytes. */
static int utf8_next(const unsigned char *s, size_t n, size_t *i, uint32_t *cp)
{
    if (*i >= n) return 0;
    const unsigned char c = s[*i];
    if (c < 0x80) { *cp = c; (*i)++; return 1; }
    int need = 0;
    uint32_t v = 0;
    if (c >= 0xC2 && c <= 0xDF) { need = 2; v = c & 0x1F; }
    else if (c >= 0xE0 && c <= 0xEF) { need = 3; v = c & 0x0F; }
    else if (c >= 0xF0 && c <= 0xF4) { need = 4; v = c & 0x07; }
    else return -1;
    if (*i + (size_t)need > n) return -1;
    for (int k = 1; k < need; k++) {
        const unsigned char d = s[*i + (size_t)k];
        if ((d & 0xC0) != 0x80) return -1;
        v = (v << 6) | (d & 0x3F);
    }
    if ((need == 3 && v < 0x800) || (need == 4 && v < 0x10000) ||
        v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return -1;
    *cp = v;
    *i += (size_t)need;
    return 1;
}

/* --- grammar bytecode ------------------------------------------------------ */

static int g_emit(mh_grammar *g, uint8_t op, uint32_t a, uint32_t b)
{
    if (g->ncode >= G_MAX_CODE) return -1;
    gins *p = grow_array(g->code, &g->capcode, g->ncode + 1, sizeof *p);
    if (!p) return -1;
    g->code = p;
    const int pc = g->ncode++;
    g->code[pc].op = op;
    g->code[pc].a = a;
    g->code[pc].b = b;
    return pc;
}

static int g_add_class(mh_grammar *g, const grange *r, int n, int neg)
{
    if (n <= 0 || n > G_MAX_RANGES) return -1;
    gclass *p = grow_array(g->cls, &g->capcls, g->ncls + 1, sizeof *p);
    if (!p) return -1;
    g->cls = p;
    gclass *c = &g->cls[g->ncls];
    c->r = malloc(sizeof(grange) * (size_t)n);
    if (!c->r) return -1;
    memcpy(c->r, r, sizeof(grange) * (size_t)n);
    c->n = n;
    c->neg = neg;
    return g->ncls++;
}

/* --- GBNF parse tree ------------------------------------------------------- */

enum { N_EMPTY, N_LIT, N_CLASS, N_ANY, N_SEQ, N_ALT, N_REP, N_REF };

typedef struct gnode {
    int kind;
    uint32_t *cps;
    int ncps;
    int cls;
    int min, max;
    char *ref;
    struct gnode **kids;
    int nkids;
} gnode;

typedef struct {
    char *name;
    gnode *ast;
} prule;

typedef struct {
    const char *s;
    size_t n, i;
    int line;
    mh_grammar *g;
    prule *rules;
    int nrules, caprules;
    char *err;
    size_t errcap;
    int failed;
    int depth;
} P;

static gnode *node_new(int kind)
{
    gnode *n = calloc(1, sizeof *n);
    if (n) n->kind = kind;
    return n;
}

static void node_free(gnode *n)
{
    if (!n) return;
    free(n->cps);
    free(n->ref);
    for (int i = 0; i < n->nkids; i++) node_free(n->kids[i]);
    free(n->kids);
    free(n);
}

static void node_add_kid(gnode *n, gnode *k)
{
    gnode **p = realloc(n->kids, sizeof(gnode *) * (size_t)(n->nkids + 1));
    if (!p) { node_free(k); return; }
    n->kids = p;
    n->kids[n->nkids++] = k;
}

static void pfail(P *p, const char *msg)
{
    if (p->failed) return;
    p->failed = 1;
    gerr(p->err, p->errcap, "grammar line %d: %s", p->line, msg);
}

static void skip_ws(P *p)
{
    for (;;) {
        while (p->i < p->n) {
            char c = p->s[p->i];
            if (c == ' ' || c == '\t' || c == '\r') p->i++;
            else if (c == '\n') { p->i++; p->line++; }
            else if (c == '#') {
                while (p->i < p->n && p->s[p->i] != '\n') p->i++;
            } else break;
        }
        break;
    }
}

static int is_id_start(int c) { return isalpha((unsigned char)c) || c == '_'; }
static int is_id_char(int c) { return isalnum((unsigned char)c) || c == '_' || c == '-'; }

static int read_ident(P *p, char *out, size_t cap)
{
    size_t o = 0;
    if (p->i >= p->n || !is_id_start(p->s[p->i])) return 0;
    while (p->i < p->n && is_id_char(p->s[p->i])) {
        if (o + 1 < cap) out[o++] = p->s[p->i];
        p->i++;
    }
    out[o] = 0;
    return 1;
}

/* Look ahead past spaces to see if a new rule definition starts here. */
static int at_rule_start(P *p)
{
    size_t save = p->i;
    int line = p->line;
    skip_ws(p);
    char name[128];
    int ok = 0;
    if (read_ident(p, name, sizeof name)) {
        while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t')) p->i++;
        if (p->i + 3 <= p->n && memcmp(p->s + p->i, "::=", 3) == 0) ok = 1;
    }
    p->i = save;
    p->line = line;
    return ok;
}

static int hexval(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int read_hex(P *p, int digits, uint32_t *out)
{
    uint32_t v = 0;
    for (int k = 0; k < digits; k++) {
        if (p->i >= p->n) return 0;
        int h = hexval((unsigned char)p->s[p->i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
        p->i++;
    }
    *out = v;
    return 1;
}

/* Read one character or escape for a literal or class. Returns 1 and cp. */
static int read_cp_escaped(P *p, uint32_t *out)
{
    if (p->i >= p->n) return 0;
    unsigned char c = (unsigned char)p->s[p->i];
    if (c == '\\') {
        p->i++;
        if (p->i >= p->n) return 0;
        char e = p->s[p->i++];
        switch (e) {
        case 'n': *out = '\n'; return 1;
        case 'r': *out = '\r'; return 1;
        case 't': *out = '\t'; return 1;
        case 'b': *out = '\b'; return 1;
        case 'f': *out = '\f'; return 1;
        case '\\': *out = '\\'; return 1;
        case '"': *out = '"'; return 1;
        case '\'': *out = '\''; return 1;
        case '[': *out = '['; return 1;
        case ']': *out = ']'; return 1;
        case '-': *out = '-'; return 1;
        case 'x': {
            uint32_t v;
            if (!read_hex(p, 2, &v)) return 0;
            *out = v;
            return 1;
        }
        case 'u': {
            uint32_t v;
            if (!read_hex(p, 4, &v)) return 0;
            *out = v;
            return 1;
        }
        case 'U': {
            uint32_t v;
            if (!read_hex(p, 8, &v)) return 0;
            *out = v;
            return 1;
        }
        default: *out = (uint32_t)(unsigned char)e; return 1;
        }
    }
    if (c == '\n') return 0;
    size_t pos = p->i;
    uint32_t cp;
    int r = utf8_next((const unsigned char *)p->s, p->n, &pos, &cp);
    if (r <= 0) return 0;
    p->i = pos;
    *out = cp;
    return 1;
}

static gnode *parse_alt(P *p);

static gnode *parse_literal(P *p)
{
    p->i++; /* opening quote */
    uint32_t *cps = NULL;
    int n = 0, cap = 0;
    gnode *node = node_new(N_LIT);
    if (!node) { pfail(p, "out of memory"); return NULL; }
    while (p->i < p->n) {
        if (p->s[p->i] == '"') { p->i++; break; }
        uint32_t cp;
        if (!read_cp_escaped(p, &cp)) {
            pfail(p, "bad escape in string literal");
            node_free(node);
            free(cps);
            return NULL;
        }
        uint32_t *np = grow_array(cps, &cap, n + 1, sizeof *np);
        if (!np) { pfail(p, "out of memory"); node_free(node); free(cps); return NULL; }
        cps = np;
        cps[n++] = cp;
    }
    node->cps = cps;
    node->ncps = n;
    return node;
}

static gnode *parse_class(P *p)
{
    p->i++; /* [ */
    int neg = 0;
    if (p->i < p->n && p->s[p->i] == '^') { neg = 1; p->i++; }
    grange *rs = NULL;
    int n = 0, cap = 0;
    while (p->i < p->n && p->s[p->i] != ']') {
        uint32_t a;
        if (!read_cp_escaped(p, &a)) {
            pfail(p, "bad character class");
            free(rs);
            return NULL;
        }
        uint32_t b = a;
        if (p->i + 1 < p->n && p->s[p->i] == '-' && p->s[p->i + 1] != ']') {
            p->i++;
            if (!read_cp_escaped(p, &b)) {
                pfail(p, "bad range in character class");
                free(rs);
                return NULL;
            }
        }
        if (a > b) { uint32_t t = a; a = b; b = t; }
        grange *nr = grow_array(rs, &cap, n + 1, sizeof *nr);
        if (!nr) { pfail(p, "out of memory"); free(rs); return NULL; }
        rs = nr;
        rs[n].lo = a;
        rs[n].hi = b;
        n++;
    }
    if (p->i >= p->n || p->s[p->i] != ']') {
        pfail(p, "unterminated character class");
        free(rs);
        return NULL;
    }
    p->i++;
    int ci = g_add_class(p->g, rs, n, neg);
    free(rs);
    if (ci < 0) { pfail(p, "bad or too large character class"); return NULL; }
    gnode *node = node_new(N_CLASS);
    if (!node) { pfail(p, "out of memory"); return NULL; }
    node->cls = ci;
    return node;
}

static gnode *parse_primary(P *p)
{
    if (p->failed) return NULL;
    if (++p->depth > 128) { pfail(p, "grammar nested too deeply"); p->depth--; return NULL; }
    gnode *node = NULL;
    if (p->i >= p->n) {
        pfail(p, "unexpected end of grammar");
    } else if (p->s[p->i] == '(') {
        p->i++;
        node = parse_alt(p);
        skip_ws(p);
        if (!p->failed) {
            if (p->i < p->n && p->s[p->i] == ')') p->i++;
            else { pfail(p, "missing ')'"); node_free(node); node = NULL; }
        }
    } else if (p->s[p->i] == '"') {
        node = parse_literal(p);
    } else if (p->s[p->i] == '[') {
        node = parse_class(p);
    } else if (p->s[p->i] == '.') {
        p->i++;
        node = node_new(N_ANY);
    } else if (is_id_start((unsigned char)p->s[p->i])) {
        char name[128];
        read_ident(p, name, sizeof name);
        node = node_new(N_REF);
        if (node) node->ref = xstrdup(name);
    } else {
        pfail(p, "unexpected character in rule");
    }
    p->depth--;
    return node;
}

static gnode *parse_postfix(P *p)
{
    gnode *n = parse_primary(p);
    while (n && !p->failed && p->i < p->n) {
        char c = p->s[p->i];
        int min = -1, max = -1;
        if (c == '*') { min = 0; max = -1; p->i++; }
        else if (c == '+') { min = 1; max = -1; p->i++; }
        else if (c == '?') { min = 0; max = 1; p->i++; }
        else if (c == '{') {
            size_t save = p->i;
            p->i++;
            int a = 0, b = -1, got = 0, comma = 0;
            while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) {
                a = a * 10 + (p->s[p->i++] - '0');
                got = 1;
                if (a > 1000) { pfail(p, "repetition too large"); break; }
            }
            if (p->i < p->n && p->s[p->i] == ',') { comma = 1; p->i++; }
            if (p->i < p->n && isdigit((unsigned char)p->s[p->i])) {
                b = 0;
                while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) {
                    b = b * 10 + (p->s[p->i++] - '0');
                    if (b > 1000) { pfail(p, "repetition too large"); break; }
                }
            }
            if (p->failed || p->i >= p->n || p->s[p->i] != '}') {
                p->i = save;
                break;
            }
            p->i++;
            if (!got && !comma) { pfail(p, "bad repetition"); }
            if (got && !comma) { min = a; max = a; }
            else if (got && comma) { min = a; max = b; }
            else { min = 0; max = b; }
            if (max >= 0 && min > max) pfail(p, "repetition min is over max");
            if (max > 1000) pfail(p, "repetition too large");
        } else break;
        if (min < 0) break;
        gnode *rep = node_new(N_REP);
        if (!rep) { pfail(p, "out of memory"); node_free(n); return NULL; }
        rep->min = min;
        rep->max = max;
        node_add_kid(rep, n);
        n = rep;
    }
    return n;
}

static gnode *parse_concat(P *p)
{
    gnode *seq = node_new(N_SEQ);
    if (!seq) { pfail(p, "out of memory"); return NULL; }
    for (;;) {
        skip_ws(p);
        if (p->failed || p->i >= p->n) break;
        char c = p->s[p->i];
        if (c == '|' || c == ')' || c == ';') break;
        if (at_rule_start(p)) break;
        if (!(c == '(' || c == '"' || c == '[' || c == '.' ||
              is_id_start((unsigned char)c))) break;
        gnode *item = parse_postfix(p);
        if (!item) { p->failed = 1; node_free(seq); return NULL; }
        node_add_kid(seq, item);
    }
    if (p->failed) { node_free(seq); return NULL; }
    if (seq->nkids == 0) { node_free(seq); return node_new(N_EMPTY); }
    if (seq->nkids == 1) {
        gnode *one = seq->kids[0];
        free(seq->kids);
        free(seq);
        return one;
    }
    return seq;
}

static gnode *parse_alt(P *p)
{
    gnode *left = parse_concat(p);
    while (left && !p->failed) {
        skip_ws(p);
        if (p->i >= p->n || p->s[p->i] != '|') break;
        p->i++;
        gnode *right = parse_concat(p);
        if (!right) { node_free(left); return NULL; }
        gnode *alt = node_new(N_ALT);
        if (!alt) { pfail(p, "out of memory"); node_free(left); node_free(right); return NULL; }
        node_add_kid(alt, left);
        node_add_kid(alt, right);
        left = alt;
    }
    return left;
}

static int rule_find(const P *p, const char *name)
{
    for (int i = 0; i < p->nrules; i++)
        if (strcmp(p->rules[i].name, name) == 0) return i;
    return -1;
}

static void p_free(P *p)
{
    for (int i = 0; i < p->nrules; i++) {
        free(p->rules[i].name);
        node_free(p->rules[i].ast);
    }
    free(p->rules);
}

static int parse_gbnf_doc(P *p)
{
    for (;;) {
        skip_ws(p);
        while (p->i < p->n && p->s[p->i] == ';') { p->i++; skip_ws(p); }
        if (p->i >= p->n) break;
        char name[128];
        if (!read_ident(p, name, sizeof name)) {
            pfail(p, "expected rule name");
            return -1;
        }
        while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t')) p->i++;
        if (p->i + 3 > p->n || memcmp(p->s + p->i, "::=", 3) != 0) {
            pfail(p, "expected ::=");
            return -1;
        }
        p->i += 3;
        if (rule_find(p, name) >= 0) {
            pfail(p, "duplicate rule name");
            return -1;
        }
        gnode *ast = parse_alt(p);
        if (!ast || p->failed) { node_free(ast); return -1; }
        prule *nr = grow_array(p->rules, &p->caprules, p->nrules + 1, sizeof *nr);
        if (!nr) { pfail(p, "out of memory"); node_free(ast); return -1; }
        p->rules = nr;
        p->rules[p->nrules].name = xstrdup(name);
        p->rules[p->nrules].ast = ast;
        p->nrules++;
        if (p->i < p->n && p->s[p->i] == ';') p->i++;
    }
    return p->failed ? -1 : 0;
}

/* --- compile parse tree to bytecode ---------------------------------------- */

typedef struct { int pc; uint8_t field; } gpatch;
typedef struct { int start; gpatch *outs; int nouts, ncap; } gfrag;

typedef struct {
    P *p;
    mh_grammar *g;
    int failed;
    int *entry;
    struct { int pc; char *name; } *calls;
    int ncalls, capcalls;
    char *err;
    size_t errcap;
} C;

static int frag_add_out(gfrag *f, int pc, uint8_t field)
{
    gpatch *p = grow_array(f->outs, &f->ncap, f->nouts + 1, sizeof *p);
    if (!p) return -1;
    f->outs = p;
    f->outs[f->nouts].pc = pc;
    f->outs[f->nouts].field = field;
    f->nouts++;
    return 0;
}

static void frag_patch(C *c, gfrag *f, int target)
{
    for (int i = 0; i < f->nouts; i++) {
        gins *in = &c->g->code[f->outs[i].pc];
        if (f->outs[i].field == 0) in->a = (uint32_t)target;
        else in->b = (uint32_t)target;
    }
    free(f->outs);
    f->outs = NULL;
    f->nouts = 0;
    f->ncap = 0;
}

/* Concatenate a then b. a may be unset (has_a = 0). */
static int frag_cat(C *c, gfrag *a, int *has_a, gfrag b)
{
    if (!*has_a) {
        *a = b;
        *has_a = 1;
        return 0;
    }
    frag_patch(c, a, b.start);
    a->outs = b.outs;
    a->nouts = b.nouts;
    a->ncap = b.ncap;
    return 0;
}

static gfrag compile_node(C *c, gnode *n);

static gfrag compile_empty(C *c)
{
    int pc = g_emit(c->g, G_OP_JMP, 0, 0);
    if (pc < 0) { c->failed = 1; gfrag z = { -1, NULL, 0, 0 }; return z; }
    gfrag f = { pc, NULL, 0, 0 };
    frag_add_out(&f, pc, 0);
    return f;
}

static gfrag compile_repeat(C *c, gnode *n)
{
    gnode *child = n->kids[0];
    const int min = n->min, max = n->max;
    gfrag res = { -1, NULL, 0, 0 };
    int have = 0;
    if (max == 0) return compile_empty(c);

    for (int i = 0; i < min; i++) {
        gfrag b = compile_node(c, child);
        if (c->failed) return (gfrag){ -1, NULL, 0, 0 };
        frag_cat(c, &res, &have, b);
    }

    if (max < 0) {
        /* star: split -> child -> jmp back, exit falls through after jmp */
        int sp = g_emit(c->g, G_OP_SPLIT, 0, 0);
        if (sp < 0) { c->failed = 1; }
        if (!c->failed) {
            gfrag body = compile_node(c, child);
            if (c->failed) return (gfrag){ -1, NULL, 0, 0 };
            int jp = g_emit(c->g, G_OP_JMP, (uint32_t)sp, 0);
            if (jp < 0) c->failed = 1;
            if (body.nouts) frag_patch(c, &body, jp >= 0 ? jp : sp);
            /* if body has no explicit outs it falls through into the jmp.
             * The exit branch is the next instruction after the jmp, so it is
             * a natural fall-through too; only the split's a branch needs set. */
            if (!c->failed) {
                c->g->code[sp].a = (uint32_t)body.start;
                c->g->code[sp].b = (uint32_t)c->g->ncode;
            }
            gfrag star = { sp, NULL, 0, 0 };
            if (!have) { res = star; have = 1; }
            else {
                /* patch previous fragment's holes to the split; the star exits
                 * naturally to the next emitted instruction */
                frag_patch(c, &res, sp);
                res.nouts = 0; res.ncap = 0;
                res.outs = NULL;
            }
        }
    } else {
        const int rem = max - min;
        for (int i = 0; i < rem; i++) {
            int sp = g_emit(c->g, G_OP_SPLIT, 0, 0);
            if (sp < 0) { c->failed = 1; break; }
            gfrag body = compile_node(c, child);
            if (c->failed) break;
            int after = c->g->ncode;
            if (body.nouts) frag_patch(c, &body, after);
            c->g->code[sp].a = (uint32_t)body.start;
            c->g->code[sp].b = (uint32_t)after;
            gfrag opt = { sp, NULL, 0, 0 };
            frag_cat(c, &res, &have, opt);
        }
    }
    if (c->failed || !have) {
        if (!c->failed) return compile_empty(c);
        return (gfrag){ -1, NULL, 0, 0 };
    }
    return res;
}

static gfrag compile_node(C *c, gnode *n)
{
    if (c->failed) return (gfrag){ -1, NULL, 0, 0 };
    switch (n->kind) {
    case N_EMPTY:
        return compile_empty(c);
    case N_LIT: {
        if (n->ncps == 0) return compile_empty(c);
        int start = -1;
        for (int i = 0; i < n->ncps; i++) {
            int pc = g_emit(c->g, G_OP_CHAR, n->cps[i], 0);
            if (pc < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
            if (start < 0) start = pc;
        }
        /* every fragment carries an explicit continuation hole so an
         * alternative or a repetition can patch it without falling into the
         * next branch's instructions */
        int jp = g_emit(c->g, G_OP_JMP, 0, 0);
        if (jp < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
        gfrag f = { start, NULL, 0, 0 };
        if (frag_add_out(&f, jp, 0) != 0) { c->failed = 1; free(f.outs); return (gfrag){ -1, NULL, 0, 0 }; }
        return f;
    }
    case N_CLASS: {
        int pc = g_emit(c->g, G_OP_CLASS, (uint32_t)n->cls, 0);
        int jp = g_emit(c->g, G_OP_JMP, 0, 0);
        if (pc < 0 || jp < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
        gfrag f = { pc, NULL, 0, 0 };
        if (frag_add_out(&f, jp, 0) != 0) { c->failed = 1; free(f.outs); return (gfrag){ -1, NULL, 0, 0 }; }
        return f;
    }
    case N_ANY: {
        int pc = g_emit(c->g, G_OP_ANY, 0, 0);
        int jp = g_emit(c->g, G_OP_JMP, 0, 0);
        if (pc < 0 || jp < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
        gfrag f = { pc, NULL, 0, 0 };
        if (frag_add_out(&f, jp, 0) != 0) { c->failed = 1; free(f.outs); return (gfrag){ -1, NULL, 0, 0 }; }
        return f;
    }
    case N_REF: {
        int pc = g_emit(c->g, G_OP_CALL, 0, 0);
        int jp = g_emit(c->g, G_OP_JMP, 0, 0);
        if (pc < 0 || jp < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
        if (n->ref) {
            char *nm = xstrdup(n->ref);
            if (!nm) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
            c->calls = grow_array(c->calls, &c->capcalls, c->ncalls + 1, sizeof *c->calls);
            if (!c->calls) { free(nm); c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
            c->calls[c->ncalls].pc = pc;
            c->calls[c->ncalls].name = nm;
            c->ncalls++;
        }
        gfrag f = { pc, NULL, 0, 0 };
        if (frag_add_out(&f, jp, 0) != 0) { c->failed = 1; free(f.outs); return (gfrag){ -1, NULL, 0, 0 }; }
        return f;
    }
    case N_SEQ: {
        gfrag res = { -1, NULL, 0, 0 };
        int have = 0;
        for (int i = 0; i < n->nkids; i++) {
            gfrag b = compile_node(c, n->kids[i]);
            if (c->failed) return (gfrag){ -1, NULL, 0, 0 };
            frag_cat(c, &res, &have, b);
        }
        if (!have) return compile_empty(c);
        return res;
    }
    case N_ALT: {
        gnode *a = n->kids[0], *b = n->kids[1];
        int sp = g_emit(c->g, G_OP_SPLIT, 0, 0);
        if (sp < 0) { c->failed = 1; return (gfrag){ -1, NULL, 0, 0 }; }
        gfrag fa = compile_node(c, a);
        gfrag fb = compile_node(c, b);
        if (c->failed) {
            free(fa.outs); free(fb.outs);
            return (gfrag){ -1, NULL, 0, 0 };
        }
        c->g->code[sp].a = (uint32_t)fa.start;
        c->g->code[sp].b = (uint32_t)fb.start;
        gfrag out = { sp, NULL, 0, 0 };
        for (int i = 0; i < fa.nouts; i++)
            if (frag_add_out(&out, fa.outs[i].pc, fa.outs[i].field) != 0) c->failed = 1;
        for (int i = 0; i < fb.nouts; i++)
            if (frag_add_out(&out, fb.outs[i].pc, fb.outs[i].field) != 0) c->failed = 1;
        free(fa.outs);
        free(fb.outs);
        return out;
    }
    case N_REP:
        return compile_repeat(c, n);
    default:
        c->failed = 1;
        return (gfrag){ -1, NULL, 0, 0 };
    }
}

static int compile_rules(C *c, const char *root_name, char *err, size_t errcap)
{
    P *p = c->p;
    int root = -1;
    if (root_name && *root_name) root = rule_find(p, root_name);
    if (root < 0) root = rule_find(p, "root");
    if (root < 0 && p->nrules > 0) root = 0;
    if (root < 0) { gerr(err, errcap, "grammar has no rules"); return -1; }

    c->entry = malloc(sizeof(int) * (size_t)p->nrules);
    if (!c->entry) { gerr(err, errcap, "out of memory"); return -1; }

    /* wrapper at pc 0: call root, then match */
    int call0 = g_emit(c->g, G_OP_CALL, 0, 0);
    int match0 = g_emit(c->g, G_OP_MATCH, 0, 0);
    if (call0 < 0 || match0 < 0) { gerr(err, errcap, "grammar too large"); return -1; }
    c->calls = grow_array(c->calls, &c->capcalls, c->ncalls + 1, sizeof *c->calls);
    if (!c->calls) { gerr(err, errcap, "out of memory"); return -1; }
    c->calls[c->ncalls].pc = call0;
    c->calls[c->ncalls].name = xstrdup(p->rules[root].name);
    c->ncalls++;

    for (int i = 0; i < p->nrules; i++) {
        c->entry[i] = c->g->ncode;
        gfrag f = compile_node(c, p->rules[i].ast);
        if (c->failed) { gerr(err, errcap, "grammar too large or too complex"); return -1; }
        int ret = g_emit(c->g, G_OP_RET, 0, 0);
        if (ret < 0) { gerr(err, errcap, "grammar too large"); return -1; }
        if (f.nouts) frag_patch(c, &f, ret);
        free(f.outs);
    }
    for (int i = 0; i < c->ncalls; i++) {
        int idx = rule_find(p, c->calls[i].name);
        if (idx < 0) {
            gerr(err, errcap, "unknown rule %s", c->calls[i].name);
            return -1;
        }
        c->g->code[c->calls[i].pc].a = (uint32_t)c->entry[idx];
    }
    return 0;
}

/* --- runtime simulation ---------------------------------------------------- */

static int g_push_cp(gstate *st, uint32_t pc, int32_t frame)
{
    for (int i = 0; i < st->n; i++)
        if (st->c[i].pc == pc && st->c[i].frame == frame) return 0;
    if (st->n >= G_MAX_CONF) return -1;
    st->c[st->n].pc = pc;
    st->c[st->n].frame = frame;
    st->n++;
    return 0;
}

static int g_work_has(const mh_grammar *g, int n, uint32_t pc, int32_t frame)
{
    for (int i = 0; i < n; i++)
        if (g->work[i].pc == pc && g->work[i].frame == frame) return 1;
    return 0;
}

static int g_work_push(mh_grammar *g, int *n, uint32_t pc, int32_t frame)
{
    if (g_work_has(g, *n, pc, frame)) return 0;
    if (*n >= G_MAX_WORK) return -1;
    gconf *p = grow_array(g->work, &g->capwork, *n + 1, sizeof *p);
    if (!p) return -1;
    g->work = p;
    g->work[*n].pc = pc;
    g->work[*n].frame = frame;
    (*n)++;
    return 0;
}

/* epsilon closure of seed configurations into dst. Frames may grow. */
static int g_closure(mh_grammar *g, const gconf *seeds, int nseeds, gstate *dst)
{
    dst->n = 0;
    dst->accept = 0;
    g->nwork = 0;
    int wn = 0;
    for (int i = 0; i < nseeds; i++)
        if (g_work_push(g, &wn, seeds[i].pc, seeds[i].frame) != 0) return -1;
    for (int head = 0; head < wn; head++) {
        const uint32_t pc = g->work[head].pc;
        const int32_t frame = g->work[head].frame;
        if (pc >= (uint32_t)g->ncode) return -1;
        const gins *in = &g->code[pc];
        switch (in->op) {
        case G_OP_SPLIT:
            if (g_work_push(g, &wn, in->a, frame) != 0 ||
                g_work_push(g, &wn, in->b, frame) != 0) return -1;
            break;
        case G_OP_JMP:
            if (g_work_push(g, &wn, in->a, frame) != 0) return -1;
            break;
        case G_OP_CALL: {
            int depth = 0;
            for (int32_t f = frame; f >= 0; f = g->frames[f].prev) {
                if (++depth >= G_MAX_DEPTH) return -1;
            }
            gframe *fp = grow_array(g->frames, &g->capframes, g->nframes + 1, sizeof *fp);
            if (!fp) return -1;
            g->frames = fp;
            const int32_t nf = g->nframes++;
            g->frames[nf].ret = (int32_t)(pc + 1);
            g->frames[nf].prev = frame;
            if (g_work_push(g, &wn, in->a, nf) != 0) return -1;
            break;
        }
        case G_OP_RET:
            if (frame < 0) break;
            if (frame >= g->nframes) return -1;
            if (g_work_push(g, &wn, (uint32_t)g->frames[frame].ret,
                            g->frames[frame].prev) != 0) return -1;
            break;
        case G_OP_CHAR:
        case G_OP_CLASS:
        case G_OP_ANY:
            if (g_push_cp(dst, pc, frame) != 0) return -1;
            break;
        case G_OP_MATCH:
            dst->accept = 1;
            break;
        default:
            return -1;
        }
    }
    return 0;
}

static int class_match(const mh_grammar *g, int ci, uint32_t cp)
{
    const gclass *c = &g->cls[ci];
    int hit = 0;
    for (int i = 0; i < c->n; i++) {
        if (cp >= c->r[i].lo && cp <= c->r[i].hi) { hit = 1; break; }
    }
    return c->neg ? !hit : hit;
}

static int ins_match(const mh_grammar *g, const gins *in, uint32_t cp)
{
    switch (in->op) {
    case G_OP_CHAR:  return cp == in->a;
    case G_OP_CLASS: return class_match(g, (int)in->a, cp);
    case G_OP_ANY:   return 1;
    default: return 0;
    }
}

/* consume one code point from src into dst */
static int g_step_cp(mh_grammar *g, const gstate *src, uint32_t cp, gstate *dst)
{
    gconf seeds[G_MAX_CONF];
    int ns = 0;
    for (int i = 0; i < src->n; i++) {
        const gins *in = &g->code[src->c[i].pc];
        if (ins_match(g, in, cp)) {
            if (ns >= G_MAX_CONF) return -1;
            seeds[ns].pc = src->c[i].pc + 1;
            seeds[ns].frame = src->c[i].frame;
            ns++;
        }
    }
    if (ns == 0) return -1;
    if (g_closure(g, seeds, ns, dst) != 0) return -1;
    if (dst->n == 0 && !dst->accept) return -1;
    return 0;
}

/* Decode and feed pending + text. On success dst is the new state and the
 * trailing incomplete UTF-8 bytes (if any) are written to pend/out_pn. */
static int g_feed(mh_grammar *g, const gstate *src, const unsigned char *pending,
                  int pn, const char *text, size_t len, gstate *dst,
                  unsigned char *out_pending, int *out_pn)
{
    if (pn < 0 || pn > 3) return -1;
    if (len > 1000) return -1;
    unsigned char buf[1008];
    if ((size_t)pn + len > sizeof buf) return -1;
    if (pn) memcpy(buf, pending, (size_t)pn);
    if (len) memcpy(buf + pn, text, len);
    const size_t nb = (size_t)pn + len;
    if (nb == 0) {
        *dst = *src;
        if (out_pn) *out_pn = 0;
        return 0;
    }
    gstate a = *src;
    gstate b;
    size_t i = 0;
    while (i < nb) {
        const unsigned char c = buf[i];
        int need = 0;
        uint32_t cp = 0;
        if (c < 0x80) { need = 1; cp = c; }
        else if (c >= 0xC2 && c <= 0xDF) { need = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { need = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { need = 4; cp = c & 0x07; }
        else return -1;

        size_t avail = nb - i;
        if (avail < (size_t)need) {
            /* validate the available prefix bytes */
            for (size_t k = 1; k < avail; k++) {
                const unsigned char d = buf[i + k];
                if ((d & 0xC0) != 0x80) return -1;
                if (k == 1) {
                    if (c == 0xE0 && (d < 0xA0 || d > 0xBF)) return -1;
                    if (c == 0xED && (d < 0x80 || d > 0x9F)) return -1;
                    if (c == 0xF0 && (d < 0x90 || d > 0xBF)) return -1;
                    if (c == 0xF4 && (d < 0x80 || d > 0x8F)) return -1;
                }
            }
            /* a token ending mid-codepoint is valid only when a consuming
             * path exists to receive the rest */
            if (a.n == 0) return -1;
            if (out_pending) memcpy(out_pending, buf + i, avail);
            if (out_pn) *out_pn = (int)avail;
            *dst = a;
            return 0;
        }
        for (int k = 1; k < need; k++) {
            const unsigned char d = buf[i + (size_t)k];
            if ((d & 0xC0) != 0x80) return -1;
            if (k == 1) {
                if (c == 0xE0 && (d < 0xA0 || d > 0xBF)) return -1;
                if (c == 0xED && (d < 0x80 || d > 0x9F)) return -1;
                if (c == 0xF0 && (d < 0x90 || d > 0xBF)) return -1;
                if (c == 0xF4 && (d < 0x80 || d > 0x8F)) return -1;
            }
            cp = (cp << 6) | (d & 0x3F);
        }
        if ((need == 3 && cp < 0x800) || (need == 4 && cp < 0x10000) ||
            cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return -1;
        if (g_step_cp(g, &a, cp, &b) != 0) return -1;
        a = b;
        i += (size_t)need;
    }
    if (out_pn) *out_pn = 0;
    *dst = a;
    return 0;
}

static void g_compact_frames(mh_grammar *g)
{
    if (g->nframes <= 65536) return;
    int *map = malloc(sizeof(int) * (size_t)g->nframes);
    if (!map) return;
    for (int i = 0; i < g->nframes; i++) map[i] = -1;
    gframe *nf = NULL;
    int cap = 0;
    int *queue = malloc(sizeof(int) * (size_t)g->nframes);
    if (!nf || !queue) { free(map); free(queue); free(nf); return; }
    int qn = 0;
    for (int i = 0; i < g->cur.n; i++) {
        int f = g->cur.c[i].frame;
        if (f >= 0 && map[f] < 0) { map[f] = qn++; queue[qn - 1] = f; }
    }
    for (int h = 0; h < qn; h++) {
        const int old = queue[h];
        const int prev = g->frames[old].prev;
        if (prev >= 0 && map[prev] < 0) { map[prev] = qn++; queue[qn - 1] = prev; }
    }
    gframe *np = grow_array(nf, &cap, qn > 0 ? qn : 1, sizeof *np);
    if (!np) { free(map); free(queue); free(nf); return; }
    nf = np;
    for (int i = 0; i < qn; i++) {
        const int old = queue[i];
        const int prev = g->frames[old].prev;
        nf[map[old]].ret = g->frames[old].ret;
        nf[map[old]].prev = prev >= 0 ? map[prev] : -1;
    }
    for (int i = 0; i < g->cur.n; i++) {
        const int f = g->cur.c[i].frame;
        g->cur.c[i].frame = f >= 0 ? map[f] : -1;
    }
    free(g->frames);
    g->frames = nf;
    g->nframes = qn;
    g->capframes = cap;
    free(queue);
    free(map);
}

static void g_init_state(mh_grammar *g, char *err, size_t errcap)
{
    gconf seed = { 0, -1 };
    g->nframes = 0;
    g->pending_n = 0;
    if (g_closure(g, &seed, 1, &g->cur) != 0)
        gerr(err, errcap, "grammar start state failed");
}

/* --- public grammar API ---------------------------------------------------- */

static void g_free_fields(mh_grammar *g)
{
    free(g->code);
    for (int i = 0; i < g->ncls; i++) free(g->cls[i].r);
    free(g->cls);
    free(g->frames);
    free(g->work);
    if (g->tok_text) {
        for (int i = 0; i < g->ntok; i++) free(g->tok_text[i]);
        free(g->tok_text);
    }
    free(g->tok_len);
}

mh_grammar *mh_grammar_parse_gbnf(const char *src, const char *root,
                                  char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!src) { gerr(err, errcap, "no grammar source"); return NULL; }
    mh_grammar *g = calloc(1, sizeof *g);
    if (!g) { gerr(err, errcap, "out of memory"); return NULL; }
    P p;
    memset(&p, 0, sizeof p);
    p.s = src;
    p.n = strlen(src);
    p.line = 1;
    p.g = g;
    p.err = err;
    p.errcap = errcap;
    if (parse_gbnf_doc(&p) != 0) {
        p_free(&p);
        g_free_fields(g);
        free(g);
        return NULL;
    }
    C c;
    memset(&c, 0, sizeof c);
    c.p = &p;
    c.g = g;
    c.err = err;
    c.errcap = errcap;
    int rc = compile_rules(&c, root, err, errcap);
    for (int i = 0; i < c.ncalls; i++) free(c.calls[i].name);
    free(c.calls);
    free(c.entry);
    p_free(&p);
    if (rc != 0) {
        g_free_fields(g);
        free(g);
        return NULL;
    }
    g_init_state(g, err, errcap);
    if (err && *err) {
        g_free_fields(g);
        free(g);
        return NULL;
    }
    return g;
}

void mh_grammar_free(mh_grammar *g)
{
    if (!g) return;
    g_free_fields(g);
    free(g);
}

void mh_grammar_reset(mh_grammar *g)
{
    if (!g) return;
    g->nframes = 0;
    g_init_state(g, NULL, 0);
}

int mh_grammar_attach_tokens(mh_grammar *g, int n_vocab,
                             mh_grammar_token_fn fn, void *ud,
                             char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!g || n_vocab <= 0) { gerr(err, errcap, "bad grammar or vocabulary size"); return -1; }
    if (g->tok_text) {
        for (int i = 0; i < g->ntok; i++) free(g->tok_text[i]);
        free(g->tok_text);
        free(g->tok_len);
        g->tok_text = NULL;
        g->tok_len = NULL;
        g->ntok = 0;
    }
    if (!fn) { gerr(err, errcap, "no token text callback"); return -1; }
    char **tx = calloc((size_t)n_vocab, sizeof *tx);
    int *ln = calloc((size_t)n_vocab, sizeof *ln);
    if (!tx || !ln) { free(tx); free(ln); gerr(err, errcap, "out of memory"); return -1; }
    char buf[1024];
    for (int i = 0; i < n_vocab; i++) {
        int n = fn(ud, i, buf, sizeof buf);
        if (n < 0 || n > (int)sizeof buf) { n = 0; }
        tx[i] = malloc((size_t)n + 1);
        if (!tx[i]) {
            for (int k = 0; k < i; k++) free(tx[k]);
            free(tx); free(ln);
            gerr(err, errcap, "out of memory");
            return -1;
        }
        if (n) memcpy(tx[i], buf, (size_t)n);
        tx[i][n] = 0;
        ln[i] = n;
    }
    g->tok_text = tx;
    g->tok_len = ln;
    g->ntok = n_vocab;
    return 0;
}

int mh_grammar_attached(const mh_grammar *g)
{
    return g && g->tok_text != NULL;
}

int mh_grammar_accepts_eos(const mh_grammar *g)
{
    return g && g->cur.accept && g->pending_n == 0;
}

int mh_grammar_advance_text(mh_grammar *g, const char *text, size_t len)
{
    if (!g) return -1;
    if (!text) len = 0;
    const int saved = g->nframes;
    gstate dst;
    unsigned char pend[4];
    int pn = 0;
    int rc = g_feed(g, &g->cur, g->pending, g->pending_n,
                    text ? text : "", len, &dst, pend, &pn);
    if (rc != 0) {
        g->nframes = saved;
        return -1;
    }
    g->cur = dst;
    if (pn) memcpy(g->pending, pend, (size_t)pn);
    g->pending_n = pn;
    g_compact_frames(g);
    return 0;
}

int mh_grammar_advance_token(mh_grammar *g, int token_id)
{
    if (!g || !g->tok_text || token_id < 0 || token_id >= g->ntok) return -1;
    if (g->tok_len[token_id] <= 0) return -1;
    return mh_grammar_advance_text(g, g->tok_text[token_id], (size_t)g->tok_len[token_id]);
}

int mh_grammar_filter(mh_grammar *g, float *logits, int n_vocab,
                      int eos_id, int allow_eos)
{
    if (!g || !g->tok_text || !logits || n_vocab <= 0) return -1;
    const int saved = g->nframes;
    int allowed = 0;
    gstate dst;
    unsigned char pend[4];
    int pn = 0;
    for (int id = 0; id < n_vocab; id++) {
        int ok = 0;
        if (id == eos_id) {
            ok = allow_eos && g->cur.accept && g->pending_n == 0;
        } else if (g->tok_len[id] > 0) {
            g->nframes = saved;
            pn = 0;
            if (g_feed(g, &g->cur, g->pending, g->pending_n,
                       g->tok_text[id], (size_t)g->tok_len[id],
                       &dst, pend, &pn) == 0)
                ok = 1;
        }
        if (ok) allowed++;
        else logits[id] = -INFINITY;
    }
    g->nframes = saved;
    return allowed;
}

/* ========================================================================== */
/* JSON schema -> GBNF                                                        */
/* ========================================================================== */

enum { JV_NULL, JV_BOOL, JV_NUM, JV_STR, JV_ARR, JV_OBJ };

typedef struct jval {
    int kind;
    int b;
    double num;
    char *s;
    struct jval **items;
    int n;
    char **keys;
    struct jval **vals;
} jval;

typedef struct {
    const char *s;
    size_t i, n;
    int depth;
    char *err;
    size_t errcap;
    int failed;
} JP;

static void jp_ws(JP *p)
{
    while (p->i < p->n) {
        char c = p->s[p->i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->i++;
        else break;
    }
}

static jval *jval_new(int kind)
{
    jval *v = calloc(1, sizeof *v);
    if (v) v->kind = kind;
    return v;
}

static void jval_free(jval *v)
{
    if (!v) return;
    free(v->s);
    if (v->kind == JV_ARR) {
        for (int i = 0; i < v->n; i++) jval_free(v->items[i]);
        free(v->items);
    } else if (v->kind == JV_OBJ) {
        for (int i = 0; i < v->n; i++) {
            free(v->keys[i]);
            jval_free(v->vals[i]);
        }
        free(v->keys);
        free(v->vals);
    }
    free(v);
}

static int jp_hex4(JP *p, uint32_t *out)
{
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        if (p->i >= p->n) return -1;
        int h = hexval((unsigned char)p->s[p->i++]);
        if (h < 0) return -1;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 0;
}

static char *jp_string(JP *p)
{
    if (p->i >= p->n || p->s[p->i] != '"') return NULL;
    p->i++;
    sbuf b = { 0 };
    sb_add(&b, "");
    while (p->i < p->n) {
        unsigned char c = (unsigned char)p->s[p->i++];
        if (c == '"') return b.p ? b.p : xstrdup("");
        if (c < 0x20) { free(b.p); return NULL; }
        if (c != '\\') {
            if (sb_addn(&b, (const char *)&c, 1) != 0) { free(b.p); return NULL; }
            continue;
        }
        if (p->i >= p->n) { free(b.p); return NULL; }
        char e = p->s[p->i++];
        char out[4];
        int n = 0;
        switch (e) {
        case '"': out[0] = '"'; n = 1; break;
        case '\\': out[0] = '\\'; n = 1; break;
        case '/': out[0] = '/'; n = 1; break;
        case 'b': out[0] = '\b'; n = 1; break;
        case 'f': out[0] = '\f'; n = 1; break;
        case 'n': out[0] = '\n'; n = 1; break;
        case 'r': out[0] = '\r'; n = 1; break;
        case 't': out[0] = '\t'; n = 1; break;
        case 'u': {
            uint32_t cp;
            if (jp_hex4(p, &cp) != 0) { free(b.p); return NULL; }
            if (cp >= 0xD800 && cp <= 0xDBFF && p->i + 6 <= p->n &&
                p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
                size_t save = p->i;
                p->i += 2;
                uint32_t lo;
                if (jp_hex4(p, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF)
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                else p->i = save;
            }
            if (cp < 0x80) { out[0] = (char)cp; n = 1; }
            else if (cp < 0x800) {
                out[0] = (char)(0xC0 | (cp >> 6));
                out[1] = (char)(0x80 | (cp & 0x3F));
                n = 2;
            } else if (cp < 0x10000) {
                out[0] = (char)(0xE0 | (cp >> 12));
                out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out[2] = (char)(0x80 | (cp & 0x3F));
                n = 3;
            } else {
                out[0] = (char)(0xF0 | (cp >> 18));
                out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
                out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out[3] = (char)(0x80 | (cp & 0x3F));
                n = 4;
            }
            break;
        }
        default: free(b.p); return NULL;
        }
        if (sb_addn(&b, out, (size_t)n) != 0) { free(b.p); return NULL; }
    }
    free(b.p);
    return NULL;
}

static jval *jp_value(JP *p);

static jval *jp_array(JP *p)
{
    p->i++;
    jval *v = jval_new(JV_ARR);
    if (!v) return NULL;
    jp_ws(p);
    if (p->i < p->n && p->s[p->i] == ']') { p->i++; return v; }
    for (;;) {
        jp_ws(p);
        jval *it = jp_value(p);
        if (!it) { jval_free(v); return NULL; }
        jval **np = realloc(v->items, sizeof(jval *) * (size_t)(v->n + 1));
        if (!np) { jval_free(it); jval_free(v); return NULL; }
        v->items = np;
        v->items[v->n++] = it;
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
        if (p->i < p->n && p->s[p->i] == ']') { p->i++; return v; }
        jval_free(v);
        return NULL;
    }
}

static jval *jp_object(JP *p)
{
    p->i++;
    jval *v = jval_new(JV_OBJ);
    if (!v) return NULL;
    jp_ws(p);
    if (p->i < p->n && p->s[p->i] == '}') { p->i++; return v; }
    for (;;) {
        jp_ws(p);
        char *key = jp_string(p);
        if (!key) { jval_free(v); return NULL; }
        jp_ws(p);
        if (p->i >= p->n || p->s[p->i] != ':') { free(key); jval_free(v); return NULL; }
        p->i++;
        jp_ws(p);
        jval *val = jp_value(p);
        if (!val) { free(key); jval_free(v); return NULL; }
        char **nk = realloc(v->keys, sizeof(char *) * (size_t)(v->n + 1));
        jval **nv = realloc(v->vals, sizeof(jval *) * (size_t)(v->n + 1));
        if (!nk || !nv) {
            free(nk ? nk : v->keys);
            free(nv ? nv : v->vals);
            free(key); jval_free(val); jval_free(v);
            return NULL;
        }
        v->keys = nk;
        v->vals = nv;
        v->keys[v->n] = key;
        v->vals[v->n] = val;
        v->n++;
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
        if (p->i < p->n && p->s[p->i] == '}') { p->i++; return v; }
        jval_free(v);
        return NULL;
    }
}

static jval *jp_value(JP *p)
{
    if (p->failed) return NULL;
    if (++p->depth > 64) { p->failed = 1; return NULL; }
    jp_ws(p);
    jval *v = NULL;
    if (p->i >= p->n) { p->depth--; return NULL; }
    char c = p->s[p->i];
    if (c == '{') v = jp_object(p);
    else if (c == '[') v = jp_array(p);
    else if (c == '"') {
        char *s = jp_string(p);
        if (s) { v = jval_new(JV_STR); if (v) v->s = s; else free(s); }
    } else if (p->i + 4 <= p->n && memcmp(p->s + p->i, "true", 4) == 0) {
        p->i += 4; v = jval_new(JV_BOOL); if (v) v->b = 1;
    } else if (p->i + 5 <= p->n && memcmp(p->s + p->i, "false", 5) == 0) {
        p->i += 5; v = jval_new(JV_BOOL); if (v) v->b = 0;
    } else if (p->i + 4 <= p->n && memcmp(p->s + p->i, "null", 4) == 0) {
        p->i += 4; v = jval_new(JV_NULL);
    } else if (c == '-' || isdigit((unsigned char)c)) {
        size_t st = p->i;
        if (p->s[p->i] == '-') p->i++;
        while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++;
        if (p->i < p->n && p->s[p->i] == '.') {
            p->i++;
            while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++;
        }
        if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
            p->i++;
            if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) p->i++;
            while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++;
        }
        size_t len = p->i - st;
        v = jval_new(JV_NUM);
        if (v) {
            v->s = malloc(len + 1);
            if (v->s) {
                memcpy(v->s, p->s + st, len);
                v->s[len] = 0;
                v->num = atof(v->s);
            }
        }
    }
    if (!v) p->failed = 1;
    p->depth--;
    return v;
}

static jval *jv_get(const jval *o, const char *key)
{
    if (!o || o->kind != JV_OBJ) return NULL;
    for (int i = 0; i < o->n; i++)
        if (strcmp(o->keys[i], key) == 0) return o->vals[i];
    return NULL;
}

static const char *jv_str(const jval *v)
{
    return (v && v->kind == JV_STR) ? v->s : NULL;
}

static const jval *jv_resolve_ref(const jval *root, const char *ref)
{
    if (!ref || strncmp(ref, "#/", 2) != 0) return NULL;
    const char *p = ref + 2;
    const jval *cur = root;
    while (*p) {
        const char *e = strchr(p, '/');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        char key[256];
        size_t o = 0;
        for (size_t i = 0; i < n && o + 1 < sizeof key; i++) {
            if (p[i] == '~' && i + 1 < n) {
                char nx = p[i + 1];
                key[o++] = nx == '1' ? '/' : nx == '0' ? '~' : '~';
                i++;
            } else key[o++] = p[i];
        }
        key[o] = 0;
        cur = jv_get(cur, key);
        if (!cur) return NULL;
        if (!e) break;
        p = e + 1;
    }
    return cur;
}

static int sb_gnbf_literal(sbuf *b, const char *s)
{
    if (sb_add(b, "\"") != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            char t[2] = { '\\', (char)*p };
            if (sb_addn(b, t, 2) != 0) return -1;
        } else if (*p == '\n') { if (sb_add(b, "\\n") != 0) return -1; }
        else if (*p == '\r') { if (sb_add(b, "\\r") != 0) return -1; }
        else if (*p == '\t') { if (sb_add(b, "\\t") != 0) return -1; }
        else if (*p < 0x20 || *p == 0x7F) {
            if (sb_printf(b, "\\x%02x", *p) != 0) return -1;
        } else {
            if (sb_addn(b, (const char *)p, 1) != 0) return -1;
        }
    }
    return sb_add(b, "\"");
}

/* Emit a GBNF literal that matches one JSON-encoded string value, quotes
 * included, for example the property key "name". */
static int sb_json_string_gnbf(sbuf *b, const char *s)
{
    sbuf q = { 0 };
    if (sb_add(&q, "\"") != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"') { if (sb_add(&q, "\\\"") != 0) goto bad; }
        else if (*p == '\\') { if (sb_add(&q, "\\\\") != 0) goto bad; }
        else if (*p == '\n') { if (sb_add(&q, "\\n") != 0) goto bad; }
        else if (*p == '\r') { if (sb_add(&q, "\\r") != 0) goto bad; }
        else if (*p == '\t') { if (sb_add(&q, "\\t") != 0) goto bad; }
        else if (*p < 0x20) { if (sb_printf(&q, "\\u%04x", *p) != 0) goto bad; }
        else if (sb_addn(&q, (const char *)p, 1) != 0) goto bad;
    }
    if (sb_add(&q, "\"") != 0) goto bad;
    {
        int rc = sb_gnbf_literal(b, q.p ? q.p : "\"\"");
        free(q.p);
        return rc;
    }
bad:
    free(q.p);
    return -1;
}

static int sb_json_value_gnbf(sbuf *b, const jval *v)
{
    if (!v) return -1;
    switch (v->kind) {
    case JV_NULL: return sb_add(b, "\"null\"");
    case JV_BOOL: return sb_add(b, v->b ? "\"true\"" : "\"false\"");
    case JV_NUM: return sb_add(b, v->s);
    case JV_STR:
        return sb_json_string_gnbf(b, v->s ? v->s : "");
    default:
        return -1;
    }
}

typedef struct {
    const jval *root;
    sbuf sb;
    int next_rule;
    struct { const jval *node; char *rule; } *refs;
    int nrefs, caprefs;
    char *err;
    size_t errcap;
    int failed;
} JGen;

static char *jgen_value(JGen *G, const jval *s);

static char *jgen_name(JGen *G)
{
    char *nm = malloc(32);
    if (!nm) { G->failed = 1; return NULL; }
    snprintf(nm, 32, "r%d", G->next_rule++);
    return nm;
}

static void jgen_emit(JGen *G, const char *rule, const char *body)
{
    if (sb_printf(&G->sb, "%s ::= %s\n", rule, body) != 0) G->failed = 1;
}

static char *jgen_union(JGen *G, const jval *s)
{
    const jval *any = jv_get(s, "anyOf");
    if (!any || any->kind != JV_ARR) any = jv_get(s, "oneOf");
    if (!any || any->kind != JV_ARR || any->n == 0) return NULL;
    char *nm = jgen_name(G);
    if (!nm) return NULL;
    sbuf body = { 0 };
    for (int i = 0; i < any->n; i++) {
        char *r = jgen_value(G, any->items[i]);
        if (!r || G->failed) { free(r); free(body.p); free(nm); G->failed = 1; return NULL; }
        if (i) sb_add(&body, " | ");
        sb_add(&body, r);
        free(r);
    }
    jgen_emit(G, nm, body.p ? body.p : "\"\"");
    free(body.p);
    return nm;
}

static char *jgen_object(JGen *G, const jval *s)
{
    const jval *props = jv_get(s, "properties");
    const jval *req = jv_get(s, "required");
    const jval *ap = jv_get(s, "additionalProperties");
    int extras = 1;
    const jval *extra_schema = NULL;
    if (ap) {
        if (ap->kind == JV_BOOL) { extras = ap->b; }
        else if (ap->kind == JV_OBJ) { extras = 1; extra_schema = ap; }
    }
    const int np = (props && props->kind == JV_OBJ) ? props->n : 0;
    if (np < 0 || np > 4096) { G->failed = 1; return NULL; }
    if (np == 0) {
        if (extras) {
            if (extra_schema) {
                char *ev = jgen_value(G, extra_schema);
                if (!ev) return NULL;
                char *nm = jgen_name(G);
                char *pair = jgen_name(G);
                if (!nm || !pair) { free(ev); free(nm); free(pair); G->failed = 1; return NULL; }
                char tmp[512];
                snprintf(tmp, sizeof tmp, "j_str j_ws \":\" j_ws %s", ev);
                jgen_emit(G, pair, tmp);
                snprintf(tmp, sizeof tmp,
                         "\"{\" j_ws ( %s ( j_ws \",\" j_ws %s )* )? j_ws \"}\"", pair, pair);
                jgen_emit(G, nm, tmp);
                free(ev); free(pair);
                return nm;
            }
            char *nm = jgen_name(G);
            if (!nm) return NULL;
            jgen_emit(G, nm, "j_object");
            return nm;
        }
        char *nm = jgen_name(G);
        if (!nm) return NULL;
        jgen_emit(G, nm, "\"{\" j_ws \"}\"");
        return nm;
    }

    int *is_req = calloc((size_t)np, sizeof *is_req);
    char **val_rule = calloc((size_t)np, sizeof *val_rule);
    char *obj = NULL, *body0 = NULL, *xtail = NULL, *xpair = NULL;
    char **more = NULL;
    int *req_after = NULL;
    if (!is_req || !val_rule) { G->failed = 1; free(is_req); free(val_rule); return NULL; }
    for (int i = 0; i < np; i++) {
        if (req && req->kind == JV_ARR) {
            for (int k = 0; k < req->n; k++) {
                const char *rs = jv_str(req->items[k]);
                if (rs && strcmp(rs, props->keys[i]) == 0) is_req[i] = 1;
            }
        }
        val_rule[i] = jgen_value(G, props->vals[i]);
        if (!val_rule[i] || G->failed) {
            for (int k = 0; k <= i; k++) free(val_rule[k]);
            free(is_req); free(val_rule);
            G->failed = 1;
            return NULL;
        }
    }
    req_after = calloc((size_t)(np + 1), sizeof *req_after);
    if (!req_after) { G->failed = 1; goto fail; }
    for (int i = np - 1; i >= 0; i--) req_after[i] = req_after[i + 1] || is_req[i];

    more = calloc((size_t)np, sizeof *more);
    if (!more) { G->failed = 1; goto fail; }
    for (int i = 0; i < np; i++) {
        more[i] = jgen_name(G);
        if (!more[i]) { G->failed = 1; break; }
    }
    if (G->failed) goto fail;
    for (int i = 0; i < np; i++) {
        sbuf body = { 0 };
        int first = 1;
        for (int j = i; j < np; j++) {
            if (!first) sb_add(&body, " | ");
            first = 0;
            /* the key is a JSON string, quotes included */
            if (sb_json_string_gnbf(&body, props->keys[j]) != 0) {
                free(body.p);
                G->failed = 1;
                for (int k = 0; k < np; k++) free(more[k]);
                free(more); free(req_after);
                for (int k = 0; k < np; k++) free(val_rule[k]);
                free(val_rule); free(is_req);
                free(body0); free(obj);
                return NULL;
            }
            sb_printf(&body, " j_ws \":\" j_ws %s", val_rule[j]);
            if (j + 1 < np) {
                if (req_after[j + 1])
                    sb_printf(&body, " j_ws \",\" j_ws %s", more[j + 1]);
                else
                    sb_printf(&body, " ( j_ws \",\" j_ws %s )?", more[j + 1]);
            }
            if (is_req[j]) break; /* cannot skip a required field */
        }
        jgen_emit(G, more[i], body.p ? body.p : "\"\"");
        free(body.p);
    }

    body0 = jgen_name(G);
    obj = jgen_name(G);
    if (!body0 || !obj) { G->failed = 1; goto fail2; }
    if (req_after[0]) {
        jgen_emit(G, body0, more[0]);
    } else {
        char tmp[128];
        snprintf(tmp, sizeof tmp, "%s | \"\"", more[0]);
        jgen_emit(G, body0, tmp);
    }

    if (extras) {
        xpair = jgen_name(G);
        xtail = jgen_name(G);
        if (!xpair || !xtail) { G->failed = 1; goto fail2; }
        if (extra_schema) {
            char *ev = jgen_value(G, extra_schema);
            if (!ev || G->failed) { free(ev); goto fail2; }
            char tmp[512];
            snprintf(tmp, sizeof tmp, "j_str j_ws \":\" j_ws %s", ev);
            jgen_emit(G, xpair, tmp);
            free(ev);
        } else {
            jgen_emit(G, xpair, "j_pair");
        }
        {
            char tmp[512];
            snprintf(tmp, sizeof tmp, "( j_ws \",\" j_ws %s )*", xpair);
            jgen_emit(G, xtail, tmp);
        }
        if (req_after[0]) {
            char tmp[512];
            snprintf(tmp, sizeof tmp, "\"{\" j_ws %s %s j_ws \"}\"", body0, xtail);
            jgen_emit(G, obj, tmp);
        } else {
            char tmp[1024];
            snprintf(tmp, sizeof tmp,
                     "\"{\" j_ws ( %s %s | %s ( j_ws \",\" j_ws %s )* )? j_ws \"}\"",
                     body0, xtail, xpair, xpair);
            jgen_emit(G, obj, tmp);
        }
    } else {
        char tmp[512];
        snprintf(tmp, sizeof tmp, "\"{\" j_ws %s j_ws \"}\"", body0);
        jgen_emit(G, obj, tmp);
    }

fail2:
    free(xtail); free(xpair); free(body0);
fail:
    if (G->failed && obj) { free(obj); obj = NULL; }
    if (more) for (int i = 0; i < np; i++) free(more[i]);
    free(more); free(req_after);
    for (int i = 0; i < np; i++) free(val_rule[i]);
    free(val_rule);
    free(is_req);
    return obj;
}

static char *jgen_type(JGen *G, const jval *s, const char *type)
{
    if (strcmp(type, "string") == 0) return xstrdup("j_str");
    if (strcmp(type, "number") == 0) return xstrdup("j_num");
    if (strcmp(type, "integer") == 0) return xstrdup("j_int");
    if (strcmp(type, "boolean") == 0) return xstrdup("j_bool");
    if (strcmp(type, "null") == 0) return xstrdup("j_null");
    if (strcmp(type, "object") == 0) return jgen_object(G, s);
    if (strcmp(type, "array") == 0) {
        const jval *items = jv_get(s, "items");
        char *item = (items && items->kind == JV_OBJ) ? jgen_value(G, items)
                                                       : xstrdup("j_value");
        if (!item || G->failed) { free(item); return NULL; }
        char *nm = jgen_name(G);
        if (!nm) { free(item); return NULL; }
        char tmp[512];
        snprintf(tmp, sizeof tmp, "\"[\" j_ws ( %s ( j_ws \",\" j_ws %s )* )? j_ws \"]\"",
                 item, item);
        jgen_emit(G, nm, tmp);
        free(item);
        return nm;
    }
    return NULL;
}

static char *jgen_value(JGen *G, const jval *s)
{
    if (G->failed) return NULL;
    if (!s) return xstrdup("j_value");
    if (s->kind == JV_BOOL) return xstrdup(s->b ? "j_value" : "j_never");
    if (s->kind != JV_OBJ) { G->failed = 1; return NULL; }

    const jval *ref = jv_get(s, "$ref");
    if (ref && ref->kind == JV_STR) {
        const jval *target = jv_resolve_ref(G->root, ref->s);
        if (!target) {
            gerr(G->err, G->errcap, "json schema: cannot resolve %s", ref->s);
            G->failed = 1;
            return NULL;
        }
        for (int i = 0; i < G->nrefs; i++)
            if (G->refs[i].node == target) return xstrdup(G->refs[i].rule);
        char *nm = jgen_name(G);
        if (!nm) { G->failed = 1; return NULL; }
        G->refs = grow_array(G->refs, &G->caprefs, G->nrefs + 1, sizeof *G->refs);
        if (!G->refs) { free(nm); G->failed = 1; return NULL; }
        G->refs[G->nrefs].node = target;
        G->refs[G->nrefs].rule = xstrdup(nm);
        G->nrefs++;
        char *body = jgen_value(G, target);
        if (!body || G->failed) { free(body); free(nm); return NULL; }
        jgen_emit(G, nm, body);
        free(body);
        return nm;
    }

    const jval *en = jv_get(s, "enum");
    if (en && en->kind == JV_ARR && en->n > 0) {
        char *nm = jgen_name(G);
        sbuf body = { 0 };
        for (int i = 0; i < en->n; i++) {
            if (i) sb_add(&body, " | ");
            if (sb_json_value_gnbf(&body, en->items[i]) != 0) { free(body.p); free(nm); G->failed = 1; return NULL; }
        }
        jgen_emit(G, nm, body.p ? body.p : "\"\"");
        free(body.p);
        return nm;
    }
    const jval *co = jv_get(s, "const");
    if (co) {
        char *nm = jgen_name(G);
        sbuf body = { 0 };
        if (sb_json_value_gnbf(&body, co) != 0) { free(body.p); free(nm); G->failed = 1; return NULL; }
        jgen_emit(G, nm, body.p ? body.p : "\"\"");
        free(body.p);
        return nm;
    }

    char *un = jgen_union(G, s);
    if (un) return un;
    if (G->failed) return NULL;

    const jval *ty = jv_get(s, "type");
    const jval *nullable = jv_get(s, "nullable");
    int add_null = (nullable && nullable->kind == JV_BOOL && nullable->b);
    if (ty && ty->kind == JV_STR) {
        if (add_null && strcmp(ty->s, "null") != 0) {
            char *nm = jgen_name(G);
            char *r = jgen_type(G, s, ty->s);
            if (!r) { free(nm); return NULL; }
            char tmp[256];
            snprintf(tmp, sizeof tmp, "%s | j_null", r);
            jgen_emit(G, nm, tmp);
            free(r);
            return nm;
        }
        return jgen_type(G, s, ty->s);
    }
    if (ty && ty->kind == JV_ARR && ty->n > 0) {
        char *nm = jgen_name(G);
        sbuf body = { 0 };
        int have = 0;
        for (int i = 0; i < ty->n; i++) {
            const char *tn = jv_str(ty->items[i]);
            if (!tn) continue;
            char *r = jgen_type(G, s, tn);
            if (!r || G->failed) { free(r); free(body.p); free(nm); G->failed = 1; return NULL; }
            if (have) sb_add(&body, " | ");
            sb_add(&body, r);
            free(r);
            have = 1;
        }
        if (add_null && !(ty->n == 1 && strcmp(jv_str(ty->items[0]) ? jv_str(ty->items[0]) : "", "null") == 0)) {
            if (have) sb_add(&body, " | ");
            sb_add(&body, "j_null");
            have = 1;
        }
        if (!have) { free(body.p); free(nm); return xstrdup("j_value"); }
        jgen_emit(G, nm, body.p ? body.p : "\"\"");
        free(body.p);
        return nm;
    }
    if (jv_get(s, "properties")) return jgen_type(G, s, "object");
    if (jv_get(s, "items")) return jgen_type(G, s, "array");
    return xstrdup("j_value");
}

static int jgen_helpers(JGen *G)
{
    static const char *helpers[] = {
        "j_ws ::= \" \"?\n",
        "j_hex ::= [0-9a-fA-F]\n",
        "j_escape ::= \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" j_hex j_hex j_hex j_hex )\n",
        "j_char ::= [^\"\\\\\\x00-\\x1f] | j_escape\n",
        "j_str ::= \"\\\"\" j_char* \"\\\"\"\n",
        "j_int ::= \"-\"? ( \"0\" | [1-9] [0-9]* )\n",
        "j_num ::= j_int ( \".\" [0-9]+ )? ( [eE] [+-]? [0-9]+ )?\n",
        "j_null ::= \"null\"\n",
        "j_bool ::= \"true\" | \"false\"\n",
        "j_value ::= j_object | j_array | j_str | j_num | j_bool | j_null\n",
        "j_object ::= \"{\" j_ws ( j_pair ( j_ws \",\" j_ws j_pair )* )? j_ws \"}\"\n",
        "j_pair ::= j_str j_ws \":\" j_ws j_value\n",
        "j_array ::= \"[\" j_ws ( j_value ( j_ws \",\" j_ws j_value )* )? j_ws \"]\"\n",
        "j_never ::= [^\\x00-\\U0010ffff]\n"
    };
    for (size_t i = 0; i < sizeof helpers / sizeof helpers[0]; i++)
        if (sb_add(&G->sb, helpers[i]) != 0) return -1;
    return 0;
}

mh_grammar *mh_grammar_from_json_schema(const char *schema,
                                        char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!schema) { gerr(err, errcap, "no schema text"); return NULL; }
    JP p;
    memset(&p, 0, sizeof p);
    p.s = schema;
    p.n = strlen(schema);
    p.err = err;
    p.errcap = errcap;
    jval *root = jp_value(&p);
    jp_ws(&p);
    if (!root || p.failed || p.i != p.n) {
        gerr(err, errcap, "json schema: invalid JSON");
        jval_free(root);
        return NULL;
    }
    JGen G;
    memset(&G, 0, sizeof G);
    G.root = root;
    G.err = err;
    G.errcap = errcap;
    if (jgen_helpers(&G) != 0) { G.failed = 1; }
    char *val = G.failed ? NULL : jgen_value(&G, root);
    if (!val) G.failed = 1;
    if (!G.failed) {
        char rootline[128];
        snprintf(rootline, sizeof rootline, "root ::= j_ws %s j_ws\n", val);
        if (sb_add(&G.sb, rootline) != 0) G.failed = 1;
    }
    free(val);
    for (int i = 0; i < G.nrefs; i++) free(G.refs[i].rule);
    free(G.refs);
    jval_free(root);
    if (G.failed) {
        if (!(err && *err)) gerr(err, errcap, "json schema: cannot build grammar");
        free(G.sb.p);
        return NULL;
    }
    mh_grammar *g = mh_grammar_parse_gbnf(G.sb.p ? G.sb.p : "", "root", err, errcap);
    free(G.sb.p);
    return g;
}
