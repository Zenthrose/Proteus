/* jparse.c - flat JSON object reader for tool calls. See jparse.h. */
#include "app/jparse.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *s;
    size_t i, n;
} cur;

static void ws(cur *c)
{
    while (c->i < c->n) {
        char ch = c->s[c->i];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') c->i++;
        else break;
    }
}

/* decode one JSON string starting at the opening quote; returns a malloc'd
 * buffer, or NULL. i is left after the closing quote. */
static char *str_val(cur *c)
{
    if (c->i >= c->n || c->s[c->i] != '"') return NULL;
    c->i++;
    size_t cap = 256, len = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    while (c->i < c->n) {
        unsigned char ch = (unsigned char)c->s[c->i++];
        char tmp[8];
        size_t tn = 1;
        tmp[0] = (char)ch;
        if (ch == '"') { out[len] = 0; return out; }
        if (ch == '\\') {
            if (c->i >= c->n) break;
            char e = c->s[c->i++];
            switch (e) {
            case 'n': tmp[0] = '\n'; break;
            case 't': tmp[0] = '\t'; break;
            case 'r': tmp[0] = '\r'; break;
            case 'b': tmp[0] = '\b'; break;
            case 'f': tmp[0] = '\f'; break;
            case '/': tmp[0] = '/'; break;
            case '\\': tmp[0] = '\\'; break;
            case '"': tmp[0] = '"'; break;
            case 'u': {
                unsigned cp = 0;
                if (c->i + 4 > c->n) { free(out); return NULL; }
                for (int k = 0; k < 4; k++) {
                    char h = c->s[c->i++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    else { free(out); return NULL; }
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && c->i + 6 <= c->n &&
                    c->s[c->i] == '\\' && c->s[c->i + 1] == 'u') {
                    unsigned lo = 0;
                    int oklo = 1;
                    for (int k = 0; k < 4; k++) {
                        char h = c->s[c->i + 2 + k];
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= (unsigned)(h - 'A' + 10);
                        else { oklo = 0; break; }
                    }
                    if (oklo && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        c->i += 6;
                    }
                }
                tn = 0;
                if (cp < 0x80) tmp[tn++] = (char)cp;
                else if (cp < 0x800) {
                    tmp[tn++] = (char)(0xC0 | (cp >> 6));
                    tmp[tn++] = (char)(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    tmp[tn++] = (char)(0xE0 | (cp >> 12));
                    tmp[tn++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    tmp[tn++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    tmp[tn++] = (char)(0xF0 | (cp >> 18));
                    tmp[tn++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                    tmp[tn++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    tmp[tn++] = (char)(0x80 | (cp & 0x3F));
                }
                break;
            }
            default: tmp[0] = e; break;
            }
        }
        if (len + tn + 1 > cap) {
            while (len + tn + 1 > cap) cap *= 2;
            char *p = realloc(out, cap);
            if (!p) { free(out); return NULL; }
            out = p;
        }
        memcpy(out + len, tmp, tn);
        len += tn;
    }
    free(out);
    return NULL;
}

/* copy an object or array verbatim so a nested args object can be parsed on
 * its own later */
static char *obj_val(cur *c)
{
    if (c->i >= c->n || (c->s[c->i] != '{' && c->s[c->i] != '[')) return NULL;
    size_t start = c->i;
    int depth = 0, instr = 0;
    while (c->i < c->n) {
        char ch = c->s[c->i];
        if (instr) {
            if (ch == '\\') c->i++;
            else if (ch == '"') instr = 0;
        } else if (ch == '"') instr = 1;
        else if (ch == '{' || ch == '[') depth++;
        else if (ch == '}' || ch == ']') {
            depth--;
            if (depth == 0) { c->i++; break; }
        }
        c->i++;
    }
    size_t len = c->i - start;
    char *out = malloc(len + 1);
    if (!out) return NULL;
    memcpy(out, c->s + start, len);
    out[len] = 0;
    return out;
}

int jp_parse_object(const char *obj, jpairs *out)
{
    memset(out, 0, sizeof *out);
    if (!obj) return -1;
    cur c = { obj, 0, strlen(obj) };
    ws(&c);
    if (c.i >= c.n || c.s[c.i] != '{') return -1;
    c.i++;
    for (;;) {
        ws(&c);
        if (c.i < c.n && c.s[c.i] == '}') { c.i++; break; }
        /* key: a string, or a bare word for a sloppy model */
        char *key = str_val(&c);
        int bare = 0;
        if (!key) {
            size_t k0 = c.i;
            while (c.i < c.n && c.s[c.i] != ':' && c.s[c.i] != ' ' && c.s[c.i] != '\n') c.i++;
            if (c.i == k0) break;
            key = strndup(obj + k0, c.i - k0);
            bare = 1;
        }
        if (!key) break;
        (void)bare;
        ws(&c);
        if (c.i >= c.n || c.s[c.i] != ':') { free(key); break; }
        c.i++;
        ws(&c);
        char *val = NULL;
        int is_obj = 0;
        if (c.i < c.n && c.s[c.i] == '"') val = str_val(&c);
        else if (c.i < c.n && (c.s[c.i] == '{' || c.s[c.i] == '[')) { val = obj_val(&c); is_obj = 1; }
        else {
            size_t v0 = c.i;
            while (c.i < c.n && c.s[c.i] != ',' && c.s[c.i] != '}' && c.s[c.i] != '\n') c.i++;
            size_t vn = c.i - v0;
            while (vn && (obj[v0 + vn - 1] == ' ' || obj[v0 + vn - 1] == '\r')) vn--;
            val = strndup(obj + v0, vn);
        }
        if (!val) { free(key); break; }
        if (out->n < JP_MAX_PAIRS) {
            char *k = strdup(key);
            if (!k) { free(key); free(val); break; }
            out->p[out->n].key = k;
            out->p[out->n].val = val;   /* the value keeps its own buffer */
            out->p[out->n].is_obj = is_obj;
            out->n++;
            free(key);
        } else {
            free(key);
            free(val);
        }
        ws(&c);
        if (c.i < c.n && c.s[c.i] == ',') { c.i++; continue; }
        if (c.i < c.n && c.s[c.i] == '}') { c.i++; break; }
        break;
    }
    return out->n > 0 ? 0 : -1;
}

void jp_free(jpairs *j)
{
    for (int i = 0; i < j->n; i++) {
        free(j->p[i].key);
        free(j->p[i].val);
    }
    memset(j, 0, sizeof *j);
}

const char *jp_get(const jpairs *j, const char *key)
{
    for (int i = 0; i < j->n; i++)
        if (strcmp(j->p[i].key, key) == 0) return j->p[i].val;
    return NULL;
}

const char *jp_get_obj(const jpairs *j, const char *key)
{
    for (int i = 0; i < j->n; i++)
        if (strcmp(j->p[i].key, key) == 0) return j->p[i].is_obj ? j->p[i].val : NULL;
    return NULL;
}
