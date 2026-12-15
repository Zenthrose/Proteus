/* tokenizer.c - byte level BPE from the vocabulary in the model file. */
#include "model/tokenizer.h"

#include <math.h>

#include "core/core.h"

typedef struct {
    uint64_t h;
    int      id;
} tok_slot;

typedef struct {
    uint64_t h;
    int      rank;
} rank_slot;

/* Pre-tokenizer families. The split rules follow tokenizer.ggml.pre the way
 * llama.cpp picks its LLAMA_VOCAB_PRE_TYPE_* table: piece boundaries stop BPE
 * merges from crossing words, digits, punctuation or newlines. */
typedef enum {
    TOK_PRE_NONE = 0,
    TOK_PRE_DEEPSEEK_CODER,  /* [\r\n], \s?\p{L}+, \p{P}+, CJK, digit */
    TOK_PRE_LLAMA3,          /* llama-bpe, llama3, lfm2, phi3, glm4: digit runs of 3 */
    TOK_PRE_QWEN2,           /* qwen2/qwen3, kimi-k2: one digit per piece */
    TOK_PRE_QWEN35,          /* qwen35/qwen4: marks stay with letters */
    TOK_PRE_GPT2,            /* gpt2/gpt-2/phi-2: whole digit runs */
    TOK_PRE_TEKKEN,          /* tekken/mistral: case-split words, one digit */
    TOK_PRE_GEMMA4           /* gemma/gemma2/gemma3/gemma4: newline runs only */
} tok_pre_kind;

struct mh_tokenizer {
    const mh_gguf *g;
    tok_slot  *toks;
    size_t     tok_mask;
    rank_slot *ranks;
    const char **rkeys;
    size_t     rank_mask;
    mh_arena  *ar;
    int        spm;
    int        gpt2;
    int        pre;           /* tok_pre_kind picked from tokenizer.ggml.pre */
    char       b2s[256][8];   /* byte -> the code point text the vocab uses */
    int        cp2b[512];     /* code point -> byte, -1 when unused */
    /* control tokens such as <start_of_turn>: they are matched as one piece
     * before any byte level merge, and sorted longest first */
    int       *ctrl;
    int        n_ctrl;
    unsigned char ctrl_start[256];
};

static size_t next_pow2(size_t n)
{
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

/* the key for a merge pair cannot contain a newline-free separator ambiguity
 * because we compare the joined strings exactly. */
static void merge_key(const char *a, const char *b, char *out, size_t cap)
{
    snprintf(out, cap, "%s\x01%s", a, b);
}

static void ranks_insert(mh_tokenizer *t, const char *a, const char *b, int rank)
{
    char key[512];
    merge_key(a, b, key, sizeof key);
    size_t i = (size_t)(mh_hash_str(key) & t->rank_mask);
    while (t->ranks[i].rank >= 0) {
        if (strcmp(t->rkeys[i], key) == 0) return;
        i = (i + 1) & t->rank_mask;
    }
    t->rkeys[i] = mh_arena_strdup(t->ar, key);
    t->ranks[i].rank = rank;
    t->ranks[i].h = mh_hash_str(key);
}

static int rank_find(const mh_tokenizer *t, const char *a, const char *b)
{
    char key[512];
    merge_key(a, b, key, sizeof key);
    uint64_t h = mh_hash_str(key);
    size_t i = (size_t)(h & t->rank_mask);
    for (size_t guard = 0; guard <= t->rank_mask; guard++) {
        if (t->ranks[i].rank < 0) return -1;
        if (t->rkeys[i] && strcmp(t->rkeys[i], key) == 0) return t->ranks[i].rank;
        i = (i + 1) & t->rank_mask;
    }
    return -1;
}

int tok_lookup(const mh_tokenizer *t, const char *s)
{
    uint64_t h = mh_hash_str(s);
    size_t i = (size_t)(h & t->tok_mask);
    for (size_t guard = 0; guard <= t->tok_mask; guard++) {
        if (t->toks[i].id < 0) return -1;
        if (t->toks[i].h == h && strcmp(t->g->tokens[t->toks[i].id], s) == 0) return t->toks[i].id;
        i = (i + 1) & t->tok_mask;
    }
    return -1;
}

mh_tokenizer *tok_init(const mh_gguf *g)
{
    if (g->n_tokens <= 0) return NULL;
    mh_tokenizer *t = mh_alloc(sizeof *t);
    t->g = g;
    t->ar = mh_arena_new(1 << 20);
    t->tok_mask = next_pow2((size_t)g->n_tokens * 2) - 1;
    t->toks = mh_alloc(sizeof(tok_slot) * (t->tok_mask + 1));
    for (size_t i = 0; i <= t->tok_mask; i++) t->toks[i].id = -1;
    for (int id = 0; id < g->n_tokens; id++) {
        uint64_t h = mh_hash_str(g->tokens[id]);
        size_t i = (size_t)(h & t->tok_mask);
        while (t->toks[i].id >= 0) i = (i + 1) & t->tok_mask;
        t->toks[i].h = h;
        t->toks[i].id = id;
    }
    t->rank_mask = next_pow2((size_t)(g->n_merges ? g->n_merges : 1) * 2) - 1;
    t->ranks = mh_alloc(sizeof(rank_slot) * (t->rank_mask + 1));
    t->rkeys = mh_alloc(sizeof(char *) * (t->rank_mask + 1));
    for (size_t i = 0; i <= t->rank_mask; i++) t->ranks[i].rank = -1;
    for (int i = 0; i < g->n_merges; i++) {
        const char *m = g->merges[i];
        const char *sp = strchr(m, ' ');
        if (!sp) continue;
        char a[128], b[128];
        size_t la = (size_t)(sp - m), lb = strlen(sp + 1);
        /* A piece that does not fit would be cut to the same key as a shorter
         * pair, and the two merges would be confused for each other. Skip it
         * and leave the space free instead of storing a wrong rank. */
        if (la == 0 || lb == 0 || la >= sizeof a || lb >= sizeof b) continue;
        memcpy(a, m, la);
        a[la] = 0;
        memcpy(b, sp + 1, lb + 1);
        ranks_insert(t, a, b, i);
    }
    t->spm = 0;
    t->gpt2 = 0;
    if (strcmp(g->tok_model, "spm") == 0 || strcmp(g->tok_model, "llama") == 0) {
        t->spm = 1;
    } else if (strcmp(g->tok_model, "gpt2") == 0) {
        t->gpt2 = 1;
    } else {
        /* no usable model name: count the two space markers in the vocab */
        int n_spm = 0, n_gpt2 = 0;
        for (int id = 0; id < g->n_tokens; id++) {
            const char *s = g->tokens[id];
            while (*s) {
                if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x96 && (unsigned char)s[2] == 0x81) { n_spm++; break; }
                s++;
            }
            if (strstr(g->tokens[id], "\xC4\xA0")) n_gpt2++;
        }
        if (n_spm > n_gpt2) t->spm = 1;
        else if (n_gpt2 > 0) t->gpt2 = 1;   /* otherwise plain raw bytes */
    }

    /* The model file names its tokenizer, and the name picks the split rules.
     * This file omits tokenizer.ggml.pre for deepseek-coder, so the model name
     * stands in for it. Unknown names keep the old single-pass merge, so a new
     * file does not silently get the wrong splitter. */
    t->pre = TOK_PRE_NONE;
    if (strcmp(g->tok_pre, "deepseek-coder") == 0) t->pre = TOK_PRE_DEEPSEEK_CODER;
    else if (g->tok_pre[0] == 0) {
        if (strstr(g->name, "deepseek-coder")) t->pre = TOK_PRE_DEEPSEEK_CODER;
    } else if (strcmp(g->tok_pre, "llama-bpe") == 0 ||
               strcmp(g->tok_pre, "llama3") == 0 ||
               strcmp(g->tok_pre, "llama-v3") == 0 ||
               strcmp(g->tok_pre, "llama4") == 0 ||
               strcmp(g->tok_pre, "lfm2") == 0 ||
               strcmp(g->tok_pre, "phi-3") == 0 ||
               strcmp(g->tok_pre, "phi3") == 0 ||
               strcmp(g->tok_pre, "glm4") == 0 ||
               strcmp(g->tok_pre, "chatglm-bpe") == 0 ||
               strcmp(g->tok_pre, "deepseek") == 0 ||
               strcmp(g->tok_pre, "deepseek-llm") == 0 ||
               strcmp(g->tok_pre, "deepseek-v3") == 0) {
        if (t->gpt2) t->pre = TOK_PRE_LLAMA3;
    } else if (strcmp(g->tok_pre, "qwen2") == 0 ||
               strcmp(g->tok_pre, "qwen3") == 0 ||
               strcmp(g->tok_pre, "kimi-k2") == 0 ||
               strcmp(g->tok_pre, "deepseek-r1-qwen") == 0) {
        if (t->gpt2) t->pre = TOK_PRE_QWEN2;
    } else if (strcmp(g->tok_pre, "qwen35") == 0 ||
               strcmp(g->tok_pre, "qwen4") == 0) {
        if (t->gpt2) t->pre = TOK_PRE_QWEN35;
    } else if (strcmp(g->tok_pre, "gpt2") == 0 ||
               strcmp(g->tok_pre, "gpt-2") == 0 ||
               strcmp(g->tok_pre, "phi-2") == 0 ||
               strcmp(g->tok_pre, "phi2") == 0) {
        if (t->gpt2) t->pre = TOK_PRE_GPT2;
    } else if (strcmp(g->tok_pre, "tekken") == 0 ||
               strcmp(g->tok_pre, "mistral") == 0) {
        if (t->gpt2) t->pre = TOK_PRE_TEKKEN;
    } else if (strcmp(g->tok_pre, "gemma") == 0 ||
               strcmp(g->tok_pre, "gemma2") == 0 ||
               strcmp(g->tok_pre, "gemma3") == 0 ||
               strcmp(g->tok_pre, "gemma4") == 0) {
        t->pre = TOK_PRE_GEMMA4;
    }
    /* Gemma 4 files name the tokenizer model gemma4 and leave the pre key
     * empty; llama.cpp selects the same newline-run splitter there. */
    if (t->pre == TOK_PRE_NONE && strcmp(g->tok_model, "gemma4") == 0)
        t->pre = TOK_PRE_GEMMA4;

    /* byte level BPE: every byte is one symbol, written as a printable code
     * point so the vocabulary can hold it. 0x20 -> U+0120 and so on. */
    {
        int used[256];
        for (int b = 0; b < 256; b++) used[b] = 0;
        for (int b = 0x21; b <= 0x7E; b++) used[b] = 1;
        for (int b = 0xA1; b <= 0xAC; b++) used[b] = 1;
        for (int b = 0xAE; b <= 0xFF; b++) used[b] = 1;
        for (int i = 0; i < 512; i++) t->cp2b[i] = -1;
        int next = 0;
        for (int b = 0; b < 256; b++) {
            int cp = used[b] ? b : 256 + next++;
            char *s = t->b2s[b];
            if (cp < 0x80) {
                s[0] = (char)cp; s[1] = 0;
            } else if (cp < 0x800) {
                s[0] = (char)(0xC0 | (cp >> 6));
                s[1] = (char)(0x80 | (cp & 0x3F));
                s[2] = 0;
            } else {
                s[0] = (char)(0xE0 | (cp >> 12));
                s[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                s[2] = (char)(0x80 | (cp & 0x3F));
                s[3] = 0;
            }
            if (cp >= 0 && cp < 512) t->cp2b[cp] = b;
        }
    }

    /* The chat templates are built from control tokens. Without this table
     * "<start_of_turn>" reaches the byte level merges as plain text and comes
     * out as seven pieces, which the model cannot read as a turn marker. */
    t->ctrl = NULL;
    t->n_ctrl = 0;
    if (g->tok_types) {
        int n_all = 0, n_ctl = 0;
        for (int id = 0; id < g->n_tokens; id++) {
            if (g->tok_types[id] == 3) n_ctl++;            /* control */
            if (g->tok_types[id] == 3 || g->tok_types[id] == 4) n_all++;
        }
        /* user defined tokens only when the set stays small: some files mark
         * hundreds of them, and a long table would slow every encode */
        const int want_user = n_ctl == 0 || n_all <= 256;

        int n = 0;
        for (int id = 0; id < g->n_tokens; id++) {
            int ty = g->tok_types[id];
            if (ty == 3 || (want_user && ty == 4)) n++;
        }
        if (n > 0) {
            t->ctrl = mh_alloc(sizeof(int) * (size_t)n);
            if (t->ctrl) {
                int k = 0;
                for (int id = 0; id < g->n_tokens; id++) {
                    int ty = g->tok_types[id];
                    if (ty == 3 || (want_user && ty == 4)) t->ctrl[k++] = id;
                }
                t->n_ctrl = k;
                /* longest first, so the longest match wins at one position */
                for (int i = 1; i < k; i++) {
                    int v = t->ctrl[i];
                    size_t vl = strlen(g->tokens[v]);
                    int j = i - 1;
                    while (j >= 0 && strlen(g->tokens[t->ctrl[j]]) < vl) {
                        t->ctrl[j + 1] = t->ctrl[j];
                        j--;
                    }
                    t->ctrl[j + 1] = v;
                }
                for (int b = 0; b < 256; b++) t->ctrl_start[b] = 0;
                for (int i = 0; i < k; i++) {
                    const char *p = g->tokens[t->ctrl[i]];
                    if (*p) t->ctrl_start[(unsigned char)*p] = 1;
                }
            }
        }
    }
    return t;
}

void tok_free(mh_tokenizer *t)
{
    if (!t) return;
    mh_arena_free(t->ar);
    free(t->ctrl);
    free(t->toks);
    free(t->ranks);
    free(t->rkeys);
    free(t);
}

int tok_vocab_size(const mh_tokenizer *t) { return t->g->n_tokens; }
const char *tok_pre_name(const mh_tokenizer *t)
{
    if (!t) return "none";
    switch ((tok_pre_kind)t->pre) {
    case TOK_PRE_DEEPSEEK_CODER: return "deepseek-coder";
    case TOK_PRE_LLAMA3: return "llama3";
    case TOK_PRE_QWEN2: return "qwen2";
    case TOK_PRE_QWEN35: return "qwen35";
    case TOK_PRE_GPT2: return "gpt2";
    case TOK_PRE_TEKKEN: return "tekken";
    case TOK_PRE_GEMMA4: return "gemma4";
    case TOK_PRE_NONE: default: return "none";
    }
}
int tok_bos(const mh_tokenizer *t) { return t->g->bos; }
int tok_eos(const mh_tokenizer *t) { return t->g->eos; }

int tok_is_special(const mh_tokenizer *t, int id)
{
    if (id < 0 || id >= t->g->n_tokens) return 1;
    if (t->g->tok_types) return t->g->tok_types[id] != 1; /* 1 = normal */
    const char *s = t->g->tokens[id];
    size_t n = strlen(s);
    return n > 2 && s[0] == '<' && s[n - 1] == '>';
}

const char *tok_piece(const mh_tokenizer *t, int id)
{
    if (id < 0 || id >= t->g->n_tokens) return "";
    return t->g->tokens[id];
}

/* piece -> raw text; expands the sentencepiece space marker and byte tokens */
size_t tok_piece_text(const char *piece, char *out, size_t cap)
{
    size_t o = 0;
    const unsigned char *p = (const unsigned char *)piece;
    if (p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81) {
        if (o + 1 < cap) out[o++] = ' ';
        p += 3;
    }
    while (*p) {
        if (p[0] == '<' && p[1] == '0' && (p[2] == 'x' || p[2] == 'X')) {
            unsigned v = 0;
            if (sscanf((const char *)p, "<0x%2X>", &v) == 1) {
                if (o + 1 < cap) out[o++] = (char)v;
                p += 6;
                continue;
            }
        }
        if (o + 1 < cap) out[o++] = (char)*p;
        p++;
    }
    out[o < cap ? o : cap - 1] = 0;
    return o;
}

/* token -> raw text for byte level BPE: code points map back to bytes */
size_t tok_text(const mh_tokenizer *t, int id, char *out, size_t cap)
{
    const char *piece = tok_piece(t, id);
    if (!t->gpt2) return tok_piece_text(piece, out, cap);
    const unsigned char *p = (const unsigned char *)piece;
    size_t o = 0;
    while (*p) {
        if (p[0] == '<' && p[1] == '0' && (p[2] == 'x' || p[2] == 'X')) {
            unsigned v = 0;
            if (sscanf((const char *)p, "<0x%2X>", &v) == 1) {
                if (o + 1 < cap) out[o++] = (char)v;
                p += 6;
                continue;
            }
        }
        int cp = -1, clen = 1;
        if (p[0] < 0x80) { cp = p[0]; clen = 1; }
        else if ((p[0] & 0xE0) == 0xC0 && p[1]) { cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F); clen = 2; }
        else if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
            cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); clen = 3;
        } else if ((p[0] & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
            cp = ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
            clen = 4;
        }
        int b = (cp >= 0 && cp < 512) ? t->cp2b[cp] : -1;
        if (b >= 0) {
            if (o + 1 < cap) out[o++] = (char)b;
        } else {
            for (int k = 0; k < clen && o + 1 < cap; k++) out[o++] = (char)p[k];
        }
        p += clen;
    }
    out[o < cap ? o : cap - 1] = 0;
    return o;
}

typedef struct {
    const char *p;
    int len;
} sym_t;

/* The merge loop keeps one list of symbols. Each symbol caches the rank of the
 * pair it starts, so one merge pass only reads arrays. Without the cache every
 * pass rebuilt every candidate string and hashed it, which is cubic in the text
 * length: a 600 token prompt took minutes instead of a moment. */
typedef struct {
    const mh_tokenizer *t;
    sym_t *sym;
    int   *sid;    /* vocab id of the symbol, -1 when it is raw bytes */
    int   *nxt, *prv;
    int   *prank;  /* rank of (i, nxt[i]), 0x7FFFFFFF when it cannot merge */
    int   *pcid;   /* vocab id of (i, nxt[i]) merged, -1 when it cannot merge */
    char   cand[512];
} bpe_t;

static void pair_update(bpe_t *b, int i)
{
    if (i < 0) return;
    const int j = b->nxt[i];
    if (j < 0) return;
    const size_t tl = (size_t)b->sym[i].len + (size_t)b->sym[j].len;
    b->prank[i] = 0x7FFFFFFF;
    b->pcid[i] = -1;
    if (tl + 1 > sizeof b->cand) return;
    memcpy(b->cand, b->sym[i].p, (size_t)b->sym[i].len);
    memcpy(b->cand + b->sym[i].len, b->sym[j].p, (size_t)b->sym[j].len);
    b->cand[tl] = 0;
    const int id = tok_lookup(b->t, b->cand);
    if (id < 0) return;
    const int r = rank_find(b->t, b->sym[i].p, b->sym[j].p);
    if (r < 0) return;
    b->prank[i] = r;
    b->pcid[i] = id;
}

/* one run of plain text, with no control token inside it */
static int encode_bpe(const mh_tokenizer *t, const char *text, size_t len,
                      int *ids, int max_ids)
{
    size_t pool_cap = len * 4 + 4096;
    char *pool = mh_alloc(pool_cap);
    size_t pool_used = 0;
    sym_t *sym = mh_alloc(sizeof(sym_t) * (len + 1));
    int *sid = mh_alloc(sizeof(int) * (len + 1));
    int *nxt = mh_alloc(sizeof(int) * (len + 1));
    int *prv = mh_alloc(sizeof(int) * (len + 1));
    int *prank = mh_alloc(sizeof(int) * (len + 1));
    int *pcid = mh_alloc(sizeof(int) * (len + 1));
    if (!pool || !sym || !sid || !nxt || !prv || !prank || !pcid) {
        free(pool); free(sym); free(sid); free(nxt); free(prv); free(prank); free(pcid);
        return 0;
    }
    int ns = 0;

    for (size_t i = 0; i < len;) {
        if (t->gpt2) {
            const char *m = t->b2s[(unsigned char)text[i]];
            size_t ml = strlen(m);
            char *s = pool + pool_used;
            memcpy(s, m, ml + 1);
            pool_used += ml + 1;
            sym[ns].p = s;
            sym[ns].len = (int)ml;
            ns++;
            i++;
            continue;
        }
        if (t->spm && text[i] == ' ') {
            char *s = pool + pool_used;
            s[0] = (char)0xE2; s[1] = (char)0x96; s[2] = (char)0x81; s[3] = 0;
            pool_used += 4;
            sym[ns].p = s;
            sym[ns].len = 3;
            ns++;
            i++;
            continue;
        }
        int clen = 1;
        unsigned char c = (unsigned char)text[i];
        if (c >= 0xF0) clen = 4;
        else if (c >= 0xE0) clen = 3;
        else if (c >= 0xC0) clen = 2;
        if (i + (size_t)clen > len) clen = 1;
        char *s = pool + pool_used;
        memcpy(s, text + i, (size_t)clen);
        s[clen] = 0;
        pool_used += (size_t)clen + 1;
        sym[ns].p = s;
        sym[ns].len = clen;
        ns++;
        i += (size_t)clen;
    }

    bpe_t b;
    b.t = t;
    b.sym = sym;
    b.sid = sid;
    b.nxt = nxt;
    b.prv = prv;
    b.prank = prank;
    b.pcid = pcid;
    for (int i = 0; i < ns; i++) {
        sid[i] = tok_lookup(t, sym[i].p);
        nxt[i] = i + 1 < ns ? i + 1 : -1;
        prv[i] = i - 1;
    }
    for (int i = 0; i < ns; i++) pair_update(&b, i);

    /* greedy lowest-rank pair merges; a merge counts only when the merged piece
     * is in the vocabulary, so no text is dropped */
    for (;;) {
        int best = 0x7FFFFFFF;
        for (int i = 0; i >= 0; i = nxt[i]) {
            if (nxt[i] < 0) break;
            if (prank[i] < best) best = prank[i];
        }
        if (best == 0x7FFFFFFF) break;
        for (int i = 0; i >= 0;) {
            const int j = nxt[i];
            if (j < 0) break;
            if (prank[i] != best) { i = nxt[i]; continue; }
            /* merge j into i. The joined text is a piece the vocabulary already
             * holds, so the symbol points at that piece: no text is copied and
             * the pool only ever holds the first symbols. */
            sid[i] = pcid[i];
            sym[i].p = tok_piece(t, sid[i]);
            sym[i].len = (int)strlen(sym[i].p);
            nxt[i] = nxt[j];
            if (nxt[j] >= 0) prv[nxt[j]] = i;
            ns--;
            pair_update(&b, prv[i]);
            pair_update(&b, i);
        }
    }

    int count = 0;
    for (int i = 0; i >= 0 && count < max_ids; i = nxt[i]) {
        if (sid[i] >= 0) {
            ids[count++] = sid[i];
            continue;
        }
        /* byte fallback */
        for (int k = 0; k < sym[i].len && count < max_ids; k++) {
            char tok[16];
            snprintf(tok, sizeof tok, "<0x%02X>", (unsigned char)sym[i].p[k]);
            int bid = tok_lookup(t, tok);
            if (bid >= 0) ids[count++] = bid;
        }
    }
    free(pool);
    free(sym);
    free(sid); free(nxt); free(prv); free(prank); free(pcid);
    return count;
}

/* ---- deepseek-coder pre-tokenizer ----------------------------------------
 * The model's tokenizer.json splits the text before the byte level BPE:
 *   [\r\n], \s?\p{L}+, \s?\p{P}+, [CJK]+, \p{N} (each digit alone)
 * Each piece then runs its own merges. Without this, a run of spaces joined the
 * wrong side: "  read_file" became "  "+"read" instead of " "+" read". */

typedef struct {
    size_t s, e;
} dsc_piece;

static int dsc_ws(uint32_t c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
           c == 0x85 || c == 0xA0 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int dsc_cjk(uint32_t c)
{
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x0800 && c <= 0x4E00) ||
           (c >= 0xAC00 && c <= 0xD7FF);
}

/* ASCII punctuation exactly as the tokenizer's \p{P}, plus the main non-ASCII
 * blocks. Symbols such as = + $ are \p{S} and stay outside the split. */
static int dsc_punct(uint32_t c)
{
    if (c < 0x80)
        return (c >= 0x21 && c <= 0x23) || (c >= 0x25 && c <= 0x2A) ||
               (c >= 0x2C && c <= 0x2F) || (c >= 0x3A && c <= 0x3B) ||
               (c >= 0x3F && c <= 0x40) || (c >= 0x5B && c <= 0x5D) ||
               c == 0x5F || c == 0x7B || c == 0x7D;
    if (c == 0xA1 || c == 0xAB || c == 0xB7 || c == 0xBB || c == 0xBF) return 1;
    if (c >= 0x2010 && c <= 0x2027) return 1;
    if (c >= 0x2030 && c <= 0x205E) return 1;
    if (c >= 0x3001 && c <= 0x3003) return 1;
    if (c >= 0x3008 && c <= 0x3011) return 1;
    if (c >= 0x3014 && c <= 0x301F) return 1;
    if (c >= 0xFF01 && c <= 0xFF0F) return 1;
    if (c >= 0xFF1A && c <= 0xFF20) return 1;
    if (c >= 0xFF3B && c <= 0xFF40) return 1;
    if (c >= 0xFF5B && c <= 0xFF65) return 1;
    return 0;
}

static int dsc_letter(uint32_t c)
{
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
    if (c < 0x80) return 0;
    if (dsc_cjk(c)) return 1;
    if (dsc_ws(c) || dsc_punct(c) || (c >= '0' && c <= '9')) return 0;
    return 1;   /* Latin-1 letters, Greek, Cyrillic, ... */
}

static int dsc_class(int kind, uint32_t c)
{
    return kind == 1 ? dsc_letter(c) : kind == 2 ? dsc_punct(c) : dsc_cjk(c);
}

/* one code point at text[*pos..e), *pos moved past it */
static uint32_t dsc_next(const char *text, size_t e, size_t *pos)
{
    const unsigned char *p = (const unsigned char *)text + *pos;
    size_t avail = e - *pos;
    uint32_t cp = p[0];
    size_t cl = 1;
    if (cp >= 0xF0 && avail >= 4) {
        cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
             ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        cl = 4;
    } else if (cp >= 0xE0 && avail >= 3) {
        cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        cl = 3;
    } else if (cp >= 0xC0 && avail >= 2) {
        cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        cl = 2;
    }
    *pos += cl;
    return cp;
}

static void dsc_emit(dsc_piece *out, int *n, size_t cap, size_t s, size_t e)
{
    if (s < e && (size_t)*n < cap) {
        out[*n].s = s;
        out[*n].e = e;
        (*n)++;
    }
}

/* [\r\n]: each line break is a piece of its own */
static void dsc_newline(const char *text, size_t s, size_t e, dsc_piece *out, int *n, size_t cap)
{
    size_t run = s;
    for (size_t i = s; i < e; i++) {
        if (text[i] != '\r' && text[i] != '\n') continue;
        dsc_emit(out, n, cap, run, i);
        dsc_emit(out, n, cap, i, i + 1);
        run = i + 1;
    }
    dsc_emit(out, n, cap, run, e);
}

/* \s?\p{L}+ (kind 1), \s?\p{P}+ (kind 2), CJK run (kind 3) */
static void dsc_words(const char *text, size_t s, size_t e, int kind,
                      dsc_piece *out, int *n, size_t cap)
{
    size_t i = s, run = s;
    while (i < e) {
        size_t p = i;
        uint32_t c = dsc_next(text, e, &p);
        size_t m1 = 0;
        if (dsc_class(kind, c)) {
            m1 = p;
            while (m1 < e) {
                size_t q = m1;
                if (!dsc_class(kind, dsc_next(text, e, &q))) break;
                m1 = q;
            }
        } else if (kind != 3 && dsc_ws(c)) {
            size_t q = p;
            if (p < e && dsc_class(kind, dsc_next(text, e, &q))) {
                m1 = q;
                while (m1 < e) {
                    size_t r = m1;
                    if (!dsc_class(kind, dsc_next(text, e, &r))) break;
                    m1 = r;
                }
            }
        }
        if (m1 > 0) {
            dsc_emit(out, n, cap, run, i);
            dsc_emit(out, n, cap, i, m1);
            i = m1;
            run = i;
        } else {
            i = p;
        }
    }
    dsc_emit(out, n, cap, run, e);
}

/* \p{N}: every digit is a piece of its own */
static void dsc_digits(const char *text, size_t s, size_t e, dsc_piece *out, int *n, size_t cap)
{
    size_t run = s, i = s;
    while (i < e) {
        size_t p = i;
        uint32_t c = dsc_next(text, e, &p);
        if (c >= '0' && c <= '9') {
            dsc_emit(out, n, cap, run, i);
            dsc_emit(out, n, cap, i, p);
            run = p;
        }
        i = p;
    }
    dsc_emit(out, n, cap, run, e);
}

/* ---- general pre-tokenizers ---------------------------------------------
 * The families below follow tokenizer.ggml.pre. They are hand-written scans of
 * the common HuggingFace split regexes: no regex library is linked. Each piece
 * goes through the BPE merges on its own, so a merge cannot cross a word,
 * number, punctuation or newline boundary the model never saw in training. */

static int pre_is_mark(uint32_t c)
{
    return (c >= 0x0300 && c <= 0x036F) || (c >= 0x0483 && c <= 0x0489) ||
           (c >= 0x0591 && c <= 0x05BD) || (c >= 0x064B && c <= 0x065F) ||
           (c >= 0x0900 && c <= 0x0903) || (c >= 0x093A && c <= 0x094F) ||
           (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
           (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE20 && c <= 0xFE2F);
}

static int pre_is_num(uint32_t c)
{
    if (c >= '0' && c <= '9') return 1;
    return (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9) ||
           (c >= 0x0966 && c <= 0x096F) || (c >= 0x09E6 && c <= 0x09EF) ||
           (c >= 0x0A66 && c <= 0x0A6F) || (c >= 0x0BE6 && c <= 0x0BEF) ||
           (c >= 0x0C66 && c <= 0x0C6F) || (c >= 0x0E50 && c <= 0x0E59) ||
           (c >= 0x1040 && c <= 0x1049) || (c >= 0xFF10 && c <= 0xFF19);
}

static int pre_is_lower(uint32_t c)
{
    if (c >= 'a' && c <= 'z') return 1;
    if (c == 0xDF || (c >= 0xE0 && c <= 0xF6) || (c >= 0xF8 && c <= 0xFF)) return 1;
    if (c >= 0x03B1 && c <= 0x03C9) return 1;
    if (c >= 0x0430 && c <= 0x044F) return 1;
    if (c >= 0x0561 && c <= 0x0586) return 1;
    return 0;
}

static size_t pre_cp_end(const char *text, size_t e, size_t i)
{
    size_t p = i;
    (void)dsc_next(text, e, &p);
    return p > i ? p : i + 1;
}

static int pre_letter_class(uint32_t c, int marks)
{
    return dsc_letter(c) || (marks && pre_is_mark(c));
}

static int pre_other_class(uint32_t c, int marks)
{
    return !dsc_ws(c) && !dsc_letter(c) && !pre_is_num(c) &&
           !(marks && pre_is_mark(c));
}

/* contraction alternative at the start of a word: 's 't 're 've 'm 'll 'd,
 * case-insensitive, as in the GPT-2 and Llama 3 split regexes */
static size_t pre_contraction(const char *text, size_t e, size_t i)
{
    if (text[i] != '\'' || i + 1 >= e) return 0;
    char a = text[i + 1];
    if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if (i + 2 < e) {
        char b = text[i + 2];
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
            (a == 'l' && b == 'l')) return i + 3;
    }
    return 0;
}

/* [^\r\n\p{L}\p{N}]?\p{L}+ : one optional non-letter prefix, then letters */
static size_t pre_word_opt(const char *text, size_t e, size_t i, int marks)
{
    size_t p = i;
    uint32_t c = dsc_next(text, e, &p);
    if (pre_letter_class(c, marks)) {
        while (p < e) {
            size_t q = p;
            uint32_t d = dsc_next(text, e, &q);
            if (!pre_letter_class(d, marks)) break;
            p = q;
        }
        return p;
    }
    if (c == '\r' || c == '\n' || pre_is_num(c)) return 0;
    if (p >= e) return 0;
    size_t q = p;
    uint32_t d = dsc_next(text, e, &q);
    if (!pre_letter_class(d, marks)) return 0;
    p = q;
    while (p < e) {
        size_t r = p;
        uint32_t x = dsc_next(text, e, &r);
        if (!pre_letter_class(x, marks)) break;
        p = r;
    }
    return p;
}

/* GPT-2's optional-space word alternative */
static size_t pre_word_gpt(const char *text, size_t e, size_t i)
{
    size_t p = i;
    if (text[p] == ' ') {
        p++;
        if (p >= e) return 0;
    }
    size_t q = p;
    uint32_t c = dsc_next(text, e, &q);
    if (!dsc_letter(c)) return 0;
    p = q;
    while (p < e) {
        size_t r = p;
        uint32_t d = dsc_next(text, e, &r);
        if (!dsc_letter(d)) break;
        p = r;
    }
    return p;
}

/* ?[^\s\p{L}\p{N}]+[\r\n]* (or with '/'), the punctuation and symbol run */
static size_t pre_other_opt(const char *text, size_t e, size_t i, int marks,
                            int trail_slash)
{
    size_t p = i;
    if (text[i] == ' ') {
        p = i + 1;
        if (p >= e) return 0;
    }
    size_t q = p;
    uint32_t c = dsc_next(text, e, &q);
    if (!pre_other_class(c, marks)) return 0;
    p = q;
    while (p < e) {
        size_t r = p;
        uint32_t d = dsc_next(text, e, &r);
        if (!pre_other_class(d, marks)) break;
        p = r;
    }
    while (p < e) {
        unsigned char ch = (unsigned char)text[p];
        if (ch != '\r' && ch != '\n' && !(trail_slash && ch == '/')) break;
        p++;
    }
    return p;
}

/* \p{N}{max_digits}, with max_digits 0 for a whole number run */
static size_t pre_numbers(const char *text, size_t e, size_t i, int max_digits)
{
    size_t p = i;
    int n = 0;
    while (p < e) {
        size_t q = p;
        uint32_t c = dsc_next(text, e, &q);
        if (!pre_is_num(c)) break;
        p = q;
        n++;
        if (max_digits > 0 && n >= max_digits) break;
    }
    return n > 0 ? p : 0;
}

/* whitespace alternatives shared by the GPT-2/Llama/Qwen/Tekken regexes:
 *   \s*[\r\n]+   whitespace that ends at the last newline in the run
 *   \s+(?!\S)    a run before a word loses its last character (all but one
 *                space splits off as its own piece)
 *   \s+          every other whitespace run */
static size_t pre_whitespace(const char *text, size_t e, size_t i, int mode)
{
    size_t p = i, prev = i, last_nl = i;
    while (p < e) {
        size_t q = p;
        uint32_t c = dsc_next(text, e, &q);
        if (!dsc_ws(c)) break;
        prev = p;
        p = q;
        if (c == '\r' || c == '\n') last_nl = p;
    }
    if (p == i) return 0;
    if (mode == 0) return last_nl > i ? last_nl : 0;         /* \s*[\r\n]+ */
    if (mode == 1) {                                         /* \s+(?!\S) */
        if (p >= e) return p;                               /* run reaches text end */
        return prev > i ? prev : 0;                         /* drop the last cp */
    }
    return p;                                               /* \s+ */
}

static size_t pre_tekken_word(const char *text, size_t e, size_t i)
{
    size_t p = i;
    uint32_t c = dsc_next(text, e, &p);
    if (!pre_letter_class(c, 1)) {
        if (c == '\r' || c == '\n' || pre_is_num(c)) return 0;
        if (p >= e) return 0;
        size_t q = p;
        uint32_t d = dsc_next(text, e, &q);
        if (!pre_letter_class(d, 1)) return 0;
        p = q;
        c = d;
    }
    /* First group: lowercase/marks, or upper/marks followed by lower/marks */
    size_t j = p;
    if (pre_is_lower(c) || pre_is_mark(c)) {
        while (j < e) {
            size_t q = j;
            uint32_t d = dsc_next(text, e, &q);
            if (!(pre_is_lower(d) || pre_is_mark(d))) break;
            j = q;
        }
        return j;
    }
    while (j < e) {
        size_t q = j;
        uint32_t d = dsc_next(text, e, &q);
        if (pre_is_lower(d)) break;
        if (!pre_letter_class(d, 1)) { j = j; break; }
        j = q;
    }
    if (j < e) {
        size_t q = j;
        uint32_t d = dsc_next(text, e, &q);
        if (pre_is_lower(d)) {
            j = q;
            while (j < e) {
                size_t r = j;
                uint32_t x = dsc_next(text, e, &r);
                if (!(pre_is_lower(x) || pre_is_mark(x))) break;
                j = r;
            }
        }
    }
    return j;
}

static size_t pre_next_piece(tok_pre_kind kind, const char *text, size_t e, size_t i)
{
    if (kind == TOK_PRE_GEMMA4) {
        if (text[i] == '\n') {
            size_t p = i;
            while (p < e && text[p] == '\n') p++;
            return p;
        }
        size_t p = i;
        while (p < e && text[p] != '\n') p++;
        return p;
    }
    if (kind == TOK_PRE_GPT2) {
        size_t c = pre_contraction(text, e, i);
        if (c) return c;
        if (text[i] == ' ') {
            size_t p = i + 1;
            if (p < e) {
                size_t q = p;
                uint32_t ch = dsc_next(text, e, &q);
                if (dsc_letter(ch)) {
                    while (q < e) {
                        size_t r = q; uint32_t d = dsc_next(text, e, &r);
                        if (!dsc_letter(d)) break;
                        q = r;
                    }
                    return q;
                }
                if (pre_is_num(ch)) return pre_numbers(text, e, p, 0);
                if (pre_other_class(ch, 0)) return pre_other_opt(text, e, i, 0, 0);
            }
        }
        size_t p = pre_word_gpt(text, e, i);
        if (p) return p;
        p = pre_numbers(text, e, i, 0);
        if (p) return p;
        p = pre_other_opt(text, e, i, 0, 0);
        if (p) return p;
        p = pre_whitespace(text, e, i, 1);
        if (p) return p;
        p = pre_whitespace(text, e, i, 2);
        if (p) return p;
        return pre_cp_end(text, e, i);
    }
    if (kind == TOK_PRE_TEKKEN) {
        size_t p = pre_tekken_word(text, e, i);
        if (p) return p;
        p = pre_numbers(text, e, i, 1);
        if (p) return p;
        p = pre_other_opt(text, e, i, 0, 1);
        if (p) return p;
        p = pre_whitespace(text, e, i, 0);
        if (p) return p;
        p = pre_whitespace(text, e, i, 1);
        if (p) return p;
        p = pre_whitespace(text, e, i, 2);
        if (p) return p;
        return pre_cp_end(text, e, i);
    }
    /* LLAMA3, QWEN2, QWEN35 */
    int marks = kind == TOK_PRE_QWEN35;
    int digits = kind == TOK_PRE_LLAMA3 ? 3 : 1;
    size_t p = pre_contraction(text, e, i);
    if (p) return p;
    p = pre_word_opt(text, e, i, marks);
    if (p) return p;
    p = pre_numbers(text, e, i, digits);
    if (p) return p;
    p = pre_other_opt(text, e, i, marks, 0);
    if (p) return p;
    p = pre_whitespace(text, e, i, 0);
    if (p) return p;
    p = pre_whitespace(text, e, i, 1);
    if (p) return p;
    p = pre_whitespace(text, e, i, 2);
    if (p) return p;
    return pre_cp_end(text, e, i);
}

static int encode_plain_split(const mh_tokenizer *t, const char *text, size_t len,
                              int *ids, int max_ids)
{
    dsc_piece *a = mh_alloc(sizeof(dsc_piece) * (len + 1));
    if (!a) return encode_bpe(t, text, len, ids, max_ids);
    int n = 0;
    for (size_t i = 0; i < len && n < (int)len + 1;) {
        size_t j = pre_next_piece((tok_pre_kind)t->pre, text, len, i);
        if (j <= i) j = pre_cp_end(text, len, i);
        a[n].s = i;
        a[n].e = j;
        n++;
        i = j;
    }
    int count = 0;
    for (int k = 0; k < n && count < max_ids; k++)
        count += encode_bpe(t, text + a[k].s, a[k].e - a[k].s, ids + count, max_ids - count);
    free(a);
    return count;
}

/* split text into pre-tokenizer pieces, then run the merges on each piece */
static int encode_plain_pre(const mh_tokenizer *t, const char *text, size_t len,
                            int *ids, int max_ids)
{
    dsc_piece *a = mh_alloc(sizeof(dsc_piece) * (len + 1));
    dsc_piece *b = mh_alloc(sizeof(dsc_piece) * (len + 1));
    if (!a || !b) {
        free(a); free(b);
        return encode_bpe(t, text, len, ids, max_ids);
    }
    int n = 1;
    a[0].s = 0;
    a[0].e = len;
    for (int step = 0; step < 5; step++) {
        int m = 0;
        for (int k = 0; k < n; k++) {
            if (step == 0) dsc_newline(text, a[k].s, a[k].e, b, &m, len + 1);
            else if (step == 4) dsc_digits(text, a[k].s, a[k].e, b, &m, len + 1);
            else dsc_words(text, a[k].s, a[k].e, step == 1 ? 1 : step == 2 ? 2 : 3, b, &m, len + 1);
        }
        dsc_piece *tmp = a; a = b; b = tmp;
        n = m;
    }
    int count = 0;
    for (int k = 0; k < n && count < max_ids; k++)
        count += encode_bpe(t, text + a[k].s, a[k].e - a[k].s, ids + count, max_ids - count);
    free(a);
    free(b);
    return count;
}

/* one run of plain text, with no control token inside it */
static int encode_plain(const mh_tokenizer *t, const char *text, size_t len,
                        int *ids, int max_ids)
{
    if (len == 0 || max_ids <= 0) return 0;
    if (len > 32768) len = 32768;
    if (t->pre == TOK_PRE_DEEPSEEK_CODER) return encode_plain_pre(t, text, len, ids, max_ids);
    if (t->pre != TOK_PRE_NONE) return encode_plain_split(t, text, len, ids, max_ids);
    return encode_bpe(t, text, len, ids, max_ids);
}

int tok_encode_marked(const mh_tokenizer *t, const char *text, int *ids, int max_ids,
                      mh_tok_mark *marks, int max_marks, int *n_marks)
{
    if (n_marks) *n_marks = 0;
    if (!text || max_ids <= 0) return 0;
    const size_t len = strlen(text);
    if (len == 0) return 0;
    if (t->n_ctrl == 0) return encode_plain(t, text, len, ids, max_ids);

    /* split the text at control tokens: each one becomes its own id, and the
     * text between them goes through the byte level merges as before */
    char *run = mh_alloc(len + 1);
    if (!run) return encode_plain(t, text, len, ids, max_ids);
    size_t rl = 0;
    int count = 0;
    int nmarks = 0, n_marks_cap = marks ? max_marks : 0;
    for (size_t i = 0; i < len;) {
        int hit = -1;
        size_t hl = 0;
        if (t->ctrl_start[(unsigned char)text[i]]) {
            for (int c = 0; c < t->n_ctrl; c++) {
                const char *piece = t->g->tokens[t->ctrl[c]];
                const size_t pl = strlen(piece);
                if (pl > 0 && i + pl <= len && memcmp(text + i, piece, pl) == 0) {
                    hit = c;
                    hl = pl;
                    break;
                }
            }
        }
        if (hit >= 0) {
            if (rl > 0 && count < max_ids) {
                count += encode_plain(t, run, rl, ids + count, max_ids - count);
                rl = 0;
            }
            /* the ids so far are the encode of the text before this token */
            if (marks && nmarks < n_marks_cap) {
                marks[nmarks].off = i;
                marks[nmarks].n_ids = count;
                nmarks++;
            }
            if (count < max_ids) ids[count++] = t->ctrl[hit];
            i += hl;
        } else {
            run[rl++] = text[i++];
        }
    }
    if (rl > 0 && count < max_ids)
        count += encode_plain(t, run, rl, ids + count, max_ids - count);
    free(run);
    if (n_marks) *n_marks = nmarks;
    return count;
}

int tok_encode(const mh_tokenizer *t, const char *text, int *ids, int max_ids)
{
    return tok_encode_marked(t, text, ids, max_ids, NULL, 0, NULL);
}
