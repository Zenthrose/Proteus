/* gguf.c - GGUF container reader. Written from the container layout, no engine code. */
#include "model/gguf.h"

#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/core.h"

enum {
    GV_U8 = 0, GV_I8 = 1, GV_U16 = 2, GV_I16 = 3, GV_U32 = 4, GV_I32 = 5,
    GV_F32 = 6, GV_BOOL = 7, GV_STRING = 8, GV_ARRAY = 9, GV_U64 = 10,
    GV_I64 = 11, GV_F64 = 12
};

typedef struct {
    int fd;
    uint64_t pos;
    unsigned char buf[1 << 16];
    uint64_t base;
    size_t len;
} rd_t;

/* Limits and checked arithmetic. Every number that comes out of the file is
 * untrusted: a wrapped sum could turn a huge tensor into a small one, or put
 * it inside the file when it is not. */
#define MH_GGUF_MAX_DIM   (1ull << 28)   /* one tensor side */
#define MH_GGUF_MAX_ELEMS (1ull << 32)   /* one whole tensor */
#define MH_GGUF_MAX_KV    (1ull << 20)   /* metadata entries */
#define MH_GGUF_MAX_ALIGN (1ull << 20)

static int mul_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    return __builtin_mul_overflow(a, b, out) ? -1 : 0;
}

static int add_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    return __builtin_add_overflow(a, b, out) ? -1 : 0;
}

/* a hyperparameter key is "<arch>.<suffix>"; match on the suffix so every
 * architecture (llama, qwen2, gemma...) reads the same field. */
static int key_is(const char *key, const char *suffix)
{
    size_t lk = strlen(key), ls = strlen(suffix);
    if (lk <= ls + 1) return 0;
    if (key[lk - ls - 1] != '.') return 0;
    return strcmp(key + lk - ls, suffix) == 0;
}

static int rd_take(rd_t *r, void *dst, size_t n)
{
    if (n > sizeof r->buf) {
        if (r->pos > (uint64_t)INT64_MAX - n) return -1;
        size_t done = 0;
        while (done < n) {
            ssize_t got = pread(r->fd, (char *)dst + done, n - done, (off_t)(r->pos + done));
            if (got <= 0) return -1;
            done += (size_t)got;
        }
        r->pos += n;
        r->base = 0;
        r->len = 0;
        return 0;
    }
    /* The bounds are written as a subtraction, never as base + len or pos + n:
     * both of those wrap when a hostile file has pushed the position close to
     * 2^64, and a wrapped test would copy from far outside the buffer. */
    size_t off = r->pos >= r->base ? (size_t)(r->pos - r->base) : r->len + 1;
    if (off > r->len || n > sizeof r->buf || n > r->len - off) {
        ssize_t got = pread(r->fd, r->buf, sizeof r->buf, (off_t)r->pos);
        if (got <= 0) return -1;
        r->base = r->pos;
        r->len = (size_t)got;
        if (n > r->len) return -1;
        off = 0;
    }
    memcpy(dst, r->buf + off, n);
    r->pos += n;
    return 0;
}

static int rd_u32(rd_t *r, uint32_t *v) { return rd_take(r, v, 4); }
static int rd_u64(rd_t *r, uint64_t *v) { return rd_take(r, v, 8); }

static int rd_string(rd_t *r, char **out, size_t cap_hint)
{
    uint64_t len = 0;
    if (rd_u64(r, &len) != 0) return -1;
    if (len > (1u << 20)) return -1;
    char *s = mh_alloc((size_t)len + 1);
    if (rd_take(r, s, (size_t)len) != 0) { free(s); return -1; }
    s[len] = 0;
    (void)cap_hint;
    *out = s;
    return 0;
}

static int rd_skip(rd_t *r, uint64_t n)
{
    uint64_t pos = 0;
    if (add_ovf(r->pos, n, &pos) != 0) return -1;
    r->pos = pos;
    return 0;
}

static size_t value_size(int type)
{
    switch (type) {
    case GV_U8: case GV_I8: case GV_BOOL: return 1;
    case GV_U16: case GV_I16: return 2;
    case GV_U32: case GV_I32: case GV_F32: return 4;
    case GV_U64: case GV_I64: case GV_F64: return 8;
    default: return 0;
    }
}

/* skip any value of a given type, arrays included */
static int skip_value(rd_t *r, int type)
{
    if (type == GV_STRING) {
        uint64_t len;
        if (rd_u64(r, &len) != 0) return -1;
        return rd_skip(r, len);
    }
    if (type == GV_ARRAY) {
        uint32_t inner;
        uint64_t count;
        if (rd_u32(r, &inner) != 0 || rd_u64(r, &count) != 0) return -1;
        size_t vs = value_size(inner);
        if (inner != GV_STRING && vs > 0) {
            uint64_t skip = 0;
            /* count is untrusted: a wrapped product would skip into the middle
             * of the file and desync the whole header parse */
            if (mul_ovf(vs, count, &skip) != 0) return -1;
            return rd_skip(r, skip);
        }
        if (inner == GV_STRING) {
            for (uint64_t i = 0; i < count; i++) {
                if (skip_value(r, GV_STRING) != 0) return -1;
            }
            return 0;
        }
        return -1;
    }
    size_t vs = value_size(type);
    if (!vs) return -1;
    return rd_skip(r, vs);
}

static int read_scalar_f32(rd_t *r, int type, float *out)
{
    switch (type) {
    case GV_F32: { uint32_t u; if (rd_u32(r, &u) != 0) return -1; memcpy(out, &u, 4); return 0; }
    case GV_U32: { uint32_t u; if (rd_u32(r, &u) != 0) return -1; *out = (float)u; return 0; }
    case GV_I32: { int32_t u; if (rd_take(r, &u, 4) != 0) return -1; *out = (float)u; return 0; }
    case GV_F64: { double d; if (rd_take(r, &d, 8) != 0) return -1; *out = (float)d; return 0; }
    default: return -1;
    }
}

/* depth: an array may hold arrays, and a hostile file can nest them until the
 * stack runs out. A real metadata list nests one level. */
static int read_scalar_u32_d(rd_t *r, int type, uint32_t *out, int depth)
{
    /* a per layer list (gemma stores one feed_forward_length per layer) keeps
     * its first value here and the rest is skipped, so any file parses. */
    if (type == GV_ARRAY) {
        if (depth >= 4) return -1;
        uint32_t inner = 0;
        uint64_t n = 0;
        if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
        if (n == 0) return -1;
        /* keep the first value, as the comment above says; the later ones are
         * read only so the stream stays in step */
        uint32_t first = 0;
        for (uint64_t i = 0; i < n; i++) {
            uint32_t v = 0;
            if (read_scalar_u32_d(r, (int)inner, &v, depth + 1) != 0) return -1;
            if (i == 0) first = v;
        }
        *out = first;
        return 0;
    }
    switch (type) {
    case GV_U32: return rd_u32(r, out);
    case GV_I32: { int32_t v; if (rd_take(r, &v, 4) != 0) return -1; *out = (uint32_t)v; return 0; }
    case GV_U64: { uint64_t v; if (rd_u64(r, &v) != 0) return -1; *out = (uint32_t)v; return 0; }
    case GV_BOOL: case GV_U8: { unsigned char v = 0; if (rd_take(r, &v, 1) != 0) return -1; *out = v; return 0; }
    case GV_I8: { signed char v = 0; if (rd_take(r, &v, 1) != 0) return -1; *out = (uint32_t)v; return 0; }
    case GV_U16: { uint16_t v = 0; if (rd_take(r, &v, 2) != 0) return -1; *out = v; return 0; }
    case GV_I16: { int16_t v = 0; if (rd_take(r, &v, 2) != 0) return -1; *out = (uint32_t)v; return 0; }
    default: return -1;
    }
}

static int read_scalar_u32(rd_t *r, int type, uint32_t *out)
{
    return read_scalar_u32_d(r, type, out, 0);
}

static int read_string_array(rd_t *r, char ***arr, int *count)
{
    uint32_t inner;
    uint64_t n;
    if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
    if (inner != GV_STRING) return -1;
    if (n > 1u << 22) return -1;
    char **list = mh_alloc(sizeof(char *) * (n ? n : 1));
    for (uint64_t i = 0; i < n; i++) {
        if (rd_string(r, &list[i], 0) != 0) {
            for (uint64_t j = 0; j < i; j++) free(list[j]);
            free(list);
            return -1;
        }
    }
    *arr = list;
    *count = (int)n;
    return 0;
}

static int read_f32_array(rd_t *r, float **arr, int *count)
{
    uint32_t inner;
    uint64_t n;
    if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
    if (inner != GV_F32 || n > 1u << 22) return -1;
    float *list = mh_alloc(sizeof(float) * (n ? n : 1));
    if (rd_take(r, list, sizeof(float) * n) != 0) { free(list); return -1; }
    *arr = list;
    *count = (int)n;
    return 0;
}

/* three floats, as the vision mean and std are stored. A list of another
 * length keeps the first three, so any file still parses. */
static int read_f32_triple(rd_t *r, float *out)
{
    uint32_t inner;
    uint64_t n;
    if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
    if (inner != GV_F32 || n > 64) return -1;
    float tmp[64];
    if (rd_take(r, tmp, sizeof(float) * n) != 0) return -1;
    for (uint64_t i = 0; i < n && i < 3; i++) out[i] = tmp[i];
    return 0;
}

static int read_i32_array(rd_t *r, int **arr, int *count)
{
    uint32_t inner;
    uint64_t n;
    if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
    if ((inner != GV_I32 && inner != GV_U32) || n > 1u << 22) return -1;
    int *list = mh_alloc(sizeof(int) * (n ? n : 1));
    if (rd_take(r, list, 4 * n) != 0) { free(list); return -1; }
    *arr = list;
    *count = (int)n;
    return 0;
}

/* a list of small whole numbers, whatever width the writer used: a flag list
 * is stored as bools, a layer list as u32, and both mean the same here */
static int read_int_array(rd_t *r, int **arr, int *count)
{
    uint32_t inner;
    uint64_t n;
    if (rd_u32(r, &inner) != 0 || rd_u64(r, &n) != 0) return -1;
    const size_t vs = value_size((int)inner);
    if (!vs || n > 1u << 22) return -1;
    int *list = mh_alloc(sizeof(int) * (n ? n : 1));
    if (!list) return -1;
    for (uint64_t i = 0; i < n; i++) {
        unsigned char b[8];
        if (rd_take(r, b, vs) != 0) { free(list); return -1; }
        switch (inner) {
        case GV_BOOL: case GV_U8: list[i] = b[0]; break;
        case GV_I8: list[i] = (int)(signed char)b[0]; break;
        case GV_U16: { uint16_t v = 0; memcpy(&v, b, 2); list[i] = (int)v; break; }
        case GV_I16: { int16_t v = 0; memcpy(&v, b, 2); list[i] = (int)v; break; }
        case GV_U32: { uint32_t v = 0; memcpy(&v, b, 4); list[i] = (int)v; break; }
        case GV_I32: { int32_t v = 0; memcpy(&v, b, 4); list[i] = (int)v; break; }
        case GV_U64: { uint64_t v = 0; memcpy(&v, b, 8); list[i] = (int)v; break; }
        case GV_I64: { int64_t v = 0; memcpy(&v, b, 8); list[i] = (int)v; break; }
        default: free(list); return -1;
        }
    }
    *arr = list;
    *count = (int)n;
    return 0;
}

const mh_tensor *gguf_find(const mh_gguf *g, const char *name)
{
    for (int i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

static int gguf_read(mh_gguf *g, const char *path, char *err, size_t errcap)
{
    memset(g, 0, sizeof *g);
    g->alignment = 32;
    /* a mixture of experts with no expert_gating_func key is a softmax one
     * (mixtral); deepseek2 and kimi state 2 for sigmoid */
    g->gating_func = 1;
    g->eps = 1e-5f;
    g->rope_theta = 10000.0f;
    g->rope_scale = 1.0f;
    g->rope_factor = 1.0f;
    g->rope_orig_ctx = 0.0f;
    g->rope_beta_fast = 32.0f;
    g->rope_beta_slow = 1.0f;
    g->rope_mscale = 0.0f;
    g->rope_mscale_all_dim = 0.0f;
    g->rope_attn_factor = 1.0f;
    g->rope_low_freq = 1.0f;
    g->rope_high_freq = 4.0f;
    g->bos = 1;
    g->eos = 2;
    /* unknown until the key or the tokenizer type says: a byte level BPE file
     * gets no bos, a sentence piece file gets one. The key wins when it is
     * there. */
    g->add_bos = -1;
    snprintf(g->path, sizeof g->path, "%s", path);

    rd_t r;
    memset(&r, 0, sizeof r);
    r.fd = open(path, O_RDONLY | O_CLOEXEC);
    if (r.fd < 0) {
        snprintf(err, errcap, "cannot open %s", path);
        return -1;
    }

    char magic[4];
    if (rd_take(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        snprintf(err, errcap, "%s is not a GGUF file", path);
        close(r.fd);
        return -1;
    }
    uint32_t version = 0;
    if (rd_u32(&r, &version) != 0 || version < 2) {
        snprintf(err, errcap, "unsupported GGUF version %u", version);
        close(r.fd);
        return -1;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_u64(&r, &n_tensors) != 0 || rd_u64(&r, &n_kv) != 0) {
        snprintf(err, errcap, "truncated GGUF header");
        close(r.fd);
        return -1;
    }
    if (n_kv > MH_GGUF_MAX_KV) {
        snprintf(err, errcap, "%llu metadata entries is more than any real file",
                 (unsigned long long)n_kv);
        close(r.fd);
        return -1;
    }

    for (uint64_t i = 0; i < n_kv; i++) {
        char *key = NULL;
        if (rd_string(&r, &key, 0) != 0) {
            snprintf(err, errcap, "bad metadata key %llu", (unsigned long long)i);
            close(r.fd);
            return -1;
        }
        uint32_t type = 0;
        if (rd_u32(&r, &type) != 0) { free(key); close(r.fd); return -1; }

        int handled = 0;
        if (strcmp(key, "general.architecture") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) { snprintf(g->arch, sizeof g->arch, "%s", s); free(s); handled = 1; }
        } else if (strcmp(key, "general.name") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) { snprintf(g->name, sizeof g->name, "%s", s); free(s); handled = 1; }
        } else if (strcmp(key, "general.alignment") == 0) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->alignment = v ? v : 32; handled = 1; }
        } else if (strcmp(key, "tokenizer.ggml.model") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) { snprintf(g->tok_model, sizeof g->tok_model, "%s", s); free(s); handled = 1; }
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) { snprintf(g->tok_pre, sizeof g->tok_pre, "%s", s); free(s); handled = 1; }
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && type == GV_ARRAY) {
            handled = read_string_array(&r, &g->tokens, &g->n_tokens) == 0;
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && type == GV_ARRAY) {
            handled = read_string_array(&r, &g->merges, &g->n_merges) == 0;
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && type == GV_ARRAY) {
            int c = 0;
            handled = read_f32_array(&r, &g->scores, &c) == 0;
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && type == GV_ARRAY) {
            handled = read_i32_array(&r, &g->tok_types, &g->n_tok_types) == 0;
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->bos = (int)v; handled = 1; }
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->eos = (int)v; handled = 1; }
        } else if (strcmp(key, "tokenizer.ggml.add_bos_token") == 0) {
            uint32_t v = 1;
            if (read_scalar_u32(&r, type, &v) == 0) { g->add_bos = v ? 1 : 0; handled = 1; }
        } else if (strcmp(key, "tokenizer.chat_template") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) {
                free(g->chat_template);
                g->chat_template = s;
                handled = 1;
            }
        } else if (strncmp(key, "clip.audio.", 11) == 0) {
            /* The audio tower has its own sizes: they go into audio_* fields so
             * the vision tower's sizes stay untouched. */
            if (strcmp(key, "clip.audio.projector_type") == 0 && type == GV_STRING) {
                char *s = NULL;
                if (rd_string(&r, &s, 0) == 0) {
                    snprintf(g->audio_type, sizeof g->audio_type, "%s", s);
                    free(s);
                    handled = 1;
                }
            } else if (strcmp(key, "clip.audio.projection_dim") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_proj_dim) == 0;
            } else if (strcmp(key, "clip.audio.embedding_length") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_embd) == 0;
            } else if (strcmp(key, "clip.audio.feed_forward_length") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_ff) == 0;
            } else if (strcmp(key, "clip.audio.block_count") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_layer) == 0;
            } else if (strcmp(key, "clip.audio.attention.head_count") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_head) == 0;
            } else if (strcmp(key, "clip.audio.attention.head_count_kv") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_head_kv) == 0;
            } else if (strcmp(key, "clip.audio.attention.layer_norm_epsilon") == 0) {
                handled = read_scalar_f32(&r, type, &g->audio_eps) == 0;
            } else if (strcmp(key, "clip.audio.num_mel_bins") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_n_mel) == 0;
            } else if (strcmp(key, "clip.audio.window_size") == 0) {
                handled = read_scalar_u32(&r, type, &g->audio_window) == 0;
            }
        } else if (strncmp(key, "clip.gen.", 9) == 0) {
            /* the speech decoder sits next to the audio tower */
            if (strcmp(key, "clip.gen.audio.projector_type") == 0 && type == GV_STRING) {
                char *s = NULL;
                if (rd_string(&r, &s, 0) == 0) {
                    snprintf(g->gen_audio_type, sizeof g->gen_audio_type, "%s", s);
                    free(s);
                    handled = 1;
                }
            } else if (strcmp(key, "clip.gen.audio.sampling.temp") == 0) {
                handled = read_scalar_f32(&r, type, &g->gen_temp) == 0;
            } else if (strcmp(key, "clip.gen.audio.sampling.penalty_repeat") == 0) {
                handled = read_scalar_f32(&r, type, &g->gen_penalty_repeat) == 0;
            } else if (strcmp(key, "clip.gen.audio.sampling.top_k") == 0) {
                uint32_t v = 0;
                handled = read_scalar_u32(&r, type, &v) == 0;
                if (handled) g->gen_top_k = (int)v;
            } else if (strcmp(key, "clip.gen.audio.sampling.penalty_last_n") == 0) {
                uint32_t v = 0;
                handled = read_scalar_u32(&r, type, &v) == 0;
                if (handled) g->gen_penalty_last_n = (int)v;
            }
        } else if (key_is(key, "block_count")) {
            handled = read_scalar_u32(&r, type, &g->n_layer) == 0;
        } else if (key_is(key, "embedding_length")) {
            handled = read_scalar_u32(&r, type, &g->n_embd) == 0;
        } else if (key_is(key, "feed_forward_length")) {
            handled = read_scalar_u32(&r, type, &g->n_ff) == 0;
        } else if (key_is(key, "attention.head_count_kv")) {
            /* a hybrid stack (lfm3) lists one count per layer, with 0 for a
             * layer that has no attention at all. A vision tower states its own
             * count under clip.vision, and it must not replace the text one. */
            if (strncmp(key, "clip.vision.", 12) == 0) {
                handled = read_scalar_u32(&r, type, &g->vision_head_kv) == 0;
            } else if (type == GV_ARRAY) {
                int n = 0;
                if (read_int_array(&r, &g->kv_head, &n) != 0) {
                    snprintf(err, errcap, "bad attention.head_count_kv");
                    free(key);
                    close(r.fd);
                    return -1;
                }
                g->n_kv_head = n;
                for (int i = 0; i < n; i++)
                    if ((uint32_t)g->kv_head[i] > g->n_head_kv)
                        g->n_head_kv = (uint32_t)g->kv_head[i];
                handled = 1;
            } else {
                handled = read_scalar_u32(&r, type, &g->n_head_kv) == 0;
            }
        } else if (key_is(key, "shortconv.l_cache")) {
            handled = read_scalar_u32(&r, type, &g->shortconv) == 0;
        } else if (key_is(key, "attention.head_count")) {
            handled = read_scalar_u32(&r, type, &g->n_head) == 0;
        } else if (key_is(key, "attention.key_length")) {
            handled = read_scalar_u32(&r, type, &g->key_length) == 0;
        } else if (key_is(key, "attention.value_length")) {
            handled = read_scalar_u32(&r, type, &g->value_length) == 0;
        } else if (key_is(key, "context_length")) {
            handled = read_scalar_u32(&r, type, &g->n_ctx) == 0;
        } else if (key_is(key, "attention.layer_norm_rms_epsilon")) {
            handled = read_scalar_f32(&r, type, &g->eps) == 0;
        } else if (key_is(key, "rope.freq_base")) {
            handled = read_scalar_f32(&r, type, &g->rope_theta) == 0;
        } else if (key_is(key, "rope.scale_linear")) {
            handled = read_scalar_f32(&r, type, &g->rope_scale) == 0;
        } else if (key_is(key, "rope.scaling.type") && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) {
                snprintf(g->rope_type_name, sizeof g->rope_type_name, "%s", s);
                char low[32];
                size_t n = strlen(s);
                if (n >= sizeof low) n = sizeof low - 1;
                for (size_t i = 0; i < n; i++) {
                    char c = s[i];
                    low[i] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
                }
                low[n] = 0;
                if (strcmp(low, "none") == 0) g->rope_type = 0;
                else if (strcmp(low, "linear") == 0) g->rope_type = 1;
                else if (strcmp(low, "yarn") == 0) g->rope_type = 2;
                else if (strcmp(low, "llama3") == 0) g->rope_type = 3;
                else if (strcmp(low, "dynamic") == 0) g->rope_type = 4;
                else g->rope_type = -1;
                free(s);
                handled = 1;
            }
        } else if (key_is(key, "rope.scaling.factor")) {
            handled = read_scalar_f32(&r, type, &g->rope_factor) == 0;
        } else if (key_is(key, "rope.scaling.original_context_length")) {
            handled = read_scalar_f32(&r, type, &g->rope_orig_ctx) == 0;
        } else if (key_is(key, "rope.scaling.beta_fast")) {
            handled = read_scalar_f32(&r, type, &g->rope_beta_fast) == 0;
        } else if (key_is(key, "rope.scaling.beta_slow")) {
            handled = read_scalar_f32(&r, type, &g->rope_beta_slow) == 0;
        } else if (key_is(key, "rope.scaling.mscale")) {
            handled = read_scalar_f32(&r, type, &g->rope_mscale) == 0;
        } else if (key_is(key, "rope.scaling.mscale_all_dim")) {
            handled = read_scalar_f32(&r, type, &g->rope_mscale_all_dim) == 0;
        } else if (key_is(key, "rope.scaling.attn_factor")) {
            handled = read_scalar_f32(&r, type, &g->rope_attn_factor) == 0;
        } else if (key_is(key, "rope.scaling.low_freq_factor")) {
            handled = read_scalar_f32(&r, type, &g->rope_low_freq) == 0;
        } else if (key_is(key, "rope.scaling.high_freq_factor")) {
            handled = read_scalar_f32(&r, type, &g->rope_high_freq) == 0;
        } else if (key_is(key, "rope.scaling.finetuned")) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->rope_finetuned = v ? 1 : 0; handled = 1; }
        } else if (key_is(key, "rope.dimension_count")) {
            handled = read_scalar_u32(&r, type, &g->rope_dim) == 0;
        } else if (key_is(key, "attention.kv_lora_rank")) {
            handled = read_scalar_u32(&r, type, &g->kv_lora) == 0;
        } else if (key_is(key, "attention.key_length_mla")) {
            handled = read_scalar_u32(&r, type, &g->k_mla) == 0;
        } else if (key_is(key, "attention.value_length_mla")) {
            handled = read_scalar_u32(&r, type, &g->v_mla) == 0;
        } else if (key_is(key, "expert_count")) {
            handled = read_scalar_u32(&r, type, &g->n_expert) == 0;
        } else if (key_is(key, "expert_used_count")) {
            handled = read_scalar_u32(&r, type, &g->n_expert_used) == 0;
        } else if (key_is(key, "expert_feed_forward_length")) {
            handled = read_scalar_u32(&r, type, &g->n_ff_exp) == 0;
        } else if (key_is(key, "expert_shared_count")) {
            handled = read_scalar_u32(&r, type, &g->n_expert_shared) == 0;
        } else if (key_is(key, "leading_dense_block_count")) {
            handled = read_scalar_u32(&r, type, &g->n_dense) == 0;
        } else if (key_is(key, "expert_weights_scale")) {
            handled = read_scalar_f32(&r, type, &g->expert_scale) == 0;
        } else if (key_is(key, "expert_weights_norm")) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->expert_norm = v ? 1 : 0; handled = 1; }
        } else if (key_is(key, "expert_gating_func")) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->gating_func = (int)v; handled = 1; }
        } else if (key_is(key, "attention.sliding_window")) {
            handled = read_scalar_u32(&r, type, &g->swa_window) == 0;
        } else if (key_is(key, "attention.query_pre_attn_scalar")) {
            handled = read_scalar_f32(&r, type, &g->query_pre_attn_scalar) == 0;
        } else if (key_is(key, "attn_logit_softcapping") ||
                   key_is(key, "attention.logit_softcapping")) {
            handled = read_scalar_f32(&r, type, &g->attn_logit_softcap) == 0;
        } else if (key_is(key, "attention.shared_kv_layers")) {
            handled = read_scalar_u32(&r, type, &g->shared_kv) == 0;
        } else if (key_is(key, "embedding_length_per_layer_input")) {
            handled = read_scalar_u32(&r, type, &g->ple_dim) == 0;
        } else if (key_is(key, "attention.key_length_swa")) {
            handled = read_scalar_u32(&r, type, &g->k_swa) == 0;
        } else if (key_is(key, "attention.value_length_swa")) {
            handled = read_scalar_u32(&r, type, &g->v_swa) == 0;
        } else if (key_is(key, "rope.dimension_count_swa")) {
            handled = read_scalar_u32(&r, type, &g->rd_swa) == 0;
        } else if (key_is(key, "rope.freq_base_swa")) {
            handled = read_scalar_f32(&r, type, &g->rope_theta_swa) == 0;
        } else if (key_is(key, "final_logit_softcapping")) {
            handled = read_scalar_f32(&r, type, &g->logit_softcap) == 0;
        } else if (key_is(key, "rope.dimension_sections")) {
            int *a = NULL, n = 0;
            if (read_int_array(&r, &a, &n) != 0) {
                snprintf(err, errcap, "bad rope.dimension_sections");
                free(key);
                close(r.fd);
                return -1;
            }
            for (int i = 0; i < n && i < 4; i++) g->rope_sect[i] = (uint32_t)(a[i] > 0 ? a[i] : 0);
            free(a);
            handled = 1;
        } else if (key_is(key, "n_deepstack_layers")) {
            handled = read_scalar_u32(&r, type, &g->n_deepstack) == 0;
        } else if (strcmp(key, "clip.has_audio_encoder") == 0) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->has_audio = v ? 1 : 0; handled = 1; }
        } else if (strcmp(key, "clip.projector_type") == 0 && type == GV_STRING) {
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) {
                snprintf(g->mmproj_type, sizeof g->mmproj_type, "%s", s);
                free(s);
                handled = 1;
            }
        } else if (strcmp(key, "clip.vision.projector_type") == 0 && type == GV_STRING) {
            /* some files name the tower only under clip.vision */
            char *s = NULL;
            if (rd_string(&r, &s, 0) == 0) {
                if (!g->mmproj_type[0])
                    snprintf(g->mmproj_type, sizeof g->mmproj_type, "%s", s);
                free(s);
                handled = 1;
            }
        } else if (strcmp(key, "clip.has_vision_encoder") == 0) {
            uint32_t v = 0;
            if (read_scalar_u32(&r, type, &v) == 0) { g->has_vision = v ? 1 : 0; handled = 1; }
        } else if (strcmp(key, "clip.vision.image_size") == 0) {
            handled = read_scalar_u32(&r, type, &g->vision_image_size) == 0;
        } else if (strcmp(key, "clip.vision.patch_size") == 0) {
            handled = read_scalar_u32(&r, type, &g->vision_patch) == 0;
        } else if (strcmp(key, "clip.vision.spatial_merge_size") == 0) {
            handled = read_scalar_u32(&r, type, &g->vision_merge) == 0;
        } else if (strcmp(key, "clip.vision.projection_dim") == 0) {
            handled = read_scalar_u32(&r, type, &g->vision_proj_dim) == 0;
        } else if (strcmp(key, "clip.vision.projector.scale_factor") == 0) {
            handled = read_scalar_u32(&r, type, &g->vision_scale) == 0;
        } else if (strcmp(key, "clip.vision.image_mean") == 0) {
            handled = read_f32_triple(&r, g->vision_mean) == 0;
        } else if (strcmp(key, "clip.vision.image_std") == 0) {
            handled = read_f32_triple(&r, g->vision_std) == 0;
        } else if (strcmp(key, "clip.vision.attention.layer_norm_epsilon") == 0) {
            handled = read_scalar_f32(&r, type, &g->vision_eps) == 0;

        } else if (key_is(key, "attention.sliding_window_pattern")) {
            if (type != GV_ARRAY || read_int_array(&r, &g->swa, &g->n_swa) != 0) {
                snprintf(err, errcap, "bad sliding_window_pattern");
                free(key);
                close(r.fd);
                return -1;
            }
            handled = 1;
        }
        free(key);
        if (!handled && skip_value(&r, (int)type) != 0) {
            snprintf(err, errcap, "bad metadata value type %u", type);
            close(r.fd);
            return -1;
        }
    }

    /* A file without the add_bos_token key follows its tokenizer type, the way
     * llama.cpp decides it: sentence piece adds a bos, byte level bpe does not.
     * Kimi is byte level bpe with no key, and a bos in front of its prompt puts
     * one extra position there the model never saw in training: the reasoning
     * derails a few tokens in.
     *
     * Two byte level families open with their own marker instead, so a bos
     * would come twice: qwen (im_start) and deepseek2 (kimi's im_user). A llama
     * file with a byte level tokenizer and no key (deepseek coder 1.3b) is the
     * other way round: its tokenizer config asks for a bos and its own template
     * opens with the bos token, so it keeps one. */
    /* the tokenizer reads one type per token: a shorter table would be read
     * past its end, so it is dropped when the lengths disagree */
    if (g->tok_types && g->n_tok_types != g->n_tokens) {
        free(g->tok_types);
        g->tok_types = NULL;
        g->n_tok_types = 0;
    }
    if (g->add_bos < 0) {
        const int byte_level = strcmp(g->tok_model, "gpt2") == 0;
        const int own_marker = strstr(g->arch, "qwen") != NULL ||
                               strstr(g->arch, "deepseek2") != NULL;
        g->add_bos = (byte_level && own_marker) ? 0 : 1;
    }

    if (n_tensors > 100000) { close(r.fd); snprintf(err, errcap, "too many tensors"); return -1; }
    /* the header end has to be padded up to the alignment: a bad alignment
     * would make that sum wrap */
    if (g->alignment == 0 || (g->alignment & (g->alignment - 1)) ||
        g->alignment > MH_GGUF_MAX_ALIGN) {
        snprintf(err, errcap, "bad alignment %u", g->alignment);
        close(r.fd);
        return -1;
    }
    g->tensors = mh_alloc(sizeof(mh_tensor) * (n_tensors ? n_tensors : 1));
    for (uint64_t i = 0; i < n_tensors; i++) {
        mh_tensor *t = &g->tensors[i];
        char *name = NULL;
        if (rd_string(&r, &name, 0) != 0) { snprintf(err, errcap, "bad tensor name"); close(r.fd); return -1; }
        /* a name that does not fit would be cut, and two long names would then
         * match each other in gguf_find and load the wrong weights */
        if (strlen(name) >= sizeof t->name) {
            snprintf(err, errcap, "tensor name is over %u bytes: %.40s...",
                     (unsigned)sizeof t->name - 1, name);
            free(name);
            close(r.fd);
            return -1;
        }
        snprintf(t->name, sizeof t->name, "%s", name);
        free(name);
        uint32_t nd = 0;
        if (rd_u32(&r, &nd) != 0 || nd == 0 || nd > 4) {
            snprintf(err, errcap, "bad tensor dims for %s", t->name);
            close(r.fd);
            return -1;
        }
        t->n_dims = nd;
        for (uint32_t d = 0; d < nd; d++) {
            if (rd_u64(&r, &t->ne[d]) != 0) { snprintf(err, errcap, "bad tensor dims"); close(r.fd); return -1; }
            if (t->ne[d] > MH_GGUF_MAX_DIM) {
                snprintf(err, errcap, "tensor %s dim %u is %llu, past the limit",
                         t->name, d, (unsigned long long)t->ne[d]);
                close(r.fd);
                return -1;
            }
        }
        uint32_t type = 0;
        uint64_t off = 0;
        if (rd_u32(&r, &type) != 0 || rd_u64(&r, &off) != 0) {
            snprintf(err, errcap, "bad tensor header for %s", t->name);
            close(r.fd);
            return -1;
        }
        t->type = (int)type;
        t->offset = off; /* relative, fixed below */
        t->nbytes = 0;
    }
    g->n_tensors = (int)n_tensors;
    {
        uint64_t top = 0;
        if (add_ovf(r.pos, (uint64_t)g->alignment - 1, &top) != 0) {
            snprintf(err, errcap, "header offset overflows");
            close(r.fd);
            return -1;
        }
        g->data_start = top / g->alignment * g->alignment;
    }
    for (int i = 0; i < g->n_tensors; i++) {
        mh_tensor *t = &g->tensors[i];
        /* four checked steps, so no product can wrap into a small tensor */
        uint64_t elems = 1;
        for (int d = 0; d < 4; d++) {
            const uint64_t v = t->ne[d] ? t->ne[d] : 1;
            if (mul_ovf(elems, v, &elems) != 0) {
                snprintf(err, errcap, "tensor %s element count overflows", t->name);
                close(r.fd);
                return -1;
            }
        }
        if (elems > MH_GGUF_MAX_ELEMS) {
            snprintf(err, errcap, "tensor %s has %llu elements, past the limit",
                     t->name, (unsigned long long)elems);
            close(r.fd);
            return -1;
        }
        const mh_type_info *ti = mh_type(t->type);
        if (!ti) {
            snprintf(err, errcap, "unsupported tensor type %d for %s", t->type, t->name);
            close(r.fd);
            return -1;
        }
        if (elems % (uint64_t)ti->block_elems) {
            snprintf(err, errcap, "tensor %s size %llu is not a multiple of its block",
                     t->name, (unsigned long long)elems);
            close(r.fd);
            return -1;
        }
        uint64_t nb = 0;
        if (mul_ovf(elems / (uint64_t)ti->block_elems, ti->block_bytes, &nb) != 0 ||
            nb > SIZE_MAX) {
            snprintf(err, errcap, "tensor %s byte count overflows", t->name);
            close(r.fd);
            return -1;
        }
        t->nbytes = (size_t)nb;
        uint64_t abs_off = 0;
        if (add_ovf(g->data_start, t->offset, &abs_off) != 0) {
            snprintf(err, errcap, "tensor %s offset overflows", t->name);
            close(r.fd);
            return -1;
        }
        t->offset = abs_off;
    }
    /* every tensor must sit inside the file: a truncated or hostile file then
     * fails here, not in the middle of a run */
    {
        struct stat st;
        if (fstat(r.fd, &st) == 0 && st.st_size > 0) {
            uint64_t total = (uint64_t)st.st_size;
            for (int i = 0; i < g->n_tensors; i++) {
                const mh_tensor *t = &g->tensors[i];
                if (t->offset > total || (uint64_t)t->nbytes > total - t->offset) {
                    snprintf(err, errcap, "tensor %s runs past the end of %s", t->name, path);
                    close(r.fd);
                    return -1;
                }
            }
        }
    }
    close(r.fd);

    /* a file with no block_count is not a text model (a vision or audio
     * projector). It still parses here, so --inspect can say what it is. */
    if (g->n_head_kv == 0) g->n_head_kv = g->n_head;
    if (g->arch[0] == 0) snprintf(g->arch, sizeof g->arch, "llama");
    if (!(g->rope_scale > 0.0f)) g->rope_scale = 1.0f;
    if (!(g->rope_factor > 0.0f)) g->rope_factor = 1.0f;
    if (g->rope_type == 1 && g->rope_factor > 0.0f && g->rope_scale == 1.0f)
        g->rope_scale = g->rope_factor;
    if (g->rope_type < 0) {
        snprintf(err, errcap, "unsupported rope scaling type \"%s\"", g->rope_type_name);
        return -1;
    }
    return 0;
}

void gguf_free(mh_gguf *g)
{
    for (int i = 0; i < g->n_tokens; i++) free(g->tokens[i]);
    for (int i = 0; i < g->n_merges; i++) free(g->merges[i]);
    free(g->tokens);
    free(g->merges);
    free(g->scores);
    free(g->tok_types);
    free(g->swa);
    free(g->kv_head);
    free(g->chat_template);
    free(g->tensors);
    memset(g, 0, sizeof *g);
}

static int find_idx(const mh_gguf *g, const char *fmt, int layer, char *err, size_t errcap)
{
    char name[96];
    if (layer < 0) snprintf(name, sizeof name, "%s", fmt);
    else snprintf(name, sizeof name, fmt, layer);
    for (int i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return i;
    snprintf(err, errcap, "missing tensor %s", name);
    return -1;
}

static int find_idx_opt(const mh_gguf *g, const char *fmt, int layer)
{
    char name[96];
    if (layer < 0) snprintf(name, sizeof name, "%s", fmt);
    else snprintf(name, sizeof name, fmt, layer);
    for (int i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return i;
    return -1;
}

int gguf_load(mh_gguf *g, const char *path, char *err, size_t errcap)
{
    /* A failed parse has already stored part of the metadata (the token list,
     * the scores), and every error return in the reader only closes the file.
     * Freeing here keeps a bad file from leaking on every attempt. */
    if (gguf_read(g, path, err, errcap) != 0) {
        gguf_free(g);
        return -1;
    }
    return 0;
}

int mh_model_load(mh_model *m, const char *path, char *err, size_t errcap)
{
    memset(m, 0, sizeof *m);
    if (gguf_load(&m->g, path, err, errcap) != 0) return -1;
    const mh_gguf *g = &m->g;
    /* n_layer is untrusted. Past this the per-layer index arrays alone would
     * need more memory than any real model, and the int cast could go
     * negative: refuse it here instead of aborting in an allocation. */
    if (g->n_layer == 0 || g->n_layer > 1024) {
        snprintf(err, errcap, "%s: block_count %u is out of range", path, g->n_layer);
        /* the metadata read above has already stored the token list and the
         * tensor table, so this return has to free them */
        goto fail;
    }
    int L = (int)g->n_layer;
    m->idx_attn_norm = mh_alloc(sizeof(int) * L);
    m->idx_attn_q = mh_alloc(sizeof(int) * L);
    m->idx_attn_k = mh_alloc(sizeof(int) * L);
    m->idx_attn_v = mh_alloc(sizeof(int) * L);
    m->idx_attn_out = mh_alloc(sizeof(int) * L);
    m->idx_ffn_norm = mh_alloc(sizeof(int) * L);
    m->idx_ffn_gate = mh_alloc(sizeof(int) * L);
    m->idx_ffn_up = mh_alloc(sizeof(int) * L);
    m->idx_ffn_down = mh_alloc(sizeof(int) * L);
    m->idx_bias_q = mh_alloc(sizeof(int) * L);
    m->idx_bias_k = mh_alloc(sizeof(int) * L);
    m->idx_bias_v = mh_alloc(sizeof(int) * L);
    m->idx_attn_qkv = mh_alloc(sizeof(int) * L);
    m->idx_bias_qkv = mh_alloc(sizeof(int) * L);
    m->idx_q_norm = mh_alloc(sizeof(int) * L);
    m->idx_k_norm = mh_alloc(sizeof(int) * L);
    m->idx_kv_a = mh_alloc(sizeof(int) * L);
    m->idx_kb = mh_alloc(sizeof(int) * L);
    m->idx_vb = mh_alloc(sizeof(int) * L);
    m->idx_kv_a_norm = mh_alloc(sizeof(int) * L);
    m->idx_gate_inp = mh_alloc(sizeof(int) * L);
    m->idx_gate_inp_bias = mh_alloc(sizeof(int) * L);
    m->idx_gate_exps = mh_alloc(sizeof(int) * L);
    m->idx_up_exps = mh_alloc(sizeof(int) * L);
    m->idx_down_exps = mh_alloc(sizeof(int) * L);
    m->idx_gate_sh = mh_alloc(sizeof(int) * L);
    m->idx_up_sh = mh_alloc(sizeof(int) * L);
    m->idx_down_sh = mh_alloc(sizeof(int) * L);

    /* The file is classified by the tensors and metadata it holds, not by its
     * architecture name. Any dense block of the llama/qwen shape runs; a file
     * that needs math this engine does not have says exactly which piece is
     * missing, instead of failing on a tensor name halfway through a run. */
    for (int l = 0; l < L; l++) {
        m->idx_attn_qkv[l] = -1;
        m->idx_bias_qkv[l] = -1;
    }
    if (find_idx_opt(g, "blk.0.attn_sinks.weight", -1) >= 0) {
        snprintf(err, errcap, "%s: arch \"%s\" has attention sinks, which this build "
                              "does not implement", path, g->arch);
        goto fail;
    }
    if (find_idx_opt(g, "blk.0.ffn_gate_up_exps.weight", -1) >= 0 ||
        find_idx_opt(g, "blk.0.ffn_gate_up.weight", -1) >= 0) {
        snprintf(err, errcap, "%s: arch \"%s\" packs gate and up weights into one tensor "
                              "(ffn_gate_up); that block is not implemented", path, g->arch);
        goto fail;
    }
    if (find_idx_opt(g, "token_embd.weight", -1) < 0) {
        if (strcmp(g->arch, "clip") == 0)
            snprintf(err, errcap, "%s: not a language model (arch \"clip\": a vision/audio "
                                  "projector, and it has no token_embd.weight)", path);
        else
            snprintf(err, errcap, "%s: no text model in this file (arch \"%s\" has no "
                                  "token_embd.weight)", path, g->arch);
        goto fail;
    }
    if (L == 0 || g->n_embd == 0) {
        snprintf(err, errcap, "%s: arch \"%s\" has a token embedding but no block_count/"
                              "embedding_length, so its layers cannot be sized", path, g->arch);
        goto fail;
    }
    /* lfm3: a hybrid stack. A layer whose file gives it a shortconv in_proj is
     * a gated short convolution block, not an attention block, and the per
     * layer head_count_kv list says so with a 0. */
    m->is_lfm3 = find_idx_opt(g, "blk.0.shortconv.in_proj.weight", -1) >= 0;
    m->idx_rope_freqs = -1;
    if (m->is_lfm3) {
        if (g->shortconv < 2 || g->shortconv > 16) {
            snprintf(err, errcap, "%s: shortconv.l_cache is %u, past the range this build runs",
                     path, g->shortconv);
            goto fail;
        }
        if (g->n_kv_head != L) {
            snprintf(err, errcap, "%s: attention.head_count_kv lists %d layers, but "
                                  "block_count is %d", path, g->n_kv_head, L);
            goto fail;
        }
        m->is_conv = mh_alloc(sizeof(int) * L);
        m->nf_kv = mh_alloc(sizeof(int) * L);
        m->idx_conv_in = mh_alloc(sizeof(int) * L);
        m->idx_conv_out = mh_alloc(sizeof(int) * L);
        m->idx_conv_k = mh_alloc(sizeof(int) * L);
        m->idx_attn_gate = mh_alloc(sizeof(int) * L);
        m->idx_post_attn_norm = mh_alloc(sizeof(int) * L);
        m->idx_post_ffn_norm = mh_alloc(sizeof(int) * L);
        if (!m->is_conv || !m->nf_kv || !m->idx_conv_in || !m->idx_conv_out ||
            !m->idx_conv_k || !m->idx_attn_gate || !m->idx_post_attn_norm ||
            !m->idx_post_ffn_norm) {
            snprintf(err, errcap, "out of memory");
            goto fail;
        }
        for (int l = 0; l < L; l++) {
            m->is_conv[l] = g->kv_head[l] == 0;
            m->nf_kv[l] = g->kv_head[l];
            m->idx_conv_in[l] = m->idx_conv_out[l] = m->idx_conv_k[l] = -1;
            m->idx_attn_gate[l] = -1;
            m->idx_post_attn_norm[l] = m->idx_post_ffn_norm[l] = -1;
        }
        m->idx_rope_freqs = find_idx_opt(g, "rope_freqs.weight", -1);
        /* its chat template opens with the bos token although the file says a
         * bos is not added automatically: a prompt without one is a shape the
         * model never saw in training */
        m->g.add_bos = 1;
    }

    /* gemma 2/3 dense blocks wrap the attention and feed-forward outputs in
     * their own norms; gemma 4 has these too but runs its own PLE block. */
    m->is_ple = find_idx_opt(g, "per_layer_token_embd.weight", -1) >= 0;
    m->has_sandwich = !m->is_ple && !m->is_lfm3 &&
                      find_idx_opt(g, "blk.0.post_attention_norm.weight", -1) >= 0 &&
                      find_idx_opt(g, "blk.0.post_ffw_norm.weight", -1) >= 0;
    if (m->is_ple) {
        if (!g->ple_dim) {
            snprintf(err, errcap, "%s: per layer embeddings need "
                                  "embedding_length_per_layer_input", path);
            goto fail;
        }
        m->idx_ple_tok = find_idx(g, "per_layer_token_embd.weight", -1, err, errcap);
        m->idx_ple_proj = find_idx(g, "per_layer_model_proj.weight", -1, err, errcap);
        m->idx_ple_norm = find_idx(g, "per_layer_proj_norm.weight", -1, err, errcap);
        m->idx_rope_freqs = find_idx_opt(g, "rope_freqs.weight", -1);
        if (m->idx_ple_tok < 0 || m->idx_ple_proj < 0 || m->idx_ple_norm < 0) goto fail;
    }
    /* latent attention: one compressed latent per position instead of k/v
     * heads (deepseek v2 and v3, kimish).  experts: a router picks K of N. */
    m->is_mla = find_idx_opt(g, "blk.0.attn_kv_a_mqa.weight", -1) >= 0;
    m->is_moe = find_idx_opt(g, "blk.0.ffn_gate_exps.weight", -1) >= 0 ||
                find_idx_opt(g, "blk.1.ffn_gate_exps.weight", -1) >= 0;
    if (m->is_mla) {
        if (!g->kv_lora || !g->k_mla || !g->v_mla || !g->rope_dim) {
            snprintf(err, errcap, "%s: latent attention needs kv_lora_rank, key_length_mla, "
                                  "value_length_mla and rope.dimension_count; the file gives %u/%u/%u/%u",
                     path, g->kv_lora, g->k_mla, g->v_mla, g->rope_dim);
            goto fail;
        }
    }
    if (m->is_moe) {
        if (!g->n_expert || !g->n_expert_used || !g->n_ff_exp) {
            snprintf(err, errcap, "%s: experts need expert_count, expert_used_count and "
                                  "expert_feed_forward_length; the file gives %u/%u/%u",
                     path, g->n_expert, g->n_expert_used, g->n_ff_exp);
            goto fail;
        }
        if (m->g.n_expert_used > m->g.n_expert) m->g.n_expert_used = m->g.n_expert;
        if (m->g.n_dense > m->g.n_layer) m->g.n_dense = m->g.n_layer;
    }

    if (g->n_ff == 0 && !m->is_moe) {
        snprintf(err, errcap, "missing feed_forward_length in %s", path);
        goto fail;
    }

    m->idx_tok_embd = find_idx(g, "token_embd.weight", -1, err, errcap);
    if (m->idx_tok_embd < 0) goto fail;
    m->idx_out_norm = find_idx(g, "output_norm.weight", -1, err, errcap);
    if (m->idx_out_norm < 0) goto fail;
    m->idx_output = find_idx(g, "output.weight", -1, err, errcap);
    if (m->idx_output < 0) m->idx_output = m->idx_tok_embd; /* tied embeddings */

    for (int l = 0; l < L; l++) {
        if ((m->idx_attn_norm[l] = find_idx(g, "blk.%d.attn_norm.weight", l, err, errcap)) < 0) goto fail;
        if ((m->idx_ffn_norm[l] = find_idx(g, "blk.%d.ffn_norm.weight", l, err, errcap)) < 0) goto fail;
        /* every kind of attention layer keeps q and the output matrix under the
         * same name; a conv layer of lfm3 has neither */
        if (!(m->is_lfm3 && m->is_conv[l])) {
            const int qkv = find_idx_opt(g, "blk.%d.attn_qkv.weight", l);
            const int q = find_idx_opt(g, "blk.%d.attn_q.weight", l);
            if (q >= 0) {
                m->idx_attn_q[l] = q;
            } else if (qkv >= 0 && !m->is_mla && !m->is_ple && !m->is_lfm3) {
                m->idx_attn_q[l] = qkv;
                m->idx_attn_qkv[l] = qkv;
                m->has_qkv = 1;
            } else if (qkv >= 0) {
                snprintf(err, errcap, "%s: layer %d uses fused attn_qkv, which "
                                      "this block type does not support", path, l);
                goto fail;
            } else {
                snprintf(err, errcap, "missing tensor blk.%d.attn_q.weight", l);
                goto fail;
            }
            if ((m->idx_attn_out[l] = find_idx(g, "blk.%d.attn_output.weight", l, err, errcap)) < 0) goto fail;
        }
        m->idx_bias_qkv[l] = m->idx_attn_qkv[l] >= 0
                                 ? find_idx_opt(g, "blk.%d.attn_qkv.bias", l) : -1;
        m->idx_bias_q[l] = find_idx_opt(g, "blk.%d.attn_q.bias", l);
        m->idx_bias_k[l] = find_idx_opt(g, "blk.%d.attn_k.bias", l);
        m->idx_bias_v[l] = find_idx_opt(g, "blk.%d.attn_v.bias", l);
        m->idx_q_norm[l] = find_idx_opt(g, "blk.%d.attn_q_norm.weight", l);
        m->idx_k_norm[l] = find_idx_opt(g, "blk.%d.attn_k_norm.weight", l);
        if (m->is_lfm3) {
            m->idx_attn_gate[l] = -1;
            m->idx_post_attn_norm[l] = find_idx_opt(g, "blk.%d.post_attention_norm.weight", l);
            m->idx_post_ffn_norm[l] = find_idx_opt(g, "blk.%d.post_ffw_norm.weight", l);
            if (m->is_conv[l]) {
                if ((m->idx_conv_in[l] = find_idx(g, "blk.%d.shortconv.in_proj.weight", l, err, errcap)) < 0) goto fail;
                if ((m->idx_conv_out[l] = find_idx(g, "blk.%d.shortconv.out_proj.weight", l, err, errcap)) < 0) goto fail;
                if ((m->idx_conv_k[l] = find_idx(g, "blk.%d.shortconv.conv.weight", l, err, errcap)) < 0) goto fail;
                m->idx_attn_q[l] = m->idx_attn_out[l] = -1;
                m->idx_attn_k[l] = m->idx_attn_v[l] = -1;
                m->idx_bias_q[l] = m->idx_bias_k[l] = m->idx_bias_v[l] = -1;
                m->idx_q_norm[l] = m->idx_k_norm[l] = -1;
                m->idx_kv_a[l] = m->idx_kb[l] = m->idx_vb[l] = m->idx_kv_a_norm[l] = -1;
            } else {
                if ((m->idx_attn_gate[l] = find_idx(g, "blk.%d.attn_gate.weight", l, err, errcap)) < 0) goto fail;
                if ((m->idx_attn_k[l] = find_idx(g, "blk.%d.attn_k.weight", l, err, errcap)) < 0) goto fail;
                if ((m->idx_attn_v[l] = find_idx(g, "blk.%d.attn_v.weight", l, err, errcap)) < 0) goto fail;
                m->idx_bias_q[l] = m->idx_bias_k[l] = m->idx_bias_v[l] = -1;
                if ((m->idx_q_norm[l] = find_idx_opt(g, "blk.%d.attn_q_norm.weight", l)) < 0) {
                    snprintf(err, errcap, "%s: attention layer %d has no attn_q_norm", path, l);
                    goto fail;
                }
                if ((m->idx_k_norm[l] = find_idx_opt(g, "blk.%d.attn_k_norm.weight", l)) < 0) {
                    snprintf(err, errcap, "%s: attention layer %d has no attn_k_norm", path, l);
                    goto fail;
                }
                m->idx_kv_a[l] = m->idx_kb[l] = m->idx_vb[l] = m->idx_kv_a_norm[l] = -1;
            }
        } else if (m->is_mla) {
            m->idx_attn_k[l] = m->idx_attn_v[l] = -1;
            if ((m->idx_kv_a[l] = find_idx(g, "blk.%d.attn_kv_a_mqa.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_kb[l] = find_idx(g, "blk.%d.attn_k_b.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_vb[l] = find_idx(g, "blk.%d.attn_v_b.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_kv_a_norm[l] = find_idx(g, "blk.%d.attn_kv_a_norm.weight", l, err, errcap)) < 0) goto fail;
        } else if (m->idx_attn_qkv[l] >= 0) {
            /* q, k and v are row slices of the one fused matrix */
            m->idx_attn_k[l] = m->idx_attn_qkv[l];
            m->idx_attn_v[l] = m->idx_attn_qkv[l];
        } else {
            m->idx_attn_k[l] = find_idx_opt(g, "blk.%d.attn_k.weight", l);
            m->idx_attn_v[l] = find_idx_opt(g, "blk.%d.attn_v.weight", l);
            if (m->idx_attn_k[l] < 0 || m->idx_attn_v[l] < 0) {
                if (!m->is_ple) {
                    snprintf(err, errcap, "%s: layer %d has no attn_k/attn_v", path, l);
                    goto fail;
                }
                m->idx_attn_k[l] = m->idx_attn_v[l] = -1;   /* shared k/v */
            }
        }
        if (!m->is_moe || l < (int)g->n_dense) {
            if ((m->idx_ffn_gate[l] = find_idx(g, "blk.%d.ffn_gate.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_ffn_up[l] = find_idx(g, "blk.%d.ffn_up.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_ffn_down[l] = find_idx(g, "blk.%d.ffn_down.weight", l, err, errcap)) < 0) goto fail;
            m->idx_gate_inp[l] = m->idx_gate_exps[l] = -1;
            m->idx_up_exps[l] = m->idx_down_exps[l] = -1;
            m->idx_gate_sh[l] = m->idx_up_sh[l] = m->idx_down_sh[l] = -1;
            m->idx_gate_inp_bias[l] = -1;
        } else {
            m->idx_ffn_gate[l] = m->idx_ffn_up[l] = m->idx_ffn_down[l] = -1;
            if ((m->idx_gate_exps[l] = find_idx(g, "blk.%d.ffn_gate_exps.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_up_exps[l] = find_idx(g, "blk.%d.ffn_up_exps.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_down_exps[l] = find_idx(g, "blk.%d.ffn_down_exps.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_gate_inp[l] = find_idx(g, "blk.%d.ffn_gate_inp.weight", l, err, errcap)) < 0) goto fail;
            m->idx_gate_inp_bias[l] = find_idx_opt(g, "blk.%d.exp_probs_b.bias", l);
            m->idx_gate_sh[l] = find_idx_opt(g, "blk.%d.ffn_gate_shexp.weight", l);
            m->idx_up_sh[l] = find_idx_opt(g, "blk.%d.ffn_up_shexp.weight", l);
            m->idx_down_sh[l] = find_idx_opt(g, "blk.%d.ffn_down_shexp.weight", l);
            if (g->n_expert_shared > 0 &&
                (m->idx_gate_sh[l] < 0 || m->idx_up_sh[l] < 0 || m->idx_down_sh[l] < 0)) {
                snprintf(err, errcap, "%s: layer %d has no shared expert tensors", path, l);
                goto fail;
            }
        }
    }
    m->has_bias = 0;
    for (int l = 0; l < L; l++)
        if (m->idx_bias_q[l] >= 0 || m->idx_bias_qkv[l] >= 0) m->has_bias = 1;
    /* qk norm is a per head vector; every attention layer must have both
     * halves or none, otherwise the half that exists would be silently
     * ignored. A conv layer of lfm3 has neither. */
    m->has_qk_norm = 0;
    for (int l = 0; l < L; l++)
        if (!(m->is_lfm3 && m->is_conv[l]) && m->idx_q_norm[l] >= 0) m->has_qk_norm = 1;
    for (int l = 0; l < L; l++) {
        if (m->is_lfm3 && m->is_conv[l]) continue;
        if ((m->idx_q_norm[l] >= 0) != (m->has_qk_norm)) {
            snprintf(err, errcap, "%s: attn_q_norm is present on some layers only", path);
            goto fail;
        }
        /* a layer that shares its k/v has no k to norm, so it has no k norm */
        if (!m->has_qk_norm || m->idx_k_norm[l] >= 0) continue;
        if (!(m->is_ple && m->idx_attn_k[l] < 0)) {
            snprintf(err, errcap, "%s: layer %d has attn_q_norm but no attn_k_norm", path, l);
            goto fail;
        }
    }

    if (m->has_sandwich) {
        m->idx_post_attn_norm = mh_alloc(sizeof(int) * L);
        m->idx_post_ffn_norm = mh_alloc(sizeof(int) * L);
        if (!m->idx_post_attn_norm || !m->idx_post_ffn_norm) {
            snprintf(err, errcap, "out of memory");
            goto fail;
        }
        for (int l = 0; l < L; l++) {
            m->idx_post_attn_norm[l] = find_idx_opt(g, "blk.%d.post_attention_norm.weight", l);
            m->idx_post_ffn_norm[l] = find_idx_opt(g, "blk.%d.post_ffw_norm.weight", l);
            if (m->idx_post_attn_norm[l] < 0 || m->idx_post_ffn_norm[l] < 0) {
                snprintf(err, errcap, "%s: layer %d is missing its post-attention or "
                                      "post-ffn norm", path, l);
                goto fail;
            }
        }
    }

    if (m->is_ple) {
        m->idx_post_attn = mh_alloc(sizeof(int) * L);
        m->idx_post_ffw = mh_alloc(sizeof(int) * L);
        m->idx_post_ple = mh_alloc(sizeof(int) * L);
        m->idx_inp_gate = mh_alloc(sizeof(int) * L);
        m->idx_proj = mh_alloc(sizeof(int) * L);
        if (!m->idx_post_attn || !m->idx_post_ffw || !m->idx_post_ple ||
            !m->idx_inp_gate || !m->idx_proj) {
            snprintf(err, errcap, "out of memory");
            goto fail;
        }
        for (int l = 0; l < L; l++) {
            if ((m->idx_post_attn[l] = find_idx(g, "blk.%d.post_attention_norm.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_post_ffw[l] = find_idx(g, "blk.%d.post_ffw_norm.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_post_ple[l] = find_idx(g, "blk.%d.post_norm.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_inp_gate[l] = find_idx(g, "blk.%d.inp_gate.weight", l, err, errcap)) < 0) goto fail;
            if ((m->idx_proj[l] = find_idx(g, "blk.%d.proj.weight", l, err, errcap)) < 0) goto fail;
        }
    }

    /* per layer shape: head width, ffn width, rope, and the layer that owns
     * the k/v this layer reads. Other models give the same value everywhere. */
    m->hd_layer = mh_alloc(sizeof(int) * L);
    m->ff_layer = mh_alloc(sizeof(int) * L);
    m->kv_src = mh_alloc(sizeof(int) * L);
    m->rd_layer = mh_alloc(sizeof(int) * L);
    m->theta_layer = mh_alloc(sizeof(float) * L);
    m->layer_scale = mh_alloc(sizeof(float) * L);
    if (!m->hd_layer || !m->ff_layer || !m->kv_src || !m->rd_layer ||
        !m->theta_layer || !m->layer_scale) {
        snprintf(err, errcap, "out of memory");
        goto fail;
    }
    for (int l = 0; l < L; l++) m->layer_scale[l] = 1.0f;
    if (m->is_ple) {
        m->idx_layer_scale = mh_alloc(sizeof(int) * L);
        if (!m->idx_layer_scale) {
            snprintf(err, errcap, "out of memory");
            goto fail;
        }
        for (int l = 0; l < L; l++)
            if ((m->idx_layer_scale[l] = find_idx(g, "blk.%d.layer_output_scale.weight", l, err, errcap)) < 0)
                goto fail;
    }
    /* A shared layer reads the k/v of the LAST layer that computes one and has
     * the same attention type (sliding or global). That is the reference rule:
     * source = last physical layer of this type. */
    int n_phys = L;
    if (!m->is_mla) {
        n_phys = 0;
        for (int l = 0; l < L; l++) if (m->idx_attn_k[l] >= 0) n_phys = l + 1;
        if (n_phys == 0) n_phys = L;
    }
    for (int l = 0; l < L; l++) {
        m->ff_layer[l] = m->idx_ffn_gate[l] >= 0 ? (int)g->tensors[m->idx_ffn_gate[l]].ne[1]
                                                : (int)g->n_ff_exp;
        if (m->ff_layer[l] > m->max_ff) m->max_ff = m->ff_layer[l];
        /* a conv layer has no heads and no k/v of its own */
        if (m->is_lfm3 && m->is_conv[l]) {
            m->hd_layer[l] = 0;
            m->rd_layer[l] = 0;
            m->kv_src[l] = l;
            m->theta_layer[l] = g->rope_theta;
            continue;
        }
        const mh_tensor *ql = &g->tensors[m->idx_attn_q[l]];
        uint64_t rows = ql->ne[1] ? ql->ne[1] : ql->ne[0];
        if (m->idx_attn_qkv[l] >= 0) {
            const uint64_t denom = (uint64_t)g->n_head + 2 * (uint64_t)g->n_head_kv;
            int hd = 0;
            if (g->key_length) hd = (int)g->key_length;
            else if (denom && rows % denom == 0) hd = (int)(rows / denom);
            if (hd <= 0 || rows != (uint64_t)hd * denom) {
                snprintf(err, errcap, "attn_qkv of layer %d has %llu rows, which do not "
                                      "split into %u q heads and %u kv heads of one width",
                         l, (unsigned long long)rows, g->n_head, g->n_head_kv);
                goto fail;
            }
            if (g->value_length && (int)g->value_length != hd) {
                snprintf(err, errcap, "%s: fused attn_qkv needs one head width for k and v "
                                      "(%u and %u)", path, g->key_length, g->value_length);
                goto fail;
            }
            m->hd_layer[l] = hd;
        } else {
            if (g->n_head == 0 || rows % (uint64_t)g->n_head) {
                snprintf(err, errcap, "attn_q of layer %d has %llu rows, which does not divide by %u heads",
                         l, (unsigned long long)rows, g->n_head);
                goto fail;
            }
            m->hd_layer[l] = (int)(rows / (uint64_t)g->n_head);
        }
        if (m->hd_layer[l] > m->max_hd) m->max_hd = m->hd_layer[l];
        m->rd_layer[l] = m->hd_layer[l];
        /* gemma: the layer `shared` steps before owns the k/v this one reads,
         * so the run of shared layers re-reads a cache that already exists and
         * the sliding/global type of the two layers still matches */
        m->kv_src[l] = l;
        if (!m->is_mla && l >= n_phys) {
            for (int j = n_phys - 1; j >= 0; j--) {
                if ((g->swa && j < g->n_swa && g->swa[j] ? 1 : 0) ==
                    (g->swa && l < g->n_swa && g->swa[l] ? 1 : 0)) {
                    m->kv_src[l] = j;
                    break;
                }
            }
            if (m->kv_src[l] == l) m->kv_src[l] = n_phys - 1;
        }
        int swa = g->swa && l < g->n_swa && g->swa[l];
        m->theta_layer[l] = (swa && g->rope_theta_swa > 0.0f) ? g->rope_theta_swa : g->rope_theta;
        if (m->kv_src[l] != l) {
            if (m->hd_layer[m->kv_src[l]] != m->hd_layer[l]) {
                snprintf(err, errcap, "%s: layer %d shares its k/v with layer %d, but they "
                                      "have different head widths (%d and %d)",
                         path, l, m->kv_src[l], m->hd_layer[l], m->hd_layer[m->kv_src[l]]);
                goto fail;
            }
            if (m->idx_attn_k[m->kv_src[l]] < 0) {
                snprintf(err, errcap, "%s: layer %d reads the k/v of layer %d, which does not "
                                      "compute one", path, l, m->kv_src[l]);
                goto fail;
            }
        }
    }
    if (m->max_ff < (int)g->n_ff) m->max_ff = (int)g->n_ff;
    if (m->max_ff < (int)g->n_ff_exp) m->max_ff = (int)g->n_ff_exp;
    /* gemma scales its token embeddings by sqrt(n_embd) and uses gelu; the
     * gemma3-style dense blocks need the same rule as the gemma4 PLE block */
    const int gemma_family = strstr(g->arch, "gemma") != NULL;
    m->embd_scale = (m->is_ple || gemma_family) ? sqrtf((float)g->n_embd) : 1.0f;
    m->act_gelu = m->is_ple || gemma_family;
    m->logit_softcap = g->logit_softcap;
    m->query_scale = g->query_pre_attn_scalar > 0.0f
                         ? 1.0f / sqrtf(g->query_pre_attn_scalar) : 0.0f;
    m->attn_softcap = g->attn_logit_softcap;
    m->rope_type = g->rope_type;
    m->rope_factor = g->rope_factor > 0.0f ? g->rope_factor : 1.0f;
    m->rope_orig_ctx = g->rope_orig_ctx > 0.0f
                           ? g->rope_orig_ctx : (float)(g->n_ctx ? g->n_ctx : 4096);
    m->rope_beta_fast = g->rope_beta_fast > 0.0f ? g->rope_beta_fast : 32.0f;
    m->rope_beta_slow = g->rope_beta_slow > 0.0f ? g->rope_beta_slow : 1.0f;
    m->rope_mscale = g->rope_mscale;
    m->rope_attn_factor = g->rope_attn_factor > 0.0f ? g->rope_attn_factor : 1.0f;
    m->rope_low_freq = g->rope_low_freq > 0.0f ? g->rope_low_freq : 1.0f;
    m->rope_high_freq = g->rope_high_freq > 0.0f ? g->rope_high_freq : 4.0f;

    m->n_vocab = (int)g->tensors[m->idx_tok_embd].ne[1];
    /* the vocabulary decides how many logits exist, and the output matrix fills
     * them. Fewer rows than tokens would leave the tail of the row unwritten,
     * and the sampler can pick one of those slots. */
    if (m->idx_output >= 0 && g->tensors[m->idx_output].ne[1] > 0 &&
        g->tensors[m->idx_output].ne[1] < (uint64_t)m->n_vocab) {
        snprintf(err, errcap, "%s: the output matrix has %llu rows, fewer than the %d "
                              "tokens of the vocabulary", path,
                 (unsigned long long)g->tensors[m->idx_output].ne[1], m->n_vocab);
        goto fail;
    }

    /* ne[0] is the row length (the input of the matvec) and ne[1] is the row
     * count (its output). Mistral 24B has a q matrix with 4096 rows of 5120,
     * so the head width comes from the row count, or from the file when it
     * states attention.key_length. */
    int first_attn = 0;
    for (int l = 0; l < L; l++)
        if (m->idx_attn_q[l] >= 0) { first_attn = l; break; }
    if (m->idx_attn_q[first_attn] < 0) {
        snprintf(err, errcap, "%s: no layer has an attn_q tensor, so the head width "
                              "cannot be read", path);
        goto fail;
    }
    const mh_tensor *q = &g->tensors[m->idx_attn_q[first_attn]];
    uint64_t q_rows = q->ne[1] ? q->ne[1] : q->ne[0];
    if (q->ne[0] != g->n_embd) {
        snprintf(err, errcap, "attn_q takes %llu values per row, but embedding_length is %u",
                 (unsigned long long)q->ne[0], g->n_embd);
        goto fail;
    }
    if (m->is_ple) {
        m->head_dim = m->max_hd;
        m->q_dim = (int)g->n_head * m->max_hd;
    } else if (m->is_mla) {
        /* one head carries key_length_mla values: the nope part plus the rope
         * part. The value width is value_length_mla. */
        if (q_rows != (uint64_t)g->n_head * g->k_mla) {
            snprintf(err, errcap, "attn_q has %llu rows: %u heads of %u do not fit",
                     (unsigned long long)q_rows, g->n_head, g->k_mla);
            goto fail;
        }
        m->q_dim = (int)q_rows;
        m->head_dim = (int)g->v_mla;
    } else if (m->idx_attn_qkv[first_attn] >= 0) {
        const uint64_t denom = (uint64_t)g->n_head + 2 * (uint64_t)g->n_head_kv;
        int hd = 0;
        if (g->key_length) hd = (int)g->key_length;
        else if (denom && q_rows % denom == 0) hd = (int)(q_rows / denom);
        if (hd <= 0 || q_rows != (uint64_t)hd * denom) {
            snprintf(err, errcap, "attn_qkv has %llu rows, which do not split into "
                                  "%u q heads and %u kv heads of one width",
                     (unsigned long long)q_rows, g->n_head, g->n_head_kv);
            goto fail;
        }
        if (g->value_length && (int)g->value_length != hd) {
            snprintf(err, errcap, "%s: fused attn_qkv needs one head width for k and v "
                                  "(%u and %u)", path, g->key_length, g->value_length);
            goto fail;
        }
        m->head_dim = hd;
        m->q_dim = (int)g->n_head * hd;
    } else {
        const mh_tensor *k = &g->tensors[m->idx_attn_k[first_attn]];
        if (g->key_length) {
            m->head_dim = (int)g->key_length;
            if ((uint64_t)m->head_dim * g->n_head != q_rows) {
                snprintf(err, errcap, "attn_q has %llu rows: %u heads of %u do not fit",
                         (unsigned long long)q_rows, g->n_head, g->key_length);
                goto fail;
            }
        } else {
            if (g->n_head == 0 || q_rows % g->n_head) {
                snprintf(err, errcap, "attn_q has %llu rows, which does not divide by %u heads",
                         (unsigned long long)q_rows, g->n_head);
                goto fail;
            }
            m->head_dim = (int)(q_rows / g->n_head);
        }
        m->q_dim = (int)q_rows;
        if (k->ne[1] && k->ne[1] != (uint64_t)g->n_head_kv * (uint64_t)m->head_dim) {
            snprintf(err, errcap, "attn_k has %llu rows: %u kv heads of %d do not fit",
                     (unsigned long long)k->ne[1], g->n_head_kv, m->head_dim);
            goto fail;
        }
    }
    return 0;

fail:
    mh_model_free(m);
    return -1;
}

void mh_model_free(mh_model *m)
{
    gguf_free(&m->g);
    free(m->idx_attn_norm);
    free(m->idx_attn_q);
    free(m->idx_attn_k);
    free(m->idx_attn_v);
    free(m->idx_attn_out);
    free(m->idx_ffn_norm);
    free(m->idx_ffn_gate);
    free(m->idx_ffn_up);
    free(m->idx_ffn_down);
    free(m->idx_bias_q);
    free(m->idx_bias_k);
    free(m->idx_bias_v);
    free(m->idx_attn_qkv);
    free(m->idx_bias_qkv);
    free(m->idx_q_norm);
    free(m->idx_k_norm);
    free(m->idx_kv_a);
    free(m->idx_kb);
    free(m->idx_vb);
    free(m->idx_kv_a_norm);
    free(m->idx_gate_inp);
    free(m->idx_gate_inp_bias);
    free(m->idx_gate_exps);
    free(m->idx_up_exps);
    free(m->idx_down_exps);
    free(m->idx_gate_sh);
    free(m->idx_up_sh);
    free(m->idx_down_sh);
    free(m->idx_post_attn);
    free(m->idx_post_ffw);
    free(m->idx_post_ple);
    free(m->idx_inp_gate);
    free(m->idx_proj);
    free(m->is_conv);
    free(m->nf_kv);
    free(m->idx_conv_in);
    free(m->idx_conv_out);
    free(m->idx_conv_k);
    free(m->idx_attn_gate);
    free(m->idx_post_attn_norm);
    free(m->idx_post_ffn_norm);
    free(m->hd_layer);
    free(m->ff_layer);
    free(m->kv_src);
    free(m->rd_layer);
    free(m->theta_layer);
    free(m->layer_scale);
    free(m->idx_layer_scale);
    memset(m, 0, sizeof *m);
}
