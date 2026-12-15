/* quantize.c - streaming GGUF rewrite and quantization.
 *
 * The container header and metadata are copied byte for byte. Tensor data is
 * streamed one row at a time, so a multi-gigabyte model is converted inside a
 * small fixed memory budget: a row of floats and one encoded row. */
#include "app/quantize.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/core.h"
#include "math/math.h"
#include "model/gguf_write.h"

enum { Q_U8 = 0, Q_I8 = 1, Q_U16 = 2, Q_I16 = 3, Q_U32 = 4, Q_I32 = 5,
       Q_F32 = 6, Q_BOOL = 7, Q_STRING = 8, Q_ARRAY = 9, Q_U64 = 10,
       Q_I64 = 11, Q_F64 = 12 };

typedef struct {
    int fd;
    uint64_t pos;
} qrd;

typedef struct {
    char *name;
    int type;
    int ndims;
    uint64_t ne[4];
    uint64_t src_off;
    uint64_t out_off;
    uint64_t src_bytes;
    uint64_t out_bytes;
    int out_type;
    int convert;
} qtensor;

static int qrd_take(qrd *r, void *dst, size_t n)
{
    char *p = (char *)dst;
    while (n > 0) {
        ssize_t got = pread(r->fd, p, n, (off_t)r->pos);
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (got == 0) return -1;
        p += got;
        n -= (size_t)got;
        r->pos += (uint64_t)got;
    }
    return 0;
}

static int qrd_u32(qrd *r, uint32_t *v) { return qrd_take(r, v, 4); }
static int qrd_u64(qrd *r, uint64_t *v) { return qrd_take(r, v, 8); }

static int qrd_string(qrd *r, char **out)
{
    uint64_t n = 0;
    if (qrd_u64(r, &n) != 0 || n > (1u << 24)) return -1;
    char *s = malloc((size_t)n + 1);
    if (!s) return -1;
    if (qrd_take(r, s, (size_t)n) != 0) { free(s); return -1; }
    s[n] = 0;
    *out = s;
    return 0;
}

static int qrd_skip(qrd *r, uint64_t n)
{
    if (r->pos > UINT64_MAX - n) return -1;
    r->pos += n;
    return 0;
}

static size_t qval_size(int type)
{
    switch (type) {
    case Q_U8: case Q_I8: case Q_BOOL: return 1;
    case Q_U16: case Q_I16: return 2;
    case Q_U32: case Q_I32: case Q_F32: return 4;
    case Q_U64: case Q_I64: case Q_F64: return 8;
    default: return 0;
    }
}

static int qrd_skip_value(qrd *r, int type, int depth)
{
    if (type == Q_STRING) {
        uint64_t n = 0;
        if (qrd_u64(r, &n) != 0) return -1;
        return qrd_skip(r, n);
    }
    if (type == Q_ARRAY) {
        if (depth >= 4) return -1;
        uint32_t inner = 0;
        uint64_t count = 0;
        if (qrd_u32(r, &inner) != 0 || qrd_u64(r, &count) != 0) return -1;
        if (count > (1u << 30)) return -1;
        if (inner == Q_STRING || inner == Q_ARRAY) {
            for (uint64_t i = 0; i < count; i++)
                if (qrd_skip_value(r, (int)inner, depth + 1) != 0) return -1;
            return 0;
        }
        size_t vs = qval_size((int)inner);
        if (!vs) return -1;
        if (count > UINT64_MAX / vs) return -1;
        return qrd_skip(r, (uint64_t)vs * count);
    }
    size_t vs = qval_size(type);
    if (!vs) return -1;
    return qrd_skip(r, vs);
}

static int qrd_scalar_u32(qrd *r, int type, uint32_t *out)
{
    switch (type) {
    case Q_U8: case Q_BOOL: { unsigned char v; if (qrd_take(r, &v, 1)) return -1; *out = v; return 0; }
    case Q_U16: { uint16_t v; if (qrd_take(r, &v, 2)) return -1; *out = v; return 0; }
    case Q_U32: return qrd_u32(r, out);
    case Q_I32: { int32_t v; if (qrd_take(r, &v, 4)) return -1; *out = (uint32_t)v; return 0; }
    case Q_U64: { uint64_t v; if (qrd_take(r, &v, 8)) return -1; *out = (uint32_t)v; return 0; }
    default: return -1;
    }
}

static uint64_t align_up(uint64_t v, uint64_t alignment)
{
    if (!alignment) alignment = 32;
    uint64_t rem = v % alignment;
    return rem ? v + (alignment - rem) : v;
}

static int write_all(int fd, const void *buf, size_t n)
{
    const char *p = (const char *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int copy_range(int src_fd, int dst_fd, uint64_t off, uint64_t n)
{
    unsigned char buf[1u << 20];
    while (n > 0) {
        size_t take = n > sizeof buf ? sizeof buf : (size_t)n;
        size_t done = 0;
        while (done < take) {
            size_t want = take - done;
            if (want > sizeof buf) want = sizeof buf;
            ssize_t got = pread(src_fd, buf + done, want, (off_t)(off + done));
            if (got < 0) { if (errno == EINTR) continue; return -1; }
            if (got == 0) return -1;
            done += (size_t)got;
        }
        if (write_all(dst_fd, buf, take) != 0) return -1;
        off += take;
        n -= take;
    }
    return 0;
}

static int write_pad(int fd, uint64_t n)
{
    static const unsigned char zero[64] = { 0 };
    while (n > 0) {
        size_t take = n > sizeof zero ? sizeof zero : (size_t)n;
        if (write_all(fd, zero, take) != 0) return -1;
        n -= take;
    }
    return 0;
}

int mh_quantize_type(const char *name)
{
    if (!name || !*name) return -1;
    if (strcasecmp(name, "f32") == 0) return MH_T_F32;
    if (strcasecmp(name, "f16") == 0) return MH_T_F16;
    if (strcasecmp(name, "bf16") == 0) return MH_T_BF16;
    if (strcasecmp(name, "q4_0") == 0) return MH_T_Q4_0;
    if (strcasecmp(name, "q8_0") == 0) return MH_T_Q8_0;
    if (strcasecmp(name, "q4_k") == 0 || strcasecmp(name, "q4_k_m") == 0 ||
        strcasecmp(name, "q4_k_s") == 0) return MH_T_Q4_K;
    if (strcasecmp(name, "q5_k") == 0 || strcasecmp(name, "q5_k_m") == 0 ||
        strcasecmp(name, "q5_k_s") == 0) return MH_T_Q5_K;
    if (strcasecmp(name, "q3_k") == 0 || strcasecmp(name, "q3_k_m") == 0 ||
        strcasecmp(name, "q3_k_s") == 0) return MH_T_Q3_K;
    if (strcasecmp(name, "q2_k") == 0) return MH_T_Q2_K;
    return -1;
}

static int copy_metadata(qrd *r, uint64_t n_kv, uint64_t *meta_end, uint32_t *alignment)
{
    for (uint64_t i = 0; i < n_kv; i++) {
        char *key = NULL;
        if (qrd_string(r, &key) != 0) return -1;
        uint32_t type = 0;
        if (qrd_u32(r, &type) != 0) { free(key); return -1; }
        int is_align = strcmp(key, "general.alignment") == 0;
        free(key);
        if (is_align) {
            uint32_t v = 0;
            if (qrd_scalar_u32(r, (int)type, &v) == 0) {
                *alignment = v ? v : 32;
                continue;
            }
        }
        if (qrd_skip_value(r, (int)type, 0) != 0) return -1;
    }
    *meta_end = r->pos;
    return 0;
}

static uint64_t tensor_info_bytes(const qtensor *t, int i)
{
    uint64_t n = 8 + strlen(t[i].name) + 4 + 8 * (uint64_t)t[i].ndims + 4 + 8;
    return n;
}

static void free_tensors(qtensor *t, uint64_t n)
{
    if (!t) return;
    for (uint64_t i = 0; i < n; i++) free(t[i].name);
    free(t);
}

static uint64_t data_end_offset(const qtensor *t, uint64_t n)
{
    if (!t || n == 0) return 0;
    return t[n - 1].out_off + t[n - 1].out_bytes;
}

int mh_quantize_file(const char *src, const char *dst, const char *type,
                     char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!src || !dst || !type) {
        snprintf(err, errcap, "quantize needs a source, a target and a type");
        return -1;
    }
    int target = mh_quantize_type(type);
    if (target < 0) {
        snprintf(err, errcap, "unknown quantize type %s", type);
        return -1;
    }
    const mh_type_info *tti = mh_type(target);
    if (!tti) {
        snprintf(err, errcap, "type %s has no encoder", type);
        return -1;
    }

    int sfd = open(src, O_RDONLY | O_CLOEXEC);
    if (sfd < 0) {
        snprintf(err, errcap, "cannot open %s: %s", src, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(sfd, &st) != 0 || !S_ISREG(st.st_mode)) {
        snprintf(err, errcap, "%s is not a regular file", src);
        close(sfd);
        return -1;
    }
    uint64_t file_size = (uint64_t)st.st_size;

    qrd r = { sfd, 0 };
    char magic[4];
    if (qrd_take(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        snprintf(err, errcap, "%s is not a GGUF file", src);
        close(sfd);
        return -1;
    }
    uint32_t version = 0, n_tensors32 = 0;
    if (qrd_u32(&r, &version) != 0 || version < 2) {
        snprintf(err, errcap, "unsupported GGUF version");
        close(sfd);
        return -1;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (qrd_u64(&r, &n_tensors) != 0 || qrd_u64(&r, &n_kv) != 0 ||
        n_tensors == 0 || n_tensors > (1ull << 24) || n_kv > (1ull << 20)) {
        snprintf(err, errcap, "bad GGUF header");
        close(sfd);
        return -1;
    }
    (void)n_tensors32;

    uint32_t alignment = 32;
    uint64_t meta_end = 0;
    if (copy_metadata(&r, n_kv, &meta_end, &alignment) != 0 ||
        alignment == 0 || alignment > (1u << 20)) {
        snprintf(err, errcap, "cannot parse GGUF metadata");
        close(sfd);
        return -1;
    }

    qtensor *ts = calloc((size_t)n_tensors, sizeof *ts);
    if (!ts) {
        snprintf(err, errcap, "out of memory for tensor list");
        close(sfd);
        return -1;
    }
    uint64_t info_end = 0;
    int fail = 0;
    for (uint64_t i = 0; i < n_tensors && !fail; i++) {
        if (qrd_string(&r, &ts[i].name) != 0) { fail = 1; break; }
        uint32_t nd = 0, ty = 0;
        if (qrd_u32(&r, &nd) != 0 || nd == 0 || nd > 4) { fail = 1; break; }
        ts[i].ndims = (int)nd;
        uint64_t elems = 1;
        for (uint32_t d = 0; d < nd; d++) {
            if (qrd_u64(&r, &ts[i].ne[d]) != 0 || ts[i].ne[d] == 0 ||
                ts[i].ne[d] > (1ull << 28)) { fail = 1; break; }
            if (elems > UINT64_MAX / ts[i].ne[d]) { fail = 1; break; }
            elems *= ts[i].ne[d];
        }
        if (fail) break;
        if (qrd_u32(&r, &ty) != 0 || qrd_u64(&r, &ts[i].src_off) != 0) { fail = 1; break; }
        ts[i].type = (int)ty;
        const mh_type_info *sti = mh_type(ts[i].type);
        if (!sti) {
            snprintf(err, errcap, "tensor %s has unsupported type %d", ts[i].name, ts[i].type);
            fail = 1;
            break;
        }
        const uint64_t rows = elems / ts[i].ne[0];
        const size_t srb = mh_type_row_bytes(ts[i].type, (int)ts[i].ne[0]);
        if (!srb || ts[i].ne[0] > (1ull << 30)) {
            snprintf(err, errcap, "tensor %s has a row that does not fit its type", ts[i].name);
            fail = 1;
            break;
        }
        if (rows > UINT64_MAX / srb) { fail = 1; break; }
        ts[i].src_bytes = rows * srb;
        ts[i].out_type = ts[i].type;
        ts[i].out_bytes = ts[i].src_bytes;
        ts[i].convert = 0;
        if (ts[i].ndims >= 2 && ts[i].type != target) {
            const size_t orb = mh_type_row_bytes(target, (int)ts[i].ne[0]);
            if (orb) {
                if (rows > UINT64_MAX / orb) { fail = 1; break; }
                ts[i].out_type = target;
                ts[i].out_bytes = rows * (uint64_t)orb;
                ts[i].convert = 1;
            }
            /* A row whose width is not a multiple of the target block size
             * stays in its source layout, like norms and small projection
             * matrices. */
        }
    }
    info_end = r.pos;
    if (fail) {
        if (!err || !err[0]) snprintf(err, errcap, "cannot parse tensor info");
        free_tensors(ts, n_tensors);
        close(sfd);
        return -1;
    }

    const uint64_t meta_len = meta_end - 24;
    uint64_t info_len = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t n = tensor_info_bytes(ts, (int)i);
        if (info_len > UINT64_MAX - n) { fail = 1; break; }
        info_len += n;
    }
    (void)info_end;
    const uint64_t out_data_start = align_up(24 + meta_len + info_len, alignment);
    uint64_t cur = 0;
    for (uint64_t i = 0; i < n_tensors && !fail; i++) {
        uint64_t a = align_up(cur, alignment);
        ts[i].out_off = a;
        if (a > UINT64_MAX - ts[i].out_bytes) { fail = 1; break; }
        cur = a + ts[i].out_bytes;
    }
    const uint64_t src_data_start = align_up(info_end, alignment);
    for (uint64_t i = 0; i < n_tensors && !fail; i++) {
        if (src_data_start > UINT64_MAX - ts[i].src_off ||
            src_data_start + ts[i].src_off > UINT64_MAX - ts[i].src_bytes ||
            src_data_start + ts[i].src_off + ts[i].src_bytes > file_size) {
            snprintf(err, errcap, "tensor %s data is outside the file", ts[i].name);
            fail = 1;
        }
    }
    if (fail) {
        if (!err || !err[0]) snprintf(err, errcap, "tensor data is out of range");
        free_tensors(ts, n_tensors);
        close(sfd);
        return -1;
    }

    char tmp[1200];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", dst, (long)getpid()) >= (int)sizeof tmp) {
        snprintf(err, errcap, "target path is too long");
        free_tensors(ts, n_tensors);
        close(sfd);
        return -1;
    }
    int dfd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (dfd < 0) {
        snprintf(err, errcap, "cannot create %s: %s", tmp, strerror(errno));
        free_tensors(ts, n_tensors);
        close(sfd);
        return -1;
    }

    int rc = 0;
    /* header */
    if (write_all(dfd, "GGUF", 4) != 0 || write_all(dfd, &version, 4) != 0 ||
        write_all(dfd, &n_tensors, 8) != 0 || write_all(dfd, &n_kv, 8) != 0 ||
        copy_range(sfd, dfd, 24, meta_len) != 0) {
        snprintf(err, errcap, "cannot write GGUF header");
        rc = -1;
    }
    /* tensor infos */
    for (uint64_t i = 0; i < n_tensors && rc == 0; i++) {
        uint64_t nl = strlen(ts[i].name);
        uint32_t nd = (uint32_t)ts[i].ndims, ty = (uint32_t)ts[i].out_type;
        if (write_all(dfd, &nl, 8) != 0 || write_all(dfd, ts[i].name, (size_t)nl) != 0 ||
            write_all(dfd, &nd, 4) != 0) {
            snprintf(err, errcap, "cannot write tensor info %s", ts[i].name);
            rc = -1; break;
        }
        for (int d = 0; d < ts[i].ndims; d++)
            if (write_all(dfd, &ts[i].ne[d], 8) != 0) {
                snprintf(err, errcap, "cannot write tensor info %s", ts[i].name);
                rc = -1; break;
            }
        if (rc) break;
        if (write_all(dfd, &ty, 4) != 0 || write_all(dfd, &ts[i].out_off, 8) != 0) {
            snprintf(err, errcap, "cannot write tensor info %s", ts[i].name);
            rc = -1; break;
        }
    }
    if (rc == 0) {
        off_t curp = lseek(dfd, 0, SEEK_CUR);
        if (curp < 0 || (uint64_t)curp > out_data_start ||
            write_pad(dfd, out_data_start - (uint64_t)curp) != 0) {
            snprintf(err, errcap, "cannot pad GGUF data section");
            rc = -1;
        }
    }

    for (uint64_t i = 0; i < n_tensors && rc == 0; i++) {
        const uint64_t want = out_data_start + ts[i].out_off;
        off_t curp = lseek(dfd, 0, SEEK_CUR);
        if (curp < 0 || (uint64_t)curp > want ||
            write_pad(dfd, want - (uint64_t)curp) != 0) {
            snprintf(err, errcap, "cannot place tensor %s", ts[i].name);
            rc = -1;
            break;
        }
        if (!ts[i].convert) {
            if (copy_range(sfd, dfd, src_data_start + ts[i].src_off, ts[i].src_bytes) != 0) {
                snprintf(err, errcap, "cannot copy tensor %s", ts[i].name);
                rc = -1;
                break;
            }
        } else {
            const int ne0 = (int)ts[i].ne[0];
            const size_t srb = mh_type_row_bytes(ts[i].type, ne0);
            const size_t orb = mh_type_row_bytes(ts[i].out_type, ne0);
            const uint64_t rows = ts[i].src_bytes / (uint64_t)srb;
            float *row = malloc(sizeof(float) * (size_t)ne0);
            unsigned char *sb = malloc(srb), *ob = malloc(orb);
            if (!row || !sb || !ob) {
                snprintf(err, errcap, "out of memory for tensor %s", ts[i].name);
                free(row); free(sb); free(ob);
                rc = -1;
                break;
            }
            for (uint64_t rr = 0; rr < rows && rc == 0; rr++) {
                const uint64_t soff = src_data_start + ts[i].src_off + rr * (uint64_t)srb;
                /* one row at a time, through a small pread loop */
                size_t got = 0;
                while (got < srb) {
                    ssize_t n = pread(sfd, sb + got, srb - got, (off_t)(soff + got));
                    if (n < 0) { if (errno == EINTR) continue; break; }
                    if (n == 0) break;
                    got += (size_t)n;
                }
                if (got != srb) { rc = -1; break; }
                mh_ref_dequant(row, sb, ne0, ts[i].type);
                size_t enc = mh_q_encode(ob, row, ne0, ts[i].out_type);
                if (enc != orb) { rc = -1; break; }
                if (write_all(dfd, ob, orb) != 0) { rc = -1; break; }
            }
            free(row); free(sb); free(ob);
            if (rc != 0 && (!err || !err[0]))
                snprintf(err, errcap, "cannot quantize tensor %s", ts[i].name);
        }
    }
    if (rc == 0) {
        const uint64_t end = out_data_start + align_up(data_end_offset(ts, n_tensors), alignment);
        off_t curp = lseek(dfd, 0, SEEK_CUR);
        if (curp < 0 || (uint64_t)curp > end ||
            write_pad(dfd, end - (uint64_t)curp) != 0) {
            snprintf(err, errcap, "cannot write final padding");
            rc = -1;
        }
    }
    if (close(dfd) != 0) {
        if (rc == 0) snprintf(err, errcap, "cannot close output file");
        rc = -1;
    }
    if (rc == 0) {
        if (rename(tmp, dst) != 0) {
            snprintf(err, errcap, "cannot rename %s to %s: %s", tmp, dst, strerror(errno));
            rc = -1;
        }
    }
    if (rc != 0) unlink(tmp);
    if (rc == 0 && err && errcap) err[0] = 0;
    else if (rc != 0 && err && errcap && !err[0])
        snprintf(err, errcap, "quantize write failed");
    free_tensors(ts, n_tensors);
    close(sfd);
    return rc;
}
