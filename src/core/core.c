#include <sys/mman.h>

#include "core/core.h"
#include "core/memplan.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

int    mh_logits_all;
int    mh_op_on;
int    mh_diag_on;
double mh_op_sec[MH_OP_N];
double mh_attn_sec;
long   mh_op_calls[MH_OP_N];
double mh_layer_sec;
double mh_norm_sec;

double mh_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

long mh_rss_bytes(void)
{
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    long size = 0, resident = 0;
    if (fscanf(f, "%ld %ld", &size, &resident) != 2) resident = -1;
    fclose(f);
    return resident < 0 ? -1 : resident * (long)sysconf(_SC_PAGESIZE);
}

/* the plan's cap, named in the message so the run knows why it stopped */
static const char *cap_text(char *buf, size_t n)
{
    size_t cap = mh_mem_plan_cap();
    if (cap) snprintf(buf, n, "; the memory plan caps this process at %.0f MiB",
                      (double)cap / 1048576.0);
    else snprintf(buf, n, "; raise the plan with --mem <mib>");
    return buf;
}

static long meminfo_kb(const char *field)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long value = -1;
    size_t flen = strlen(field);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, field, flen) == 0) {
            value = atol(line + flen);
            break;
        }
    }
    fclose(f);
    return value < 0 ? -1 : value * 1024;
}

long mh_total_ram(void) { return meminfo_kb("MemTotal:"); }
long mh_avail_ram(void) { return meminfo_kb("MemAvailable:"); }

void *mh_alloc_aligned(size_t n, size_t align)
{
    if (n == 0) n = 1;
    /* the rounding below wraps for a size close to SIZE_MAX, and a caller would
     * then get a small buffer for a big request */
    if (n > SIZE_MAX - align) MH_FATAL("allocation of %zu bytes is too large", n);
    size_t rounded = (n + align - 1) & ~(align - 1);
    void *p = aligned_alloc(align, rounded);
    if (!p) {
        char why[128];
        MH_FATAL("out of memory (%zu bytes)%s", n, cap_text(why, sizeof why));
    }
    memset(p, 0, rounded);
    return p;
}

void *mh_alloc(size_t n) { return mh_alloc_aligned(n, 64); }

void *mh_alloc_lazy(size_t n)
{
    if (n == 0) n = 1;
    size_t pages = (n + 4095u) & ~(size_t)4095u;
    /* MAP_NORESERVE: the kernel counts nothing until a page is written, and a
     * fresh anonymous page is already zero, so nothing has to be memset here */
    void *p = mmap(NULL, pages, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

void mh_free_lazy(void *p, size_t n)
{
    if (!p) return;
    if (n == 0) n = 1;
    munmap(p, (n + 4095u) & ~(size_t)4095u);
}

void *mh_realloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);
    if (!q) MH_FATAL("out of memory (%zu bytes)", n);
    return q;
}

void mh_free(void *p) { free(p); }

char *mh_read_file(const char *path, size_t *out_len)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) { close(fd); return NULL; }
    size_t len = (size_t)st.st_size;
    char *buf = mh_alloc(len + 1);
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, buf + got, len - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(fd);
    buf[got] = 0;
    if (out_len) *out_len = got;
    return buf;
}

int mh_write_file(const char *path, const void *data, size_t len)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return -1;
    const char *p = data;
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w <= 0) { close(fd); return -1; }
        done += (size_t)w;
    }
    close(fd);
    return 0;
}

int mh_ensure_dir(const char *path)
{
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof tmp) return -1;
    memcpy(tmp, path, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = 0;
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

uint64_t mh_hash_bytes(const void *p, size_t n)
{
    const unsigned char *s = p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t mh_hash_str(const char *s) { return mh_hash_bytes(s, strlen(s)); }

/* --- arena: bump allocator over a list of blocks --- */

struct mh_block {
    struct mh_block *next;
    size_t cap, used;
    unsigned char data[];
};

struct mh_arena {
    struct mh_block *head;
    size_t block_size;
};

mh_arena *mh_arena_new(size_t block_size)
{
    mh_arena *a = mh_alloc(sizeof *a);
    a->block_size = block_size < 4096 ? 4096 : block_size;
    return a;
}

void *mh_arena_alloc(mh_arena *a, size_t n)
{
    n = (n + 15) & ~(size_t)15;
    if (!a->head || a->head->used + n > a->head->cap) {
        size_t cap = n > a->block_size ? n : a->block_size;
        struct mh_block *b = mh_alloc(sizeof *b + cap);
        b->cap = cap;
        b->next = a->head;
        a->head = b;
    }
    void *p = a->head->data + a->head->used;
    a->head->used += n;
    return p;
}

char *mh_arena_strdup(mh_arena *a, const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = mh_arena_alloc(a, n);
    memcpy(p, s, n);
    return p;
}

void mh_arena_free(mh_arena *a)
{
    if (!a) return;
    struct mh_block *b = a->head;
    while (b) {
        struct mh_block *next = b->next;
        free(b);
        b = next;
    }
    free(a);
}
