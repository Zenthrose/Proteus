/* mem.c - kept as a separate translation unit so the build list stays stable.
 * Allocator and arena live in core.c; this file holds the ring buffer used to
 * pass token events from the inference thread to the UI thread. */
#include "core/mem.h"

#include <string.h>

#include "core/core.h"

void ring_init(mh_ring *r, size_t capacity)
{
    r->buf = mh_alloc(capacity);
    r->cap = capacity;
    r->head = 0;
    r->tail = 0;
    pthread_mutex_init(&r->mtx, NULL);
    pthread_cond_init(&r->cv_data, NULL);
    r->closed = 0;
}

void ring_free(mh_ring *r)
{
    pthread_mutex_destroy(&r->mtx);
    pthread_cond_destroy(&r->cv_data);
    free(r->buf);
    memset(r, 0, sizeof *r);
}

int ring_push(mh_ring *r, const void *data, size_t n)
{
    pthread_mutex_lock(&r->mtx);
    for (;;) {
        size_t used = r->head - r->tail;
        if (used + n <= r->cap) break;
        if (r->closed) { pthread_mutex_unlock(&r->mtx); return -1; }
        /* consumer must drain; park briefly */
        pthread_mutex_unlock(&r->mtx);
        struct timespec ts = { 0, 1000000 };
        nanosleep(&ts, NULL);
        pthread_mutex_lock(&r->mtx);
    }
    size_t pos = r->head % r->cap;
    size_t first = MH_MIN(n, r->cap - pos);
    memcpy((char *)r->buf + pos, data, first);
    if (first < n) memcpy(r->buf, (const char *)data + first, n - first);
    r->head += n;
    pthread_cond_signal(&r->cv_data);
    pthread_mutex_unlock(&r->mtx);
    return 0;
}

size_t ring_pop(mh_ring *r, void *out, size_t max)
{
    pthread_mutex_lock(&r->mtx);
    size_t used = r->head - r->tail;
    size_t n = used < max ? used : max;
    size_t pos = r->tail % r->cap;
    size_t first = MH_MIN(n, r->cap - pos);
    if (n) {
        memcpy(out, (char *)r->buf + pos, first);
        if (first < n) memcpy((char *)out + first, r->buf, n - first);
    }
    r->tail += n;
    pthread_mutex_unlock(&r->mtx);
    return n;
}

size_t ring_available(mh_ring *r)
{
    pthread_mutex_lock(&r->mtx);
    size_t used = r->head - r->tail;
    pthread_mutex_unlock(&r->mtx);
    return used;
}

void ring_close(mh_ring *r)
{
    pthread_mutex_lock(&r->mtx);
    r->closed = 1;
    pthread_cond_broadcast(&r->cv_data);
    pthread_mutex_unlock(&r->mtx);
}
