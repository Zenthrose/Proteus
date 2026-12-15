#ifndef MH_MEM_H
#define MH_MEM_H

#include <pthread.h>
#include <stddef.h>

typedef struct mh_ring {
    void *buf;
    size_t cap;
    size_t head, tail;     /* absolute write / read positions */
    pthread_mutex_t mtx;
    pthread_cond_t cv_data;
    int closed;
} mh_ring;

void   ring_init(mh_ring *r, size_t capacity);
void   ring_free(mh_ring *r);
int    ring_push(mh_ring *r, const void *data, size_t n);
size_t ring_pop(mh_ring *r, void *out, size_t max);
size_t ring_available(mh_ring *r);
void   ring_close(mh_ring *r);

#endif
