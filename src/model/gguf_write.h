/* gguf_write.h - quant block encoders shared by the tiny model writer and the
 * GGUF quantizer. */
#ifndef MH_GGUF_WRITE_H
#define MH_GGUF_WRITE_H

#include <stddef.h>

/* Encode n float values (n must be a whole number of blocks for the type) into
 * dst. Returns the number of bytes written, or 0 for an unsupported type or a
 * bad length. Supported: F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q3_K, Q2_K. */
size_t mh_q_encode(unsigned char *dst, const float *x, int n, int type);

#endif
