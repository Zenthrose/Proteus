/* quantize.h - rewrite a GGUF file into a requested weight format. */
#ifndef MH_QUANTIZE_H
#define MH_QUANTIZE_H

#include <stddef.h>

/* Map a target name to an MH_T_* type. Returns -1 for an unknown name. */
int mh_quantize_type(const char *name);

/* Copy src to dst, converting 2-D weights to the requested type while keeping
 * metadata and tensors that cannot be quantized (1-D norms and biases) as they
 * are. Returns 0 on success, -1 on error with a message in err. */
int mh_quantize_file(const char *src, const char *dst, const char *type,
                     char *err, size_t errcap);

#endif
