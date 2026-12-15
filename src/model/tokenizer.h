#ifndef MH_TOKENIZER_H
#define MH_TOKENIZER_H

#include <stddef.h>

#include "model/gguf.h"

typedef struct mh_tokenizer mh_tokenizer;

mh_tokenizer *tok_init(const mh_gguf *g);
void          tok_free(mh_tokenizer *t);
int           tok_vocab_size(const mh_tokenizer *t);
int           tok_bos(const mh_tokenizer *t);
int           tok_eos(const mh_tokenizer *t);
int           tok_lookup(const mh_tokenizer *t, const char *s);
int           tok_is_special(const mh_tokenizer *t, int id);
const char   *tok_piece(const mh_tokenizer *t, int id);
size_t        tok_piece_text(const char *piece, char *out, size_t cap);
/* token -> raw text, using this vocabulary's byte mapping */
size_t        tok_text(const mh_tokenizer *t, int id, char *out, size_t cap);

int tok_encode(const mh_tokenizer *t, const char *text, int *ids, int max_ids);
/* Name of the pre-tokenizer family picked from tokenizer.ggml.pre, or "none".
 * Exposed so --inspect and the checks can show which split rules are active. */
const char *tok_pre_name(const mh_tokenizer *t);

/* Where a control token starts in the text, and how many ids cover the text
 * before it. The encode cuts the text at every control token, so ids[0..n_ids)
 * is exactly the encode of text[0..off): the rest of the text cannot change
 * them. A session uses this to tokenize only the new part of a chat. */
typedef struct { size_t off; int n_ids; } mh_tok_mark;

/* the same ids as tok_encode, and up to max_marks marks in text order; a model
 * with no control token marks nothing */
int tok_encode_marked(const mh_tokenizer *t, const char *text, int *ids, int max_ids,
                      mh_tok_mark *marks, int max_marks, int *n_marks);

#endif
