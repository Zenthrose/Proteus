/* grammar.h - token-level constrained decoding: GBNF rules and JSON schema.
 *
 * A grammar is a bytecode NFA over Unicode code points. Token text is fed
 * through it as UTF-8 bytes; an incomplete UTF-8 sequence at the end of a
 * token is kept and completed by the next token, so byte-level BPE vocabularies
 * work. The grammar can attach a token text table, mask a logits row for the
 * next token, advance by the chosen token, and say whether EOS is allowed.
 */
#ifndef MH_GRAMMAR_H
#define MH_GRAMMAR_H

#include <stddef.h>

typedef struct mh_grammar mh_grammar;

/* Return the token's text in buf (raw bytes, no NUL needed), or -1 on error.
 * The returned length must be < cap. Control tokens may return 0 bytes. */
typedef int (*mh_grammar_token_fn)(void *ud, int id, char *buf, size_t cap);

/* Parse GBNF text. root may be NULL, which looks for a rule named "root" and
 * falls back to the first rule. Returns NULL and fills err on a parse error. */
mh_grammar *mh_grammar_parse_gbnf(const char *src, const char *root,
                                  char *err, size_t errcap);

/* Convert a JSON schema document to GBNF and build a grammar.
 * Supported: type (string or array), object with properties/required and
 * additionalProperties false/true/schema, array/items, string, number,
 * integer, boolean, null, enum, const, anyOf/oneOf, nullable, and local
 * $ref to #/$defs/... or #/definitions/... . */
mh_grammar *mh_grammar_from_json_schema(const char *schema,
                                        char *err, size_t errcap);

void mh_grammar_free(mh_grammar *g);

/* Attach the vocabulary once before filtering. The token texts are copied. */
int  mh_grammar_attach_tokens(mh_grammar *g, int n_vocab,
                              mh_grammar_token_fn fn, void *ud,
                              char *err, size_t errcap);

/* Rewind the grammar to its start state. Token table stays attached. */
void mh_grammar_reset(mh_grammar *g);

/* Mask logits for the next token. Disallowed tokens become -INFINITY.
 * eos_id < 0 means no EOS slot. allow_eos gates whether EOS is permitted when
 * the grammar is complete. Returns the number of allowed tokens, or -1 when
 * tokens are not attached. */
int  mh_grammar_filter(mh_grammar *g, float *logits, int n_vocab,
                       int eos_id, int allow_eos);

/* Advance by the chosen token id (requires attached tokens) or by raw text.
 * Returns 0 on success, -1 when the text is not allowed. */
int  mh_grammar_advance_token(mh_grammar *g, int token_id);
int  mh_grammar_advance_text(mh_grammar *g, const char *text, size_t len);

/* 1 when the grammar is in an accepting state and has no partial UTF-8. */
int  mh_grammar_accepts_eos(const mh_grammar *g);
int  mh_grammar_attached(const mh_grammar *g);

#endif
