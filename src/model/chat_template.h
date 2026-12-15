/* chat_template.h - render a GGUF tokenizer.chat_template string.
 *
 * The templates HuggingFace ships are Jinja2 programs. This is a small, safe
 * interpreter for the common chat-template subset: messages, roles, loops,
 * if/elif/else, set, filters, comparisons, bos/eos tokens and
 * add_generation_prompt. Anything outside the subset returns -1 with a clear
 * error so the caller can fall back to its built-in template.
 */
#ifndef MH_CHAT_TEMPLATE_H
#define MH_CHAT_TEMPLATE_H

#include <stddef.h>

typedef struct {
    const char *role;
    const char *content;
} mh_chat_msg;

/* Render template tpl into out.
 *
 * system, when non-NULL and non-empty, is prepended as a system message unless
 * msgs already starts with a system role. It is also exposed as the template
 * variable "system".
 *
 * bos/eos are exposed as bos_token/eos_token; this function does not insert
 * them on its own. The caller should not add a second bos when the rendered
 * text already starts with bos_token.
 *
 * Returns 0 on success and -1 on an unsupported template or malformed input.
 * err, when non-empty, says what failed.
 */
int chat_template_render(const char *tpl, const char *system,
                         const mh_chat_msg *msgs, int n_msgs,
                         int add_generation_prompt,
                         const char *bos, const char *eos,
                         char *out, size_t outcap,
                         char *err, size_t errcap);

/* Self-check of the interpreter and filters. Returns 0 when all cases pass. */
int chat_template_selftest(char *err, size_t errcap);

#endif
