/* jparse.h - a small reader for the flat JSON object a tool call carries.
 *
 * The agent gets one line from the model:
 *   TOOL_CALL {"tool":"read_file","args":{"path":"src/app/main.c"}}
 * This reads that object without guessing: keys are matched as keys, strings
 * are unescaped (including \u), empty strings are values, and anything nested
 * inside a value is skipped, never mistaken for a key of the outer object.
 */
#ifndef MH_JPARSE_H
#define MH_JPARSE_H

#include <stddef.h>

#define JP_MAX_PAIRS 12

typedef struct {
    char *key;         /* owned by the list, freed by jp_free */
    char *val;         /* owned by the list, freed by jp_free: no shared buffer, so
                        * a later value can never move an earlier one */
    int   is_obj;      /* 1 when the value was an object or array (val holds its text) */
} jpair;

typedef struct {
    jpair p[JP_MAX_PAIRS];
    int   n;
} jpairs;

/* obj must point at '{'. Returns 0 on success. Free with jp_free. */
int  jp_parse_object(const char *obj, jpairs *out);
void jp_free(jpairs *j);
/* the value of key, or NULL when the key is absent */
const char *jp_get(const jpairs *j, const char *key);
/* the object text of key, ready to hand to jp_parse_object */
const char *jp_get_obj(const jpairs *j, const char *key);

#endif
