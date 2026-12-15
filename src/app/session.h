/* session.h - one loaded model, kept warm, and the API the GUI calls.
 *
 * The CLI opens a file, runs, and exits. The GUI must not pay the open cost
 * again for every turn, so this holds the model, the weight store, the context
 * and the tokenizer open, and reuses the kv cache by prefix between turns.
 */
#ifndef MH_SESSION_H
#define MH_SESSION_H

#include <stddef.h>
#include "model/tokenizer.h"
#include "vision/vlprompt.h"

typedef struct mh_session mh_session;

/* numbers for one turn, and one line for the head up display */
typedef struct {
    int    n_prompt, n_tokens;
    double prefill_s, decode_s, tok_s;   /* tok_s is decode tokens per second */
    double kernel_s, wait_s, disk_gib, rss_mib;
    double disk_rate_gbs;                    /* engine reads while the turn ran */
    double resident_share, cache_share, disk_share;  /* share of weight bytes */
    double tokenize_s, sample_s;             /* --diag breakdown */
    int    cancelled;
} mh_stats;

typedef struct {
    void (*on_token)(void *ud, const char *text);        /* visible answer text only */
    void (*on_status)(void *ud, const char *what);       /* "prefill" "decode" */
    void *ud;
    void (*on_reasoning)(void *ud, const char *text);    /* think-block text only */
} mh_gen_cb;

typedef struct {
    const char *role;      /* "system" "user" "assistant" */
    const char *content;
} mh_msg;

/* What the session takes from the command line. Every field is optional: 0 or
 * -1 means "the engine's own rule", the same rule the one shot path uses. */
typedef struct {
    int    n_ctx;       /* 0: the longest context the memory plan can hold */
    int    threads;     /* 0: the model's profile */
    size_t chunk;       /* 0: the model and disk decide */
    size_t cache;       /* 0 or (size_t)-1: the memory plan decides */
    int    direct;      /* -1: pick from the file size, 0: buffered, 1: O_DIRECT */
    float  rope_scale;  /* >0: override the file's linear rope scale */
    int    no_bos;      /* 1: never add the bos token, even when the file asks */
#define MH_SESSION_MAX_STOPS 8
#define MH_SESSION_MAX_BIAS 64
    int    top_k;       /* 0: 40 */
    float  repeat_penalty;  /* 0: 1.05, and 1.0 for a greedy turn */
    unsigned seed;      /* 0: 1234 */
    float  min_p, presence_penalty, frequency_penalty, typical_p;
    const char *stop[MH_SESSION_MAX_STOPS];
    int    n_stops;
    const char *grammar;      /* GBNF text, or NULL */
    const char *json_schema;  /* JSON schema text, or NULL */
    const int *bias_ids;
    const float *bias_values;
    int    n_bias;
} mh_session_opts;

/* n_ctx 0 means the longest context the memory plan can hold. threads 0 means
 * auto. This is session_open_opts with every field left at its default. */
mh_session *session_open(const char *model_path, int n_ctx, int threads,
                         char *err, size_t errcap);
mh_session *session_open_opts(const char *model_path, const mh_session_opts *o,
                              char *err, size_t errcap);
void        session_close(mh_session *s);
const char *session_model(const mh_session *s);
const char *session_arch(const mh_session *s);
const char *session_backend(const mh_session *s);
int         session_ctx(const mh_session *s);
/* Reasoning text from the last turn (without the think markers), or "". */
const char *session_last_reasoning(const mh_session *s);
/* tokens the text takes in this model's tokenizer; -1 when it cannot be sized */
int         session_token_count(mh_session *s, const char *text);
/* The same count, but it stops as soon as the text is known to be over
 * `limit`, so the answer is only exact up to limit + 1. A caller that asks
 * "does this fit" gets the same verdict and pays for less of a long text. */
int         session_token_count_upto(mh_session *s, const char *text, int limit);
int         session_threads(const mh_session *s);

/* Render the conversation in this file's own template, ending with the
 * assistant marker, ready to tokenize. */
const char *session_tpl_name(const char *arch, const mh_tokenizer *tok);
void session_render(mh_session *s, const char *system, const mh_msg *m, int n,
                    char *out, size_t cap);
/* Render one family by name ("chatml", "gemma", "gemma-4", "mistral",
 * "deepseek", "kimi", "lfm3", "qwen2.5") with no model open. 0, or -1 for an
 * unknown name. --toolcheck uses it to pin what each family writes. */
int session_render_family(const char *family, const char *system, const mh_msg *m, int n,
                          char *out, size_t cap);
/* Template without an assistant marker: for a task prompt that the caller
 * finishes with its own instruction. Not used by the GUI chat. */

/* Attach the vision half of a VL model (an mmproj file). The rows it makes must
 * be as wide as this model's embedding, or the file is refused. */
int         session_set_mmproj(mh_session *s, const char *path, char *err, size_t errcap);
int         session_has_vision(const mh_session *s);
/* The media the next turn sends. A prompt uses an asset where it says
 * <image>, <audio> or <video>. NULL or "" clears it. */
void        session_set_image(mh_session *s, const char *path);
const char *session_image(const mh_session *s);
int         session_has_audio(const mh_session *s);
void        session_set_audio(mh_session *s, const char *path);
const char *session_audio(const mh_session *s);
void        session_set_video(mh_session *s, const char *path);
const char *session_video(const mh_session *s);
/* Largest image side budget in pixels for the vision tower (0 = 768 x 768). */
void        session_set_max_pixels(mh_session *s, int px);
int         session_max_pixels(const mh_session *s);
/* Maximum video frames to keep (0 = MH_VIDEO_DEFAULT_FRAMES). */
void        session_set_video_frames(mh_session *s, int frames);
int         session_video_frames(const mh_session *s);

/* One turn. Returns 0, -1 on error, -2 when the turn does not fit the context,
 * -3 when it was cancelled. reply gets the visible text. */
int session_ask(mh_session *s, const char *prompt, int max_tokens, float temp,
                float top_p, int greedy, const mh_gen_cb *cb, mh_stats *st,
                char *reply, size_t replycap, char *err, size_t errcap);
/* Ask with an explicit per-prompt media list (history turns keep their own
 * assets). NULL media uses the session's current image/audio/video. */
int session_ask_media(mh_session *s, const char *prompt, const mh_media_list *media,
                      int max_tokens, float temp, float top_p, int greedy,
                      const mh_gen_cb *cb, mh_stats *st, char *reply,
                      size_t replycap, char *err, size_t errcap);
/* Synthesize speech with the lfm3a_gen decoder of the attached projector.
 * text is spoken in language (NULL/"en" = American English) with voice
 * ("female" default or "male"). max_frames <= 0 uses 512. temp < 0 keeps
 * the model's sampling temperature. Writes a mono 24 kHz 16-bit WAV. */
int session_speak(mh_session *s, const char *text, const char *voice,
                  const char *language, const char *wav_path, int max_frames,
                  float temp, unsigned seed, char *err, size_t errcap);
void session_cancel(mh_session *s);
int  session_busy(const mh_session *s);
/* Per-request sampling override for the next turns (HTTP server). */
void session_set_turn_sampling(mh_session *s, int top_k, float repeat_penalty,
                               unsigned seed);
/* drop the kept token history, so the next turn prefills from zero */
void session_reset_history(mh_session *s);

#endif
