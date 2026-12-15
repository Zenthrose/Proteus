/* session.c - the model stays loaded, the kv cache is reused by prefix. */
#include "app/session.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <string.h>

#include "core/core.h"
#include "core/memplan.h"
#include "core/cpu.h"
#include "infer/forward.h"
#include "math/math.h"
#include "model/gguf.h"
#include "model/grammar.h"
#include "model/reason.h"
#include "model/sampler.h"
#include "model/tokenizer.h"
#include "model/chat_template.h"
#include "model/weightstore.h"
#include "audio/audio.h"
#include "vision/lfm3gen.h"
#include "vision/mmproj.h"
#include "vision/vlprompt.h"
#include "vision/vlvideo.h"

struct mh_session {
    mh_model m;
    mh_ws ws;
    mh_ctx c;
    mh_tokenizer *tok;
    char path[1024];
    char arch[64];
    char be[16];

    int *ids;          /* tokens already in the kv cache, in order */
    int n_ids, cap_ids;
    int pos;

    /* The last prompt, so the next turn tokenizes only the new part: its text,
     * its ids, and one mark for every control token (where the encode cut the
     * text). conv_ok is 0 when the model has no control token, or when the mark
     * list was full: then every turn takes the full encode. */
    char *conv;
    size_t conv_len;
    int *conv_ids;
    int conv_n;
    mh_tok_mark *conv_marks;
    int conv_n_marks;
    int conv_ok;

    int stop_ids[8];
    int n_stop;

    /* the turn options --chat, --agent and --image hand to the sampler. A turn
     * cannot change them, so the CLI and the window run the same sampler. */
    int no_bos, top_k;
    float repeat_penalty;
    unsigned seed;
    float min_p, presence_penalty, frequency_penalty, typical_p;
    char *stops[MH_SESSION_MAX_STOPS];
    int n_stops;
    int bias_ids[MH_SESSION_MAX_BIAS];
    float bias_values[MH_SESSION_MAX_BIAS];
    int n_bias;
    mh_grammar *gram;
    char *last_reason;
    size_t last_reason_len, last_reason_cap;

    /* the vision half, when one is attached, and the image for the next turn */
    mh_mmproj mm;
    int has_mm;
    int max_pixels;
    int video_frames;
    char image[1024];
    char audio[1024];
    char video[1024];
    int rpos;                 /* rope position of the next decoded token */

    pthread_mutex_t gen_mu;   /* one turn at a time */
    int busy;
    volatile int cancel;
};

typedef struct {
    int n_prompt;
    double prefill_s;
} turn_state;

static double now_s(void) { return mh_now(); }

static int gram_tok_text(void *ud, int id, char *buf, size_t cap)
{
    return (int)tok_text((const mh_tokenizer *)ud, id, buf, cap);
}

/* callback for the reason splitter: reasoning goes to its own buffer and
 * callback, visible text goes to the caller's reply and on_token */
typedef struct {
    mh_session *s;
    const mh_gen_cb *cb;
    char *reply;
    size_t replycap;
    size_t *ro;
    int *cut;
} reason_out;

static void reason_emit(void *ud, int reasoning, const char *text, size_t len)
{
    reason_out *o = ud;
    if (!o || !text || !len) return;
    if (reasoning) {
        mh_session *s = o->s;
        if (s->last_reason_len + len + 1 > s->last_reason_cap) {
            size_t ncap = s->last_reason_cap ? s->last_reason_cap : 1024;
            while (ncap < s->last_reason_len + len + 1) ncap *= 2;
            char *np = realloc(s->last_reason, ncap);
            if (!np) return;
            s->last_reason = np;
            s->last_reason_cap = ncap;
        }
        memcpy(s->last_reason + s->last_reason_len, text, len);
        s->last_reason_len += len;
        s->last_reason[s->last_reason_len] = 0;
        if (o->cb && o->cb->on_reasoning) {
            char *tmp = malloc(len + 1);
            if (tmp) {
                memcpy(tmp, text, len);
                tmp[len] = 0;
                o->cb->on_reasoning(o->cb->ud, tmp);
                free(tmp);
            }
        }
        return;
    }
    if (o->reply && *o->ro + len + 1 < o->replycap) {
        memcpy(o->reply + *o->ro, text, len);
        *o->ro += len;
        o->reply[*o->ro] = 0;
    } else if (o->reply && !*o->cut) {
        *o->cut = 1;
        MH_LOG("the reply is cut at %zu bytes: the caller's buffer is full", o->replycap);
    }
    if (o->cb && o->cb->on_token) {
        char *tmp = malloc(len + 1);
        if (tmp) {
            memcpy(tmp, text, len);
            tmp[len] = 0;
            o->cb->on_token(o->cb->ud, tmp);
            free(tmp);
        }
    }
}

/* bytes at the tail of text that could begin a stop string */
static size_t stop_hold(const char *text, size_t len, char *const *stops, int n_stops)
{
    size_t hold = 0;
    for (int i = 0; i < n_stops; i++) {
        const char *st = stops[i];
        if (!st || !*st) continue;
        const size_t sl = strlen(st);
        if (sl <= 1) continue;
        const size_t lim = sl - 1 < len ? sl - 1 : len;
        for (size_t k = lim; k > hold; k--)
            if (memcmp(text + len - k, st, k) == 0) { hold = k; break; }
    }
    return hold;
}

/* a prompt of 40 turns has a few hundred control tokens; this is generous */
#define MH_CONV_MARKS 4096

static void conv_clear(mh_session *s)
{
    free(s->conv);
    s->conv = NULL;
    s->conv_len = 0;
    free(s->conv_ids);
    s->conv_ids = NULL;
    s->conv_n = 0;
    free(s->conv_marks);
    s->conv_marks = NULL;
    s->conv_n_marks = 0;
    s->conv_ok = 0;
}

const char *session_model(const mh_session *s) { return s ? s->path : ""; }
const char *session_arch(const mh_session *s) { return s ? s->arch : ""; }
const char *session_backend(const mh_session *s) { return s ? s->be : ""; }
int session_ctx(const mh_session *s) { return s ? s->c.n_ctx : 0; }
const char *session_last_reasoning(const mh_session *s)
{
    return s && s->last_reason ? s->last_reason : "";
}

int session_token_count(mh_session *s, const char *text)
{
    if (!s || !s->tok || !text) return -1;
    size_t cap = strlen(text) + 16;
    int *ids = malloc(sizeof(int) * cap);
    if (!ids) return -1;
    int n = tok_encode(s->tok, text, ids, (int)cap);
    free(ids);
    return n;
}
int session_token_count_upto(mh_session *s, const char *text, int limit)
{
    if (!s || !s->tok || !text) return -1;
    if (limit < 0) limit = 0;
    const size_t cap = (size_t)limit + 2;
    int *ids = malloc(sizeof(int) * cap);
    if (!ids) return -1;
    /* tok_encode fills at most cap ids, so a return of limit + 1 already says
     * "over the limit"; anything at or under limit is the exact count */
    int n = tok_encode(s->tok, text, ids, (int)cap);
    free(ids);
    return n;
}
int session_threads(const mh_session *s) { return s ? ws_threads(&s->ws) : 0; }
int session_busy(const mh_session *s) { return s && s->busy; }
void session_set_turn_sampling(mh_session *s, int top_k, float repeat_penalty,
                               unsigned seed)
{
    if (!s) return;
    if (top_k > 0) s->top_k = top_k;
    if (repeat_penalty > 0.0f) s->repeat_penalty = repeat_penalty;
    if (seed) s->seed = seed;
}
int session_ask(mh_session *s, const char *prompt, int max_tokens, float temp,
                float top_p, int greedy, const mh_gen_cb *cb, mh_stats *st,
                char *reply, size_t replycap, char *err, size_t errcap)
{
    return session_ask_media(s, prompt, NULL, max_tokens, temp, top_p, greedy,
                             cb, st, reply, replycap, err, errcap);
}

void session_cancel(mh_session *s) { if (s) s->cancel = 1; vision_cancel_all(); }

int session_has_vision(const mh_session *s)
{
    return s && s->has_mm && s->mm.type != MH_MMPROJ_NONE;
}
int session_has_audio(const mh_session *s)
{
    return s && s->has_mm && s->mm.atype != MH_MMPROJ_AUDIO_NONE;
}
const char *session_image(const mh_session *s) { return s ? s->image : ""; }
const char *session_audio(const mh_session *s) { return s ? s->audio : ""; }
const char *session_video(const mh_session *s) { return s ? s->video : ""; }
void session_set_max_pixels(mh_session *s, int px) { if (s) s->max_pixels = px; }
int session_max_pixels(const mh_session *s) { return s ? s->max_pixels : 0; }
void session_set_video_frames(mh_session *s, int frames) { if (s) s->video_frames = frames; }
int session_video_frames(const mh_session *s) { return s ? s->video_frames : 0; }

void session_set_image(mh_session *s, const char *path)
{
    if (!s) return;
    snprintf(s->image, sizeof s->image, "%s", path ? path : "");
}
void session_set_audio(mh_session *s, const char *path)
{
    if (!s) return;
    snprintf(s->audio, sizeof s->audio, "%s", path ? path : "");
}
void session_set_video(mh_session *s, const char *path)
{
    if (!s) return;
    snprintf(s->video, sizeof s->video, "%s", path ? path : "");
}

int session_set_mmproj(mh_session *s, const char *path, char *err, size_t errcap)
{
    if (!s || !path || !*path) {
        if (err && errcap) snprintf(err, errcap, "no projector path");
        return -1;
    }
    if (s->has_mm) {
        mmproj_close(&s->mm);
        s->has_mm = 0;
    }
    if (mmproj_open(&s->mm, path, err, errcap) != 0) return -1;
    /* The tower has its own weight store and its own pool. Without a count it
     * stays at one thread, which made an image cost 16 s on the Kimi tower.
     * It reads the same count as the text store, or the machine's own count
     * when the text store took the automatic one. */
    ws_set_threads(&s->mm.ws, ws_threads(&s->ws) > 1 ? ws_threads(&s->ws) : ws_avail_cpus());
    if (s->mm.out_dim != s->c.n_embd) {
        snprintf(err, errcap, "%s: the projector makes %d wide rows, but %s takes %d",
                 path, s->mm.out_dim, s->path, s->c.n_embd);
        mmproj_close(&s->mm);
        return -1;
    }
    if ((int)s->m.g.n_deepstack && s->mm.n_deep != (int)s->m.g.n_deepstack)
        MH_LOG("the projector has %d deepstack mergers, the model asks for %u",
               s->mm.n_deep, s->m.g.n_deepstack);
    s->has_mm = 1;
    return 0;
}

void session_reset_history(mh_session *s)
{
    if (!s) return;
    s->n_ids = 0;
    s->pos = 0;
    conv_clear(s);
}

static const char *tts_language_name(const char *language)
{
    if (!language || !*language) return "American English";
    static const struct { const char *code, *name; } tab[] = {
        { "ar", "Arabic" }, { "da", "Danish" }, { "de", "German" },
        { "el", "Greek" }, { "en", "American English" },
        { "en-us", "American English" }, { "en-gb", "British English" },
        { "fi", "Finnish" }, { "fr", "French" }, { "he", "Hebrew" },
        { "it", "Italian" }, { "ja", "Japanese" }, { "ko", "Korean" },
        { "nl", "Dutch" }, { "pl", "Polish" }, { "pt", "Portuguese" },
        { "es", "Spanish" }, { "sv", "Swedish" }, { "tr", "Turkish" },
        { "zh", "Chinese" },
    };
    char code[32];
    size_t n = strlen(language);
    if (n >= sizeof code) n = sizeof code - 1;
    for (size_t i = 0; i < n; i++) {
        char ch = language[i];
        code[i] = (ch >= 'A' && ch <= 'Z') ? (char)(ch - 'A' + 'a') : ch;
    }
    code[n] = 0;
    for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++)
        if (strcmp(code, tab[i].code) == 0) return tab[i].name;
    const char *dash = strchr(code, '-');
    if (dash) {
        const size_t base = (size_t)(dash - code);
        for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++)
            if (strlen(tab[i].code) == base && strncmp(code, tab[i].code, base) == 0)
                return tab[i].name;
    }
    return language;
}

int session_speak(mh_session *s, const char *text, const char *voice,
                  const char *language, const char *wav_path, int max_frames,
                  float temp, unsigned seed, char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!s || !text || !*text || !wav_path || !*wav_path) {
        snprintf(err, errcap, "speech needs text, a model and an output WAV path");
        return -1;
    }
    if (pthread_mutex_trylock(&s->gen_mu) != 0) {
        snprintf(err, errcap, "the engine is busy with another turn");
        return -1;
    }
    s->busy = 1;
    s->cancel = 0;
    vision_clear_cancel();
    mh_lfm3_gen *gen = NULL;
    char *prompt = NULL;
    int *ids = NULL;
    int rc = -1;

    if (!s->has_mm || !mmproj_has_lfm3_gen(&s->mm)) {
        snprintf(err, errcap, "speech output needs an mmproj with the lfm3a_gen decoder");
        goto out;
    }
    mh_lfm3_gen *g = NULL;
    if (lfm3_gen_open(&s->mm, s->c.n_embd, &g, err, errcap) != 0) goto out;
    gen = g;
    max_frames = max_frames > 0 ? max_frames : 512;
    const char *v = voice && *voice ? voice : "female";
    if (strcasecmp(v, "female") != 0 && strcasecmp(v, "male") != 0) {
        snprintf(err, errcap, "voice must be female or male");
        goto out;
    }
    if (strcasecmp(v, "male") == 0) v = "male";
    else v = "female";
    const char *lang = tts_language_name(language);
    const size_t pcap = strlen(text) + 320;
    prompt = mh_alloc(pcap);
    if (!prompt) { snprintf(err, errcap, "out of memory for the speech prompt"); goto out; }
    snprintf(prompt, pcap,
             "<|im_start|>system\nPerform TTS in %s using a %s voice.<|im_end|>\n"
             "<|im_start|>user\n%s<|im_end|>\n"
             "<|im_start|>assistant\n<think></think><|audio_start|>",
             lang, v, text);
    const size_t idcap = pcap * 2 + 1024;
    ids = mh_alloc(sizeof(int) * idcap);
    if (!ids) { snprintf(err, errcap, "out of memory for the speech prompt ids"); goto out; }
    int np = 0;
    const int bos = tok_bos(s->tok);
    if (bos >= 0) ids[np++] = bos;
    const int got = tok_encode(s->tok, prompt, ids + np, (int)idcap - np);
    if (got <= 0) { snprintf(err, errcap, "the speech prompt tokenizes to nothing"); goto out; }
    np += got;
    if (np + 2 >= s->c.n_ctx) {
        snprintf(err, errcap, "the speech prompt does not fit the %d token context", s->c.n_ctx);
        goto out;
    }
    const int audio_out = tok_lookup(s->tok, "<|audio_out|>");
    if (audio_out < 0) {
        snprintf(err, errcap, "this vocabulary has no <|audio_out|> token");
        goto out;
    }
    lfm3_gen_set_sampling(gen, temp, seed ? seed : s->seed);
    lfm3_gen_reset(gen);

    session_reset_history(s);
    s->pos = 0;
    s->rpos = 0;
    float *hidden = malloc(sizeof(float) * (size_t)s->c.n_embd);
    float *fb = malloc(sizeof(float) * (size_t)s->c.n_embd);
    if (!hidden || !fb) {
        free(hidden); free(fb);
        snprintf(err, errcap, "out of memory for the speech hidden rows");
        goto out;
    }
    int slice = fwd_prompt_slice(&s->c, np);
    if (slice != s->c.bat && fwd_set_batch(&s->c, slice) != 0) {
        free(hidden); free(fb);
        snprintf(err, errcap, "cannot set the speech prompt slice to %d", slice);
        goto out;
    }
    for (int d = 0; d < np; d += s->c.bat) {
        int k = np - d;
        if (k > s->c.bat) k = s->c.bat;
        const int last = (d + k == np);
        if (fwd_forward_vl_hidden(&s->c, ids + d, k, s->pos, NULL, NULL,
                                  last ? hidden : NULL, 0) != 0) {
            free(hidden); free(fb);
            snprintf(err, errcap, "speech prompt forward failed at position %d", s->pos);
            goto out;
        }
        s->pos += k;
    }
    s->rpos = s->pos;
    int frames = 0, failed = 0;
    for (int i = 0; i < max_frames; i++) {
        if (s->cancel) { rc = -3; break; }
        if (s->pos + 2 >= s->c.n_ctx) {
            snprintf(err, errcap, "speech does not fit the %d token context", s->c.n_ctx);
            failed = 1;
            break;
        }
        int codes[12], eos = 0;
        if (lfm3_gen_sample(gen, hidden, codes, &eos, err, errcap) != 0) { failed = 1; break; }
        if (eos) break;
        if (lfm3_gen_decode(gen, codes, err, errcap) != 0) { failed = 1; break; }
        if (lfm3_gen_feedback(gen, codes, fb, err, errcap) != 0) { failed = 1; break; }
        mh_fwd_vl vl;
        memset(&vl, 0, sizeof vl);
        unsigned char one = 1;
        int p3[3] = { s->rpos, s->rpos, s->rpos };
        vl.is_img = &one;
        vl.embd = fb;
        vl.pos3 = p3;
        if (fwd_forward_vl_hidden(&s->c, &audio_out, 1, s->pos, &vl, NULL,
                                  hidden, 0) != 0) {
            snprintf(err, errcap, "speech forward failed at position %d", s->pos);
            failed = 1;
            break;
        }
        s->rpos++;
        s->pos++;
        frames++;
    }
    free(hidden);
    free(fb);
    if (rc == -3 || failed) goto out;
    if (lfm3_gen_flush(gen, err, errcap) != 0) goto out;
    int nsamples = 0;
    const float *pcm = lfm3_gen_pcm(gen, &nsamples);
    if (nsamples <= 0) {
        if (!err[0]) snprintf(err, errcap, "the speech model produced no audio");
        goto out;
    }
    if (mh_wav_write_mono16(wav_path, pcm, nsamples, lfm3_gen_rate(gen), err, errcap) != 0)
        goto out;
    MH_LOG("speech: %d frames, %d samples (%.2f s) -> %s", frames, nsamples,
           (double)nsamples / (double)lfm3_gen_rate(gen), wav_path);
    rc = 0;
out:
    lfm3_gen_free(gen);
    free(prompt);
    free(ids);
    s->busy = 0;
    pthread_mutex_unlock(&s->gen_mu);
    return rc;
}

/* the token ids that end a turn in the templates this engine knows */
static void find_stop_ids(mh_session *s)
{
    static const char *names[] = { "<|im_end|>", "<|endoftext|>", "<|end_of_text|>",
                                   "<|eot_id|>", "<|end|>", "</s>", "<end_of_turn>",
                                   "<turn|>", "<|end▁of▁sentence|>" };
    s->n_stop = 0;
    int eos = tok_eos(s->tok);
    if (eos >= 0 && s->n_stop < 8) s->stop_ids[s->n_stop++] = eos;
    for (size_t i = 0; i < sizeof names / sizeof names[0] && s->n_stop < 8; i++) {
        int id = tok_lookup(s->tok, names[i]);
        if (id < 0 || id == eos) continue;
        int dup = 0;
        for (int k = 0; k < s->n_stop; k++) if (s->stop_ids[k] == id) dup = 1;
        if (!dup) s->stop_ids[s->n_stop++] = id;
    }
}

mh_session *session_open(const char *model_path, int n_ctx, int threads,
                         char *err, size_t errcap)
{
    mh_session_opts o;
    memset(&o, 0, sizeof o);
    o.n_ctx = n_ctx;
    o.threads = threads;
    o.direct = -1;
    return session_open_opts(model_path, &o, err, errcap);
}

mh_session *session_open_opts(const char *model_path, const mh_session_opts *o,
                              char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!model_path || !*model_path) {
        snprintf(err, errcap, "no model path");
        return NULL;
    }
    mh_session *s = calloc(1, sizeof *s);
    if (!s) { snprintf(err, errcap, "out of memory"); return NULL; }
    snprintf(s->path, sizeof s->path, "%s", model_path);
    snprintf(s->be, sizeof s->be, "%s", g_be ? g_be->name : "auto");
    s->max_pixels = 768 * 768;
    s->video_frames = MH_VIDEO_DEFAULT_FRAMES;
    s->no_bos = o ? o->no_bos : 0;
    s->top_k = (o && o->top_k > 0) ? o->top_k : 40;
    s->repeat_penalty = (o && o->repeat_penalty > 0.0f) ? o->repeat_penalty : 1.05f;
    s->seed = (o && o->seed) ? o->seed : 1234u;
    if (o) {
        s->min_p = o->min_p > 0.0f ? o->min_p : 0.0f;
        s->presence_penalty = o->presence_penalty;
        s->frequency_penalty = o->frequency_penalty;
        s->typical_p = o->typical_p;
        s->n_stops = o->n_stops > MH_SESSION_MAX_STOPS ? MH_SESSION_MAX_STOPS : o->n_stops;
        for (int i = 0; i < s->n_stops; i++)
            s->stops[i] = o->stop[i] ? strdup(o->stop[i]) : NULL;
        s->n_bias = o->n_bias > MH_SESSION_MAX_BIAS ? MH_SESSION_MAX_BIAS : o->n_bias;
        for (int i = 0; i < s->n_bias; i++) {
            s->bias_ids[i] = o->bias_ids[i];
            s->bias_values[i] = o->bias_values[i];
        }
    }
    pthread_mutex_init(&s->gen_mu, NULL);

    char e[512] = { 0 };
    if (mh_model_load(&s->m, model_path, e, sizeof e) != 0) {
        snprintf(err, errcap, "%s", e);
        session_close(s);
        return NULL;
    }
    /* a diagnostic override for the linear rope scale a file carries, as on
     * the one shot path: it goes in before the context reads it */
    if (o && o->rope_scale > 0.0f) s->m.g.rope_scale = o->rope_scale;
    snprintf(s->arch, sizeof s->arch, "%s", s->m.g.arch);
    s->tok = tok_init(&s->m.g);
    if (!s->tok) {
        snprintf(err, errcap, "tokenizer init failed");
        session_close(s);
        return NULL;
    }
    /* chunk, cache and read path: the caller's choice when it made one, the
     * engine rule otherwise. A session that read a different chunk than the one
     * shot path would not be the same measurement. */
    const size_t chunk = (o && o->chunk) ? o->chunk : ws_default_chunk(&s->m.g);
    const size_t cache = (o && o->cache && o->cache != (size_t)-1) ? o->cache
                                                                  : ws_default_cache();
    const int direct = o ? o->direct : -1;
    if (ws_open_model(&s->ws, model_path, chunk, direct, cache, s->m.g.n_expert > 0) != 0) {
        snprintf(err, errcap, "cannot open the weight store for %s", model_path);
        session_close(s);
        return NULL;
    }
    /* the profile line names the cpu count from the affinity mask, so it goes
     * out before ws_set_threads pins the caller to one cpu */
    {
        char prof[256];
        mh_profile_describe(&s->m, prof, sizeof prof);
        MH_LOG("%s", prof);
    }
    ws_set_threads(&s->ws, (o && o->threads > 0) ? o->threads : mh_profile_threads(&s->m));
    mh_set_i8_tilet(mh_profile_tile_tokens(&s->m));
    mh_set_i8_lv2(mh_profile_i8_level2(&s->m));
    ws_set_pool_min(mh_profile_pool_min(&s->m));
    ws_set_batch_min(mh_profile_batch_min(&s->m));
    ws_set_batch_max(mh_profile_batch_max(&s->m));

    int nc = (o && o->n_ctx > 0) ? o->n_ctx : (int)s->m.g.n_ctx;
    if (nc <= 0) nc = 2048;
    if (s->m.g.n_ctx > 0 && nc > (int)s->m.g.n_ctx) nc = (int)s->m.g.n_ctx;
    if (nc < 128) nc = 128;

    /* The model says what one token of cache costs; the plan says how much it
     * may have. With no length asked for, open the longest that fits, so a long
     * turn stops at a length the machine chose and not at a late failure. */
    /* A compressed latent is used only when the float one cannot reach the
     * model's own limit inside the plan. */
    const int kvq8 = mh_kv_q8_wanted(&s->m);
    mh_kv_set_q8(kvq8);
    if (kvq8) {
        const size_t allowed = mh_mem_plan_kv_allowed();
        MH_LOG("k/v: the float cache needs %.0f MiB at the model's %d tokens and the plan "
               "allows %.0f MiB, so the latent rows are stored as q8 (%.1f KiB per token)",
               (double)(mh_kv_bytes_per_token(&s->m) *
                        (size_t)(s->m.g.n_ctx > 0 ? s->m.g.n_ctx : 1)) / 1048576.0,
               (int)s->m.g.n_ctx, (double)allowed / 1048576.0,
               (double)mh_kv_bytes_per_token_mode(&s->m, 1) / 1024.0);
    }
    size_t kv_need = 0;
    const size_t plan_total = mh_mem_plan_total();
    if (o && o->n_ctx > 0) {
        /* an explicit context is a known reservation before residency is picked */
        kv_need = mh_kv_bytes_per_token_ctx(&s->m, kvq8, nc) * (size_t)nc;
        if (plan_total && kv_need > plan_total) kv_need = plan_total;
    } else {
        /* Default context: reserve up to a quarter of the plan for k/v. The
         * model's own limit can exceed the machine many times over; reserving
         * all of it would leave nothing for selective residency. */
        const size_t per = mh_kv_bytes_per_token_ctx(&s->m, kvq8, nc);
        kv_need = per * (size_t)nc;
        if (plan_total && kv_need > plan_total) kv_need = plan_total;
        const size_t cap = plan_total / 4;
        if (kv_need > cap) kv_need = cap;
    }
    /* Plan both sides of the budget together: selective residency sees the
     * bytes the requested or default context needs before it takes memory. */
    mh_mem_plan_set_kv_need(kv_need);
    ws_plan_model(&s->ws, &s->m.g);
    mh_mem_plan_report();   /* one line: the total and the shares */
    if (!o || o->n_ctx <= 0) {
        const size_t allowed = mh_mem_plan_kv_allowed();
        const int asked = nc;
        size_t per = 0;
        /* the plan counts two bytes per value where the half store will be on,
         * so the length it picks uses all of the memory it may take */
        nc = mh_kv_ctx_fit(&s->m, kvq8, allowed, nc, &per);
        if (nc != asked)
            MH_LOG("ctx %d tokens: one token needs %.1f KiB of cache, the plan allows "
                   "%.0f MiB, the model's own limit is %d%s", nc, (double)per / 1024.0,
                   (double)allowed / 1048576.0, asked,
                   mh_kv_bytes_per_token_ctx(&s->m, kvq8, nc) <
                           mh_kv_bytes_per_token_mode(&s->m, kvq8)
                       ? " (rows as 16-bit halves)" : "");
    }

    if (fwd_init(&s->c, &s->m, &s->ws, g_be, nc) != 0) {
        snprintf(err, errcap, "cannot allocate the context (%d tokens)", nc);
        session_close(s);
        return NULL;
    }
    fwd_set_batch(&s->c, g_batch_max);

    s->cap_ids = s->c.n_ctx + 8;
    s->ids = mh_alloc(sizeof(int) * (size_t)s->cap_ids);
    if (!s->ids) {
        snprintf(err, errcap, "out of memory for the token history");
        session_close(s);
        return NULL;
    }
    find_stop_ids(s);
    if (o && (o->grammar || o->json_schema)) {
        char gerr[256] = { 0 };
        s->gram = o->grammar ? mh_grammar_parse_gbnf(o->grammar, NULL, gerr, sizeof gerr)
                             : mh_grammar_from_json_schema(o->json_schema, gerr, sizeof gerr);
        if (!s->gram || mh_grammar_attach_tokens(s->gram, s->m.n_vocab,
                gram_tok_text, s->tok, gerr, sizeof gerr) != 0) {
            snprintf(err, errcap, "%s", gerr[0] ? gerr : "cannot build the grammar");
            session_close(s);
            return NULL;
        }
    }
    return s;
}

void session_close(mh_session *s)
{
    if (!s) return;
    if (s->ids) free(s->ids);
    free(s->conv);
    free(s->conv_ids);
    free(s->conv_marks);
    for (int i = 0; i < s->n_stops; i++) free(s->stops[i]);
    if (s->gram) mh_grammar_free(s->gram);
    free(s->last_reason);
    if (s->has_mm) mmproj_close(&s->mm);
    if (s->c.n_ctx > 0) fwd_free(&s->c);
    if (s->ws.fd >= 0) ws_close(&s->ws);
    if (s->tok) tok_free(s->tok);
    if (s->m.g.n_tensors > 0) mh_model_free(&s->m);
    pthread_mutex_destroy(&s->gen_mu);
    free(s);
}

/* --- chat templates -------------------------------------------------------- */

typedef enum { TPL_CHATML, TPL_GEMMA, TPL_GEMMA4, TPL_MISTRAL, TPL_DEEPSEEK, TPL_KIMI,
               TPL_LFM3, TPL_QWEN25 } tpl;

/* Does the vocabulary carry this exact piece? tok_lookup() only knows the
 * control tokens, and [INST] is an ordinary one on the Mistral family. The scan
 * is 131k strcmp on the first call and cached after it. */
static int tok_has_piece(const mh_tokenizer *t)
{
    static const mh_tokenizer *seen;
    static int have;
    if (!t) return 0;
    if (seen == t) return have;
    seen = t;
    have = 0;
    const int n = tok_vocab_size(t);
    for (int i = 0; i < n; i++) {
        const char *p = tok_piece(t, i);
        if (p && strcmp(p, "[INST]") == 0) { have = 1; break; }
    }
    return have;
}

static const char *const tpl_names[] = {
    "chatml", "gemma", "gemma-4", "mistral", "deepseek", "kimi", "lfm3", "qwen2.5"
};

static tpl tpl_pick(const char *a, const mh_tokenizer *tok)
{
    if (!a) return TPL_CHATML;
    /* gemma 4 dropped <start_of_turn> for <|turn> ... <turn|> */
    if (strstr(a, "gemma"))
        return tok_lookup(tok, "<|turn>") >= 0 ? TPL_GEMMA4 : TPL_GEMMA;
    /* kimi keeps its own turn tokens, which deepseek2 alone does not have */
    if (tok_lookup(tok, "<|im_user|>") >= 0) return TPL_KIMI;
    if (strstr(a, "qwen")) {
        /* Qwen2.5's template opens a turn with a default system line when the
         * conversation has none; Qwen3VL's template does not, so only qwen2
         * takes the qwen2.5 form */
        return strcmp(a, "qwen2") == 0 ? TPL_QWEN25 : TPL_CHATML;
    }
    /* lfm3 speaks chatml, and opens every assistant turn with an empty think
     * block, the way its own template does */
    if (strstr(a, "lfm3")) return TPL_LFM3;
    if (strstr(a, "mistral")) return TPL_MISTRAL;
    /* Devstral is llama arch but takes the Mistral prompt, and its vocabulary
     * carries the [INST] token; Llama 3 has no such token and keeps its own */
    if (strstr(a, "llama") && tok_has_piece(tok)) return TPL_MISTRAL;
    if (strstr(a, "deepseek")) return TPL_DEEPSEEK;
    if (strstr(a, "llama")) return TPL_DEEPSEEK;
    return TPL_CHATML;
}

static tpl pick_tpl(const mh_session *s) { return tpl_pick(s->m.g.arch, s->tok); }

/* the template this model would be given, for --inspect: the metadata decides
 * it, and this is how a reader checks that the choice is right */
const char *session_tpl_name(const char *arch, const mh_tokenizer *tok)
{
    return tpl_names[tpl_pick(arch, tok)];
}

/* The one place where a conversation becomes text. Every family is written
 * here, so the window, the agent and --chat all speak the format the file was
 * trained on. The family is a parameter, not a lookup, so a check can render any
 * family without a model: that is what keeps the chat path from going back to a
 * raw prompt without a test noticing. */
static void render_tpl(tpl which, const char *system, const mh_msg *msgs, int n,
                       char *out, size_t cap)
{
    size_t o = 0;
    out[0] = 0;
#define APP(...) do {                                                     \
        int w = snprintf(out + o, o < cap ? cap - o : 0, __VA_ARGS__);     \
        if (w > 0) o += (size_t)w;                                        \
        if (o >= cap) o = cap ? cap - 1 : 0;                               \
    } while (0)

    switch (which) {
    case TPL_GEMMA4:
        /* <bos> is added with the prompt, so it is not part of this text */
        if (system && *system) APP("<|turn>system\n%s<turn|>\n", system);
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(role, "assistant") == 0)
                APP("<|turn>model\n%s<turn|>\n", msgs[i].content ? msgs[i].content : "");
            else
                APP("<|turn>user\n%s<turn|>\n", msgs[i].content ? msgs[i].content : "");
        }
        APP("<|turn>model\n");
        break;
    case TPL_GEMMA:
        if (system && *system) APP("<start_of_turn>user\n%s\n<end_of_turn>\n", system);
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(role, "assistant") == 0)
                APP("<start_of_turn>model\n%s<end_of_turn>\n", msgs[i].content ? msgs[i].content : "");
            else
                APP("<start_of_turn>user\n%s<end_of_turn>\n", msgs[i].content ? msgs[i].content : "");
        }
        APP("<start_of_turn>model\n");
        break;
    case TPL_MISTRAL: {
        if (system && *system) APP("[INST] %s [/INST]\n", system);
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(role, "assistant") == 0) APP(" %s</s>\n", msgs[i].content ? msgs[i].content : "");
            else if (i == n - 1) APP("[INST] %s [/INST]", msgs[i].content ? msgs[i].content : "");
            else APP("[INST] %s [/INST]", msgs[i].content ? msgs[i].content : "");
        }
        break;
    }
    case TPL_KIMI: {
        /* the template always opens with a system turn, even an empty one */
        if (system && *system)
            APP("<|im_system|>system<|im_middle|>%s<|im_end|>", system);
        else
            APP("<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>");
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(role, "assistant") == 0)
                APP("<|im_assistant|>assistant<|im_middle|>%s<|im_end|>",
                    msgs[i].content ? msgs[i].content : "");
            else
                APP("<|im_user|>user<|im_middle|>%s<|im_end|>",
                    msgs[i].content ? msgs[i].content : "");
        }
        /* The model writes its reasoning inside ◁think▷ ... ◁/think▷, and the
         * model card says an engine must not open that block: the model writes
         * the marker itself. A prefill here used to hide a prompt that was one
         * token off (a bos the model never saw in training), so the turn ends
         * at the assistant prefix and the model starts the block on its own. */
        APP("<|im_assistant|>assistant<|im_middle|>");
        break;
    }
    case TPL_DEEPSEEK: {
        /* The file's own template (tokenizer_config.json). It has no system
         * marker: the system text is written as it stands, and a turn with no
         * system message opens with the default line instead. Every answer
         * ends with <|EOT|>, which is the token the model was trained to stop
         * on. The earlier form here wrote "### System:" and no <|EOT|>, so the
         * model saw a prompt it never met in training. */
        if (system && *system)
            APP("%s", system);
        else
            APP("You are an AI programming assistant, utilizing the Deepseek Coder model, "
                "developed by Deepseek Company, and you only answer questions related to "
                "computer science. For politically sensitive questions, security and privacy "
                "issues, and other non-computer science questions, you will refuse to answer\n");
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            if (strcmp(role, "assistant") == 0)
                APP("### Response:\n%s\n<|EOT|>\n", msgs[i].content ? msgs[i].content : "");
            else APP("### Instruction:\n%s\n", msgs[i].content ? msgs[i].content : "");
        }
        APP("### Response:\n");
        break;
    }
    case TPL_LFM3:
        if (system && *system) APP("<|im_start|>system\n%s<|im_end|>\n", system);
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            APP("<|im_start|>%s\n%s<|im_end|>\n", role, msgs[i].content ? msgs[i].content : "");
        }
        /* its own template closes the thought block before the answer */
        /* no newline after the block: llama.cpp drops a trailing one, and the
         * prompt has to have the same ids on both engines to compare them */
        APP("<|im_start|>assistant\n<" "think></" "think>");
        break;
    case TPL_QWEN25:
        /* the file's own template: no system message in the log means the
         * default Qwen2.5 system turn comes first */
        if (system && *system) APP("<|im_start|>system\n%s<|im_end|>\n", system);
        else APP("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n");
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            APP("<|im_start|>%s\n%s<|im_end|>\n", role, msgs[i].content ? msgs[i].content : "");
        }
        APP("<|im_start|>assistant\n");
        break;
    case TPL_CHATML:
    default:
        if (system && *system) APP("<|im_start|>system\n%s<|im_end|>\n", system);
        for (int i = 0; i < n; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            APP("<|im_start|>%s\n%s<|im_end|>\n", role, msgs[i].content ? msgs[i].content : "");
        }
        APP("<|im_start|>assistant\n");
        break;
    }
#undef APP
}

/* Render one named family, for the check in --toolcheck. Returns 0, or -1 when
 * the name is not one of the families this engine writes. */
int session_render_family(const char *family, const char *system, const mh_msg *msgs, int n,
                          char *out, size_t cap)
{
    const size_t nfam = sizeof tpl_names / sizeof tpl_names[0];
    for (size_t i = 0; i < nfam; i++) {
        if (family && strcmp(family, tpl_names[i]) == 0) {
            render_tpl((tpl)i, system, msgs, n, out, cap);
            return 0;
        }
    }
    if (out && cap) out[0] = 0;
    return -1;
}

void session_render(mh_session *s, const char *system, const mh_msg *msgs, int n,
                    char *out, size_t cap)
{
    if (s && s->m.g.chat_template && *s->m.g.chat_template && n >= 0) {
        mh_chat_msg *cm = n > 0 ? malloc(sizeof *cm * (size_t)n) : NULL;
        if (n == 0 || cm) {
            for (int i = 0; i < n; i++) {
                cm[i].role = msgs[i].role ? msgs[i].role : "user";
                cm[i].content = msgs[i].content ? msgs[i].content : "";
            }
            const int bosid = tok_bos(s->tok), eosid = tok_eos(s->tok);
            const char *bos = bosid >= 0 ? tok_piece(s->tok, bosid) : "";
            const char *eos = eosid >= 0 ? tok_piece(s->tok, eosid) : "";
            const size_t tcap = cap ? cap * 4 + 4096 : 4096;
            char *tmp = malloc(tcap);
            char terr[256] = { 0 };
            if (tmp && chat_template_render(s->m.g.chat_template, system, cm, n, 1,
                                            bos ? bos : "", eos ? eos : "",
                                            tmp, tcap, terr, sizeof terr) == 0) {
                const char *p = tmp;
                size_t bl = bos ? strlen(bos) : 0;
                /* the tokenizer adds bos when the file asks; drop a leading
                 * bos the template wrote so it is not added twice */
                if (bl && strncmp(p, bos, bl) == 0 &&
                    (s->no_bos || s->m.g.add_bos)) p += bl;
                snprintf(out, cap, "%s", p);
                free(tmp);
                free(cm);
                return;
            }
            free(tmp);
            free(cm);
        }
    }
    render_tpl(pick_tpl(s), system, msgs, n, out, cap);
}

/* --- one turn -------------------------------------------------------------- */

static int append_ids(mh_session *s, const int *ids, int n)
{
    if (s->n_ids + n > s->cap_ids) return -1;
    memcpy(s->ids + s->n_ids, ids, sizeof(int) * (size_t)n);
    s->n_ids += n;
    return 0;
}

static int is_stop(const mh_session *s, int id)
{
    for (int i = 0; i < s->n_stop; i++) if (s->stop_ids[i] == id) return 1;
    return 0;
}

/* The ids of one prompt, reusing the ids of the last one.
 *
 * tok_encode cuts the text at every control token and encodes each run in
 * between on its own, so the ids of "A" followed by "B" are the ids of A then
 * the ids of B, as long as the cut sits on a control token. The marks of the
 * last prompt say where those cuts are and how many ids come before each, so a
 * turn keeps the ids of the shared part and tokenizes only the text after the
 * last shared mark. A chat grows by adding messages, so that rest is the new
 * message, not the whole log.
 *
 * When the text changed anywhere before that mark (the log was trimmed, a new
 * system prompt was typed), the mark is not there and the full encode runs. The
 * ids are the same either way: MH_SESSION_VERIFY=1 encodes both and says so. */
static int encode_prompt(mh_session *s, const char *text, int add_bos, int **out)
{
    const size_t len = strlen(text);
    const size_t cap = len + 16;
    int *ids = malloc(sizeof(int) * cap);
    mh_tok_mark *marks = malloc(sizeof(mh_tok_mark) * MH_CONV_MARKS);
    if (!ids || !marks) { free(ids); free(marks); return -1; }
    int np = 0, nmarks = 0, reused = 0;
    size_t cut = 0;
    int keep = 0, kmarks = 0;

    if (s->conv_ok && s->conv && !getenv("MH_SESSION_NO_CACHE")) {
        size_t common = 0;
        const size_t lim = len < s->conv_len ? len : s->conv_len;
        while (common < lim && text[common] == s->conv[common]) common++;
        int mi = -1;
        for (int i = 0; i < s->conv_n_marks; i++) {
            if (s->conv_marks[i].off > common) break;
            mi = i;
        }
        if (mi >= 0 && s->conv_marks[mi].n_ids <= s->conv_n &&
            s->conv_marks[mi].n_ids < (int)cap) {
            cut = s->conv_marks[mi].off;
            keep = s->conv_marks[mi].n_ids;
            kmarks = mi;
            reused = 1;
        }
    }
    if (reused) {
        memcpy(ids, s->conv_ids, sizeof(int) * (size_t)keep);
        memcpy(marks, s->conv_marks, sizeof(mh_tok_mark) * (size_t)kmarks);
        np = keep;
        nmarks = kmarks;
        int got_marks = 0;
        int got = tok_encode_marked(s->tok, text + cut, ids + np, (int)(cap - (size_t)np),
                                    marks + nmarks, MH_CONV_MARKS - nmarks, &got_marks);
        for (int i = 0; i < got_marks; i++) {
            marks[nmarks + i].off += cut;
            marks[nmarks + i].n_ids += np;
        }
        nmarks += got_marks;
        np += got;
        if (getenv("MH_SESSION_DEBUG"))
            printf("[session] prompt %d tokens: %d kept, %d new after byte %zu\n",
                   np, keep, got, cut);
    } else {
        np = tok_encode_marked(s->tok, text, ids, (int)cap, marks, MH_CONV_MARKS, &nmarks);
        if (getenv("MH_SESSION_DEBUG"))
            printf("[session] prompt %d tokens: full encode (%d control marks, "
                   "cache %s)\n", np, nmarks, s->conv_ok ? "on" : "off");
    }
    /* --no-bos keeps the prompt exactly as the text tokenizes. A reused prompt
     * already carries the bos token and the shifted marks of the last turn. */
    if (add_bos && !reused && np > 0 && (size_t)np < cap) {
        memmove(ids + 1, ids, sizeof(int) * (size_t)np);
        ids[0] = tok_bos(s->tok);
        np++;
        for (int i = 0; i < nmarks; i++) marks[i].n_ids++;
    }

    if (getenv("MH_SESSION_VERIFY")) {
        int *full = malloc(sizeof(int) * cap);
        int nf = full ? tok_encode(s->tok, text, full, (int)cap) : -1;
        if (nf > 0 && add_bos && (size_t)nf < cap) {
            memmove(full + 1, full, sizeof(int) * (size_t)nf);
            full[0] = tok_bos(s->tok);
            nf++;
        }
        int same = nf >= 0 && nf == np && memcmp(full, ids, sizeof(int) * (size_t)np) == 0;
        printf("[session] verify: %s, %d tokens, %s\n", same ? "match" : "MISMATCH", np,
               reused ? "incremental" : "full encode");
        fflush(stdout);
        free(full);
    }

    /* keep this prompt for the next turn */
    free(s->conv);
    free(s->conv_ids);
    free(s->conv_marks);
    s->conv = malloc(len + 1);
    s->conv_ids = malloc(sizeof(int) * (size_t)(np > 0 ? np : 1));
    s->conv_marks = malloc(sizeof(mh_tok_mark) * MH_CONV_MARKS);
    if (s->conv && s->conv_ids && s->conv_marks) {
        memcpy(s->conv, text, len + 1);
        s->conv_len = len;
        memcpy(s->conv_ids, ids, sizeof(int) * (size_t)np);
        s->conv_n = np;
        memcpy(s->conv_marks, marks, sizeof(mh_tok_mark) * (size_t)nmarks);
        s->conv_n_marks = nmarks;
        s->conv_ok = nmarks > 0;
    } else {
        conv_clear(s);
    }
    free(marks);
    *out = ids;
    return np;
}

int session_ask_media(mh_session *s, const char *prompt, const mh_media_list *media,
                      int max_tokens, float temp, float top_p, int greedy,
                      const mh_gen_cb *cb, mh_stats *st, char *reply,
                      size_t replycap, char *err, size_t errcap)
{
    if (st) memset(st, 0, sizeof *st);
    if (reply && replycap) reply[0] = 0;
    if (!s) return -1;
    if (pthread_mutex_trylock(&s->gen_mu) != 0) {
        snprintf(err, errcap, "the engine is busy with another turn");
        return -1;
    }
    s->busy = 1;
    s->cancel = 0;
    vision_clear_cancel();
    free(s->last_reason);
    s->last_reason = NULL;
    s->last_reason_len = 0;
    s->last_reason_cap = 0;
    int rc = -1;
    double tokenize_s = 0.0, sample_s = 0.0;

    /* the prompt is as long as the conversation, so its buffer follows the
     * text instead of stopping at one fixed number of tokens */
    mh_vl_prompt vq;
    memset(&vq, 0, sizeof vq);
    int *prompt_ids = NULL;
    mh_media_list local_media;
    if (!media) {
        memset(&local_media, 0, sizeof local_media);
        if (s->image[0]) {
            local_media.refs[local_media.n].kind = MH_MEDIA_IMAGE;
            snprintf(local_media.refs[local_media.n].path,
                     sizeof local_media.refs[local_media.n].path, "%s", s->image);
            local_media.n++;
        }
        if (s->audio[0]) {
            local_media.refs[local_media.n].kind = MH_MEDIA_AUDIO;
            snprintf(local_media.refs[local_media.n].path,
                     sizeof local_media.refs[local_media.n].path, "%s", s->audio);
            local_media.n++;
        }
        if (s->video[0]) {
            local_media.refs[local_media.n].kind = MH_MEDIA_VIDEO;
            snprintf(local_media.refs[local_media.n].path,
                     sizeof local_media.refs[local_media.n].path, "%s", s->video);
            local_media.n++;
        }
        media = &local_media;
    }
    const int have_media = media->n > 0;
    const int with_mm = s->has_mm && have_media;
    /* --no-bos keeps the prompt exactly as the text tokenizes, so a comparison
     * with another engine starts from the same ids */
    const int add_bos = s->no_bos ? 0 : s->m.g.add_bos;
    int np = 0;
    if (have_media && !s->has_mm) {
        snprintf(err, errcap, "media is set, but no projector is attached; give "
                              "a projector file (/mmproj <file>)");
        goto out;
    }
    const double tok_t0 = mh_diag_on ? now_s() : 0.0;
    if (with_mm) {
        const double ti = now_s();
        if (mh_vl_prompt_build_assets(&s->mm, s->tok, prompt, media, s->max_pixels,
                                      s->video_frames > 0 ? s->video_frames
                                                          : MH_VIDEO_DEFAULT_FRAMES,
                                      add_bos, &vq, err, errcap) != 0) {
            if (err && !err[0]) snprintf(err, errcap, "cannot prepare the media");
            goto out;
        }
        prompt_ids = vq.ids;
        np = vq.n;
        MH_LOG("media: %d assets, %d rows, %.1f s", media->n, vq.n_tokens, now_s() - ti);
    } else {
        /* the ids of the part the last prompt already covered are kept */
        np = encode_prompt(s, prompt, add_bos, &prompt_ids);
        if (np < 0) {
            snprintf(err, errcap, "out of memory for the prompt");
            goto out;
        }
    }
    if (mh_diag_on) tokenize_s = now_s() - tok_t0;
    if (np <= 0) {
        snprintf(err, errcap, "the prompt tokenizes to nothing");
        goto out;
    }
    if (np + 2 >= s->c.n_ctx) {
        snprintf(err, errcap, "the prompt alone does not fit the %d token context", s->c.n_ctx);
        rc = -2;
        goto out;
    }
    /* a turn that would run past the end just stops there: the GUI asks for a
     * default length, not for a promise */
    if (np + max_tokens + 2 > s->c.n_ctx) max_tokens = s->c.n_ctx - np - 2;

    /* keep the longest prefix the kv cache already holds. A turn with an image
     * starts from zero: the image puts new rows in the cache, and they would
     * not match rows left there by an earlier image. */
    int from = 0;
    if (!with_mm) {
        int keep = 0;
        while (keep < np && keep < s->n_ids && s->ids[keep] == prompt_ids[keep]) keep++;
        if (getenv("MH_SESSION_DEBUG")) {
            printf("[session] prompt %d tokens, first %d, kept %d of %d in the kv cache\n",
                   np, np > 0 ? prompt_ids[0] : -1, keep, s->n_ids);
            fflush(stdout);
        }
        /* The logits of the last prompt token come out of the forward pass, and
         * the kv cache does not keep them. So at least one token is always
         * prefilled: when the whole prompt is already cached, it is the last
         * one. */
        from = keep >= np ? np - 1 : keep;
        if (from < 0) from = 0;
        if (from < s->n_ids) s->n_ids = from;
    } else {
        s->n_ids = 0;
    }
    s->pos = from;
    s->rpos = from;

    if (cb && cb->on_status) cb->on_status(cb->ud, from > 0 ? "prefill (prefix kept)" : "prefill");
    double t0 = now_s();
    uint64_t db0 = 0, dr0 = 0, rb0 = 0, rn0 = 0;
    ws_stats_io(&s->ws, &db0, &dr0, &rb0, &rn0);
    const uint64_t res0 = s->ws.bytes_resident, cache0 = s->ws.bytes_cache;
    const double read0 = s->ws.read_seconds;
    double k0 = s->ws.compute_seconds, w0 = s->ws.wait_seconds;

    /* A streamed file pays one pass over the weights for every slice, so the
     * whole prompt goes in one slice when it fits (fwd_prompt_slice). */
    int slice = fwd_prompt_slice(&s->c, np - from);
    if (slice != s->c.bat && fwd_set_batch(&s->c, slice) != 0) {
        rc = -2;
        snprintf(err, errcap, "cannot set the prompt slice to %d", slice);
        goto out;
    }

    float *logits = NULL;
    for (int d = from; d < np; d += s->c.bat) {
        int k = np - d;
        if (k > s->c.bat) k = s->c.bat;
        mh_fwd_vl v;
        const mh_fwd_vl *vp = NULL;
        const float *dptr[MH_MMPROJ_MAX_DEEP];
        if (with_mm) {
            memset(&v, 0, sizeof v);
            v.is_img = vq.is_img + d;
            v.embd = vq.embd + (size_t)d * (size_t)s->c.n_embd;
            v.pos3 = vq.pos3 + 3 * d;
            v.n_deep = vq.n_deep;
            for (int q = 0; q < vq.n_deep; q++)
                dptr[q] = vq.deep[q] + (size_t)d * (size_t)s->c.n_embd;
            v.deep = dptr;
            vp = &v;
        }
        if (fwd_forward_vl(&s->c, prompt_ids + d, k, s->pos, vp, &logits) != 0) {
            snprintf(err, errcap, "forward failed at position %d", s->pos);
            goto out;
        }
        if (append_ids(s, prompt_ids + d, k) != 0) {
            snprintf(err, errcap, "token history overflow");
            goto out;
        }
        s->pos += k;
    }
    double t_prefill = now_s() - t0;
    s->rpos = with_mm ? vq.next_pos : s->pos;

    mh_sampler smp;
    sampler_init(&smp, s->seed);
    smp.temp = greedy ? 0.0f : temp;
    smp.top_p = top_p;
    smp.top_k = s->top_k;
    /* a greedy turn takes the top token, so it carries no repeat penalty: the
     * penalty would decide a close step that llama.cpp leaves to the logits */
    smp.repeat_penalty = greedy ? 1.0f : s->repeat_penalty;
    smp.min_p = greedy ? 0.0f : s->min_p;
    smp.presence_penalty = greedy ? 0.0f : s->presence_penalty;
    smp.frequency_penalty = greedy ? 0.0f : s->frequency_penalty;
    smp.typical_p = greedy ? 0.0f : s->typical_p;
    if (s->gram) mh_grammar_reset(s->gram);

    if (cb && cb->on_status) cb->on_status(cb->ud, "decode");
    double t1 = now_s();
    int recent[64];
    int n_recent = 0;
    size_t ro = 0;
    int n_out = 0, cut = 0;
    char *outbuf = NULL;
    size_t outlen = 0, outcap = 0, emitted = 0;
    int stopped_by_str = 0;
    mh_reason rsn;
    mh_reason_from_prompt(&rsn, prompt);
    reason_out rout = { s, cb, reply, replycap, &ro, &cut };
    for (int i = 0; i < max_tokens && s->pos < s->c.n_ctx; i++) {
        if (s->cancel) { rc = -3; break; }
        const double smp_t0 = mh_diag_on ? now_s() : 0.0;
        if (s->n_bias) sampler_apply_logit_bias(logits, s->m.n_vocab,
                                               s->bias_ids, s->bias_values, s->n_bias);
        if (s->gram && mh_grammar_filter(s->gram, logits, s->m.n_vocab,
                                         tok_eos(s->tok), 1) <= 0) {
            snprintf(err, errcap, "the grammar allows no next token");
            free(outbuf);
            goto out;
        }
        int id = sampler_pick(&smp, logits, s->m.n_vocab, recent, n_recent);
        if (mh_diag_on) sample_s += now_s() - smp_t0;
        if (is_stop(s, id)) break;
        if (s->gram && mh_grammar_advance_token(s->gram, id) != 0) break;
        const int ctl = s->m.g.tok_types && s->m.g.tok_types[id] == 3;
        if (!ctl) {
            char buf[512];
            size_t nb = tok_text(s->tok, id, buf, sizeof buf);
            if (nb > 0) {
                if (outlen + nb + 1 > outcap) {
                    size_t ncap = outcap ? outcap : 4096;
                    while (ncap < outlen + nb + 1) ncap *= 2;
                    char *np = realloc(outbuf, ncap);
                    if (!np) { free(outbuf); goto out; }
                    outbuf = np;
                    outcap = ncap;
                }
                memcpy(outbuf + outlen, buf, nb);
                outlen += nb;
                outbuf[outlen] = 0;
                size_t stop_off = 0;
                int hit = s->n_stops && sampler_find_stop(outbuf, outlen,
                        (const char *const *)s->stops, s->n_stops, &stop_off) >= 0;
                size_t safe = hit ? stop_off
                                  : outlen - stop_hold(outbuf, outlen, s->stops, s->n_stops);
                if (safe > emitted) {
                    const size_t en = safe - emitted;
                    mh_reason_feed(&rsn, outbuf + emitted, en, reason_emit, &rout);
                    emitted = safe;
                }
                if (hit) { stopped_by_str = 1; break; }
            }
        }
        n_out++;
        /* the penalty window is the last 64 tokens: the oldest leaves when the
         * window is full, so a long reply is still penalised near its end */
        if (n_recent < 64) recent[n_recent++] = id;
        else {
            memmove(recent, recent + 1, sizeof(int) * 63);
            recent[63] = id;
        }
        if (s->pos + 1 >= s->c.n_ctx) break;
        int p3[3] = { s->rpos, s->rpos, s->rpos };
        mh_fwd_vl dv;
        memset(&dv, 0, sizeof dv);
        dv.pos3 = p3;
        if (fwd_forward_vl(&s->c, &id, 1, s->pos, &dv, &logits) != 0) break;
        s->rpos++;
        if (s->pos < s->cap_ids) s->ids[s->n_ids++] = id;
        s->pos++;
    }
    if (!stopped_by_str && rc != -3 && outbuf && outlen > emitted) {
        const size_t en = outlen - emitted;
        mh_reason_feed(&rsn, outbuf + emitted, en, reason_emit, &rout);
        emitted = outlen;
    }
    if (rc != -3) mh_reason_finish(&rsn, reason_emit, &rout);
    free(outbuf);
    double t_decode = now_s() - t1;
    if (rc == -1) rc = 0;

    if (st) {
        uint64_t db = 0, dr = 0, rb = 0, rn = 0;
        ws_stats_io(&s->ws, &db, &dr, &rb, &rn);
        st->n_prompt = np;
        st->n_tokens = n_out;
        st->prefill_s = t_prefill;
        st->decode_s = t_decode;
        st->tok_s = t_decode > 0.0 ? (double)n_out / t_decode : 0.0;
        st->kernel_s = s->ws.compute_seconds - k0;
        st->wait_s = s->ws.wait_seconds - w0;
        st->disk_gib = (double)(db - db0) / 1073741824.0;
        const uint64_t resd = s->ws.bytes_resident - res0;
        const uint64_t cached = s->ws.bytes_cache - cache0;
        const uint64_t diskd = db - db0;
        const uint64_t served = resd + cached + diskd;
        if (served) {
            st->resident_share = (double)resd / (double)served;
            st->cache_share = (double)cached / (double)served;
            st->disk_share = (double)diskd / (double)served;
        }
        const double drdt = s->ws.read_seconds - read0;
        if (drdt > 1e-9) st->disk_rate_gbs = (double)diskd / drdt / 1e9;
        st->tokenize_s = tokenize_s;
        st->sample_s = sample_s;
        st->rss_mib = (double)mh_rss_bytes() / 1048576.0;
        st->cancelled = rc == -3;
    }
    if (cb && cb->on_status) cb->on_status(cb->ud, "idle");

out:
    mh_vl_prompt_free(&vq);
    if (!with_mm) free(prompt_ids);
    s->busy = 0;
    pthread_mutex_unlock(&s->gen_mu);
    return rc;
}
