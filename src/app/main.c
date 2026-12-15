/* main.c - command line front end. The GUI stage reuses the same engine calls. */
#include <math.h>
#include <unistd.h>

#include "app/agent.h"
#include "app/agentcheck.h"
#include "app/guicheck.h"
#include "app/gui.h"
#include "app/memory.h"
#include "app/quantize.h"
#include "app/server.h"
#include "app/selftest.h"
#include "app/toolcheck.h"
#include "app/visioncheck.h"
#include "core/core.h"
#include "core/memplan.h"
#include "core/cpu.h"
#include "infer/forward.h"
#include "image/image.h"
#include "math/math.h"
#include "model/gguf.h"
#include "model/grammar.h"
#include "model/sampler.h"
#include "model/tokenizer.h"
#include "model/weightstore.h"
#include "vision/mmproj.h"
#include "vision/vlprompt.h"
#include "vision/vlvideo.h"

typedef struct {
    const char *model;
    const char *prompt;
    const char *mmproj;       /* the vision half of a VL model */
    const char *image;        /* image for this turn, where the prompt says <image> */
    const char *audio;        /* audio (WAV) for this turn, where it says <audio> */
    const char *video;        /* video (frame folder or .y4m), where it says <video> */
    const char *speech;       /* --speech: write LFM3 speech WAV here */
    const char *voice;        /* --voice: female or male */
    const char *lang;         /* --lang: TTS language code */
    int speech_frames;        /* --speech-frames: max codec frames */
    int max_pixels;           /* size budget for the vision tower */
    int video_frames;         /* max video frames (0 = default) */
    const char *isa;
    int n_predict;
    int n_ctx;
    size_t chunk;
    size_t cache;
    int direct;
    int no_overlap;
    int no_batch;
    int batch;
    int threads;
    int greedy;
    int chat;
    int no_bos;               /* the prompt starts without the bos token */
    int quiet;
    float temp, top_p, rep_pen;
    int top_k;
    uint32_t seed;
    float min_p, presence_penalty, frequency_penalty, typical_p;
    const char *stop[MH_SESSION_MAX_STOPS];
    int n_stops;
    char *grammar_text, *schema_text;
    int bias_ids[MH_SESSION_MAX_BIAS];
    float bias_values[MH_SESSION_MAX_BIAS];
    int n_bias;
    const char *quantize_type, *out_path;
    int serve, serve_port;
    float rope_scale;         /* --rope-scale: override the file's linear scale */
    const char *logits_dump;  /* --logits-dump: first token's logits, for a check */
    const char *logits_step;  /* --logits-dump-step: logits after one decode step */
    const char *agent_task;   /* --agent: run the tool loop without the window */
    int agent_ro;             /* --agent-ro: no writes, no commands */
    int agent_no_cmd;         /* --agent-no-cmd: writes yes, commands no */
    int agent_no_compact;     /* --no-compact: drop the oldest steps instead */
    int approve;              /* --approve: a yes from stdin before each write and command */
    int ref_layers;           /* --refcheck: layers the double reference loads */
    mh_memory memory;         /* --vault: Obsidian folders the agent may use */
} opts_t;

static void usage(void)
{
    printf(
        "proteus - native engine, streaming weights, no inference engine\n\n"
        "  --selftest          run the math checks for every usable backend\n"
        "  --selftest-model    build a tiny model, then check forward vs double reference\n"
        "  --toolcheck         check the tool call parser and the path rules (no model)\n"
        "  --agentcheck        check the tools, k/v growth and compression (no model file)\n"
        "  --guicheck          check the window settings file (no display)\n"
        "  --visioncheck <mmproj>  run a tower on --image, --audio or --video, print numbers\n"
        "  --bench             per backend dot/matvec and per format matvec GB/s\n"
        "  --refcheck <n>      compare the first n layers of -m against the double\n"
        "                      reference, one prompt position at a time\n"
        "  --gui               open the desktop window (X11; -m picks the model)\n"
        "  --inspect <file>    what the file holds, and whether this build runs it\n"
        "  --isa <name>        force a backend: scalar sse2 sse41 avx avx2 avx512\n"
        "  --isa list          list backends\n"
        "  --write-test-model <path>  write the tiny test model (no model file needed)\n"
        "  --tokens <text>     print the token ids and the decoded text (tokenizer check)\n"
        "  -m <file.gguf>      model file\n"
        "  -p <text>           prompt for one shot generation\n"
        "  --mmproj <file>     projector (the vision and/or audio half of a VL model)\n"
        "  --image <file>      send this image; the prompt uses it at <image>\n"
        "                      (png, jpeg, bmp, ppm, pgm: %s)\n"
        "  --audio <file>      send this audio; the prompt uses it at <audio> (wav)\n"
        "  --video <path>      send this video; the prompt uses it at <video>\n"
        "                      (folder of frames or 8-bit 420 .y4m; one image is one frame)\n"
        "  --max-pixels <n>    size budget for the vision tower, per frame (default 589824)\n"
        "  --video-frames <n>  keep at most n evenly spaced video frames (64 default)\n"
        "  --speech <out.wav>  speak -p text with LFM3-Omni (lfm3a_gen; needs --mmproj)\n"
        "  --voice <v>         TTS voice: female (default) or male\n"
        "  --lang <code>       TTS language code (default en = American English)\n"
        "  --speech-frames <n> stop after n speech frames (default 512)\n"
        "  -n <tokens>         tokens to generate (default 64)\n"
        "  --chat              chat from stdin, one line a turn, in the model's own template\n"
        "  --no-bos            do not add the bos token to the prompt, even when the\n"
        "                      file asks for it (a raw comparison with llama.cpp)\n"
        "  --rope-scale <f>    override the file's linear rope scale (1.0 turns it\n"
        "                      off), for a logit comparison with llama.cpp\n"
        "  --logits-dump <f>   write the last prompt position's logits, f32 per token\n"
        "  --agent <task>      run the tool loop on this task, print each step (no window)\n"
        "  --agent-ro          with --agent: reads only, no writes or commands\n"
        "  --agent-no-cmd      with --agent: writes yes, commands no\n"
        "  --approve           with --agent: ask on stdin before every write_file and\n"
        "                      run_command, and show what the call would do first\n"
        "  --vault <name>=<dir>  a memory vault (a folder of .md notes) the agent may\n"
        "                      read and write; give it up to 4 times\n"
        "  --no-compact        with --agent: drop old steps instead of summarizing them\n"
        "  --ctx <n>           context length (default: the model's own limit)\n"
        "  --chunk <mib>       weight chunk size in MiB (default 16)\n"
        "  --batch <n>         prompt tokens per weight read (default: the model's\n"
        "                      profile; a routed streamed file takes the whole\n"
        "                      prompt up to 256, because a slice reads it again)\n"
        "  --threads <n>       threads for the matvec (default: cpu count, max 16)\n"
        "  --cache <mib>       keep this much of the weights in a block cache\n"
        "                      (default: a quarter of the memory plan)\n"
        "  --mem <mib>         hard cap for the whole plan: weights, block cache and\n"
        "                      k/v cache together (default: 85%% of free ram, less\n"
        "                      a 2 GiB reserve for the system)\n"
        "  --direct            always use O_DIRECT reads for the weights\n"
        "  --buffered          always read the weights through the page cache\n"
        "                      (default: the page cache when the file fits in free\n"
        "                      memory, else O_DIRECT)\n"
        "  --no-overlap        read each weight block, then compute it (for A/B)\n"
        "  --no-batch          use the 2/4-token kernels for the prompt (for A/B)\n"
        "  --no-batch3         eight-token prompt tile instead of three rows (for A/B)\n"
        "  --no-int8-tile      float prompt tile instead of the int8 one (for A/B)\n"
        "  --no-batch-q6       Q6_K tensors use the 2/4-token kernels (for A/B)\n"
        "  --profile           print the time spent in each matvec group\n"
        "  --diag              show tokenize, sampling, disk wait and weight-source split\n"
        "  --logits-all        output matvec for every prompt row (for A/B)\n"
        "  --logits-dump-step <f>  write the logits after one decode step (a kernel check)\n"
        "  --no-resident       always stream a weight file, never hold it whole\n"
        "  --greedy            temperature 0\n"
        "  --int8-act          run the int8 kernel on a model that holds it back\n"
        "                      (a mixture of experts; the two-level form runs by\n"
        "                      itself on a dense model)\n"
        "  --no-int8           keep the float Q4_K kernel\n"
        "                      about 1e-3 relative error, so not the 2e-5 rule\n"
        "  --no-int8-prep      quantize the int8 activations inside every worker (for A/B)\n"
        "  --int8-check        error of the int8 kernel vs the double reference, and its speed\n"
        "  --temp <f> --top-p <f> --top-k <n> --repeat <f> --seed <n>\n"
        "  --min-p <f> --presence-penalty <f> --frequency-penalty <f> --typical <f>\n"
        "  --stop <text>       stop the reply at this text (repeat up to 8 times)\n"
        "  --grammar <file>    constrain the reply with GBNF grammar text\n"
        "  --json-schema <file> constrain the reply with a JSON schema\n"
        "  --logit-bias <id>=<v>,...  add a bias to chosen token logits\n"
        "  --quantize <type>   rewrite -m to --out in f32/f16/bf16/q4_0/q8_0/"
        "q4_k/q5_k/q3_k/q2_k\n"
        "  --out <file>        output file for --quantize\n"
        "  --serve <port>      run the local HTTP API on 127.0.0.1:<port>\n",
        mh_image_formats());
}

static const char *piece_text(mh_tokenizer *tok, int id)
{
    static char buf[512];
    tok_text(tok, id, buf, sizeof buf);
    return buf;
}

static char *read_text_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || n > (16 << 20)) { fclose(f); return NULL; }
    rewind(f);
    char *s = malloc((size_t)n + 1);
    if (!s) { fclose(f); return NULL; }
    size_t got = fread(s, 1, (size_t)n, f);
    fclose(f);
    s[got] = 0;
    return s;
}

static int cli_tok_text(void *ud, int id, char *buf, size_t cap)
{
    return (int)tok_text((const mh_tokenizer *)ud, id, buf, cap);
}

static size_t cli_stop_hold(const char *text, size_t len, const char *const *stops, int n)
{
    size_t hold = 0;
    for (int i = 0; i < n; i++) {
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

/* every file is read the same way: say what it holds, then say whether the
 * block it needs exists here. This is the answer to "can I run this file". */
static int run_inspect(const char *path)
{
    char err[512] = { 0 };
    mh_gguf g;
    printf("file:   %s\n", path);
    if (gguf_load(&g, path, err, sizeof err) != 0) {
        printf("  cannot read it: %s\n", err);
        return 1;
    }
    printf("  arch:   %s\n", g.arch);
    /* a vision projector is a file of its own: say what the tower would do */
    if (g.has_vision || g.has_audio) {
        printf("  type:   projector (vision %s, audio %s)\n",
               g.has_vision ? (g.mmproj_type[0] ? g.mmproj_type : "no type") : "none",
               g.has_audio ? (g.audio_type[0] ? g.audio_type : "no type") : "none");
        /* gemma4v pools 3x3 and does not name a merge in the file */
        const unsigned mg = g.vision_merge ? g.vision_merge
                          : g.vision_scale ? g.vision_scale
                          : (strcmp(g.mmproj_type, "gemma4v") == 0 ? 3u : 0u);
        if (g.has_vision)
            printf("  vision: %u layers, width %u, ff %u, %u heads, patch %u, merge %u, out %u\n",
                   g.n_layer, g.n_embd, g.n_ff, g.n_head, g.vision_patch, mg, g.vision_proj_dim);
        if (g.has_audio)
            printf("  audio:  %u layers, width %u, ff %u, %u heads/%u kv, %u mel bins, out %u\n",
                   g.audio_layer, g.audio_embd, g.audio_ff, g.audio_head, g.audio_head_kv,
                   g.audio_n_mel, g.audio_proj_dim);
        gguf_free(&g);
        mh_mmproj p;
        char e2[512] = { 0 };
        if (mmproj_open(&p, path, e2, sizeof e2) != 0) {
            printf("  can run: no: %s\n", e2);
            return 1;
        }
        printf("  can run: yes, as the media half of a model (rows %d wide, %d deepstack, "
               "vision %s, audio %s)\n",
               p.out_dim, p.n_deep, p.type_name ? p.type_name : "none",
               p.atype_name ? p.atype_name : "none");
        mmproj_close(&p);
        return 0;
    }
    printf("  shape:  %u layers, embd %u, heads %u, kv heads %u, ff %u, ctx %u\n",
           g.n_layer, g.n_embd, g.n_head, g.n_head_kv, g.n_ff, g.n_ctx);
    printf("  rope:   theta %.0f, scale %.2f, eps %.1e\n",
           (double)g.rope_theta, (double)g.rope_scale, (double)g.eps);
    if (g.tok_types) {
        int n_ctl = 0, n_user = 0;
        for (int i = 0; i < g.n_tokens; i++) {
            if (g.tok_types[i] == 3) n_ctl++;
            else if (g.tok_types[i] == 4) n_user++;
        }
        printf("  tokens: %d, of which %d control and %d user defined\n",
               g.n_tokens, n_ctl, n_user);
    } else {
        printf("  tokens: %d, no type table\n", g.n_tokens);
    }
    printf("  tokenizer: %s, bos %d, a bos %s added to the prompt\n",
           g.tok_model[0] ? g.tok_model : "?", g.bos, g.add_bos ? "is" : "is not");
    printf("  tensors: %d", g.n_tensors);
    {
        int seen[32] = { 0 };
        for (int i = 0; i < g.n_tensors; i++)
            if (g.tensors[i].type < 32) seen[g.tensors[i].type]++;
        for (int t = 0; t < 32; t++) {
            if (!seen[t]) continue;
            const mh_type_info *ti = mh_type(t);
            printf(", %s %d", ti ? ti->name : "?", seen[t]);
        }
        printf("\n");
    }
    printf("  features: qk norm %s, attention bias %s, tied output %s, qkv fused %s\n",
           gguf_find(&g, "blk.0.attn_q_norm.weight") ? "yes" : "no",
           gguf_find(&g, "blk.0.attn_q.bias") ? "yes" : "no",
           gguf_find(&g, "output.weight") ? "no" : "yes",
           gguf_find(&g, "blk.0.attn_qkv.weight") ? "yes" : "no");
    if (gguf_find(&g, "per_layer_token_embd.weight")) printf("  per layer token embeddings: yes\n");
    if (gguf_find(&g, "blk.1.ffn_gate_exps.weight")) printf("  mixture of experts: yes\n");
    if (gguf_find(&g, "blk.0.attn_kv_a_mqa.weight")) printf("  multi head latent attention: yes\n");
    {
        mh_tokenizer *tk = tok_init(&g);
        printf("  chat:   template %s (from the arch and the vocabulary)\n",
               session_tpl_name(g.arch, tk));
        if (tk) printf("  tokpre: %s\n", tok_pre_name(tk));
        if (tk) tok_free(tk);
        printf("  chat template in file: %s\n",
               g.chat_template && *g.chat_template ? "yes" : "no");
    }
    gguf_free(&g);

    mh_model m;
    if (mh_model_load(&m, path, err, sizeof err) != 0) {
        printf("  can run: no: %s\n", err);
        return 1;
    }
    if (m.is_ple) {
        printf("  layers: ");
        for (int l = 0; l < (int)m.g.n_layer && l < 10; l++)
            printf("%d:%s%d/t%.0f ", l, m.g.swa && m.g.swa[l] ? "w" : "g",
                   m.hd_layer[l], (double)m.theta_layer[l]);
        printf("\n");
    }
    printf("  can run: yes (head dim %d, vocab %d, %s)\n", m.head_dim, m.n_vocab,
           m.has_bias ? "attention bias" : "no attention bias");
    printf("  k/v cache: %.1f KiB per token, %d tokens per GiB of cache\n",
           (double)mh_kv_bytes_per_token(&m) / 1024.0,
           mh_kv_fit_tokens(&m, (size_t)1 << 30));
    /* the plan counts these bytes, and they are half when the store is on */
    if (mh_kv16_wanted(&m, (int)m.g.n_ctx)) {
        const size_t per = mh_kv_bytes_per_token_ctx(&m, 0, (int)m.g.n_ctx);
        printf("  k/v cache, 16-bit rows: %.1f KiB per token, %d tokens per GiB of cache\n",
               (double)per / 1024.0, (int)(((size_t)1 << 30) / per));
    }
    if (m.is_mla)
        printf("  k/v cache, q8 latent: %.1f KiB per token, %d tokens per GiB\n",
               (double)mh_kv_bytes_per_token_mode(&m, 1) / 1024.0,
               (int)(((size_t)1 << 30) / mh_kv_bytes_per_token_mode(&m, 1)));
    mh_profile_detail(&m, g_be ? g_be : mh_backend_best(), stdout);
    mh_model_free(&m);
    return 0;
}

static int run_infer(const opts_t *o)
{
    char err[512] = { 0 };
    mh_model m;
    if (mh_model_load(&m, o->model, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        return 1;
    }
    /* a diagnostic override for the linear rope scale a file carries */
    if (o->rope_scale > 0.0f) m.g.rope_scale = o->rope_scale;
    mh_tokenizer *tok = tok_init(&m.g);
    if (!tok) { MH_ERR("tokenizer init failed"); mh_model_free(&m); return 1; }

    size_t cache = o->cache == (size_t)-1 ? ws_default_cache() : o->cache;
    int disk_mb = 0;
    size_t chunk = o->chunk ? o->chunk : ws_pick_chunk(o->model, &m.g, &disk_mb);
    /* a log line, not part of the answer: stdout carries the generated text, so
     * a diagnostic there ends up inside the output that a comparison reads */
    if (!o->chunk && !o->quiet && disk_mb > 0 && disk_mb < 300)
        fprintf(stderr, "[ws] this disk reads at %d MiB/s, so the chunk is %zu MiB\n",
                disk_mb, chunk >> 20);
    mh_ws ws;
    if (ws_open_model(&ws, o->model, chunk, o->direct, cache, m.g.n_expert > 0) != 0) {
        MH_ERR("cannot open %s", o->model);
        tok_free(tok);
        mh_model_free(&m);
        return 1;
    }
    /* the per-op kernel timer costs a clock read per matvec; MH_OP=1 turns it
     * on, and the run line then adds one line with the six groups */
    if (getenv("MH_OP") && *getenv("MH_OP")) mh_op_on = 1;
    mh_set_i8_tilet(mh_profile_tile_tokens(&m));
    mh_set_i8_lv2(mh_profile_i8_level2(&m));
    ws_set_pool_min(mh_profile_pool_min(&m));
    ws_set_batch_min(mh_profile_batch_min(&m));
    ws_set_batch_max(mh_profile_batch_max(&m));
    if (!o->quiet) {
        char prof[256];
        mh_profile_describe(&m, prof, sizeof prof);
        fprintf(stderr, "[proteus] %s\n", prof);
    }

    if (o->no_overlap) ws_set_overlap(&ws, 0);
    if (o->no_batch) ws_set_batch(&ws, 0);
    ws_set_threads(&ws, o->threads > 0 ? o->threads : mh_profile_threads(&m));

    int n_ctx = o->n_ctx > 0 ? o->n_ctx : (int)m.g.n_ctx;
    if (n_ctx <= 0) n_ctx = 2048;
    if (m.g.n_ctx > 0 && n_ctx > (int)m.g.n_ctx) n_ctx = (int)m.g.n_ctx;
    /* the same rule as the session: the model's own widths decide how many
     * tokens the plan can hold, and whether the latent rows are compressed */
    const int kvq8 = mh_kv_q8_wanted(&m);
    mh_kv_set_q8(kvq8);
    if (kvq8 && !o->quiet)
        fprintf(stderr, "[proteus] k/v: q8 latent cache, %.1f KiB per token; the float "
                "rows would need %.0f MiB at the model's %d tokens\n",
                (double)mh_kv_bytes_per_token_mode(&m, 1) / 1024.0,
                (double)(mh_kv_bytes_per_token(&m) *
                         (size_t)(m.g.n_ctx > 0 ? m.g.n_ctx : 1)) / 1048576.0,
                (int)m.g.n_ctx);
    size_t kv_need = 0;
    const size_t plan_total = mh_mem_plan_total();
    if (o->n_ctx > 0) {
        kv_need = mh_kv_bytes_per_token_ctx(&m, kvq8, n_ctx) * (size_t)n_ctx;
        if (plan_total && kv_need > plan_total) kv_need = plan_total;
    } else {
        /* Default context: reserve up to a quarter of the plan for k/v. The
         * model's own limit can exceed the machine many times over; reserving
         * all of it would leave nothing for selective residency. */
        const size_t per = mh_kv_bytes_per_token_ctx(&m, kvq8, n_ctx);
        kv_need = per * (size_t)n_ctx;
        if (plan_total && kv_need > plan_total) kv_need = plan_total;
        const size_t cap = plan_total / 4;
        if (kv_need > cap) kv_need = cap;
    }
    /* Plan the k/v reservation and selective residency together, before the
     * first pass: hot weights cannot take the room the requested context needs. */
    mh_mem_plan_set_kv_need(kv_need);
    ws_plan_model(&ws, &m.g);
    mh_mem_plan_report();   /* one line: the total and the shares */
    if (o->n_ctx <= 0) {
        const size_t allowed = mh_mem_plan_kv_allowed();
        const int asked_ctx = n_ctx;
        size_t per = 0;
        n_ctx = mh_kv_ctx_fit(&m, kvq8, allowed, n_ctx, &per);
        if (n_ctx != asked_ctx && !o->quiet) {
            fprintf(stderr, "[proteus] ctx %d tokens: one token needs %.1f KiB of "
                    "cache, the plan allows %.0f MiB\n", n_ctx, (double)per / 1024.0,
                    (double)allowed / 1048576.0);
            /* the plan counted two bytes per value here, so the rows are halves */
            if (mh_kv_bytes_per_token_ctx(&m, kvq8, n_ctx) < mh_kv_bytes_per_token_mode(&m, kvq8))
                fprintf(stderr, "[proteus] k/v: rows as 16-bit halves, two bytes per value\n");
        }
    }

    mh_ctx c;
    if (fwd_init(&c, &m, &ws, g_be, n_ctx) != 0) {
        MH_ERR("cannot initialise the context");
        ws_close(&ws);
        tok_free(tok);
        mh_model_free(&m);
        return 1;
    }

    if (o->batch > 0 && fwd_set_batch(&c, o->batch) != 0) {
        MH_ERR("cannot set batch size %d", o->batch);
        fwd_free(&c);
        ws_close(&ws);
        tok_free(tok);
        mh_model_free(&m);
        return 1;
    }

    mh_sampler s;
    sampler_init(&s, o->seed);
    if (o->temp >= 0.0f) s.temp = o->temp;
    if (o->top_p >= 0.0f) s.top_p = o->top_p;
    if (o->top_k >= 0) s.top_k = o->top_k;
    if (o->rep_pen > 0.0f) s.repeat_penalty = o->rep_pen;
    s.min_p = o->min_p;
    s.presence_penalty = o->presence_penalty;
    s.frequency_penalty = o->frequency_penalty;
    s.typical_p = o->typical_p;
    if (o->greedy) {
        s.temp = 0.0f;
        s.min_p = 0.0f;
        s.presence_penalty = 0.0f;
        s.frequency_penalty = 0.0f;
        s.typical_p = 0.0f;
        /* greedy takes the top token of the model's own distribution. A repeat
         * penalty lowers tokens it has just used, so it turns the same step into
         * a different answer (llamacmp: a 0.81 against 0.17 choice flipped).
         * --repeat still sets it when the caller wants that. */
        if (o->rep_pen <= 0.0f) s.repeat_penalty = 1.0f;
    }
    mh_grammar *gram = NULL;
    {
        char gerr[256] = { 0 };
        if (o->grammar_text) gram = mh_grammar_parse_gbnf(o->grammar_text, NULL, gerr, sizeof gerr);
        else if (o->schema_text) gram = mh_grammar_from_json_schema(o->schema_text, gerr, sizeof gerr);
        if ((o->grammar_text || o->schema_text) &&
            (!gram || mh_grammar_attach_tokens(gram, m.n_vocab, cli_tok_text, tok,
                                               gerr, sizeof gerr) != 0)) {
            MH_ERR("%s", gerr[0] ? gerr : "cannot build the grammar");
            if (gram) mh_grammar_free(gram);
            fwd_free(&c);
            ws_close(&ws);
            tok_free(tok);
            mh_model_free(&m);
            return 1;
        }
    }

    /* does the int8 kernel will run for this model, from the same rules the
     * matvec selection uses */
    const int lv_be = mh_backend_i8_level(g_be);
    const int i8_on = g_int8_act > 0 ? lv_be > 0
                    : g_int8_act == 0 ? (lv_be >= 2 && !g_i8_moe) : 0;
    if (!o->quiet) {
        /* how much of the file the page cache held when it was opened: a warm
         * file reads at memory speed, a cold one at disk speed */
        char cache_state[16];
        if (ws.file_bytes)
            snprintf(cache_state, sizeof cache_state, "%.0f%%",
                     100.0 * (double)ws.cached_bytes / (double)ws.file_bytes);
        else
            snprintf(cache_state, sizeof cache_state, "?");
        fprintf(stderr, "[proteus] %s, backend %s%s, ctx %d, chunk %.1f MiB%s, %s %.0f MiB, "
                        "file in page cache %s, threads %d, batch %d, rope scale %.2f, "
                        "rss %.1f MiB\n",
                m.g.arch, g_be->name, i8_on ? " + int8 act" : "", c.n_ctx,
                (double)ws.chunk / 1048576.0,
                ws.direct ? ", O_DIRECT" : ", buffered",
                ws.resident_bytes ? "resident" : "cache",
                ws.resident_bytes ? (double)ws.resident_bytes / 1048576.0
                                  : (double)ws.cache_bytes / 1048576.0,
                cache_state, ws_threads(&ws), c.bat,
                (double)c.rope_scale, (double)mh_rss_bytes() / 1048576.0);
        if (g_int8_act == 0 && lv_be > 0)
            MH_LOG("int8 activations: %s",
                   i8_on ? "on for the Q4_K kernel, two levels, and the Q4_0 "
                           "prompt tile"
                         : "off, this model is a mixture of experts: it misses the "
                           "2e-2 logit gate (--int8-act forces it)");
    }

    int *history = mh_alloc(sizeof(int) * (size_t)(c.n_ctx + 8));
    int n_hist = 0;
    int pos = 0;
    float *logits_tmp = NULL;
    int generated_total = 0;
    double tokenize_s = 0.0, sample_s = 0.0;
    double t_start = mh_now();

    char line[8192];
    for (;;) {
        const char *text = NULL;
        if (o->chat) {
            if (!o->quiet) { printf("\n> "); fflush(stdout); }
            if (!fgets(line, sizeof line, stdin)) break;
            size_t l = strlen(line);
            while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (l == 0 || strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
            text = line;
        } else {
            text = o->prompt ? o->prompt : "hello";
        }

        int prompt_ids[4096];
        const double tok_t0 = mh_diag_on ? mh_now() : 0.0;
        int np = tok_encode(tok, text, prompt_ids, 4096);
        if (mh_diag_on) tokenize_s += mh_now() - tok_t0;
        if (m.g.add_bos && !o->no_bos && np < 4096) {
            /* prepend bos when the file asks for it, unless --no-bos says the
             * other engine will not */
            memmove(prompt_ids + 1, prompt_ids, sizeof(int) * (size_t)np);
            prompt_ids[0] = tok_bos(tok);
            np++;
        }
        if (np <= 0) { MH_ERR("nothing to encode"); break; }

        if (pos + np + o->n_predict + 2 >= c.n_ctx) {
            /* keep the newest half and rebuild the kv cache from those tokens,
             * so positions and cached keys stay in step */
            int keep = c.n_ctx / 2;
            if (n_hist > keep) {
                memmove(history, history + (n_hist - keep), sizeof(int) * (size_t)keep);
                n_hist = keep;
            }
            pos = 0;
            for (int d = 0; d < n_hist; d += c.bat) {
                int k = n_hist - d;
                if (k > c.bat) k = c.bat;
                if (fwd_forward_batch(&c, history + d, k, pos, &logits_tmp) != 0) {
                    MH_ERR("kv rebuild failed at position %d", pos);
                    goto done;
                }
                pos += k;
            }
            MH_LOG("context full, kept the last %d tokens and rebuilt the kv cache", n_hist);
        }

        /* A streamed file pays one pass over the weights per slice, so the
         * whole prompt goes in one slice when it fits (fwd_prompt_slice). */
        int slice = fwd_prompt_slice(&c, np);
        if (slice != c.bat && fwd_set_batch(&c, slice) != 0) {
            MH_ERR("cannot set the prompt slice to %d", slice);
            goto done;
        }
        float *logits = NULL;
        for (int d = 0; d < np; d += c.bat) {
            int k = np - d;
            if (k > c.bat) k = c.bat;
            if (fwd_forward_batch(&c, prompt_ids + d, k, pos, &logits) != 0) {
                MH_ERR("forward failed at position %d", pos);
                goto done;
            }
            for (int i = 0; i < k; i++)
                history[n_hist < c.n_ctx ? n_hist++ : n_hist - 1] = prompt_ids[d + i];
            pos += k;
        }

        /* the first token's logits, for a check against another cache mode */
        if (o->logits_dump && logits) {
            FILE *lf = fopen(o->logits_dump, "wb");
            if (lf) {
                fwrite(logits, sizeof(float), (size_t)m.n_vocab, lf);
                fclose(lf);
            }
        }

        /* echo the prompt back in chat mode */
        if (o->chat && !o->quiet) printf("%s", text);

        int recent[64];
        int n_recent = 0;
        char *outbuf = NULL;
        size_t outlen = 0, outcap = 0, emitted = 0;
        int stopped_by_str = 0;
        if (gram) mh_grammar_reset(gram);
        for (int i = 0; i < o->n_predict && pos < c.n_ctx; i++) {
            const double smp_t0 = mh_diag_on ? mh_now() : 0.0;
            if (o->n_bias) sampler_apply_logit_bias(logits, m.n_vocab,
                                                   o->bias_ids, o->bias_values, o->n_bias);
            if (gram && mh_grammar_filter(gram, logits, m.n_vocab, tok_eos(tok), 1) <= 0) {
                MH_ERR("the grammar allows no next token");
                break;
            }
            int id = sampler_pick(&s, logits, m.n_vocab, recent, n_recent);
            if (mh_diag_on) sample_s += mh_now() - smp_t0;
            if (id == tok_eos(tok)) break;
            if (gram && mh_grammar_advance_token(gram, id) != 0) break;
            /* a control token marks a turn boundary, so it is not reply text.
             * The model still receives it; only the display skips it. */
            const int ctl = m.g.tok_types && m.g.tok_types[id] == 3;
            if (!ctl) {
                const char *t = piece_text(tok, id);
                if (!o->n_stops) {
                    fputs(t, stdout);
                    fflush(stdout);
                } else if (*t) {
                    size_t tn = strlen(t);
                    if (outlen + tn + 1 > outcap) {
                        size_t ncap = outcap ? outcap : 4096;
                        while (ncap < outlen + tn + 1) ncap *= 2;
                        char *np = realloc(outbuf, ncap);
                        if (!np) break;
                        outbuf = np; outcap = ncap;
                    }
                    memcpy(outbuf + outlen, t, tn);
                    outlen += tn;
                    outbuf[outlen] = 0;
                    size_t stop_off = 0;
                    int hit = sampler_find_stop(outbuf, outlen,
                            (const char *const *)o->stop, o->n_stops, &stop_off) >= 0;
                    size_t safe = hit ? stop_off
                                      : outlen - cli_stop_hold(outbuf, outlen, o->stop, o->n_stops);
                    if (safe > emitted) {
                        fwrite(outbuf + emitted, 1, safe - emitted, stdout);
                        fflush(stdout);
                        emitted = safe;
                    }
                    if (hit) { stopped_by_str = 1; break; }
                }
            }
            generated_total++;
            if (n_recent < 64) recent[n_recent++] = id;
            if (pos + 1 >= c.n_ctx) break;
            if (fwd_forward(&c, id, pos, &logits) != 0) break;
            pos++;
            /* the logits of a decode step, for a check of the one-token kernel:
             * the prompt path uses a tile, so a dump before generation cannot
             * show what the decode kernel did */
            if (o->logits_step && generated_total == 1 && logits) {
                FILE *lf = fopen(o->logits_step, "wb");
                if (lf) {
                    fwrite(logits, sizeof(float), (size_t)m.n_vocab, lf);
                    fclose(lf);
                }
            }
        }
        if (!stopped_by_str && outbuf && outlen > emitted) {
            fwrite(outbuf + emitted, 1, outlen - emitted, stdout);
            fflush(stdout);
        }
        free(outbuf);
        printf("\n");
        fflush(stdout);
        if (!o->chat) break;
    }

done:;
    double dt = mh_now() - t_start;
    uint64_t disk_b = 0, disk_r = 0, ram_b = 0, ram_n = 0;
    ws_stats_io(&ws, &disk_b, &disk_r, &ram_b, &ram_n);
    mh_stream_stats ss;
    ws_stream_stats(&ws, &ss);
    const uint64_t served = ss.resident_bytes + ss.cache_bytes + ss.disk_bytes;
    const double rp = served ? 100.0 * (double)ss.resident_bytes / (double)served : 0.0;
    const double cp = served ? 100.0 * (double)ss.cache_bytes / (double)served : 0.0;
    const double dp = served ? 100.0 * (double)ss.disk_bytes / (double)served : 0.0;
    const double disk_gbs = ss.read_s > 1e-9 ? (double)ss.disk_bytes / ss.read_s / 1e9 : 0.0;
    fprintf(stderr,
            "[proteus] %d tokens in %.2fs = %.2f tok/s | weights: disk %.2f GiB in %llu reads, "
            "RAM %.2f GiB in %llu blocks "
            "| disk io %.2fs @ %.2f GB/s, kernel %.2fs (%.0f%%), disk wait %.2fs (%.0f%%), "
            "other %.2fs, reads %s "
            "| resident %.0f%% (%.2f GiB), cache %.0f%% (%.2f GiB), disk %.0f%% "
            "| cache %.0f MiB (%zu slots, %zu writes) hit %llu miss %llu "
            "| rss %.1f MiB | ctx %d/%d\n",
            generated_total, dt, dt > 0 ? generated_total / dt : 0.0,
            (double)disk_b / 1073741824.0, (unsigned long long)disk_r,
            (double)ram_b / 1073741824.0, (unsigned long long)ram_n,
            ws.read_seconds, disk_gbs,
            ws.compute_seconds, dt > 0 ? 100.0 * ws.compute_seconds / dt : 0.0,
            ws.wait_seconds, dt > 0 ? 100.0 * ws.wait_seconds / dt : 0.0,
            dt - ws.compute_seconds - ws.wait_seconds > 0.0 ?
                dt - ws.compute_seconds - ws.wait_seconds : 0.0,
            ws.io_sync_now ? "inline" : "overlapped",
            rp, (double)ss.resident_bytes / 1073741824.0,
            cp, (double)ss.cache_bytes / 1073741824.0, dp,
            (double)ws.cache_bytes / 1048576.0, ws.cache_slots, ws.cache_fill,
            (unsigned long long)ws.cache_hits, (unsigned long long)ws.cache_misses,
            (double)mh_rss_bytes() / 1048576.0, pos, c.n_ctx);
    if (mh_diag_on) {
        double other = dt - ws.compute_seconds - ws.wait_seconds - tokenize_s - sample_s;
        if (other < 0.0) other = 0.0;
        fprintf(stderr,
                "[proteus] diag: tokenize %.3fs, sampling %.3fs, compute %.3fs, "
                "disk wait %.3fs, other %.3fs; disk %.2f GB/s; "
                "weights resident %.0f%% (%.2f GiB), cache %.0f%% (%.2f GiB), "
                "disk %.0f%% (%.2f GiB); adaptive %d resident of %.0f MiB held "
                "(budget %.0f MiB, %d tracked), %llu promoted, %llu demoted\n",
                tokenize_s, sample_s, ws.compute_seconds, ws.wait_seconds, other,
                disk_gbs, rp, (double)ss.resident_bytes / 1073741824.0,
                cp, (double)ss.cache_bytes / 1073741824.0,
                dp, (double)ss.disk_bytes / 1073741824.0,
                ss.adaptive_segments, (double)ss.held_hot / 1048576.0,
                (double)ss.hot_budget / 1048576.0, ss.adapt_entries,
                (unsigned long long)ss.adapt_promoted,
                (unsigned long long)ss.adapt_demoted);
    }

    if (mh_op_on) {
        static const char *nm[MH_OP_N] = { "qkv", "attn out", "ffn gate+up",
                                           "ffn down", "logits", "other" };
        double tot = 0.0;
        for (int i = 0; i < MH_OP_N; i++) tot += mh_op_sec[i];
        fprintf(stderr, "[proteus] op time:");
        for (int i = 0; i < MH_OP_N; i++)
            if (mh_op_calls[i])
                fprintf(stderr, " %s %.2fs %.0f%% x%ld", nm[i], mh_op_sec[i],
                        tot > 0.0 ? 100.0 * mh_op_sec[i] / tot : 0.0, mh_op_calls[i]);
        double a_sc = 0.0, a_sm = 0.0, a_vl = 0.0;
        mh_attn_parts(&a_sc, &a_sm, &a_vl);
        fprintf(stderr, " | attn %.2fs (scores %.2f, softmax %.2f, value %.2f) | layers %.2fs"
                        " | sum %.2fs of kernel %.2fs\n", mh_attn_sec, a_sc, a_sm, a_vl,
                mh_layer_sec, tot, ws.compute_seconds);
    }

    free(history);
    if (gram) mh_grammar_free(gram);
    fwd_free(&c);
    ws_close(&ws);
    tok_free(tok);
    mh_model_free(&m);
    return 0;
}


/* --- one turn with an image, through the session (same template as the GUI) -- */

static void cli_text(void *ud, const char *t);
static void cli_reason(void *ud, const char *t);

/* Every option that changes what one turn computes, in one place: the chat, the
 * image path and the agent used to open a session with the defaults only, so
 * --rope-scale, --no-bos, --top-k, --seed and --repeat did nothing there. */
static void session_opts_from(const opts_t *o, mh_session_opts *so)
{
    memset(so, 0, sizeof *so);
    so->n_ctx = o->n_ctx;
    so->threads = o->threads;
    so->chunk = o->chunk;
    so->cache = o->cache;
    so->direct = o->direct;
    so->rope_scale = o->rope_scale;
    so->no_bos = o->no_bos;
    so->top_k = o->top_k;
    so->repeat_penalty = o->rep_pen;
    so->seed = o->seed;
    so->min_p = o->min_p;
    so->presence_penalty = o->presence_penalty;
    so->frequency_penalty = o->frequency_penalty;
    so->typical_p = o->typical_p;
    so->n_stops = o->n_stops;
    for (int i = 0; i < o->n_stops; i++) so->stop[i] = o->stop[i];
    so->grammar = o->grammar_text;
    so->json_schema = o->schema_text;
    so->bias_ids = o->bias_ids;
    so->bias_values = o->bias_values;
    so->n_bias = o->n_bias;
}

/* Parse comma-separated paths into a media list. Each entry may end in
 * @start-end (seconds) for audio and video segments. */
static int parse_media_list(int kind, const char *spec, mh_media_list *ml,
                            char *err, size_t errcap)
{
    if (!spec || !*spec) return 0;
    const char *p = spec;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        while (len && (*p == ' ')) { p++; len--; }
        while (len && (p[len - 1] == ' ')) len--;
        if (len == 0) { if (!comma) break; p = comma + 1; continue; }
        if (ml->n >= MH_VL_MAX_MEDIA) {
            snprintf(err, errcap, "at most %d media assets are supported", MH_VL_MAX_MEDIA);
            return -1;
        }
        char item[1024];
        if (len >= sizeof item) len = sizeof item - 1;
        memcpy(item, p, len);
        item[len] = 0;
        mh_media_ref *r = &ml->refs[ml->n];
        memset(r, 0, sizeof *r);
        r->kind = (mh_media_kind)kind;
        char *at = strrchr(item, '@');
        if (at && (kind == MH_MEDIA_AUDIO || kind == MH_MEDIA_VIDEO)) {
            char *e1, *e2;
            double st = strtod(at + 1, &e1);
            if (e1 != at + 1 && *e1 == '-') {
                double en = strtod(e1 + 1, &e2);
                if (e2 != e1 + 1 && *e2 == 0 && en > st) {
                    r->start = st;
                    r->end = en;
                    *at = 0;
                }
            }
        }
        if (!item[0]) { if (!comma) break; p = comma + 1; continue; }
        snprintf(r->path, sizeof r->path, "%s", item);
        ml->n++;
        if (!comma) break;
        p = comma + 1;
    }
    return 0;
}

static int cli_media_list(const opts_t *o, mh_media_list *ml, char *err, size_t errcap)
{
    memset(ml, 0, sizeof *ml);
    if (parse_media_list(MH_MEDIA_IMAGE, o->image, ml, err, errcap) != 0) return -1;
    if (parse_media_list(MH_MEDIA_AUDIO, o->audio, ml, err, errcap) != 0) return -1;
    if (parse_media_list(MH_MEDIA_VIDEO, o->video, ml, err, errcap) != 0) return -1;
    return 0;
}

/* Prefix a marker for each attached asset when the text has no marker of that
 * kind. Multiple assets get numbered markers. */
static char *media_prefix_list(const char *text, const mh_media_list *ml)
{
    static const char *pref[3] = { "<image", "<audio", "<video" };
    static const char *sing[3] = { "<image>", "<audio>", "<video>" };
    static const char *fm[3] = { "<image:%d>", "<audio:%d>", "<video:%d>" };
    int count[3] = { 0, 0, 0 };
    for (int i = 0; i < ml->n; i++) count[(int)ml->refs[i].kind]++;
    size_t extra = 0;
    char head[512];
    head[0] = 0;
    for (int k = 0; k < 3; k++) {
        if (!count[k] || strstr(text, pref[k])) continue;
        for (int j = 1; j <= count[k]; j++) {
            char one[32];
            if (count[k] == 1) snprintf(one, sizeof one, "%s", sing[k]);
            else snprintf(one, sizeof one, fm[k], j);
            if (strlen(head) + strlen(one) + 1 < sizeof head) strcat(head, one);
            extra += strlen(one);
        }
    }
    if (!extra) return NULL;
    char *out = mh_alloc(strlen(text) + extra + 1);
    if (!out) return NULL;
    snprintf(out, strlen(text) + extra + 1, "%s%s", head, text);
    return out;
}

/* --- --chat: one templated turn per line -----------------------------------
 *
 * The plain loop further down sends the typed line as a completion and lets the
 * model continue it. That is not the format a chat model was trained on: a
 * Mistral file answers by repeating the question, because nothing told it that a
 * question and an answer were being asked for. This path renders every turn with
 * the same template the window and the agent use, and the session keeps the
 * longest k/v prefix between turns, so only the new words are prefilled. */
static int run_chat_cli(opts_t *o)
{
    char err[512] = { 0 };
    mh_session_opts so;
    session_opts_from(o, &so);
    mh_session *s = session_open_opts(o->model, &so, err, sizeof err);
    if (!s) {
        MH_ERR("%s", err[0] ? err : "cannot open the session");
        return 1;
    }
    if (o->mmproj && session_set_mmproj(s, o->mmproj, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        session_close(s);
        return 1;
    }
    session_set_max_pixels(s, o->max_pixels);
    if (o->video_frames > 0) session_set_video_frames(s, o->video_frames);
    mh_media_list ml;
    if (cli_media_list(o, &ml, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        session_close(s);
        return 1;
    }

    enum { CHAT_MSGS = 40 };
    mh_msg msgs[CHAT_MSGS];
    char *own[CHAT_MSGS];
    int n = 0, rc = 0;
    memset(msgs, 0, sizeof msgs);
    memset(own, 0, sizeof own);
    const size_t pcap = 1 << 20;
    char *prompt = mh_alloc(pcap);
    char *reply = mh_alloc(pcap);
    char line[8192];

    for (;;) {
        if (!o->quiet) { printf("\n> "); fflush(stdout); }
        if (!fgets(line, sizeof line, stdin)) break;
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
        if (l == 0) continue;
        if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
        /* in a terminal the user's own keys are already on the line; from a pipe
         * they are not, and the transcript needs them. The newline keeps the
         * reply off the end of the question. */
        if (!isatty(STDIN_FILENO)) { printf("%s\n", line); fflush(stdout); }

        /* the log is capped: the oldest question and answer go when it is full */
        if (n >= CHAT_MSGS - 1) {
            free(own[0]);
            free(own[1]);
            memmove(msgs, msgs + 2, sizeof(mh_msg) * (size_t)(n - 2));
            memmove(own, own + 2, sizeof(char *) * (size_t)(n - 2));
            n -= 2;
            memset(own + n, 0, sizeof(char *) * 2);
        }
        /* an image goes where the line says <image>; without a marker it comes
         * first, as it does in the one shot path */
        char *u = media_prefix_list(line, &ml);
        if (!u) u = strdup(line);
        if (!u) { MH_ERR("out of memory"); rc = 1; break; }
        own[n] = u;
        msgs[n].role = "user";
        msgs[n].content = u;
        n++;

        session_render(s, NULL, msgs, n, prompt, pcap);
        mh_gen_cb cb = { cli_text, NULL, NULL, cli_reason };
        mh_stats st;
        const double t0 = mh_now();
        int arc = session_ask_media(s, prompt, ml.n ? &ml : NULL, o->n_predict,
                              o->temp >= 0.0f ? o->temp : 0.7f,
                              o->top_p >= 0.0f ? o->top_p : 0.95f, o->greedy,
                              &cb, &st, reply, pcap, err, sizeof err);
        printf("\n");
        fflush(stdout);
        if (arc == -2) {
            /* the whole log no longer fits the context: the next line starts a
             * new one, and the user is told rather than left with a stale log */
            MH_ERR("%s", err[0] ? err : "the log no longer fits; it was cleared");
            for (int i = 0; i < n; i++) free(own[i]);
            memset(own, 0, sizeof own);
            n = 0;
            continue;
        }
        if (arc != 0) {
            MH_ERR("%s", err[0] ? err : "the turn failed");
            rc = 1;
            break;
        }
        if (!o->quiet)
            fprintf(stderr, "[proteus] %d prompt tokens, %d out in %.1fs (%.2f tok/s), "
                            "prefill %.1fs, rss %.0f MiB\n",
                    st.n_prompt, st.n_tokens, mh_now() - t0, st.tok_s, st.prefill_s,
                    st.rss_mib);
        if (mh_diag_on)
            fprintf(stderr, "[proteus] diag: tokenize %.3fs, sampling %.3fs, "
                            "prefill %.3fs, decode %.3fs, kernel %.3fs, disk wait %.3fs; "
                            "disk %.2f GB/s; weights resident %.0f%%, cache %.0f%%, disk %.0f%%\n",
                    st.tokenize_s, st.sample_s, st.prefill_s, st.decode_s,
                    st.kernel_s, st.wait_s, st.disk_rate_gbs,
                    100.0 * st.resident_share, 100.0 * st.cache_share,
                    100.0 * st.disk_share);
        char *a = strdup(reply);
        if (!a) { MH_ERR("out of memory"); rc = 1; break; }
        own[n] = a;
        msgs[n].role = "assistant";
        msgs[n].content = a;
        n++;
    }
    for (int i = 0; i < n; i++) free(own[i]);
    free(prompt);
    free(reply);
    session_close(s);
    return rc;
}

static int run_image_cli(opts_t *o)
{
    if (!o->mmproj) {
        MH_ERR("--image, --audio and --video need --mmproj <file>: this build runs a separate\n"
               "        projector file, not a tower inside the model file");
        return 2;
    }
    char err[512] = { 0 };
    mh_session_opts so;
    session_opts_from(o, &so);
    mh_session *s = session_open_opts(o->model, &so, err, sizeof err);
    if (!s) {
        MH_ERR("%s", err[0] ? err : "cannot open the session");
        return 1;
    }
    if (session_set_mmproj(s, o->mmproj, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        session_close(s);
        return 1;
    }
    session_set_max_pixels(s, o->max_pixels);
    if (o->video_frames > 0) session_set_video_frames(s, o->video_frames);
    mh_media_list ml;
    if (cli_media_list(o, &ml, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        session_close(s);
        return 1;
    }
    const int n_media = ml.n;
    const char *def = n_media > 1 ? "Describe the media."
                    : o->audio ? "Describe the audio."
                    : o->video ? "Describe the video." : "Describe the image.";
    const char *text = o->prompt ? o->prompt : def;
    /* each asset goes where the prompt says its marker; when it says nothing,
     * the marker comes first */
    char *user = media_prefix_list(text, &ml);
    if (!user) {
        user = mh_alloc(strlen(text) + 1);
        if (user) snprintf(user, strlen(text) + 1, "%s", text);
    }
    if (!user) {
        session_close(s);
        return 1;
    }

    const size_t pcap = 1 << 20;
    char *prompt = mh_alloc(pcap);
    char *reply = mh_alloc(pcap);
    if (!prompt || !reply) {
        free(user); free(prompt); free(reply);
        session_close(s);
        return 1;
    }
    mh_msg m[1] = { { "user", user } };
    session_render(s, NULL, m, 1, prompt, pcap);

    mh_gen_cb cb = { cli_text, NULL, NULL, cli_reason };
    mh_stats st;
    const double t0 = mh_now();
    int rc = session_ask_media(s, prompt, ml.n ? &ml : NULL, o->n_predict,
                         o->temp >= 0.0f ? o->temp : 0.7f,
                         o->top_p >= 0.0f ? o->top_p : 0.95f, o->greedy,
                         &cb, &st, reply, pcap, err, sizeof err);
    if (rc == -2) MH_ERR("%s", err);
    else if (rc != 0) MH_ERR("%s", err[0] ? err : "the turn failed");
    printf("\n");
    fflush(stdout);
    if (rc == 0) {
        fprintf(stderr, "[proteus] %d prompt tokens, %d out in %.1fs (%.2f tok/s), "
                        "prefill %.1fs, rss %.0f MiB\n",
                st.n_prompt, st.n_tokens, mh_now() - t0, st.tok_s, st.prefill_s, st.rss_mib);
        if (mh_diag_on)
            fprintf(stderr, "[proteus] diag: tokenize/media %.3fs, sampling %.3fs, "
                            "prefill %.3fs, decode %.3fs, kernel %.3fs, disk wait %.3fs; "
                            "disk %.2f GB/s; weights resident %.0f%%, cache %.0f%%, disk %.0f%%\n",
                    st.tokenize_s, st.sample_s, st.prefill_s, st.decode_s,
                    st.kernel_s, st.wait_s, st.disk_rate_gbs,
                    100.0 * st.resident_share, 100.0 * st.cache_share,
                    100.0 * st.disk_share);
    }
    free(user);
    free(prompt);
    free(reply);
    session_close(s);
    return rc == 0 ? 0 : 1;
}

static int run_speech_cli(opts_t *o)
{
    if (!o->mmproj) {
        MH_ERR("--speech needs --mmproj <file> (the LFM3-Omni projector with lfm3a_gen)");
        return 2;
    }
    if (!o->prompt || !*o->prompt) {
        MH_ERR("--speech needs -p <text> to speak");
        return 2;
    }
    char err[512] = { 0 };
    mh_session_opts so;
    session_opts_from(o, &so);
    mh_session *s = session_open_opts(o->model, &so, err, sizeof err);
    if (!s) {
        MH_ERR("%s", err[0] ? err : "cannot open the session");
        return 1;
    }
    if (session_set_mmproj(s, o->mmproj, err, sizeof err) != 0) {
        MH_ERR("%s", err);
        session_close(s);
        return 1;
    }
    float temp = o->greedy ? 0.0f : o->temp;
    int rc = session_speak(s, o->prompt, o->voice, o->lang, o->speech,
                           o->speech_frames > 0 ? o->speech_frames : 512,
                           temp, o->seed, err, sizeof err);
    if (rc == -3) MH_ERR("cancelled");
    else if (rc != 0) MH_ERR("%s", err[0] ? err : "speech synthesis failed");
    session_close(s);
    return rc == 0 ? 0 : 1;
}

/* --- headless tool loop, for a real session without the window ------------- */

static void cli_text(void *ud, const char *t)
{
    (void)ud;
    fputs(t, stdout);
    /* a terminal needs every token at once; a pipe or a redirect does not, and
     * the flush there is one write per token during a measured run */
    if (isatty(STDOUT_FILENO)) fflush(stdout);
}

/* Think blocks stay visible on stderr so stdout holds the answer alone. */
static void cli_reason(void *ud, const char *t)
{
    (void)ud;
    fputs(t, stderr);
    if (isatty(STDERR_FILENO)) fflush(stderr);
}

static void cli_step(void *ud, int n, int max)
{
    (void)ud;
    printf("\n[step %d/%d]\n", n, max);
    fflush(stdout);
}

static void cli_tool(void *ud, const char *name, const char *args)
{
    (void)ud;
    printf("[tool] %s %s\n", name, args);
    fflush(stdout);
}

static void cli_result(void *ud, const char *name, int ok, const char *out)
{
    (void)ud;
    printf("[result %s: %s]\n%s\n", name, ok ? "ok" : "refused", out);
    fflush(stdout);
}

static void cli_done(void *ud, const char *text, int steps, const mh_stats *st)
{
    (void)ud;
    (void)st;
    printf("\n[answer after %d step%s]\n%s\n", steps, steps == 1 ? "" : "s", text);
    fflush(stdout);
}

/* --approve: the tool call says what it will do, and a yes on stdin lets it run */
static int cli_approve(void *ud, const char *what)
{
    (void)ud;
    fprintf(stderr, "\n[tool wants to] %s\n[tool asks]   allow it? [y/N] ", what);
    fflush(stderr);
    char line[64];
    if (!fgets(line, sizeof line, stdin)) return 0;
    int yes = line[0] == 'y' || line[0] == 'Y';
    fprintf(stderr, "%s\n", yes ? "[tool asks]   yes" : "[tool asks]   no");
    return yes;
}

static int run_agent_cli(opts_t *o, const char *task)
{
    char err[512] = { 0 };
    if (!o->model) { MH_ERR("--agent needs -m <file.gguf>"); return 2; }
    mh_session_opts so;
    session_opts_from(o, &so);
    mh_session *s = session_open_opts(o->model, &so, err, sizeof err);
    if (!s) { MH_ERR("%s", err[0] ? err : "cannot open the session"); return 1; }
    char wd[4096];
    if (!getcwd(wd, sizeof wd)) snprintf(wd, sizeof wd, "(unknown)");
    /* fwd_init halves the context until the k/v caches fit 256 MiB, so the
     * number can come back lower than the one asked for */
    int ctx = session_ctx(s);
    printf("[session] %s, %s, %d threads, ctx %d", session_model(s), session_backend(s),
           session_threads(s), ctx);
    if (o->n_ctx > 0 && o->n_ctx > ctx) printf(" (asked for %d)", o->n_ctx);
    printf("\n");
    if (o->memory.n) {
        printf("[memory]");
        for (int i = 0; i < o->memory.n; i++)
            printf(" %s=%s", o->memory.name[i], o->memory.path[i]);
        printf("\n");
    }
    printf("[tools] %s, work dir %s\n",
           o->agent_ro ? "read only"
                       : o->agent_no_cmd ? "read+write, no commands" : "read+write+commands",
           wd);

    agent_opts ao;
    memset(&ao, 0, sizeof ao);
    ao.max_steps = 4;
    ao.allow_write = !o->agent_ro;
    ao.allow_command = !o->agent_ro && !o->agent_no_cmd;
    ao.max_tokens = o->n_predict > 0 ? o->n_predict : 512;
    ao.temp = o->temp >= 0.0f ? o->temp : 0.2f;
    ao.top_p = o->top_p >= 0.0f ? o->top_p : 0.9f;
    ao.greedy = o->greedy;
    ao.n_ctx = session_ctx(s);
    ao.compress = !o->agent_no_compact;
    ao.approve = o->approve;
    ao.mem = &o->memory;

    agent_cb cb = { cli_text, cli_step, cli_tool, cli_result, cli_done, NULL, cli_approve, NULL };
    size_t cap = (size_t)ao.max_tokens * 8 + 4096;
    char *final = malloc(cap);
    int rc = final ? agent_run(s, task, &ao, &cb, final, cap, err, sizeof err) : -1;
    if (rc != 0) MH_ERR("%s", err[0] ? err : "the agent failed");
    free(final);
    session_close(s);
    return rc == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    mh_dispatch_init();

    opts_t o;
    memset(&o, 0, sizeof o);
    memory_init(&o.memory);
    o.n_predict = 64;
    o.n_ctx = 0;
    o.chunk = 0;            /* not given: the model decides (see ws_default_chunk) */
    o.direct = -1;          /* not given: O_DIRECT when the model does not fit */
    o.cache = (size_t)-1;   /* not given: pick from free memory later */
    o.temp = -1.0f;
    o.top_p = -1.0f;
    o.top_k = -1;
    o.rep_pen = -1.0f;
    o.seed = 1234;
    o.min_p = 0.0f;
    o.presence_penalty = 0.0f;
    o.frequency_penalty = 0.0f;
    o.typical_p = 0.0f;
    o.serve_port = 8080;
    o.max_pixels = 589824;   /* 768 x 768: enough for the tower, a few seconds */

    int mode = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--selftest") == 0) mode = 1;
        else if (strcmp(a, "--selftest-model") == 0) mode = 2;
        else if (strcmp(a, "--bench") == 0) mode = 3;
        else if (strcmp(a, "--gui") == 0) mode = 9;
        else if (strcmp(a, "--toolcheck") == 0) mode = 10;
        else if (strcmp(a, "--agentcheck") == 0) mode = 12;
        else if (strcmp(a, "--guicheck") == 0) mode = 15;
        else if (strcmp(a, "--visioncheck") == 0 && i + 1 < argc) { mode = 13; o.model = argv[++i]; }
        else if (strcmp(a, "--inspect") == 0 && i + 1 < argc) { mode = 6; o.model = argv[++i]; }
        else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) { usage(); return 0; }
        else if (strcmp(a, "--chat") == 0) o.chat = 1;
        else if (strcmp(a, "--agent") == 0 && i + 1 < argc) { mode = 11; o.agent_task = argv[++i]; }
        else if (strcmp(a, "--agent-ro") == 0) o.agent_ro = 1;
        else if (strcmp(a, "--agent-no-cmd") == 0) o.agent_no_cmd = 1;
        else if (strcmp(a, "--approve") == 0) o.approve = 1;
        else if (strcmp(a, "--vault") == 0 && i + 1 < argc) {
            /* name=folder: the name is what a tool call says in "vault" */
            const char *spec = argv[++i];
            const char *eq = strchr(spec, '=');
            char nm[64];
            if (!eq || (size_t)(eq - spec) >= sizeof nm) {
                MH_ERR("--vault wants <name>=<folder>");
                return 2;
            }
            memcpy(nm, spec, (size_t)(eq - spec));
            nm[eq - spec] = 0;
            int vrc = memory_add(&o.memory, nm, eq + 1);
            if (vrc == MEMORY_DUP) {
                MH_ERR("a vault named %s is already in the list (folder %s); "
                       "give this one another name", nm, memory_root(&o.memory, nm));
                return 2;
            }
            if (vrc != MEMORY_OK) {
                MH_ERR("cannot use %s as a memory vault: the name must be 1..31 of "
                       "a-z 0-9 _ - and the folder must exist", spec);
                return 2;
            }
        }
        else if (strcmp(a, "--no-compact") == 0) o.agent_no_compact = 1;
        else if (strcmp(a, "--direct") == 0) o.direct = 1;
        else if (strcmp(a, "--buffered") == 0) o.direct = 0;
        else if (strcmp(a, "--no-overlap") == 0) o.no_overlap = 1;
        else if (strcmp(a, "--no-batch") == 0) o.no_batch = 1;
        else if (strcmp(a, "--no-batch3") == 0) g_no_batch3 = 1;
        else if (strcmp(a, "--int8-tile") == 0) g_int8_tile = 1;
        else if (strcmp(a, "--no-int8-tile") == 0) g_int8_tile = 0;
        else if (strcmp(a, "--no-batch-q6") == 0) g_no_batch_q6 = 1;
        else if (strcmp(a, "--profile") == 0) mh_op_on = 1;
        else if (strcmp(a, "--diag") == 0) mh_diag_on = 1;
        else if (strcmp(a, "--logits-all") == 0) mh_logits_all = 1;
        else if (strcmp(a, "--rope-scale") == 0 && i + 1 < argc) o.rope_scale = (float)atof(argv[++i]);
        else if (strcmp(a, "--logits-dump") == 0 && i + 1 < argc) o.logits_dump = argv[++i];
        else if (strcmp(a, "--logits-dump-step") == 0 && i + 1 < argc) o.logits_step = argv[++i];
        else if (strcmp(a, "--no-resident") == 0) mh_ws_no_resident = 1;
        else if (strcmp(a, "--greedy") == 0) o.greedy = 1;
        else if (strcmp(a, "--quiet") == 0) o.quiet = 1;
        else if (strcmp(a, "--int8-act") == 0) g_int8_act = 1;
        else if (strcmp(a, "--no-int8") == 0) g_int8_act = -1;
        else if (strcmp(a, "--int8-check") == 0) mode = 7;
        else if (strcmp(a, "--refcheck") == 0 && i + 1 < argc) { mode = 14; o.ref_layers = atoi(argv[++i]); }
        else if (strcmp(a, "--no-int8-prep") == 0) g_int8_prep = 0;
        else if (strcmp(a, "--write-test-model") == 0 && i + 1 < argc) { mode = 4; o.model = argv[++i]; }
        else if (strcmp(a, "--tokens") == 0 && i + 1 < argc) { mode = 5; o.prompt = argv[++i]; }
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) o.mmproj = argv[++i];
        else if (strcmp(a, "--image") == 0 && i + 1 < argc) o.image = argv[++i];
        else if (strcmp(a, "--audio") == 0 && i + 1 < argc) o.audio = argv[++i];
        else if (strcmp(a, "--video") == 0 && i + 1 < argc) o.video = argv[++i];
        else if (strcmp(a, "--max-pixels") == 0 && i + 1 < argc) o.max_pixels = atoi(argv[++i]);
        else if (strcmp(a, "--video-frames") == 0 && i + 1 < argc) o.video_frames = atoi(argv[++i]);
        else if (strcmp(a, "--speech") == 0 && i + 1 < argc) o.speech = argv[++i];
        else if (strcmp(a, "--voice") == 0 && i + 1 < argc) o.voice = argv[++i];
        else if (strcmp(a, "--lang") == 0 && i + 1 < argc) o.lang = argv[++i];
        else if (strcmp(a, "--speech-frames") == 0 && i + 1 < argc) o.speech_frames = atoi(argv[++i]);
        else if (strcmp(a, "--isa") == 0 && i + 1 < argc) o.isa = argv[++i];
        else if (strcmp(a, "-m") == 0 && i + 1 < argc) o.model = argv[++i];
        else if (strcmp(a, "-p") == 0 && i + 1 < argc) o.prompt = argv[++i];
        else if (strcmp(a, "-n") == 0 && i + 1 < argc) o.n_predict = atoi(argv[++i]);
        else if (strcmp(a, "--ctx") == 0 && i + 1 < argc) o.n_ctx = atoi(argv[++i]);
        else if (strcmp(a, "--chunk") == 0 && i + 1 < argc) {
            const long v = atol(argv[++i]);
            if (v < 1) { MH_ERR("--chunk needs a positive number of MiB"); return 2; }
            o.chunk = (size_t)v << 20;
        }
        else if (strcmp(a, "--batch") == 0 && i + 1 < argc) {
            o.batch = atoi(argv[++i]);
            if (o.batch < 1 || o.batch > 256) {
                MH_ERR("--batch takes 1 to 256 prompt tokens");
                return 2;
            }
        }
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            o.threads = atoi(argv[++i]);
            if (o.threads < 0 || o.threads > 16) {
                MH_ERR("--threads takes 0 (auto) to 16");
                return 2;
            }
        }
        else if (strcmp(a, "--no-bos") == 0) o.no_bos = 1;
        else if (strcmp(a, "--cache") == 0 && i + 1 < argc) {
            const long v = atol(argv[++i]);
            if (v < 0) { MH_ERR("--cache needs a number of MiB, or 0 for the engine rule"); return 2; }
            o.cache = (size_t)v << 20;
        }
        else if (strcmp(a, "--mem") == 0 && i + 1 < argc) {
            const long v = atol(argv[++i]);
            /* a negative value would be cast to a huge size_t and defeat the
             * memory guard that keeps the OOM killer away */
            if (v < 256) { MH_ERR("--mem needs at least 256 MiB"); return 2; }
            mh_mem_plan_set_total((size_t)v << 20);
        }
        else if (strcmp(a, "--serve") == 0 && i + 1 < argc) {
            o.serve = 1;
            o.serve_port = atoi(argv[++i]);
            if (o.serve_port <= 0 || o.serve_port > 65535) { MH_ERR("--serve needs a port 1..65535"); return 2; }
        }
        else if (strcmp(a, "--quantize") == 0 && i + 1 < argc) o.quantize_type = argv[++i];
        else if (strcmp(a, "--out") == 0 && i + 1 < argc) o.out_path = argv[++i];
        else if (strcmp(a, "--min-p") == 0 && i + 1 < argc) o.min_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--presence-penalty") == 0 && i + 1 < argc) o.presence_penalty = (float)atof(argv[++i]);
        else if (strcmp(a, "--frequency-penalty") == 0 && i + 1 < argc) o.frequency_penalty = (float)atof(argv[++i]);
        else if (strcmp(a, "--typical") == 0 && i + 1 < argc) o.typical_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--stop") == 0 && i + 1 < argc) {
            if (o.n_stops >= MH_SESSION_MAX_STOPS) { MH_ERR("at most %d --stop strings", MH_SESSION_MAX_STOPS); return 2; }
            o.stop[o.n_stops++] = argv[++i];
        }
        else if (strcmp(a, "--grammar") == 0 && i + 1 < argc) {
            o.grammar_text = read_text_file(argv[++i]);
            if (!o.grammar_text) { MH_ERR("cannot read the grammar file %s", argv[i]); return 2; }
        }
        else if (strcmp(a, "--json-schema") == 0 && i + 1 < argc) {
            o.schema_text = read_text_file(argv[++i]);
            if (!o.schema_text) { MH_ERR("cannot read the schema file %s", argv[i]); return 2; }
        }
        else if (strcmp(a, "--logit-bias") == 0 && i + 1 < argc) {
            const char *p = argv[++i];
            while (*p && o.n_bias < MH_SESSION_MAX_BIAS) {
                char *end = NULL;
                long id = strtol(p, &end, 10);
                if (end == p || (*end != '=' && *end != ':')) { MH_ERR("--logit-bias wants id=value pairs"); return 2; }
                p = end + 1;
                char *v_end = NULL;
                float val = strtof(p, &v_end);
                if (v_end == p) { MH_ERR("--logit-bias value is not a number"); return 2; }
                o.bias_ids[o.n_bias] = (int)id;
                o.bias_values[o.n_bias] = val;
                o.n_bias++;
                if (*v_end == ',') p = v_end + 1;
                else if (*v_end) { MH_ERR("--logit-bias wants comma-separated pairs"); return 2; }
                else break;
            }
        }
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) o.temp = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-p") == 0 && i + 1 < argc) o.top_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) o.top_k = atoi(argv[++i]);
        else if (strcmp(a, "--repeat") == 0 && i + 1 < argc) o.rep_pen = (float)atof(argv[++i]);
        else if (strcmp(a, "--seed") == 0 && i + 1 < argc) o.seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (a[0] == '-') { MH_ERR("unknown option %s", a); usage(); return 2; }
    }

    /* cap the address space before a weight file is opened: a request past the
     * plan then fails with a message here, not in the OOM killer */
    mh_mem_plan_guard();

    if (o.isa) {
        if (strcmp(o.isa, "list") == 0) {
            mh_cpu_print(stdout);
            printf("\nbackends:\n");
            mh_backend_list(stdout);
            /* Ask the backend the cpu picked, not the avxvnni object: that
             * object is built with -mavx2, so its entry check may only run on a
             * cpu that already has AVX2. An older cpu must never call into it. */
            const int lv = mh_backend_i8_level(g_be);
            printf("\nint8 activations for Q4_K, %s backend: %s\n", g_be->name,
                   lv >= 2 ? "two levels, on by default (--no-int8 turns it off)"
                           : lv == 1 ? "one level, needs --int8-act"
                                     : "no kernel, the float Q4_K kernel runs");
            return 0;
        }
        const mh_backend *b = mh_backend_by_name(o.isa);
        if (!b) { MH_ERR("unknown backend %s", o.isa); return 2; }
        if (!mh_backend_usable(b)) {
            MH_ERR("backend %s needs %s; this cpu does not report it", b->name, b->req);
            return 2;
        }
        g_be = b;
    }

    {
        const int lv = mh_backend_i8_level(g_be);
        if (g_int8_act > 0 && lv <= 0) {
            MH_ERR("int8 activations: this backend has no kernel for this cpu");
            g_int8_act = 0;
        } else if (g_int8_act == 0 && lv < 2) {
            /* auto: only the two-level form runs without the flag */
            if (!o.quiet && lv == 1)
                MH_LOG("int8 activations: held back, this kernel has one level "
                       "(--int8-act runs it anyway)");
        } else if (g_int8_act >= 0 && lv >= 2 && !o.quiet) {
            MH_LOG("int8 activations: two levels for the Q4_K kernel where this "
                   "cpu has it (--no-int8 turns it off); the model decides below");
        }
    }

    if (mode == 1) {
        int bad = run_selftest() ? 1 : 0;
        bad |= run_toolcheck() ? 1 : 0;
        bad |= run_guicheck() ? 1 : 0;
        return bad;
    }
    if (mode == 10) return run_toolcheck() ? 1 : 0;
    if (mode == 12) return run_agentcheck() ? 1 : 0;
    if (mode == 15) return run_guicheck() ? 1 : 0;
    if (mode == 13) return run_visioncheck(o.model, o.image, o.audio, o.video, o.max_pixels) ? 1 : 0;
    if (mode == 2) return run_selftest_model() ? 1 : 0;
    if (mode == 3) return run_bench();
    if (mode == 7) {
        /* every backend answers for its own instruction set, so --isa picks
         * which kernel this measures */
        printf("== int8 activation kernels (Q4_K, Q4_0): %s ==\n", g_be->name);
        if (mh_backend_i8_level(g_be) <= 0) {
            printf("  %s has no int8 kernel that this cpu can run\n", g_be->name);
            return 2;
        }
        return mh_ref_check_q4_k_i8(g_be, 1, NULL, 0) ? 1 : 0;
    }
    if (mode == 9) return gui_run(o.model);
    if (mode == 11) return run_agent_cli(&o, o.agent_task);
    if (mode == 6) return run_inspect(o.model);
    if (mode == 14) {
        if (!o.model) { MH_ERR("--refcheck needs -m <file.gguf>"); return 2; }
        return run_refcheck(o.model, o.ref_layers);
    }
    if (mode == 4) {
        char err[256] = { 0 };
        if (gguf_write_test_model(o.model, 2024, 0, err, sizeof err) != 0) {
            MH_ERR("%s", err);
            return 1;
        }
        printf("wrote %s\n", o.model);
        return 0;
    }
    if (mode == 5) {
        char err[512] = { 0 };
        mh_model m;
        if (mh_model_load(&m, o.model, err, sizeof err) != 0) { MH_ERR("%s", err); return 1; }
        mh_tokenizer *tok = tok_init(&m.g);
        if (!tok) { MH_ERR("tokenizer init failed"); mh_model_free(&m); return 1; }
        int ids[4096];
        int n = tok_encode(tok, o.prompt ? o.prompt : "", ids, 4096);
        printf("%d tokens:", n);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\nback: \"");
        for (int i = 0; i < n; i++) {
            char buf[256];
            tok_text(tok, ids[i], buf, sizeof buf);
            fputs(buf, stdout);
        }
        printf("\"\n");
        tok_free(tok);
        mh_model_free(&m);
        return 0;
    }

    if (o.quantize_type) {
        if (!o.model || !o.out_path) { MH_ERR("--quantize needs -m <src.gguf> and --out <dst.gguf>"); return 2; }
        char err[512] = { 0 };
        if (mh_quantize_file(o.model, o.out_path, o.quantize_type, err, sizeof err) != 0) {
            MH_ERR("%s", err[0] ? err : "quantize failed");
            return 1;
        }
        printf("wrote %s as %s\n", o.out_path, o.quantize_type);
        return 0;
    }
    if (o.serve) {
        if (!o.model) { MH_ERR("--serve needs -m <file.gguf>"); return 2; }
        mh_session_opts so;
        session_opts_from(&o, &so);
        char err[512] = { 0 };
        if (server_run(o.model, o.serve_port, &so, err, sizeof err) != 0) {
            MH_ERR("%s", err[0] ? err : "server failed");
            return 1;
        }
        return 0;
    }
    if (!o.model) { usage(); return 2; }
    /* --chat reads its own lines, so it keeps the turn loop even with media */
    if (o.speech) return run_speech_cli(&o);
    if ((o.image || o.audio || o.video) && !o.chat) return run_image_cli(&o);
    if (o.chat) return run_chat_cli(&o);
    return run_infer(&o);
}
