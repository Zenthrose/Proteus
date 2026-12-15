/* gui.c - the native window: Xlib, one pixmap back buffer, hand-drawn widgets.
 *
 * No toolkit is installed on this machine and none is needed: every widget is a
 * rectangle this file draws and hit-tests, the text is X core font 9x15 and
 * 7x13 (iso10646, so UTF-8 works through XChar2b), and the inference runs on a
 * worker thread that pushes events through a pipe.
 */
#include "app/gui.h"

#include <fcntl.h>
#include <limits.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "app/agent.h"
#include "app/guisettings.h"
#include "app/session.h"
#include "audio/audio.h"
#include "core/core.h"

/* --- palette --------------------------------------------------------------- */

typedef struct {
    unsigned long bg, panel, panel2, line, text, dim, dim2, accent, accent2;
    unsigned long ok, warn, err, user, code, white, black;
} pal;

typedef struct {
    Display *dpy;
    int scr, W, H, depth;
    Window win;
    GC gc;
    Pixmap back;
    Visual *vis;
    Colormap cmap;
    XFontStruct *f15, *f13, *fb15;
    XIM xim;
    XIC xic;
    pal c;
    int dirty;
} ui;

/* --- state ----------------------------------------------------------------- */

enum { ROLE_USER, ROLE_ASSISTANT };

typedef struct {
    int role;
    char *text;
    int streaming;
    int has_stats;
    mh_stats st;
    mh_media_list media;    /* assets attached to this user turn */
} chatmsg;

typedef struct {
    int n, max;
    char *title;
    char *text;
    char *tool, *args, *result;
    int has_tool, has_result, ok;
} astep;

enum { EV_TOKEN, EV_STATUS, EV_STEP, EV_TOOL, EV_RESULT, EV_DONE, EV_ERROR, EV_LOADED, EV_ATEXT,
       EV_APPROVE };

typedef struct {
    int type, a, b, ok;
    char *s1, *s2;
    mh_stats st;
} event;

#define QCAP 8192
static struct {
    event v[QCAP];
    int n;
    pthread_mutex_t mu;
} Q;
static int q_pipe[2] = { -1, -1 };

static ui U;
static mh_session *S;

static chatmsg chats[64];
static int n_chats;

static astep steps[16];
static int n_steps, max_steps_setting = 6;
static char *agent_final;
static mh_stats agent_stats;
static int agent_has_stats;

static int tab;                    /* 0 chat, 1 agent */
/* The agent has two permissions, as the command line has (--agent-ro and
 * --agent-no-cmd): writing files and running commands. One switch for both
 * made "let it write notes but never run a command" impossible. */
static int allow_write = 1;
static int allow_cmd = 1;
/* Per-call approval. The window starts with it on, so a tool call that a page
 * or a file talked the model into cannot write or run anything until a person
 * says yes. The check itself lives in agent.c; this file only asks. */
static int ask_before = 1;

/* the agent thread waits on this until the window answers */
static pthread_mutex_t appr_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t appr_cv = PTHREAD_COND_INITIALIZER;
static int appr_waiting, appr_answered, appr_allow;
/* the question text in full: a long command or a write preview does not fit in
 * one box, so the dialog scrolls it instead of cutting it */
static char *appr_what;
static int appr_scroll, appr_total, appr_room;
static int greedy;
static float temp_setting = 0.7f, topp_setting = 0.95f;
static int maxtok_setting = 512;
static int ctx_setting;
/* the vision half and the image it sends: both survive a restart */
static char mmproj_path[4096];
static char image_path[4096];
static char audio_path[4096];
static char video_path[4096];
static int video_frames_setting = 64;

typedef struct {
    char *p;
    int len, cap, caret;
} edit;
static edit composer, sysedit, taskedit;
static int focus;                  /* 0 none, 1 composer, 2 system, 3 task */

/* The memory vaults: Obsidian folders of notes the agent may read and write,
 * kept in gui.conf, outside the project and outside the command cage. */
static mh_memory memory;

/* the project the agent works in, and where the harness keeps its own files.
 * realpath() writes a PATH_MAX path, so every path buffer has that room. */
#define PATHSZ (PATH_MAX + 64)
#define PATHBUF (PATH_MAX + 512)   /* a PATHSZ path plus a name on the end */
static char app_dir[PATHSZ];
static char proj_dir[PATHSZ];
static char models_dir[PATHBUF];
static char want_project[PATHSZ];

/* folder picker */
static int picker_open;
static int picker_for_vault;       /* the Use button adds a memory vault */
static char pick_path[PATHSZ];
static char *pick_names[256];
static int n_pick;
static double pick_scroll, pick_scroll_max;
static edit newdir_edit;
static int pick_area_x, pick_area_y, pick_area_w, pick_area_h;

static char toast[256];
static double toast_until;
static char status_line[128] = "no model loaded";
static int busy;
static int loading;
static double tok_rate;
static double rate_hist[120];
static int n_rate;

/* models */
typedef struct { char name[256]; double mib; } modelent;
static modelent models[64];
static int n_models, model_sel, model_loaded = -1;

/* scroll */
static double scroll_y;            /* pixels up from the bottom */
static double scroll_max;

/* hit testing */
enum {
    ID_NONE = 0, ID_LOAD, ID_UNLOAD, ID_SEND, ID_STOP, ID_TAB_CHAT, ID_TAB_AGENT,
    ID_CLEAR, ID_EXPORT, ID_GREEDY, ID_WRITE, ID_CMDS, ID_STEPS_M, ID_STEPS_P,
    ID_TOK_M, ID_TOK_P, ID_TEMP, ID_TOPP, ID_START,
    ID_COMPOSER, ID_SYSTEM, ID_TASK, ID_PROJECT,
    ID_PICK_USE, ID_PICK_CANCEL, ID_PICK_NEW, ID_PICK_NAME, ID_PICK_UP,
    ID_ASK, ID_APPROVE_YES, ID_APPROVE_NO,
    ID_PICK_ROW0 = 300,
    ID_MEM_ADD = 600, ID_MEM0 = 610,
    ID_MODEL0 = 1000
};
typedef struct { int id, x, y, w, h; } hit;
static hit hits[128];
static int n_hits;
/* A widget that finds no room in hits[] takes no clicks. That used to happen
 * with no word about it, so the box is counted here, named on stderr and shown
 * in the status pill instead. */
static int dropped_hits, first_dropped_id, drop_warned;
static int hover_id, active_id;
static int drag_id;

/* layout of the scrolling area, for the wheel */
static int scroll_area_x, scroll_area_y, scroll_area_w, scroll_area_h;

/* --- tiny utils ------------------------------------------------------------ */

static void *xalloc(size_t n) { void *p = calloc(1, n); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } return p; }
static char *xstrdup(const char *s) { if (!s) return NULL; size_t n = strlen(s) + 1; char *p = xalloc(n); memcpy(p, s, n); return p; }

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void set_toast(const char *msg)
{
    snprintf(toast, sizeof toast, "%s", msg ? msg : "");
    toast_until = now_ms() + 8000.0;
    U.dirty = 1;
}

static void edit_init(edit *e, int cap)
{
    e->p = xalloc((size_t)cap);
    e->cap = cap;
    e->len = e->caret = 0;
}

static void edit_set(edit *e, const char *s)
{
    e->len = 0;
    if (s) {
        size_t n = strlen(s);
        if ((int)n > e->cap - 1) n = (size_t)e->cap - 1;
        memcpy(e->p, s, n);
        e->len = (int)n;
    }
    e->p[e->len] = 0;
    e->caret = e->len;
}

static void edit_insert(edit *e, const char *s, int n)
{
    if (n <= 0) return;
    if (e->len + n >= e->cap) n = e->cap - 1 - e->len;
    if (n <= 0) return;
    memmove(e->p + e->caret + n, e->p + e->caret, (size_t)(e->len - e->caret));
    memcpy(e->p + e->caret, s, (size_t)n);
    e->len += n;
    e->caret += n;
    e->p[e->len] = 0;
}

static void edit_back(edit *e)
{
    if (e->caret <= 0) return;
    int back = 1;
    while (e->caret - back > 0 && ((unsigned char)e->p[e->caret - back] & 0xC0) == 0x80) back++;
    memmove(e->p + e->caret - back, e->p + e->caret, (size_t)(e->len - e->caret));
    e->len -= back;
    e->caret -= back;
    e->p[e->len] = 0;
}

/* --- utf8 ------------------------------------------------------------------ */

static int u8_next(const char *s, int *cp)
{
    const unsigned char *p = (const unsigned char *)s;
    if (!p[0]) return 0;
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0 && p[1]) { *cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F); return 2; }
    if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
        *cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
        *cp = ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        return 4;
    }
    *cp = '?';
    return 1;
}



/* --- drawing --------------------------------------------------------------- */

static unsigned long rgb(ui *u, const char *hex)
{
    XColor c, exact;
    XParseColor(u->dpy, u->cmap, hex, &c);
    XAllocColor(u->dpy, u->cmap, &c);
    (void)exact;
    return c.pixel;
}

static void col(ui *u, unsigned long c) { XSetForeground(u->dpy, u->gc, c); }

static void fill(ui *u, int x, int y, int w, int h, unsigned long c)
{
    if (w <= 0 || h <= 0) return;
    col(u, c);
    XFillRectangle(u->dpy, u->back, u->gc, x, y, (unsigned)w, (unsigned)h);
}

static void hline(ui *u, int x, int y, int w, unsigned long c)
{
    if (w <= 0) return;
    col(u, c);
    XDrawLine(u->dpy, u->back, u->gc, x, y, x + w - 1, y);
}

static void vline(ui *u, int x, int y, int h, unsigned long c)
{
    if (h <= 0) return;
    col(u, c);
    XDrawLine(u->dpy, u->back, u->gc, x, y, x, y + h - 1);
}

/* a panel with 8 px rounded corners */
static void panel(ui *u, int x, int y, int w, int h, unsigned long c, int r)
{
    if (w <= 0 || h <= 0) return;
    if (r * 2 > w) r = w / 2;
    if (r * 2 > h) r = h / 2;
    fill(u, x + r, y, w - 2 * r, h, c);
    fill(u, x, y + r, r, h - 2 * r, c);
    fill(u, x + w - r, y + r, r, h - 2 * r, c);
    if (r > 0) {
        col(u, c);
        XFillArc(u->dpy, u->back, u->gc, x, y, (unsigned)(2 * r), (unsigned)(2 * r), 90 * 64, 90 * 64);
        XFillArc(u->dpy, u->back, u->gc, x + w - 2 * r, y, (unsigned)(2 * r), (unsigned)(2 * r), 0, 90 * 64);
        XFillArc(u->dpy, u->back, u->gc, x, y + h - 2 * r, (unsigned)(2 * r), (unsigned)(2 * r), 180 * 64, 90 * 64);
        XFillArc(u->dpy, u->back, u->gc, x + w - 2 * r, y + h - 2 * r, (unsigned)(2 * r), (unsigned)(2 * r), 270 * 64, 90 * 64);
    }
}

static void outline(ui *u, int x, int y, int w, int h, unsigned long c)
{
    col(u, c);
    XDrawRectangle(u->dpy, u->back, u->gc, x, y, (unsigned)(w - 1), (unsigned)(h - 1));
}

static XFontStruct *font_of(ui *u, int bold, int small)
{
    if (bold) return u->fb15 ? u->fb15 : u->f15;
    return small ? u->f13 : u->f15;
}

static int text_w(ui *u, const char *s, int bold, int small)
{
    XFontStruct *f = font_of(u, bold, small);
    XChar2b tmp[2048];
    int n = 0, i = 0, len = s ? (int)strlen(s) : 0;
    while (i < len && n < 2047) {
        int cp;
        i += u8_next(s + i, &cp);
        tmp[n].byte1 = (unsigned char)((cp >> 8) & 0xFF);
        tmp[n].byte2 = (unsigned char)(cp & 0xFF);
        n++;
    }
    return n ? XTextWidth16(f, tmp, n) : 0;
}

static void text(ui *u, int x, int y, const char *s, unsigned long c, int bold, int small)
{
    if (!s || !*s) return;
    XFontStruct *f = font_of(u, bold, small);
    XSetFont(u->dpy, u->gc, f->fid);
    col(u, c);
    XChar2b tmp[2048];
    int n = 0, i = 0, len = (int)strlen(s);
    while (i < len && n < 2047) {
        int cp;
        i += u8_next(s + i, &cp);
        if (cp > 0xFFFF) cp = '?';
        tmp[n].byte1 = (unsigned char)((cp >> 8) & 0xFF);
        tmp[n].byte2 = (unsigned char)(cp & 0xFF);
        n++;
    }
    XDrawString16(u->dpy, u->back, u->gc, x, y, tmp, n);
}

/* text clipped to a width, with an ellipsis */
static void text_ell(ui *u, int x, int y, int maxw, const char *s, unsigned long c,
                     int bold, int small)
{
    if (!s) return;
    if (text_w(u, s, bold, small) <= maxw) { text(u, x, y, s, c, bold, small); return; }
    char buf[512];
    size_t n = strlen(s);
    if (n > sizeof buf - 1) n = sizeof buf - 1;
    memcpy(buf, s, n);
    buf[n] = 0;
    while (n > 4 && text_w(u, buf, bold, small) > maxw - 10) {
        n--;
        while (n > 0 && ((unsigned char)buf[n] & 0xC0) == 0x80) n--;
        buf[n] = 0;
    }
    snprintf(buf + n, sizeof buf - n, "\xE2\x80\xA6");
    text(u, x, y, buf, c, bold, small);
}

/* caret */
static void caret_at(ui *u, int x, int y, int h, unsigned long c)
{
    fill(u, x, y, 2, h, c);
}

/* --- wrap and render text -------------------------------------------------- */

#define LINE_H 19
#define LINE_H_S 16

/* draw one paragraph wrapped at px width; returns the height used.
 * measure=1 does the same layout without touching the pixmap, so the caller can
 * size a bubble before it draws it. */
static int draw_para(ui *u, int x, int y, int w, const char *s, unsigned long color,
                     int mono, int n_lines_max, int measure)
{
    XFontStruct *f = font_of(u, 0, 0);
    int cw = f->max_bounds.width > 0 ? f->max_bounds.width : 8;
    int per = (mono ? (w - 20) : w) / cw;
    if (per < 8) per = 8;
    int left = mono ? x + 8 : x;
    int cy = y, lines = 0, col = 0, i = 0, len = (int)strlen(s);
    char buf[2048];
    int bi = 0;

    while (i <= len) {
        int cp = 0, adv = 0, eol = 0;
        if (i >= len) eol = 1;
        else {
            adv = u8_next(s + i, &cp);
            if (cp == '\n') eol = 1;
            else if (col >= per) eol = 2;
        }
        if (eol) {
            int text_lines = lines;
            if (eol == 2 && !mono) {
                /* wrap at the last space, not inside a word */
                int k = bi - 1;
                while (k > 0 && buf[k] != ' ') k--;
                if (k > 0) {
                    char rest[2048];
                    int keep = bi - k - 1;
                    memcpy(rest, buf + k + 1, (size_t)keep);
                    bi = k;
                    buf[bi] = 0;
                    if (!measure) text(u, left, cy + 14, buf, color, 0, 0);
                    cy += LINE_H;
                    lines++;
                    memcpy(buf, rest, (size_t)keep);
                    bi = keep;
                    col = keep;
                    if (n_lines_max > 0 && lines >= n_lines_max) break;
                    continue;
                }
            }
            if (bi > 0 || eol == 1) {
                buf[bi] = 0;
                if (!measure && bi > 0) text(u, left, cy + 14, buf, color, 0, 0);
                cy += LINE_H;
                lines++;
                bi = 0;
                col = 0;
            }
            if (i >= len) break;
            if (eol == 1) i += adv;
            if (n_lines_max > 0 && lines >= n_lines_max) break;
            (void)text_lines;
            continue;
        }
        if (bi + adv < (int)sizeof buf) {
            memcpy(buf + bi, s + i, (size_t)adv);
            bi += adv;
        }
        col++;
        i += adv;
    }
    return cy - y;
}

/* markdown-ish: fenced code blocks on a panel, everything else as text.
 * measure=1 gives the height without drawing, which is what the chat needs to
 * size a bubble before it paints it. */
static int draw_markdown(ui *u, int x, int y, int w, const char *s, unsigned long color,
                         int measure)
{
    if (!s) return 0;
    int cy = y;
    const char *p = s;
    while (*p) {
        const char *fence = strstr(p, "```");
        if (!fence) {
            cy += draw_para(u, x, cy, w, p, color, 0, 0, measure);
            break;
        }
        if (fence > p) {
            int n = (int)(fence - p);
            char *pre = xalloc((size_t)n + 1);
            memcpy(pre, p, (size_t)n);
            pre[n] = 0;
            cy += draw_para(u, x, cy, w, pre, color, 0, 0, measure);
            free(pre);
        }
        const char *body = fence + 3;
        const char *end = strstr(body, "```");
        int bn = end ? (int)(end - body) : (int)strlen(body);
        const char *nl = memchr(body, '\n', (size_t)bn);   /* language tag */
        if (nl) {
            int skip = (int)(nl + 1 - body);
            body += skip;
            bn -= skip;
        }
        if (bn < 0) bn = 0;
        char *code = xalloc((size_t)bn + 1);
        memcpy(code, body, (size_t)bn);
        code[bn] = 0;
        int ch = draw_para(u, x, cy + 7, w - 12, code, color, 1, 0, 1);
        int hh = ch + 14;
        if (!measure) {
            panel(u, x, cy, w, hh, u->c.code, 6);
            draw_para(u, x, cy + 7, w - 12, code, color, 1, 0, 0);
        }
        cy += hh + 6;
        free(code);
        if (!end) break;
        p = end + 3;
    }
    return cy - y;
}

/* --- hit testing ------------------------------------------------------------ */

static void hit_add(int id, int x, int y, int w, int h)
{
    if (n_hits >= (int)(sizeof hits / sizeof hits[0])) {
        if (dropped_hits++ == 0) first_dropped_id = id;
        return;
    }
    hits[n_hits++] = (hit){ id, x, y, w, h };
}

static int hit_test(int mx, int my)
{
    for (int i = n_hits - 1; i >= 0; i--)
        if (mx >= hits[i].x && mx < hits[i].x + hits[i].w &&
            my >= hits[i].y && my < hits[i].y + hits[i].h)
            return hits[i].id;
    return ID_NONE;
}

/* --- buttons and inputs ----------------------------------------------------- */

typedef struct { int x, y, w, h; } rect;

static rect g_rect;   /* last placed widget, for the caller */

static void button(ui *u, int id, int x, int y, int w, int h, const char *label,
                   int primary, int disabled)
{
    int hot = hover_id == id && !disabled;
    unsigned long bg = primary ? (hot ? u->c.accent2 : u->c.accent) : (hot ? u->c.panel2 : u->c.panel2);
    if (disabled) bg = u->c.panel;
    panel(u, x, y, w, h, bg, 6);
    if (!primary) outline(u, x, y, w, h, hot ? u->c.dim2 : u->c.line);
    int tw = text_w(u, label, 0, 0);
    unsigned long fg = disabled ? u->c.dim2 : (primary ? u->c.white : u->c.text);
    text(u, x + (w - tw) / 2, y + h / 2 + 5, label, fg, 0, 0);
    hit_add(id, x, y, w, h);
    g_rect = (rect){ x, y, w, h };
}

static void slider(ui *u, int id, int x, int y, int w, float *v, float lo, float hi,
                   const char *label)
{
    char val[32];
    snprintf(val, sizeof val, "%.2f", (double)*v);
    text(u, x, y + 8, label, u->c.dim, 0, 1);
    int vw = text_w(u, val, 0, 1);
    text(u, x + w - vw, y + 8, val, u->c.text, 0, 1);
    int ty = y + 18;
    fill(u, x, ty, w, 4, u->c.line);
    float t = (*v - lo) / (hi - lo);
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    fill(u, x, ty, (int)((float)w * t), 4, u->c.accent);
    int kn = 10;
    int kx = x + (int)((float)(w - kn) * t);
    panel(u, kx, ty - 4, kn, kn, u->c.text, 4);
    hit_add(id, x, ty - 8, w, 16);
    if (drag_id == id || active_id == id) {
        /* value from the mouse x, done by the caller through drag */
    }
    /* keep the track rect for the drag handler */
    g_rect = (rect){ x, ty, w, 4 };
}

static void stepper(ui *u, int id_m, int id_p, int x, int y, int w, const char *label,
                    const char *value)
{
    text(u, x, y + 18, label, u->c.dim, 0, 1);
    int bw = 24;
    button(u, id_m, x + w - 2 * bw - 8, y + 2, bw, 22, "-", 0, 0);
    button(u, id_p, x + w - bw - 4, y + 2, bw, 22, "+", 0, 0);
    int vw = text_w(u, value, 0, 0);
    text(u, x + w - 2 * bw - 8 - vw - 8, y + 18, value, u->c.text, 0, 0);
}

static void checkbox(ui *u, int id, int x, int y, const char *label, int *v)
{
    int s = 16;
    panel(u, x, y, s, s, *v ? u->c.accent : u->c.panel2, 4);
    if (*v) {
        col(u, u->c.white);
        XDrawLine(u->dpy, u->back, u->gc, x + 4, y + 8, x + 7, y + 11);
        XDrawLine(u->dpy, u->back, u->gc, x + 7, y + 11, x + 12, y + 4);
    }
    text(u, x + s + 8, y + 12, label, u->c.text, 0, 0);
    hit_add(id, x, y - 2, s + 10 + text_w(u, label, 0, 0), s + 4);
}

/* a text field, single line for the system prompt, multiline for the composer */
static void field(ui *u, edit *e, int id, int x, int y, int w, int h, const char *placeholder,
                  int multiline, int focused)
{
    panel(u, x, y, w, h, u->c.panel2, 6);
    if (focused) outline(u, x, y, w, h, u->c.accent);
    hit_add(id, x, y, w, h);
    int pad = 10;
    if (!e->len && placeholder) {
        text(u, x + pad, y + 18, placeholder, u->c.dim2, 0, 0);
    }
    /* draw with wrap, honouring newlines */
    XSetClipRectangles(u->dpy, u->gc, x, y, NULL, 0, Unsorted);
    XRectangle clip = { (short)(x + 2), (short)(y + 2), (unsigned short)(w - 4), (unsigned short)(h - 4) };
    XSetClipRectangles(u->dpy, u->gc, 0, 0, &clip, 1, Unsorted);
    int cy = y + 6;
    int cw = font_of(u, 0, 0)->max_bounds.width;
    int per = (w - 2 * pad) / (cw > 0 ? cw : 8);
    if (per < 4) per = 4;
    int i = 0, coln = 0;
    int caret_x = x + pad, caret_y = cy;
    while (i < e->len && cy < y + h - 4) {
        int cp, adv = u8_next(e->p + i, &cp);
        if (e->caret == i) { caret_x = x + pad + coln * (cw > 0 ? cw : 8); caret_y = cy; }
        if (cp == '\n' || coln >= per) {
            cy += LINE_H;
            coln = 0;
            if (cp == '\n') { i += adv; continue; }
            if (!multiline) break;
            continue;
        }
        char tmp[8];
        memcpy(tmp, e->p + i, (size_t)adv);
        tmp[adv] = 0;
        text(u, x + pad + coln * (cw > 0 ? cw : 8), cy + 14, tmp, u->c.text, 0, 0);
        coln++;
        i += adv;
    }
    if (e->caret >= e->len) { caret_x = x + pad + coln * (cw > 0 ? cw : 8); caret_y = cy; }
    if (focused && ((int)(now_ms() / 500.0) & 1) == 0)
        caret_at(u, caret_x, caret_y + 2, LINE_H - 4, u->c.accent);
    XSetClipMask(u->dpy, u->gc, None);
}

/* A folder name as a vault name: it must be 1..31 of a-z, 0-9, _ and -, so the
 * picker can take any folder the user points at. */
static void vault_name_from(const char *folder, char *out, size_t cap)
{
    size_t o = 0;
    if (!out || cap == 0) return;
    for (const char *p = folder ? folder : ""; *p && o < MH_MEMORY_NAME - 1; p++) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')
            out[o++] = c;
        else if (o > 0 && out[o - 1] != '-')
            out[o++] = '-';
    }
    while (o > 0 && out[o - 1] == '-') o--;
    out[o] = 0;
    if (o == 0) snprintf(out, cap, "notes");
}

/* --- project folders ------------------------------------------------------- */

static const char *base_name(const char *p)
{
    if (!p) return "";
    const char *b = strrchr(p, '/');
    return b && b[1] ? b + 1 : p;
}

static void pick_free(void)
{
    for (int i = 0; i < n_pick; i++) free(pick_names[i]);
    n_pick = 0;
}

static int cmp_name(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void pick_load(void)
{
    pick_free();
    DIR *d = opendir(pick_path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n_pick < 256) {
        if (de->d_name[0] == '.') continue;
        char full[PATHBUF];
        snprintf(full, sizeof full, "%.4000s/%.200s", pick_path, de->d_name);
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        pick_names[n_pick++] = xstrdup(de->d_name);
    }
    closedir(d);
    qsort(pick_names, (size_t)n_pick, sizeof *pick_names, cmp_name);
}

static void pick_enter(const char *dir)
{
    char tmp[PATHSZ];
    if (!realpath(dir, tmp)) { set_toast("cannot open that folder"); return; }
    snprintf(pick_path, sizeof pick_path, "%.4095s", tmp);
    pick_load();
    pick_scroll = 0;
    U.dirty = 1;
}

static void clear_agent_cards(void)
{
    for (int i = 0; i < n_steps; i++) {
        free(steps[i].title);
        free(steps[i].text);
        free(steps[i].tool);
        free(steps[i].args);
        free(steps[i].result);
    }
    n_steps = 0;
    free(agent_final);
    agent_final = NULL;
    agent_has_stats = 0;
    memset(&agent_stats, 0, sizeof agent_stats);
    scroll_y = 0;
}

/* --- model list ------------------------------------------------------------ */

static void scan_models(void)
{
    n_models = 0;
    /* the selected model becomes the loaded one when it is in the list */
    DIR *d = opendir(models_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n_models < 64) {
        size_t n = strlen(de->d_name);
        if (n < 5 || strcmp(de->d_name + n - 5, ".gguf") != 0) continue;
        if (strstr(de->d_name, "mmproj")) continue;
        char path[PATHBUF];
        snprintf(path, sizeof path, "%.4000s/%.200s", models_dir, de->d_name);
        struct stat st;
        double mib = stat(path, &st) == 0 ? (double)st.st_size / 1048576.0 : 0.0;
        snprintf(models[n_models].name, sizeof models[n_models].name, "%s", de->d_name);
        models[n_models].mib = mib;
        if (S && strcmp(session_model(S), path) == 0) model_loaded = n_models;
        n_models++;
    }
    closedir(d);
    model_sel = 0;
}

/* --- settings file --------------------------------------------------------- */

/* A vault pill per name, and a button that opens the folder picker. Clicking a
 * pill takes that vault out of the list; the folder itself is not touched. */
static int draw_memory_bar(ui *u, int x, int y, int w)
{
    text(u, x, y + 14, "MEMORY", u->c.dim2, 1, 1);
    int bx = x + 74;
    if (memory.n == 0)
        text(u, bx, y + 14, "no vault: add an Obsidian folder of notes", u->c.dim2, 0, 1);
    for (int i = 0; i < memory.n; i++) {
        int tw = text_w(u, memory.name[i], 0, 0);
        int pw = tw + 36;
        if (bx + pw + 100 > x + w) break;
        int hot = hover_id == ID_MEM0 + i;
        panel(u, bx, y, pw, 20, hot ? u->c.panel2 : u->c.bg, 10);
        outline(u, bx, y, pw, 20, hot ? u->c.accent : u->c.line);
        text(u, bx + 10, y + 14, memory.name[i], u->c.text, 0, 0);
        text(u, bx + pw - 14, y + 14, "x", u->c.dim, 0, 0);
        hit_add(ID_MEM0 + i, bx, y, pw, 20);
        bx += pw + 6;
    }
    button(u, ID_MEM_ADD, x + w - 92, y - 3, 92, 24, "+ folder", 0, memory.n >= MH_MEMORY_MAX);
    return y + 24;
}

/* The file format lives in app/guisettings.c, which makes no X call, so
 * --guicheck runs the same save and load with no display. This window only
 * copies its controls in and out of the struct. */

static void settings_save(void)
{
    char conf[PATHBUF];
    mh_gui_settings s;
    gui_settings_defaults(&s);
    snprintf(s.model, sizeof s.model, "%s", n_models ? models[model_sel].name : "");
    s.temp = temp_setting;
    s.topp = topp_setting;
    s.maxtok = maxtok_setting;
    s.greedy = greedy;
    s.allow_write = allow_write;
    s.allow_cmd = allow_cmd;
    s.approve = ask_before;
    s.max_steps = max_steps_setting;
    s.ctx = ctx_setting;
    snprintf(s.system, sizeof s.system, "%.4095s", sysedit.p ? sysedit.p : "");
    snprintf(s.project, sizeof s.project, "%.4095s", proj_dir);
    snprintf(s.mmproj, sizeof s.mmproj, "%.4095s", mmproj_path);
    snprintf(s.image, sizeof s.image, "%.4095s", image_path);
    snprintf(s.audio, sizeof s.audio, "%.4095s", audio_path);
    snprintf(s.video, sizeof s.video, "%.4095s", video_path);
    s.video_frames = video_frames_setting;
    s.n_vaults = memory.n;
    for (int i = 0; i < memory.n; i++) {
        snprintf(s.vault_name[i], MH_MEMORY_NAME, "%s", memory.name[i]);
        snprintf(s.vault_path[i], MH_MEMORY_PATH, "%s", memory.path[i]);
    }
    snprintf(conf, sizeof conf, "%s/gui.conf", app_dir);
    if (gui_settings_save(conf, &s) != 0) set_toast("cannot write gui.conf");
}

static void settings_load(void)
{
    char conf[PATHBUF];
    mh_gui_settings s;
    gui_settings_defaults(&s);
    snprintf(conf, sizeof conf, "%s/gui.conf", app_dir);
    gui_settings_load(conf, &s);   /* a missing file keeps the defaults */
    temp_setting = s.temp;
    topp_setting = s.topp;
    maxtok_setting = s.maxtok;
    greedy = s.greedy;
    allow_write = s.allow_write;
    allow_cmd = s.allow_cmd;
    ask_before = s.approve;
    max_steps_setting = s.max_steps;
    ctx_setting = s.ctx;
    edit_set(&sysedit, s.system);
    snprintf(want_project, sizeof want_project, "%.4095s", s.project);
    snprintf(mmproj_path, sizeof mmproj_path, "%.4095s", s.mmproj);
    snprintf(image_path, sizeof image_path, "%.4095s", s.image);
    snprintf(audio_path, sizeof audio_path, "%.4095s", s.audio);
    snprintf(video_path, sizeof video_path, "%.4095s", s.video);
    video_frames_setting = s.video_frames;
    memory_init(&memory);
    for (int i = 0; i < s.n_vaults; i++) {
        /* a line the list cannot take is skipped, and the reason is named */
        int rc = memory_add(&memory, s.vault_name[i], s.vault_path[i]);
        if (rc == MEMORY_DUP)
            fprintf(stderr, "[gui] vault %s: that name is in the list already, so this "
                            "line is skipped\n", s.vault_name[i]);
        else if (rc != MEMORY_OK)
            fprintf(stderr, "[gui] vault %s: the folder %s is not there, so it is skipped\n",
                    s.vault_name[i], s.vault_path[i]);
    }
    if (s.model[0])
        for (int i = 0; i < n_models; i++)
            if (strcmp(models[i].name, s.model) == 0) model_sel = i;
}

/* take a folder from the picker as a vault; the folder's own name is the name */
static void vault_add(const char *folder)
{
    char nm[MH_MEMORY_NAME], msg[200];
    vault_name_from(base_name(folder), nm, sizeof nm);
    int rc = memory_add(&memory, nm, folder);
    if (rc == MEMORY_DUP) {
        snprintf(msg, sizeof msg, "a vault named %.32s is already in the list", nm);
    } else if (rc != MEMORY_OK) {
        snprintf(msg, sizeof msg, "cannot use %.60s as a vault folder", base_name(folder));
    } else {
        snprintf(msg, sizeof msg, "vault %s added", nm);
        settings_save();
    }
    set_toast(msg);
}

/* --- event queue ----------------------------------------------------------- */

static void ev_push(event e)
{
    pthread_mutex_lock(&Q.mu);
    if (Q.n < QCAP) {
        Q.v[Q.n++] = e;
    } else if (e.type == EV_DONE || e.type == EV_ERROR) {
        /* A full queue must not lose the end of a turn: the window would stay
         * busy for ever. One text event goes instead of the end marker. */
        int k = 0;
        for (int i = 0; i < Q.n; i++)
            if (Q.v[i].type == EV_TOKEN) { k = i; break; }
        free(Q.v[k].s1);
        free(Q.v[k].s2);
        memmove(Q.v + k, Q.v + k + 1, sizeof(event) * (size_t)(Q.n - k - 1));
        Q.v[Q.n - 1] = e;
    } else {
        free(e.s1);
        free(e.s2);
    }
    pthread_mutex_unlock(&Q.mu);
    if (q_pipe[1] >= 0) { char b = 1; ssize_t w = write(q_pipe[1], &b, 1); (void)w; }
}

/* --- chat ------------------------------------------------------------------ */

static chatmsg *chat_add(int role, const char *text)
{
    if (n_chats >= 64) {
        free(chats[0].text);
        memmove(chats, chats + 1, sizeof(chatmsg) * 63);
        n_chats = 63;
    }
    chatmsg *m = &chats[n_chats++];
    memset(m, 0, sizeof *m);
    m->role = role;
    m->text = xstrdup(text ? text : "");
    return m;
}

static void chat_append(const char *t)
{
    if (n_chats == 0) chat_add(ROLE_ASSISTANT, "");
    chatmsg *m = &chats[n_chats - 1];
    size_t a = strlen(m->text), b = strlen(t);
    char *p = realloc(m->text, a + b + 1);
    if (!p) return;
    memcpy(p + a, t, b + 1);
    m->text = p;
}

static void chat_clear(void);

/* switch the folder the agent works in; the old conversation no longer fits */
static void project_set(const char *dir)
{
    char tmp[PATHSZ];
    if (!dir || !*dir || !realpath(dir, tmp) || chdir(tmp) != 0) {
        set_toast("cannot use that folder");
        return;
    }
    snprintf(proj_dir, sizeof proj_dir, "%.4095s", tmp);
    chat_clear();
    clear_agent_cards();
    settings_save();
    char msg[PATHBUF];
    snprintf(msg, sizeof msg, "project: %.200s", base_name(proj_dir));
    set_toast(msg);
    snprintf(status_line, sizeof status_line, "project %.100s", base_name(proj_dir));
    U.dirty = 1;
}

static void chat_clear(void)
{
    for (int i = 0; i < n_chats; i++) free(chats[i].text);
    n_chats = 0;
    if (S) session_reset_history(S);
    scroll_y = 0;
    U.dirty = 1;
}

/* --- worker threads -------------------------------------------------------- */

typedef struct {
    char *sys;          /* the system prompt, owned by the job */
    mh_msg *m;          /* every turn, contents owned by the job */
    int n;
    mh_media_list media; /* all assets referenced by the history */
    int first;          /* turns before this index are summarized, not sent */
    char *prompt;       /* rendered by the worker, once it knows the summary */
    int max_tokens;
    float temp, top_p;
    int greedy;
} chat_job;

/* the summary must not stream into the reply bubble */
static void on_quiet(void *ud, const char *text) { (void)ud; (void)text; }

/* Turn the dropped start of the chat into a few lines the model can carry on
 * from. NULL when the model gives nothing, and then the turns are simply gone,
 * as they were before. */
static char *summarize_turns(const chat_job *j, int upto)
{
    /* plain growable text: every turn, clipped, one after another */
    size_t need = 256;
    for (int i = 0; i < upto; i++) need += strlen(j->m[i].content ? j->m[i].content : "") + 32;
    char *in = xalloc(need);
    size_t off = 0;
    for (int i = 0; i < upto && off + 64 < need; i++) {
        const char *c = j->m[i].content ? j->m[i].content : "";
        size_t len = strlen(c);
        if (len > 2000) len = 2000;
        int k = snprintf(in + off, need - off, "%s: %.*s\n", j->m[i].role ? j->m[i].role : "note",
                         (int)len, c);
        if (k > 0) off += (size_t)k;
    }
    if (off == 0) { free(in); return NULL; }
    const char *ask =
        "This is the start of a chat that no longer fits the context. Summarize it for "
        "the model that has to carry on: keep what the user wants, the facts, the file "
        "names, the decisions and the open questions. Answer with the summary only, at "
        "most 150 words.\n\n";
    size_t rneed = strlen(ask) + strlen(in) + 1;
    char *req = xalloc(rneed);
    snprintf(req, rneed, "%s%s", ask, in);
    free(in);
    char *sum = xalloc(2048);
    char err[256] = { 0 };
    mh_stats st;
    mh_gen_cb quiet = { on_quiet, NULL, NULL };
    mh_media_list no_media;
    memset(&no_media, 0, sizeof no_media);
    int rc = session_ask_media(S, req, &no_media, 200, j->temp, j->top_p, 0, &quiet,
                               &st, sum, 2048, err, sizeof err);
    free(req);
    if (rc != 0 || sum[0] == 0) { free(sum); return NULL; }
    size_t k = strlen(sum);
    while (k > 0 && (sum[k-1] == '\n' || sum[k-1] == ' ')) sum[--k] = 0;
    return sum;
}

static void on_tok(void *ud, const char *t)
{
    (void)ud;
    event e = { 0 };
    e.type = EV_TOKEN;
    e.s1 = xstrdup(t);
    ev_push(e);
}

static void on_status(void *ud, const char *what)
{
    (void)ud;
    event e = { 0 };
    e.type = EV_STATUS;
    e.s1 = xstrdup(what);
    ev_push(e);
}

static void *chat_thread(void *arg)
{
    chat_job *j = arg;
    mh_gen_cb cb = { on_tok, on_status, NULL, on_tok };
    mh_stats st;
    char err[512] = { 0 };
    size_t cap = (size_t)j->max_tokens * 8 + 4096;
    char *reply = xalloc(cap);

    /* the dropped start of the chat becomes one summary line, so the model keeps
     * the thread of the work instead of losing it */
    char *note = j->first > 0 ? summarize_turns(j, j->first) : NULL;
    char *line = NULL;
    mh_msg *m = xalloc(sizeof(mh_msg) * (size_t)(j->n + 1));
    int n = 0;
    if (note && note[0]) {
        size_t ln = strlen(note) + 64;
        line = xalloc(ln);
        snprintf(line, ln, "Earlier in this chat, summarized: %s", note);
        m[n].role = "user";
        m[n].content = line;
        n++;
    }
    for (int i = j->first; i < j->n; i++) m[n++] = j->m[i];
    size_t pcap = (size_t)j->max_tokens * 8 + (1u << 20);
    j->prompt = xalloc(pcap);
    session_render(S, j->sys, m, n, j->prompt, pcap);

    int rc = session_ask_media(S, j->prompt, j->media.n ? &j->media : NULL,
                         j->max_tokens, j->temp, j->top_p, j->greedy,
                         &cb, &st, reply, cap, err, sizeof err);
    event e = { 0 };
    e.st = st;
    if (rc == 0 || rc == -3) {
        e.type = EV_DONE;
        e.a = rc;
        e.s1 = xstrdup(reply);
    } else {
        e.type = EV_ERROR;
        e.s1 = xstrdup(err[0] ? err : "the turn failed");
        e.b = rc;
    }
    free(reply);
    ev_push(e);
    for (int i = 0; i < j->n; i++) free((void *)j->m[i].content);
    free(j->m);
    free(j->sys);
    free(j->prompt);
    free(note);
    free(line);
    free(m);
    free(j);
    return NULL;
}

typedef struct {
    char *task;
    agent_opts o;
} agent_job;

static void on_step(void *ud, int n, int max)
{
    (void)ud;
    event e = { 0 };
    e.type = EV_STEP;
    e.a = n;
    e.b = max;
    ev_push(e);
}

static void on_text(void *ud, const char *t)
{
    (void)ud;
    /* agent text belongs on its step card, not in the chat transcript */
    event e = { 0 };
    e.type = EV_ATEXT;
    e.s1 = xstrdup(t);
    ev_push(e);
}

static void on_tool(void *ud, const char *name, const char *args)
{
    (void)ud;
    event e = { 0 };
    e.type = EV_TOOL;
    e.s1 = xstrdup(name);
    e.s2 = xstrdup(args);
    ev_push(e);
}

static void on_result(void *ud, const char *name, int ok, const char *out)
{
    (void)ud;
    event e = { 0 };
    e.type = EV_RESULT;
    e.ok = ok;
    e.s1 = xstrdup(name);
    e.s2 = xstrdup(out);
    ev_push(e);
}

static void on_done(void *ud, const char *text, int stepsn, const mh_stats *st)
{
    (void)ud;
    (void)stepsn;
    event e = { 0 };
    e.type = EV_DONE;
    e.a = 0;
    e.s1 = xstrdup(text);
    if (st) e.st = *st;
    ev_push(e);
}

static volatile int agent_cancel;

static int is_cancelled(void *ud)
{
    (void)ud;
    return agent_cancel;
}

/* called on the agent thread: show the call, then wait for the window */
static int on_approve(void *ud, const char *what)
{
    (void)ud;
    pthread_mutex_lock(&appr_mu);
    free(appr_what);
    appr_what = xstrdup(what ? what : "");
    appr_scroll = 0;
    appr_waiting = 1;
    appr_answered = 0;
    appr_allow = 0;
    pthread_mutex_unlock(&appr_mu);

    event e = { 0 };
    e.type = EV_APPROVE;
    ev_push(e);            /* wakes the window even while it waits for the pipe */

    pthread_mutex_lock(&appr_mu);
    while (!appr_answered && !agent_cancel) pthread_cond_wait(&appr_cv, &appr_mu);
    int allow = appr_answered && appr_allow && !agent_cancel;
    appr_waiting = 0;
    pthread_mutex_unlock(&appr_mu);
    return allow;
}

/* the window's answer, from a button or the stop key */
static void appr_answer(int allow)
{
    pthread_mutex_lock(&appr_mu);
    appr_answered = 1;
    appr_allow = allow;
    pthread_cond_broadcast(&appr_cv);
    pthread_mutex_unlock(&appr_mu);
    U.dirty = 1;
}

/* the scroll of the question, kept inside the text */
static void appr_scroll_by(int n)
{
    appr_scroll += n;
    int max = appr_total - appr_room;
    if (max < 0) max = 0;
    if (appr_scroll > max) appr_scroll = max;
    if (appr_scroll < 0) appr_scroll = 0;
    U.dirty = 1;
}

static int appr_pending(void)
{
    pthread_mutex_lock(&appr_mu);
    int w = appr_waiting && !appr_answered;
    pthread_mutex_unlock(&appr_mu);
    return w;
}

static void *agent_thread(void *arg)
{
    agent_job *j = arg;
    agent_cb cb = { on_text, on_step, on_tool, on_result, on_done, is_cancelled, on_approve, NULL };
    char err[512] = { 0 };
    char *final = xalloc((size_t)j->o.max_tokens * 8 + 4096);
    int rc = agent_run(S, j->task, &j->o, &cb, final, (size_t)j->o.max_tokens * 8 + 4096,
                       err, sizeof err);
    if (rc != 0) {
        event e = { 0 };
        e.type = EV_ERROR;
        e.s1 = xstrdup(rc == -3 ? "stopped" : (err[0] ? err : "the agent failed"));
        e.b = rc;
        ev_push(e);
    }
    free(final);
    free(j->task);
    free(j);
    return NULL;
}

typedef struct { char *path; } load_job;

static void *load_thread(void *arg)
{
    load_job *j = arg;
    char err[512] = { 0 };
    mh_session *s = session_open(j->path, ctx_setting, 0, err, sizeof err);
    event e = { 0 };
    e.type = EV_LOADED;
    if (s) {
        e.s1 = xstrdup(j->path);
        e.ok = 1;
        /* the vision half, when one is set: the model still loads without it */
        if (mmproj_path[0]) {
            char e2[512] = { 0 };
            if (session_set_mmproj(s, mmproj_path, e2, sizeof e2) != 0)
                e.s2 = xstrdup(e2[0] ? e2 : "the vision projector did not open");
        }
        if (video_frames_setting > 0) session_set_video_frames(s, video_frames_setting);
    } else {
        e.s1 = xstrdup(err[0] ? err : "cannot load that model");
        e.ok = 0;
    }
    ev_push(e);
    free(j->path);
    free(j);
    if (s) {
        /* hand the session to the main thread */
        pthread_mutex_lock(&Q.mu);
        S = s;
        pthread_mutex_unlock(&Q.mu);
    }
    return NULL;
}

/* --- actions --------------------------------------------------------------- */

/* Render the chat from turn `first` on and count its tokens the way the engine
 * will count them. Used to find how many old turns have to go. The count stops
 * as soon as it is over `limit`, which is all the caller compares against, so a
 * chat that is far too long does not pay to be counted to the end. */
static int prompt_tokens_for(mh_session *s, const char *sys, const chatmsg *c, int n,
                             int first, mh_msg *msgs, char *prompt, size_t cap, int limit)
{
    int k = 0;
    for (int i = first; i < n && k < 39; i++) {
        msgs[k].role = c[i].role == ROLE_USER ? "user" : "assistant";
        msgs[k].content = c[i].text;
        k++;
    }
    session_render(s, sys, msgs, k, prompt, cap);
    int np = session_token_count_upto(s, prompt, limit);
    if (np < 0) np = (int)strlen(prompt) / 4;
    return np;
}

static void attach_status(const char *kind, const char *path)
{
    struct stat st;
    double secs = 0.0;
    long long kb = 0;
    if (stat(path, &st) == 0) kb = (long long)(st.st_size / 1024);
    if (strcmp(kind, "audio") == 0) {
        mh_pcm pcm;
        memset(&pcm, 0, sizeof pcm);
        char e[128];
        if (mh_wav_load(path, &pcm, e, sizeof e) == 0) {
            secs = pcm.seconds;
            mh_pcm_free(&pcm);
        }
    }
    if (secs > 0)
        snprintf(status_line, sizeof status_line, "%s %.70s (%lld KiB, %.1fs)",
                 kind, base_name((char *)path), kb, secs);
    else
        snprintf(status_line, sizeof status_line, "%s %.70s (%lld KiB)",
                 kind, base_name((char *)path), kb);
}

static void do_send(void)
{
    if (busy || loading) return;
    if (!S) { set_toast("load a model first"); return; }
    if (composer.len == 0) return;

    /* a line that starts with / is a command about the turn, not a message */
    if (composer.p[0] == '/') {
        char line[PATHBUF];
        snprintf(line, sizeof line, "%.4000s", composer.p);
        char *name = line + 1;
        char *arg = strchr(name, ' ');
        if (arg) { *arg++ = 0; while (*arg == ' ') arg++; }
        else arg = (char *)"";
        if (strcmp(name, "image") == 0) {
            if (!arg[0]) { set_toast("usage: /image <file>"); return; }
            if (!session_has_vision(S)) { set_toast("this model has no vision half (mmproj)"); return; }
            snprintf(image_path, sizeof image_path, "%s", arg);
            settings_save();
            edit_set(&composer, "");
            set_toast("image attached");
            attach_status("image", image_path);
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "noimage") == 0) {
            image_path[0] = 0;
            settings_save();
            edit_set(&composer, "");
            set_toast("image off");
            snprintf(status_line, sizeof status_line, "ready");
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "audio") == 0) {
            if (!arg[0]) { set_toast("usage: /audio <file.wav>"); return; }
            if (!session_has_audio(S)) { set_toast("this model has no audio half (mmproj)"); return; }
            snprintf(audio_path, sizeof audio_path, "%s", arg);
            edit_set(&composer, "");
            set_toast("audio attached");
            snprintf(status_line, sizeof status_line, "audio %.90s", base_name(audio_path));
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "noaudio") == 0) {
            audio_path[0] = 0;
            edit_set(&composer, "");
            settings_save();
            set_toast("audio off");
            snprintf(status_line, sizeof status_line, "ready");
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "video") == 0) {
            if (!arg[0]) { set_toast("usage: /video <folder|file.y4m|file.avi|image>"); return; }
            if (!session_has_vision(S)) { set_toast("this model has no vision half (mmproj)"); return; }
            snprintf(video_path, sizeof video_path, "%s", arg);
            settings_save();
            edit_set(&composer, "");
            set_toast("video attached");
            attach_status("video", video_path);
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "novideo") == 0) {
            video_path[0] = 0;
            edit_set(&composer, "");
            settings_save();
            set_toast("video off");
            snprintf(status_line, sizeof status_line, "ready");
            U.dirty = 1;
            return;
        }
        if (strcmp(name, "mmproj") == 0) {
            if (!arg[0]) { set_toast("usage: /mmproj <file>"); return; }
            char e2[512] = { 0 };
            if (session_set_mmproj(S, arg, e2, sizeof e2) != 0) {
                set_toast(e2[0] ? e2 : "cannot open that projector");
                return;
            }
            snprintf(mmproj_path, sizeof mmproj_path, "%s", arg);
            settings_save();
            edit_set(&composer, "");
            set_toast("projector ready");
            U.dirty = 1;
            return;
        }
        set_toast("commands: /image /noimage /audio /noaudio /video /novideo /mmproj <file>");
        return;
    }

    /* each attached asset goes where the prompt says its marker; when the
     * message says nothing, the markers come first */
    char *text = NULL;
    {
        const char *m[3] = { "<image>", "<audio>", "<video>" };
        const char *have[3] = { image_path, audio_path, video_path };
        size_t extra = 0;
        int need[3] = { 0, 0, 0 };
        for (int i = 0; i < 3; i++) {
            if (have[i][0] && !strstr(composer.p, m[i])) {
                need[i] = 1;
                extra += strlen(m[i]);
            }
        }
        if (extra) {
            size_t total = strlen(composer.p) + extra + 1;
            text = xalloc(total);
            text[0] = 0;
            for (int i = 0; i < 3; i++) if (need[i]) strcat(text, m[i]);
            strcat(text, composer.p);
        }
    }
    chatmsg *um = chat_add(ROLE_USER, text ? text : composer.p);
    if (image_path[0]) {
        um->media.refs[um->media.n].kind = MH_MEDIA_IMAGE;
        snprintf(um->media.refs[um->media.n].path,
                 sizeof um->media.refs[um->media.n].path, "%.1023s", image_path);
        um->media.n++;
    }
    if (audio_path[0]) {
        um->media.refs[um->media.n].kind = MH_MEDIA_AUDIO;
        snprintf(um->media.refs[um->media.n].path,
                 sizeof um->media.refs[um->media.n].path, "%.1023s", audio_path);
        um->media.n++;
    }
    if (video_path[0]) {
        um->media.refs[um->media.n].kind = MH_MEDIA_VIDEO;
        snprintf(um->media.refs[um->media.n].path,
                 sizeof um->media.refs[um->media.n].path, "%.1023s", video_path);
        um->media.n++;
    }
    free(text);
    edit_set(&composer, "");
    scroll_y = 0;

    mh_msg msgs[40];
    size_t cap = 1 << 20;
    char *prompt = xalloc(cap);
    /* Drop the oldest turns until the prompt fits, measured in tokens the way
     * the engine will count them. Most chats fit as they are, so that case is
     * one render and one count. When they do not, a turn is two messages and the
     * count falls as turns go, so a binary search over first = 2, 4, 6, ... needs
     * a few renders instead of one per dropped turn. */
    const int room = session_ctx(S) - maxtok_setting - 32;
    int first = 0;
    if (prompt_tokens_for(S, sysedit.p, chats, n_chats, 0, msgs, prompt, cap, room) > room) {
        const int maxj = (n_chats - 1) / 2;   /* one message at least stays */
        int jlo = 1, jhi = maxj, best = -1;
        while (jlo <= jhi) {
            const int mid = (jlo + jhi) / 2;
            if (prompt_tokens_for(S, sysedit.p, chats, n_chats, 2 * mid, msgs, prompt, cap,
                                  room) <= room) {
                best = 2 * mid;
                jhi = mid - 1;
            } else {
                jlo = mid + 1;
            }
        }
        first = best >= 0 ? best : 2 * maxj;
    }
    free(prompt);

    chat_job *j = xalloc(sizeof *j);
    j->sys = xstrdup(sysedit.p);
    j->first = first;
    j->m = xalloc(sizeof(mh_msg) * 40);
    j->n = 0;
    for (int i = 0; i < n_chats && j->n < 39; i++) {
        j->m[j->n].role = chats[i].role == ROLE_USER ? "user" : "assistant";
        j->m[j->n].content = xstrdup(chats[i].text ? chats[i].text : "");
        j->n++;
    }
    /* Rewrite bare markers per turn to numbered assets in the combined list,
     * so an old turn keeps its own image/audio/video. */
    {
        mh_media_list *all = &j->media;
        memset(all, 0, sizeof *all);
        for (int i = 0; i < j->n && i < n_chats; i++) {
            if (chats[i].role != ROLE_USER) continue;
            int old_n = all->n;
            for (int r = 0; r < chats[i].media.n && all->n < MH_VL_MAX_MEDIA; r++)
                all->refs[all->n++] = chats[i].media.refs[r];
            /* 1-based number of this turn's asset of each kind */
            int idx[3] = { 0, 0, 0 };
            for (int k = 0; k < 3; k++) {
                int have = 0;
                for (int r = old_n; r < all->n; r++)
                    if ((int)all->refs[r].kind == k) have = 1;
                if (have) {
                    int cnt = 0;
                    for (int r = 0; r < all->n; r++)
                        if ((int)all->refs[r].kind == k) cnt++;
                    idx[k] = cnt;
                }
            }
            const char *t = j->m[i].content;
            static const char *bm[3] = { "<image>", "<audio>", "<video>" };
            size_t need = strlen(t) + 64;
            char *out = xalloc(need);
            size_t o = 0;
            for (const char *p = t; *p;) {
                int hit = -1;
                if (strncmp(p, bm[0], 7) == 0) hit = 0;
                else if (strncmp(p, bm[1], 7) == 0) hit = 1;
                else if (strncmp(p, bm[2], 7) == 0) hit = 2;
                if (hit >= 0 && idx[hit] > 0) {
                    char rep[40];
                    int n = snprintf(rep, sizeof rep, "<%s:%d>",
                                     hit == 0 ? "image" : hit == 1 ? "audio" : "video",
                                     idx[hit]);
                    if (o + (size_t)n + 1 < need) { memcpy(out + o, rep, (size_t)n); o += (size_t)n; }
                    p += 7;
                } else {
                    if (o + 2 < need) out[o++] = *p;
                    p++;
                }
            }
            out[o] = 0;
            free((void *)j->m[i].content);
            j->m[i].content = out;
        }
    }
    j->max_tokens = maxtok_setting;
    j->temp = temp_setting;
    j->top_p = topp_setting;
    j->greedy = greedy;

    pthread_t th;
    busy = 1;
    snprintf(status_line, sizeof status_line, "prefill");
    if (pthread_create(&th, NULL, chat_thread, j) != 0) {
        busy = 0;
        set_toast("cannot start the worker thread");
        for (int i = 0; i < j->n; i++) free((void *)j->m[i].content);
        free(j->m);
        free(j->sys);
        free(j);
        return;
    }
    pthread_detach(th);
    U.dirty = 1;
}

static void do_start_agent(void)
{
    if (busy || loading) return;
    if (!S) { set_toast("load a model first"); return; }
    if (taskedit.len == 0) return;
    agent_job *j = xalloc(sizeof *j);
    j->task = xstrdup(taskedit.p);
    j->o.max_steps = max_steps_setting;
    j->o.allow_write = allow_write;
    j->o.allow_command = allow_cmd;
    j->o.compress = 1;   /* summarize the older steps when the log gets long */
    j->o.max_tokens = maxtok_setting;
    j->o.temp = temp_setting;
    j->o.top_p = topp_setting;
    j->o.greedy = greedy;
    j->o.n_ctx = session_ctx(S);
    j->o.approve = ask_before;
    j->o.mem = &memory;

    for (int i = 0; i < n_steps; i++) {
        free(steps[i].title); free(steps[i].text); free(steps[i].tool);
        free(steps[i].args); free(steps[i].result);
    }
    n_steps = 0;
    free(agent_final);
    agent_final = NULL;
    agent_has_stats = 0;
    memset(&agent_stats, 0, sizeof agent_stats);
    scroll_y = 0;

    pthread_t th;
    busy = 1;
    agent_cancel = 0;
    snprintf(status_line, sizeof status_line, "agent started");
    if (pthread_create(&th, NULL, agent_thread, j) != 0) {
        busy = 0;
        set_toast("cannot start the agent thread");
        free(j->task);
        free(j);
        return;
    }
    pthread_detach(th);
    U.dirty = 1;
}

static void do_stop(void)
{
    agent_cancel = 1;
    /* a thread that waits for approval must not wait for ever */
    pthread_mutex_lock(&appr_mu);
    appr_answered = 1;
    appr_allow = 0;
    pthread_cond_broadcast(&appr_cv);
    pthread_mutex_unlock(&appr_mu);
    if (S) session_cancel(S);
    set_toast("stopping after this token");
}

static void do_load(void)
{
    if (busy || loading || n_models == 0) return;
    char path[PATHBUF];
    snprintf(path, sizeof path, "%.4000s/%.200s", models_dir, models[model_sel].name);
    load_job *j = xalloc(sizeof *j);
    j->path = xstrdup(path);
    pthread_t th;
    loading = 1;
    snprintf(status_line, sizeof status_line, "opening %s", models[model_sel].name);
    if (pthread_create(&th, NULL, load_thread, j) != 0) {
        loading = 0;
        set_toast("cannot start the load thread");
        free(j->path);
        free(j);
        return;
    }
    pthread_detach(th);
    U.dirty = 1;
}

static void do_unload(void)
{
    if (busy || loading) return;
    if (S) { session_close(S); S = NULL; }
    model_loaded = -1;
    snprintf(status_line, sizeof status_line, "no model loaded");
    set_toast("model unloaded");
    U.dirty = 1;
}

static void note_token(void)
{
    static double last = 0;
    double t = now_ms();
    if (last > 0 && t - last > 0) {
        double inst = 1000.0 / (t - last);
        if (inst > 60) inst = 60;
        tok_rate = tok_rate > 0 ? tok_rate * 0.8 + inst * 0.2 : inst;
        if (n_rate < 120) rate_hist[n_rate++] = inst;
        else { memmove(rate_hist, rate_hist + 1, sizeof(double) * 119); rate_hist[119] = inst; }
    }
    last = t;
}

/* --- events from the workers ----------------------------------------------- */

static void handle_event(event *e)
{
    switch (e->type) {
    case EV_TOKEN:
        if (n_chats == 0 || chats[n_chats - 1].role != ROLE_ASSISTANT)
            chat_add(ROLE_ASSISTANT, "");
        chats[n_chats - 1].streaming = 1;
        chat_append(e->s1 ? e->s1 : "");
        note_token();
        break;
    case EV_STATUS:
        if (e->s1 && *e->s1) snprintf(status_line, sizeof status_line, "%s", e->s1);
        break;
    case EV_STEP: {
        if (n_steps < 16 && (n_steps == 0 || steps[n_steps - 1].has_tool)) {
            astep *s = &steps[n_steps++];
            memset(s, 0, sizeof *s);
            char buf[64];
            snprintf(buf, sizeof buf, "Step %d", e->a);
            s->title = xstrdup(buf);
            s->max = e->b;
            s->text = xstrdup("");
        } else if (n_steps > 0) {
            char buf[64];
            snprintf(buf, sizeof buf, "Step %d", e->a);
            free(steps[n_steps - 1].title);
            steps[n_steps - 1].title = xstrdup(buf);
            steps[n_steps - 1].max = e->b;
        }
        snprintf(status_line, sizeof status_line, "agent step %d/%d", e->a, e->b);
        break;
    }
    case EV_TOOL:
        if (n_steps == 0) break;
        free(steps[n_steps - 1].tool);
        free(steps[n_steps - 1].args);
        steps[n_steps - 1].tool = xstrdup(e->s1 ? e->s1 : "");
        steps[n_steps - 1].args = xstrdup(e->s2 ? e->s2 : "");
        steps[n_steps - 1].has_tool = 1;
        break;
    case EV_RESULT:
        if (n_steps == 0) break;
        free(steps[n_steps - 1].result);
        steps[n_steps - 1].result = xstrdup(e->s2 ? e->s2 : "");
        steps[n_steps - 1].ok = e->ok;
        steps[n_steps - 1].has_result = 1;
        break;
    case EV_APPROVE:
        U.dirty = 1;      /* the modal comes from draw(), so nothing else to do */
        break;
    case EV_ATEXT:
        note_token();
        if (n_steps > 0 && e->s1) {
            astep *s = &steps[n_steps - 1];
            size_t a = s->text ? strlen(s->text) : 0, b = strlen(e->s1);
            char *p = realloc(s->text, a + b + 1);
            if (p) {
                memcpy(p + a, e->s1, b + 1);
                s->text = p;
            }
        }
        break;
    case EV_DONE:
        if (n_chats > 0 && chats[n_chats - 1].role == ROLE_ASSISTANT) {
            chats[n_chats - 1].streaming = 0;
            chats[n_chats - 1].has_stats = 1;
            chats[n_chats - 1].st = e->st;
            if (e->s1 && *e->s1 && strlen(e->s1) > strlen(chats[n_chats - 1].text))
                chat_append("");   /* the stream already has the text */
        }
        if (tab == 1) {
            free(agent_final);
            agent_final = xstrdup(e->s1 ? e->s1 : "");
            agent_stats = e->st;
            agent_has_stats = 1;
        }
        busy = 0;
        tok_rate = 0;
        snprintf(status_line, sizeof status_line, e->a == -3 ? "stopped" : "ready");
        set_toast(e->a == -3 ? "stopped" : "done");
        break;
    case EV_ERROR:
        busy = 0;
        tok_rate = 0;
        snprintf(status_line, sizeof status_line, "error");
        set_toast(e->s1 ? e->s1 : "error");
        break;
    case EV_LOADED:
        loading = 0;
        if (e->ok) {
            model_loaded = model_sel;
            snprintf(status_line, sizeof status_line, "ready");
            if (e->s2) set_toast(e->s2);
            else if (image_path[0]) set_toast("model and image ready");
            else set_toast("model loaded");
        } else {
            snprintf(status_line, sizeof status_line, "load failed");
            set_toast(e->s1 ? e->s1 : "load failed");
        }
        break;
    default: break;
    }
    U.dirty = 1;
}

/* --- layout and draw ------------------------------------------------------- */

#define TOP_H 56
#define LEFT_W 296
#define RIGHT_W 312


static void draw_topbar(ui *u)
{
    fill(u, 0, 0, u->W, TOP_H, u->c.panel);
    hline(u, 0, TOP_H - 1, u->W, u->c.line);

    /* logo */
    panel(u, 16, 14, 28, 28, u->c.accent, 8);
    text(u, 22, 33, "AH", u->c.white, 1, 0);

    text(u, 56, 27, "PROTEUS", u->c.text, 1, 0);
    text(u, 56, 43, "native engine \xC2\xB7 streaming weights \xC2\xB7 no inference engine",
         u->c.dim2, 0, 1);

    int bx = u->W - 16;
    /* stop */
    bx -= 84;
    button(u, ID_STOP, bx, 14, 84, 28, "Stop", 0, !busy);
    /* rate */
    bx -= 96;
    if (tok_rate > 0) {
        char r[32];
        snprintf(r, sizeof r, "%.1f/s", tok_rate);
        text(u, bx, 33, r, u->c.ok, 1, 0);
    } else {
        text(u, bx, 33, "\xE2\x80\x94", u->c.dim2, 1, 0);
    }
    /* status pill */
    bx -= 190;
    panel(u, bx, 14, 182, 28, u->c.panel2, 14);
    fill(u, bx + 12, 24, 8, 8, drop_warned ? u->c.err
             : loading ? u->c.warn : busy ? u->c.accent : S ? u->c.ok : u->c.dim2);
    /* a lost hit box means a dead control, so the pill says so in red */
    text_ell(u, bx + 26, 33, 148, drop_warned ? "hit boxes lost" : status_line,
             drop_warned ? u->c.err : u->c.dim, 0, 1);
    /* model name */
    bx -= 220;
    text_ell(u, bx, 33, 210, S ? base_name(session_model(S)) : (n_models ? models[model_sel].name : "no models"),
             u->c.text, 0, 1);
}

static void draw_left(ui *u)
{
    int x = 12, w = LEFT_W - 24, y = TOP_H + 16;
    fill(u, 0, TOP_H, LEFT_W, u->H - TOP_H, u->c.bg);
    vline(u, LEFT_W - 1, TOP_H, u->H - TOP_H, u->c.line);

    text(u, x, y + 10, "PROJECT", u->c.dim2, 1, 1);
    y += 20;
    {
        int hh = 46;
        panel(u, x, y, w, hh, u->c.panel2, 6);
        outline(u, x, y, w, hh, hover_id == ID_PROJECT ? u->c.accent : u->c.line);
        fill(u, x + 10, y + 16, 12, 10, u->c.accent);
        fill(u, x + 10, y + 13, 6, 4, u->c.accent);
        text_ell(u, x + 30, y + 18, w - 76, base_name(proj_dir), u->c.text, 1, 1);
        text_ell(u, x + 30, y + 34, w - 76, proj_dir, u->c.dim2, 0, 1);
        text(u, x + w - 40, y + 18, "open", u->c.dim, 0, 1);
        hit_add(ID_PROJECT, x, y, w, hh);
        y += hh + 16;
    }

    text(u, x, y + 10, "MODEL", u->c.dim2, 1, 1);
    y += 22;
    for (int i = 0; i < n_models && i < 6; i++) {
        int sel = i == model_sel;
        int row_h = 34;
        panel(u, x, y, w, row_h - 2, sel ? u->c.panel2 : u->c.bg, 6);
        if (sel) outline(u, x, y, w, row_h - 2, u->c.accent);
        text_ell(u, x + 10, y + 14, w - 90, models[i].name, sel ? u->c.text : u->c.dim, 0, 1);
        char sz[32];
        snprintf(sz, sizeof sz, "%.0f MiB", models[i].mib);
        text(u, x + w - 8 - text_w(u, sz, 0, 1), y + 14, sz, u->c.dim2, 0, 1);
        if (i == model_loaded) {
            fill(u, x + 10, y + 22, 6, 6, u->c.ok);
            text(u, x + 22, y + 28, "loaded", u->c.ok, 0, 1);
        }
        hit_add(ID_MODEL0 + i, x, y, w, row_h - 2);
        y += row_h;
    }
    y += 4;
    int bw = (w - 8) / 2;
    button(u, ID_LOAD, x, y, bw, 30, loading ? "Opening..." : "Load", 1, busy || loading || !n_models);
    button(u, ID_UNLOAD, x + bw + 8, y, bw, 30, "Unload", 0, busy || !S);
    y += 44;

    text(u, x, y + 10, "SAMPLING", u->c.dim2, 1, 1);
    y += 22;
    slider(u, ID_TEMP, x, y, w, &temp_setting, 0.0f, 1.5f, "temperature");
    y += 30;
    slider(u, ID_TOPP, x, y, w, &topp_setting, 0.05f, 1.0f, "top-p");
    y += 34;
    {
        char buf[32];
        snprintf(buf, sizeof buf, "%d", maxtok_setting);
        stepper(u, ID_TOK_M, ID_TOK_P, x, y, w, "max tokens", buf);
        y += 30;
    }
    checkbox(u, ID_GREEDY, x, y, "greedy (temperature 0)", &greedy);
    y += 32;

    /* Two checkboxes instead of one button, and no caption line above them: the
     * labels say what they are, and the room keeps the ENGINE facts inside the
     * panel at the smallest window height. */
    text(u, x, y + 10, "AGENT", u->c.dim2, 1, 1);
    y += 24;
    checkbox(u, ID_WRITE, x, y, "write files", &allow_write);
    y += 24;
    checkbox(u, ID_CMDS, x, y, "run commands", &allow_cmd);
    y += 24;
    checkbox(u, ID_ASK, x, y, "ask first", &ask_before);
    y += 26;
    {
        char buf[16];
        snprintf(buf, sizeof buf, "%d", max_steps_setting);
        stepper(u, ID_STEPS_M, ID_STEPS_P, x, y, w, "max steps", buf);
        y += 26;
    }

    text(u, x, y + 10, "SYSTEM PROMPT", u->c.dim2, 1, 1);
    y += 20;
    /* three lines of the default prompt fit the box: 6 px of pad, 3 x 18, and
     * room under the last descender */
    field(u, &sysedit, ID_SYSTEM, x, y, w, 62,
          "you are a careful coding agent in this project", 1, focus == 2);
    y += 68;

    /* engine facts */
    text(u, x, y + 10, "ENGINE", u->c.dim2, 1, 1);
    y += 20;
    char buf[128];
    snprintf(buf, sizeof buf, "backend %s", S ? session_backend(S) : "\xE2\x80\x94");
    text(u, x, y + 12, buf, u->c.dim, 0, 1);
    snprintf(buf, sizeof buf, "context %d", S ? session_ctx(S) : 0);
    text(u, x, y + 28, buf, u->c.dim, 0, 1);
    if (S && session_threads(S) > 0)
        snprintf(buf, sizeof buf, "threads %d", session_threads(S));
    else
        snprintf(buf, sizeof buf, "threads auto");
    text(u, x, y + 44, buf, u->c.dim, 0, 1);
    snprintf(buf, sizeof buf, "rss %.0f MiB", (double)mh_rss_bytes() / 1048576.0);
    text(u, x, y + 60, buf, u->c.dim, 0, 1);
}

/* a stat bar: label, value, a filled track */
static void stat_bar(ui *u, int x, int y, int w, const char *label, const char *value,
                     float frac, unsigned long colr)
{
    text(u, x, y + 10, label, u->c.dim2, 0, 1);
    int vw = text_w(u, value, 0, 1);
    text(u, x + w - vw, y + 10, value, u->c.text, 0, 1);
    fill(u, x, y + 16, w, 3, u->c.line);
    if (frac > 1) frac = 1;
    fill(u, x, y + 16, (int)((float)w * frac), 3, colr);
}

static void draw_right(ui *u)
{
    int x = u->W - RIGHT_W + 14, w = RIGHT_W - 28;
    int y = TOP_H + 16;
    fill(u, u->W - RIGHT_W, TOP_H, RIGHT_W, u->H - TOP_H, u->c.bg);
    vline(u, u->W - RIGHT_W, TOP_H, u->H - TOP_H, u->c.line);

    text(u, x, y + 10, "LIVE", u->c.dim2, 1, 1);
    y += 24;
    char big[32];
    snprintf(big, sizeof big, "%.1f", tok_rate);
    XFontStruct *f = font_of(u, 1, 0);
    (void)f;
    text(u, x, y + 28, big, u->c.ok, 1, 0);
    text(u, x + text_w(u, big, 1, 0) + 6, y + 28, "tok/s", u->c.dim, 0, 1);
    y += 40;

    /* sparkline */
    int sh = 54;
    panel(u, x, y, w, sh, u->c.panel, 6);
    if (n_rate > 1) {
        double mx = 1;
        for (int i = 0; i < n_rate; i++) if (rate_hist[i] > mx) mx = rate_hist[i];
        for (int i = 1; i < n_rate; i++) {
            int x0 = x + 4 + (w - 8) * (i - 1) / (n_rate > 1 ? n_rate - 1 : 1);
            int x1 = x + 4 + (w - 8) * i / (n_rate > 1 ? n_rate - 1 : 1);
            int y0 = y + sh - 4 - (int)((sh - 8) * rate_hist[i - 1] / mx);
            int y1 = y + sh - 4 - (int)((sh - 8) * rate_hist[i] / mx);
            col(u, u->c.accent);
            XDrawLine(u->dpy, u->back, u->gc, x0, y0, x1, y1);
        }
    } else {
        text(u, x + 10, y + sh / 2 + 4, "waiting for tokens", u->c.dim2, 0, 1);
    }
    y += sh + 16;

    const chatmsg *last = n_chats ? &chats[n_chats - 1] : NULL;
    if (last && !last->has_stats) last = NULL;
    const mh_stats *st = tab == 1 ? (agent_has_stats ? &agent_stats : NULL)
                                  : (last ? &last->st : NULL);
    char b[64];

    text(u, x, y + 10, "LAST TURN", u->c.dim2, 1, 1);
    y += 22;
    snprintf(b, sizeof b, "%d", st ? st->n_tokens : 0);
    stat_bar(u, x, y, w, "tokens", b, st ? (float)st->n_tokens / 512.0f : 0, u->c.accent);
    y += 24;
    snprintf(b, sizeof b, "%.2f s", st ? st->prefill_s : 0.0);
    stat_bar(u, x, y, w, "prefill", b, st ? (float)(st->prefill_s / 20.0) : 0, u->c.accent2);
    y += 24;
    if (st) {
        double tot = st->kernel_s + st->wait_s;
        float kf = tot > 0 ? (float)(st->kernel_s / tot) : 0;
        snprintf(b, sizeof b, "%.1f / %.1f s", st->kernel_s, st->wait_s);
        stat_bar(u, x, y, w, "kernel / disk wait", b, kf, u->c.ok);
        y += 24;
        snprintf(b, sizeof b, "%.2f GiB", st->disk_gib);
        stat_bar(u, x, y, w, "weights read", b, (float)(st->disk_gib / 9.0), u->c.warn);
        y += 24;
    }
    snprintf(b, sizeof b, "%.0f MiB", (double)mh_rss_bytes() / 1048576.0);
    stat_bar(u, x, y, w, "rss", b, (float)((double)mh_rss_bytes() / (15.3 * 1073741824.0)), u->c.dim2);
    y += 34;

    text(u, x, y + 10, "TOOLS", u->c.dim2, 1, 1);
    y += 22;
    int any = 0;
    for (int i = 0; i < n_steps; i++) {
        if (!steps[i].has_tool) continue;
        any = 1;
        fill(u, x, y + 4, 6, 6, steps[i].has_result ? (steps[i].ok ? u->c.ok : u->c.err) : u->c.warn);
        text_ell(u, x + 14, y + 11, w - 20, steps[i].tool ? steps[i].tool : "", u->c.dim, 0, 1);
        y += 18;
        if (y > u->H - 60) break;
    }
    if (!any) text(u, x, y + 10, "none yet", u->c.dim2, 0, 1);
}

static void draw_chat(ui *u, int x, int y, int w, int h)
{
    int pad = 14;
    int bw = (int)((double)w * 0.84);
    int textw = bw - 20;
    int total = 0;
    for (int i = 0; i < n_chats; i++) {
        const char *t = chats[i].text ? chats[i].text : "";
        int th;
        if (chats[i].role == ROLE_ASSISTANT) {
            th = draw_markdown(u, 0, 0, textw, t, u->c.text, 1) + 34;
            if (chats[i].has_stats) th += 24;
        } else {
            th = draw_para(u, 0, 0, textw, t, u->c.text, 0, 0, 1) + 22;
        }
        total += th + 10;
    }
    scroll_max = total > h ? (double)(total - h) : 0.0;
    if (scroll_y > scroll_max) scroll_y = scroll_max;
    if (scroll_y < 0) scroll_y = 0;

    XRectangle clip = { (short)x, (short)y, (unsigned short)w, (unsigned short)h };
    XSetClipRectangles(u->dpy, u->gc, 0, 0, &clip, 1, Unsorted);

    int cy = y + 8 - (int)scroll_y;
    for (int i = 0; i < n_chats; i++) {
        const char *t = chats[i].text ? chats[i].text : "";
        int bubble_w = bw;
        int bx = chats[i].role == ROLE_USER ? x + w - pad - bubble_w : x + pad;
        if (chats[i].role == ROLE_ASSISTANT) {
            int th = draw_markdown(u, 0, 0, textw, t, u->c.text, 1) + 34;
            if (chats[i].has_stats) th += 24;
            if (cy + th > y - 40 && cy < y + h + 40) {
                panel(u, bx, cy, bubble_w, th, u->c.panel, 8);
                text(u, bx + 12, cy + 19, "assistant", u->c.dim2, 1, 1);
                draw_markdown(u, bx + 10, cy + 26, textw, t, u->c.text, 0);
                if (chats[i].has_stats) {
                    const mh_stats *s = &chats[i].st;
                    char sb[160];
                    snprintf(sb, sizeof sb,
                             "%.1f tok/s  \xC2\xB7  %d tokens  \xC2\xB7  prefill %.2f s  \xC2\xB7  %.2f GiB read",
                             s->tok_s, s->n_tokens, s->prefill_s, s->disk_gib);
                    text(u, bx + 12, cy + th - 10, sb, u->c.dim2, 0, 1);
                }
                if (chats[i].streaming)
                    fill(u, bx + 12, cy + th - 16, 8, 10, u->c.accent);
            }
            cy += th + 10;
        } else {
            int th = draw_para(u, 0, 0, textw, t, u->c.text, 0, 0, 1) + 22;
            if (cy + th > y - 40 && cy < y + h + 40) {
                panel(u, bx, cy, bubble_w, th, u->c.user, 8);
                draw_para(u, bx + 10, cy + 8, textw, t, u->c.text, 0, 0, 0);
            }
            cy += th + 10;
        }
    }
    XSetClipMask(u->dpy, u->gc, None);

    if (n_chats == 0) {
        const char *hint = S ? "No turns yet. Write below and press Send."
                              : "No model yet. Pick one on the left and press Load.";
        text(u, x + (w - text_w(u, hint, 0, 0)) / 2, y + h / 2, hint, u->c.dim2, 0, 0);
        const char *hint2 = "Ctrl+Enter sends, Shift+Enter makes a new line, Esc stops a run.";
        int w2 = text_w(u, hint2, 0, 1);
        text(u, x + (w - w2) / 2, y + h / 2 + 22, hint2, u->c.dim2, 0, 1);
    }
}

static int step_height(ui *u, astep *s, int textw)
{
    int th = draw_para(u, 0, 0, textw, s->text ? s->text : "", u->c.text, 0, 0, 1);
    if (th < LINE_H * 2) th = LINE_H * 2;
    int hh = th + 44;
    if (s->has_tool) hh += 34;
    if (s->has_result) hh += 60;
    return hh;
}

static void draw_agent(ui *u, int x, int y, int w, int h)
{
    XRectangle clip = { (short)x, (short)y, (unsigned short)w, (unsigned short)h };
    XSetClipRectangles(u->dpy, u->gc, 0, 0, &clip, 1, Unsorted);

    int bw = w - 40;
    int textw = bw - 24;
    int total = 0;
    for (int i = 0; i < n_steps; i++) total += step_height(u, &steps[i], textw) + 14;
    int final_h = 0;
    if (agent_final) {
        final_h = draw_para(u, 0, 0, textw, agent_final, u->c.text, 0, 0, 1);
        if (final_h < LINE_H) final_h = LINE_H;
        total += final_h + 44;
    }
    scroll_max = total > h ? (double)(total - h) : 0.0;
    if (scroll_y > scroll_max) scroll_y = scroll_max;
    if (scroll_y < 0) scroll_y = 0;

    int cy = y - (int)scroll_y + 8;
    for (int i = 0; i < n_steps; i++) {
        astep *s = &steps[i];
        int hh = step_height(u, s, textw);
        int th = hh - 44 - (s->has_tool ? 34 : 0) - (s->has_result ? 60 : 0);
        if (cy + hh > y - 60 && cy < y + h + 60) {
            fill(u, x + 18, cy + 18, 2, hh - 10, u->c.accent);
            fill(u, x + 13, cy + 10, 12, 12, u->c.accent);
            panel(u, x + 34, cy, bw, hh, u->c.panel, 8);
            char head[64];
            snprintf(head, sizeof head, "%s of %d", s->title ? s->title : "Step", s->max);
            text(u, x + 46, cy + 20, head, u->c.accent, 1, 1);
            draw_para(u, x + 46, cy + 28, textw, s->text ? s->text : "", u->c.text, 0, 0, 0);
            int yy = cy + 28 + th + 4;
            if (s->has_tool) {
                panel(u, x + 46, yy, bw - 24, 28, u->c.code, 6);
                text_ell(u, x + 54, yy + 18, bw - 40, s->tool ? s->tool : "", u->c.warn, 1, 1);
                text_ell(u, x + 54 + 110, yy + 18, bw - 170, s->args ? s->args : "", u->c.dim, 0, 1);
                yy += 34;
            }
            if (s->has_result) {
                panel(u, x + 46, yy, bw - 24, 54, u->c.code, 6);
                fill(u, x + 54, yy + 8, 6, 6, s->ok ? u->c.ok : u->c.err);
                text(u, x + 68, yy + 13, s->ok ? "result" : "refused / failed", u->c.dim2, 0, 1);
                char first[256];
                int n = 0;
                for (const char *p = s->result ? s->result : ""; *p && *p != '\n' && n < 200; p++) first[n++] = *p;
                first[n] = 0;
                text_ell(u, x + 68, yy + 30, bw - 60, first, u->c.text, 0, 1);
                text_ell(u, x + 68, yy + 46, bw - 60,
                         s->result && strlen(s->result) > 200 ? "(first line only, see the log)" : "", u->c.dim2, 0, 1);
            }
        }
        cy += hh + 14;
    }
    if (agent_final) {
        int ph = final_h + 44;
        panel(u, x + 34, cy, bw, ph, u->c.panel2, 8);
        text(u, x + 46, cy + 20, "ANSWER", u->c.ok, 1, 1);
        if (*agent_final)
            draw_para(u, x + 46, cy + 28, textw, agent_final, u->c.text, 0, 0, 0);
        else
            text(u, x + 46, cy + 28 + 14, "(the model gave no answer text)", u->c.dim2, 0, 1);
    }
    XSetClipMask(u->dpy, u->gc, None);

    if (n_steps == 0 && !agent_final) {
        const char *hint = "Describe a task. The model can read files and list directories.";
        text(u, x + (w - text_w(u, hint, 0, 0)) / 2, y + h / 2, hint, u->c.dim2, 0, 0);
        const char *hint2 = "Read only by default: turn on tool access for writes and commands.";
        int w2 = text_w(u, hint2, 0, 1);
        text(u, x + (w - w2) / 2, y + h / 2 + 22, hint2, u->c.dim2, 0, 1);
    }
}

static void draw_composer(ui *u, int x, int y, int w, int h)
{
    if (tab == 0) {
        field(u, &composer, ID_COMPOSER, x, y, w - 96, h,
              "Message the model\xE2\x80\xA6  (Ctrl+Enter sends)", 1, focus == 1);
        button(u, ID_SEND, x + w - 88, y + h - 34, 88, 30, "Send", 1, busy || !S);
        button(u, ID_CLEAR, x + w - 88, y, 88, 26, "Clear", 0, busy || n_chats == 0);
    } else {
        field(u, &taskedit, ID_TASK, x, y, w - 96, h,
              "Task for the agent\xE2\x80\xA6  e.g. find where the tile is selected and explain it",
              1, focus == 3);
        button(u, ID_START, x + w - 88, y + h - 34, 88, 30, "Start", 1, busy || !S);
        button(u, ID_EXPORT, x + w - 88, y, 88, 26, "Export", 0, n_chats == 0);
    }
}

/* The text under the question, as a person reads it: a '\n' starts a new line,
 * a line breaks at the last space that fits, and a word wider than the box is
 * cut at the edge. The font is fixed width, so a line is a count of characters.
 * Only the window [skip, skip + room) is drawn. Returns the line count. */
static int wrap_words(ui *u, int x, int y, int w, int lh, const char *s, int skip, int room,
                      unsigned long colr)
{
    XFontStruct *f = font_of(u, 0, 0);
    const int cw = f->max_bounds.width > 0 ? f->max_bounds.width : 8;
    int per = w / cw;
    if (per < 8) per = 8;
    int total = 0, drawn = 0;
    const char *p = s ? s : "";
    while (*p) {
        /* the longest piece of this line that fits, in characters, not bytes */
        size_t nb = 0;
        int ncp = 0;
        while (p[nb] && p[nb] != '\n' && ncp < per) {
            int cp;
            nb += (size_t)u8_next(p + nb, &cp);
            ncp++;
        }
        if (p[nb] && p[nb] != '\n') {
            size_t sp = 0;
            for (size_t k = 0; k < nb; k++) if (p[k] == ' ') sp = k;
            if (sp > 0) nb = sp;   /* break at the last space, not in a word */
        }
        if (nb == 0 && *p != '\n') break;   /* a byte that is not text: stop */
        if (total >= skip && drawn < room) {
            char line[1024];
            size_t k = nb < sizeof line - 1 ? nb : sizeof line - 1;
            memcpy(line, p, k);
            line[k] = 0;
            text(u, x, y + drawn * lh, line, colr, 0, 0);
            drawn++;
        }
        total++;
        p += nb;
        if (*p == ' ' || *p == '\n') p++;
    }
    return total;
}

/* The question: what the call would do, and two answers. It is drawn after
 * everything else, so its two buttons take the click first. */
static void draw_approve(ui *u)
{
    if (!appr_pending()) return;
    pthread_mutex_lock(&appr_mu);
    char *what = xstrdup(appr_what ? appr_what : "");
    pthread_mutex_unlock(&appr_mu);

    /* as big as the window allows: the whole command and the whole preview are
     * there to be read, and the scroll keeps the two answers in reach */
    const int w = u->W - 80 < 900 ? u->W - 80 : 900;
    const int h = u->H - 80 < 620 ? u->H - 80 : 620;
    int x = (u->W - w) / 2, y = (u->H - h) / 2;
    const int lh = 18;
    panel(u, x, y, w, h, u->c.panel2, 12);
    outline(u, x, y, w, h, u->c.accent);
    text(u, x + 22, y + 30, "The agent wants to change something", u->c.text, 1, 0);
    text(u, x + 22, y + 52, "Read it all. Nothing happens until you allow it.",
         u->c.dim, 0, 0);

    const int ty = y + 80;
    int room = (y + h - 92 - ty) / lh;
    if (room < 1) room = 1;
    /* count the lines first, so the window can never sit scrolled past the end
     * of the text: a short question after a long one starts at its own top */
    appr_total = wrap_words(u, x + 22, ty, w - 44, lh, what, 0, 0, u->c.text);
    appr_room = room;
    if (appr_scroll > appr_total - room) appr_scroll = appr_total - room;
    if (appr_scroll < 0) appr_scroll = 0;
    wrap_words(u, x + 22, ty, w - 44, lh, what, appr_scroll, room, u->c.text);
    if (appr_total > room) {
        char hint[128];
        snprintf(hint, sizeof hint, "line %d of %d  -  wheel or Up/Down to scroll",
                 appr_scroll + 1, appr_total);
        text(u, x + 22, y + h - 84, hint, u->c.dim2, 0, 1);
    }
    button(u, ID_APPROVE_YES, x + w - 316, y + h - 56, 130, 34, "Allow once", 1, 0);
    button(u, ID_APPROVE_NO, x + w - 172, y + h - 56, 146, 34, "Refuse", 0, 0);
    free(what);
}

static void draw_picker(ui *u)
{
    const int W = 700, H = 470;
    int x = (u->W - W) / 2, y = (u->H - H) / 2;
    fill(u, x + 8, y + 10, W, H, u->c.black);
    panel(u, x, y, W, H, u->c.panel, 10);
    outline(u, x, y, W, H, u->c.accent);

    text(u, x + 24, y + 30, "PROJECT FOLDER", u->c.dim2, 1, 1);
    text_ell(u, x + 24, y + 54, W - 130, pick_path, u->c.text, 0, 1);
    button(u, ID_PICK_CANCEL, x + W - 108, y + 18, 84, 30, "Close", 0, 0);
    hline(u, x + 20, y + 70, W - 40, u->c.line);

    int ly = y + 80, lh = H - 80 - 104;
    pick_area_x = x + 20;
    pick_area_y = ly;
    pick_area_w = W - 40;
    pick_area_h = lh;

    int rows = n_pick + (strcmp(pick_path, "/") != 0 ? 1 : 0);
    pick_scroll_max = rows * 26 > lh ? (double)(rows * 26 - lh) : 0.0;
    if (pick_scroll > pick_scroll_max) pick_scroll = pick_scroll_max;
    if (pick_scroll < 0) pick_scroll = 0;

    XRectangle clip = { (short)pick_area_x, (short)ly, (unsigned short)pick_area_w, (unsigned short)lh };
    XSetClipRectangles(u->dpy, u->gc, 0, 0, &clip, 1, Unsorted);
    int cy = ly - (int)pick_scroll;
    if (strcmp(pick_path, "/") != 0) {
        int sel = hover_id == ID_PICK_UP;
        panel(u, x + 24, cy, W - 48, 24, sel ? u->c.panel2 : u->c.bg, 4);
        text(u, x + 36, cy + 16, "..  (up one level)", sel ? u->c.text : u->c.dim, 0, 1);
        hit_add(ID_PICK_UP, x + 24, cy, W - 48, 24);
        cy += 26;
    }
    for (int i = 0; i < n_pick; i++) {
        int sel = hover_id == ID_PICK_ROW0 + i;
        panel(u, x + 24, cy, W - 48, 24, sel ? u->c.panel2 : u->c.bg, 4);
        fill(u, x + 36, cy + 8, 10, 8, u->c.accent2);
        fill(u, x + 36, cy + 6, 5, 3, u->c.accent2);
        text_ell(u, x + 54, cy + 16, W - 120, pick_names[i], sel ? u->c.text : u->c.dim, 0, 1);
        hit_add(ID_PICK_ROW0 + i, x + 24, cy, W - 48, 24);
        cy += 26;
    }
    XSetClipMask(u->dpy, u->gc, None);
    if (n_pick == 0 && strcmp(pick_path, "/") == 0)
        text(u, x + 34, ly + 22, "no subfolders here", u->c.dim2, 0, 1);

    int by = y + H - 96;
    hline(u, x + 20, by, W - 40, u->c.line);
    field(u, &newdir_edit, ID_PICK_NAME, x + 24, by + 12, 250, 34,
          "new folder name", 0, focus == 4);
    button(u, ID_PICK_NEW, x + 284, by + 12, 110, 34, "Create", 0, newdir_edit.len == 0);
    button(u, ID_PICK_USE, x + W - 108, by + 12, 84, 34, "Use", 1, 0);
    text(u, x + 24, by + 68, "Click a folder to open it. Use takes the folder in the path.",
         u->c.dim2, 0, 1);
}

static void draw(ui *u)
{
    n_hits = 0;
    dropped_hits = 0;
    fill(u, 0, 0, u->W, u->H, u->c.bg);
    draw_topbar(u);
    draw_left(u);
    draw_right(u);

    int cx = LEFT_W + 1, cw = u->W - LEFT_W - RIGHT_W - 2;
    int ty = TOP_H + 12;

    /* tabs */
    int tabw = 92;
    for (int i = 0; i < 2; i++) {
        const char *lbl = i == 0 ? "Chat" : "Agent";
        int tx = cx + 14 + i * (tabw + 8);
        panel(u, tx, ty, tabw, 30, tab == i ? u->c.panel2 : u->c.bg, 6);
        if (tab == i) fill(u, tx, ty + 28, tabw, 2, u->c.accent);
        else outline(u, tx, ty, tabw, 30, u->c.line);
        int tw = text_w(u, lbl, 0, 0);
        text(u, tx + (tabw - tw) / 2, ty + 20, lbl, tab == i ? u->c.text : u->c.dim, 0, 0);
        hit_add(i == 0 ? ID_TAB_CHAT : ID_TAB_AGENT, tx, ty, tabw, 30);
    }
    char ctxbuf[64];
    snprintf(ctxbuf, sizeof ctxbuf, "%s", S ? session_arch(S) : "\xE2\x80\x94");
    text(u, cx + cw - 14 - text_w(u, ctxbuf, 0, 1), ty + 20, ctxbuf, u->c.dim2, 0, 1);

    int content_y = ty + 44;
    if (tab == 1) content_y = draw_memory_bar(u, cx + 14, ty + 38, cw - 28) + 10;
    int content_h = u->H - content_y - 118;
    scroll_area_x = cx + 8;
    scroll_area_y = content_y;
    scroll_area_w = cw - 16;
    scroll_area_h = content_h;
    if (tab == 0) draw_chat(u, scroll_area_x, content_y, cw - 24, content_h);
    else draw_agent(u, scroll_area_x, content_y, cw - 24, content_h);

    draw_composer(u, cx + 14, u->H - 108, cw - 28, 92);

    if (picker_open) draw_picker(u);
    if (appr_pending()) draw_approve(u);

    if (toast[0] && now_ms() < toast_until) {
        int tw = text_w(u, toast, 0, 0);
        panel(u, (u->W - tw) / 2 - 16, u->H - 40, tw + 32, 28, u->c.panel2, 8);
        outline(u, (u->W - tw) / 2 - 16, u->H - 40, tw + 32, 28, u->c.line);
        text(u, (u->W - tw) / 2, u->H - 21, toast, u->c.text, 0, 0);
    }

    /* one line per run of draws that lose a box, not one per frame */
    if (dropped_hits && !drop_warned) {
        drop_warned = 1;
        fprintf(stderr, "[gui] the hit box table is full: %d widget(s) have no box, "
                        "the first is id %d, so they take no clicks\n",
                dropped_hits, first_dropped_id);
    } else if (!dropped_hits) {
        drop_warned = 0;
    }
}


/* --- input ----------------------------------------------------------------- */

static void act(int id, int mx)
{
    switch (id) {
    case ID_LOAD: do_load(); break;
    case ID_UNLOAD: do_unload(); break;
    case ID_SEND: do_send(); break;
    case ID_START: do_start_agent(); break;
    case ID_STOP: do_stop(); break;
    case ID_CLEAR: chat_clear(); break;
    case ID_EXPORT: {
        FILE *f = fopen("transcript.md", "w");
        if (f) {
            for (int i = 0; i < n_chats; i++)
                fprintf(f, "## %s\n\n%s\n\n", chats[i].role == ROLE_USER ? "user" : "assistant",
                        chats[i].text);
            fclose(f);
            set_toast("wrote transcript.md");
        }
        break;
    }
    case ID_GREEDY: greedy = !greedy; settings_save(); U.dirty = 1; break;
    case ID_WRITE: allow_write = !allow_write; settings_save(); U.dirty = 1; break;
    case ID_CMDS: allow_cmd = !allow_cmd; settings_save(); U.dirty = 1; break;
    case ID_ASK: ask_before = !ask_before; settings_save(); U.dirty = 1; break;
    case ID_APPROVE_YES: appr_answer(1); break;
    case ID_APPROVE_NO: appr_answer(0); break;
    case ID_TOK_M: maxtok_setting = maxtok_setting > 32 ? maxtok_setting - 32 : 16; settings_save(); U.dirty = 1; break;
    case ID_TOK_P: maxtok_setting = maxtok_setting < 2048 ? maxtok_setting + 32 : 2048; settings_save(); U.dirty = 1; break;
    case ID_STEPS_M: max_steps_setting = max_steps_setting > 1 ? max_steps_setting - 1 : 1; settings_save(); U.dirty = 1; break;
    case ID_STEPS_P: max_steps_setting = max_steps_setting < 12 ? max_steps_setting + 1 : 12; settings_save(); U.dirty = 1; break;
    case ID_PROJECT:
        picker_open = 1;
        picker_for_vault = 0;
        snprintf(pick_path, sizeof pick_path, "%.4095s", proj_dir);
        pick_load();
        pick_scroll = 0;
        edit_set(&newdir_edit, "");
        focus = 4;   /* type a name straight away, Enter makes the folder */
        U.dirty = 1;
        break;
    case ID_PICK_CANCEL: picker_open = 0; picker_for_vault = 0; focus = 1; U.dirty = 1; break;
    case ID_MEM_ADD:
        picker_for_vault = 1;
        picker_open = 1;
        snprintf(pick_path, sizeof pick_path, "%.4095s", proj_dir);
        pick_load();
        pick_scroll = 0;
        edit_set(&newdir_edit, "");
        focus = 0;
        U.dirty = 1;
        break;
    case ID_PICK_USE:
        if (picker_for_vault) vault_add(pick_path);
        else project_set(pick_path);
        picker_for_vault = 0;
        picker_open = 0;
        focus = 1;
        U.dirty = 1;
        break;
    case ID_PICK_UP: {
        char up[PATHBUF];
        snprintf(up, sizeof up, "%.4000s/..", pick_path);
        pick_enter(up);
        break;
    }
    case ID_PICK_NEW: {
        char full[PATHBUF];
        snprintf(full, sizeof full, "%.4000s/%.200s", pick_path, newdir_edit.p);
        struct stat stbuf;
        if (stat(full, &stbuf) == 0 && S_ISDIR(stbuf.st_mode)) {
            pick_enter(full);
            set_toast("that folder is there; it is open now");
        } else if (mkdir(full, 0777) != 0) {
            set_toast("cannot make that folder");
        } else if (picker_for_vault) {
            /* a folder made here is the new vault, not the project */
            edit_set(&newdir_edit, "");
            vault_add(full);
            picker_for_vault = 0;
            picker_open = 0;
            focus = 1;
        } else {
            edit_set(&newdir_edit, "");
            project_set(full);
            picker_open = 0;
            focus = 1;
            set_toast("new project created");
        }
        U.dirty = 1;
        break;
    }
    case ID_TAB_CHAT: tab = 0; U.dirty = 1; break;
    case ID_TAB_AGENT: tab = 1; U.dirty = 1; break;
    case ID_TEMP: case ID_TOPP: {
        /* value from the track */
        for (int i = n_hits - 1; i >= 0; i--) {
            if (hits[i].id != id) continue;
            float t = (float)(mx - hits[i].x) / (float)hits[i].w;
            if (t < 0) t = 0;
            if (t > 1) t = 1;
            if (id == ID_TEMP) temp_setting = t * 1.5f;
            else topp_setting = 0.05f + t * 0.95f;
            settings_save();
            U.dirty = 1;
            break;
        }
        break;
    }
    default:
        if (id >= ID_MEM0 && id < ID_MEM0 + memory.n) {
            char msg[160];
            int i = id - ID_MEM0;
            snprintf(msg, sizeof msg, "vault %s removed; the folder is unchanged", memory.name[i]);
            memory_remove(&memory, i);
            settings_save();
            set_toast(msg);
            U.dirty = 1;
        } else if (id >= ID_MODEL0 && id < ID_MODEL0 + n_models) {
            model_sel = id - ID_MODEL0;
            settings_save();
            U.dirty = 1;
        }
        break;
    }
}

static void key_press(XKeyEvent *ke)
{
    char buf[64];
    KeySym ks = NoSymbol;
    int n = 0;
    if (U.xic) {
        Status st = 0;
        n = Xutf8LookupString(U.xic, ke, buf, sizeof buf - 1, &ks, &st);
        if (st == XLookupKeySym || st == XLookupBoth) { /* ks is set */ }
    }
    if (!U.xic || ks == NoSymbol) {
        n = XLookupString(ke, buf, sizeof buf - 1, &ks, NULL);
    }
    buf[n > 0 ? n : 0] = 0;

    if (appr_pending()) {
        /* Only Escape and the two buttons answer. A stray Enter is a common key
         * and must not write a file on its own. */
        if (ks == XK_Escape) appr_answer(0);
        else if (ks == XK_Up) appr_scroll_by(-1);
        else if (ks == XK_Down) appr_scroll_by(1);
        else if (ks == XK_Prior) appr_scroll_by(-appr_room);
        else if (ks == XK_Next) appr_scroll_by(appr_room);
        else if (ks == XK_Home) appr_scroll_by(-appr_total);
        else if (ks == XK_End) appr_scroll_by(appr_total);
        U.dirty = 1;
        return;   /* no typing while the question is up */
    }
    if (picker_open) {
        if (ks == XK_Escape) { picker_open = 0; picker_for_vault = 0; focus = 1; U.dirty = 1; return; }
        if (ks == XK_Return || ks == XK_KP_Enter) {
            if (focus == 4 && newdir_edit.len > 0) act(ID_PICK_NEW, 0);
            else act(ID_PICK_USE, 0);
            U.dirty = 1;
            return;
        }
        if (focus != 4) return;
    }

    if (ks == XK_Escape) { if (busy) do_stop(); focus = 0; U.dirty = 1; return; }
    if (ke->state & ControlMask) {
        if (ks == XK_1) { tab = 0; focus = 1; U.dirty = 1; return; }
        if (ks == XK_2) { tab = 1; focus = 3; U.dirty = 1; return; }
        if (ks == XK_o) { act(ID_PROJECT, 0); return; }
    }
    if (ks == XK_Return || ks == XK_KP_Enter) {
        if ((ke->state & ControlMask) && tab == 0) { do_send(); return; }
        if (tab == 1 && focus == 3) { do_start_agent(); return; }
        if (focus == 1 && (ke->state & ShiftMask)) { edit_insert(focus == 1 ? &composer : &sysedit, "\n", 1); U.dirty = 1; return; }
        if (tab == 0) { do_send(); return; }
        edit_insert(&taskedit, "\n", 1);
        U.dirty = 1;
        return;
    }
    edit *e = focus == 1 ? &composer : focus == 2 ? &sysedit
            : focus == 3 ? &taskedit : focus == 4 ? &newdir_edit : NULL;
    if (ks == XK_Tab) {
        focus = focus == 1 ? 2 : focus == 2 ? 3 : 1;
        U.dirty = 1;
        return;
    }
    if (!e) return;
    switch (ks) {
    case XK_BackSpace: edit_back(e); break;
    case XK_Delete:
        if (e->caret < e->len) {
            int fwd = 1;
            while (e->caret + fwd < e->len && ((unsigned char)e->p[e->caret + fwd] & 0xC0) == 0x80) fwd++;
            memmove(e->p + e->caret, e->p + e->caret + fwd, (size_t)(e->len - e->caret - fwd));
            e->len -= fwd;
            e->p[e->len] = 0;
        }
        break;
    case XK_Left:
        if (e->caret > 0) {
            e->caret--;
            while (e->caret > 0 && ((unsigned char)e->p[e->caret] & 0xC0) == 0x80) e->caret--;
        }
        break;
    case XK_Right:
        if (e->caret < e->len) {
            e->caret++;
            while (e->caret < e->len && ((unsigned char)e->p[e->caret] & 0xC0) == 0x80) e->caret++;
        }
        break;
    case XK_Home: e->caret = 0; break;
    case XK_End: e->caret = e->len; break;
    default:
        if (n > 0 && !(ke->state & ControlMask)) edit_insert(e, buf, n);
        break;
    }
    U.dirty = 1;
}

/* --- main loop ------------------------------------------------------------- */

static void ensure_back(ui *u)
{
    if (u->back) XFreePixmap(u->dpy, u->back);
    u->back = XCreatePixmap(u->dpy, u->win, (unsigned)u->W, (unsigned)u->H,
                            (unsigned)u->depth);
}

int gui_run(const char *model)
{
    memset(&U, 0, sizeof U);
    pthread_mutex_init(&Q.mu, NULL);
    if (pipe(q_pipe) != 0) { perror("pipe"); return 1; }
    fcntl(q_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(q_pipe[1], F_SETFL, O_NONBLOCK);

    U.dpy = XOpenDisplay(NULL);
    if (!U.dpy) {
        fprintf(stderr, "cannot open the X display (DISPLAY=%s)\n", getenv("DISPLAY") ? getenv("DISPLAY") : "");
        return 1;
    }
    U.scr = DefaultScreen(U.dpy);
    U.vis = DefaultVisual(U.dpy, U.scr);
    U.depth = DefaultDepth(U.dpy, U.scr);
    U.cmap = DefaultColormap(U.dpy, U.scr);
    U.W = 1440;
    U.H = 900;
    U.win = XCreateSimpleWindow(U.dpy, RootWindow(U.dpy, U.scr), 40, 40,
                                (unsigned)U.W, (unsigned)U.H, 0,
                                BlackPixel(U.dpy, U.scr), BlackPixel(U.dpy, U.scr));
    XStoreName(U.dpy, U.win, "Proteus");
    XSizeHints sh;
    memset(&sh, 0, sizeof sh);
    sh.flags = PMinSize;
    sh.min_width = 1180;
    sh.min_height = 720;
    XSetWMNormalHints(U.dpy, U.win, &sh);
    XSelectInput(U.dpy, U.win,
                 ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                 PointerMotionMask | StructureNotifyMask | FocusChangeMask);

    U.gc = XCreateGC(U.dpy, U.win, 0, NULL);
    XSetGraphicsExposures(U.dpy, U.gc, False);

    U.xim = XOpenIM(U.dpy, NULL, NULL, NULL);
    if (U.xim) U.xic = XCreateIC(U.xim, XNInputStyle, XIMPreeditNothing | XIMStatusNothing,
                                 XNClientWindow, U.win, XNFocusWindow, U.win, NULL);

    U.f15 = XLoadQueryFont(U.dpy, "-misc-fixed-medium-r-normal--15-140-75-75-c-90-iso10646-1");
    if (!U.f15) U.f15 = XLoadQueryFont(U.dpy, "9x15");
    if (!U.f15) U.f15 = XLoadQueryFont(U.dpy, "fixed");
    U.f13 = XLoadQueryFont(U.dpy, "-misc-fixed-medium-r-normal--13-120-75-75-c-70-iso10646-1");
    if (!U.f13) U.f13 = U.f15;
    U.fb15 = XLoadQueryFont(U.dpy, "-misc-fixed-bold-r-normal--15-140-75-75-c-90-iso10646-1");
    if (!U.fb15) U.fb15 = U.f15;
    if (!U.f15) { fprintf(stderr, "no usable X font\n"); return 1; }

    U.c.bg = rgb(&U, "#12141a");
    U.c.panel = rgb(&U, "#181b23");
    U.c.panel2 = rgb(&U, "#232834");
    U.c.line = rgb(&U, "#2b3140");
    U.c.text = rgb(&U, "#e7eaf2");
    U.c.dim = rgb(&U, "#a2aabd");
    U.c.dim2 = rgb(&U, "#6f7891");
    U.c.accent = rgb(&U, "#4f7dfa");
    U.c.accent2 = rgb(&U, "#6b93ff");
    U.c.ok = rgb(&U, "#38c977");
    U.c.warn = rgb(&U, "#f0b34a");
    U.c.err = rgb(&U, "#fb6a6a");
    U.c.user = rgb(&U, "#1e2a45");
    U.c.code = rgb(&U, "#0e1016");
    U.c.white = rgb(&U, "#ffffff");
    U.c.black = rgb(&U, "#000000");

    if (!getcwd(app_dir, sizeof app_dir)) snprintf(app_dir, sizeof app_dir, "%s", ".");
    snprintf(models_dir, sizeof models_dir, "%s/Models", app_dir);
    snprintf(proj_dir, sizeof proj_dir, "%.4095s", app_dir);

    edit_init(&composer, 1 << 16);
    edit_init(&sysedit, 1 << 13);
    edit_init(&taskedit, 1 << 16);
    edit_init(&newdir_edit, 2048);
    edit_set(&sysedit, mh_gui_default_system);

    scan_models();
    settings_load();
    if (want_project[0] && chdir(want_project) == 0)
        snprintf(proj_dir, sizeof proj_dir, "%.4095s", want_project);
    snprintf(status_line, sizeof status_line, "project %.100s", base_name(proj_dir));
    focus = 1;   /* the composer takes the keyboard straight away */

    XMapWindow(U.dpy, U.win);
    ensure_back(&U);
    U.dirty = 1;

    if (model) {
        /* try to open the file named on the command line */
        for (int i = 0; i < n_models; i++) {
            if (strcmp(models[i].name, base_name(model)) == 0) { model_sel = i; break; }
        }
        do_load();
    }

    int running = 1;
    double last_draw = 0;
    while (running) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ConnectionNumber(U.dpy), &rfds);
        FD_SET(q_pipe[0], &rfds);
        int maxfd = q_pipe[0] > ConnectionNumber(U.dpy) ? q_pipe[0] : ConnectionNumber(U.dpy);
        struct timeval tv = { 0, 16000 };
        int sel = select(maxfd + 1, &rfds, NULL, NULL, &tv);
        if (sel < 0 && errno != EINTR) break;

        while (XPending(U.dpy)) {
            XEvent ev;
            XNextEvent(U.dpy, &ev);
            switch (ev.type) {
            case Expose:
                if (ev.xexpose.count == 0) { U.dirty = 1; }
                break;
            case ConfigureNotify:
                if (ev.xconfigure.width != U.W || ev.xconfigure.height != U.H) {
                    U.W = ev.xconfigure.width;
                    U.H = ev.xconfigure.height;
                    ensure_back(&U);
                    U.dirty = 1;
                }
                break;
            case FocusIn: if (U.xic) XSetICFocus(U.xic); break;
            case FocusOut: if (U.xic) XUnsetICFocus(U.xic); break;
            case ButtonPress:
                if (ev.xbutton.button == Button4 || ev.xbutton.button == Button5) {
                    if (appr_pending()) {
                        appr_scroll_by(ev.xbutton.button == Button4 ? -3 : 3);
                        break;
                    }
                    if (picker_open) {
                        pick_scroll += (ev.xbutton.button == Button4 ? -52 : 52);
                        if (pick_scroll < 0) pick_scroll = 0;
                        if (pick_scroll > pick_scroll_max) pick_scroll = pick_scroll_max;
                        U.dirty = 1;
                        break;
                    }
                    if (ev.xbutton.x >= scroll_area_x && ev.xbutton.x < scroll_area_x + scroll_area_w &&
                        ev.xbutton.y >= scroll_area_y && ev.xbutton.y < scroll_area_y + scroll_area_h) {
                        scroll_y += (ev.xbutton.button == Button4 ? -48 : 48);
                        if (scroll_y < 0) scroll_y = 0;
                        if (scroll_y > scroll_max) scroll_y = scroll_max;
                        U.dirty = 1;
                    }
                    break;
                }
                active_id = hit_test(ev.xbutton.x, ev.xbutton.y);
                /* while a call waits for a yes, only the two answers act */
                if (appr_pending()) {
                    if (active_id == ID_APPROVE_YES || active_id == ID_APPROVE_NO)
                        act(active_id, ev.xbutton.x);
                    U.dirty = 1;
                    break;
                }
                if (picker_open) {
                    if (active_id == ID_PICK_NAME) {
                        focus = 4;
                    } else if (active_id == ID_PICK_UP) {
                        act(ID_PICK_UP, 0);
                    } else if (active_id >= ID_PICK_ROW0 && active_id < ID_PICK_ROW0 + n_pick) {
                        char full[PATHBUF];
                        snprintf(full, sizeof full, "%s/%s", pick_path, pick_names[active_id - ID_PICK_ROW0]);
                        pick_enter(full);
                    } else if (active_id != ID_NONE) {
                        act(active_id, ev.xbutton.x);
                    }
                    U.dirty = 1;
                    break;
                }
                /* A model row is ID_MODEL0 + i, and act() is the one place that
                 * reads it, so every row click goes there. */
                if (active_id == ID_TEMP || active_id == ID_TOPP) {
                    act(active_id, ev.xbutton.x);
                } else if (active_id == ID_COMPOSER || active_id == ID_SYSTEM ||
                           active_id == ID_TASK) {
                    focus = active_id == ID_COMPOSER ? 1 : active_id == ID_SYSTEM ? 2 : 3;
                    U.dirty = 1;
                } else if (active_id == ID_NONE) {
                    focus = 0;
                    U.dirty = 1;
                } else {
                    act(active_id, ev.xbutton.x);
                }
                break;
            case ButtonRelease:
                active_id = 0;
                U.dirty = 1;
                break;
            case MotionNotify:
                if (active_id == ID_TEMP || active_id == ID_TOPP) { act(active_id, ev.xmotion.x); break; }
                {
                    int h = hit_test(ev.xmotion.x, ev.xmotion.y);
                    if (h != hover_id) { hover_id = h; U.dirty = 1; }
                }
                break;
            case KeyPress:
                key_press(&ev.xkey);
                break;
            default: break;
            }
        }

        /* drain worker events */
        char drain[512];
        while (read(q_pipe[0], drain, sizeof drain) > 0) { }
        for (;;) {
            event e;
            int got = 0;
            pthread_mutex_lock(&Q.mu);
            if (Q.n > 0) { e = Q.v[0]; memmove(Q.v, Q.v + 1, sizeof(event) * (size_t)(Q.n - 1)); Q.n--; got = 1; }
            pthread_mutex_unlock(&Q.mu);
            if (!got) break;
            handle_event(&e);
            free(e.s1);
            free(e.s2);
        }

        double t = now_ms();
        if (U.dirty && t - last_draw > 33) {
            draw(&U);
            XCopyArea(U.dpy, U.back, U.win, U.gc, 0, 0, (unsigned)U.W, (unsigned)U.H, 0, 0);
            XFlush(U.dpy);
            last_draw = t;
            U.dirty = busy || loading || (toast[0] && t < toast_until);
        }
        /* the caret and the toast are time based */
        if (t - last_draw > 200) U.dirty = 1;
    }

    if (S) session_close(S);
    settings_save();
    XCloseDisplay(U.dpy);
    return 0;
}
