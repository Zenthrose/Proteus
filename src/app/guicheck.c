/* guicheck - the window's gui.conf, saved and loaded with no display.
 *
 * Three things broke here before and must not come back: a system prompt with a
 * newline in it (the rest of the prompt was read as keys), an old file with one
 * "tools" line (it must set both permissions), and a hand-edited value the
 * window cannot use (it froze the sender or emptied the reply).
 */
#include "app/guicheck.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "app/guisettings.h"

static int fails;

static void ck(const char *what, int good)
{
    printf("  gui settings: %s %s\n", good ? "ok  " : "FAIL", what);
    if (!good) fails++;
}

static void ck_int(const char *what, int got, int want)
{
    char label[160];
    snprintf(label, sizeof label, "%s (%d)", what, got);
    ck(label, got == want);
}

static void ck_text(const char *what, const char *got, const char *want)
{
    if (strcmp(got ? got : "(null)", want ? want : "(null)") == 0) {
        ck(what, 1);
    } else {
        printf("  gui settings: FAIL %s\n    got  \"%s\"\n    want \"%s\"\n",
               what, got ? got : "(null)", want ? want : "(null)");
        fails++;
    }
}

/* write a file of literal text, for the hand-edited cases */
static int put(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fputs(text, f);
    return fclose(f) == 0 ? 0 : -1;
}

static int count_lines(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int n = 0, c;
    while ((c = fgetc(f)) != EOF) n += c == '\n';
    fclose(f);
    return n;
}

int run_guicheck(void)
{
    fails = 0;
    char path[256];
    snprintf(path, sizeof path, "/tmp/mh_guicheck_%ld.conf", (long)getpid());

    /* --- a prompt with a newline, a carriage return and a backslash --- */
    mh_gui_settings a, b;
    gui_settings_defaults(&a);
    snprintf(a.model, sizeof a.model, "Qwen-Q4_K_M.gguf");
    a.temp = 0.35f;
    a.topp = 0.9f;
    a.maxtok = 128;
    a.greedy = 1;
    a.allow_write = 0;      /* the split: writes off ... */
    a.allow_cmd = 1;        /* ... commands on */
    a.max_steps = 3;
    a.ctx = 8192;
    a.approve = 0;          /* the window starts with it on; this file turns it off */
    const char *sys = "You are careful.\nUse short lines.\r\nA path: C:\\dir\\file";
    snprintf(a.system, sizeof a.system, "%s", sys);
    snprintf(a.project, sizeof a.project, "/tmp/a folder with spaces");
    snprintf(a.mmproj, sizeof a.mmproj, "/tmp/mmproj.gguf");
    snprintf(a.image, sizeof a.image, "/tmp/x.png");
    snprintf(a.audio, sizeof a.audio, "/tmp/a.wav");
    snprintf(a.video, sizeof a.video, "/tmp/v.y4m");
    a.video_frames = 32;
    a.n_vaults = 2;
    snprintf(a.vault_name[0], MH_MEMORY_NAME, "notes");
    snprintf(a.vault_path[0], MH_MEMORY_PATH, "/home/me/Vaults/notes");
    snprintf(a.vault_name[1], MH_MEMORY_NAME, "wiki");
    snprintf(a.vault_path[1], MH_MEMORY_PATH, "/tmp/vault dir with spaces");

    ck("save writes the file", gui_settings_save(path, &a) == 0);
    ck_int("the prompt stays on one line (19 lines in the file)", count_lines(path), 19);

    gui_settings_defaults(&b);
    ck("load reads the file", gui_settings_load(path, &b) == 0);
    ck_text("the prompt comes back byte for byte", b.system, sys);
    ck_text("model", b.model, a.model);
    ck_int("max steps", b.max_steps, 3);
    ck_int("context", b.ctx, 8192);
    ck_int("write permission", b.allow_write, 0);
    ck_int("command permission", b.allow_cmd, 1);
    ck_int("greedy", b.greedy, 1);
    ck_int("max tokens", b.maxtok, 128);
    ck("temperature", b.temp > 0.349f && b.temp < 0.351f);
    ck("top-p", b.topp > 0.899f && b.topp < 0.901f);
    ck_text("project with spaces", b.project, a.project);
    ck_text("mmproj", b.mmproj, a.mmproj);
    ck_text("image", b.image, a.image);
    ck_text("audio", b.audio, a.audio);
    ck_text("video", b.video, a.video);
    ck_int("video frames", b.video_frames, 32);
    ck_int("approval", b.approve, 0);
    ck_int("two memory vaults", b.n_vaults, 2);
    ck_text("vault name", b.vault_name[0], "notes");
    ck_text("vault path", b.vault_path[0], "/home/me/Vaults/notes");
    ck_text("vault path with spaces", b.vault_path[1], "/tmp/vault dir with spaces");

    /* --- a file from before the split: one "tools" switch --- */
    const char *old_on =
        "model m.gguf\ntemp 0.500\ntopp 0.900\ntok 64\ngreedy 0\ntools 1\n"
        "steps 6\nctx 0\nsystem hello\nproject /tmp\nmmproj \nimage \n";
    ck("old file written", put(path, old_on) == 0);
    gui_settings_defaults(&b);
    ck("old file loads", gui_settings_load(path, &b) == 0);
    ck_int("old tools 1 turns writes on", b.allow_write, 1);
    ck_int("old tools 1 turns commands on", b.allow_cmd, 1);
    ck_text("old file prompt", b.system, "hello");

    const char *old_off =
        "model m.gguf\ntools 0\nsystem hello\n";
    ck("old file, tools 0, written", put(path, old_off) == 0);
    gui_settings_defaults(&b);
    gui_settings_load(path, &b);
    ck_int("old tools 0 turns writes off", b.allow_write, 0);
    ck_int("old tools 0 turns commands off", b.allow_cmd, 0);

    /* a newer file: tools sets the pair, a following cmd line splits it */
    const char *split = "tools 1\ncmd 0\n";
    ck("split file written", put(path, split) == 0);
    gui_settings_defaults(&b);
    gui_settings_load(path, &b);
    ck_int("tools 1 keeps writes on", b.allow_write, 1);
    ck_int("cmd 0 turns commands off", b.allow_cmd, 0);

    /* a vault line that is cut short, and more than the four vaults there are room for */
    ck("short vault line written",
       put(path, "vault \nvault a\nvault b /tmp\nvault c /tmp\nvault d /tmp\nvault e /tmp\n") == 0);
    gui_settings_defaults(&b);
    gui_settings_load(path, &b);
    ck_int("broken vault lines are skipped, four are kept", b.n_vaults, 4);
    ck_text("the first full vault line", b.vault_name[0], "b");

    /* --- values a hand edit can make unusable --- */
    const char *bad =
        "temp 9.000\ntopp 0.000\ntok 1\nsteps 99\nctx -3\nsystem s\n";
    ck("out-of-range file written", put(path, bad) == 0);
    gui_settings_defaults(&b);
    gui_settings_load(path, &b);
    ck("temperature 9 falls back to 0.7", b.temp > 0.699f && b.temp < 0.701f);
    ck("top-p 0 falls back to 0.95", b.topp > 0.949f && b.topp < 0.951f);
    ck_int("max tokens 1 falls back to 512", b.maxtok, 512);
    ck_int("max steps 99 falls back to 6", b.max_steps, 6);
    ck_int("context -3 falls back to 0", b.ctx, 0);

    /* the two ends of every range stay as they are */
    const char *edge = "temp 2.000\ntopp 1.000\ntok 8\nsteps 12\nctx 0\n";
    ck("edge file written", put(path, edge) == 0);
    gui_settings_defaults(&b);
    gui_settings_load(path, &b);
    ck("temperature 2 is kept", b.temp > 1.999f && b.temp < 2.001f);
    ck("top-p 1 is kept", b.topp > 0.999f && b.topp < 1.001f);
    ck_int("max tokens 8 is kept", b.maxtok, 8);
    ck_int("max steps 12 is kept", b.max_steps, 12);

    /* --- no file: the defaults are what the window starts with --- */
    unlink(path);
    gui_settings_defaults(&b);
    ck("a missing file reports -1", gui_settings_load(path, &b) == -1);
    ck_int("missing file: writes on", b.allow_write, 1);
    ck_int("missing file: commands on", b.allow_cmd, 1);
    ck_int("missing file: max tokens 512", b.maxtok, 512);
    ck_int("missing file: max steps 6", b.max_steps, 6);
    ck_int("missing file: approval on", b.approve, 1);
    ck_text("missing file: default prompt", b.system, mh_gui_default_system);

    unlink(path);
    printf("  gui settings: %s\n", fails ? "FAIL" : "pass");
    return fails;
}
