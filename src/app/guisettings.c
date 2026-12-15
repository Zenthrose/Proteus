/* guisettings.c - the window's gui.conf: one key and value per line.
 *
 * The system prompt is the only value that can hold a newline, and a raw one
 * would end its line: the rest of the prompt would then be read as unknown
 * keys. So a newline is written as \n, a carriage return as \r, and a backslash
 * as \\. A file written before this change still loads: a line with no escape
 * is taken as it stands.
 *
 * Nothing here touches X, so --guicheck runs this same code headless.
 */
#include "app/guisettings.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char mh_gui_default_system[] =
    "You are a precise coding agent working in this project. Answer briefly.";

void gui_settings_defaults(mh_gui_settings *s)
{
    memset(s, 0, sizeof *s);
    s->temp = 0.7f;
    s->topp = 0.95f;
    s->maxtok = 512;
    s->greedy = 0;
    s->allow_write = 1;
    s->allow_cmd = 1;
    s->approve = 1;      /* a fresh window asks before it changes anything */
    s->max_steps = 6;
    s->ctx = 0;
    s->video_frames = 64;
    snprintf(s->system, sizeof s->system, "%s", mh_gui_default_system);
}

void gui_settings_clamp(mh_gui_settings *s)
{
    if (s->maxtok < 8) s->maxtok = 512;
    if (s->max_steps < 1 || s->max_steps > 12) s->max_steps = 6;
    if (s->ctx < 0) s->ctx = 0;
    if (s->video_frames <= 0) s->video_frames = 64;
    if (s->video_frames > 256) s->video_frames = 256;
    if (!(s->temp >= 0.0f && s->temp <= 2.0f)) s->temp = 0.7f;
    if (!(s->topp > 0.0f && s->topp <= 1.0f)) s->topp = 0.95f;
}

static void conf_escape(FILE *f, const char *p)
{
    for (; p && *p; p++) {
        if (*p == '\\') fputs("\\\\", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else fputc(*p, f);
    }
}

static void conf_unescape(char *dst, size_t cap, const char *src)
{
    size_t o = 0;
    while (src && *src && o + 1 < cap) {
        if (*src == '\\' && src[1]) {
            src++;
            dst[o++] = *src == 'n' ? '\n' : *src == 'r' ? '\r' : *src;
        } else {
            dst[o++] = *src;
        }
        src++;
    }
    dst[o] = 0;
}

int gui_settings_save(const char *path, const mh_gui_settings *s)
{
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "model %s\n", s->model);
    fprintf(f, "temp %.3f\ntopp %.3f\ntok %d\n", (double)s->temp, (double)s->topp, s->maxtok);
    fprintf(f, "greedy %d\ntools %d\ncmd %d\napprove %d\nsteps %d\nctx %d\n",
            s->greedy ? 1 : 0, s->allow_write ? 1 : 0, s->allow_cmd ? 1 : 0,
            s->approve ? 1 : 0, s->max_steps, s->ctx);
    fputs("system ", f);
    conf_escape(f, s->system);
    fputc('\n', f);
    fprintf(f, "project %s\n", s->project);
    fprintf(f, "mmproj %s\n", s->mmproj);
    fprintf(f, "image %s\n", s->image);
    fprintf(f, "audio %s\n", s->audio);
    fprintf(f, "video %s\n", s->video);
    fprintf(f, "vframes %d\n", s->video_frames);
    /* one line per memory vault: the name a tool call says, then the folder */
    for (int i = 0; i < s->n_vaults && i < MH_MEMORY_MAX; i++)
        fprintf(f, "vault %s %s\n", s->vault_name[i], s->vault_path[i]);
    return fclose(f) == 0 ? 0 : -1;
}

int gui_settings_load(const char *path, mh_gui_settings *s)
{
    /* the escaped prompt is at most twice the 4 KiB prompt buffer */
    char key[32], line[2 * MH_GS_SYSTEM + 64];
    FILE *f = fopen(path, "r");
    if (f) {
        while (fgets(line, sizeof line, f)) {
            size_t l = strlen(line);
            int cut = l > 0 && line[l - 1] != '\n';
            while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (sscanf(line, "%31s", key) != 1) continue;
            const char *v = line + strlen(key);
            while (*v == ' ') v++;
            if (strcmp(key, "model") == 0) snprintf(s->model, sizeof s->model, "%s", v);
            else if (strcmp(key, "temp") == 0) s->temp = (float)atof(v);
            else if (strcmp(key, "topp") == 0) s->topp = (float)atof(v);
            else if (strcmp(key, "tok") == 0) s->maxtok = atoi(v);
            else if (strcmp(key, "greedy") == 0) s->greedy = atoi(v) != 0;
            /* a file from before the split has one "tools" switch: it sets both,
             * which is the behaviour the user had */
            else if (strcmp(key, "tools") == 0) {
                s->allow_write = atoi(v) != 0;
                s->allow_cmd = s->allow_write;
            }
            else if (strcmp(key, "cmd") == 0) s->allow_cmd = atoi(v) != 0;
            else if (strcmp(key, "approve") == 0) s->approve = atoi(v) != 0;
            else if (strcmp(key, "steps") == 0) s->max_steps = atoi(v);
            else if (strcmp(key, "ctx") == 0) s->ctx = atoi(v);
            else if (strcmp(key, "system") == 0) conf_unescape(s->system, sizeof s->system, v);
            else if (strcmp(key, "project") == 0) snprintf(s->project, sizeof s->project, "%s", v);
            else if (strcmp(key, "mmproj") == 0) snprintf(s->mmproj, sizeof s->mmproj, "%s", v);
            else if (strcmp(key, "image") == 0) snprintf(s->image, sizeof s->image, "%s", v);
            else if (strcmp(key, "audio") == 0) snprintf(s->audio, sizeof s->audio, "%s", v);
            else if (strcmp(key, "video") == 0) snprintf(s->video, sizeof s->video, "%s", v);
            else if (strcmp(key, "vframes") == 0) s->video_frames = atoi(v);
            else if (strcmp(key, "vault") == 0) {
                char nm[MH_MEMORY_NAME], pth[MH_MEMORY_PATH];
                if (s->n_vaults < MH_MEMORY_MAX &&
                    sscanf(v, "%31s %1023[^\n]", nm, pth) == 2) {
                    snprintf(s->vault_name[s->n_vaults], MH_MEMORY_NAME, "%s", nm);
                    snprintf(s->vault_path[s->n_vaults], MH_MEMORY_PATH, "%s", pth);
                    s->n_vaults++;
                }
            }
            if (cut) break;   /* a line over the buffer: the rest cannot be trusted */
        }
        fclose(f);
    }
    gui_settings_clamp(s);
    return f ? 0 : -1;
}
