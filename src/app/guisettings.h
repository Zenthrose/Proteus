/* guisettings.h - the window's gui.conf file, with no X call in it, so
 * --guicheck can save and load it without a display. */
#ifndef MH_GUI_SETTINGS_H
#define MH_GUI_SETTINGS_H

#include "app/memory.h"

#define MH_GS_PATH   4096
#define MH_GS_SYSTEM 4096
#define MH_GS_MODEL  256

typedef struct {
    char  model[MH_GS_MODEL];
    float temp;
    float topp;
    int   maxtok;
    int   greedy;
    int   allow_write;      /* the agent may write files */
    int   allow_cmd;
    /* 1: the window asks before each write_file and run_command (its default) */
    int   approve;        /* the agent may run commands */
    int   max_steps;
    int   ctx;
    char  system[MH_GS_SYSTEM];
    char  project[MH_GS_PATH];
    char  mmproj[MH_GS_PATH];
    char  image[MH_GS_PATH];
    char  audio[MH_GS_PATH];
    char  video[MH_GS_PATH];
    int   video_frames;      /* max video frames, 0 = default 64 */
    /* the memory vaults the agent may read and write, one "vault" line each */
    int   n_vaults;
    char  vault_name[MH_MEMORY_MAX][MH_MEMORY_NAME];
    char  vault_path[MH_MEMORY_MAX][MH_MEMORY_PATH];
} mh_gui_settings;

/* the prompt the window starts with when the file has no system line */
extern const char mh_gui_default_system[];

void gui_settings_defaults(mh_gui_settings *s);
/* 0 when the file was read, -1 when it is missing or unreadable; keys that are
 * absent keep the value they had. Values are clamped at the end. */
int  gui_settings_load(const char *path, mh_gui_settings *s);
/* 0 on success, -1 when the file cannot be written */
int  gui_settings_save(const char *path, const mh_gui_settings *s);
/* the rules that keep a hand-edited file usable: a value the window cannot use
 * falls back to the default */
void gui_settings_clamp(mh_gui_settings *s);

#endif
