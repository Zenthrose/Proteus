/* gui.h - the native window. X11 only, no toolkit. */
#ifndef MH_GUI_H
#define MH_GUI_H

/* model may be NULL: the window then opens with the model list and no load */
int gui_run(const char *model);

#endif
