/* server.h - optional local HTTP API with streaming.
 *
 * The server opens one session, binds only to 127.0.0.1, and serves:
 *   GET  /health
 *   GET  /v1/models
 *   POST /completion
 *   POST /v1/chat/completions
 *
 * No external library is used: the socket code and the JSON reader are in
 * server.c. The memory plan and the one-model rule are the session's own.
 */
#ifndef MH_SERVER_H
#define MH_SERVER_H

#include <stddef.h>

#include "app/session.h"

/* Run the blocking server loop. A port <= 0 uses 8080. The loop runs until the
 * process is stopped (SIGINT/SIGTERM) or a socket error ends it. Returns 0 on a
 * clean stop, -1 on an error with a message in err. */
int server_run(const char *model_path, int port, const mh_session_opts *opts,
               char *err, size_t errcap);

#endif
