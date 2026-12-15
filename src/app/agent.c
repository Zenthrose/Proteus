/* agent.c - a small, deliberate tool loop.
 *
 * The model is told one protocol: when it wants a tool, its reply ends with a
 * single line
 *
 *   TOOL_CALL {"tool":"read_file","args":{"path":"src/app/main.c"}}
 *
 * The same JSON object as a bare line of its own (a line with a "tool" key and
 * no prefix) is accepted too, so a model that writes JSON alone can drive the
 * loop. The harness answers with a user message that starts with TOOL_RESULT.
 * Nothing in the file format has to support function calling, so any model this
 * engine can run can drive the loop, and a reply with no tool line is the
 * answer.
 */
#include "app/agent.h"

#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "app/jparse.h"
#include "app/pathsafe.h"
#include "app/sandbox.h"
#include "core/core.h"

#define MAX_MSGS 48

/* The log is a fixed array of pointers and its text lives in a pool. This drops
 * the strings the log no longer points at, so a long run stays bounded and
 * nothing still shown to the model is freed. */
static void owned_prune(char **owned, int *n_owned, const mh_msg *msgs, int n_msg)
{
    int w = 0;
    for (int i = 0; i < *n_owned; i++) {
        int used = 0;
        for (int j = 0; j < n_msg; j++)
            if (msgs[j].content == owned[i]) { used = 1; break; }
        if (used) owned[w++] = owned[i];
        else free(owned[i]);
    }
    *n_owned = w;
}
#define TOOL_OUT_MAX 8000
#define WRITE_MAX 200000
#define CMD_TIMEOUT 15

/* --- a growable string ----------------------------------------------------- */

typedef struct {
    char *p;
    size_t len, cap;
} buf;

static int buf_add(buf *b, const char *s, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) return -1;
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

static int buf_puts(buf *b, const char *s) { return buf_add(b, s, strlen(s)); }
static void buf_free(buf *b) { free(b->p); b->p = NULL; b->len = b->cap = 0; }

/* --- system prompt --------------------------------------------------------- */

size_t agent_system_prompt_mem(int allow_write, int allow_command, const mh_memory *mem,
                               char *buf_, size_t cap)
{
    const char *head =
        "You are the agent inside Proteus, a native C inference engine that "
        "streams model weights from disk. You work in the project directory and you "
        "answer in short, exact sentences.\n\n"
        "You can use tools. To call one, end your reply with exactly one line:\n"
        "TOOL_CALL {\"tool\":\"read_file\",\"args\":{\"path\":\"src/app/main.c\"}}\n\n"
        "Tools:\n"
        "  read_file   args: path, start (first line, optional), count (lines, optional), "
        "vault (optional)\n"
        "  list_dir    args: path, vault (optional)\n";
    const char *write =
        "  write_file  args: path, content, vault (optional)  (creates the file or "
        "replaces it whole)\n";
    const char *cmd =
        "  run_command args: command  (one shell line, 15 s limit, output returned)\n";
    const char *tail =
        "\nRules: look before you write. One tool call per reply. A tool result "
        "arrives as a user message. When you have the answer, reply with it and no "
        "tool line. Never invent file contents. Paths are relative to the project "
        "root, or to the vault a call names, never absolute. run_command works in the "
        "project and cannot reach a vault.";
    char memblock[2048];
    memory_prompt(mem, memblock, sizeof memblock);
    size_t n = (size_t)snprintf(buf_, cap, "%s%s%s%s%s", head, allow_write ? write : "",
                                allow_command ? cmd : "", memblock, tail);
    return n;
}

size_t agent_system_prompt(int allow_write, int allow_command, char *buf_, size_t cap)
{
    return agent_system_prompt_mem(allow_write, allow_command, NULL, buf_, cap);
}

/* --- tools ----------------------------------------------------------------- */

static int unsafe_path(const char *root, const char *p)
{
    char real[4096];
    return !mh_resolve_inside(root, p, real, sizeof real);
}

/* A tool opens a plain file only. A fifo blocks the tool loop, and a device
 * or a socket can feed it without end, so both are refused before a byte
 * moves. The open is non-blocking as well, so a fifo cannot stall the open
 * itself. */
static int plain_file(int fd)
{
    struct stat st;
    return fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
}

/* first line numbers start at 1; count 0 means "to the end" */
static char *tool_read_file(const char *root, const char *path, long start, long count)
{
    /* the handle is opened part by part from the project folder, so a link
     * swapped in after the check is never followed */
    int fd = mh_open_inside(root, path, O_RDONLY | O_NONBLOCK, 0);
    if (fd < 0) return NULL;
    if (!plain_file(fd)) { close(fd); return NULL; }
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return NULL; }
    buf b = { 0 };
    char line[4096];
    long ln = 0;
    if (start < 1) start = 1;
    while (fgets(line, sizeof line, f)) {
        ln++;
        if (ln < start) continue;
        if (count > 0 && ln >= start + count) break;
        if (buf_puts(&b, line) != 0) break;
        if (b.len > (size_t)TOOL_OUT_MAX * 2) break;
    }
    fclose(f);
    if (!b.p) return strdup("");
    return b.p;
}

static char *tool_list_dir(const char *root, const char *path)
{
    int dfd = mh_open_inside(root, path && *path ? path : ".", O_RDONLY | O_DIRECTORY, 0);
    if (dfd < 0) return NULL;
    DIR *d = fdopendir(dfd);
    if (!d) { close(dfd); return NULL; }
    buf b = { 0 };
    struct dirent *de;
    int n = 0;
    while ((de = readdir(d)) != NULL && n < 400) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        struct stat st;
        int have = fstatat(dirfd(d), de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0;
        char line[512];
        if (have && S_ISDIR(st.st_mode)) snprintf(line, sizeof line, "%s/\n", de->d_name);
        else snprintf(line, sizeof line, "%-40s %ld\n", de->d_name,
                      have ? (long)st.st_size : 0L);
        buf_puts(&b, line);
        n++;
    }
    closedir(d);
    if (!b.p) return strdup("");
    return b.p;
}

static char *tool_write_file(const char *root, const char *path, const char *content)
{
    /* O_NOFOLLOW on the last part: if it became a link, fail here instead of
     * writing through it */
    int fd = mh_open_inside(root, path, O_WRONLY | O_CREAT | O_NONBLOCK, 0644);
    if (fd < 0) return NULL;
    /* only a plain file is truncated and written; a fifo or a device would
     * swallow the bytes or block the loop */
    if (!plain_file(fd) || ftruncate(fd, 0) != 0) { close(fd); return NULL; }
    size_t n = strlen(content), w = 0;
    while (w < n) {
        ssize_t k = write(fd, content + w, n - w);
        if (k <= 0) break;
        w += (size_t)k;
    }
    close(fd);
    char *out = malloc(160);
    if (out) snprintf(out, 160, "wrote %zu bytes to %s", w, path);
    return out;
}

static char *tool_run_command(const char *root, const char *cmd)
{
    char real[4096];
    if (!mh_resolve_inside(root, ".", real, sizeof real)) return NULL;

    int pfd[2];
    if (pipe(pfd) != 0) return NULL;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return NULL; }
    if (pid == 0) {
        /* the child: the shell is caged before it starts, so it cannot reach
         * anything the other tools cannot */
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        if (pfd[1] > STDERR_FILENO) close(pfd[1]);
        /* stdin from the null device: a command that reads would otherwise
         * take the user's keys and hang the loop */
        int nul = open("/dev/null", O_RDWR | O_CLOEXEC);
        if (nul >= 0) { dup2(nul, STDIN_FILENO); if (nul > STDERR_FILENO) close(nul); }
        /* none of the parent's handles cross the exec: the weight file, the
         * pipes and the terminal are not the command's business */
        long mx = sysconf(_SC_OPEN_MAX);
        if (mx < 0 || mx > 4096) mx = 4096;
        for (int fd = 3; fd < (int)mx; fd++) close(fd);
        /* a command cannot dump core into the project or grow a file without
         * limit, which is how a bad build fills the disk */
        struct rlimit rl;
        rl.rlim_cur = rl.rlim_max = 0;
        (void)setrlimit(RLIMIT_CORE, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)256 << 20;
        (void)setrlimit(RLIMIT_FSIZE, &rl);
        /* Its own process group, so the parent can stop whatever the command
         * leaves running after the shell itself is gone. */
        setsid();
        if (chdir(real) != 0) _exit(127);
        char serr[256];
        if (mh_sandbox_apply(real, serr, sizeof serr) != 0) {
            dprintf(STDERR_FILENO, "refused: a command cannot be contained on this kernel (%s)\n", serr);
            _exit(126);
        }
        if (access("/usr/bin/timeout", X_OK) == 0) {
            char secs[16];
            snprintf(secs, sizeof secs, "%d", CMD_TIMEOUT);
            /* -k: a command that traps or ignores TERM is killed 5 s later */
            execl("/usr/bin/timeout", "timeout", "-k", "5", secs,
                  "/bin/bash", "-c", cmd, (char *)NULL);
        }
        alarm(CMD_TIMEOUT);
        execl("/bin/bash", "bash", "-c", cmd, (char *)NULL);
        _exit(127);
    }

    close(pfd[1]);
    /* Non-blocking reads with a deadline. A command can exit while a child it
     * put in the background still holds the pipe: `timeout 1 bash -c 'sleep 3 &'`
     * took 3.02 s, because the reader waited for the sleep and not for the
     * command. The reader now stops when the command is gone. */
    const int fl = fcntl(pfd[0], F_GETFL, 0);
    if (fl >= 0) (void)fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK);
    buf b = { 0 };
    char chunk[4096];
    int over = 0, reaped = 0;
    const double deadline = mh_now() + (double)CMD_TIMEOUT + 10.0;
    for (;;) {
        struct pollfd p = { pfd[0], POLLIN, 0 };
        if (poll(&p, 1, 50) > 0) {
            ssize_t got = read(pfd[0], chunk, sizeof chunk);
            while (got > 0) {
                /* keep reading after the cap, or the child blocks on a full
                 * pipe */
                if (over || b.len > (size_t)TOOL_OUT_MAX * 2) over = 1;
                else if (buf_add(&b, chunk, (size_t)got) != 0) over = 1;
                got = read(pfd[0], chunk, sizeof chunk);
            }
            if (got == 0) break;   /* every writer closed the pipe */
        }
        if (!reaped && waitpid(pid, NULL, WNOHANG) == pid) {
            reaped = 1;
            /* what the command wrote before it went, then stop */
            for (;;) {
                ssize_t got = read(pfd[0], chunk, sizeof chunk);
                if (got <= 0) break;
                if (over || b.len > (size_t)TOOL_OUT_MAX * 2) over = 1;
                else if (buf_add(&b, chunk, (size_t)got) != 0) over = 1;
            }
            break;
        }
        if (mh_now() > deadline) break;
    }
    close(pfd[0]);
    if (!reaped)
        while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) { }
    /* nothing the command started may outlive it */
    (void)killpg(pid, SIGKILL);
    if (!b.p) return strdup("(no output)");
    return b.p;
}

/* --- tool call parsing ----------------------------------------------------- */

/* a line of its own that is one JSON object with a non-empty "tool" key: a
 * model that writes {"tool":"list_dir","args":{"path":"."}} without the
 * TOOL_CALL word still drives the loop, and a data line such as {"status":"ok"}
 * is not a call */
static int bare_call(const char *q, const char *nl)
{
    if (*q != '{') return 0;
    const size_t len = nl ? (size_t)(nl - q) : strlen(q);
    char *line = malloc(len + 1);
    if (!line) return 0;
    memcpy(line, q, len);
    line[len] = 0;
    jpairs top;
    memset(&top, 0, sizeof top);
    int ok = 0;
    if (jp_parse_object(line, &top) == 0) {
        const char *tool = jp_get(&top, "tool");
        ok = tool != NULL && *tool != 0;
        jp_free(&top);
    }
    free(line);
    return ok;
}

/* A call inside a ``` block is an example the model is quoting, not a call: the
 * system prompt shows the syntax, so a reply that repeats it must not run it.
 * An inline call written as ```TOOL_CALL {...}``` is not a fence and counts.
 * A bare JSON line with a "tool" key counts as well. */
static const char *find_call(const char *text)
{
    const char *best = NULL, *p = text;
    int fence = 0;
    while (p && *p) {
        const char *nl = strchr(p, '\n');
        const char *q = p;
        while (*q == ' ' || *q == '\t') q++;
        if (strncmp(q, "```", 3) == 0) {
            const char *r = q + 3;
            if (strncmp(r, "TOOL_CALL", 9) == 0) {
                const char *brace = strchr(r, '{');
                if (brace && (!nl || brace < nl)) best = r;
            } else {
                fence = !fence;
            }
        } else if (!fence) {
            const char *r = q;
            while (*r == '`') r++;
            if (*r == '{') {
                if (bare_call(r, nl)) best = r;
            } else if (strncmp(r, "TOOL_CALL", 9) == 0 && (r[9] == ' ' || r[9] == '{')) {
                const char *brace = strchr(r, '{');
                if (brace && (!nl || brace < nl)) best = r;
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    return best;
}

/* The reader above decides whether a reply runs a tool, so --agentcheck covers
 * it: a fenced example must not count, and an inline call must. */
int agent_call_selftest(char *err, size_t errcap)
{
    static const struct { const char *text; int want; } cs[] = {
        { "TOOL_CALL {\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}\n", 1 },
        { "I will look.\nTOOL_CALL {\"tool\":\"read_file\",\"args\":{\"path\":\"a\"}}\n", 1 },
        { "```\nTOOL_CALL {\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}\n```\n", 0 },
        { "```TOOL_CALL {\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}```\n", 1 },
        { "```c\nint x = 1;\n```\nTOOL_CALL {\"tool\":\"read_file\",\"args\":{\"path\":\"a\"}}\n", 1 },
        { "tool_call {\"tool\":\"list_dir\"}\n", 0 },
        { "{\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}\n", 1 },
        { "I will look.\n{\"tool\":\"read_file\",\"args\":{\"path\":\"a\"}}\n", 1 },
        { "  {\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}  \n", 1 },
        { "{\"tool\":\"run_command\",\"args\":{\"command\":\"ls\"}}", 1 },
        { "{\"result\":\"hi\"}\n", 0 },
        { "{\"status\":\"success\",\"result\":1}\n", 0 },
        { "{\"tool\":\"\",\"args\":{}}\n", 0 },
        { "{\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}} follows\n", 1 },
        { "The call is {\"tool\":\"list_dir\"}\n", 0 },
        { "```json\n{\"tool\":\"list_dir\",\"args\":{\"path\":\".\"}}\n```\n", 0 },
        { "```\n{\"tool\":\"list_dir\"}\n```\n", 0 },
    };
    for (size_t i = 0; i < sizeof cs / sizeof cs[0]; i++) {
        const int got = find_call(cs[i].text) ? 1 : 0;
        if (got != cs[i].want) {
            if (err && errcap)
                snprintf(err, errcap, "case %zu found %d, wanted %d", i, got, cs[i].want);
            return -1;
        }
    }
    return 0;
}

/* Escape codes from a command would move the cursor in the terminal that shows
 * the log: only tab and newline survive, the rest of the control range goes. */
static void strip_control(char *s)
{
    size_t w = 0;
    for (size_t r = 0; s[r]; r++) {
        unsigned char ch = (unsigned char)s[r];
        if (ch < 0x20 && ch != '\n' && ch != '\t') continue;
        if (ch == 0x7f) continue;
        s[w++] = s[r];
    }
    s[w] = 0;
}

/* a long result keeps its head and its tail */
static char *clamp_output(char *text)
{
    if (!text) return NULL;
    strip_control(text);
    size_t n = strlen(text);
    if (n <= TOOL_OUT_MAX) return text;
    const size_t head = TOOL_OUT_MAX * 2 / 3;
    const size_t tail = TOOL_OUT_MAX - head - 64;
    char *out = malloc(TOOL_OUT_MAX + 128);
    if (!out) return text;
    memcpy(out, text, head);
    int k = snprintf(out + head, 96, "\n... [%zu bytes cut] ...\n", n - head - tail);
    memcpy(out + head + (size_t)k, text + n - tail, tail);
    out[head + (size_t)k + tail] = 0;
    free(text);
    return out;
}

/* --- stream adapter -------------------------------------------------------- */

typedef struct {
    const agent_cb *cb;
    buf *text;
} stream_ctx;

static void on_token(void *ud, const char *text)
{
    stream_ctx *sc = (stream_ctx *)ud;
    if (!sc) return;
    if (sc->text) buf_puts(sc->text, text);
    if (sc->cb && sc->cb->on_text) sc->cb->on_text(sc->cb->ud, text);
}


/* --- chat compression ------------------------------------------------------
 *
 * A long task builds a long log, and the log is what fills the context. Every
 * agent harness handles this the same way: when the log gets too big, the model
 * summarizes the older part and the summary takes its place. What matters for
 * the rest of the task (the goal, the files, the commands, what failed) stays;
 * the exact wording does not. */

#define COMPACT_KEEP_CHARS 3000   /* per message in the summarizer's input */
#define COMPACT_WORDS 200         /* tokens the summary may take */
#define COMPACT_MAX_CHARS 1500    /* a summary longer than this is cut */

static void quiet_token(void *ud, const char *text) { (void)ud; (void)text; }

static char *summarize_range(mh_session *s, const agent_opts *o, const mh_msg *msgs, int upto,
                             char *err, size_t errcap)
{
    buf in = { 0 };
    for (int i = 0; i < upto; i++) {
        const char *c = msgs[i].content ? msgs[i].content : "";
        size_t len = strlen(c);
        if (len > COMPACT_KEEP_CHARS) len = COMPACT_KEEP_CHARS;
        if (buf_puts(&in, msgs[i].role ? msgs[i].role : "note") != 0) break;
        if (buf_puts(&in, ": ") != 0) break;
        if (buf_add(&in, c, len) != 0) break;
        if (buf_puts(&in, "\n") != 0) break;
    }
    if (!in.p) return NULL;
    const char *ask =
        "This is the work log of a task, up to now. Summarize it for an agent that has to "
        "carry on from here with the same goal. Keep: the goal, the files read or written, "
        "the commands and what they printed, what worked, what failed, and what is still "
        "open. Drop repetition and exact wording. Answer with the summary only, at most "
        "200 words.\n\n";
    size_t need = strlen(ask) + in.len + 1;
    char *req = malloc(need);
    char *sum = malloc(4096);
    if (req && sum) snprintf(req, need, "%s%s", ask, in.p);
    buf_free(&in);
    if (!req || !sum) { free(req); free(sum); return NULL; }

    mh_stats st;
    mh_gen_cb g = { quiet_token, NULL, NULL };
    int rc = session_ask(s, req, COMPACT_WORDS,
                         o->temp >= 0.0f ? o->temp : 0.2f,
                         o->top_p >= 0.0f ? o->top_p : 0.9f,
                         o->greedy, &g, &st, sum, 4096, err, errcap);
    free(req);
    if (rc != 0) { free(sum); return NULL; }
    size_t n = strlen(sum);
    while (n > 0 && (sum[n-1] == '\n' || sum[n-1] == ' ')) sum[--n] = 0;
    if (n == 0) { free(sum); return NULL; }
    return sum;
}

/* Make the log shorter. Returns 1 when it changed, 0 when there is nothing to
 * squeeze. With compression on, the older half becomes one summary line; if the
 * model cannot give a summary, the oldest exchange is dropped as before. */
static int compact_log(mh_session *s, const agent_opts *o, const agent_cb *cb,
                       mh_msg *msgs, int *n_msg, char **owned, int *n_owned,
                       int allow_summary)
{
    int n = *n_msg;
    if (n < 3) return 0;

    char *line = NULL;
    if (o->compress && allow_summary) {
        int upto = 1 + (n - 1) / 2;
        char e2[256] = { 0 };
        char *sum = summarize_range(s, o, msgs, upto, e2, sizeof e2);
        if (sum) {
            size_t need = strlen(sum) + 96;
            line = malloc(need);
            if (line) {
                snprintf(line, need, "Earlier in this task, summarized: %s", sum);
                if (strlen(line) > COMPACT_MAX_CHARS) line[COMPACT_MAX_CHARS] = 0;
            }
            free(sum);
        }
    }
    if (!line) {
        /* the goal in msgs[0] stays: drop the oldest exchange after it */
        int drop = 1;
        while (drop < n - 1 && msgs[drop].role && strcmp(msgs[drop].role, "user") != 0) drop++;
        memmove(msgs + 1, msgs + 1 + drop, sizeof(mh_msg) * (size_t)(n - 1 - drop));
        *n_msg = n - drop;
        return 1;
    }

    int upto = 1 + (n - 1) / 2;
    if (n - upto + 2 > MAX_MSGS) upto = n - (MAX_MSGS - 2);
    memmove(msgs + 2, msgs + upto, sizeof(mh_msg) * (size_t)(n - upto));
    msgs[1].role = "user";
    msgs[1].content = line;
    if (*n_owned < MAX_MSGS) owned[(*n_owned)++] = line;
    *n_msg = n - upto + 2;
    if (cb && cb->on_result)
        cb->on_result(cb->ud, "compact", 1,
                      "the older steps were summarized to save context");
    return 1;
}


/* Test hooks, used by --agentcheck. They call the real functions, so a change to
 * a tool or to the compression is covered by the same check. */

int agent_tool_selftest(char *err, size_t errcap)
{
    char root[1024];
    if (err && errcap) err[0] = 0;
    if (!getcwd(root, sizeof root)) { snprintf(err, errcap, "no working directory"); return -1; }

    char *w = tool_write_file(root, "note.txt", "hello from the tools\n");
    if (!w) { snprintf(err, errcap, "write_file did not write note.txt"); return -1; }
    free(w);
    char *r = tool_read_file(root, "note.txt", 1, 0);
    if (!r) { snprintf(err, errcap, "read_file could not open what write_file wrote"); return -1; }
    int same = strcmp(r, "hello from the tools\n") == 0;
    free(r);
    if (!same) { snprintf(err, errcap, "read_file did not return what write_file wrote"); return -1; }

    /* a link inside the project that points outside is not followed */
    unlink("out");
    if (symlink("/etc/hostname", "out") == 0) {
        char *bad = tool_read_file(root, "out", 1, 0);
        if (bad) { free(bad); snprintf(err, errcap, "a link out of the project was followed"); return -1; }
    }

    /* A command that leaves a child in the background must not hold the reader
     * after the command itself is gone: `sleep 3 &` took the full 3 s once. */
    {
        const double t0 = mh_now();
        char *cmdout = tool_run_command(root, "sleep 3 &");
        const double dt = mh_now() - t0;
        free(cmdout);
        if (dt > 1.5) {
            snprintf(err, errcap, "a background child held the command reader for %.1f s",
                     dt);
            return -1;
        }
    }

    char *ls = tool_list_dir(root, ".");
    if (!ls) { snprintf(err, errcap, "list_dir could not list the folder"); return -1; }
    int seen = strstr(ls, "note.txt") != NULL;
    free(ls);
    if (!seen) { snprintf(err, errcap, "list_dir did not show the file"); return -1; }

    /* a fifo is not a file: neither tool may read it or write into it. One
     * handle holds both ends, so a tool that tries anyway fails here instead
     * of blocking the check. */
    unlink("pipe");
    if (mkfifo("pipe", 0600) == 0) {
        int hold = open("pipe", O_RDWR | O_NONBLOCK);
        char *pr = tool_read_file(root, "pipe", 1, 0);
        char *pw = tool_write_file(root, "pipe", "x");
        if (hold >= 0) close(hold);
        unlink("pipe");
        if (pr || pw) {
            free(pr); free(pw);
            snprintf(err, errcap, "a fifo was opened as a file");
            return -1;
        }
    }
    return 0;
}

/* --- the loop -------------------------------------------------------------- */


int agent_compact_selftest(mh_session *s, char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    if (!s) { snprintf(err, errcap, "no session"); return -1; }

    mh_msg msgs[MAX_MSGS];
    char *owned[MAX_MSGS];
    int n = 0, n_owned = 0;
    memset(owned, 0, sizeof owned);

    char *task = strdup("add a --dry-run flag to the parser");
    if (!task) { snprintf(err, errcap, "out of memory"); return -1; }
    msgs[n].role = "user";
    msgs[n].content = task;
    n++;
    owned[n_owned++] = task;
    for (int i = 0; i < 8; i++) {
        char *t = malloc(600);
        if (!t) { for (int k = 0; k < n_owned; k++) free(owned[k]); return -1; }
        snprintf(t, 600, "TOOL_RESULT read_file\nparsing.c line %d: the parser reads one tool line, "
                         "and this result is long on purpose so the log has to shrink.\n", i);
        msgs[n].role = "user";
        msgs[n].content = t;
        n++;
        owned[n_owned++] = t;
    }

    int before = n;
    agent_opts o;
    memset(&o, 0, sizeof o);
    o.compress = 1;
    o.temp = 0.0f;
    o.top_p = 0.9f;
    o.max_tokens = 64;
    int rc = compact_log(s, &o, NULL, msgs, &n, owned, &n_owned, 1);
    int summarized = n > 1 && msgs[1].content &&
                     strncmp(msgs[1].content, "Earlier in this task", 20) == 0;
    int kept_goal = n > 0 && msgs[0].content == owned[0];

    int bad = 0;
    if (rc != 1 || n >= before) { snprintf(err, errcap, "the log did not get shorter"); bad = 1; }
    else if (!kept_goal) {
        snprintf(err, errcap, "the goal was dropped (n=%d, first=%.24s, was=%.24s)", n,
                 msgs[0].content ? msgs[0].content : "(null)",
                 owned[0] ? owned[0] : "(null)");
        bad = 1;
    }
    for (int k = 0; k < n_owned; k++) free(owned[k]);
    if (!bad && !summarized)
        printf("  (the tiny model gave no summary, so the oldest exchange was dropped)\n");
    return bad ? -1 : 0;
}

/* Ask before a write or a command when the settings say so: NULL means the call
 * may go ahead, and the text says why it may not. `what` is one line that says
 * what the call will do, so the person can refuse the right thing. */
static char *ask_yes(const agent_opts *o, const agent_cb *cb, const char *what, const char *no)
{
    if (!o->approve) return NULL;
    if (!cb || !cb->on_approve)
        return strdup("refused: this run has no way to ask for approval");
    if (cb->on_approve(cb->ud, what)) return NULL;
    return strdup(no);
}

/* How much of a write the question shows. The window scrolls, but a 200 KB
 * write must not become a 200 KB question. */
#define APPR_SHOW_BYTES 1600
#define APPR_SHOW_LINES 24
#define APPR_SHOW_COL 200
/* A replaced file is shown as the lines that change: this many bytes of each
 * file are compared, and this many changed lines with this many lines around
 * them are shown. */
#define APPR_DIFF_READ 65536
#define APPR_DIFF_LINES 4000
#define APPR_DIFF_KEEP 10
#define APPR_DIFF_CTX 2

/* the first `cap` bytes of a file inside the root, or NULL when it is not there
 * or is not a plain file */
static char *read_head(const char *base, const char *path, size_t cap, size_t *got)
{
    *got = 0;
    int fd = mh_open_inside(base, path, O_RDONLY | O_NONBLOCK, 0);
    if (fd < 0) return NULL;
    if (!plain_file(fd)) { close(fd); return NULL; }
    char *buf = malloc(cap + 1);
    if (!buf) { close(fd); return NULL; }
    size_t n = 0;
    while (n < cap) {
        ssize_t k = read(fd, buf + n, cap - n);
        if (k <= 0) break;
        n += (size_t)k;
    }
    close(fd);
    buf[n] = 0;
    *got = n;
    return buf;
}

/* one pointer per line, the newlines become line ends */
static int split_lines(char *buf, char **lines, int max)
{
    int n = 0;
    if (!buf || !*buf) return 0;
    lines[n++] = buf;
    for (char *p = buf; *p && n < max; p++) {
        if (*p == '\n') {
            *p = 0;
            if (p[1]) lines[n++] = p + 1;
        }
    }
    return n;
}

/* The lines that change between the file now and the new content, with a few
 * lines around them. The two files are compared from both ends, so an edit in
 * the middle of a file shows only that edit and not the whole file. Both
 * buffers are split in place. */
static int appr_diff(buf *b, char *oldbuf, char *newbuf)
{
    char *ol[APPR_DIFF_LINES], *nw[APPR_DIFF_LINES];
    const int no = split_lines(oldbuf, ol, APPR_DIFF_LINES);
    const int nn = split_lines(newbuf, nw, APPR_DIFF_LINES);
    int a = 0, oe = no, ne = nn;   /* a: the first line that differs */
    while (a < oe && a < ne && strcmp(ol[a], nw[a]) == 0) a++;
    while (oe > a && ne > a && strcmp(ol[oe - 1], nw[ne - 1]) == 0) { oe--; ne--; }

    char line[400];
    if (a == oe && a == ne) {
        if (buf_puts(b, "the new content is the same as the file now\n") != 0) return -1;
        return 0;
    }
    snprintf(line, sizeof line, "the lines that change, from line %d\n", a + 1);
    if (buf_puts(b, line) != 0) return -1;
    for (int i = a > APPR_DIFF_CTX ? a - APPR_DIFF_CTX : 0; i < a; i++) {
        snprintf(line, sizeof line, "  %5d  %.160s\n", i + 1, ol[i]);
        if (buf_puts(b, line) != 0) return -1;
    }
    const int oshow = oe - a > APPR_DIFF_KEEP ? APPR_DIFF_KEEP : oe - a;
    for (int i = a; i < a + oshow; i++) {
        snprintf(line, sizeof line, "- %5d  %.160s\n", i + 1, ol[i]);
        if (buf_puts(b, line) != 0) return -1;
    }
    if (oe - a > oshow) {
        snprintf(line, sizeof line, "- %5d  ... %d more line%s removed\n", a + oshow + 1,
                 oe - a - oshow, oe - a - oshow == 1 ? "" : "s");
        if (buf_puts(b, line) != 0) return -1;
    }
    const int nshow = ne - a > APPR_DIFF_KEEP ? APPR_DIFF_KEEP : ne - a;
    for (int i = a; i < a + nshow; i++) {
        snprintf(line, sizeof line, "+ %5d  %.160s\n", i + 1, nw[i]);
        if (buf_puts(b, line) != 0) return -1;
    }
    if (ne - a > nshow) {
        snprintf(line, sizeof line, "+ %5d  ... %d more line%s added\n", a + nshow + 1,
                 ne - a - nshow, ne - a - nshow == 1 ? "" : "s");
        if (buf_puts(b, line) != 0) return -1;
    }
    for (int i = ne; i < ne + APPR_DIFF_CTX && i < nn; i++) {
        snprintf(line, sizeof line, "  %5d  %.160s\n", i + 1, nw[i]);
        if (buf_puts(b, line) != 0) return -1;
    }
    return 0;
}

/* What the question says for a write_file: the target, what is there now, and
 * then the lines that change (or the first lines of a new file), so the person
 * sees what lands. */
static char *appr_write_text(const char *base, const char *path, const char *content,
                             const char *vault)
{
    buf b = { 0 };
    char line[600];
    const size_t n = strlen(content);

    size_t all = 0;   /* the lines of the new content */
    for (const char *p = content; *p; p++) if (*p == '\n') all++;
    if (n && content[n - 1] != '\n') all++;

    if (vault)
        snprintf(line, sizeof line, "write %zu bytes, %zu line%s, to %s in the vault %s\n",
                 n, all, all == 1 ? "" : "s", path, vault);
    else
        snprintf(line, sizeof line, "write %zu bytes, %zu line%s, to %s in the project\n",
                 n, all, all == 1 ? "" : "s", path);
    if (buf_puts(&b, line) != 0) { buf_free(&b); return NULL; }

    /* the whole file is replaced: say what it holds now, and what changes */
    struct stat st;
    char full[4200];
    int there = 0;
    if (!unsafe_path(base, path) &&
        snprintf(full, sizeof full, "%s/%s", base, path) < (int)sizeof full &&
        stat(full, &st) == 0 && S_ISREG(st.st_mode)) there = 1;
    size_t old_n = 0;
    char *oldbuf = there ? read_head(base, path, APPR_DIFF_READ, &old_n) : NULL;
    if (there) {
        size_t old_lines = 0;
        for (size_t i = 0; i < old_n; i++) if (oldbuf[i] == '\n') old_lines++;
        if (old_n && oldbuf[old_n - 1] != '\n') old_lines++;
        snprintf(line, sizeof line,
                 "the whole file is replaced; the file exists now, %lld bytes, %zu line%s\n",
                 (long long)st.st_size, old_lines, old_lines == 1 ? "" : "s");
    } else {
        snprintf(line, sizeof line,
                 "the whole file is replaced; the file does not exist yet\n");
    }
    if (buf_puts(&b, line) != 0) { free(oldbuf); buf_free(&b); return NULL; }

    if (oldbuf) {
        /* a file that is there: the lines that change, not the whole content */
        const size_t keep = n < APPR_DIFF_READ ? n : APPR_DIFF_READ;
        char *newbuf = malloc(keep + 1);
        if (!newbuf) { free(oldbuf); buf_free(&b); return NULL; }
        memcpy(newbuf, content, keep);
        newbuf[keep] = 0;
        const int bad = buf_puts(&b, "\n") != 0 || appr_diff(&b, oldbuf, newbuf) != 0 ||
                        ((n > keep || old_n == APPR_DIFF_READ) &&
                         buf_puts(&b, "  (a file over 64 KiB is compared by its first part)\n") != 0);
        free(oldbuf);
        free(newbuf);
        if (bad) { buf_free(&b); return NULL; }
        return b.p;
    }
    free(oldbuf);

    if (buf_puts(&b, "\nthe new content\n") != 0) { buf_free(&b); return NULL; }
    const char *p = content;
    size_t used = 0;
    int shown = 0;
    while (*p && shown < APPR_SHOW_LINES && used < APPR_SHOW_BYTES) {
        const char *e = strchr(p, '\n');
        const size_t len = e ? (size_t)(e - p) : strlen(p);
        size_t take = len;
        int cut = 0;
        if (take > APPR_SHOW_COL) { take = APPR_SHOW_COL; cut = 1; }
        if (buf_puts(&b, "  ") != 0 || buf_add(&b, p, take) != 0) { buf_free(&b); return NULL; }
        if (cut && buf_puts(&b, " ...") != 0) { buf_free(&b); return NULL; }
        if (buf_puts(&b, "\n") != 0) { buf_free(&b); return NULL; }
        used += len + 1;
        shown++;
        if (!e) { p += len; break; }
        p = e + 1;
    }
    if (*p) {
        size_t left = 0;
        for (const char *q = p; *q; q++) if (*q == '\n') left++;
        if (p[strlen(p) - 1] != '\n') left++;
        snprintf(line, sizeof line, "  ... %zu more line%s not shown\n",
                 left, left == 1 ? "" : "s");
        if (buf_puts(&b, line) != 0) { buf_free(&b); return NULL; }
    }
    return b.p;
}

/* What the question says for run_command: the whole command, with no cut,
 * because the shell runs the whole command too. */
static char *appr_command_text(const char *cmd)
{
    buf b = { 0 };
    const char *c = cmd && *cmd ? cmd : "true";
    if (buf_puts(&b, "run this command in the project, 15 s limit:\n") != 0 ||
        buf_puts(&b, c) != 0 ||
        (c[strlen(c) - 1] != '\n' && buf_puts(&b, "\n") != 0)) {
        buf_free(&b);
        return NULL;
    }
    return b.p;
}

/* One tool call. A call with "vault" works in that memory vault instead of the
 * project, and every check the project path gets applies there too: the path
 * must resolve inside the vault, a link out is not followed, and only a plain
 * file is read or written. run_command stays in the project, because the cage
 * that holds the shell is built from the project folder. */
static char *do_tool(const agent_opts *o, const agent_cb *cb, const char *root,
                     const char *tool, const jpairs *a, int have_args, char *argtext,
                     size_t argcap, int *ok)
{
    const char *path = have_args ? jp_get(a, "path") : NULL;
    const char *content_p = have_args ? jp_get(a, "content") : NULL;
    const char *cmd = have_args ? jp_get(a, "command") : NULL;
    if (!cmd && have_args) cmd = jp_get(a, "cmd");
    const char *vault = have_args ? jp_get(a, "vault") : NULL;
    if (vault && !*vault) vault = NULL;

    *ok = 0;
    snprintf(argtext, argcap, "path=%s%s%s", path ? path : "",
             vault ? ", vault=" : "", vault ? vault : "");

    /* a name that is not in the list is a refusal, never a project path */
    const char *base = root;
    if (vault) {
        base = memory_root(o->mem, vault);
        if (!base) {
            char msg[160];
            snprintf(msg, sizeof msg, "refused: there is no memory vault named \"%s\"", vault);
            return strdup(msg);
        }
    }
    const char *where = base == root ? "the project" : "that vault";

    /* a project call that fails while vaults exist shows how to reach one: the
     * small models send a plain path for a vault file and need the correction */
    char hint[320];
    hint[0] = 0;
    if (!vault && o->mem && o->mem->n > 0) {
        char names[160];
        size_t no = 0;
        names[0] = 0;
        for (int i = 0; i < o->mem->n && no < sizeof names - 4; i++)
            no += (size_t)snprintf(names + no, sizeof names - no, "%s%s", i ? ", " : "",
                                   o->mem->name[i]);
        snprintf(hint, sizeof hint,
                 " (memory vaults: %s; add \"vault\": \"<name>\" to a tool call to work there)",
                 names);
    }

    char *out = NULL;
    if (strcmp(tool, "read_file") == 0) {
        long start = 1, count = 0;
        const char *st = have_args ? jp_get(a, "start") : NULL;
        const char *ct = have_args ? jp_get(a, "count") : NULL;
        if (st) start = atol(st);
        if (ct) count = atol(ct);
        out = tool_read_file(base, path ? path : "", start, count);
        *ok = out != NULL;
        if (!out) {
            char msg[512];
            if (unsafe_path(base, path ? path : ""))
                snprintf(msg, sizeof msg, "refused: path must stay inside %s%s", where, hint);
            else
                snprintf(msg, sizeof msg, "cannot read that file%s", hint);
            out = strdup(msg);
        }
    } else if (strcmp(tool, "list_dir") == 0) {
        out = tool_list_dir(base, path && *path ? path : ".");
        *ok = out != NULL;
        if (!out) out = strdup("cannot list that directory");
    } else if (strcmp(tool, "write_file") == 0) {
        if (!o->allow_write) out = strdup("refused: file writes are off in the settings");
        else if (!path || !*path) out = strdup("write_file needs a path");
        else if (!content_p)
            out = strdup("refused: write_file has no content field, the file was not touched");
        else if (strlen(content_p) > WRITE_MAX)
            out = strdup("refused: the content is over the 200 KB limit for one write");
        else {
            char fb[512];
            char *what = appr_write_text(base, path, content_p, vault);
            if (!what) {
                snprintf(fb, sizeof fb,
                         "write %zu bytes to %s; the whole file is replaced",
                         strlen(content_p), path);
                what = fb;
            }
            out = ask_yes(o, cb, what, "refused: you did not approve, so nothing was written");
            if (what != fb) free(what);
            if (!out) {
                out = tool_write_file(base, path, content_p);
                *ok = out != NULL;
                if (!out) {
                    char msg[512];
                    if (unsafe_path(base, path))
                        snprintf(msg, sizeof msg, "refused: path must stay inside %s%s", where, hint);
                    else
                        snprintf(msg, sizeof msg, "cannot write that file%s", hint);
                    out = strdup(msg);
                }
            }
        }
    } else if (strcmp(tool, "run_command") == 0) {
        if (vault) out = strdup("refused: run_command works in the project, not in a vault");
        else if (!o->allow_command) out = strdup("refused: commands are off in the settings");
        else {
            char fb[512];
            char *what = appr_command_text(cmd);
            if (!what) {
                snprintf(fb, sizeof fb, "run this command in the project, 15 s limit: %s",
                         cmd && *cmd ? cmd : "true");
                what = fb;
            }
            out = ask_yes(o, cb, what, "refused: you did not approve, so nothing ran");
            if (what != fb) free(what);
            if (!out) {
                out = tool_run_command(root, cmd && *cmd ? cmd : "true");
                *ok = out != NULL;
                if (!out) out = strdup("cannot run that command");
            }
        }
    } else {
        out = strdup("there is no tool with that name");
    }
    return out ? out : strdup("the tool returned nothing");
}

/* one tool call from a JSON args object, for the memory check below */
static char *tool_once_cb(agent_opts *o, const char *root, const char *tool, const char *json,
                          int *ok, const agent_cb *cb)
{
    jpairs a;
    memset(&a, 0, sizeof a);
    *ok = 0;
    if (jp_parse_object(json, &a) != 0) return strdup("the check's own args do not parse");
    char at[256];
    char *r = do_tool(o, cb, root, tool, &a, 1, at, sizeof at, ok);
    jp_free(&a);
    return r;
}

static char *tool_once(agent_opts *o, const char *root, const char *tool, const char *json,
                       int *ok)
{
    return tool_once_cb(o, root, tool, json, ok, NULL);
}

/* A vault outside the project: a note written and read back through the tool
 * dispatch, and every way out of the vault refused. --agentcheck calls this. */
int agent_memory_selftest(char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    char root[1024], dir[64], note[128];
    if (!getcwd(root, sizeof root)) { snprintf(err, errcap, "no working directory"); return -1; }
    snprintf(dir, sizeof dir, "/tmp/mh_vault_XXXXXX");
    if (!mkdtemp(dir)) { snprintf(err, errcap, "cannot make a vault folder"); return -1; }

    mh_memory mem;
    memory_init(&mem);
    int rc = -1;
    if (memory_add(&mem, "notes", dir) != 0) {
        snprintf(err, errcap, "a folder that exists was not taken as a vault");
        goto done;
    }
    if (memory_add(&mem, "Bad Name", dir) == 0) {
        snprintf(err, errcap, "a vault name with a space was taken");
        goto done;
    }
    if (memory_add(&mem, "gone", "/tmp/mh_vault_no_such_folder") == 0) {
        snprintf(err, errcap, "a folder that does not exist was taken as a vault");
        goto done;
    }
    /* a name in the list keeps its folder: the second folder is not taken over */
    if (memory_add(&mem, "notes", "/tmp") != MEMORY_DUP) {
        snprintf(err, errcap, "a name already in the list took another folder");
        goto done;
    }
    if (!memory_root(&mem, "notes") || strcmp(memory_root(&mem, "notes"), dir) != 0) {
        snprintf(err, errcap, "the folder of the first vault changed");
        goto done;
    }
    if (memory_add(&mem, "second", "/tmp") != MEMORY_OK ||
        memory_add(&mem, "third", "/tmp") != MEMORY_OK ||
        memory_add(&mem, "fourth", "/tmp") != MEMORY_OK) {
        snprintf(err, errcap, "the list did not take %d vaults", MH_MEMORY_MAX);
        goto done;
    }
    if (memory_add(&mem, "fifth", "/tmp") != MEMORY_BAD) {
        snprintf(err, errcap, "a fifth vault was taken");
        memory_remove(&mem, MH_MEMORY_MAX - 1);
        goto done;
    }

    agent_opts o;
    memset(&o, 0, sizeof o);
    o.allow_write = 1;
    o.allow_command = 1;
    o.mem = &mem;

    int ok = 0;
    char *r = tool_once(&o, root, "write_file",
                        "{\"vault\":\"notes\",\"path\":\"daily.md\","
                        "\"content\":\"# day\\nhello\\n\"}", &ok);
    if (!ok) { snprintf(err, errcap, "write_file in a vault: %s", r ? r : "?"); free(r); goto done; }
    free(r);

    r = tool_once(&o, root, "read_file", "{\"vault\":\"notes\",\"path\":\"daily.md\"}", &ok);
    int same = ok && r && strcmp(r, "# day\nhello\n") == 0;
    if (!same) { snprintf(err, errcap, "read_file in a vault: %s", r ? r : "?"); free(r); goto done; }
    free(r);

    r = tool_once(&o, root, "list_dir", "{\"vault\":\"notes\",\"path\":\".\"}", &ok);
    int seen = ok && r && strstr(r, "daily.md") != NULL;
    if (!seen) { snprintf(err, errcap, "list_dir in a vault did not show the note"); free(r); goto done; }
    free(r);

    /* the ways out of a vault: .. , an absolute path, a link, a bad name */
    static const struct { const char *args, *tool, *what, *want; } outs[] = {
        { "{\"vault\":\"notes\",\"path\":\"../escape.md\"}", "read_file", "a .. path", "refused" },
        { "{\"vault\":\"notes\",\"path\":\"/etc/hostname\"}", "read_file", "an absolute path", "refused" },
        { "{\"vault\":\"nope\",\"path\":\"x.md\"}", "read_file", "an unknown vault", "no memory vault" },
        { "{\"vault\":\"notes\",\"command\":\"true\"}", "run_command", "a command in a vault", "refused" },
    };
    for (size_t i = 0; i < sizeof outs / sizeof outs[0]; i++) {
        r = tool_once(&o, root, outs[i].tool, outs[i].args, &ok);
        int good = !ok && r && strstr(r, outs[i].want) != NULL;
        if (!good) snprintf(err, errcap, "%s was not refused: %s", outs[i].what, r ? r : "?");
        free(r);
        if (!good) goto done;
    }

    snprintf(note, sizeof note, "%s/link.md", dir);
    unlink(note);
    if (symlink("/etc/hostname", note) == 0) {
        r = tool_once(&o, root, "read_file", "{\"vault\":\"notes\",\"path\":\"link.md\"}", &ok);
        int good = !ok && r && strstr(r, "refused") != NULL;
        if (!good) snprintf(err, errcap, "a link out of a vault was followed");
        free(r);
        unlink(note);
        if (!good) goto done;
    }

    /* the prompt names the vault, so the model knows it is there */
    {
        char sys[4096];
        agent_system_prompt_mem(1, 1, &mem, sys, sizeof sys);
        if (!strstr(sys, "notes") || !strstr(sys, dir)) {
            snprintf(err, errcap, "the system prompt does not name the vault");
            goto done;
        }
    }
    rc = 0;

done:
    snprintf(note, sizeof note, "%s/daily.md", dir);
    unlink(note);
    memory_init(&mem);
    rmdir(dir);
    return rc;
}

/* the hook the approval check asks, and what it saw */
static int g_appr_allow, g_appr_calls;
static char g_appr_last[8192];   /* big enough for a long command, shown whole */

static int appr_hook(void *ud, const char *what)
{
    (void)ud;
    g_appr_calls++;
    snprintf(g_appr_last, sizeof g_appr_last, "%s", what);
    return g_appr_allow;
}

/* A person must say yes before a write or a command: a refused write leaves the
 * file alone, a refused command does not run, and the preview names the target.
 * --agentcheck calls this. */
int agent_approve_selftest(char *err, size_t errcap)
{
    if (err && errcap) err[0] = 0;
    char dir[] = "/tmp/mh_appr_XXXXXX";
    if (!mkdtemp(dir)) { snprintf(err, errcap, "cannot make a work folder"); return -1; }
    char note[128], two[128], three[128];
    snprintf(note, sizeof note, "%s/note.txt", dir);
    snprintf(two, sizeof two, "%s/two.txt", dir);
    snprintf(three, sizeof three, "%s/three.txt", dir);
    int rc = -1, ok = 0;
    char *r;

    agent_opts o;
    memset(&o, 0, sizeof o);
    o.allow_write = 1;
    o.allow_command = 1;
    o.approve = 1;
    agent_cb cb;
    memset(&cb, 0, sizeof cb);
    cb.on_approve = appr_hook;

    /* no: the file is not touched, and the question named it */
    g_appr_allow = 0;
    g_appr_calls = 0;
    g_appr_last[0] = 0;
    r = tool_once_cb(&o, dir, "write_file", "{\"path\":\"note.txt\",\"content\":\"hello\"}",
                     &ok, &cb);
    if (ok || !r || !strstr(r, "did not approve")) {
        snprintf(err, errcap, "a refused write was not refused: %s", r ? r : "?");
        free(r);
        goto done;
    }
    free(r);
    if (access(note, F_OK) == 0) {
        snprintf(err, errcap, "a refused write touched the file");
        goto done;
    }
    if (g_appr_calls != 1 || !strstr(g_appr_last, "note.txt") ||
        !strstr(g_appr_last, "project")) {
        snprintf(err, errcap, "the write question did not say what it would do: %s", g_appr_last);
        goto done;
    }
    /* the question shows the content, not only the size, and says the file is new */
    if (!strstr(g_appr_last, "hello") || !strstr(g_appr_last, "does not exist yet")) {
        snprintf(err, errcap, "the write question did not show the content: %s", g_appr_last);
        goto done;
    }

    /* yes: the write runs, and the file is there */
    g_appr_allow = 1;
    r = tool_once_cb(&o, dir, "write_file", "{\"path\":\"note.txt\",\"content\":\"hello\"}",
                     &ok, &cb);
    if (!ok) {
        snprintf(err, errcap, "an approved write did not run: %s", r ? r : "?");
        free(r);
        goto done;
    }
    free(r);
    if (access(note, F_OK) != 0) {
        snprintf(err, errcap, "an approved write did not touch the file");
        goto done;
    }

    /* a write over a file that is there shows the lines that change, and keeps
     * the size and the line count of the file as it is now */
    g_appr_allow = 0;
    g_appr_calls = 0;
    g_appr_last[0] = 0;
    r = tool_once_cb(&o, dir, "write_file", "{\"path\":\"note.txt\",\"content\":\"hello there\"}",
                     &ok, &cb);
    free(r);
    if (g_appr_calls != 1 || !strstr(g_appr_last, "exists now, 5 bytes, 1 line") ||
        !strstr(g_appr_last, "-     1  hello") || !strstr(g_appr_last, "+     1  hello there")) {
        snprintf(err, errcap, "the question for a replaced file did not show the change: %s",
                 g_appr_last);
        goto done;
    }
    if (access(note, F_OK) != 0) {
        snprintf(err, errcap, "a refused rewrite touched the file");
        goto done;
    }

    /* a command gets the same question, and the question shows the command */
    g_appr_allow = 0;
    g_appr_calls = 0;
    g_appr_last[0] = 0;
    r = tool_once_cb(&o, dir, "run_command", "{\"command\":\"echo hi\"}", &ok, &cb);
    if (ok || !r || !strstr(r, "did not approve")) {
        snprintf(err, errcap, "a refused command was not refused: %s", r ? r : "?");
        free(r);
        goto done;
    }
    free(r);
    if (g_appr_calls != 1 || !strstr(g_appr_last, "echo hi")) {
        snprintf(err, errcap, "the command question did not show the command: %s", g_appr_last);
        goto done;
    }

    /* a long command is shown whole, not cut at a fixed number of bytes */
    {
        char cmd[1200], js[1400];
        size_t k = (size_t)snprintf(cmd, sizeof cmd, "echo ");
        for (int i = 0; i < 900 && k < sizeof cmd - 2; i++) cmd[k++] = 'a';
        cmd[k] = 0;
        snprintf(js, sizeof js, "{\"command\":\"%s\"}", cmd);
        g_appr_allow = 0;
        g_appr_calls = 0;
        g_appr_last[0] = 0;
        r = tool_once_cb(&o, dir, "run_command", js, &ok, &cb);
        free(r);
        if (g_appr_calls != 1 || !strstr(g_appr_last, cmd) || strlen(g_appr_last) < 900) {
            snprintf(err, errcap,
                     "a %zu byte command was not shown whole in the question (%zu bytes shown)",
                     strlen(cmd), strlen(g_appr_last));
            goto done;
        }
    }
    g_appr_allow = 1;
    r = tool_once_cb(&o, dir, "run_command", "{\"command\":\"echo hi\"}", &ok, &cb);
    if (!ok || !r || !strstr(r, "hi")) {
        snprintf(err, errcap, "an approved command did not run: %s", r ? r : "?");
        free(r);
        goto done;
    }
    free(r);

    /* approval off means the hook is not asked at all */
    o.approve = 0;
    g_appr_calls = 0;
    r = tool_once_cb(&o, dir, "write_file", "{\"path\":\"two.txt\",\"content\":\"x\"}",
                     &ok, &cb);
    if (!ok || g_appr_calls != 0) {
        snprintf(err, errcap, "approval off still asked the hook");
        free(r);
        goto done;
    }
    free(r);

    /* approval on with no one to ask refuses rather than runs */
    o.approve = 1;
    r = tool_once(&o, dir, "write_file", "{\"path\":\"three.txt\",\"content\":\"x\"}", &ok);
    if (ok || !r || !strstr(r, "no way to ask")) {
        snprintf(err, errcap, "a write with no one to ask was not refused: %s", r ? r : "?");
        free(r);
        goto done;
    }
    free(r);
    rc = 0;

done:
    unlink(note);
    unlink(two);
    unlink(three);
    rmdir(dir);
    return rc;
}

int agent_run(mh_session *s, const char *task, const agent_opts *o,
              const agent_cb *cb, char *final_text, size_t cap,
              char *err, size_t errcap)
{
    if (final_text && cap) final_text[0] = 0;
    if (err && errcap) err[0] = 0;
    if (!s || !task) { snprintf(err, errcap, "nothing to do"); return -1; }

    char root[1024];
    if (!getcwd(root, sizeof root)) { snprintf(err, errcap, "no working directory"); return -1; }

    char system[4096];
    agent_system_prompt_mem(o->allow_write, o->allow_command, o->mem, system, sizeof system);

    mh_msg msgs[MAX_MSGS];
    char *owned[MAX_MSGS];
    int n_msg = 0, n_owned = 0;
    memset(owned, 0, sizeof owned);
    char *task_copy = strdup(task);
    if (!task_copy) { snprintf(err, errcap, "out of memory"); return -1; }
    owned[n_owned++] = task_copy;
    msgs[n_msg].role = "user";
    msgs[n_msg].content = task_copy;
    n_msg++;

    int max_steps = o->max_steps < 1 ? 1 : (o->max_steps > 12 ? 12 : o->max_steps);
    int max_tokens = o->max_tokens > 0 ? o->max_tokens : 512;
    size_t prompt_cap = (size_t)(o->n_ctx > 0 ? o->n_ctx : 1024) * 3;
    char *prompt = malloc(prompt_cap + 8192);
    char *reply = malloc((size_t)max_tokens * 8 + 4096);
    int steps = 1, rc = 0;
    mh_stats last_st;

    if (!prompt || !reply) { snprintf(err, errcap, "out of memory"); rc = -1; goto out; }

    for (steps = 1; steps <= max_steps; steps++) {
        if (cb && cb->cancelled && cb->cancelled(cb->ud)) { rc = -3; goto out; }
        if (cb && cb->on_step) cb->on_step(cb->ud, steps, max_steps);

        /* The log outgrew the context. Summarize the older half once: a second
         * summary would cost another model round trip for less to say. After
         * that the oldest exchange is dropped, which is free. */
        int summarized = 0;
        for (;;) {
            session_render(s, system, msgs, n_msg, prompt, prompt_cap + 8192);
            if (strlen(prompt) <= prompt_cap || n_msg <= 1) break;
            if (compact_log(s, o, cb, msgs, &n_msg, owned, &n_owned, !summarized)) {
                summarized = 1;
                continue;
            }
            break;
        }

        buf thought = { 0 };
        stream_ctx sc = { cb, &thought };
        mh_gen_cb g = { on_token, NULL, &sc };
        reply[0] = 0;
        int arc = session_ask(s, prompt, max_tokens, o->temp, o->top_p, o->greedy,
                              &g, &last_st, reply, (size_t)max_tokens * 8 + 4096,
                              err, errcap);
        last_st.n_prompt = last_st.n_prompt;
        if (arc == -3) { buf_free(&thought); rc = -3; goto out; }
        if (arc == -2) {
            /* one more squeeze, then try the same step again */
            buf_free(&thought);
            if (compact_log(s, o, cb, msgs, &n_msg, owned, &n_owned, 1)) {
                steps--;
                continue;
            }
            if (n_msg > 1) {
                int drop = 1;
                while (drop < n_msg - 1 && msgs[drop].role && strcmp(msgs[drop].role, "user") != 0)
                    drop++;
                memmove(msgs, msgs + drop, sizeof(mh_msg) * (size_t)(n_msg - drop));
                n_msg -= drop;
                steps--;
                continue;
            }
            rc = -2;
            goto out;
        }
        if (arc != 0) { buf_free(&thought); rc = -1; goto out; }

        /* the reply is history from here on */
        char *keep_reply = strdup(reply);
        if (!keep_reply) { buf_free(&thought); snprintf(err, errcap, "out of memory"); rc = -1; goto out; }
        /* The log is full: the oldest exchange goes. A reply that is dropped
         * here but whose tool result follows would leave the model repeating a
         * call it never saw answered, so room is made before both are added. */
        if (n_msg >= MAX_MSGS) {
            int drop = 1;
            while (drop < n_msg - 1 && msgs[drop].role &&
                   strcmp(msgs[drop].role, "user") != 0) drop++;
            memmove(msgs, msgs + drop, sizeof(mh_msg) * (size_t)(n_msg - drop));
            n_msg -= drop;
            owned_prune(owned, &n_owned, msgs, n_msg);
        }
        if (n_owned < MAX_MSGS) owned[n_owned++] = keep_reply;
        msgs[n_msg].role = "assistant";
        msgs[n_msg].content = keep_reply;
        n_msg++;

        const char *call = find_call(reply);
        if (!call) {
            if (final_text) snprintf(final_text, cap, "%s", reply);
            if (cb && cb->on_done) cb->on_done(cb->ud, reply, steps, &last_st);
            buf_free(&thought);
            rc = 0;
            goto out;
        }

        /* The call line carries a file's content for write_file, so it is as
         * long as the model sent it. A fixed buffer would cut the closing
         * quote and turn a real write into an empty file. */
        size_t call_len = 0;
        while (call[call_len] && call[call_len] != '\n') call_len++;
        if (call_len > 2u * 1024u * 1024u) {
            if (cb && cb->on_result) cb->on_result(cb->ud, "?", 0, "the tool line is over 2 MB");
            buf_free(&thought);
            continue;
        }
        char *callbuf = malloc(call_len + 1);
        if (!callbuf) { snprintf(err, errcap, "out of memory"); rc = -1; goto out; }
        memcpy(callbuf, call, call_len);
        callbuf[call_len] = 0;
        const char *brace = strchr(callbuf, '{');
        jpairs top, a;
        memset(&top, 0, sizeof top);
        memset(&a, 0, sizeof a);
        int parsed = brace && jp_parse_object(brace, &top) == 0;
        const char *tool = parsed ? jp_get(&top, "tool") : NULL;
        const char *argsobj = parsed ? jp_get_obj(&top, "args") : NULL;
        int have_args = argsobj && jp_parse_object(argsobj, &a) == 0;
        if (!tool || !*tool) {
            if (cb && cb->on_result) cb->on_result(cb->ud, "?", 0, "the tool line was not readable");
            jp_free(&top);
            if (have_args) jp_free(&a);
            free(callbuf);
            buf_free(&thought);
            continue;
        }
        char argtext[512];
        int ok = 0;
        char *out_text = do_tool(o, cb, root, tool, &a, have_args, argtext, sizeof argtext, &ok);
        if (cb && cb->on_tool) cb->on_tool(cb->ud, tool, argtext);
        out_text = clamp_output(out_text);
        if (cb && cb->on_result) cb->on_result(cb->ud, tool, ok, out_text);

        /* the result goes back as the next user message */
        size_t need = strlen(out_text) + 256;
        char *msg = malloc(need);
        if (!msg) { free(out_text); buf_free(&thought); snprintf(err, errcap, "out of memory"); rc = -1; goto out; }
        snprintf(msg, need, "TOOL_RESULT %s\n%s\n\nContinue. Reply with the answer and no tool line when the task is done.",
                 tool, out_text);
        free(out_text);
        jp_free(&top);
        if (have_args) jp_free(&a);
        free(callbuf);
        if (n_msg >= MAX_MSGS) {
            int drop = 1;
            while (drop < n_msg - 1 && msgs[drop].role &&
                   strcmp(msgs[drop].role, "user") != 0) drop++;
            memmove(msgs, msgs + drop, sizeof(mh_msg) * (size_t)(n_msg - drop));
            n_msg -= drop;
            owned_prune(owned, &n_owned, msgs, n_msg);
        }
        if (n_owned < MAX_MSGS) owned[n_owned++] = msg;
        msgs[n_msg].role = "user";
        msgs[n_msg].content = msg;
        n_msg++;
        buf_free(&thought);
        if (steps == max_steps) {
            /* out of steps with a tool call in hand: report what we have */
            if (final_text) snprintf(final_text, cap, "%s", "stopped after the step limit");
            if (cb && cb->on_done) cb->on_done(cb->ud, final_text ? final_text : "", steps, &last_st);
        }
    }
    rc = 0;

out:
    for (int i = 0; i < n_owned; i++) free(owned[i]);
    free(prompt);
    free(reply);
    return rc;
}
