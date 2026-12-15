#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
/* toolcheck.c - the tool call parser, checked without a model.
 *
 * The agent trusts this reader with the arguments of every tool call, so it is
 * checked on its own: a "path" inside file content must not be read as the
 * path, an empty string is a value, and escapes are decoded.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>

#include "app/jparse.h"
#include "app/pathsafe.h"
#include "app/sandbox.h"
#include "app/session.h"
#include "app/toolcheck.h"

static int fails;

/* --- chat templates -------------------------------------------------------- *
 *
 * The --chat path once sent the typed line to the model as a plain completion.
 * A Mistral file then answered by repeating the question. Nothing failed: the
 * text was valid, it was only not the format the model was trained on. These
 * cases pin what every family writes for one turn, so a raw prompt on that path
 * fails a check here instead of showing up later as a bad answer. */
static int chat_render_check(void)
{
    static const struct { const char *family, *want; } cases[] = {
        { "chatml",   "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n" },
        { "gemma",    "<start_of_turn>user\nping<end_of_turn>\n<start_of_turn>model\n" },
        { "gemma-4",  "<|turn>user\nping<turn|>\n<|turn>model\n" },
        { "mistral",  "[INST] ping [/INST]" },
        { "deepseek", "You are an AI programming assistant, utilizing the Deepseek Coder model, "
                      "developed by Deepseek Company, and you only answer questions related to "
                      "computer science. For politically sensitive questions, security and privacy "
                      "issues, and other non-computer science questions, you will refuse to answer\n"
                      "### Instruction:\nping\n### Response:\n" },
        { "kimi",     "<|im_system|>system<|im_middle|>You are a helpful assistant"
                      "<|im_end|><|im_user|>user<|im_middle|>ping<|im_end|>"
                      "<|im_assistant|>assistant<|im_middle|>" },
        { "qwen2.5",  "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
                      "You are a helpful assistant.<|im_end|>\n"
                      "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n" },
    };
    mh_msg m[1] = { { "user", "ping" } };
    char out[1024];
    int bad = 0;

    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        if (session_render_family(cases[i].family, NULL, m, 1, out, sizeof out) != 0) {
            printf("  chat render: FAIL no family called \"%s\"\n", cases[i].family);
            bad++;
        } else if (strcmp(out, cases[i].want) != 0) {
            printf("  chat render: FAIL %s wrote \"%s\", wanted \"%s\"\n",
                   cases[i].family, out, cases[i].want);
            bad++;
        }
    }

    /* a second turn keeps the first one and still ends at the marker */
    {
        mh_msg mm[3] = { { "user", "ping" }, { "assistant", "pong" }, { "user", "ping2" } };
        if (session_render_family("mistral", NULL, mm, 3, out, sizeof out) != 0 ||
            strcmp(out, "[INST] ping [/INST] pong</s>\n[INST] ping2 [/INST]") != 0) {
            printf("  chat render: FAIL mistral, two turns wrote \"%s\"\n", out);
            bad++;
        }
    }

    /* a given system message replaces the qwen2.5 default line */
    {
        if (session_render_family("qwen2.5", "SYS", m, 1, out, sizeof out) != 0 ||
            strcmp(out, "<|im_start|>system\nSYS<|im_end|>\n"
                        "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n") != 0) {
            printf("  chat render: FAIL qwen2.5 with a system message wrote \"%s\"\n", out);
            bad++;
        }
    }

    /* an unknown name is refused, not rendered as some default family */
    if (session_render_family("nope", NULL, m, 1, out, sizeof out) == 0) {
        printf("  chat render: FAIL an unknown family name was accepted\n");
        bad++;
    }

    if (bad) {
        fails += bad;
        printf("  chat render: FAIL %d case(s)\n", bad);
    } else {
        printf("  chat render: ok   %d families write their own turn, and a second turn\n"
               "                    keeps the first\n",
               (int)(sizeof cases / sizeof cases[0]));
    }
    return bad;
}

static void chk(const char *what, const char *got, const char *want)
{
    if (!got || strcmp(got, want) != 0) {
        printf("  tool parser: FAIL %s: got \"%s\" want \"%s\"\n",
               what, got ? got : "(null)", want);
        fails++;
    } else {
        printf("  tool parser: ok   %s\n", what);
    }
}

int run_toolcheck(void)
{
    fails = 0;
    jpairs top, a;

    const char *line =
        "TOOL_CALL {\"tool\":\"write_file\",\"args\":{\"path\":\"a.txt\","
        "\"content\":\"x {\\\"path\\\":\\\"b.txt\\\"} y\",\"count\":7}}";
    const char *brace = strchr(line, '{');
    if (!brace || jp_parse_object(brace, &top) != 0) {
        printf("  tool parser: FAIL the call line does not parse\n");
        return 1;
    }
    chk("tool name", jp_get(&top, "tool"), "write_file");
    const char *ao = jp_get_obj(&top, "args");
    if (!ao || jp_parse_object(ao, &a) != 0) {
        printf("  tool parser: FAIL the args object does not parse\n");
        jp_free(&top);
        return 1;
    }
    chk("path is the outer key", jp_get(&a, "path"), "a.txt");
    chk("content keeps its braces", jp_get(&a, "content"), "x {\"path\":\"b.txt\"} y");
    chk("a number arrives as text", jp_get(&a, "count"), "7");
    jp_free(&top);
    jp_free(&a);

    const char *empty = "{\"tool\":\"write_file\",\"args\":{\"path\":\"e.txt\",\"content\":\"\"}}";
    if (jp_parse_object(empty, &top) == 0 && jp_parse_object(jp_get_obj(&top, "args"), &a) == 0) {
        chk("empty content is a value", jp_get(&a, "content"), "");
        jp_free(&a);
    } else {
        printf("  tool parser: FAIL the empty content object does not parse\n");
        fails++;
    }
    jp_free(&top);

    const char *esc = "{\"args\":{\"content\":\"a\\u00e9b\\n\\u00e8\"}}";
    if (jp_parse_object(esc, &top) == 0 && jp_parse_object(jp_get_obj(&top, "args"), &a) == 0) {
        chk("unicode escapes", jp_get(&a, "content"), "a\xC3\xA9" "b\n\xC3\xA8");
        jp_free(&a);
    } else {
        printf("  tool parser: FAIL the escape object does not parse\n");
        fails++;
    }
    jp_free(&top);

    /* A write call far bigger than any fixed buffer. Two things are checked:
     * a value stored before a big one must still read back (the old shared
     * arena realloc'd and left it dangling), and the whole content must be
     * there, not cut at a buffer edge. */
    {
        const size_t n = 12288;   /* 12 KB, the size that broke the old arena */
        const char *head = "{\"tool\":\"write_file\",\"args\":{\"path\":\"big.txt\",\"content\":\"";
        const char *tail = "\",\"note\":\"after\"}}";
        size_t hl = strlen(head), cap = hl + n + strlen(tail) + 1;
        char *line = malloc(cap);
        jpairs big, ba;
        memset(&big, 0, sizeof big);
        memset(&ba, 0, sizeof ba);
        if (!line) {
            printf("  tool parser: FAIL no memory for the big call\n");
            fails++;
        } else {
            memcpy(line, head, hl);
            for (size_t i = 0; i < n; i++) line[hl + i] = (char)('a' + (int)(i % 26));
            memcpy(line + hl + n, tail, strlen(tail) + 1);
            if (jp_parse_object(line, &big) != 0 ||
                jp_parse_object(jp_get_obj(&big, "args"), &ba) != 0) {
                printf("  tool parser: FAIL the 12 KB call does not parse\n");
                fails++;
            } else {
                const char *c = jp_get(&ba, "content");
                chk("path survives a 12 KB value", jp_get(&ba, "path"), "big.txt");
                chk("tool name survives it", jp_get(&big, "tool"), "write_file");
                chk("12 KB content is whole", c && strlen(c) == n ? "ok" : "short", "ok");
                chk("a value after it still reads", jp_get(&ba, "note"), "after");
                jp_free(&ba);
            }
            jp_free(&big);
            free(line);
        }
    }

    /* A write with no content field must read back as absent, so the caller
     * refuses it instead of writing an empty file over the old one. */
    {
        const char *e2 = "{\"tool\":\"write_file\",\"args\":{\"path\":\"x.txt\"}}";
        jpairs t2, a2;
        memset(&t2, 0, sizeof t2);
        memset(&a2, 0, sizeof a2);
        if (jp_parse_object(e2, &t2) == 0 && jp_parse_object(jp_get_obj(&t2, "args"), &a2) == 0) {
            chk("path without content", jp_get(&a2, "path"), "x.txt");
            if (jp_get(&a2, "content") == NULL) printf("  tool parser: ok   no content reads as absent\n");
            else { printf("  tool parser: FAIL no content did not read as absent\n"); fails++; }
            jp_free(&a2);
        } else {
            printf("  tool parser: FAIL the no content object does not parse\n");
            fails++;
        }
        jp_free(&t2);
    }

    /* A link inside the project must not reach outside it. The check looks at
     * the file the kernel would open, not at the text of the path. */
    {
        char root[] = "/tmp/mh_pc_XXXXXX", out[] = "/tmp/mh_out_XXXXXX";
        char cwd[4096], a[4096], b[4096];
        if (!getcwd(cwd, sizeof cwd) || !mkdtemp(root) || !mkdtemp(out)) {
            printf("  tool parser: FAIL cannot make the test folders\n");
            fails++;
        } else {
            snprintf(a, sizeof a, "%s/keep.txt", root);
            FILE *f = fopen(a, "w");
            if (f) { fputs("inside\n", f); fclose(f); }
            snprintf(a, sizeof a, "%s/secret.txt", out);
            f = fopen(a, "w");
            if (f) { fputs("outside\n", f); fclose(f); }
            snprintf(a, sizeof a, "%s/outlink", root);
            snprintf(b, sizeof b, "%s", out);
            if (symlink(b, a) != 0) { printf("  tool parser: FAIL cannot make the link out\n"); fails++; }
            snprintf(a, sizeof a, "%s/inlink", root);
            if (symlink("keep.txt", a) != 0) { printf("  tool parser: FAIL cannot make the link in\n"); fails++; }

            static const struct { const char *what, *path; int want; } cs[] = {
                { "a file inside the project", "keep.txt", 1 },
                { "the project root itself", ".", 1 },
                { "a new file in a folder not made yet", "new/notes.md", 1 },
                { "the file a link reaches outside", "outlink/secret.txt", 0 },
                { "a new file through that link", "outlink/new.log", 0 },
                { "the link itself", "outlink", 0 },
                { "a link that stays inside", "inlink", 1 },
                { "a path with dot dot", "../etc/passwd", 0 },
                { "an absolute path", "/etc/passwd", 0 },
            };
            if (chdir(root) != 0) {
                printf("  tool parser: FAIL cannot enter the test folder\n");
                fails++;
            } else {
                int bad = 0;
                char got[4096];
                for (size_t i = 0; i < sizeof cs / sizeof cs[0]; i++) {
                    if (mh_resolve_inside(root, cs[i].path, got, sizeof got) != cs[i].want) {
                        printf("  path check: FAIL %s (%s)\n", cs[i].what, cs[i].path);
                        fails++;
                        bad = 1;
                    }
                }
                /* the answer is the path to open, and it has no link left in
                 * it: swap the link for one that points outside, and the path
                 * this call handed back still names the file that was checked */
                char first[4096];
                if (!mh_resolve_inside(root, "inlink", first, sizeof first) ||
                    strstr(first, "inlink") != NULL || strstr(first, "keep.txt") == NULL) {
                    printf("  path check: FAIL the answer still names the link (%s)\n", first);
                    fails++;
                    bad = 1;
                } else {
                    char sec[4096], lnk[4096];
                    snprintf(sec, sizeof sec, "%s/secret.txt", out);
                    snprintf(lnk, sizeof lnk, "%s/inlink", root);
                    unlink(lnk);
                    if (symlink(sec, lnk) == 0) {
                        char line[64] = { 0 };
                        FILE *g = fopen(first, "r");
                        if (!g || !fgets(line, sizeof line, g)) {
                            printf("  path check: FAIL cannot reopen the resolved path\n");
                            fails++;
                            bad = 1;
                        } else if (strncmp(line, "inside", 6) != 0) {
                            printf("  path check: FAIL a swapped link was followed (%s)\n", line);
                            fails++;
                            bad = 1;
                        }
                        if (g) fclose(g);
                    } else {
                        printf("  path check: FAIL cannot swap the link\n");
                        fails++;
                        bad = 1;
                    }
                }
                /* the root and a file in a folder that does not exist yet get
                 * a full resolved path back, joined to it */
                if (!mh_resolve_inside(root, ".", got, sizeof got) || strcmp(got, root) != 0) {
                    printf("  path check: FAIL the root does not resolve to itself (%s)\n", got);
                    fails++;
                    bad = 1;
                }
                char want_new[4096];
                snprintf(want_new, sizeof want_new, "%s/new/notes.md", root);
                if (!mh_resolve_inside(root, "new/notes.md", got, sizeof got) ||
                    strcmp(got, want_new) != 0) {
                    printf("  path check: FAIL a new file in a new folder got %s\n", got);
                    fails++;
                    bad = 1;
                }
                if (!bad)
                    printf("  path check: ok   %d cases, the answer is the resolved path\n",
                           (int)(sizeof cs / sizeof cs[0]));
                if (chdir(cwd) != 0) { /* nothing to do, the run ends here */ }
            }
            snprintf(a, sizeof a, "%s/outlink", root); unlink(a);
            snprintf(a, sizeof a, "%s/inlink", root); unlink(a);
            snprintf(a, sizeof a, "%s/keep.txt", root); unlink(a);
            rmdir(root);
            snprintf(a, sizeof a, "%s/secret.txt", out); unlink(a);
            rmdir(out);
        }
    }

    /* run_command puts its shell under the same cage. This calls the function
     * agent.c calls, in a child, and asks it what it can still reach. */
    {
        char proj[] = "/tmp/mh_sb_XXXXXX";
        const char *home = getenv("HOME");
        if (!home || !mkdtemp(proj)) {
            printf("  command cage: FAIL cannot make the test folder\n");
            fails++;
        } else {
            char inside[4096], outwrite[4096], all[2048] = { 0 };
            snprintf(inside, sizeof inside, "%s/inside.txt", proj);
            snprintf(outwrite, sizeof outwrite, "%s/mh_probe_%d.txt", home, (int)getpid());
            int pfd[2];
            if (pipe(pfd) != 0) {
                printf("  command cage: FAIL no pipe\n");
                fails++;
                rmdir(proj);
            } else {
                pid_t pid = fork();
                if (pid == 0) {
                    close(pfd[0]);
                    if (chdir(proj) != 0) _exit(1);
                    char serr[256];
                    if (mh_sandbox_apply(proj, serr, sizeof serr) != 0) {
                        dprintf(pfd[1], "apply %s\n", serr);
                        _exit(1);
                    }
                    int fd = open("inside.txt", O_CREAT | O_WRONLY, 0644);
                    dprintf(pfd[1], "inside %s\n", fd >= 0 ? "yes" : "no");
                    if (fd >= 0) close(fd);
                    fd = open(outwrite, O_CREAT | O_WRONLY, 0644);
                    dprintf(pfd[1], "home_write %s\n", fd >= 0 ? "yes" : "no");
                    if (fd >= 0) close(fd);
                    DIR *d = opendir(home);
                    dprintf(pfd[1], "home_list %s\n", d ? "yes" : "no");
                    if (d) closedir(d);
                    fd = open("/etc/hostname", O_RDONLY);
                    dprintf(pfd[1], "sys_read %s\n", fd >= 0 ? "yes" : "no");
                    if (fd >= 0) close(fd);
                    /* /proc shows the host and holds files that never end */
                    fd = open("/proc/self/cmdline", O_RDONLY);
                    dprintf(pfd[1], "proc_read %s\n", fd >= 0 ? "yes" : "no");
                    if (fd >= 0) close(fd);
                    d = opendir("/proc");
                    dprintf(pfd[1], "proc_list %s\n", d ? "yes" : "no");
                    if (d) closedir(d);
                    /* /sys: the host's own facts (cpu set, serial, MAC) */
                    fd = open("/sys/devices/system/cpu/online", O_RDONLY);
                    dprintf(pfd[1], "sys_fact %s\n", fd >= 0 ? "yes" : "no");
                    if (fd >= 0) close(fd);
                    d = opendir("/sys");
                    dprintf(pfd[1], "sys_list %s\n", d ? "yes" : "no");
                    if (d) closedir(d);
                    /* /run: other sessions, and sockets and fifos */
                    d = opendir("/run");
                    dprintf(pfd[1], "run_list %s\n", d ? "yes" : "no");
                    if (d) closedir(d);
                    /* a program still starts and works with those three shut */
                    dup2(pfd[1], STDOUT_FILENO);
                    dup2(pfd[1], STDERR_FILENO);
                    execl("/bin/bash", "bash", "-c",
                          "echo bash ok; cat /etc/hostname >/dev/null && echo etc ok; "
                          "if ls /proc /sys /run >/dev/null 2>&1; then echo host up; "
                          "else echo host shut; fi", (char *)NULL);
                    _exit(127);
                }
                close(pfd[1]);
                size_t got = 0;
                ssize_t k;
                while ((k = read(pfd[0], all + got, sizeof all - 1 - got)) > 0) got += (size_t)k;
                all[got] = 0;
                close(pfd[0]);
                while (pid > 0 && waitpid(pid, NULL, 0) < 0 && errno == EINTR) { }

                static const struct { const char *seen, *what; } cs[] = {
                    { "inside yes", "a write inside the project is allowed" },
                    { "home_write no", "a write in the home folder is refused" },
                    { "home_list no", "the home folder cannot be listed" },
                    { "sys_read yes", "the system folders stay readable" },
                    { "proc_read no", "/proc files cannot be read" },
                    { "proc_list no", "/proc cannot be listed" },
                    { "sys_fact no", "/sys facts cannot be read" },
                    { "sys_list no", "/sys cannot be listed" },
                    { "run_list no", "/run cannot be listed" },
                    { "bash ok", "a shell still starts in the cage" },
                    { "etc ok", "a command still reads /etc" },
                    { "host shut", "the host folders are shut" },
                };
                int bad = 0;
                for (size_t i = 0; i < sizeof cs / sizeof cs[0]; i++) {
                    if (!strstr(all, cs[i].seen)) {
                        printf("  command cage: FAIL %s\n", cs[i].what);
                        fails++;
                        bad = 1;
                    }
                }
                if (!bad)
                    printf("  command cage: ok   %d cases, the shell cannot leave the project\n",
                           (int)(sizeof cs / sizeof cs[0]));
                unlink(outwrite);
                unlink(inside);
                rmdir(proj);
            }
        }
    }

    chat_render_check();

    printf("  tool parser: %s\n", fails ? "FAIL" : "pass");
    return fails;
}
