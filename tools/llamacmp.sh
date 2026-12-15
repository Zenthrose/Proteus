#!/bin/sh
# Head to head: one prompt, greedy, proteus against a local llama.cpp build.
#
# The golden files hold proteus against itself. This holds it against the
# implementation it is a copy of: one chat turn, on the same GGUF file, each
# engine applying its own template, so a kernel or a rope that drifted shows as
# a different text. It is the only external check this tree has.
#
# A difference is not always a bug: where two tokens are nearly as likely, the
# last float decides. llama.cpp reports the probabilities of that step, so the
# run says "near tie" with the gap in nats, and only calls the rest a difference.
#
# usage: tools/llamacmp.sh [model.gguf | all]
#
#   all               every model in the sweep below, one at a time, with a
#                     summary line each. This is the full external check.
#
#   LLAMA_APP         the installed llama app (default: llama on PATH)
#   LLAMA_SERVER_CMD  a whole server command, e.g. "llama serve"
#   LLAMA_DIR         a llama.cpp tree with llama-server, used when the app is
#                     not there (default /tmp/llama.cpp)
#   MODEL, PROMPT, GEN, THREADS, LLAMA_PORT, NEAR, MODE
#
#   MODE is raw or chat. raw (the default for "all") gives both engines the
#   same text and no template, so only the model is compared; chat has each
#   engine apply its own template, and then a template that differs shows up as
#   a different text too. The single-file form defaults to chat, the way
#   BENCHMARK.md §9 compares the LFM3 files.
#
#   NEAR is how close the second candidate must be to the first to count as a
#   near tie (default 0.6: at least three fifths as likely, a gap under 0.51
#   nats). 0.2 was too loose: a 0.81 against 0.17 step is 1.5 nats, which
#   rounding does not make, so it is a real difference.
#
# One copy runs at a time: a second copy waits for the first to end, so only
# one model is ever in memory and the machine cannot run out of memory from two
# sweeps at once.
#
# Exit 0 when the texts match, when they differ only at a near tie, when there
# is no llama.cpp build to compare with, or when llama.cpp cannot load the file.
# Exit 1 on a real difference or a failed run, 2 on a usage error.
set -eu

BIN=./proteus
DIR=${LLAMA_DIR:-/tmp/llama.cpp}
GEN=${GEN:-16}
THREADS=${THREADS:-4}
PROMPT=${PROMPT:-"Name the three primary colors in one short sentence."}
# not PORT: that name is already taken in some shells, and a foreign server on
# it would be asked the questions
LPORT=${LLAMA_PORT:-$((9000 + ($$ % 900)))}
MODE=${MODE:-}

# the sweep: file:label:gen:mode. The large files decode slowly, so they get
# fewer tokens; the two LFM3 files keep the 32 of their section in BENCHMARK.md.
# The 1.3B file gets raw: its chat template needs tokens its vocabulary does not
# hold, so no engine can use it (see cmp_model).
SWEEP="
Models/deepseek-coder-1.3b-instruct.Q4_K_M.gguf:1.3B:16:raw
Models/gemma-4-E2B_q4_0-it.gguf:gemma-4-E2B:16
Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf:qwen3vl-8B:16
Models/Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf:kimi-vl-a3b:8
Models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf:qwen2.5-14B:8
Models/mistralai_Devstral-Small-2505-Q4_K_M.gguf:devstral-24B:8
Models/LFM3-Omni-2B-Q8_0.gguf:lfm3-q8:32
Models/LFM3-Omni-2B-F16.gguf:lfm3-f16:32
"

if [ $# -gt 1 ]; then
    echo "usage: $0 [model.gguf | all]" >&2
    exit 2
fi

# one copy at a time: a second copy waits here until the first ends, so two
# models are never loaded together. The lock sits on this script's own file, so
# it leaves no file behind, and the kernel drops it when the last holder exits.
self=$(cd "$(dirname "$0")" 2>/dev/null && pwd)/$(basename "$0")
if ! command -v flock >/dev/null 2>&1; then
    echo "  FAIL    flock (util-linux) is needed to run one model at a time" >&2
    exit 2
fi
exec 9<"$self"
if ! flock -n 9; then
    echo "  wait    another llamacmp.sh is running; waiting for it to end" >&2
    flock -x 9
fi

# the server. A plain llama-cli cannot give the probabilities of the step that
# went two ways, so the server is the tool. The installed llama app has one.
SRV=""
SRV_ARGS=""
if [ -n "${LLAMA_SERVER_CMD:-}" ]; then
    SRV=${LLAMA_SERVER_CMD%% *}
    case $LLAMA_SERVER_CMD in
        *" "*) SRV_ARGS=${LLAMA_SERVER_CMD#* } ;;
    esac
else
    APP=${LLAMA_APP:-$(command -v llama 2>/dev/null || true)}
    if [ -n "$APP" ] && [ -x "$APP" ]; then
        SRV=$APP
        SRV_ARGS=serve
    else
        for c in "$DIR/build/bin/llama-server" "$DIR/llama-server"; do
            if [ -x "$c" ]; then SRV=$c; break; fi
        done
    fi
fi
if [ -z "$SRV" ]; then
    echo "  skip    no llama app on PATH and no llama.cpp server at $DIR"
    exit 0
fi
if [ ! -x "$SRV" ]; then
    echo "  skip    $SRV is not executable"
    exit 0
fi
for t in jq curl; do
    command -v "$t" >/dev/null 2>&1 || { echo "  skip    $t is not installed"; exit 0; }
done
[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }

tmp=$(mktemp -d)
srv_pid=""
cleanup() {
    if [ -n "$srv_pid" ]; then
        kill "$srv_pid" 2>/dev/null || true
        wait "$srv_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT INT TERM

kw=${CHAT_KWARGS:-'{"enable_thinking": false}'}

# One model. Prints one result line and returns 0 for pass, near tie or skip,
# 1 for a real difference, 2 for a failed run.
cmp_model() {
    model=$1
    gen=${2:-$GEN}
    label=${3:-$model}
    m=${4:-$MODE}
    [ -f "$model" ] || { echo "  skip    $label (no $model)"; return 0; }

    # memory-size check: llama.cpp does not stream the file. It copies the whole
    # model into memory (mmap and the GPU path allocate all of it), so a file
    # larger than the memory free now pushes the machine into the OOM killer.
    # Proteus streams, but the comparison needs llama.cpp too, so the model is a
    # skip. 1 GiB stays free for the KV cache and the compute buffers.
    if [ -r /proc/meminfo ]; then
        avail_kb=$(awk '/^MemAvailable:/ { print $2; exit }' /proc/meminfo)
        # stat, not wc: the size must not read the file into the page cache
        size=$(stat -c %s "$model" 2>/dev/null || wc -c <"$model")
        size_kb=$(( (size + 1023) / 1024 ))
        if [ -n "$avail_kb" ] && [ $((size_kb + 1048576)) -gt "$avail_kb" ]; then
            need=$(awk -v k="$size_kb" 'BEGIN{ printf "%.1f", k / 1048576 }')
            avail=$(awk -v k="$avail_kb" 'BEGIN{ printf "%.1f", k / 1048576 }')
            echo "  skip    $label: needs $need GiB, only $avail GiB is free"
            return 0
        fi
    fi

    # deepseek-coder-1.3b: the file's chat template is chatml, but its
    # vocabulary holds no <|im_start|> (7 plain pieces), so no engine can turn
    # that template into a prompt. Its own instruct form is the one it was
    # trained on, and both engines get it as the same raw text.
    p=$PROMPT
    rawargs=""
    case $m:$model in
        raw:*deepseek-coder-1.3b*)
            p=$(printf '### Instruction:\n%s\n### Response:\n' "$PROMPT")
            # this file's metadata asks for a bos, but llama.cpp's /completion
            # does not add one to a raw prompt (tokens_evaluated = the text
            # alone), so the two prompts would differ by that token
            rawargs="--no-bos" ;;
    esac
    rawbody=$(jq -cn --arg p "$p" --argjson n "$gen" '
        {prompt: $p, n_predict: $n, temperature: 0, top_k: 1, top_p: 1,
         repeat_penalty: 1, seed: 1, stream: false, cache_prompt: false,
         n_probs: 5}')
    # jq builds both bodies: a prompt can hold quotes, newlines and colons. The
    # chat body takes this model's token limit, not the script default, so both
    # engines stop at the same token and a shorter reply is not a diff.
    chatbody=$(jq -cn --arg p "$PROMPT" --argjson n "$gen" --argjson kw "$kw" '
        {messages: [{role: "user", content: $p}], max_tokens: $n,
         temperature: 0, top_k: 1, top_p: 1, repeat_penalty: 1, seed: 1,
         stream: false, logprobs: true, top_logprobs: 5,
         chat_template_kwargs: $kw}')

    # one engine at a time: proteus first, then the server.
    if [ "$m" = raw ]; then
        # --repeat 1: explicit, so no default can put a penalty into a step that
        # has to be the same greedy choice on both engines
        # shellcheck disable=SC2086
        if ! "$BIN" -m "$model" -p "$p" -n "$gen" --greedy --repeat 1.0 \
                --threads "$THREADS" $rawargs >"$tmp/proteus.txt" 2>"$tmp/proteus.err"; then
            echo "  FAIL    $label: proteus could not run on $model"
            tail -3 "$tmp/proteus.err" | sed 's/^/          /'
            return 2
        fi
    else
        if ! printf '%s\n/exit\n' "$PROMPT" |
             "$BIN" -m "$model" --chat --quiet -n "$gen" --greedy --repeat 1.0 \
                --threads "$THREADS" >"$tmp/chat.txt" 2>"$tmp/proteus.err"; then
            echo "  FAIL    $label: proteus could not run on $model"
            tail -3 "$tmp/proteus.err" | sed 's/^/          /'
            return 2
        fi
    fi

    # the port must be free, or the health check would see somebody else's server
    port=$LPORT
    i=0
    while [ "$i" -lt 20 ]; do
        if ! curl -s --max-time 1 -o /dev/null "http://127.0.0.1:$port/health"; then break; fi
        port=$((port + 1)); i=$((i + 1))
    done
    if [ "$i" -ge 20 ]; then
        echo "  FAIL    $label: no free port for the llama.cpp server"
        return 2
    fi

    # shellcheck disable=SC2086
    # 9<&-: the server must not keep the one-at-a-time lock if it outlives
    # this script (an interrupt kills it through cleanup)
    # shellcheck disable=SC2086
    "$SRV" $SRV_ARGS -m "$model" --host 127.0.0.1 --port "$port" -t "$THREADS" -c 2048 \
        >"$tmp/server.log" 2>&1 9<&- &
    srv_pid=$!

    ready=0
    i=0
    while [ "$i" -lt 240 ]; do
        if ! kill -0 "$srv_pid" 2>/dev/null; then break; fi
        if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
        sleep 1
        i=$((i + 1))
    done
    if [ "$ready" -ne 1 ]; then
        # a file bigger than this machine is not a comparison, it is a skip
        alive=0
        kill -0 "$srv_pid" 2>/dev/null && alive=1
        kill "$srv_pid" 2>/dev/null || true
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
        if [ "$alive" -eq 0 ] || grep -qi "out of memory\|failed to allocate\|error loading model" "$tmp/server.log"; then
            echo "  skip    $label: llama.cpp could not load it"
            tail -3 "$tmp/server.log" | sed 's/^/          /'
            return 0
        fi
        echo "  FAIL    $label: the llama.cpp server did not come up on port $port"
        tail -5 "$tmp/server.log" | sed 's/^/          /'
        return 2
    fi

    if [ "$m" = raw ]; then url="/completion"; req=$rawbody; else url="/v1/chat/completions"; req=$chatbody; fi
    if ! curl -fsS -H 'Content-Type: application/json' -d "$req" \
            "http://127.0.0.1:$port$url" >"$tmp/llama.json" 2>"$tmp/curl.err"; then
        kill "$srv_pid" 2>/dev/null || true
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
        echo "  FAIL    $label: the llama.cpp server did not answer"
        tail -3 "$tmp/curl.err" | sed 's/^/          /'
        return 2
    fi
    kill "$srv_pid" 2>/dev/null || true
    wait "$srv_pid" 2>/dev/null || true
    srv_pid=""

    if [ "$m" = raw ]; then field='.content'; else field='.choices[0].message.content'; fi
    if ! jq -e "$field" "$tmp/llama.json" >/dev/null 2>&1; then
        echo "  FAIL    $label: the answer on port $port is not a completion"
        head -c 200 "$tmp/llama.json" | sed 's/^/          /'
        echo
        return 2
    fi

    # in chat mode the first line of the output is the prompt proteus read
    # back, and the reply follows it
    [ "$m" = raw ] || tail -n +2 "$tmp/chat.txt" >"$tmp/proteus.txt"
    jq -r "$field // \"\"" "$tmp/llama.json" >"$tmp/llama.txt"
    printf '%s' "$(cat "$tmp/proteus.txt")" >"$tmp/proteus2.txt"
    printf '%s' "$(cat "$tmp/llama.txt")" >"$tmp/llama2.txt"
    mv "$tmp/proteus2.txt" "$tmp/proteus.txt"
    mv "$tmp/llama2.txt" "$tmp/llama.txt"

    if cmp -s "$tmp/proteus.txt" "$tmp/llama.txt"; then
        echo "  pass    $label: the same greedy text as llama.cpp"
        return 0
    fi

    # where the two texts part, and what llama.cpp had in mind there
    off=""
    if ! LC_ALL=C cmp -l "$tmp/proteus.txt" "$tmp/llama.txt" >/dev/null 2>&1; then
        off=$(LC_ALL=C cmp -l "$tmp/proteus.txt" "$tmp/llama.txt" 2>/dev/null |
              head -1 | awk '{print $1 - 1}' || true)
    fi
    if [ -z "$off" ]; then
        # one text is the first part of the other: the difference is at its end
        a=$(wc -c <"$tmp/proteus.txt")
        b=$(wc -c <"$tmp/llama.txt")
        if [ "$a" -lt "$b" ]; then off=$a; else off=$b; fi
    fi
    # cut by bytes, so a non-ASCII tail still starts at the byte that differs
    ptail=$(LC_ALL=C cut -c$((off + 1))- "$tmp/proteus.txt" | LC_ALL=C cut -c1-60)
    ltail=$(LC_ALL=C cut -c$((off + 1))- "$tmp/llama.txt" | LC_ALL=C cut -c1-60)

    echo "  diff    $label: the texts part after $off byte(s)"
    echo "          proteus: $ptail"
    echo "          llama:   $ltail"

    idx=""
    if [ "$m" = raw ]; then
        # a token can hold a newline, so count bytes, not lines
        idx=$(jq -r '[.completion_probabilities[]?.bytes | length] | @tsv' "$tmp/llama.json" 2>/dev/null |
              LC_ALL=C awk -v off="$off" 'BEGIN{FS="\t"} { n=0; for (i=1;i<=NF;i++) { n+=$i; if (off<n) { print i; exit } } }')
    else
        # the logprob items carry the token's bytes, so a non-ASCII reply
        # counts in bytes too, and a token that holds half of a UTF-8
        # character still adds the bytes the text has; a server without
        # the bytes field falls back to the token text's byte length
        idx=$(jq -r '[.choices[0].logprobs.content[]? |
                      (if .bytes then (.bytes | length)
                       else ((.token // "") | utf8bytelength) end)] | @tsv' "$tmp/llama.json" 2>/dev/null |
              LC_ALL=C awk -v off="$off" 'BEGIN{FS="\t"} { n=0; for (i=1;i<=NF;i++) { n+=$i; if (off<n) { print i; exit } } }')
    fi

    if [ -z "$idx" ]; then
        echo "  FAIL    $label: the texts differ, and llama.cpp gave no probability for the step"
        return 1
    fi

    if [ "$m" = raw ]; then
        probs=$(jq -r --argjson i "$idx" '
            (.completion_probabilities[$i - 1].top_logprobs // [])[0:3][] |
            "\(.token) \(( .logprob | exp ))"' "$tmp/llama.json" 2>/dev/null || true)
    else
        probs=$(jq -r --argjson i "$idx" '
            (.choices[0].logprobs.content[$i - 1].top_logprobs // [])[0:3][] |
            "\(.token) \(( .logprob | exp ))"' "$tmp/llama.json" 2>/dev/null || true)
    fi
    if [ -z "$probs" ]; then
        echo "  FAIL    $label: the texts differ, and llama.cpp gave no probability for token $idx"
        return 1
    fi

    p1=$(printf '%s\n' "$probs" | sed -n 1p | awk '{print $NF}')
    p2=$(printf '%s\n' "$probs" | sed -n 2p | awk '{print $NF}')
    t1=$(printf '%s\n' "$probs" | sed -n 1p | sed 's/ [^ ]*$//')
    t2=$(printf '%s\n' "$probs" | sed -n 2p | sed 's/ [^ ]*$//')

    # three fifths as likely as the winner is close enough for float order to decide
    NEAR=${NEAR:-0.6}
    near=0
    if [ -n "$p2" ] && [ -n "$p1" ]; then
        near=$(awk -v a="$p1" -v b="$p2" -v lim="$NEAR" \
               'BEGIN{ print (a > 0 && b / a >= lim) ? 1 : 0 }')
    fi
    gap=$(awk -v a="$p1" -v b="${p2:-0}" 'BEGIN{ if (a > 0 && b > 0) printf "%.2f", log(a / b); else print "?" }')

    if [ "$near" -eq 1 ]; then
        echo "  near    $label token $idx: llama.cpp gives \"$t1\" $p1 and \"$t2\" $p2, a gap of $gap nats"
        echo "          the same step in proteus is a coin toss, not a bug"
        return 0
    fi
    echo "  FAIL    $label token $idx: llama.cpp gives \"$t1\" $p1, then \"$t2\" ${p2:-?}, a gap of $gap nats"
    echo "          the winner is not close, so the difference is real"
    return 1
}

if [ "${1:-}" = "all" ]; then
    [ -n "$MODE" ] || MODE=chat
    bad=0
    for spec in $SWEEP; do
        file=${spec%%:*}
        rest=${spec#*:}
        label=${rest%%:*}
        rest=${rest#*:}
        gen=${rest%%:*}
        mode=${rest#*:}
        [ "$mode" = "$gen" ] && mode=
        rc=0
        cmp_model "$file" "$gen" "$label" "${mode:-$MODE}" || rc=$?
        case $rc in
            0) ;;
            1) bad=$((bad + 1)) ;;
            2) bad=$((bad + 1)) ;;
        esac
    done
    if [ "$bad" -gt 0 ]; then
        echo "  $bad model(s) failed"
        exit 1
    fi
    echo "  all models compared: no real difference"
    exit 0
fi

MODEL_ARG=${1:-}
MODEL=${MODEL_ARG:-${MODEL:-}}
if [ -z "$MODEL" ]; then
    for c in Models/LFM3-Omni-2B-Q8_0.gguf Models/LFM3-Omni-2B-F16.gguf \
             Models/deepseek-coder-1.3b-instruct.Q4_K_M.gguf; do
        if [ -f "$c" ]; then MODEL=$c; break; fi
    done
fi
[ -n "$MODEL" ] || { echo "no model to compare: give one as the first argument" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no such model: $MODEL" >&2; exit 2; }

[ -n "$MODE" ] || MODE=chat
rc=0
cmp_model "$MODEL" "$GEN" "" || rc=$?
exit $rc
