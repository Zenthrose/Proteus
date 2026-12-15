#!/bin/sh
# End-to-end reasoning check for a thinking model: a complete think block must
# end at its close marker, the CLI must print only the answer on stdout, and
# /v1/chat/completions must return the reasoning and the answer separately.
#
# The default prompt needs about 80 tokens on Kimi, so this check is separate
# from `make check` and takes about a minute. Set MODEL, PROMPT, GEN, THREADS
# or CORES to override the defaults.
set -eu

BIN=${BIN:-./proteus}
MODEL=${MODEL:-Models/Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf}
PROMPT=${PROMPT:-"Reply with exactly: OK"}
GEN=${GEN:-96}
THREADS=${THREADS:-4}
CORES=${CORES:-0-3}
RPORT=${RPORT:-$((19000 + ($$ % 500)))}

[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }
if [ ! -f "$MODEL" ]; then
    echo "skip: no $MODEL" >&2
    exit 0
fi

tmp=$(mktemp -d)
srv=""
cleanup() {
    if [ -n "$srv" ]; then
        kill "$srv" 2>/dev/null || true
        wait "$srv" 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT INT TERM

fails=0

echo "== CLI chat: reasoning ends, answer follows =="
if ! out=$(printf '%s\n/exit\n' "$PROMPT" | \
           taskset -c "$CORES" "$BIN" -m "$MODEL" --chat --quiet \
           -n "$GEN" --greedy --repeat 1.0 --threads "$THREADS" 2>/dev/null); then
    echo "  FAIL: CLI chat run failed"
    fails=$((fails + 1))
else
    answer=$(printf '%s\n' "$out" | tail -n +2)
    if [ "$answer" = "OK" ]; then
        echo "  pass: visible answer is OK"
    else
        echo "  FAIL: visible answer was [$answer]"
        fails=$((fails + 1))
    fi
fi

echo "== /v1/chat/completions stream: reasoning_content before content =="
taskset -c "$CORES" "$BIN" -m "$MODEL" --serve "$RPORT" \
    >"$tmp/server.out" 2>"$tmp/server.err" &
srv=$!
up=0
i=0
while [ "$i" -lt 60 ]; do
    if ! kill -0 "$srv" 2>/dev/null; then break; fi
    if [ "$(curl -fsS "http://127.0.0.1:$RPORT/health" 2>/dev/null || true)" = '{"status":"ok"}' ]; then
        up=1
        break
    fi
    i=$((i + 1))
    sleep 0.5
done
if [ "$up" -ne 1 ]; then
    echo "  FAIL: server did not start"
    tail -5 "$tmp/server.err" | sed 's/^/         /'
    fails=$((fails + 1))
else
    body=$(python3 - "$PROMPT" "$GEN" <<'EOF'
import json, sys
print(json.dumps({
    "messages": [{"role": "user", "content": sys.argv[1]}],
    "max_tokens": int(sys.argv[2]), "temperature": 0, "stream": True,
}))
EOF
)
    if ! curl -fsS -N -H 'Content-Type: application/json' -d "$body" \
            "http://127.0.0.1:$RPORT/v1/chat/completions" >"$tmp/stream.txt"; then
        echo "  FAIL: chat request failed"
        fails=$((fails + 1))
    elif python3 - "$tmp/stream.txt" <<'EOF'
import json, sys
reason = ""
content = ""
reason_chunks = content_chunks = 0
first_reason = first_content = None
seen_content = False
bad_order = False
saw_done = False
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    line = line.rstrip("\r\n")
    if not line.startswith("data: "):
        continue
    payload = line[6:].strip()
    if payload == "[DONE]":
        saw_done = True
        break
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        print("  FAIL: invalid SSE JSON")
        sys.exit(1)
    if "error" in obj:
        print("  FAIL: server error: %r" % (obj["error"],))
        sys.exit(1)
    choices = obj.get("choices") or []
    if not choices:
        continue
    delta = choices[0].get("delta") or {}
    r = delta.get("reasoning_content")
    c = delta.get("content")
    if isinstance(r, str) and r:
        if seen_content:
            bad_order = True
        reason += r
        reason_chunks += 1
        if first_reason is None:
            first_reason = reason_chunks + content_chunks
    if isinstance(c, str) and c:
        seen_content = True
        content += c
        content_chunks += 1
        if first_content is None:
            first_content = reason_chunks + content_chunks
print("  reasoning chunks: %d (%d chars), content chunks: %d, content: %r"
      % (reason_chunks, len(reason), content_chunks, content))
if not saw_done:
    print("  FAIL: stream did not end with [DONE]")
    sys.exit(1)
if reason_chunks == 0 or not reason.strip():
    print("  FAIL: reasoning_content is empty")
    sys.exit(1)
if content_chunks == 0 or not content.endswith("OK"):
    print("  FAIL: content does not end as OK")
    sys.exit(1)
if bad_order or first_reason is None or first_content is None or first_reason >= first_content:
    print("  FAIL: reasoning_content did not arrive before content")
    sys.exit(1)
if any(m in content or m in reason for m in ("◁/think▷", "</think>")):
    print("  FAIL: close marker leaked into streamed fields")
    sys.exit(1)
EOF
    then
        echo "  pass: reasoning_content chunks arrive before content, content ends as OK"
    else
        fails=$((fails + 1))
    fi
fi

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed"
    exit 1
fi
echo "reasoning check passed"
