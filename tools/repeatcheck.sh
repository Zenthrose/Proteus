#!/bin/sh
# Long reply check: decode many tokens from every model and fail when the text
# starts to repeat.
#
# A model can look healthy for 64 tokens and then fall into a loop, so every
# model here decodes GEN tokens (default 128) and tools/repeat_check.py looks at
# the text. Every model runs, so one report covers all of them.
#
# usage: tools/repeatcheck.sh            all language models
#        ONLY=kimi tools/repeatcheck.sh  labels that contain "kimi"
#
# Knobs: GEN (tokens, default 128), CORES (default 0-3), THREADS (default 4),
# ISA (backend), MEM (plan cap in MiB), PROMPT (the question), TEMP (set to
# sample; the default is greedy so a failure repeats exactly).
set -eu

BIN=./proteus
[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }

GEN=${GEN:-128}
CORES=${CORES:-0-3}
THREADS=${THREADS:-4}
ISA=${ISA:-}
MEM=${MEM:-}
TEMP=${TEMP:-}
PROMPT=${PROMPT:-"Explain step by step how a bicycle pump works, and keep writing for several paragraphs so the answer is complete."}

# greedy by default: a loop that shows up here shows up again next run
if [ -n "$TEMP" ]; then
    SAMPLER="--temp $TEMP --seed 1234"
else
    SAMPLER="--greedy"
fi

MODELS="
Models/deepseek-coder-1.3b-instruct.Q4_K_M.gguf:1.3B
Models/gemma-4-E2B_q4_0-it.gguf:gemma-4-E2B
Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf:qwen3vl-8B
Models/Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf:kimi-vl-a3b
Models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf:qwen2.5-14B
Models/mistralai_Devstral-Small-2505-Q4_K_M.gguf:devstral-24B
"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM
: > "$tmp/fails"

printf '\nlong reply check: %d tokens per model, %s, cores %s, threads %s, backend %s\n\n' \
    "$GEN" "$(echo "$SAMPLER" | cut -d' ' -f1)" "$CORES" "$THREADS" "${ISA:-auto}"
printf '| model | rate | verdict |\n| --- | --- | --- |\n'

printf '%s\n' "$MODELS" | while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    file=${spec%:*}
    label=${spec##*:}
    if [ -n "${ONLY:-}" ]; then
        case $label in *"$ONLY"*) ;; *) continue ;; esac
    fi
    if [ ! -f "$file" ]; then
        printf '| %-14s | | missing: %s |\n' "$label" "$file"
        continue
    fi

    mkdir -p "$tmp/text"
    out="$tmp/out.txt"
    err="$tmp/err.txt"
    # shellcheck disable=SC2086
    if ! taskset -c "$CORES" "$BIN" -m "$file" -p "$PROMPT" -n "$GEN" \
            --threads "$THREADS" ${ISA:+--isa "$ISA"} ${MEM:+--mem "$MEM"} \
            $SAMPLER > "$out" 2> "$err"; then
        why=$(tail -1 "$err")
        printf '| %-14s | | FAIL, did not run: %s |\n' "$label" "$why"
        printf 'FAIL %s did not run: %s\n' "$label" "$why" >> "$tmp/fails"
        continue
    fi

    if why=$(python3 tools/repeat_check.py "$out" 2>&1); then
        rate=$(grep -oE '[0-9.]+ tok/s' "$err" | tail -1)
        printf '| %-14s | %s | %s |\n' "$label" "${rate:-?}" "${why#  pass   }"
    else
        printf '| %-14s | | %s |\n' "$label" "${why#  FAIL   }"
        printf 'FAIL %s: %s\n' "$label" "${why#  FAIL   }" >> "$tmp/fails"
        cp "$out" "$tmp/text/$label.txt"
    fi
done

if [ -s "$tmp/fails" ]; then
    printf '\nrepeat loops found:\n'
    sed 's/^/  /' "$tmp/fails"
    for f in "$tmp"/text/*.txt; do
        [ -f "$f" ] || continue
        printf '\n%s, last words:\n  ... %s\n' "$(basename "$f" .txt)" "$(tail -c 240 "$f" | tr '\n' ' ')"
    done
    exit 1
fi
printf '\nno repeat loops.\n'
