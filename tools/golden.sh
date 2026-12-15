#!/bin/sh
# Golden replies: one prompt, greedy, fixed threads, one file per model.
#
# A change to a kernel, a rope layout, a loader or the tokenizer can leave every
# internal check passing and still change the text. This compares the reply byte
# for byte with the one recorded before the change, so that kind of drift shows
# up here in one line.
#
# One entry is an image turn: a fixed picture through LFM3-Omni and its
# projector, so a change to the tower or to the image markers is caught too.
#
# usage: tools/golden.sh [--update]
#   --update  write today's replies as the new baselines
#
# The baselines belong to one machine and backend. After an intended change to
# the output, rewrite them with --update and read the diff.
set -eu

BIN=./proteus
DIR=bench/golden
GEN=${GEN:-16}
THREADS=${THREADS:-4}
CORES=${CORES:-0-3}
PROMPT=${PROMPT:-"Name the three primary colors in one short sentence."}

UPDATE=0
for a in "$@"; do
    case $a in
        --update) UPDATE=1 ;;
        *) echo "usage: $0 [--update]" >&2; exit 2 ;;
    esac
done

[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }
mkdir -p "$DIR"

MODELS="
Models/deepseek-coder-1.3b-instruct.Q4_K_M.gguf:1.3B
Models/gemma-4-E2B_q4_0-it.gguf:gemma-4-E2B
Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf:qwen3vl-8B
Models/Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf:kimi-vl-a3b
Models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf:qwen2.5-14B
Models/mistralai_Devstral-Small-2505-Q4_K_M.gguf:devstral-24B
Models/LFM3-Omni-2B-Q8_0.gguf:lfm3-omni-2b-q8
Models/LFM3-Omni-2B-F16.gguf:lfm3-omni-2b-f16
"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

fails=0
nrun=0
for spec in $MODELS; do
    file=${spec%:*}
    label=${spec##*:}
    if [ ! -f "$file" ]; then
        echo "  skip   $label (no $file)"
        continue
    fi
    # shellcheck disable=SC2086
    if ! out=$(taskset -c "$CORES" "$BIN" -m "$file" -p "$PROMPT" -n "$GEN" \
                    --greedy --threads "$THREADS" 2>/dev/null); then
        echo "  FAIL   $label (the run failed)"
        fails=$((fails + 1))
        continue
    fi
    nrun=$((nrun + 1))
    gold=$DIR/$label.txt
    if [ "$UPDATE" -eq 1 ]; then
        printf '%s\n' "$out" > "$gold"
        echo "  write  $label"
        continue
    fi
    if [ ! -f "$gold" ]; then
        echo "  FAIL   $label (no baseline: $gold; run with --update)"
        fails=$((fails + 1))
        continue
    fi
    printf '%s\n' "$out" > "$tmp/out"
    if cmp -s "$tmp/out" "$gold"; then
        echo "  pass   $label"
    else
        echo "  FAIL   $label (the reply changed)"
        diff -u "$gold" "$tmp/out" | sed -n '1,12p' | sed 's/^/         /'
        fails=$((fails + 1))
    fi
done

# the image turn: the tower, the projector, the image markers and the text in
# one path, on a 256x256 picture of a red square and a blue circle
VPIC=${VPIC:-$DIR/vision.png}
VMODEL=${VMODEL:-Models/LFM3-Omni-2B-F16.gguf}
VMMPROJ=${VMMPROJ:-Models/mmproj-LFM3-Omni-2B-F16.gguf}
VLABEL=lfm3-omni-2b-vision
VPROMPT=${VPROMPT:-"Describe this image in one simple sentence."}
if [ ! -f "$VPIC" ]; then
    echo "  skip   $VLABEL (no $VPIC)"
elif [ ! -f "$VMODEL" ] || [ ! -f "$VMMPROJ" ]; then
    echo "  skip   $VLABEL (no model or projector)"
else
    # shellcheck disable=SC2086
    if ! out=$(taskset -c "$CORES" "$BIN" -m "$VMODEL" --mmproj "$VMMPROJ" \
                    --image "$VPIC" -p "$VPROMPT" -n "$GEN" \
                    --greedy --threads "$THREADS" 2>/dev/null); then
        echo "  FAIL   $VLABEL (the run failed)"
        fails=$((fails + 1))
    else
        nrun=$((nrun + 1))
        gold=$DIR/$VLABEL.txt
        if [ "$UPDATE" -eq 1 ]; then
            printf '%s\n' "$out" > "$gold"
            echo "  write  $VLABEL"
        elif [ ! -f "$gold" ]; then
            echo "  FAIL   $VLABEL (no baseline: $gold; run with --update)"
            fails=$((fails + 1))
        else
            printf '%s\n' "$out" > "$tmp/out"
            if cmp -s "$tmp/out" "$gold"; then
                echo "  pass   $VLABEL"
            else
                echo "  FAIL   $VLABEL (the reply changed)"
                diff -u "$gold" "$tmp/out" | sed -n '1,12p' | sed 's/^/         /'
                fails=$((fails + 1))
            fi
        fi
    fi
fi

echo
if [ "$UPDATE" -eq 1 ]; then
    echo "wrote $nrun baseline file(s) in $DIR"
    exit 0
fi
if [ "$nrun" -eq 0 ]; then
    echo "no model ran"
    exit 1
fi
if [ "$fails" -ne 0 ]; then
    echo "$fails of $nrun model(s) changed"
    exit 1
fi
echo "$nrun model(s) match the baseline"
