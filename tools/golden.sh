#!/bin/sh
# Golden replies: one prompt, greedy, fixed threads, one file per model.
#
# A change to a kernel, a rope layout, a loader or the tokenizer can leave every
# internal check passing and still change the text. This compares the reply byte
# for byte with the one recorded before the change, so that kind of drift shows
# up here in one line.
#
# Media entries cover the image, audio, video and speech output paths:
# a fixed picture through LFM3-Omni, speech through both audio towers, video
# through the LFM3 and Qwen3VL pair towers, and one fixed spoken phrase through
# the lfm3a_gen speech path.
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

# the chat-mode path for the one thinking model: the GGUF template ends the
# prompt at the assistant prefix and the model opens its own think block. This
# prompt runs past the close marker, so stdout must hold the answer "OK" and
# not the reasoning text. The raw model entry above keeps the one-shot baseline.
CHAT_MODEL=Models/Kimi-VL-A3B-Thinking-2506.i1-Q4_K_M.gguf
CHAT_LABEL=kimi-vl-a3b-chat
CHAT_PROMPT=${CHAT_PROMPT:-"Reply with exactly: OK"}
CHAT_GEN=${CHAT_GEN:-96}
if [ ! -f "$CHAT_MODEL" ]; then
    echo "  skip   $CHAT_LABEL (no $CHAT_MODEL)"
else
    if ! raw=$(printf '%s\n/exit\n' "$CHAT_PROMPT" | \
               taskset -c "$CORES" "$BIN" -m "$CHAT_MODEL" --chat --quiet \
               -n "$CHAT_GEN" --greedy --repeat 1.0 --threads "$THREADS" \
               2>/dev/null); then
        echo "  FAIL   $CHAT_LABEL (the run failed)"
        fails=$((fails + 1))
    else
        nrun=$((nrun + 1))
        out=$(printf '%s\n' "$raw" | tail -n +2)
        gold=$DIR/$CHAT_LABEL.txt
        if [ "$UPDATE" -eq 1 ]; then
            printf '%s\n' "$out" > "$gold"
            echo "  write  $CHAT_LABEL"
        elif [ ! -f "$gold" ]; then
            echo "  FAIL   $CHAT_LABEL (no baseline: $gold; run with --update)"
            fails=$((fails + 1))
        else
            printf '%s\n' "$out" > "$tmp/out"
            if cmp -s "$tmp/out" "$gold"; then
                echo "  pass   $CHAT_LABEL"
            else
                echo "  FAIL   $CHAT_LABEL (the reply changed)"
                diff -u "$gold" "$tmp/out" | sed -n '1,12p' | sed 's/^/         /'
                fails=$((fails + 1))
            fi
        fi
    fi
fi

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

# one media turn: the tower, the prompt path and the text in one path
media_entry() {
    mg_label=$1
    mg_model=$2
    mg_mmproj=$3
    mg_kind=$4
    mg_asset=$5
    mg_prompt=$6
    if [ ! -f "$mg_model" ] || [ ! -f "$mg_mmproj" ]; then
        echo "  skip   $mg_label (no model or projector)"
        return 0
    fi
    if [ ! -f "$mg_asset" ] && [ ! -d "$mg_asset" ]; then
        echo "  skip   $mg_label (no $mg_asset)"
        return 0
    fi
    # shellcheck disable=SC2086
    if ! mg_out=$(taskset -c "$CORES" "$BIN" -m "$mg_model" --mmproj "$mg_mmproj" \
                    "--$mg_kind" "$mg_asset" -p "$mg_prompt" -n "$GEN" \
                    --greedy --threads "$THREADS" 2>/dev/null); then
        echo "  FAIL   $mg_label (the run failed)"
        fails=$((fails + 1))
        return 0
    fi
    nrun=$((nrun + 1))
    mg_gold=$DIR/$mg_label.txt
    if [ "$UPDATE" -eq 1 ]; then
        printf '%s\n' "$mg_out" > "$mg_gold"
        echo "  write  $mg_label"
        return 0
    fi
    if [ ! -f "$mg_gold" ]; then
        echo "  FAIL   $mg_label (no baseline: $mg_gold; run with --update)"
        fails=$((fails + 1))
        return 0
    fi
    printf '%s\n' "$mg_out" > "$tmp/out"
    if cmp -s "$tmp/out" "$mg_gold"; then
        echo "  pass   $mg_label"
    else
        echo "  FAIL   $mg_label (the reply changed)"
        diff -u "$mg_gold" "$tmp/out" | sed -n '1,12p' | sed 's/^/         /'
        fails=$((fails + 1))
    fi
}

# audio and video turns: a fixed speech WAV through both audio towers, and a
# fixed three-frame folder through the pair towers and the video prompt path
AUDIO=${AUDIO:-$DIR/audio.wav}
VIDEO=${VIDEO:-$DIR/video}
APROMPT=${APROMPT:-"Transcribe this speech."}
VDPROMPT=${VDPROMPT:-"Describe this video in one simple sentence."}
media_entry gemma-4-E2B-audio Models/gemma-4-E2B_q4_0-it.gguf \
            Models/gemma-4-E2B-it-mmproj.gguf audio "$AUDIO" "$APROMPT"
media_entry lfm3-omni-2b-audio Models/LFM3-Omni-2B-F16.gguf \
            Models/mmproj-LFM3-Omni-2B-F16.gguf audio "$AUDIO" "$APROMPT"
media_entry lfm3-omni-2b-video Models/LFM3-Omni-2B-F16.gguf \
            Models/mmproj-LFM3-Omni-2B-F16.gguf video "$VIDEO" "$VDPROMPT"
media_entry qwen3vl-8B-video Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
            Models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf video "$VIDEO" "$VDPROMPT"

# speech output: one short phrase, fixed seed and temperature, compared byte
# for byte with the WAV recorded before the change
SPEECH_LABEL=lfm3-omni-2b-speech
SPEECH_PROMPT=${SPEECH_PROMPT:-"Hello world."}
if [ ! -f "$VMODEL" ] || [ ! -f "$VMMPROJ" ]; then
    echo "  skip   $SPEECH_LABEL (no model or projector)"
else
    mg_wav=$tmp/speech.wav
    # shellcheck disable=SC2086
    if ! taskset -c "$CORES" "$BIN" -m "$VMODEL" --mmproj "$VMMPROJ" \
            --speech "$mg_wav" -p "$SPEECH_PROMPT" --voice female --lang en \
            --speech-frames 24 --temp 0.7 --seed 1234 \
            --threads "$THREADS" >/dev/null 2>/dev/null; then
        echo "  FAIL   $SPEECH_LABEL (the run failed)"
        fails=$((fails + 1))
    else
        nrun=$((nrun + 1))
        mg_gold=$DIR/$SPEECH_LABEL.wav
        if [ "$UPDATE" -eq 1 ]; then
            cp "$mg_wav" "$mg_gold"
            echo "  write  $SPEECH_LABEL"
        elif [ ! -f "$mg_gold" ]; then
            echo "  FAIL   $SPEECH_LABEL (no baseline: $mg_gold; run with --update)"
            fails=$((fails + 1))
        elif cmp -s "$mg_wav" "$mg_gold"; then
            echo "  pass   $SPEECH_LABEL"
        else
            echo "  FAIL   $SPEECH_LABEL (the speech changed)"
            fails=$((fails + 1))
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
