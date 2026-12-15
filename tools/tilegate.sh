#!/bin/sh
# Top-100 logit gate for the int8 prompt tile, per model.
#
# The Q4_K tile is one int8 level, and a second level on every plane of the 24B
# and the 8B. The Q4_0 tile (gemma) keeps one level and folds the block residue
# into its centre. --int8-check measures both against the double reference at
# 5632, 13824 and 6144 wide,
# but that cannot say whether the error reaches the text. This runs one build twice per prompt, once with the float
# tile (--no-int8-tile) and once with the int8 tile, and compares the top 100
# logits (limit 2e-2 of the largest) and the top-1 token.
#
# Each file appears with the prompts it gets, because a wider file costs more and
# each one changed for its own reason:
#
#   1.3B   2  the only file on the eight-row repacked tile, which reads the
#             16-value copy; the 4-value step broke that copy once
#   8B     2  feed-forward plane 12288; takes the second level on every plane,
#             because one level put its long prompt on a top-1 tie
#   14B    6  feed-forward plane 13824, the width the reference check failed
#   24B    6  planes 5120 and 32768, the file the tile first changed
#   gemma  2  file is Q4_0, the Q4_0 int8 tile, the one file with no int8 path
#             before it (Kimi is not here: int8 is off for a mixture of experts
#             (§7b), and --int8-act reads 3.96e-02, over the gate)
#
# The gate is on the logits, not on a generated reply: the reply of these prompts
# is checked by tools/golden.sh for one prompt only.
#
# usage: tools/tilegate.sh
#   one model run at a time
#   env: BIN, MODELS (a list of file:prompts), MODEL (one file, six prompts),
#        LIMIT, CACHE_MB
set -eu

BIN=${BIN:-./proteus}
MODELS=${MODELS:-"
Models/deepseek-coder-1.3b-instruct.Q4_K_M.gguf:2
Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf:2
Models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf:6
Models/mistralai_Devstral-Small-2505-Q4_K_M.gguf:6
Models/gemma-4-E2B_q4_0-it.gguf:2"}
MODEL=${MODEL:-}
LIMIT=${LIMIT:-2e-2}
CACHE_MB=${CACHE_MB:-6000}
if [ -n "$MODEL" ]; then MODELS="$MODEL:6"; fi   # MODEL pins one file

[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 is needed for the compare" >&2; exit 2; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

cat > "$tmp/prompts" <<'EOF'
Name the three primary colors in one short sentence.
Explain in plain terms how a CPU cache works. Describe the three levels, what each one holds, why a miss is slower than a hit, and give one example of a program that gets faster when its working set fits in the cache. Then explain how a write-back cache keeps memory correct, what a cache line is, and why two threads that share a counter can be slower than two threads with one counter each. Keep the whole answer under two hundred words.
What is 17 times 4?
Write a Python function that reverses a string.
List the planets in order from the sun.
Translate good morning into French and German.
EOF

echo "== int8 prompt tile, top-100 logit gate =="
echo "   float tile against the int8 tile, limit $LIMIT of the largest logit"

nrun=0
fails=0
for spec in $MODELS; do
    case $spec in *:*) ;; *) spec="$spec:6" ;; esac
    MODEL=${spec%:*}
    want=${spec##*:}
    echo
    echo "   $MODEL ($want prompt(s))"
    if [ ! -f "$MODEL" ]; then
        echo "  FAIL   no such file (set MODELS or MODEL)"
        fails=$((fails + 1))
        continue
    fi
    p=0
    mpass=0
    while IFS= read -r P; do
        [ -n "$P" ] || continue
        if [ "$p" -ge "$want" ]; then break; fi
        p=$((p + 1))
        nrun=$((nrun + 1))
        if ! "$BIN" -m "$MODEL" -p "$P" -n 1 --greedy --cache "$CACHE_MB" \
                 --no-int8-tile --logits-dump "$tmp/f.bin" >/dev/null 2>"$tmp/f.log"; then
            echo "  FAIL   prompt $p: the float run failed"
            fails=$((fails + 1))
            continue
        fi
        if ! "$BIN" -m "$MODEL" -p "$P" -n 1 --greedy --cache "$CACHE_MB" \
                 --logits-dump "$tmp/i.bin" >/dev/null 2>"$tmp/i.log"; then
            echo "  FAIL   prompt $p: the int8 run failed"
            fails=$((fails + 1))
            continue
        fi
        # no kernel, no evidence: the tile only runs when the int8 kernel is on
        if ! grep -q "int8 act" "$tmp/i.log"; then
            echo "  FAIL   prompt $p: the int8 kernel did not run"
            fails=$((fails + 1))
            continue
        fi
        st=pass
        if ! out=$(python3 tools/logit_cmp.py "$tmp/f.bin" "$tmp/i.bin" "$LIMIT"); then
            st=FAIL
        fi
        err=$(printf '%s\n' "$out" | sed -n 's/^max error of the top 100.*logit: \(.*\) at .*/\1/p')
        top=$(printf '%s\n' "$out" | sed -n 's/^logits: [0-9]*, top-1 [0-9]* against [0-9]* (\(.*\)).*/\1/p')
        # an identical dump means the tile never ran, which is not a pass
        if [ "$st" = pass ] && [ "$err" = "0.00e+00" ]; then
            st=EMPTY
        fi
        case $st in
            pass) mpass=$((mpass + 1)) ;;
            *) fails=$((fails + 1)) ;;
        esac
        echo "  $st   prompt $p: top-100 ${err:-?}, top-1 ${top:-?}"
    done < "$tmp/prompts"
    echo "  model: $mpass of $p prompt(s) under the $LIMIT limit with the top-1 token"
done

echo
if [ "$fails" -ne 0 ]; then
    echo "$fails failure(s) in $nrun prompt run(s)"
    exit 1
fi
echo "$nrun prompt run(s) pass: top-100 and top-1 agree with the float tile"
