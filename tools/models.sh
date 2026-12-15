#!/bin/sh
# Per-model baseline: prompt and decode tokens per second, one row per model.
#
# usage: tools/models.sh [runs] [tokens] [--compare <tsv>]
#   runs    how many times each measurement repeats        (default 2)
#   tokens  decode length                                  (default 32)
#
# Each repeat runs the model twice: `-n 0` gives the prompt time alone and
# `-n <tokens>` gives prompt + decode. So
#   prefill tok/s = prompt tokens / t0
#   decode  tok/s = tokens / (tN - t0)
# which takes the start-up cost out of the decode rate instead of guessing it.
# The median of the repeats is printed as a markdown table, and one TSV line per
# model is appended to bench/models-<date>.tsv, so a later run can be compared
# against this one with `--compare`.
#
# The prompt is the same 41-token text used by the baseline in BENCHMARK.md, and
# it is one prompt batch, so prefill reads the weights once.
#
# Knobs, all recorded in the output: CORES (cpu list for taskset, default
# 0-3), THREADS (matvec threads, default 4), ISA (backend, default: the best
# this cpu has), CACHE (block cache MiB, default: the engine's own rule).
set -eu

BIN=./proteus
[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }

COMPARE=
NUMS=
while [ $# -gt 0 ]; do
    case $1 in
        --compare) COMPARE=${2:?--compare needs a tsv file}; shift 2 ;;
        ''|*[!0-9]*) echo "usage: $0 [runs] [tokens] [--compare <tsv>]" >&2; exit 2 ;;
        *) NUMS="$NUMS $1"; shift ;;
    esac
done
set -- $NUMS
RUNS=${1:-2}
GEN=${2:-32}

CORES=${CORES:-0-3}
THREADS=${THREADS:-4}
ISA=${ISA:-}
CACHE=${CACHE:-}
PROMPT="Explain how a streaming weight store keeps a 14B model working inside 15 GiB of RAM: what is read per token, what stays in cache, and where the time goes."
IMAGE=${IMAGE:-}

OUTDIR=bench
mkdir -p "$OUTDIR"
# ONLY=<part of a label> runs a subset; that goes to its own file, so a partial
# run can never overwrite the baseline rows of a full one.
OUT=$OUTDIR/models-$(date +%Y-%m-%d)${ONLY:+-partial}.tsv

# file:label. One line per language model in Models/.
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

# one run; prints "seconds prompt_tokens how_held read_path cache_state backend rss_mib"
measure() {   # file tokens
    # shellcheck disable=SC2086
    out=$(taskset -c "$CORES" "$BIN" -m "$1" -p "$PROMPT" -n "$2" --greedy \
              --threads "$THREADS" ${ISA:+--isa "$ISA"} ${CACHE:+--cache "$CACHE"} \
              2>&1 >/dev/null) || { echo "FAIL"; return 0; }
    printf '%s\n' "$out" | awk '
        # "[proteus] 32 tokens in 1.28s = 25.0 tok/s | ... | rss 966.1 MiB | ctx 45/16384"
        $3 == "tokens" && $4 == "in" {
            t = $5; sub(/s$/, "", t)
            for (i = 1; i <= NF; i++) {
                if ($i == "ctx") { split($(i + 1), a, "/"); p = a[1] }
                if ($i == "rss") { m = $(i + 1) }
            }
        }
        # "[proteus] llama, backend avx2, ctx 16384, chunk 16.0 MiB, O_DIRECT, ..."
        $3 == "backend" {
            be = $4; sub(/,$/, "", be)
            for (i = 1; i <= NF; i++) if ($i == "resident") r = $(i + 1)
            # the line names the read path: O_DIRECT when the file streams
            # through it, buffered when it goes through the page cache
            rp = "buffered"
            # the field keeps its comma ("O_DIRECT,"), so strip it before the test
            for (i = 1; i <= NF; i++) { w = $i; sub(/,$/, "", w); if (w == "O_DIRECT") rp = "direct" }
            # "file in page cache 3%": how much of the file was in memory at open
            for (i = 1; i <= NF; i++) if ($i == "file" && $(i + 1) == "in" && $(i + 2) == "page") {
                cp = $(i + 4); sub(/%$/, "", cp)
            }
        }
        END {
            # one word per field: the caller splits this line on spaces
            held = (r == "0" || r == "") ? "streamed" : "resident"
            # a resident row keeps its weights in its own memory, so the page
            # cache plays no part in it; a streamed row is warm, cold or between
            cs = "?"
            if (held == "resident") cs = "n/a"
            else if (cp != "") cs = (cp + 0 >= 90) ? "warm" : (cp + 0 <= 10) ? "cold" : "partial"
            printf "%s %s %s %s %s %s %s\n", t, p, held, (rp == "" ? "?" : rp), cs,
                   (be == "" ? "?" : be), m
        }'
}

median() {   # one value per line on stdin
    awk '{ v[NR] = $1 + 0 } END {
        n = NR
        for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++)
            if (v[j] < v[i]) { t = v[i]; v[i] = v[j]; v[j] = t }
        if (n == 0) { print "0"; exit }
        printf "%.4f\n", (n % 2 ? v[(n + 1) / 2] : (v[n / 2] + v[n / 2 + 1]) / 2)
    }'
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

# The day's file collects every run of that day, so a second run (another
# setting, or only the vision towers) adds rows instead of erasing the first.
if [ ! -s "$OUT" ]; then
    printf '# per-model baseline, %s\n' "$(date '+%Y-%m-%d %H:%M')" > "$OUT"
    printf 'model\tfile\tprefill_s\tprefill_tok_s\tdecode_tok_s\ttok_s\thow_held\tread_path\tcache_state\tbackend\trss_mib\n' >> "$OUT"
fi
printf '# run %s: cores %s, threads %s, isa %s, cache %s, decode %s tokens, %s run(s)\n' \
    "$(date '+%H:%M')" "$CORES" "$THREADS" "${ISA:-auto}" "${CACHE:-auto}" "$GEN" "$RUNS" >> "$OUT"

printf '\ncores %s, threads %s, isa %s, cache %s, decode %s tokens, median of %s run(s).\n' \
    "$CORES" "$THREADS" "${ISA:-auto}" "${CACHE:-auto}" "$GEN" "$RUNS"
printf 'decode tok/s = %s / (t_%s - t_0); prefill tok/s = prompt tokens / t_0.\n\n' \
    "$GEN" "$GEN"
printf '| model | how held | prompt tokens | prefill s | prefill tok/s | decode tok/s | ms/token | RSS |\n'
printf '| --- | --- | --- | --- | --- | --- | --- | --- |\n'

printf '%s\n' "$MODELS" | while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    file=${spec%:*}
    label=${spec##*:}
    if [ -n "${ONLY:-}" ]; then
        case $label in *"$ONLY"*) ;; *) continue ;; esac
    fi
    [ -f "$file" ] || { echo "| $label | missing: $file | | | | | | |"; continue; }

    : > "$tmp/t0"
    : > "$tmp/tn"
    : > "$tmp/pt"
    : > "$tmp/ms"
    held=?
    backend=?
    ok=1
    i=0
    while [ "$i" -lt "$RUNS" ]; do
        r0=$(measure "$file" 0)
        rn=$(measure "$file" "$GEN")
        case $r0 in FAIL*) ok=0; break ;; esac
        case $rn in FAIL*) ok=0; break ;; esac
        set -- $r0
        t0=$1; p=$2; held=$3; readpath=$4; cachestate=$5; backend=$6; rss=$7
        set -- $rn
        printf '%s\n' "$t0" >> "$tmp/t0"
        printf '%s\n' "$1" >> "$tmp/tn"
        printf '%s\n' "$p" >> "$tmp/pt"
        printf '%s\n' "$rss" >> "$tmp/ms"
        i=$((i + 1))
    done
    if [ "$ok" -eq 0 ]; then
        printf '| %s | did not run | | | | | | |\n' "$label"
        continue
    fi

    t0=$(median < "$tmp/t0")
    tn=$(median < "$tmp/tn")
    np=$(median < "$tmp/pt")
    rss=$(median < "$tmp/ms")
    awk -v label="$label" -v file="$file" -v t0="$t0" -v tn="$tn" -v np="$np" \
        -v held="$held" -v rp="$readpath" -v cs="$cachestate" -v be="$backend" \
        -v rss="$rss" -v out="$OUT" -v GEN="$GEN" '
        BEGIN {
            dec = tn - t0
            if (dec <= 0) { pre = 0; dps = 0; ms = 0 }
            else { pre = np / t0; dps = GEN / dec; ms = 1000 * dec / GEN }
            printf "| %s | %s | %d | %.2f | %.1f | %.2f | %.0f | %.0f MiB |\n", \
                   label, held, np, t0, pre, dps, ms, rss
            printf "%s\t%s\t%.2f\t%.1f\t%.2f\t%.2f\t%s\t%s\t%s\t%s\t%s\n", \
                   label, file, t0, pre, dps, dps, held, rp, cs, be, rss >> out
        }'
done

if [ -n "$IMAGE" ] && [ -f "$IMAGE" ]; then
    printf '\nvision towers on %s, one run each:\n\n' "$IMAGE"
    printf '| tower | file | rows | seconds | rows/s |\n| --- | --- | --- | --- | --- |\n'
    for spec in "Models/gemma-4-E2B-it-mmproj.gguf:gemma4v" \
                "Models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf:qwen3vl" \
                "Models/Kimi-VL-A3B-Thinking-2506.mmproj-Q8_0.gguf:kimivl"; do
        f=${spec%:*}; l=${spec##*:}
        [ -f "$f" ] || continue
        taskset -c "$CORES" "$BIN" --visioncheck "$f" --image "$IMAGE" 2>&1 |
        awk -v l="$l" -v f="$f" -v img="$IMAGE" -v out="$OUT" '
            /rows:/ {
                for (i = 1; i <= NF; i++) {
                    if ($i == "rows:") { r = $(i + 1); sub(/,/, "", r) }
                    if ($i == "deepstack") s = $(i + 2)
                }
                if (r != "") {
                    printf "| %s | %s | %d | %.2f | %.1f |\n", l, f, r, s, r / s
                    printf "%s\t%s\tvision\t%.2f\t%.1f\n", l, img, s, r / s >> out
                }
            }'
    done
fi

echo
echo "wrote $OUT"

if [ -n "$COMPARE" ]; then
    echo
    echo "decode tok/s against $COMPARE (positive is faster now):"
    awk -F'\t' '
        FNR == NR { if ($1 !~ /^#/ && $1 != "model") old[$1] = $5; next }
        $1 !~ /^#/ && $1 != "model" && $3 != "vision" {
            if ($1 in old && old[$1] > 0)
                printf "  %-16s %6.2f -> %6.2f tok/s  %+5.1f%%\n", $1, old[$1], $5,
                       100 * ($5 - old[$1]) / old[$1]
            else
                printf "  %-16s %6.2f tok/s  (no baseline)\n", $1, $5
        }' "$COMPARE" "$OUT"
fi
