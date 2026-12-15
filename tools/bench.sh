#!/bin/sh
# Median of N runs of --bench, printed as a markdown table.
#
# One run of --bench can land 30% above or below the next on a laptop, so a
# single number says little. This runs the bench several times, pinned to core 0,
# and prints the median per backend. Copy the table into BENCHMARK.md.
#
# usage: tools/bench.sh [runs]      (default 3, about two minutes per run)
set -eu
N=${1:-3}
case $N in ''|*[!0-9]*) echo "usage: $0 [runs]" >&2; exit 2 ;; esac
BIN=./proteus
[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT INT TERM

i=0
while [ "$i" -lt "$N" ]; do
    # keep only the first table of the run (the float dot and matvec rows)
    taskset -c 0 "$BIN" --bench 2>/dev/null | awk '
        /^backend +dot GFLOP/ { inbin = 1; next }
        inbin && NF == 0 { inbin = 0 }
        inbin && $1 ~ /^(scalar|sse2|sse41|avx|avx2|avx512)$/ && $2 ~ /^[0-9]/ { print $1, $2, $3 }
    ' >> "$tmp"
    i=$((i + 1))
done

awk '
    { k = $1; v[k, c[k]++] = $2 + 0; w[k, c[k] - 1] = $3 + 0; seen[k] = 1; order[++nb] = k }
    END {
        printf "| backend | dot GFLOP/s | matvec GB/s |\n| --- | --- | --- |\n"
        split("scalar sse2 sse41 avx avx2 avx512", seq, " ")
        for (s = 1; s <= 6; s++) {
            k = seq[s]
            if (!seen[k]) continue
            printf "| %s | %.1f | %.1f |\n", k, median(v, k, c[k]), median(w, k, c[k])
        }
    }
    function median(a, k, n,   i, j, t) {
        for (i = 0; i < n; i++) for (j = i + 1; j < n; j++)
            if (a[k, j] < a[k, i]) { t = a[k, i]; a[k, i] = a[k, j]; a[k, j] = t }
        return n % 2 ? a[k, (n - 1) / 2] : (a[k, n / 2 - 1] + a[k, n / 2]) / 2
    }
' "$tmp"
echo
echo "median of $N run(s), pinned to core 0. One run can be 30% off, so quote this, not a single run."
