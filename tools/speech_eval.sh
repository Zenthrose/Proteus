#!/bin/sh
# Real-speech evaluation: several voices, speaking rates and a noise condition.
# Synthesizes short utterances with ffmpeg's flite filter, runs the model on each
# WAV and reports word error rate (WER) per condition.
#
# usage: tools/speech_eval.sh <model.gguf> <mmproj.gguf> [outdir]
# Needs: ./proteus, ffmpeg with the flite filter, python3.
set -eu

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <model.gguf> <mmproj.gguf> [outdir]" >&2
    exit 2
fi
MODEL=$1
MMPROJ=$2
OUT=${3:-/tmp/proteus-speech-eval}
BIN=${BIN:-./proteus}
THREADS=${THREADS:-4}

[ -x "$BIN" ] || { echo "build first: make" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no model: $MODEL" >&2; exit 2; }
[ -f "$MMPROJ" ] || { echo "no projector: $MMPROJ" >&2; exit 2; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is needed" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is needed" >&2; exit 2; }
ffmpeg -hide_banner -filters 2>/dev/null | grep -q ' flite ' || {
    echo "ffmpeg was built without the flite filter" >&2
    exit 2
}

mkdir -p "$OUT"
cat > "$OUT/sentences.txt" <<'EOF'
the quick brown fox jumps over the lazy dog
please open the window and let some fresh air in
the train leaves at seven thirty from platform four
remember to save your work before you close the editor
EOF

# Build the corpus: 2 voices x 3 rates x 4 sentences, plus a noisy set.
i=0
while IFS= read -r text; do
    i=$((i + 1))
    for voice in kal slt; do
        for rate in 0.85 1.0 1.25; do
            wav="$OUT/s${i}_${voice}_${rate}.wav"
            ffmpeg -nostdin -hide_banner -loglevel error -y \
                -f lavfi -i "flite=text='$text':voice=$voice" \
                -af "atempo=$rate,aresample=16000" -ac 1 -c:a pcm_s16le "$wav"
        done
    done
done < "$OUT/sentences.txt"

python3 - "$OUT" <<'PY'
import glob, os, random, struct, sys, wave
out = sys.argv[1]
random.seed(7)
for w in glob.glob(os.path.join(out, "s*_*.wav")):
    if "_noisy" in w:
        continue
    with wave.open(w, "rb") as f:
        rate, ch, sw, n = f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()
        raw = f.readframes(n)
    if sw != 2:
        continue
    vals = list(struct.unpack("<%dh" % (len(raw) // 2), raw))
    noisy = [max(-32768, min(32767, v + int(random.gauss(0, 500)))) for v in vals]
    dst = w[:-4] + "_noisy.wav"
    with wave.open(dst, "wb") as f:
        f.setnchannels(ch)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(struct.pack("<%dh" % len(noisy), *noisy))
PY

cat > "$OUT/wer.py" <<'PY'
import glob, os, re, subprocess, sys
out, model, mmproj, binp, threads = sys.argv[1:6]
prompt = "Transcribe the speech exactly."
def norm(s):
    return re.findall(r"[a-z0-9']+", s.lower())
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r)][len(h)], len(r)
sent = [l.strip() for l in open(os.path.join(out, "sentences.txt")) if l.strip()]
total_e = total_n = 0
for wav in sorted(glob.glob(os.path.join(out, "s*.wav"))):
    base = os.path.basename(wav)
    idx = int(base[1:].split("_")[0]) - 1
    cond = base.split("_", 1)[1].rsplit(".", 1)[0]
    cmd = [binp, "-m", model, "--mmproj", mmproj, "--audio", wav,
           "-p", prompt, "-n", "64", "--greedy", "--threads", threads]
    try:
        hyp = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=180)
    except Exception as e:
        hyp = ""
    e, n = wer(sent[idx], hyp)
    total_e += e
    total_n += n
    print("%-28s WER %5.1f%%  hyp: %s" % (base, 100.0 * e / max(n, 1), hyp.strip()[:80]))
print("overall: %d errors in %d words = %.1f%% WER" %
      (total_e, total_n, 100.0 * total_e / max(total_n, 1)))
PY
python3 "$OUT/wer.py" "$OUT" "$MODEL" "$MMPROJ" "$BIN" "$THREADS"
