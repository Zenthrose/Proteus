#!/usr/bin/env python3
"""repeat_check.py - does a reply start to repeat itself?

A decode loop shows up in two ways, and both are checked:

  1. the tail of the reply is periodic: the last block of words equals the one
     before it, three times over;
  2. a run of eight words appears three times anywhere in the reply.

Either one is a fail. A reply that is simply short is not a fail.

usage: repeat_check.py <text file>
       repeat_check.py --selftest
"""
import re
import sys

MIN_REPEAT = 3        # identical blocks in a row before the tail counts as a loop
MIN_RUN = 12          # words the repeating run must cover, so a 2 word echo of
                      # a phrase is not called a loop
MAX_PERIOD = 20       # words in the block that repeats
NGRAM = 8             # words in the block that must not appear three times
NGRAM_TIMES = 3


def words(text):
    return re.findall(r"[0-9A-Za-z']+", text.lower())


def tail_loop(w, repeats=MIN_REPEAT, max_period=MAX_PERIOD):
    """The smallest block that repeats to the end of the reply, or None.

    A short block must repeat more times, so the run always covers MIN_RUN
    words: one phrase echoed twice is speech, twelve words of it is a loop.
    """
    n = len(w)
    for p in range(1, min(max_period, n // repeats) + 1):
        rep = max(repeats, -(-MIN_RUN // p))
        if n < p * rep:
            continue
        ok = True
        for k in range(1, rep):
            end = n - k * p
            if end - p < 0 or w[end - p:end] != w[end:end + p]:
                ok = False
                break
        if ok:
            return p, rep
    return None


def ngram_loop(w, n=NGRAM, times=NGRAM_TIMES):
    """A block of n words that appears `times` times, or None."""
    seen = {}
    for i in range(len(w) - n + 1):
        key = " ".join(w[i:i + n])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= times:
            return key
    return None


def check(text):
    w = words(text)
    hit = tail_loop(w)
    if hit:
        p, rep = hit
        last = " ".join(w[len(w) - p:])
        return False, "the last %d words are one %d word block %d times: \"%s\"" % (
            p * rep, p, rep, last)
    big = ngram_loop(w)
    if big:
        return False, "these %d words appear %d times: \"%s\"" % (NGRAM, NGRAM_TIMES, big)
    return True, "ok: %d words, no repeated block" % len(w)


def selftest():
    import random
    rnd = random.Random(7)
    vocab = ("engine weight stream token cache disk block latent expert router "
             "window norm rope layer head value score matrix row column").split()
    clean = " ".join(rnd.choice(vocab) for _ in range(400))
    loop = " ".join(rnd.choice(vocab) for _ in range(120))
    loop += " the same short phrase again and again"
    loop += " the same short phrase again and again" * 2

    ok1, why1 = check(clean)
    ok2, why2 = check(loop)
    # a two-word stutter inside one sentence is not a decode loop
    one = " ".join(rnd.choice(vocab) for _ in range(60)) + " very very slowly"
    ok3, _ = check(one)
    # a real eight word loop away from the tail must still be caught
    tail = " ".join(rnd.choice(vocab) for _ in range(80))
    mid = " please continue with the next part of the story now " * 3
    ok4, why4 = check(tail + mid + tail)
    print("  clean text:      %s (%s)" % ("pass" if ok1 else "FAIL", why1))
    print("  tail loop:       %s (%s)" % ("pass" if not ok2 else "FAIL", why2))
    print("  two-word repeat: %s" % ("pass" if ok3 else "FAIL"))
    print("  loop in middle:  %s (%s)" % ("pass" if not ok4 else "FAIL", why4))
    return 0 if (ok1 and not ok2 and ok3 and not ok4) else 1


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        return selftest()
    if len(sys.argv) != 2:
        print("usage: %s <text file> | --selftest" % sys.argv[0], file=sys.stderr)
        return 2
    with open(sys.argv[1], "r", errors="replace") as f:
        text = f.read()
    ok, why = check(text)
    print("  %s   %s" % ("pass" if ok else "FAIL", why))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
