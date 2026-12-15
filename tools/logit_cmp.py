#!/usr/bin/env python3
"""Compare two float32 logit dumps from --logits-dump.

usage: tools/logit_cmp.py a.bin b.bin [relative limit, default 2e-2]

The limit is on the top 100 logits, the part a sampler can pick from. What
happens deeper in the distribution is printed for the record, not judged: a
logit near zero divides by a small number, so its relative error says little.

Every error is measured against the largest logit in the file, not against the
logit itself: a model whose logits are all negative (a log-softmax output) has
no positive value to divide by, and a fraction of the largest logit is the number
that decides the next token.

Exit 1 when the top-1 token differs or the top-100 error is over the limit.
"""
import struct
import sys

TOP = 100


def read(path):
    data = open(path, "rb").read()
    if len(data) % 4:
        sys.exit(f"{path}: size is not a whole number of float32 values")
    return struct.unpack(f"<{len(data) // 4}f", data)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a, b = read(sys.argv[1]), read(sys.argv[2])
    if len(a) != len(b):
        sys.exit(f"size differs: {len(a)} against {len(b)} logits")
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 2e-2

    scale = max(abs(x) for x in a) or 1.0
    order = sorted(range(len(a)), key=lambda i: -a[i])
    top = order[:TOP]
    worst_top, at = 0.0, -1
    for i in top:
        e = abs(a[i] - b[i]) / scale
        if e > worst_top:
            worst_top, at = e, i
    floor = scale * 0.1
    worst_all = max((abs(x - y) / scale for x, y in zip(a, b) if abs(x) >= floor),
                    default=0.0)

    top1 = max(range(len(b)), key=b.__getitem__)
    top1_ok = order[0] == top1
    print(f"logits: {len(a)}, top-1 {order[0]} against {top1} "
          f"({'same' if top1_ok else 'DIFFERENT'})")
    print(f"max error of the top {TOP}, as a fraction of the largest logit: "
          f"{worst_top:.2e} at {at}, limit {limit:.2e}")
    print(f"max error of every logit at least a tenth of the largest: {worst_all:.2e} "
          f"(for the record)")
    sys.exit(0 if top1_ok and worst_top <= limit else 1)


if __name__ == "__main__":
    main()
