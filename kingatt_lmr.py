"""LMR census split by king pressure (Barbarossa branch lmrka, SelfPlay with the flags lmrcensus and reproselfplay):
are the reductions more often wrong in nodes where a king is pressed?

Reads the "census,key,n" lines of `SelfPlay -P` outputs. Key = (kind + 10 * pc) * 10000 + level * 100 + a * 10 + b
(Search.Core census), pc: 0 no king pressed, 1 the mover's king (2+ enemy pieces on its zone), 2 the other king, 3 both.
Kinds: 2 reduced (a = d1 class, b = w class), 3 failed high on the reduced search (re-searched), 4 confirmed by the
full depth re-search (the reduction hid a move that cuts), 5 not reduced, 6 sum of the reductions.

Rates per pressure class: fail high = kind 3 / kind 2, confirmed = kind 4 / kind 2, mean reduction = kind 6 / kind 2.
Because the classes differ in depth and move number, the rates are also given standardized: each class's rates per
(level, d1 class, w class) cell weighted by the cell counts of class 0 (no king pressed).
Usage: kingatt_lmr.py <out.txt> ...
"""
import re
import sys
from collections import defaultdict

PC = ["none", "mover's king", "other king", "both"]


def read(fns):
    c = defaultdict(int)
    for fn in fns:
        with open(fn, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r"census,(\d+),(\d+)", line.strip())
                if m:
                    k, n = int(m.group(1)), int(m.group(2))
                    kp = k // 10000
                    c[(kp % 10, kp // 10, k // 100 % 100, k // 10 % 10, k % 10)] += n
    return c


def main():
    c = read(sys.argv[1:])
    cells = defaultdict(lambda: defaultdict(int))      # (pc) -> (kind, lv, a, b) -> n
    for (kind, pc, lv, a, b), n in c.items():
        cells[pc][(kind, lv, a, b)] += n
    base = cells[0]
    keys2 = [k for k in base if k[0] == 2]
    print(f"{'pressure':14s} {'reduced':>11s} {'not red.':>10s} {'red. share':>10s} {'mean red':>8s} "
          f"{'fail high':>9s} {'confirmed':>9s} | std: {'fail high':>9s} {'confirmed':>9s}")
    for pc in range(4):
        x = cells[pc]
        red = sum(n for k, n in x.items() if k[0] == 2)
        nred = sum(n for k, n in x.items() if k[0] == 5)
        fh = sum(n for k, n in x.items() if k[0] == 3)
        cf = sum(n for k, n in x.items() if k[0] == 4)
        sr = sum(n for k, n in x.items() if k[0] == 6)
        if red == 0:
            continue
        # standardized to the cells of class 0
        wsum = fhs = cfs = 0.0
        for k in keys2:
            r = x.get(k, 0)
            if r < 20:
                continue
            w = base[k]
            wsum += w
            fhs += w * x.get((3,) + k[1:], 0) / r
            cfs += w * x.get((4,) + k[1:], 0) / r
        print(f"{PC[pc]:14s} {red:11,d} {nred:10,d} {red / (red + nred):10.3f} {sr / red:8.2f} "
              f"{fh / red:9.4f} {cf / red:9.4f} |      {fhs / wsum:9.4f} {cfs / wsum:9.4f}")
    print("\nby d1 class (fail high / confirmed per reduced), classes none | mover's king | other | both")
    for a, lab in enumerate(["d1 2-3", "d1 4-6", "d1 7-10", "d1 11+"]):
        parts = []
        for pc in range(4):
            x = cells[pc]
            red = sum(n for k, n in x.items() if k[0] == 2 and k[2] == a)
            fh = sum(n for k, n in x.items() if k[0] == 3 and k[2] == a)
            cf = sum(n for k, n in x.items() if k[0] == 4 and k[2] == a)
            parts.append(f"{fh / red:.4f} / {cf / red:.4f} ({red:,})" if red else "-")
        print(f"  {lab:8s} " + " | ".join(parts))
    print("\nby w class (moves since the last capture)")
    for b, lab in enumerate(["w <= 2", "w 3-5", "w 6-10", "w 11+"]):
        parts = []
        for pc in range(4):
            x = cells[pc]
            red = sum(n for k, n in x.items() if k[0] == 2 and k[3] == b)
            fh = sum(n for k, n in x.items() if k[0] == 3 and k[3] == b)
            cf = sum(n for k, n in x.items() if k[0] == 4 and k[3] == b)
            parts.append(f"{fh / red:.4f} / {cf / red:.4f} ({red:,})" if red else "-")
        print(f"  {lab:8s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
