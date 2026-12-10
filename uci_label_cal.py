#!/usr/bin/env python3
"""Calibration table of a uci_label.py --stats file: per depth the nodes and engine time per position (mean,
median, 90th percentile) and the depth whose mean nodes are nearest to --target.

    python uci_label_cal.py C:\\Learn\\Tune\\offpol-data\\cal2k-out\\stats-a.csv --target 20000
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict


def pct(xs: list[int], q: float) -> int:
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stats")
    ap.add_argument("--target", type=float, default=20000, help="wanted mean nodes per position")
    args = ap.parse_args()
    nodes: dict[int, list[int]] = defaultdict(list)
    tms: dict[int, list[int]] = defaultdict(list)
    with open(args.stats, newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["nodes"]) <= 0:            # terminal positions, labelled without a search
                continue
            d = int(r["depth"])
            nodes[d].append(int(r["nodes"]))
            tms[d].append(int(r["time_ms"]))
    print("depth  positions  nodes mean  median     p90   ms mean  median  p90  knps")
    best = None
    for d in sorted(nodes):
        n = sorted(nodes[d])
        t = sorted(tms[d])
        mn = sum(n) / len(n)
        mt = sum(t) / len(t)
        print(f"{d:5d} {len(n):10d} {mn:11.0f} {pct(n, .5):7d} {pct(n, .9):7d} {mt:9.1f} {pct(t, .5):7d} "
              f"{pct(t, .9):4d} {mn / max(mt, 1e-9):5.0f}")
        if best is None or abs(mn - args.target) < abs(best[1] - args.target):
            best = (d, mn)
    if best:
        print(f"nearest to {args.target:.0f} nodes: depth {best[0]} ({best[1]:.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
