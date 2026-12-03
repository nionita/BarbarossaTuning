"""Relabel the endgame positions of TuneSGD -X exports with the Syzygy WDL tablebases: the game result of a position
with at most --max-men men (kings included, no castling rights) is replaced by its tablebase value from the side to
move: win 2, loss 0, draw 1; cursed wins and blessed losses (won or lost only without the 50 moves rule) count as
draws, as in a game. The tables assume a 50 moves counter of 0; the report counts the probed rows with a counter
above 0 (a few of them are draws in the game where the table says win).

The output directory gets every export file with the same rows and columns (only `result` changes; an extra column
would be read as a feature by hv_data.py) and a copy of weights.csv. With --only-tb only the probed rows are kept
(for fits and yardsticks of the end game alone). The report (stdout and tb-relabel.txt in the output) shows per
number of men the rows probed and the table game result x tablebase result.

Example:
    python tb_relabel.py --src exp-train --out exp-tb-train --tb C:\\Learn\\Data\\syzygy
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import chess
import chess.syzygy
import env_dlls  # noqa: F401  (before numpy)
import numpy as np
import pandas as pd


def men(fen: str) -> int:
    return sum(ch.isalpha() for ch in fen.split(" ", 1)[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="export directory (*-exp.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tb", required=True, help="directory with the Syzygy WDL files (*.rtbw)")
    ap.add_argument("--max-men", type=int, default=5)
    ap.add_argument("--only-tb", action="store_true", help="keep only the probed rows")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.out):
        raise SystemExit("--out must differ from --src")
    os.makedirs(a.out, exist_ok=True)
    tb = chess.syzygy.open_tablebase(a.tb)

    # counts[men][game result][tb result], and probed rows with a 50 moves counter > 0
    counts = np.zeros((a.max_men + 1, 3, 3), np.int64)
    m50_pos = 0
    total = missing = 0
    for f in sorted(glob.glob(os.path.join(a.src, "*-exp.csv"))):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        total += len(df)
        nm = df["fen"].map(men).to_numpy()
        probe = np.nonzero(nm <= a.max_men)[0]
        res = df["result"].to_numpy().copy()
        keep = np.zeros(len(df), bool)
        for i in probe:
            # source sv80 (0.8.0's FENs) ends the board part with a "/": python-chess refuses it
            bd, rest = df.at[i, "fen"].split(" ", 1)
            board = chess.Board(bd.rstrip("/") + " " + rest)
            if board.castling_rights:
                continue
            try:
                wdl = tb.probe_wdl(board)
            except (KeyError, chess.syzygy.MissingTableError):
                missing += 1
                continue
            new = 2 if wdl == 2 else 0 if wdl == -2 else 1
            old = int(res[i])
            counts[nm[i], old, new] += 1
            if int(float(df.at[i, "m50"])) > 0:
                m50_pos += 1
            res[i] = str(new)
            keep[i] = True
        df["result"] = res
        if a.only_tb:
            df = df[keep]
        df.to_csv(os.path.join(a.out, os.path.basename(f)), index=False)
    w = os.path.join(a.src, "weights.csv")
    if os.path.exists(w):
        shutil.copy(w, os.path.join(a.out, "weights.csv"))

    names = ["loss", "draw", "win"]
    rep = [f"{a.src} -> {a.out}: rows {total:,}, probed {int(counts.sum()):,} (max men {a.max_men}), "
           f"no table {missing:,}, probed with a 50 moves counter > 0: {m50_pos:,}"]
    for m in range(3, a.max_men + 1):
        c = counts[m]
        n = int(c.sum())
        if not n:
            continue
        changed = n - int(np.trace(c))
        rep.append(f"\n{m} men: {n:,} rows, result changed {changed:,} ({100 * changed / n:.1f}%); "
                   "rows: game result, columns: tablebase")
        rep.append("          " + "".join(f"{x:>10s}" for x in names))
        for g in range(3):
            rep.append(f"  {names[g]:8s}" + "".join(f"{int(v):10,d}" for v in c[g]))
    c = counts.sum(axis=0)
    n = int(c.sum())
    if n:
        rep.append(f"\nall: result changed {n - int(np.trace(c)):,} of {n:,} ({100 * (n - np.trace(c)) / n:.1f}%)")
    out = "\n".join(rep)
    print(out)
    with open(os.path.join(a.out, "tb-relabel.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
