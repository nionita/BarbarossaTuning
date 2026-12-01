"""Split the PGN of a gauntlet by opponent: one <opponent>.pgn per opponent of the given engine.

Used before joining the data of a gauntlet per opponent (uci_data.py --pgn <dir>/<opponent>.pgn, one data
source per opponent). Games in which the engine does not play (e.g. between two versions) go to
<white>-<black>.pgn.

    python split_pgn_opp.py <games.pgn> <out dir> <engine name as in the PGN>
"""
import argparse
import os
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", help="PGN of the gauntlet (fastchess)")
    ap.add_argument("outdir", help="output folder for <opponent>.pgn")
    ap.add_argument("engine", help="the engine's exact name in the White / Black tags")
    a = ap.parse_args()
    txt = open(a.pgn, encoding="utf-8").read()
    games = [g for g in re.split(r'(?=\[Event )', txt) if g.strip()]
    by = {}
    for g in games:
        w = re.search(r'\[White "([^"]+)"', g).group(1)
        b = re.search(r'\[Black "([^"]+)"', g).group(1)
        if w == a.engine:
            key = b
        elif b == a.engine:
            key = w
        else:
            key = f"{w}-{b}"
        by.setdefault(key, []).append(g)
    os.makedirs(a.outdir, exist_ok=True)
    for o, gs in sorted(by.items()):
        with open(os.path.join(a.outdir, f"{o}.pgn"), "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(gs))
        print(o, len(gs))


if __name__ == "__main__":
    main()
