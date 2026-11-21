"""Depth, speed and results per engine from a fastchess or cutechess PGN."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pgn_games.py, also with python -I
from pgn_games import find_engine, read_games, time_control  # noqa: E402

HELP = """\
Reads the move comments of a fastchess PGN ({+0.32/13 1.470s, n=..., nps=...}) or a cutechess PGN
({+0.32/13 1.5s}) and prints:

  Results     per engine: games, points, W/D/L and percent (pairs of engines in one file are summed per
              engine; with a gauntlet the line of the gauntlet engine is the one to read).
  Terminations  Termination tag and the text of the last comment (mates, repetition, adjudication,
              "loses on time"); time losses are counted per losing engine.
  Per engine  moves with a comment (book moves left out), average depth, average time per move,
              nps (mean of the per-move nps, fastchess only; "nodes/time" = total nodes / total time).
  Per phase   the same by the game's move number (--phases 20,40,60 gives 1-20, 21-40, 41-60, 61-).
  --games     one line per game: result for the engine found by --engine, plies, its average depth and
              time, the clock it had left at the end (estimated from the TimeControl tag: base + inc per
              move - sum of the times; GUI overheads are not in the comments, so this is an upper bound).

Depths of different engines are not comparable (other pruning and reductions), nor are their evals.
The engine of interest is found by the regex --engine (default: barbarossa) in the White/Black tags."""


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn")
    ap.add_argument("--engine", default="barbarossa", help="regex (case-insensitive) for the engine of interest")
    ap.add_argument("--phases", default="20,40,60", help="last move number of each phase, comma separated")
    ap.add_argument("--games", action="store_true", help="also one line per game")
    args = ap.parse_args()

    bounds = [int(x) for x in args.phases.split(",") if x.strip()]

    def phase_of(n):
        for i, b in enumerate(bounds):
            if n <= b:
                return i
        return len(bounds)

    phase_names = []
    lo = 1
    for b in bounds:
        phase_names.append(f"{lo}-{b}")
        lo = b + 1
    phase_names.append(f"{lo}-")

    games = list(read_games(args.pgn))
    if not games:
        sys.exit("no games")
    names = sorted({g.white for g in games} | {g.black for g in games})
    ours = find_engine(names, args.engine)

    res = defaultdict(Counter)
    terms = Counter()
    time_losses = Counter()
    agg = defaultdict(lambda: defaultdict(list))       # engine -> key -> values
    ph = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rows = []
    for g in games:
        for name in (g.white, g.black):
            s = g.score_of(name)
            if s is not None:
                res[name][s] += 1
        terms[g.termination()] += 1
        if g.time_loss() and g.result in ("1-0", "0-1"):
            time_losses[g.black if g.result == "1-0" else g.white] += 1
        per = defaultdict(lambda: defaultdict(list))
        for m in g.moves:
            if m.depth is None:
                continue
            for d in (agg[m.engine], ph[m.engine][phase_of(m.number)], per[m.engine]):
                d["depth"].append(m.depth)
                d["time"].append(m.time)
                if m.nps is not None:
                    d["nps"].append(m.nps)
                if m.nodes is not None:
                    d["nodes"].append(m.nodes)
                    d["ntime"].append(m.time)
        rows.append((g, per))

    print(f"{args.pgn}: {len(games)} games, engines {', '.join(names)}; --engine '{args.engine}' -> {', '.join(ours) or 'none'}")
    print("\nResults (points of the engine in the line):")
    for name in names:
        c = res[name]
        n = sum(c.values())
        pts = c[1.0] + 0.5 * c[0.5]
        print(f"  {name:32} games {n:4}  points {pts:6.1f}  +{c[1.0]} ={c[0.5]} -{c[0.0]}  {100 * pts / n if n else 0:5.1f}%"
              f"  time losses {time_losses[name]}")
    print("\nTerminations:")
    for t, n in terms.most_common():
        print(f"  {n:4}  {t}")

    def line(label, d):
        nps = f"{mean(d['nps']) / 1000:7.0f}k" if d["nps"] else "       -"
        npt = f"{sum(d['nodes']) / sum(d['ntime']) / 1000:7.0f}k" if d["nodes"] and sum(d["ntime"]) > 0 else "       -"
        return f"{label:32} moves {len(d['depth']):6}  depth {mean(d['depth']):6.2f}  time {mean(d['time']):6.2f}s  nps {nps}  nodes/time {npt}"

    print("\nPer engine (moves with a depth/time comment):")
    for name in names:
        print("  " + line(name, agg[name]))
    print("\nPer phase (move numbers):")
    for name in names:
        print(f"  {name}")
        for i, pn in enumerate(phase_names):
            d = ph[name][i]
            if d["depth"]:
                print("    " + line(pn, d))

    if args.games:
        print("\nPer game (" + (ours[0] if ours else "engine of interest not found") + "):")
        for g, per in rows:
            if not ours:
                break
            me = ours[0] if ours[0] in (g.white, g.black) else None
            if me is None:
                continue
            d = per[me]
            tc = time_control(g.tags)
            clock = ""
            if tc and d["time"]:
                nm = len(d["time"])
                clock = f"  clock at end <= {tc[0] + tc[1] * nm - sum(d['time']):6.1f}s"
            opp = g.black if me == g.white else g.white
            print(f"  game {g.index:4} {'W' if me == g.white else 'B'} vs {opp:24} {g.result:7} plies {len(g.moves):4}"
                  f"  depth {mean(d['depth']):5.2f}  time {mean(d['time']):5.2f}s  think {sum(d['time']):6.1f}s{clock}"
                  f"  {g.termination()}")


if __name__ == "__main__":
    main()
