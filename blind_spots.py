"""Blind spots of Barbarossa in games against stronger engines: the positions it still thinks about equal while the
opponent already sees itself clearly winning, until Barbarossa realizes the loss (the user's idea, 2026-12-03).

Input as uci_data.py: Barbarossa's -d data files and the fastchess PGN (both engines' evals in the move comments,
each from its mover's view). In every lost game of Barbarossa, per move of Barbarossa (ply p):
    B(p) = Barbarossa's root score (cp, its view), O(p) = the opponent's eval of its reply (cp, its view)
    realization r = the first ply with B <= -R (--realized); a game without one is skipped (the loss came by a
        sudden tactic, a mate or the clock)
    start s = the first ply before r from which O >= T (--opp-win) at every later move of Barbarossa up to r,
        and B(s) >= -E (--equal): Barbarossa "does not see it yet"
    window = the moves s .. r - 1; kept only with at least --min-len moves (a short window is a combination
        beyond the horizon, which a static eval cannot learn)
--select signal (default) takes the windows by the evals alone, in every game: the first run of Barbarossa's moves
with O >= T and B > -R that starts with B >= -E, at least --min-len moves; the label is the real result. Selecting
by the result (lost) would bias the labels: in ug-mbgp-a this signal ended in a loss of Barbarossa only in 64-85% of
the games (T 150; ByteKnight's a draw in a third), so the opponents are no oracle.
The search leaves of the window's moves are written in the format of SelfPlay --data (fen, leaf score, result from
the leaf's side to move: the loss of Barbarossa) to <out>/<name>-s<i>-filt.csv, with a .meta (game, ply, B, O,
opponent, window start, window length); games round robin over --shards. The report gives the counts per opponent
and the window lengths.

Example:
    python blind_spots.py --data C:\\Learn\\Data\\raw\\games\\ug-mbgp-a\\eng --pgn ...\\games.pgn --engine r100a
        --out C:\\Learn\\Tune\\blind --name bs-mbgp
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import pgn_games as pg
import uci_data as ud


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="data files (-d) or directories")
    ap.add_argument("--pgn", required=True, help="the PGN of the games (one file: game numbers as uci_data.py)")
    ap.add_argument("--engine", required=True, help="name of Barbarossa in the PGN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--opp-win", type=int, default=150, help="T: opponent's eval (cp) from the window start on")
    ap.add_argument("--equal", type=int, default=50, help="E: Barbarossa's score >= -E at the window start")
    ap.add_argument("--realized", type=int, default=150, help="R: Barbarossa's score <= -R = it realizes the loss")
    ap.add_argument("--min-len", type=int, default=3, help="minimum window length (moves of Barbarossa)")
    ap.add_argument("--select", choices=["signal", "lost"], default="signal",
                    help="signal: windows by the evals alone, every result, the real result as label (no "
                         "selection by the result); lost: only lost games, up to the realization")
    a = ap.parse_args()
    stats: Counter = Counter()
    terms: Counter = Counter()

    files = ud.find_files(a.data, "barbarossa-*.data")
    games, by_pos, by_ply = ud.read_pgn([a.pgn], a.engine, stats, terms)
    rows = {}
    for f in files:
        for seg in ud.read_data_file(f, stats):
            for s, (g, ply, white) in ud.assign_segment(seg, by_pos, by_ply, stats):
                if s.leaf and (g, ply) not in rows:
                    rows[(g, ply)] = (s, white)
    by_game = defaultdict(dict)
    for (g, ply), v in rows.items():
        by_game[g][ply] = v

    pgn = {gm.index: gm for gm in pg.read_games(a.pgn)}
    opp_of = {}
    windows = []
    lens = Counter()
    lost = Counter()
    skipped = Counter()
    results = defaultdict(Counter)                 # signal mode: opponent -> game result -> windows
    for g, gm in pgn.items():
        if g not in games or (a.select == "lost" and games[g].result != 0):
            continue
        opp = gm.black if gm.white == a.engine else gm.white
        opp_of[g] = opp
        lost[opp] += 1
        plies = by_game.get(g, {})
        seq = []                                   # (ply, B, O)
        for p in sorted(plies):
            s, _ = plies[p]
            if s.root_score is None or p >= len(gm.moves):
                continue
            o = gm.moves[p].score                  # the opponent's reply (0-based index p = ply p + 1)
            if o is None:
                continue
            seq.append((p, s.root_score, round(100 * o)))
        if a.select == "signal":
            # the first run of moves with O >= T while B > -R, starting with B >= -E; any result
            st = next((i for i, (_, b, o) in enumerate(seq) if o >= a.opp_win and b >= -a.equal), None)
            if st is None:
                skipped["no signal"] += 1
                continue
            en = st
            while en < len(seq) and seq[en][2] >= a.opp_win and seq[en][1] > -a.realized:
                en += 1
            n = en - st
            if n < a.min_len:
                skipped[f"signal shorter than {a.min_len}"] += 1
                continue
            lens[min(n, 20)] += 1
            results[opp][games[g].result] += 1
            windows.append((g, opp, seq[st:en], n))
            continue
        r = next((i for i, (_, b, _) in enumerate(seq) if b <= -a.realized), None)
        if r is None:
            skipped["no realization (sudden loss)"] += 1
            continue
        st = r
        while st > 0 and seq[st - 1][2] >= a.opp_win:
            st -= 1
        while st < r and seq[st][1] < -a.equal:
            st += 1
        n = r - st
        if n == 0:
            skipped["no window (opponent not clearly winning before the realization)"] += 1
            continue
        if n < a.min_len:
            skipped[f"window shorter than {a.min_len}"] += 1
            continue
        lens[min(n, 20)] += 1
        windows.append((g, opp, seq[st:r], n))

    os.makedirs(a.out, exist_ok=True)
    names = [os.path.join(a.out, f"{a.name}-s{i + 1}-filt.csv") for i in range(max(1, a.shards))]
    for fn in names:
        if os.path.exists(fn):
            print(f"{fn} exists, not overwritten", file=sys.stderr)
            return 2
    fds = [open(fn, "w", newline="\n") for fn in names]
    fms = [open(fn + ".meta", "w", newline="\n") for fn in names]
    for h in fms:
        h.write("game,ply,root_score,opp_score,opponent,start,length\n")
    per_opp = Counter()
    nrows = 0
    for i, (g, opp, win, n) in enumerate(windows):
        sh = i % len(names)
        for p, b, o in win:
            s, mover_white = by_game[g][p]
            leaf_white = s.leaf.split()[1] == "w"
            gr = games[g].result                   # Barbarossa's result (0 in the lost mode)
            res = gr if leaf_white == mover_white else 2 - gr
            fds[sh].write(f"{s.leaf},{s.leaf_score},{res}\n")
            fms[sh].write(f"{g},{p},{b},{o},{opp},{win[0][0]},{n}\n")
            nrows += 1
        per_opp[opp] += n
    for h in fds + fms:
        h.close()

    rep = [f"games {len(pgn):,}, of {a.engine} with a result {len(games):,}, "
           f"{a.select} mode, considered {sum(lost.values()):,}; "
           f"windows {len(windows):,}, positions {nrows:,} (T {a.opp_win}, E {a.equal}, R {a.realized}, "
           f"min length {a.min_len})"]
    for k, v in skipped.most_common():
        rep.append(f"  skipped games: {k}: {v:,}")
    wins = Counter(opp for _, opp, _, _ in windows)
    if a.select == "signal":
        rep.append("per opponent: games, windows (Barbarossa lost / drew / won), share lost, positions")
        for opp in sorted(lost):
            c = results[opp]
            n = sum(c.values())
            share = f"{100 * c[0] / n:5.1f}%" if n else "    -"
            rep.append(f"  {opp:14s} {lost[opp]:6,d} {wins[opp]:6,d} ({c[0]:,} / {c[1]:,} / {c[2]:,}) {share} "
                       f"{per_opp[opp]:7,d}")
    else:
        rep.append("per opponent: lost games, windows, positions")
        for opp in sorted(lost):
            rep.append(f"  {opp:14s} {lost[opp]:6,d} {wins[opp]:6,d} {per_opp[opp]:7,d}")
    rep.append("window length (moves of Barbarossa; 20 = 20 or more): "
               + ", ".join(f"{k}: {v}" for k, v in sorted(lens.items())))
    out = "\n".join(rep)
    print(out)
    with open(os.path.join(a.out, f"{a.name}-report.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
