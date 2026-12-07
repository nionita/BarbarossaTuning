"""King-attack positions from games of Barbarossa against other engines, as a targeted data set for king terms.

Register (Barbarossa, SEARCH-IDEAS.md): "King pressure and futility", 2026-12-07. In games against stronger engines
Barbarossa's optimism over its opponent grows with the number of enemy pieces attacking its king zone, the
opponents' does not with theirs: Barbarossa rates the danger to its own king lower. This script collects the
searches of Barbarossa whose root has its king pressed, with their quiet leaves (the eval's domain), so that king
features can be tested on them (skill eval-term-test) against a control set from the same games.

Input as uci_data.py: Barbarossa's -d data files and the fastchess PGN (one file; game numbers as uci_data.py).
Per move of Barbarossa (root R, its root score B, the opponent's eval O of its reply, both from their movers' view):
    kp_own = enemy N, B, R, Q attacking Barbarossa's king zone at R (king square and its neighbours, as
             Search.Core.kingPressed), kp_opp = the same against the opponent's king
    group "press": kp_own >= --min-press; group "ctrl": kp_own == 0, every --ctrl-step-th such move (about as many
             positions as "press"), from the same games
Moves with |B| > --max-score cp are skipped (decided positions), games against --skip players too.
Output per group, games round robin over --shards: <out>/<name>-<group>-s<i>-filt.csv (leaf fen, leaf score, result
from the leaf's side to move: 0 / 1 / 2), the format of SelfPlay --data, plus .meta (game, ply, B, O, gap = B + O,
kp_own, kp_opp, opponent, root fen). TuneSGD -X exports them like other data.

Example:
    python kingatt_set.py --data C:\\Learn\\Data\\raw\\games\\bsw-g1\\eng --pgn ...\\bsw-g1\\games.pgn --engine r100b
        --skip r100b-bs5 --out C:\\Learn\\Tune\\kingatt --name ka-g1
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import chess

import pgn_games as pg
import uci_data as ud


def pressure(board: chess.Board, color: bool) -> int:
    """Enemy N, B, R, Q attacking the king zone (king square and neighbours) of color."""
    k = board.king(color)
    if k is None:
        return 0
    zone = board.attacks_mask(k) | chess.BB_SQUARES[k]
    n = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for sq in board.pieces(pt, not color):
            if board.attacks_mask(sq) & zone:
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="data files (-d) or directories")
    ap.add_argument("--pgn", required=True, help="the PGN of the games (one file)")
    ap.add_argument("--engine", required=True, help="name of Barbarossa in the PGN")
    ap.add_argument("--skip", nargs="*", default=[], help="opponents whose games are left out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--min-press", type=int, default=2, help="kp_own of the group press")
    ap.add_argument("--ctrl-step", type=int, default=4, help="every n-th move with kp_own 0 goes to ctrl")
    ap.add_argument("--max-score", type=int, default=300, help="skip moves with |B| above (cp)")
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

    groups = {"press": [], "ctrl": []}
    count = Counter()
    nctrl = 0
    for gm in pg.read_games(a.pgn):
        g = gm.index
        if g not in games:
            continue
        opp = gm.black if gm.white == a.engine else gm.white
        if opp in a.skip:
            count["games skipped (opponent)"] += 1
            continue
        count["games"] += 1
        for p in sorted(by_game.get(g, {})):
            s, mover_white = by_game[g][p]
            if s.root_score is None or p >= len(gm.moves) or abs(s.root_score) > a.max_score:
                continue
            o = gm.moves[p].score
            if o is None:
                continue
            o = round(100 * o)
            board = ud.barbarossa_board(s.root)
            me = board.turn
            kp_own, kp_opp = pressure(board, me), pressure(board, not me)
            count[f"moves kp_own {min(kp_own, 3)}"] += 1
            if kp_own >= a.min_press:
                grp = "press"
            elif kp_own == 0:
                nctrl += 1
                if nctrl % a.ctrl_step:
                    continue
                grp = "ctrl"
            else:
                continue
            groups[grp].append((g, p, s, mover_white, o, kp_own, kp_opp, opp, board.fen()))

    os.makedirs(a.out, exist_ok=True)
    rep = [f"{a.engine}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(count.items()))]
    for grp, items in groups.items():
        names = [os.path.join(a.out, f"{a.name}-{grp}-s{i + 1}-filt.csv") for i in range(max(1, a.shards))]
        for fn in names:
            if os.path.exists(fn):
                print(f"{fn} exists, not overwritten", file=sys.stderr)
                return 2
        fds = [open(fn, "w", newline="\n") for fn in names]
        fms = [open(fn + ".meta", "w", newline="\n") for fn in names]
        for h in fms:
            h.write("game,ply,root_score,opp_score,gap,kp_own,kp_opp,opponent,root\n")
        res = Counter()
        gaps = []
        for g, p, s, mover_white, o, kp_own, kp_opp, opp, root in items:
            sh = g % len(names)
            leaf_white = s.leaf.split()[1] == "w"
            gr = games[g].result
            r = gr if leaf_white == mover_white else 2 - gr
            fds[sh].write(f"{s.leaf},{s.leaf_score},{r}\n")
            fms[sh].write(f"{g},{p},{s.root_score},{o},{s.root_score + o},{kp_own},{kp_opp},{opp},{root}\n")
            res[gr] += 1
            gaps.append(s.root_score + o)
        for h in fds + fms:
            h.close()
        n = len(items)
        mg = sum(gaps) / n if n else 0
        rep.append(f"{grp}: {n:,} positions from {len(set(x[0] for x in items)):,} games; Barbarossa's game result "
                   f"lost / drawn / won {res[0]:,} / {res[1]:,} / {res[2]:,}; mean gap {mg:+.0f} cp")
    out = "\n".join(rep)
    print(out)
    with open(os.path.join(a.out, f"{a.name}-report.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
