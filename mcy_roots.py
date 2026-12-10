"""Roots with a teacher move for the move-choice yardstick (mcy).

Two teachers from the same games:
  T1  Barbarossa's own move at the roots of its searches in play (data files of Barbarossa -d, lines
      S|ply|start|root fen|root score|leaf score|leaf fen|best move; N at every ucinewgame);
  T3  the opponent's move at the positions the opponent faced (fastchess PGN, the engine named --engine-name
      is Barbarossa, every other name an opponent; the move comment {+0.34/16 1.341s} gives its score).

Kept: every --every-th candidate (per teacher, in file order), side to move not in check, at least two legal
moves, the teacher move legal, |score| <= --max-score (T1: Barbarossa's root score, T3: the opponent's own score;
mate scores and book moves dropped), positions deduplicated per teacher (placement, side, castling, en passant).

Output in --out:
  <name>-t1.csv, <name>-t3.csv          id,fen  (input of SelfPlay --move-leaves)
  <name>-t1.meta.csv, <name>-t3.meta.csv  id,teacher,game,ply,score,npm,src  (teacher in UCI, npm = non pawn
                                        material of both sides, N = B = 3, R = 5, Q = 9; game identifies the game
                                        for bootstraps: rows of one game are not independent)

Example:
    python mcy_roots.py --data C:\\Learn\\Data\\raw\\games\\bsw-g1\\eng C:\\Learn\\Data\\raw\\games\\bsw-g2\\eng
        --pgn C:\\Learn\\Data\\raw\\games\\bsw-g1\\pgn-r100b C:\\Learn\\Data\\raw\\games\\bsw-g2\\pgn-r100b
        --engine-name r100b --every 8 --out C:\\Learn\\Tune\\mcy-data\\roots --name bsw
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import chess
import chess.pgn

NPM = {"n": 3, "b": 3, "r": 5, "q": 9}
SCORE_RE = re.compile(r"^\s*([+-]?)(M?)(\d+(?:\.\d+)?)/")


def std_fen(f: str) -> str:
    """Older Barbarossa data had a '/' after the placement: make it standard."""
    return f.replace("/ ", " ", 1)


def key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def npm(fen: str) -> int:
    return sum(NPM.get(c.lower(), 0) for c in fen.split()[0])


def usable(board: chess.Board, teacher: str) -> bool:
    if board.is_check():
        return False
    legal = list(board.legal_moves)
    if len(legal) < 2:
        return False
    try:
        mv = chess.Move.from_uci(teacher)
    except ValueError:
        return False
    return mv in legal


class Out:
    def __init__(self, out: str, name: str, tag: str):
        self.tag = tag
        self.fr = open(os.path.join(out, f"{name}-{tag}.csv"), "w", newline="\n")
        self.fm = open(os.path.join(out, f"{name}-{tag}.meta.csv"), "w", newline="\n")
        self.fm.write("id,teacher,game,ply,score,npm,src\n")
        self.seen: set[str] = set()
        self.n = 0
        self.drop = {"check/moves/teacher": 0, "score": 0, "dup": 0}

    def add(self, fen: str, teacher: str, game: str, ply: int, score: int, src: str) -> None:
        k = key(fen)
        if k in self.seen:
            self.drop["dup"] += 1
            return
        self.seen.add(k)
        self.n += 1
        rid = f"{self.tag}-{self.n}"
        self.fr.write(f"{rid},{fen}\n")
        self.fm.write(f"{rid},{teacher},{game},{ply},{score},{npm(fen)},{src}\n")

    def close(self) -> None:
        self.fr.close()
        self.fm.close()


def t1_roots(dirs: list[str], every: int, max_score: int, o: Out, match: str | None = None) -> int:
    cands = 0
    for d in dirs:
        run = os.path.basename(os.path.dirname(os.path.normpath(d)))
        for fn in sorted(glob.glob(os.path.join(d, "**", "barbarossa-*.data"), recursive=True)):
            base = os.path.basename(fn)[:-5]
            if match and not re.search(match, os.path.basename(fn)):
                continue
            g = 0
            with open(fn) as fh:
                for line in fh:
                    if line.startswith("N"):
                        g += 1
                        continue
                    if not line.startswith("S|"):
                        continue
                    f = line.rstrip("\n").split("|")
                    if len(f) < 8:
                        continue
                    cands += 1
                    if cands % every:
                        continue
                    ply, root, rs, best = int(f[1]), std_fen(f[3]), int(f[4]), f[7]
                    if abs(rs) > max_score:
                        o.drop["score"] += 1
                        continue
                    try:
                        board = chess.Board(root)
                    except ValueError:
                        o.drop["check/moves/teacher"] += 1
                        continue
                    if not usable(board, best):
                        o.drop["check/moves/teacher"] += 1
                        continue
                    o.add(root, best, f"{run}/{base}#{g}", ply, rs, run)
    return cands


def comment_score(c: str) -> int | None:
    """{+0.34/16 1.341s} -> 34 (mover's view, cp); None for mate scores, book moves, no score."""
    m = SCORE_RE.match(c or "")
    if not m or m.group(2):
        return None
    v = round(float(m.group(3)) * 100)
    return -v if m.group(1) == "-" else v


def t3_roots(paths: list[str], engine_name: str, every: int, max_score: int, o: Out) -> int:
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.pgn"))) if os.path.isdir(p) else [p]
    cands = 0
    for fn in files:
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(fn))))
        src = f"{run}/{os.path.splitext(os.path.basename(fn))[0]}"
        with open(fn) as fh:
            gi = 0
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                gi += 1
                white = game.headers.get("White", "")
                black = game.headers.get("Black", "")
                if (white == engine_name) == (black == engine_name):
                    continue            # not a game of the engine against an opponent
                opp_white = black == engine_name
                board = game.board()
                ply = 0
                for node in game.mainline():
                    mover_white = board.turn == chess.WHITE
                    if mover_white == opp_white:
                        cands += 1
                        if cands % every == 0:
                            sc = comment_score(node.comment)
                            if sc is None or abs(sc) > max_score:
                                o.drop["score"] += 1
                            elif not usable(board, node.move.uci()):
                                o.drop["check/moves/teacher"] += 1
                            else:
                                o.add(board.fen(), node.move.uci(), f"{src}#{gi}", ply, sc, src)
                    board.push(node.move)
                    ply += 1
    return cands


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[], help="directories with barbarossa-*.data (T1)")
    ap.add_argument("--data-match", default=None,
                    help="regex: only data files whose name matches (e.g. 'barbarossa-1[.]0[.]0-': not the 0.8.0 side)")
    ap.add_argument("--pgn", nargs="*", default=[], help="PGN files or directories of *.pgn (T3)")
    ap.add_argument("--engine-name", default="r100b", help="Barbarossa's name in the PGN headers")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--max-score", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for tag, srcs in (("t1", a.data), ("t3", a.pgn)):
        if not srcs:
            continue
        fn = os.path.join(a.out, f"{a.name}-{tag}.csv")
        if os.path.exists(fn):
            print(f"{fn} exists, not overwritten", file=sys.stderr)
            return 2
        o = Out(a.out, a.name, tag)
        if tag == "t1":
            c = t1_roots(srcs, a.every, a.max_score, o, a.data_match)
        else:
            c = t3_roots(srcs, a.engine_name, a.every, a.max_score, o)
        o.close()
        print(f"{tag}: {c} candidates, every {a.every}: {o.n} roots kept, dropped {o.drop}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
