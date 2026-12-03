"""More diverse openings for self-play data: from every opening of the given FEN files, play --children times 2 or 3
random legal plies, drop duplicates (board, side, castling, en passant) and positions with the game over, and keep
those a short engine search scores within --max-cp (a slight imbalance is fine) and not as a mate. The kept
positions are written shuffled, with the counters "0 1" (as open-moves-uniq-fm1.fen; the side to move comes from
the FEN, never from the ply count).

The engine runs as UCI (Barbarossa: give "-l 5" in --engine-args, no log file)
with a depth limit per position (Barbarossa ignores "go nodes");
--workers engines in parallel. A report of the scores goes to <out>.txt.

Example:
    python expand_openings.py --fens open-moves-uniq-fm1.fen open-chilo-eq.fen --out open-x.fen \\
        --engine C:\\Learn\\Tune\\hvar\\fast\\Barbarossa-r100b-fast.exe --engine-args "-l 5" --depth 8
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import random
import sys
import time

import chess
import chess.engine


def key(board: chess.Board) -> str:
    return " ".join(board.fen().split(" ")[:4])


def children(fens, per, seed):
    rng = random.Random(seed)
    seen = set()
    out = []
    for fen in fens:
        base = chess.Board(fen)
        for _ in range(per):
            b = base.copy(stack=False)
            ok = True
            for _ in range(rng.choice((2, 3))):
                moves = list(b.legal_moves)
                if not moves:
                    ok = False
                    break
                b.push(rng.choice(moves))
            if not ok or b.is_game_over(claim_draw=False):
                continue
            k = key(b)
            if k in seen:
                continue
            seen.add(k)
            out.append(k + " 0 1")
    return out


def score_all(fens, exe, args, depth, workers):
    def work(chunk):
        eng = chess.engine.SimpleEngine.popen_uci([exe] + args, timeout=60)
        res = []
        try:
            for fen in chunk:
                info = eng.analyse(chess.Board(fen), chess.engine.Limit(depth=depth))
                sc = info["score"].relative
                res.append((fen, None if sc.is_mate() else sc.score()))
        finally:
            eng.quit()
        return res
    chunks = [fens[i::workers] for i in range(workers)]
    out = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(work, chunks):
            out.extend(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--children", type=int, default=3, help="random continuations per opening")
    ap.add_argument("--max-cp", type=int, default=100, help="keep |score| <= this (cp, side to move)")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--engine-args", default="", help="extra command line arguments of the engine")
    ap.add_argument("--depth", type=int, default=8, help="search depth per position (Barbarossa ignores go nodes)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only so many openings (a test)")
    a = ap.parse_args()
    t0 = time.time()
    fens = []
    for f in a.fens:
        with open(f, encoding="utf-8") as fh:
            fens += [s.strip() for s in fh if s.strip()]
    if a.limit:
        fens = fens[:a.limit]
    cand = children(fens, a.children, a.seed)
    print(f"openings {len(fens):,}, candidates {len(cand):,} ({time.time() - t0:.0f}s)", flush=True)
    scored = score_all(cand, a.engine, a.engine_args.split(), a.depth, a.workers)
    keep = [f for f, s in scored if s is not None and abs(s) <= a.max_cp]
    random.Random(a.seed).shuffle(keep)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(f + "\n" for f in keep))
    sc = [abs(s) for _, s in scored if s is not None]
    mates = sum(1 for _, s in scored if s is None)
    bounds = [25, 50, 100, 200, 400]
    hist = [sum(1 for s in sc if s <= b) for b in bounds]
    rep = (f"openings {len(fens):,} x {a.children} -> candidates {len(cand):,} (unique), scored at depth {a.depth}; "
           f"mates {mates:,}; |score| <= " + ", ".join(f"{b}: {h:,}" for b, h in zip(bounds, hist))
           + f"; kept (<= {a.max_cp}) {len(keep):,} -> {a.out} ({time.time() - t0:.0f}s)")
    print(rep)
    with open(a.out + ".txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(rep + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
