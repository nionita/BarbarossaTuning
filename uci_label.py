#!/usr/bin/env python3
"""Label positions with the search of any UCI engine (scores of several depths from one search).

Input lines:  fen,score,result          (result 0/1/2 from the side to move; the score is replaced)
Output:       one directory per depth, <out-root>/<prefix>-d<D>/, same file names, lines fen,label,result
              (label from the side to move, cp as printed by the engine; mate = +-3000, cp clamped to
              +-3000 too)

One search to the largest depth gives the scores of all smaller depths as well (iterative deepening):
the score of a depth is the one of the last exact info line of that depth (lowerbound / upperbound lines and
lines with multipv > 1 are ignored). The info line fields may come in any order: Stockfish writes
`info depth 10 seldepth .. score cp 31 ..`, Barbarossa `info score cp 180 depth 16 seldepth .. nodes ..`.
Every position starts from a clean state (Hash set to twice the size and back, which allocates a new zeroed table
in Barbarossa (it keeps the table over ucinewgame); ucinewgame; small hash), so the labels do not depend on the order
of the positions or on the number of workers. Barbarossa's own search is not fully reproducible in UCI mode (node
counts of the same search vary by about 1-10% between runs), so a few labels may differ between runs.
Labels are by depth (Barbarossa ignores `go nodes`). Positions without legal moves are labelled here (stalemate 0,
mate -3000), not by the engine: Barbarossa sends no bestmove there ("info string empty pv").

With --stats FILE one line per position and depth is written: file,line,depth,score,nodes,time_ms (nodes and time
of the last exact info line of the depth, i.e. the search up to the end of that depth), and the summary per depth
is printed at the end (calibration of the depth).

Barbarossa (`-l 5`: no log file):
    python uci_label.py --engine C:\\Learn\\Tune\\hvar\\fast\\Barbarossa-r100c-fast.exe --engine-args "-l 5" \\
        --src C:\\Learn\\Tune\\offpol-data\\chilo-s1 --out-root C:\\Learn\\Tune\\offpol-data --prefix s1-r100c \\
        --depths 8 --workers 4
Stockfish (as rescore_sf.py): --engine <stockfish.exe> --setoption Threads=1
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import subprocess
import sys
import time

import chess

MATE_CP = 3000
BOUNDS = ("lowerbound", "upperbound")


def parse_info(line: str):
    """An exact score line -> (depth, score cp, nodes, time ms) with mate = +-MATE_CP and cp clamped to
    +-MATE_CP; None for other lines (no score, no depth, a bound, multipv > 1). nodes / time are -1 if absent."""
    tok = line.split()
    if not tok or tok[0] != "info":
        return None
    depth = nodes = tms = -1
    score = None
    i = 1
    n = len(tok)
    while i < n:
        t = tok[i]
        if t == "pv":                 # the rest are moves
            break
        if t == "string":
            return None
        if t == "score":
            if i + 2 >= n:
                return None
            kind = tok[i + 1]
            try:
                v = int(tok[i + 2])
            except ValueError:
                return None
            if kind == "mate":
                score = MATE_CP if v > 0 else -MATE_CP
            elif kind == "cp":
                score = max(-MATE_CP, min(MATE_CP, v))
            else:
                return None
            i += 3
            if i < n and tok[i] in BOUNDS:
                return None
            continue
        if t in BOUNDS:
            return None
        if t in ("depth", "nodes", "time", "multipv") and i + 1 < n:
            try:
                v = int(tok[i + 1])
            except ValueError:
                return None
            if t == "depth":
                depth = v
            elif t == "nodes":
                nodes = v
            elif t == "time":
                tms = v
            elif v != 1:
                return None           # multipv > 1
            i += 2
            continue
        i += 1
    if score is None or depth < 0:
        return None
    return depth, score, nodes, tms


def pick_depths(got: dict, depths: list[int]) -> list:
    """Per wanted depth the entry of that depth; a missing depth takes the deepest smaller one, otherwise
    the previous wanted depth's entry (0 score at first: terminal position, no info line)."""
    out = []
    last = (0, 0, 0)
    for d in depths:
        if d in got:
            last = got[d]
        else:
            smaller = [x for x in got if x <= d]
            if smaller:
                last = got[max(smaller)]
        out.append(last)
    return out


class Engine:
    def __init__(self, exe: str, args: list[str], options: list[tuple[str, str]], hash_mb: int,
                 fresh_hash: bool = True):
        self.hash_mb = hash_mb
        self.fresh_hash = fresh_hash
        self.p = subprocess.Popen([exe] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                  cwd=os.path.dirname(os.path.abspath(exe)))
        self.send("uci")
        self.wait("uciok")
        for name, value in [("Hash", str(hash_mb))] + options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.wait("readyok")

    def send(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def wait(self, token: str) -> None:
        for line in self.p.stdout:
            if line.startswith(token):
                return
        raise RuntimeError("engine ended")

    def search(self, fen: str, depth: int) -> dict:
        """depth -> (score, nodes, time ms) of the last exact info line of every depth."""
        if self.fresh_hash:
            # Barbarossa keeps the hash table over ucinewgame; a resize allocates a new zeroed table
            # (a size with a different number of entries), the second one gives back the wanted size
            self.send(f"setoption name Hash value {2 * self.hash_mb}\nsetoption name Hash value {self.hash_mb}")
        self.send("ucinewgame\nisready")
        self.wait("readyok")
        self.send(f"position fen {fen}\ngo depth {depth}")
        got: dict[int, tuple[int, int, int]] = {}
        for line in self.p.stdout:
            if line.startswith("bestmove"):
                return got
            if line.startswith("info string empty pv"):
                # Barbarossa in a position without legal moves: no bestmove follows (terminal() catches
                # these before; this is the safety net)
                return got
            r = parse_info(line)
            if r is not None:
                got[r[0]] = r[1:]
        raise RuntimeError("engine ended")


_eng: Engine | None = None
_depths: list[int] = []


def _init(exe, eargs, options, hash_mb, fresh_hash, depths) -> None:
    global _eng, _depths
    _depths = depths
    _eng = Engine(exe, eargs, options, hash_mb, fresh_hash)


def terminal(fen: str) -> int | None:
    """Label of a position without legal moves (stalemate 0, mate -MATE_CP), None otherwise."""
    b = chess.Board(fen)
    if any(True for _ in b.generate_legal_moves()):
        return None
    return -MATE_CP if b.is_check() else 0


def label(fen: str) -> list:
    t = terminal(fen)
    if t is not None:
        return [(t, 0, 0)] * len(_depths)
    return pick_depths(_eng.search(fen, _depths[-1]), _depths)


def _job(lines: list[str]) -> list:
    return [label(ln.split(",")[0]) for ln in lines]


def add_args(ap: argparse.ArgumentParser, engine_default: str | None) -> None:
    ap.add_argument("--src", required=True, help="input directory with *-filt.csv files")
    ap.add_argument("--glob", default="*-filt.csv")
    ap.add_argument("--out-root", required=True, help="the directories <prefix>-d<D> are created here")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--depths", default="8")
    ap.add_argument("--files", type=int, default=0, help="only the first N files (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines of every file (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hash", type=int, default=4, help="hash MB per worker")
    ap.add_argument("--keep-hash", action="store_true",
                    help="no new hash table per position (default: two Hash resizes before every position, "
                         "Barbarossa does not clear it at ucinewgame)")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--stats", help="write per position and depth: file,line,depth,score,nodes,time_ms")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip input files whose outputs exist for all depths with as many lines (resume)")
    if engine_default is None:
        ap.add_argument("--engine", required=True, help="UCI engine executable")
    else:
        ap.add_argument("--engine", default=engine_default, help="UCI engine executable")
    ap.add_argument("--engine-args", default="", help="engine command line arguments (split on blanks)")
    ap.add_argument("--setoption", action="append", default=[], metavar="NAME=VALUE",
                    help="UCI option to set (repeatable), e.g. Threads=1")


def _count_lines(path: str) -> int:
    with open(path, "rb") as fh:
        return sum(1 for ln in fh if ln.strip())


def run(args: argparse.Namespace) -> int:
    depths = sorted({int(x) for x in args.depths.split(",") if x})
    files = sorted(glob.glob(os.path.join(args.src, args.glob)))
    if args.files:
        files = files[: args.files]
    if not files:
        print("no input files", file=sys.stderr)
        return 2
    options = []
    for o in args.setoption:
        name, _, value = o.partition("=")
        options.append((name, value))
    outs = {d: os.path.join(args.out_root, f"{args.prefix}-d{d}") for d in depths}
    for p in outs.values():
        os.makedirs(p, exist_ok=True)
    stats = open(args.stats, "a" if args.skip_done else "w", encoding="ascii", newline="\n") \
        if args.stats else None
    if stats is not None and stats.tell() == 0:
        stats.write("file,line,depth,score,nodes,time_ms\n")
    sums = {d: [0, 0, 0] for d in depths}      # positions, nodes, time

    t0 = time.time()
    total = 0
    initargs = (args.engine, args.engine_args.split(), options, args.hash, not args.keep_hash, depths)
    with mp.Pool(args.workers, initializer=_init, initargs=initargs) as pool:
        for path in files:
            with open(path, "r", encoding="ascii", errors="replace", newline="") as fh:
                lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
            if args.limit:
                lines = lines[: args.limit]
            name = os.path.basename(path)
            if args.skip_done and all(os.path.exists(os.path.join(outs[d], name))
                                      and _count_lines(os.path.join(outs[d], name)) == len(lines) for d in depths):
                print(f"{name}: done, skipped", flush=True)
                continue
            chunks = [lines[i: i + args.chunk] for i in range(0, len(lines), args.chunk)]
            handles = {d: open(os.path.join(outs[d], name), "w", encoding="ascii", newline="\n") for d in depths}
            try:
                done = 0
                for chunk, res in zip(chunks, pool.imap(_job, chunks)):
                    for k, (ln, per) in enumerate(zip(chunk, res)):
                        fen, _old, result = ln.rsplit(",", 2)
                        for d, (v, nodes, tms) in zip(depths, per):
                            handles[d].write(f"{fen},{v},{result}\n")
                            s = sums[d]
                            s[0] += 1
                            s[1] += max(nodes, 0)
                            s[2] += max(tms, 0)
                            if stats is not None:
                                stats.write(f"{name},{done + k + 1},{d},{v},{nodes},{tms}\n")
                    done += len(chunk)
                    total += len(chunk)
                    if done % (args.chunk * 25) == 0:
                        el = time.time() - t0
                        print(f"{name}: {done}/{len(lines)}  {total / el:.1f} pos/s", flush=True)
            finally:
                for h in handles.values():
                    h.close()
    if stats is not None:
        stats.close()
    el = time.time() - t0
    print(f"done: {total} positions, depths {depths}, {el:.0f} s, {total / max(el, 1e-9):.1f} pos/s, "
          f"workers {args.workers}")
    for d in depths:
        n, nodes, tms = sums[d]
        if n:
            print(f"depth {d:2d}: {nodes / n:10.0f} nodes/pos  {tms / n:8.1f} ms/pos (engine time, search to d)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, None)
    return run(ap.parse_args())


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
