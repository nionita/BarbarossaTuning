#!/usr/bin/env python3
"""Sample chilo-g4 rows into TuneSGD training files (*-filt.csv, fen,score,result 0/1/2 from the side to move).

Input:  chilo-*.csv, header eval_fen,score,result; result -1/0/1 from the side to move of the row (checked
        2026-12-10: in a game the result flips with the side to move and agrees in sign with the score,
        see --check-pov). The files are in game order and a game does not span files.
Output: <out>/<prefix>-NN-filt.csv, fen,score,result+1. The score column is chilo's (gen3 static eval); it is
        meant to be replaced by uci_label.py. Source file j goes to output shard j mod --shards, so the
        shards are game disjoint; with --holdout N every N-th source file is the validation part (--part).

Rows are taken every --every rows (from --offset, counted over all files in sorted order) or with probability
--rate (seeded). Then, in this order, a sampled row is dropped if
  - malformed (or the header),
  - its position (FEN without the move counters) was sampled before (duplicate),
  - its position is in the benchmark (--bench, default the r100fit prep files, train and validation),
  - the side to move has no legal move (stalemate; Barbarossa sends no bestmove there),
  - the side to move is in check (the benchmark has none: SelfPlay leaves are quiet),
  - (--no-capture) a capture is available (off by default: 62% of the benchmark rows have one),
  - its game phase is below --phase-min (default 0: K+P endings are kept, they are 0 rows in the benchmark).
The phase shares (and K+P = only kings and pawns) of the sampled rows and of the benchmark are printed.

Read the share copy, not the share: copy chilo-g4 to a local folder first and run with python -I (stdlib and
python-chess only, no numpy).

Example (20k smoke, about every 7000th row):
    python -I chilo_sample.py --src C:\\Learn\\Tune\\offpol-data\\raw\\chilo-g4 \\
        --out C:\\Learn\\Tune\\offpol-data\\chilo-s1 --prefix cs1 --every 7000 --shards 4
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time

import chess

PIECE_WEIGHT = {"q": 39, "r": 20, "b": 12, "n": 12}
BENCH_DEFAULT = [r"C:\Learn\Tune\r100fit\prep\all-train\*-filt.csv", r"C:\Learn\Tune\r100fit\prep\all-val\*-filt.csv"]
PHASE_BUCKETS = [(0, 0, "K+P (0)"), (1, 39, "1-39"), (40, 79, "40-79"), (80, 119, "80-119"),
                 (120, 159, "120-159"), (160, 199, "160-199"), (200, 999, "200+")]


def game_phase(placement: str) -> int:
    """Same formula as Eval.Core.gamePhase: both colours counted, kings and pawns ignored."""
    low = placement.lower()
    return sum(low.count(p) * w for p, w in PIECE_WEIGHT.items())


def pos_key(fen: str) -> str:
    """The position without the move counters (placement, side, castling, en passant); a trailing '/' of the
    placement (some benchmark FENs have one) is dropped."""
    f = fen.split()
    return " ".join([f[0].rstrip("/")] + f[1:4])


def map_result(res: str, stm: str, pov: str) -> int:
    """chilo result (-1/0/1) -> TuneSGD result 0/1/2 from the side to move. pov: 'mover' (the row's side to
    move) or 'white'."""
    r = int(res)
    if r not in (-1, 0, 1):
        raise ValueError(res)
    if pov == "white" and stm == "b":
        r = -r
    return r + 1


def quiet_flags(fen: str) -> tuple[bool, bool, bool]:
    """(no legal move, in check, a capture available)."""
    b = chess.Board(fen)
    if not any(True for _ in b.generate_legal_moves()):
        return True, b.is_check(), False
    if b.is_check():
        return False, True, False
    return False, False, any(True for _ in b.generate_legal_captures())


def bucket(ph: int) -> str:
    for lo, hi, name in PHASE_BUCKETS:
        if lo <= ph <= hi:
            return name
    return PHASE_BUCKETS[-1][2]


def load_bench(patterns: list[str]) -> tuple[set[str], dict[str, int]]:
    keys: set[str] = set()
    phases = {name: 0 for _, _, name in PHASE_BUCKETS}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, "r", encoding="ascii", errors="replace") as fh:
                for ln in fh:
                    fen = ln.rsplit(",", 2)[0]
                    if " " not in fen:
                        continue
                    keys.add(pos_key(fen))
                    phases[bucket(game_phase(fen.split(" ", 1)[0]))] += 1
    return keys, phases


def check_pov(path: str, limit: int = 200_000) -> None:
    """Print how often sign(score) agrees with the result for |score| >= 300 under both conventions."""
    agree = {"mover": 0, "white": 0}
    n = 0
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for i, ln in enumerate(fh):
            if i > limit:
                break
            p = ln.rstrip("\r\n").rsplit(",", 2)
            if len(p) != 3 or p[2] not in ("-1", "1"):
                continue
            try:
                sc = int(p[1])
            except ValueError:
                continue
            if abs(sc) < 300:
                continue
            stm = p[0].split()[1]
            n += 1
            for pov in agree:
                if (map_result(p[2], stm, pov) - 1) * sc > 0:
                    agree[pov] += 1
    print(f"{os.path.basename(path)}: {n} decisive rows with |score| >= 300: score sign agrees with the result "
          f"read as mover POV {agree['mover'] / max(n, 1):.1%}, as white POV {agree['white'] / max(n, 1):.1%}")


def shares(counts: dict[str, int]) -> str:
    tot = sum(counts.values()) or 1
    return "  ".join(f"{k} {v / tot:5.1%}" for k, v in counts.items())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="local copy of chilo-g4")
    ap.add_argument("--glob", default="chilo-*.csv")
    ap.add_argument("--out", help="output directory (not next to the source)")
    ap.add_argument("--prefix", default="cs")
    ap.add_argument("--every", type=int, default=0, help="take every K-th row")
    ap.add_argument("--offset", type=int, default=0, help="with --every: first row taken (0-based)")
    ap.add_argument("--rate", type=float, default=0.0, help="instead of --every: probability per row")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-records", type=int, default=0, help="stop after writing N rows (0 = no limit)")
    ap.add_argument("--shards", type=int, default=8, help="output files (source file j -> shard j mod N)")
    ap.add_argument("--holdout", type=int, default=0, help="every N-th source file is the validation part")
    ap.add_argument("--part", choices=("train", "val"), default="train")
    ap.add_argument("--bench", action="append", help="benchmark *-filt.csv globs (default: r100fit prep)")
    ap.add_argument("--no-capture", action="store_true", help="drop positions with a capture available")
    ap.add_argument("--keep-check", action="store_true", help="keep positions in check")
    ap.add_argument("--phase-min", type=int, default=0)
    ap.add_argument("--pov", choices=("mover", "white"), default="mover", help="chilo result convention")
    ap.add_argument("--check-pov", action="store_true", help="only check the result convention and exit")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, args.glob)))
    if not files:
        print(f"no {args.glob} in {args.src}", file=sys.stderr)
        return 2
    if args.check_pov:
        for f in files[:: max(1, len(files) // 6)]:
            check_pov(f)
        return 0
    if (args.every > 0) == (args.rate > 0):
        print("give one of --every and --rate", file=sys.stderr)
        return 2
    if not args.out:
        print("--out is needed", file=sys.stderr)
        return 2
    if os.path.abspath(args.out).lower().startswith(os.path.abspath(args.src).lower()):
        print("--out must not be inside --src", file=sys.stderr)
        return 2
    if args.holdout > 0:
        val = args.part == "val"
        files = [f for i, f in enumerate(files) if (i % args.holdout == 0) == val]

    t0 = time.time()
    bench, bench_ph = load_bench(args.bench or BENCH_DEFAULT)
    print(f"benchmark: {len(bench):,} positions ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    outs = [open(os.path.join(args.out, f"{args.prefix}-{i + 1:02d}-filt.csv"), "w", encoding="ascii",
                 newline="\n") for i in range(args.shards)]
    nout = [0] * args.shards
    rng = random.Random(args.seed)
    seen: set[str] = set()
    c = dict(rows=0, sampled=0, bad=0, dup=0, bench=0, terminal=0, check=0, capture=0, phase=0, written=0)
    samp_ph = {name: 0 for _, _, name in PHASE_BUCKETS}
    row = -1
    stop = False
    for j, path in enumerate(files):
        with open(path, "r", encoding="ascii", errors="replace", newline="") as fh:
            for raw in fh:
                row += 1
                if args.every:
                    if row < args.offset or (row - args.offset) % args.every:
                        continue
                elif rng.random() >= args.rate:
                    continue
                c["sampled"] += 1
                p = raw.rstrip("\r\n").rsplit(",", 2)
                if len(p) != 3 or p[2] not in ("-1", "0", "1"):
                    c["bad"] += 1
                    continue
                fen, score, res = p
                f = fen.split()
                if len(f) < 4 or f[1] not in ("w", "b"):
                    c["bad"] += 1
                    continue
                try:
                    int(score)
                    ph = game_phase(f[0])
                except ValueError:
                    c["bad"] += 1
                    continue
                samp_ph[bucket(ph)] += 1
                key = pos_key(fen)
                if key in seen:
                    c["dup"] += 1
                    continue
                seen.add(key)
                if key in bench:
                    c["bench"] += 1
                    continue
                try:
                    term, chk, cap = quiet_flags(fen)
                except ValueError:
                    c["bad"] += 1
                    continue
                if term:
                    c["terminal"] += 1
                    continue
                if chk and not args.keep_check:
                    c["check"] += 1
                    continue
                if cap and args.no_capture:
                    c["capture"] += 1
                    continue
                if ph < args.phase_min:
                    c["phase"] += 1
                    continue
                s = j % args.shards
                outs[s].write(f"{fen},{score},{map_result(res, f[1], args.pov)}\n")
                nout[s] += 1
                c["written"] += 1
                if args.max_records and c["written"] >= args.max_records:
                    stop = True
                    break
        c["rows"] = row + 1
        print(f"[{j + 1}/{len(files)}] {os.path.basename(path)}: rows {c['rows']:,} written {c['written']:,} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if stop:
            break
    for h in outs:
        h.close()
    print()
    for k in ("rows", "sampled", "bad", "dup", "bench", "terminal", "check", "capture", "phase", "written"):
        print(f"{k:8s} {c[k]:12,}")
    print(f"shards: {' '.join(str(n) for n in nout)}")
    print(f"phase, sampled chilo rows (before the filters): {shares(samp_ph)}")
    print(f"phase, benchmark rows                         : {shares(bench_ph)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
