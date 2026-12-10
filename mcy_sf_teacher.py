"""Stockfish as the teacher of the move-choice yardstick and fit (mcy): its best move for every root.

run: Stockfish searches every root of a roots file (id,fen of mcy_roots.py, no header) with a node limit, one
thread and a fresh hash per root (ucinewgame), in parallel processes; writes id,move,score,depth (score from the side
to move, cp, mate = +-3000; depth of the last complete iteration). Appends to the output and skips the ids already
there, so a stopped run continues where it was.

teach: a copy of a work folder's index (mcy_leaves.py prep) with Stockfish's move as the teacher, kind "sf":
  --mode replace  the roots get Stockfish's move instead of their teacher (for the fit: mcy_fit.py --mcy-index);
  --mode add      the roots are added a second time with Stockfish's move (for the yardstick next to t1 and t3:
                  mcy_eval.py --index, mcy_fit.py validation).
Roots without a Stockfish move, or whose Stockfish move is not among their moves, are left out (counted).

Examples:
    python mcy_sf_teacher.py run --roots C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.csv
        --out C:\\Learn\\Tune\\mcy-data\\sf\\bench-n100k.csv --nodes 100000 --workers 6
    python mcy_sf_teacher.py teach --work C:\\Learn\\Tune\\mcy-data\\train --teacher ...\\bench-n100k.csv
        --mode replace --out-index index-sf.npz
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import subprocess
import sys
import time

SF_DEFAULT = r"C:\Users\Nicu\Documents\Engines\stockfish-18\stockfish-windows-x86-64-avx2.exe"
MATE_CP = 3000

_sf = None
_nodes = 0


def _send(text: str) -> None:
    _sf.stdin.write(text + "\n")
    _sf.stdin.flush()


def _init(sf_path: str, nodes: int, hash_mb: int) -> None:
    global _sf, _nodes
    _nodes = nodes
    _sf = subprocess.Popen([sf_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, bufsize=1)
    _send(f"uci\nsetoption name Threads value 1\nsetoption name Hash value {hash_mb}\nisready")
    for line in _sf.stdout:
        if line.startswith("readyok"):
            return
    raise RuntimeError("Stockfish ended")


def best_move(fen: str) -> tuple[str, int, int]:
    _send(f"ucinewgame\nposition fen {fen}\ngo nodes {_nodes}")
    score, depth = 0, 0
    for line in _sf.stdout:
        if line.startswith("bestmove"):
            return line.split()[1], score, depth
        if line.startswith("info depth") and " score " in line and "bound" not in line:
            t = line.split()
            d = int(t[2])
            i = t.index("score")
            v = int(t[i + 2])
            if t[i + 1] == "mate":
                v = MATE_CP if v > 0 else -MATE_CP
            score, depth = v, d
    raise RuntimeError("Stockfish ended")


def _job(rows: list[tuple[str, str]]) -> list[tuple[str, str, int, int]]:
    return [(rid, *best_move(fen)) for rid, fen in rows]


def run(a: argparse.Namespace) -> int:
    with open(a.roots, newline="") as f:
        rows = [(r[0], r[1]) for r in csv.reader(f) if len(r) >= 2]     # no header (SelfPlay's input)
    if a.every > 1:
        rows = rows[::a.every]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            done = {r["id"] for r in csv.DictReader(f)}
    todo = [r for r in rows if r[0] not in done]
    print(f"{len(rows):,} roots, {len(done):,} done before, {len(todo):,} to search at {a.nodes:,} nodes"
          f" with {a.workers} workers", flush=True)
    if not todo:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    chunks = [todo[i:i + a.chunk] for i in range(0, len(todo), a.chunk)]
    t0 = time.time()
    n = 0
    with open(a.out, "a", newline="\n") as fo, mp.Pool(a.workers, _init, (a.sf, a.nodes, a.hash)) as pool:
        if new:
            fo.write("id,move,score,depth\n")
        for res in pool.imap(_job, chunks):
            for rid, mv, sc, d in res:
                fo.write(f"{rid},{mv},{sc},{d}\n")
            fo.flush()
            n += len(res)
            if n % (20 * a.chunk) < a.chunk or n == len(todo):
                el = time.time() - t0
                print(f"{n:,} / {len(todo):,}, {n / el:.1f} roots/s, ETA {(len(todo) - n) / (n / el) / 60:.0f} min",
                      flush=True)
    return 0


def teach(a: argparse.Namespace) -> int:
    import env_dlls  # noqa: F401  (before numpy)
    import numpy as np

    ix = dict(np.load(os.path.join(a.work, "index.npz")))
    with open(a.teacher, newline="") as f:
        sfm = {r["id"]: r["move"] for r in csv.DictReader(f)}
    nr = len(ix["r_id"])
    starts = np.flatnonzero(np.r_[True, ix["m_root"][1:] != ix["m_root"][:-1]])
    ends = np.r_[starts[1:], len(ix["m_root"])]
    teach_new = np.zeros(len(ix["m_root"]), bool)
    r_keep = np.zeros(nr, bool)
    miss = {"no Stockfish move": 0, "move not among the moves": 0}
    for r in range(nr):
        mv = sfm.get(str(ix["r_id"][r]))
        if mv is None:
            miss["no Stockfish move"] += 1
            continue
        hit = np.flatnonzero(ix["m_move"][starts[r]:ends[r]] == mv)
        if len(hit) != 1:
            miss["move not among the moves"] += 1
            continue
        teach_new[starts[r] + hit[0]] = True
        r_keep[r] = True
    m_keep = r_keep[ix["m_root"]]
    renum = np.cumsum(r_keep) - 1
    sub = {k: v[r_keep] for k, v in ix.items() if k.startswith("r_")}
    sub.update({k: v[m_keep] for k, v in ix.items() if k.startswith("m_")})
    sub["m_root"] = renum[ix["m_root"][m_keep]]
    sub["m_teach"] = teach_new[m_keep]
    sub["r_kind"] = np.full(int(r_keep.sum()), "sf")
    sub["r_id"] = np.array(["sf-" + str(x) for x in sub["r_id"]])
    same = ix["m_teach"][m_keep] & teach_new[m_keep]
    print(f"{int(r_keep.sum()):,} of {nr:,} roots with Stockfish's move ({miss}); Stockfish's move = the old teacher's"
          f" in {100 * same.sum() / max(1, r_keep.sum()):.1f}%")
    for k in sorted(set(ix["r_kind"])):
        m = r_keep & (ix["r_kind"] == k)
        s_k = (ix["m_teach"] & teach_new)[np.isin(ix["m_root"], np.flatnonzero(m))].sum()
        print(f"  {k}: {int(m.sum()):,} roots, same move {100 * s_k / max(1, m.sum()):.1f}%")
    if a.mode == "replace":
        out = sub
    else:
        out = {}
        for k in ix:
            if k.startswith("r_"):
                out[k] = np.concatenate([ix[k], sub[k]])
            elif k == "m_root":
                out[k] = np.concatenate([ix[k], sub[k] + nr])
            elif k.startswith("m_"):
                out[k] = np.concatenate([ix[k], sub[k]])
    out["rows_per"] = ix["rows_per"]
    np.savez(os.path.join(a.work, a.out_index), **out)
    print(f"written {os.path.join(a.work, a.out_index)}: {len(out['r_id']):,} roots, {len(out['m_root']):,} moves")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--roots", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nodes", type=int, default=100000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--hash", type=int, default=16, help="hash MB per worker")
    p.add_argument("--every", type=int, default=1, help="every Nth root only")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--sf", default=SF_DEFAULT)
    p = sp.add_parser("teach")
    p.add_argument("--work", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--mode", choices=["replace", "add"], required=True)
    p.add_argument("--out-index", required=True)
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else teach(a)


if __name__ == "__main__":
    sys.exit(main())
