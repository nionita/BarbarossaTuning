"""Leaves of the move-choice yardstick (mcy): prepare them for TuneSGD -X, export them per candidate, keep the evals.

prep     SelfPlay --move-leaves output (id,move,leaf_fen,leaf_static,value,flag,nodes) and the root meta of
         mcy_roots.py -> <work>/leaves/c<i>/chunk-<i>-filt.csv (fen,score,result: the leaves with flag 0, score = leaf
         static, result 1 as a placeholder) and <work>/index.npz: per move the root number, the leaf row (-1 for a
         flagged move), the sign (+1 when the leaf's side to move is the root mover), the fixed value of a flagged
         move (mate for the mover 20000, stalemate 0, no leaf: the search value of the move), teacher yes / no,
         capture or promotion; per root id, teacher kind, game, score, npm, and the half (by game) for selection /
         test. Roots where a move gives mate are dropped (every eval plays it), as are roots whose teacher move is
         not among the moves (should not happen).
export   for every candidate of the --cands file (name,exe,config; config may be empty = compiled), TuneSGD -X of
         all chunks (one process per chunk, --workers at a time) into a temporary folder; keeps only the eval the
         engine uses at the leaf (spscore where a special eval applies, else eval) as <work>/evals/<name>.npy
         (float32, one value per leaf row) and deletes the export.

Example:
    python mcy_leaves.py prep --leaves C:\\Learn\\Tune\\mcy-data\\leaves-raw\\bsw-t1-leaves.csv ...
        --meta C:\\Learn\\Tune\\mcy-data\\roots\\bsw-t1.meta.csv ... --work C:\\Learn\\Tune\\mcy-data\\work --chunks 8
    python mcy_leaves.py export --work C:\\Learn\\Tune\\mcy-data\\work --cands cands.csv --workers 4
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import time
import zlib

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
import pandas as pd

MATE = 20000


def prep(a: argparse.Namespace) -> int:
    meta = {}
    for fn in a.meta:
        with open(fn) as fh:
            for r in csv.DictReader(fh):
                meta[r["id"]] = r
    ldir = os.path.join(a.work, "leaves")
    os.makedirs(ldir, exist_ok=True)
    if glob.glob(os.path.join(ldir, "*", "*-filt.csv")):
        print(f"{ldir} has chunks already, not overwritten", file=sys.stderr)
        return 2
    for i in range(a.chunks):
        os.makedirs(os.path.join(ldir, f"c{i + 1}"), exist_ok=True)
    # group the move lines by root, in file order
    roots: dict[str, list[list[str]]] = {}
    for fn in a.leaves:
        with open(fn) as fh:
            for line in fh:
                f = line.rstrip("\n").split(",")
                if len(f) != 7:
                    continue
                roots.setdefault(f[0], []).append(f)
    outs = [open(os.path.join(ldir, f"c{i + 1}", f"chunk-{i + 1}-filt.csv"), "w", newline="\n")
            for i in range(a.chunks)]
    rows_per = [0] * a.chunks
    r_id, r_kind, r_game, r_score, r_npm, r_half = [], [], [], [], [], []
    m_root, m_chunk, m_row, m_sign, m_fixed, m_teach, m_capt, m_move = [], [], [], [], [], [], [], []
    drop = {"no meta": 0, "mate move": 0, "teacher missing": 0}
    nroot = 0
    for rid, mv in roots.items():
        md = meta.get(rid)
        if md is None:
            drop["no meta"] += 1
            continue
        if any(f[5] == "1" for f in mv):
            drop["mate move"] += 1
            continue
        if not any(f[1] == md["teacher"] for f in mv):
            drop["teacher missing"] += 1
            continue
        game = md["game"]
        half = zlib.crc32(game.encode()) & 1
        chunk = zlib.crc32(game.encode()) % a.chunks       # a game's roots stay in one chunk
        for f in mv:
            _, move, lfen, _lst, val, flag, _n = f
            m_root.append(nroot)
            m_move.append(move)
            m_teach.append(move == md["teacher"])
            m_capt.append(False)                          # filled below from the root FEN
            if flag == "0":
                m_chunk.append(chunk)
                m_row.append(rows_per[chunk])
                rows_per[chunk] += 1
                outs[chunk].write(f"{lfen},{_lst},1\n")
                m_sign.append(0)                          # filled below (needs the root side)
                m_fixed.append(0.0)
            else:
                m_chunk.append(-1)
                m_row.append(-1)
                m_sign.append(0)
                m_fixed.append(0.0 if flag == "2" else float(val))
        r_id.append(rid)
        r_kind.append(rid.split("-")[0])
        r_game.append(game)
        r_score.append(int(md["score"]))
        r_npm.append(int(md["npm"]))
        r_half.append(half)
        nroot += 1
    for o in outs:
        o.close()
    # root side to move and captures: from the root FENs of the roots files next to the meta files
    rfen = {}
    for fn in a.meta:
        rf = fn.replace(".meta.csv", ".csv")
        with open(rf) as fh:
            for line in fh:
                i, fen = line.rstrip("\n").split(",", 1)
                rfen[i] = fen
    leaf_stm = {}
    for fn in a.leaves:
        with open(fn) as fh:
            for line in fh:
                f = line.rstrip("\n").split(",")
                if len(f) == 7 and f[5] == "0":
                    leaf_stm[(f[0], f[1])] = f[2].split()[1]
    root_of = np.array(m_root)
    for j in range(len(m_root)):
        rid = r_id[root_of[j]]
        fen = rfen[rid]
        stm = fen.split()[1]
        if m_chunk[j] >= 0:
            m_sign[j] = 1 if leaf_stm[(rid, m_move[j])] == stm else -1
        to = m_move[j][2:4]
        placement = fen.split()[0]
        m_capt[j] = len(m_move[j]) == 5 or occupied(placement, to) or is_ep(fen, m_move[j], placement)
    np.savez(os.path.join(a.work, "index.npz"),
             r_id=np.array(r_id), r_kind=np.array(r_kind), r_game=np.array(r_game), r_score=np.array(r_score),
             r_npm=np.array(r_npm), r_half=np.array(r_half),
             m_root=root_of, m_chunk=np.array(m_chunk), m_row=np.array(m_row), m_sign=np.array(m_sign),
             m_fixed=np.array(m_fixed), m_teach=np.array(m_teach), m_capt=np.array(m_capt), m_move=np.array(m_move),
             rows_per=np.array(rows_per))
    print(f"roots {nroot} (dropped {drop}), moves {len(m_root)}, leaves {sum(rows_per)} in {a.chunks} chunks,"
          f" flagged moves {sum(1 for c in m_chunk if c < 0)}")
    return 0


def square_index(sq: str) -> int:
    return (int(sq[1]) - 1) * 8 + ord(sq[0]) - 97


def occupied(placement: str, sq: str) -> bool:
    target = square_index(sq)
    idx = 56
    for ch in placement:
        if ch == "/":
            idx -= 16
        elif ch.isdigit():
            idx += int(ch)
        else:
            if idx == target:
                return True
            idx += 1
    return False


def is_ep(fen: str, move: str, placement: str) -> bool:
    ep = fen.split()[3]
    if ep == "-" or move[2:4] != ep:
        return False
    # a pawn of the mover on the from square
    frm = square_index(move[0:2])
    idx = 56
    for ch in placement:
        if ch == "/":
            idx -= 16
        elif ch.isdigit():
            idx += int(ch)
        else:
            if idx == frm:
                return ch in "Pp"
            idx += 1
    return False


def export_set(set_dir: str, out_dir: str, cands: list[list[str]], workers: int, force: bool) -> int:
    """TuneSGD -X of the *-filt.csv files in the subfolders c1, c2, ... of set_dir (one process per subfolder) for
    every candidate (name, exe, config); keeps the eval the engine uses at the position (spscore where a special
    eval applies, else eval) as out_dir/<name>.npy, rows in the order subfolder c1, c2, ..., files sorted by name."""
    subs = sorted((d for d in os.listdir(set_dir) if re.fullmatch(r"c\d+", d)), key=lambda d: int(d[1:]))
    files = {d: sorted(f for f in os.listdir(os.path.join(set_dir, d)) if f.endswith("-filt.csv")) for d in subs}
    rows = {}
    for d in subs:
        for f in files[d]:
            with open(os.path.join(set_dir, d, f)) as fh:
                rows[(d, f)] = sum(1 for _ in fh)
    os.makedirs(out_dir, exist_ok=True)
    for name, exe, cfg in cands:
        target = os.path.join(out_dir, f"{name}.npy")
        if os.path.exists(target) and not force:
            print(f"{name}: exists")
            continue
        t0 = time.time()
        tmp = os.path.join(out_dir, f"exp-{name}")
        shutil.rmtree(tmp, ignore_errors=True)
        running: list[subprocess.Popen] = []
        started = []
        for d in subs:
            cmd = [exe, "-X", "-i", os.path.join(set_dir, d), "-o", os.path.join(tmp, d)] + (["-c", cfg] if cfg else [])
            while len([p for p in running if p.poll() is None]) >= workers:
                time.sleep(0.2)
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            running.append(p)
            started.append(p)
        for p in started:
            _, err = p.communicate()
            if p.returncode:
                print(f"{name}: TuneSGD failed: {err.decode(errors='replace')[-800:]}", file=sys.stderr)
                return 1
        parts = []
        for d in subs:
            for f in files[d]:
                fn = os.path.join(tmp, d, f[:-4] + "-exp.csv")
                hdr = pd.read_csv(fn, nrows=0).columns
                use = ["eval"] + (["special", "spscore"] if "special" in hdr else [])
                x = pd.read_csv(fn, usecols=use)
                if len(x) != rows[(d, f)]:
                    print(f"{name}: {d}/{f} exported {len(x)} rows, expected {rows[(d, f)]}", file=sys.stderr)
                    return 1
                e = x["eval"].to_numpy(dtype=np.float32)
                if "special" in x:
                    sp = x["special"].to_numpy() == 1
                    e[sp] = x["spscore"].to_numpy(dtype=np.float32)[sp]
                parts.append(e)
        np.save(target, np.concatenate(parts))
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"{name}: {sum(len(p) for p in parts)} rows, {time.time() - t0:.0f} s", flush=True)
    return 0


FIXED = ["fen", "score", "result", "eval", "phase", "scale", "m50", "dmid", "dend", "const",
         "eflat", "eend", "special", "spscore", "sknow"]


def export_features(set_dir: str, out_dir: str, exe: str, cfg: str, workers: int, feat_set: str = "") -> int:
    """TuneSGD -X of the *-filt.csv files in set_dir/c1, c2, ... with one build (and config), keeping what a fit of the
    HCE weights needs: out_dir/features.npz with the value the engine uses (v0: spscore where a special eval applies,
    else eval), dmid, dend (0 where a special eval applies: its value does not depend on the weights), the feature
    columns (float32) and their names, rows in the order of export_set; weights.csv of the export next to it."""
    subs = sorted((d for d in os.listdir(set_dir) if re.fullmatch(r"c\d+", d)), key=lambda d: int(d[1:]))
    files = {d: sorted(f for f in os.listdir(os.path.join(set_dir, d)) if f.endswith("-filt.csv")) for d in subs}
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "exp")
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    running: list[subprocess.Popen] = []
    for d in subs:
        cmd = [exe, "-X", "-i", os.path.join(set_dir, d), "-o", os.path.join(tmp, d)] + (["-c", cfg] if cfg else [])
        while len([p for p in running if p.poll() is None]) >= workers:
            time.sleep(0.2)
        running.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    for p in running:
        _, err = p.communicate()
        if p.returncode:
            print(f"TuneSGD failed: {err.decode(errors='replace')[-800:]}", file=sys.stderr)
            return 1
    src_of = {d: os.path.join(tmp, d) for d in subs}
    if feat_set:        # candidate features appended by hv_feat.py (BarbarossaTuning), weights.csv extended at 0
        here = os.path.dirname(os.path.abspath(__file__))
        running = []
        for d in subs:      # one chunk file per folder: one process per folder, up to workers at a time
            while len([p for p in running if p.poll() is None]) >= workers:
                time.sleep(0.5)
            running.append(subprocess.Popen([sys.executable, os.path.join(here, "hv_feat.py"), "--set", feat_set,
                                             "--src", src_of[d], "--out", src_of[d] + "-x", "--workers", "1"],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
            src_of[d] += "-x"
        for p in running:
            _, err = p.communicate()
            if p.returncode:
                print(f"hv_feat failed: {err.decode(errors='replace')[-800:]}", file=sys.stderr)
                return 1
        print(f"candidate features ({feat_set}) appended, {time.time() - t0:.0f} s", flush=True)
    v0, dmid, dend, feats = [], [], [], []
    names = None
    for d in subs:
        for f in files[d]:
            x = pd.read_csv(os.path.join(src_of[d], f[:-4] + "-exp.csv"), engine="pyarrow")
            nm = [c for c in x.columns if c not in FIXED]
            if names is None:
                names = nm
            elif nm != names:
                print(f"{d}/{f}: feature columns differ", file=sys.stderr)
                return 1
            sp = (x["special"].to_numpy() == 1) if "special" in x else np.zeros(len(x), bool)
            e = x["eval"].to_numpy(np.float64)
            if sp.any():
                e[sp] = x["spscore"].to_numpy(np.float64)[sp]
            v0.append(e)
            dmid.append(np.where(sp, 0.0, x["dmid"].to_numpy(np.float64)))
            dend.append(np.where(sp, 0.0, x["dend"].to_numpy(np.float64)))
            feats.append(x[names].to_numpy(np.float32))
    shutil.copy(os.path.join(src_of[subs[0]], "weights.csv"), os.path.join(out_dir, "weights.csv"))
    np.savez(os.path.join(out_dir, "features.npz"), v0=np.concatenate(v0), dmid=np.concatenate(dmid),
             dend=np.concatenate(dend), feats=np.concatenate(feats), names=np.array(names))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{sum(len(a) for a in v0)} rows, {len(names)} features, {time.time() - t0:.0f} s")
    return 0


def read_cands(fn: str) -> list[list[str]]:
    with open(fn) as fh:
        return [r + [""] * (3 - len(r)) for r in csv.reader(fh) if r and not r[0].startswith("#")]


def export(a: argparse.Namespace) -> int:
    return export_set(os.path.join(a.work, "leaves"), os.path.join(a.work, "evals"), read_cands(a.cands), a.workers,
                      a.force)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--leaves", nargs="+", required=True)
    p.add_argument("--meta", nargs="+", required=True, help="meta files of mcy_roots.py (roots file next to it)")
    p.add_argument("--work", required=True)
    p.add_argument("--chunks", type=int, default=8)
    e = sub.add_parser("export")
    e.add_argument("--work", required=True)
    e.add_argument("--cands", required=True, help="csv lines name,exe,config (config empty = compiled)")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--force", action="store_true")
    f = sub.add_parser("features", help="export with one build, keep the feature columns (for mcy_fit.py)")
    f.add_argument("--set", required=True, help="folder with c1, c2, ... (e.g. <work>/leaves or <work>/texel)")
    f.add_argument("--out", required=True)
    f.add_argument("--exe", required=True)
    f.add_argument("--config", default="")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--feat-set", default="", help="hv_feat.py set of candidate features to append (e.g. evscan)")
    a = ap.parse_args()
    if a.cmd == "features":
        return export_features(a.set, a.out, a.exe, a.config, a.workers, a.feat_set)
    return prep(a) if a.cmd == "prep" else export(a)


if __name__ == "__main__":
    sys.exit(main())
