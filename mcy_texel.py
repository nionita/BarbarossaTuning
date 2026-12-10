"""Texel yardstick on the same games as the move-choice yardstick (mcy), for the comparison of the two.

prep    copies the joined leaves of the games (uci_data.py: <source>-s<i>-filt.csv with result 0 / 1 / 2 from the leaf's
        side to move, and .meta with the game number of the shard) into <work>/texel/c<i>/ and writes
        <work>/texel.npz: per row the result (0, 0.5, 1), the source (file name without the shard: offset and scale are
        fitted per source, as hv_fit.py does per opponent), the game (file and game number) and its half.
export  as mcy_leaves.py export, into <work>/texel-evals/<name>.npy (the candidates file of mcy_leaves.py).
The loss is computed by mcy_eval.py --texel: per candidate and source the offset c and scale s of
p = sigmoid((E + c) / s) fitted on one half of the games and the squared error (p - result)^2 measured on the other
half, both ways (cross-fitting: every row gets its loss from the fit on the other half).

Example:
    python mcy_texel.py prep --data-dir C:\\Learn\\Tune\\hvar\\ugdata --sources uw1 uw2
        --work C:\\Learn\\Tune\\mcy-data\\work
    python mcy_texel.py export --work C:\\Learn\\Tune\\mcy-data\\work --cands cands.csv --workers 4
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import zlib

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import mcy_leaves


def prep(a: argparse.Namespace) -> int:
    tdir = os.path.join(a.work, "texel")
    if os.path.exists(tdir):
        print(f"{tdir} exists, not overwritten", file=sys.stderr)
        return 2
    files = sorted(f for f in os.listdir(a.data_dir)
                   if f.endswith("-filt.csv") and any(f.startswith(s) for s in a.sources))
    for i in range(a.chunks):
        os.makedirs(os.path.join(tdir, f"c{i + 1}"))
    for j, f in enumerate(files):
        shutil.copy(os.path.join(a.data_dir, f), os.path.join(tdir, f"c{j % a.chunks + 1}", f))
    res, src, game = [], [], []
    for i in range(a.chunks):
        d = os.path.join(tdir, f"c{i + 1}")
        for f in sorted(x for x in os.listdir(d) if x.endswith("-filt.csv")):
            s = re.sub(r"-s\d+-filt\.csv$", "", f)
            with open(os.path.join(d, f)) as fh:
                r = [int(line.rstrip("\n").rsplit(",", 1)[1]) for line in fh]
            with open(os.path.join(a.data_dir, f + ".meta")) as fh:
                fh.readline()
                g = [line.split(",", 1)[0] for line in fh]
            if len(g) != len(r):
                print(f"{f}: {len(r)} rows, {len(g)} meta rows", file=sys.stderr)
                return 1
            res += [x / 2 for x in r]
            src += [s] * len(r)
            game += [f"{f}#{x}" for x in g]
    half = [zlib.crc32(x.encode()) & 1 for x in game]
    np.savez(os.path.join(a.work, "texel.npz"), res=np.array(res), src=np.array(src), game=np.array(game),
             half=np.array(half))
    print(f"{len(files)} files, {len(res)} rows, {len(set(game))} games, sources {sorted(set(src))}")
    return 0


class Texel:
    def __init__(self, work: str):
        t = np.load(os.path.join(work, "texel.npz"))
        self.res = t["res"]
        self.half = t["half"]
        _, self.src = np.unique(t["src"], return_inverse=True)
        _, self.g_idx = np.unique(t["game"], return_inverse=True)
        self.work = work

    def row_loss(self, name: str) -> np.ndarray:
        """Per row squared error, offset and scale per source fitted on the other half."""
        return self.row_loss_e(np.load(os.path.join(self.work, "texel-evals", f"{name}.npy")))

    def row_loss_e(self, e: np.ndarray) -> np.ndarray:
        """As row_loss, for the evals e of the rows."""
        e = np.clip(e.astype(np.float64), -3000, 3000)
        out = np.empty(len(e))
        for s in range(self.src.max() + 1):
            for h in (0, 1):
                fit = (self.src == s) & (self.half == h)
                use = (self.src == s) & (self.half != h)
                ef, rf = e[fit], self.res[fit]

                def f(x):
                    p = expit((ef + x[0]) / np.exp(x[1]))
                    return np.mean((p - rf) ** 2)

                x = minimize(f, np.array([0.0, np.log(200.0)]), method="Nelder-Mead",
                             options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 2000}).x
                out[use] = (expit((e[use] + x[0]) / np.exp(x[1])) - self.res[use]) ** 2
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--sources", nargs="+", required=True, help="file name prefixes of the sources")
    p.add_argument("--work", required=True)
    p.add_argument("--chunks", type=int, default=8)
    e = sub.add_parser("export")
    e.add_argument("--work", required=True)
    e.add_argument("--cands", required=True)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prep":
        return prep(a)
    return mcy_leaves.export_set(os.path.join(a.work, "texel"), os.path.join(a.work, "texel-evals"),
                                 mcy_leaves.read_cands(a.cands), a.workers, a.force)


if __name__ == "__main__":
    sys.exit(main())
