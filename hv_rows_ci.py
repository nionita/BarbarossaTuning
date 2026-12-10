"""Interval of a test loss difference by game blocks (as hv_cand_eval.py, for fits of hv_fit.py --row-losses).

Both files hold the per row test losses of two models on the same rows (in file order: the rows of a game are
contiguous and share the result, so they are not independent): the relative difference of the means with a 95%
interval from a bootstrap over blocks of --block consecutive rows (about one game).

Example:
    python hv_rows_ci.py fit-ev-plain/test-losses-hce-tuned.npy fit-ev-win/test-losses-hce-tuned.npy
"""
from __future__ import annotations

import argparse

import env_dlls  # noqa: F401  (before numpy)
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="npy of the reference model")
    ap.add_argument("cands", nargs="+", help="npy of the candidates")
    ap.add_argument("--block", type=int, default=90)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    lb = np.load(a.base).astype(np.float64)
    nb = len(lb) // a.block
    idx = np.random.default_rng(1).integers(0, nb, size=(a.boot, nb))
    print(f"rows {len(lb):,} ({nb} blocks of {a.block}), reference loss {lb.mean():.6f}")
    for c in a.cands:
        lc = np.load(c).astype(np.float64)
        if len(lc) != len(lb):
            raise SystemExit(f"{c}: {len(lc)} rows, reference {len(lb)}")
        d = (lc - lb)[:nb * a.block].reshape(nb, a.block).mean(axis=1)
        boot = d[idx].mean(axis=1)
        print(f"  {c}: {100 * d.mean() / lb.mean():+.3f}% +- {196 * boot.std() / lb.mean():.3f}% (95%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
