"""Do Stockfish and Barbarossa teach the eval different things where they disagree? (mcy, after finding 73)

The move-choice fits with Barbarossa's own moves and with Stockfish's moves shift the HCE weights the same way
(correlation 0.96). Either both teachers point at the same errors of the eval, or what makes them differ cannot be
expressed by the weights at the depth-1 leaves. This tool builds index variants of the training roots:
  dis-own, dis-sf  the roots where Stockfish's move differs from Barbarossa's, with either teacher;
  dis-rnd, rnd     a uniformly random legal move as the teacher (on those roots, on all roots): the control for the
                   part of the gradient that does not depend on the teacher (the eval's own softmax);
then (grad) the cosine of the move-choice gradients at the compiled weights between the variants, T fitted per
variant. The fits are mcy_fit.py runs with --mcy-index; their shifts are compared by `compare`.

Examples:
    python mcy_disagree.py build --work C:\\Learn\\Tune\\mcy-data\\train
    python mcy_disagree.py grad --work C:\\Learn\\Tune\\mcy-data\\train
    python mcy_disagree.py compare --fits C:\\Learn\\Tune\\mcy-data\\dis --lam 1
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import env_dlls  # noqa: F401  (before numpy)
import numpy as np

VARIANTS = ["dis-own", "dis-sf", "dis-rnd", "own", "sf", "rnd"]


def subset(ix: dict, r_keep: np.ndarray, teach: np.ndarray | None = None) -> dict:
    m_keep = r_keep[ix["m_root"]]
    out = {k: v[r_keep] for k, v in ix.items() if k.startswith("r_")}
    out.update({k: v[m_keep] for k, v in ix.items() if k.startswith("m_")})
    out["m_root"] = (np.cumsum(r_keep) - 1)[ix["m_root"][m_keep]]
    if teach is not None:
        out["m_teach"] = teach[m_keep]
    out["rows_per"] = ix["rows_per"]
    return out


def build(a: argparse.Namespace) -> int:
    own = dict(np.load(os.path.join(a.work, "index.npz")))
    sf = dict(np.load(os.path.join(a.work, "index-sf.npz")))
    assert np.array_equal(own["m_move"], sf["m_move"]) and np.array_equal(own["m_root"], sf["m_root"])
    n = len(own["r_id"])
    starts = np.flatnonzero(np.r_[True, own["m_root"][1:] != own["m_root"][:-1]])
    ends = np.r_[starts[1:], len(own["m_root"])]
    to = np.flatnonzero(own["m_teach"])
    ts = np.flatnonzero(sf["m_teach"])
    dis = to != ts
    rng = np.random.default_rng(a.seed)
    rnd = np.zeros(len(own["m_root"]), bool)
    rnd[starts + (rng.random(n) * (ends - starts)).astype(np.int64)] = True
    allr = np.ones(n, bool)
    sets = {"dis-own": subset(own, dis), "dis-sf": subset(sf, dis), "dis-rnd": subset(own, dis, rnd),
            "rnd": subset(own, allr, rnd)}
    for k, v in sets.items():
        np.savez(os.path.join(a.work, f"index-{k}.npz"), **v)
        print(f"index-{k}.npz: {len(v['r_id']):,} roots, {len(v['m_root']):,} moves")
    print(f"roots where Stockfish's move differs from Barbarossa's: {int(dis.sum()):,} of {n:,}"
          f" ({100 * dis.mean():.1f}%); the random move = Barbarossa's in {100 * (rnd & own['m_teach']).sum() / n:.1f}%")
    return 0


def index_name(v: str) -> str:
    return {"own": "index.npz", "sf": "index-sf.npz"}.get(v, f"index-{v}.npz")


def grad(a: argparse.Namespace) -> int:
    import mcy_fit

    names = [r["name"] for r in csv.DictReader(open(os.path.join(a.work, "feat", "weights.csv")))]
    gs = {}
    for v in VARIANTS:
        M = mcy_fit.Moves(a.work, names, index=index_name(v))
        t = a.temp or M.fit_temp(M.values(None), np.ones(M.n, bool))
        ce, g, _ = M.loss_grad(np.zeros((len(names), 2)), math.log(t))
        gs[v] = g.ravel()
        print(f"{v:8} {M.n:7,} roots  T {t:6.1f}  CE {ce:.4f}  |gradient| {np.linalg.norm(g):.3g}", flush=True)
    print("cosine of the gradients at the compiled weights:")
    print("        " + "".join(f"{v:>9}" for v in VARIANTS))
    for v in VARIANTS:
        print(f"{v:8}" + "".join(f"{np.dot(gs[v], gs[w]) / np.linalg.norm(gs[v]) / np.linalg.norm(gs[w]):+9.3f}"
                                 for w in VARIANTS))
    return 0


def compare(a: argparse.Namespace) -> int:
    sh = {}
    for d in sorted(os.listdir(a.fits)):
        p1 = os.path.join(a.fits, d, f"mcy-lam{a.lam}-dw.npy")
        p0 = os.path.join(a.fits, d, "mcy-lam0-dw.npy")
        if os.path.exists(p1) and os.path.exists(p0):
            sh[d] = (np.load(p1) - np.load(p0)).ravel()
    ks = list(sh)
    print(f"shift lam {a.lam} minus lam 0 (engine units): RMS, then correlations")
    for k in ks:
        print(f"  {k:14} RMS {math.sqrt(np.mean(sh[k] ** 2)):5.1f}")
    print(" " * 16 + "".join(f"{k[:9]:>10}" for k in ks))
    for k in ks:
        print(f"  {k:14}" + "".join(f"{np.corrcoef(sh[k], sh[m])[0, 1]:+10.3f}" for m in ks))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, default=20261211)
    p = sp.add_parser("grad")
    p.add_argument("--work", required=True)
    p.add_argument("--temp", type=float, default=0, help="the same T for all variants (default: fitted per variant)")
    p = sp.add_parser("compare")
    p.add_argument("--fits", required=True)
    p.add_argument("--lam", default="1")
    a = ap.parse_args()
    return {"build": build, "grad": grad, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
