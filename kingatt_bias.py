"""Bias of the compiled eval from Barbarossa's side on the king-attack set (kingatt_set.py), against the control set.

The leaf of a search may have either side to move; the bias question needs Barbarossa's view: eval_B, result_B. The
root fen of the .meta (Barbarossa to move) and the leaf fen give the orientation. A common calibration
p = sigmoid(a * eval + b) is fitted on ctrl (both orientations, symmetric); the bias of a group is mean result_B -
mean p(eval_B), by eval bins, also by kp_own and by opponent.
"""

from __future__ import annotations

import argparse
import glob
import os

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def load(root, group):
    out = []
    for f in sorted(glob.glob(os.path.join(root, f"exp-{group}", "*-exp.csv"))):
        d = pd.read_csv(f, usecols=["fen", "result", "eval"])
        base = os.path.basename(f).replace("-exp.csv", ".csv")
        m = pd.read_csv(os.path.join(root, group, base + ".meta"))
        assert len(m) == len(d), f
        d = pd.concat([d, m], axis=1)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    same = d["fen"].str.split(" ").str[1] == d["root"].str.split(" ").str[1]
    s = np.where(same, 1, -1)
    d["eval_b"] = d["eval"] * s
    d["y_b"] = np.where(same, d["result"], 2 - d["result"]) / 2.0
    d["y"] = d["result"] / 2.0
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="C:/Learn/Tune/kingatt")
    ap.add_argument("--max-eval", type=float, default=400)
    a = ap.parse_args()
    g = {k: load(a.root, k) for k in ("press", "ctrl")}
    for k in g:
        g[k] = g[k][g[k]["eval"].abs() <= a.max_eval].reset_index(drop=True)
    c = g["ctrl"]
    X = np.column_stack([c["eval"].values / 100, np.ones(len(c))])
    y = c["y"].values

    def f(w):
        p = 1 / (1 + np.exp(-(X @ w)))
        return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)), X.T @ (p - y) / len(y)
    w = minimize(f, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
    print(f"calibration on ctrl (leaf view): a {w[0]:.3f} per 100 cp, b {w[1]:+.3f}")
    for k, d in g.items():
        d["p_b"] = 1 / (1 + np.exp(-(w[0] * d["eval_b"] / 100 + w[1])))
        print(f"\n{k}: {len(d):,} rows; Barbarossa's view: mean eval {d['eval_b'].mean():+.0f} cp, result "
              f"{d['y_b'].mean():.3f}, predicted {d['p_b'].mean():.3f}, bias {d['y_b'].mean() - d['p_b'].mean():+.3f}")
        d["bin"] = pd.cut(d["eval_b"], [-400, -150, -50, 50, 150, 400])
        print("  by eval_b: " + "; ".join(f"{b}: n {len(x):,} {x['y_b'].mean() - x['p_b'].mean():+.3f}"
                                          for b, x in d.groupby("bin", observed=True)))
        if k == "press":
            print("  by kp_own: " + "; ".join(f"{b}: n {len(x):,} {x['y_b'].mean() - x['p_b'].mean():+.3f}"
                                              for b, x in d.groupby(d["kp_own"].clip(upper=4))))
        print("  by opponent: " + "; ".join(f"{b}: n {len(x):,} {x['y_b'].mean() - x['p_b'].mean():+.3f}"
                                            for b, x in d.groupby("opponent")))
    # in eval units: the shift of eval_b that removes the bias of press (relative to ctrl)
    p, cc = g["press"], g["ctrl"]
    def bias(d, sh):
        return (d["y_b"] - 1 / (1 + np.exp(-(w[0] * (d["eval_b"] + sh) / 100 + w[1])))).mean()
    lo, hi = -300.0, 300.0
    target = bias(cc, 0.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        if bias(p, mid) > target:
            lo = mid
        else:
            hi = mid
    print(f"\nshift of Barbarossa's eval on press that gives the bias of ctrl ({target:+.3f}): {lo:+.0f} cp")
    n = len(p)
    se = np.sqrt((p["y_b"] * (1 - p["y_b"])).mean() / n)
    print(f"(standard error of a mean result on press about {se:.3f})")


if __name__ == "__main__":
    main()
