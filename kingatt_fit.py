"""First look at the king-attack set (kingatt_set.py): is the compiled eval biased where Barbarossa's king is pressed,
and which king features explain the results there, against the control set from the same games?

Input: directories of TuneSGD -X exports with candidate columns from hv_feat.py (one per feature set, same rows), for
the groups press and ctrl: <root>/f-<set>-<group>/*-exp.csv. Label: the game result from the leaf's side to move
(0 / 1 / 2 -> 0, 0.5, 1). Shards s1 .. s3 train, s4 test (games round robin, no game in both).
Models (logistic, cross entropy, ridge on the feature weights; features standardized on the training rows):
  base   p = sigmoid(a * eval + b), fitted on the group's own training rows
  ctrl   the base of ctrl applied to press: the bias of press under the calibration of ctrl (mean result - mean p)
  +set   base + the candidate columns of one feature set (katt, storm, shelq) and the compiled king columns
  joint  one model on press and ctrl together (terms are symmetric; no group indicator), test loss per group
Reports test losses, gains in % of the base loss and the largest standardized weights.
"""

from __future__ import annotations

import argparse
import glob
import os

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
import pandas as pd
from scipy.optimize import minimize

KING_COLS = ["ewKingSafe", "ewKingOpen", "ewKingPlaceCent", "ewKingPlacePwns", "ewKingPawn", "ewKingThreat",
             "ewKingProtB", "ewKingProtN"]


def load(root, sets, group, weights_cols):
    parts = None
    for s in sets:
        fs = sorted(glob.glob(os.path.join(root, f"f-{s}-{group}", "*-exp.csv")))
        dfs = []
        for f in fs:
            d = pd.read_csv(f)
            d["shard"] = int(os.path.basename(f).split("-s")[-1][0])
            dfs.append(d)
        d = pd.concat(dfs, ignore_index=True)
        new = [c for c in d.columns if c not in weights_cols and c not in ("shard",)]
        new = [c for c in new if c not in ("fen", "score", "result", "eval", "phase", "scale", "m50", "dmid", "dend",
                                           "const", "eflat", "eend", "special", "spscore", "sknow")]
        if parts is None:
            parts = d[["fen", "score", "result", "eval", "phase", "shard"] + KING_COLS].copy()
        assert (parts["fen"].values == d["fen"].values).all(), s
        for c in new:
            parts[f"{s}:{c}"] = d[c].values
    return parts


def fit(X, y, ridge, free_from=2):
    """Logistic fit, X with columns [eval/100, 1, features...]; ridge on the features only."""
    def f(w):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        eps = 1e-9
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        g = X.T @ (p - y) / len(y)
        loss += ridge * np.sum(w[free_from:] ** 2)
        g[free_from:] += 2 * ridge * w[free_from:]
        return loss, g
    w0 = np.zeros(X.shape[1])
    w0[0] = 1.0
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return r.x


def xent(X, y, w):
    p = 1 / (1 + np.exp(-(X @ w)))
    eps = 1e-9
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))


def design(d, cols, mu=None, sd=None):
    F = d[cols].values.astype(float) if cols else np.zeros((len(d), 0))
    if mu is None:
        mu, sd = F.mean(0), F.std(0)
        sd[sd == 0] = 1
    F = (F - mu) / sd
    return np.column_stack([d["eval"].values / 100.0, np.ones(len(d)), F]), mu, sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="C:/Learn/Tune/kingatt")
    ap.add_argument("--sets", default="katt,storm,shelq")
    ap.add_argument("--max-eval", type=float, default=400)
    ap.add_argument("--ridge", type=float, default=1e-3)
    a = ap.parse_args()
    sets = a.sets.split(",")
    wcols = set(pd.read_csv(os.path.join(a.root, "exp-press", "weights.csv")).iloc[:, 0].astype(str))
    data = {}
    for g in ("press", "ctrl"):
        d = load(a.root, sets, g, wcols)
        d = d[d["eval"].abs() <= a.max_eval].reset_index(drop=True)
        d["y"] = d["result"] / 2.0
        data[g] = d
        print(f"{g}: {len(d):,} rows (|eval| <= {a.max_eval:.0f}), mean result {d['y'].mean():.3f}, "
              f"mean eval {d['eval'].mean():+.0f} cp")
    cand = {s: [c for c in data["press"].columns if c.startswith(s + ":")] for s in sets}

    base = {}
    for g, d in data.items():
        tr, te = d[d["shard"] < 4], d[d["shard"] == 4]
        X, mu, sd = design(tr, [])
        w = fit(X, tr["y"].values, a.ridge)
        Xt, _, _ = design(te, [], mu, sd)
        base[g] = (w, xent(Xt, te["y"].values, w))
        print(f"base {g}: a {w[0]:.3f} per 100 cp, b {w[1]:+.3f}; test loss {base[g][1]:.5f}")

    # bias of press under the calibration of ctrl
    w = base["ctrl"][0]
    for g, d in data.items():
        X, _, _ = design(d, [])
        p = 1 / (1 + np.exp(-(X @ w)))
        print(f"calibration of ctrl on {g}: mean result {d['y'].mean():.3f}, predicted {p.mean():.3f}, "
              f"bias {d['y'].mean() - p.mean():+.3f}")
    d = data["press"]
    X, _, _ = design(d, [])
    p = 1 / (1 + np.exp(-(X @ w)))
    d = d.assign(p=p, ev=pd.cut(d["eval"], [-400, -150, -50, 50, 150, 400]))
    print("press by eval (ctrl calibration): " + ", ".join(
        f"{k}: n {len(x):,} res {x['y'].mean():.3f} pred {x['p'].mean():.3f}" for k, x in d.groupby("ev",
                                                                                                  observed=True)))

    print("\ntest loss gain over the group's base, % (negative = better)")
    print(f"{'features':28s} {'press':>8s} {'ctrl':>8s} {'joint: press':>13s} {'joint: ctrl':>12s}")
    for name, cols in [("compiled king columns", KING_COLS)] + [(f"{s} + king columns", cand[s] + KING_COLS)
                                                                 for s in sets] + \
            [("all", sum(cand.values(), []) + KING_COLS)]:
        out = []
        for g, d in data.items():
            tr, te = d[d["shard"] < 4], d[d["shard"] == 4]
            X, mu, sd = design(tr, cols)
            w = fit(X, tr["y"].values, a.ridge)
            Xt, _, _ = design(te, cols, mu, sd)
            out.append(100 * (xent(Xt, te["y"].values, w) / base[g][1] - 1))
            if g == "press":
                wp = (w, cols)
        both = pd.concat([data["press"], data["ctrl"]], ignore_index=True)
        tr = both[both["shard"] < 4]
        X, mu, sd = design(tr, cols)
        w = fit(X, tr["y"].values, a.ridge)
        for g, d in data.items():
            te = d[d["shard"] == 4]
            Xt, _, _ = design(te, cols, mu, sd)
            out.append(100 * (xent(Xt, te["y"].values, w) / base[g][1] - 1))
        print(f"{name:28s} {out[0]:+8.2f} {out[1]:+8.2f} {out[2]:+13.2f} {out[3]:+12.2f}")
        w, cols_ = wp
        top = np.argsort(-np.abs(w[2:]))[:6]
        print("    press weights (per sd): " + ", ".join(f"{cols_[i]} {w[2 + i]:+.3f}" for i in top))


if __name__ == "__main__":
    main()
