#!/usr/bin/env python3
"""Headroom of the eval: how much a general model on top of the compiled eval gains on the loss.

The compiled eval (column eval of a TuneSGD -X export) is the prior; a gradient boosted correction d(x) in
logit units is fitted to what it gets wrong: z = u_s * (eval + c_s) + d(x), loss mean (result / 2 -
sigmoid(z))^2 as hv_fit.py (offset c_s and scale u_s = 1 / k_s per source, fitted on the training data first).
The gain of d is an upper bound of what new eval features can give on this data (TUNING.md 3 c), and its
breakdown by phase, material and source shows where. d is fitted by Gauss-Newton steps: weighted least
squares of the residual in logit units (sklearn HistGradientBoostingRegressor, early stopping on the
selection half).

Inputs of d (side to move = "own"):
  tab     the export's columns: eval, phase, scale, m50, special, sknow and every feature column (ew*), plus
          from the FEN: piece counts own / other, king squares, pawns per file own / other
  board   tab + the board as 768 piece-square indicators (seen from the side to move)

Data as hv_fit.py: --train dir, --val dir (files a_* = selection, b_* = test), rows with |score| > 2000
dropped, sources by --sources (default as hv_fit.py's per source fits).

Example:
    python hv_headroom.py --train exp-train --val exp-val --inputs tab --out head-tab
"""
import env_dlls  # noqa: F401  (before numpy)
import argparse
import glob
import json
import os
import re
import sys
import time
from array import array

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor

PIECES = "PNBRQKpnbrqk"
FIXED = ["fen", "score", "result", "eval", "phase", "scale", "m50", "dmid", "dend", "const",
         "eflat", "eend", "special", "spscore", "sknow"]
TAB_FIXED = ["eval", "phase", "scale", "m50", "special", "sknow"]


def read(files, source_re):
    parts = []
    for f in files:
        df = pd.read_csv(f)
        m = re.search(source_re, os.path.basename(f))
        df["src"] = m.group(1) if m else os.path.basename(f)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    return df[np.abs(df["score"]) <= 2000].reset_index(drop=True)


def board_arrays(fens, onehot):
    """Counts, king squares, pawn files (and the piece-square indicators) from the side to move."""
    n = len(fens)
    cnt = np.zeros((n, 10), np.int8)
    ksq = np.zeros((n, 2), np.int8)
    pf = np.zeros((n, 16), np.int8)
    flat = array("i") if onehot else None
    idx = {c: i for i, c in enumerate(PIECES)}
    for r, fen in enumerate(fens):
        bd, stm = fen.split(" ", 2)[:2]
        black = stm == "b"
        rank, file = 7, 0
        for ch in bd:
            if ch == "/":
                rank -= 1
                file = 0
            elif ch.isdigit():
                file += int(ch)
            else:
                p = idx[ch]
                col, pt = divmod(p, 6)          # col 0 white, 1 black
                own = col == (1 if black else 0)
                rr = 7 - rank if black else rank
                sq = rr * 8 + file
                if pt == 5:
                    ksq[r, 0 if own else 1] = sq
                else:
                    cnt[r, pt + (0 if own else 5)] += 1
                    if pt == 0:
                        pf[r, file + (0 if own else 8)] += 1
                if onehot:
                    flat.append(r * 768 + (pt + (0 if own else 6)) * 64 + sq)
                file += 1
    names = ([f"own{c}" for c in "PNBRQ"] + [f"opp{c}" for c in "PNBRQ"] + ["ownK", "oppK"]
             + [f"ownPf{i}" for i in range(8)] + [f"oppPf{i}" for i in range(8)])
    tab = np.hstack([cnt, ksq, pf]).astype(np.float32)
    oh = None
    if onehot:
        oh = np.zeros(n * 768, np.uint8)
        oh[np.frombuffer(flat, dtype=np.int32)] = 1
        oh = oh.reshape(n, 768)
    return tab, names, oh


def inputs(df, onehot):
    feat = [c for c in df.columns if c.startswith("ew")]
    cols = [c for c in TAB_FIXED if c in df.columns] + feat
    btab, bnames, oh = board_arrays(df["fen"].tolist(), onehot)
    x = np.hstack([df[cols].to_numpy(np.float32), btab])
    names = cols + bnames
    if onehot:
        x = np.hstack([x, oh.astype(np.float32)])
        names += [f"{PIECES[i // 64]}{i % 64}" for i in range(768)]
    return x, names


def fit_base(e, t, src, ns):
    """Offset and log scale per source (as hv_fit.py hce with --source-k)."""
    def fun(p):
        c, lu = p[:ns], p[ns:]
        u = np.exp(lu)[src]
        s = expit(u * (e + c[src]))
        r = t - s
        g = -2 * r * s * (1 - s) / len(e)
        gc = np.bincount(src, g * u, ns)
        glu = np.bincount(src, g * u * (e + c[src]), ns)
        return float(np.mean(r * r)), np.concatenate([gc, glu])
    p0 = np.concatenate([np.zeros(ns), np.full(ns, np.log(1 / 100.0))])
    res = minimize(fun, p0, jac=True, method="L-BFGS-B")
    return res.x[:ns], np.exp(res.x[ns:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", choices=["tab", "board"], default="tab")
    ap.add_argument("--sources", default=r"^(?:[ab]_)?(.+?)-(?:tr|va)-")
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--steps", default="add,add",
                    help="Gauss-Newton steps, each a boosted fit: add (z + d(x)) or scale (z + z0 * g(x): a scale of"
                         " the eval only, the drawishness), e.g. 'scale,scale,add,add'")
    ap.add_argument("--exclude", default="", help="regex: input names left out (e.g. 'm50')")
    ap.add_argument("--max-train", type=int, default=0, help="subsample the training rows (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    tr = read(sorted(glob.glob(os.path.join(a.train, "*-exp.csv"))), a.sources)
    vf = sorted(glob.glob(os.path.join(a.val, "*-exp.csv")))
    se = read([f for f in vf if os.path.basename(f).startswith("a_")], a.sources)
    te = read([f for f in vf if os.path.basename(f).startswith("b_")], a.sources)
    if a.max_train and len(tr) > a.max_train:
        tr = tr.sample(a.max_train, random_state=1).reset_index(drop=True)
    srcs = sorted(set(tr["src"]))
    sid = {s: i for i, s in enumerate(srcs)}
    for d in (tr, se, te):
        d["sid"] = d["src"].map(sid).astype(np.int64)
    print(f"rows train {len(tr):,} selection {len(se):,} test {len(te):,}, sources {len(srcs)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    c, u = fit_base(tr["eval"].to_numpy(float), tr["result"].to_numpy(float) / 2, tr["sid"].to_numpy(), len(srcs))
    parts = {}
    for name, d in (("train", tr), ("sel", se), ("test", te)):
        x, names = inputs(d, a.inputs == "board")
        if a.exclude:
            keep = [i for i, nm in enumerate(names) if not re.fullmatch(a.exclude, nm)]
            x, names = x[:, keep], [names[i] for i in keep]
        z0 = u[d["sid"]] * (d["eval"].to_numpy(float) + c[d["sid"]])
        parts[name] = dict(x=x, z=z0.copy(), z0=z0, t=d["result"].to_numpy(float) / 2, d=d)
    print(f"inputs {len(names)} ({time.time() - t0:.0f}s)", flush=True)

    def loss(p, z):
        r = p["t"] - expit(z)
        return float(np.mean(r * r))
    base = {k: loss(p, p["z0"]) for k, p in parts.items()}
    print("base   " + "  ".join(f"{k} {v:.6f}" for k, v in base.items()), flush=True)

    def newton(p, mode):
        s = expit(p["z"])
        h = s * (1 - s)
        y = np.clip((p["t"] - s) / np.maximum(h, 1e-3), -8, 8)
        if mode == "scale":
            z0 = np.where(np.abs(p["z0"]) < 1e-3, 1e-3, p["z0"])
            return np.clip(y / z0, -8, 8), h * h * z0 * z0
        return y, h * h

    models = []
    steps = a.steps.split(",")
    for step, mode in enumerate(steps):
        ytr, wtr = newton(parts["train"], mode)
        ysl, wsl = newton(parts["sel"], mode)
        m = HistGradientBoostingRegressor(learning_rate=a.lr, max_iter=a.max_iter, max_leaf_nodes=a.leaves,
                                          min_samples_leaf=a.min_leaf, l2_regularization=1.0,
                                          early_stopping=True, n_iter_no_change=30, random_state=1)
        m.fit(parts["train"]["x"], ytr, sample_weight=wtr, X_val=parts["sel"]["x"], y_val=ysl,
              sample_weight_val=wsl)
        models.append(m)
        for p in parts.values():
            pr = m.predict(p["x"])
            p["z"] = p["z"] + (pr * p["z0"] if mode == "scale" else pr)
        cur = {k: loss(p, p["z"]) for k, p in parts.items()}
        print(f"step {step + 1} ({mode}): trees {m.n_iter_}  " + "  ".join(
            f"{k} {v:.6f} ({100 * (v / base[k] - 1):+.3f}%)" for k, v in cur.items())
            + f"  ({time.time() - t0:.0f}s)", flush=True)

    # where: the gain on the test half by groups, in % of the whole test loss
    p = parts["test"]
    d = p["d"]
    e0 = (p["t"] - expit(p["z0"])) ** 2
    e1 = (p["t"] - expit(p["z"])) ** 2
    tot = e0.sum()
    own = board_arrays(d["fen"].tolist(), False)[0][:, :10]
    def sig(row):
        return "".join(c * int(k) for c, k in zip("QRBN", row[4:0:-1])) + " v " + "".join(
            c * int(k) for c, k in zip("QRBN", row[9:5:-1]))
    rep = []
    def table(title, keys):
        g = pd.DataFrame({"k": keys, "gain": e0 - e1, "n": 1})
        g = g.groupby("k").agg(gain=("gain", "sum"), n=("n", "sum"))
        g["gain%"] = -100 * g["gain"] / tot
        g["rows%"] = 100 * g["n"] / len(keys)
        g = g.sort_values("gain%").drop(columns=["gain", "n"])
        rep.append(f"\n{title} (test gain in % of the whole test loss, negative = better)\n"
                   + g.head(15).round(3).to_string())
    if "scale" in steps:
        f = (p["z"] / np.where(np.abs(p["z0"]) < 1e-6, 1e-6, p["z0"]))
        g = pd.DataFrame({"k": [sig(r) for r in own], "f": f})
        g = g.groupby("k")["f"].agg(["median", "count"]).sort_values("count", ascending=False).head(25)
        rep.append("\nscale of the eval by pieces (median factor, test rows)\n" + g.round(3).to_string())
    table("by phase (0 = end, 256 = middle game, buckets of 32)", (d["phase"].to_numpy() // 32) * 32)
    table("by source", d["src"].to_numpy())
    table("by pieces without pawns, side to move v other", [sig(r) for r in own])
    text = "\n".join(rep)
    print(text)
    res = {"args": vars(a), "base": base, "final": {k: loss(q, q["z"]) for k, q in parts.items()},
           "trees": [m.n_iter_ for m in models], "inputs": names}
    with open(os.path.join(a.out, "results.json"), "w", newline="\n") as fo:
        json.dump(res, fo, indent=2)
    with open(os.path.join(a.out, "report.txt"), "w", newline="\n") as fo:
        fo.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
