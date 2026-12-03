"""Fit a scale table on top of the compiled eval (finding 53: the headroom of the eval is mostly a scale by material
and phase): eval' = eval * exp(sum of log factors of the descriptors of the position), with an offset c and a
sigmoid scale k per source fitted jointly (as hv_fit.py --source-k). The compiled scaling (drawScale, the knowledge
rule, the 50 moves scale) stays in the eval: the table is a correction of it. A common factor is not identified
(k per source absorbs it); the factors are printed relative to their row-weighted geometric mean.

Descriptors (stronger side = sign of the eval, as the engine's drawScale), chosen by --desc:
    sig     material signature without pawns, stronger v weaker ("R v R", "B v B ocb", "B v ", ...); signatures
            with fewer than --min-rows training rows fall into "other <pieces>" by the number of pieces
    phase   game phase in buckets of 32 (0 = end game, 224 = full middle game)
    pawns   pawns of the stronger side (0 .. 8)
    pdiff   pawns stronger minus weaker side, clipped to -2 .. 3
    wing    the stronger side's pawns on one wing only
    mag     |eval| in buckets (cp: < 25, 50, 100, 200, 400, 800, more): not a scale the engine can use (a change
            of the eval's shape), it shows how much of the headroom is the sigmoid's form
    sigsp   sig crossed with the stronger side's pawns (0, 1, 2, 3-4, 5+)
    phsp    phase bucket crossed with the stronger side's pawns (as sigsp) and pdiff (<= 0, 1, >= 2)
    npc     number of pieces without pawns of both sides (12 or more together)
    sigl    only the signatures of --sig-list (a compact table for the engine), the others no factor
    php     phase bucket crossed with the stronger side's pawns (as sigsp)
    sigph   sig crossed with three phase ranges (< 64, < 160, else): an upper bound of a table by both
Ridge --ridge on the log factors. Fitted on the training data, the loss reported on selection (a_*) and test (b_*),
in % against the compiled eval with its own fitted c and k (as hv_headroom.py).

Example:
    python hv_scale_table.py --train exp-train --val exp-val --desc sig,phase --out st-sig-phase
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit

COLS = ["fen", "score", "result", "eval", "phase", "special"]


def read(files, source_re):
    parts = []
    for f in files:
        df = pd.read_csv(f, usecols=COLS)
        m = re.search(source_re, os.path.basename(f))
        df["src"] = m.group(1) if m else os.path.basename(f)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    # special evals (exact scores in play) do not pass through the scaling
    return df[(np.abs(df["score"]) <= 2000) & (df["special"] == 0)].reset_index(drop=True)


def describe(fens, evals):
    """Per row: signature, pawns of the stronger and the weaker side, the stronger side's pawns on one wing."""
    sigs, sp_, wp_, wing = [], np.zeros(len(fens), np.int8), np.zeros(len(fens), np.int8), np.zeros(len(fens), bool)
    for r, (fen, ev) in enumerate(zip(fens, evals)):
        bd, stm = fen.split(" ", 2)[:2]
        cnt = [{"q": 0, "r": 0, "b": 0, "n": 0, "p": 0}, {"q": 0, "r": 0, "b": 0, "n": 0, "p": 0}]
        bcol = [[0, 0], [0, 0]]
        pfile = [0, 0]
        rank, file = 7, 0
        for ch in bd:
            if ch == "/":
                rank -= 1
                file = 0
            elif ch <= "9":
                file += ord(ch) - 48
            else:
                s = 0 if ch < "a" else 1
                c = ch.lower()
                if c != "k":
                    cnt[s][c] += 1
                    if c == "b":
                        bcol[s][(rank + file) % 2] += 1
                    elif c == "p":
                        pfile[s] |= 1 << file
                file += 1
        mover = 0 if stm == "w" else 1
        strong = mover if ev >= 0 else 1 - mover
        weak = 1 - strong
        a = "".join(c.upper() * cnt[strong][c] for c in "qrbn")
        b = "".join(c.upper() * cnt[weak][c] for c in "qrbn")
        sig = f"{a} v {b}"
        if cnt[0]["b"] == 1 and cnt[1]["b"] == 1 and bcol[0] != bcol[1]:
            sig += " ocb"
        sigs.append(sig)
        sp_[r] = cnt[strong]["p"]
        wp_[r] = cnt[weak]["p"]
        f = pfile[strong]
        wing[r] = f != 0 and ((f & 0x0F) == 0 or (f & 0xF0) == 0)
    return np.array(sigs, dtype=object), sp_, wp_, wing


def npieces(sig):
    return len(sig.replace(" ocb", "").replace(" v ", ""))


def columns(d, desc, keep_sigs, sig_list=()):
    """Category labels per descriptor (one-hot columns are built over the union of the training labels)."""
    labels = {}
    sig = np.where(np.isin(d["sig"], keep_sigs), d["sig"],
                   np.array([f"other {npieces(s)}" for s in d["sig"]], dtype=object))
    ph = (np.minimum(d["phase"].to_numpy(), 255) // 32) * 32
    for k in desc:
        if k == "sig":
            labels[k] = sig
        elif k == "phase":
            labels[k] = np.array([f"ph{p}" for p in ph], dtype=object)
        elif k == "pawns":
            labels[k] = np.array([f"sp{p}" for p in d["sp"]], dtype=object)
        elif k == "pdiff":
            labels[k] = np.array([f"pd{p}" for p in np.clip(d["sp"].astype(int) - d["wp"], -2, 3)], dtype=object)
        elif k == "wing":
            labels[k] = np.where(d["wing"], "wing1", "wing2").astype(object)
        elif k == "mag":
            m = np.digitize(np.abs(d["eval"].to_numpy()), [25, 50, 100, 200, 400, 800])
            labels[k] = np.array([f"mag{v}" for v in m], dtype=object)
        elif k in ("sigsp", "phsp"):
            spb = np.digitize(d["sp"], [1, 2, 3, 5])
            if k == "sigsp":
                labels[k] = np.array([f"{s} |p{b}" for s, b in zip(sig, spb)], dtype=object)
            else:
                pdb = np.digitize(d["sp"].astype(int) - d["wp"], [1, 2])
                labels[k] = np.array([f"ph{p} p{b} d{q}" for p, b, q in zip(ph, spb, pdb)], dtype=object)
        elif k == "npc":
            labels[k] = np.array([f"n{min(npieces(s), 12)}" for s in d["sig"]], dtype=object)
        elif k == "sigl":
            labels[k] = np.where(np.isin(d["sig"], list(sig_list)), d["sig"], None)
        elif k == "php":
            spb = np.digitize(d["sp"], [1, 2, 3, 5])
            labels[k] = np.array([f"ph{p} p{b}" for p, b in zip(ph, spb)], dtype=object)
        elif k == "sigph":
            rng = np.where(ph < 64, "E", np.where(ph < 160, "M", "O"))
            labels[k] = np.array([f"{s} |{g}" for s, g in zip(sig, rng)], dtype=object)
        else:
            raise SystemExit(f"unknown descriptor {k}")
    return labels


def onehot(labels, vocab):
    n = len(next(iter(labels.values())))
    rows, cols = [], []
    off = 0
    for k, lab in labels.items():
        idx = pd.Series(lab).map(vocab[k]).to_numpy()
        ok = ~np.isnan(idx)
        rows.append(np.nonzero(ok)[0])
        cols.append(idx[ok].astype(np.int64) + off)
        off += len(vocab[k])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, off))


def fit(x, e, t, src, ns, ridge, w0=None):
    nw = x.shape[1]
    n = len(e)

    def fun(p):
        w, c, lu = p[:nw], p[nw:nw + ns], p[nw + ns:]
        u = np.exp(lu)[src]
        ee = e * np.exp(x @ w) if nw else e
        z = u * (ee + c[src])
        s = expit(z)
        r = t - s
        g = -2 * r * s * (1 - s) / n
        gw = x.T @ (g * u * ee) + 2 * ridge * w if nw else np.zeros(0)
        gc = np.bincount(src, g * u, ns)
        glu = np.bincount(src, g * u * (ee + c[src]), ns)
        return float(np.mean(r * r)) + ridge * float(w @ w), np.concatenate([gw, gc, glu])
    p0 = np.concatenate([np.zeros(nw) if w0 is None else w0, np.zeros(ns), np.full(ns, np.log(1 / 100.0))])
    res = minimize(fun, p0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return res.x[:nw], res.x[nw:nw + ns], np.exp(res.x[nw + ns:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--desc", default="sig,phase", help="comma separated: sig, phase, pawns, pdiff, wing, sigph")
    ap.add_argument("--sources", default=r"^(?:[ab]_)?(.+?)-(?:tr|va)-")
    ap.add_argument("--min-rows", type=int, default=2000, help="training rows of a signature of its own")
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--sig-list", default="", help="signatures of the descriptor sigl, comma separated ('B v ,R v R')")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    desc = [k for k in a.desc.split(",") if k]

    tr = read(sorted(glob.glob(os.path.join(a.train, "*-exp.csv"))), a.sources)
    vf = sorted(glob.glob(os.path.join(a.val, "*-exp.csv")))
    se = read([f for f in vf if os.path.basename(f).startswith("a_")], a.sources)
    te = read([f for f in vf if os.path.basename(f).startswith("b_")], a.sources)
    srcs = sorted(set(tr["src"]))
    sid = {s: i for i, s in enumerate(srcs)}
    parts = {"train": tr, "sel": se, "test": te}
    for d in parts.values():
        d["sid"] = d["src"].map(sid).astype(np.int64)
        d["sig"], d["sp"], d["wp"], d["wing"] = describe(d["fen"].tolist(), d["eval"].to_numpy())
    print(f"rows train {len(tr):,} selection {len(se):,} test {len(te):,}, sources {len(srcs)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    vc = tr["sig"].value_counts()
    keep_sigs = np.array(vc[vc >= a.min_rows].index, dtype=object)
    sig_list = [s for s in a.sig_list.split(",") if s.strip()]  # no strip: "B v " ends with a blank
    labs = {k: columns(d, desc, keep_sigs, sig_list) for k, d in parts.items()}
    vocab = {k: {v: i for i, v in enumerate(sorted(x for x in set(labs["train"][k]) if x is not None))}
             for k in desc}
    xs = {k: onehot(labs[k], vocab) for k in parts}
    names = [f"{k}:{v}" for k in desc for v in sorted(vocab[k], key=vocab[k].get)]
    print(f"descriptors {', '.join(desc)}: {len(names)} factors, signatures of their own {len(keep_sigs)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    def arrays(d):
        return d["eval"].to_numpy(float), d["result"].to_numpy(float) / 2, d["sid"].to_numpy()

    e, t, s = arrays(tr)
    _, cb, ub = fit(sp.csr_matrix((len(e), 0)), e, t, s, len(srcs), 0.0)
    w, c, u = fit(xs["train"], e, t, s, len(srcs), a.ridge)
    print(f"fitted ({time.time() - t0:.0f}s)", flush=True)

    def loss(d, x, w, c, u, by=None):
        e, t, s = arrays(d)
        ee = e * np.exp(x @ w) if len(w) else e
        r = t - expit(u[s] * (ee + c[s]))
        return r * r
    rep = []
    res = {}
    for k, d in parts.items():
        lb = loss(d, sp.csr_matrix((len(d), 0)), np.zeros(0), cb, ub)
        lt = loss(d, xs[k], w, c, u)
        res[k] = (lb, lt)
    line = "  ".join(f"{k} {lt.mean():.6f} ({100 * (lt.mean() / lb.mean() - 1):+.3f}%)"
                     for k, (lb, lt) in res.items())
    rep.append(f"desc {a.desc}  factors {len(names)}  ridge {a.ridge:g}")
    rep.append("base  " + "  ".join(f"{k} {lb.mean():.6f}" for k, (lb, _) in res.items()))
    rep.append("table " + line)

    # factors relative to the row-weighted geometric mean per descriptor
    cnt = np.asarray(xs["train"].sum(axis=0)).ravel()
    lb, lt = res["test"]
    tx = xs["test"].tocsc()
    rep.append("\nfactors (relative to the weighted mean of the descriptor; 64 = 1), training rows, "
               "test gain in % of the whole test loss")
    off = 0
    for k in desc:
        nk = len(vocab[k])
        wk, ck = w[off:off + nk], cnt[off:off + nk]
        mean = (wk * ck).sum() / max(ck.sum(), 1)
        rows = []
        for j in range(nk):
            col = tx[:, off + j].nonzero()[0]
            gain = 100 * (lt[col].sum() - lb[col].sum()) / lb.sum()
            rows.append((names[off + j], np.exp(wk[j] - mean), int(ck[j]), gain))
        rows.sort(key=lambda r: -r[2])
        rep.append(f"\n{k}")
        for nm, f, ct, g in rows[:60]:
            rep.append(f"  {nm.split(':', 1)[1]:24s} {f:6.3f} {64 * f:6.1f} {ct:9,d} {g:+7.3f}")
        off += nk
    out = "\n".join(rep)
    print(out)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out + "\n")
    pd.DataFrame({"name": names, "logf": w, "rows": cnt}).to_csv(os.path.join(a.out, "factors.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
