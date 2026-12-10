"""Score test of candidate eval features: the expected loss gain of a refit, without the refit.

The data is an export with candidate columns appended (hv_feat.py, e.g. --set evscan); the compiled weights are
the columns named ew*, the candidates all others (--cands). First the plain weight refit of hv_fit.py (models hce,
hce-tuned: offset and k per source with --sources --source-k, the 40 weights free, PST fixed, the candidates out).
At that point, with the Gauss-Newton Hessian H = 2/N J'J (J = dp/dtheta, p = sigmoid(u e)) and the gradient
g = -2/N J'r (r = target - p) of the training loss in all parameters (offset, source offsets and k, HCE weights,
candidate weights mid and end), for a group G of candidates:

    S_G   = H_GG - H_G,theta H_theta,theta^-1 H_theta,G       (Schur complement: G against the existing columns)
    gain  = - g_G' S_G^-1 g_G / 2                              (expected training loss change after a refit)
    step  = delta_G = - S_G^-1 g_G, delta_theta = - H_theta,theta^-1 H_theta,G delta_G   (one Newton step)

The step is then applied exactly (no linearisation) on the selection (val a_*) and test (val b_*) halves, which
gives their real loss change after that one step from the refit: an out-of-sample check of the training gain
(for features linear in the eval one step is close to the full refit). Losses in percent of the plain refit
(hce-tuned) of the same half, so they compare with the bar (-0.8 .. -1% test) and the findings ("beyond the
weight refit"). Groups: every single candidate (mid + end), the groups of --groups (default: the sets of
hv_feat.py whose columns are present) and all candidates together.

Example:
    python hv_score.py --train exp-evscan-train --val exp-evscan-val --out score-evscan \\
        --sources '^(?:[ab]_)?(.+?)-(?:tr|va)-' --source-k
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import replace

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
from scipy.special import expit

import hv_data as hd
import hv_fit as hf

CHUNK = 200_000


def split_cols(d: hd.Data, cand_re: str, exclude: str) -> tuple[hd.Data, np.ndarray, list[str]]:
    """The data with the base columns only, the candidate matrix and its names."""
    ci = [i for i, n in enumerate(d.names) if re.fullmatch(cand_re, n) and not (exclude and re.fullmatch(exclude, n))]
    bi = [i for i, n in enumerate(d.names) if not re.fullmatch(cand_re, n)]
    base = replace(d, names=[d.names[i] for i in bi], feats=np.ascontiguousarray(d.feats[:, bi]))
    return base, np.ascontiguousarray(d.feats[:, ci]), [d.names[i] for i in ci]


class Point:
    """The refitted model in natural units: offset c, source offsets co, log k factors ro, weight deltas wh."""

    def __init__(self, prob: hf.Problem, x: np.ndarray):
        c, u, wh, _ = prob.split(x)
        co, ro = prob.sources(x)
        self.c, self.u, self.wh, self.co, self.ro = c, u, wh, co, ro
        self.ns = prob.ns
        self.nh = prob.nh

    def evals(self, d: hd.Data) -> tuple[np.ndarray, np.ndarray]:
        """(eval, u) of every record."""
        add = d.feats @ self.wh.astype(np.float32)
        e = d.eval + self.c + self.co[d.src] + d.dmid * add[:, 0] + d.dend * add[:, 1]
        return e, self.u * np.exp(self.ro)[d.src]


def jacobian_chunk(d: hd.Data, z: np.ndarray, e: np.ndarray, u: np.ndarray, sl: slice) -> np.ndarray:
    """J / a (the columns of dp/dparam without the factor a = p (1 - p) u), theta first, then candidates
    (mid of all, end of all)."""
    n = sl.stop - sl.start
    src = d.src[sl]
    ns = len(d.sources)
    cols = [np.ones((n, 1))]
    if ns > 1:
        oh = np.zeros((n, ns - 1))
        m = src > 0
        oh[np.nonzero(m)[0], src[m] - 1] = 1.0
        cols += [oh, oh * e[sl, None]]
    f = d.feats[sl].astype(np.float64)
    dm, de = d.dmid[sl, None], d.dend[sl, None]
    zz = z[sl].astype(np.float64)
    cols += [f * dm, f * de, zz * dm, zz * de]
    return np.hstack(cols)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cands", default=r"(?!ew).*", help="regex of the candidate columns (default: not ew*)")
    ap.add_argument("--exclude", default="", help="regex of candidate columns to leave out")
    ap.add_argument("--groups", default="", help="'NAME=REGEX;...' groups of candidates (default: hv_feat sets)")
    ap.add_argument("--sources", default="")
    ap.add_argument("--source-k", action="store_true")
    ap.add_argument("--max-score", type=float, default=2000)
    ap.add_argument("--max-train", type=int, default=0, help="every n-th training row so that about so many remain")
    ap.add_argument("--maxiter", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    sre = a.sources or None
    train = hd.load(hd.export_files(a.train), a.max_score, source_re=sre)
    if 0 < a.max_train < train.n:
        step = math.ceil(train.n / a.max_train)
        train = hf.take(train, np.arange(0, train.n, step))
        say(f"training rows: every {step}th")
    vf = hd.export_files(a.val)
    h = len(vf) // 2
    sel = hd.load(vf[:h], a.max_score, source_re=sre, sources=train.sources)
    test = hd.load(vf[h:], a.max_score, source_re=sre, sources=train.sources)
    train, ztr, cn = split_cols(train, a.cands, a.exclude)
    sel, zse, _ = split_cols(sel, a.cands, a.exclude)
    test, zte, _ = split_cols(test, a.cands, a.exclude)
    K = len(cn)
    say(f"train {train.n:,}, selection {sel.n:,}, test {test.n:,}; base columns {len(train.names)}, candidates {K} "
        f"({time.time() - t0:.0f}s)")

    # the plain refit (as hv_fit.py --models hce,hce-tuned)
    p0 = hf.Problem(hf.SPECS["hce"], train, 0.0, 200.0, source_k=a.source_k)
    x0, _ = hf.fit(p0, p0.x0(), a.maxiter)
    p1 = hf.Problem(hf.SPECS["hce-tuned"], train, 0.0, 200.0, source_k=a.source_k)
    xs = p1.x0()
    xs[:2] = x0[:2]
    nso = p1.size - p1.io
    if nso:
        xs[p1.io:] = x0[-nso:]
    x1, nit = hf.fit(p1, xs, a.maxiter)
    base = {}
    for nm, d in (("train", train), ("sel", sel), ("test", test)):
        base[nm] = {"hce": p0.on(d).loss(x0) if nm != "train" else p0.loss(x0),
                    "tuned": p1.on(d).loss(x1) if nm != "train" else p1.loss(x1)}
    say("plain refit: " + ", ".join(f"{nm} hce {v['hce']:.6f} tuned {v['tuned']:.6f} "
                                     f"({100 * (v['tuned'] / v['hce'] - 1):+.3f}%)" for nm, v in base.items())
        + f"  ({nit} it, {time.time() - t0:.0f}s)")
    pt = Point(p1, x1)

    # Gauss-Newton Hessian and gradient on the training data, all parameters
    e, u = pt.evals(train)
    p = expit(u * e)
    r = train.result / 2.0 - p
    aa = p * (1 - p) * u
    P = None
    A = g = None
    for s in range(0, train.n, CHUNK):
        sl = slice(s, min(s + CHUNK, train.n))
        J = jacobian_chunk(train, ztr, e, u, sl) * aa[sl, None]
        if A is None:
            A = np.zeros((J.shape[1], J.shape[1]))
            g = np.zeros(J.shape[1])
        A += J.T @ J
        g += J.T @ r[sl]
    N = train.n
    H = 2.0 * A / N
    g = -2.0 * g / N
    nt = H.shape[0] - 2 * K
    # the global k is fixed in the refit: it is not a parameter (the column of c stays, theta index 0)
    th = np.arange(nt)
    say(f"parameters: theta {nt}, candidates {2 * K}; |g_theta| max {np.abs(g[:nt]).max():.2e}, "
        f"|g_cand| max {np.abs(g[nt:]).max():.2e}  ({time.time() - t0:.0f}s)")
    Htt = H[np.ix_(th, th)]
    Htt_inv = np.linalg.pinv(Htt, rcond=1e-12, hermitian=True)
    # with the theta gradient not exactly 0, use the gradient after a Newton step in theta (the refit's optimum)
    g_red = g[nt:] - H[nt:, :nt] @ Htt_inv @ g[:nt]

    def nonzero(zm):
        return (zm != 0).mean(axis=0)
    nzt = nonzero(ztr)

    vbase = {"sel": (sel, zse), "test": (test, zte)}
    vstate = {}
    for nm, (d, z) in vbase.items():
        ev, uv = pt.evals(d)
        vstate[nm] = (ev, uv)
    tstate = (e, u)

    def apply(nm: str, dth: np.ndarray, db: np.ndarray) -> float:
        """Exact loss of half nm (or 'train') after the step."""
        if nm == "train":
            d, z = train, ztr
            ev, uv = tstate
        else:
            d, z = vbase[nm]
            ev, uv = vstate[nm]
        ns = len(d.sources)
        i = 0
        dc = dth[0]
        i = 1
        dco = np.zeros(ns)
        dro = np.zeros(ns)
        if ns > 1:
            dco[1:] = dth[1:ns]
            dro[1:] = dth[ns:2 * ns - 1]
            i = 2 * ns - 1
        nh = len(d.names)
        wm, we = dth[i:i + nh], dth[i + nh:i + 2 * nh]
        zm, ze = db[:K], db[K:]
        add_m = d.feats @ wm.astype(np.float32) + z @ zm.astype(np.float32)
        add_e = d.feats @ we.astype(np.float32) + z @ ze.astype(np.float32)
        e2 = ev + dc + dco[d.src] + d.dmid * add_m + d.dend * add_e
        u2 = uv * np.exp(dro)[d.src]
        rr = d.result / 2.0 - expit(u2 * e2)
        return float(np.mean(rr * rr))

    def score(idx: list[int]) -> dict:
        G = np.array(idx + [K + i for i in idx])
        Gh = nt + G
        S = H[np.ix_(Gh, Gh)] - H[np.ix_(Gh, th)] @ Htt_inv @ H[np.ix_(th, Gh)]
        gg = g_red[G]
        Si = np.linalg.pinv(S, rcond=1e-10, hermitian=True)
        db_g = -Si @ gg
        gain = -0.5 * float(gg @ Si @ gg)
        dth = -Htt_inv @ (g[:nt] + H[np.ix_(th, Gh)] @ db_g)
        db = np.zeros(2 * K)
        db[G] = db_g
        out = {"exp_train": 100 * gain / base["train"]["tuned"]}
        for nm in ("train", "sel", "test"):
            out[nm] = 100 * (apply(nm, dth, db) / base[nm]["tuned"] - 1)
        out["w"] = {cn[i]: (float(db[i]) / 8, float(db[K + i]) / 8) for i in idx}
        return out

    # groups
    groups: list[tuple[str, list[int]]] = []
    if a.groups:
        for item in a.groups.split(";"):
            gname, _, pat = item.partition("=")
            groups.append((gname, [i for i, n in enumerate(cn) if re.fullmatch(pat, n)]))
    else:
        import hv_feat
        for sname in hv_feat.EVSCAN_PARTS:
            idx = [cn.index(n) for n in hv_feat.SETS[sname][0] if n in cn]
            if idx:
                groups.append((sname, idx))
    groups = [(gn, ix) for gn, ix in groups if ix]
    groups.append(("all", list(range(K))))

    res = {"base": base, "features": {}, "groups": {}}
    say()
    say("Per feature: share of training rows non-zero; expected training gain -g'S^-1g/2; real loss change after "
        "the Newton step on train / selection / test (all in % of the plain refit); step in cp per unit (mid, end)")
    say(f"  {'feature':10s} {'nonzero':>8s} {'expected':>9s} {'train':>8s} {'sel':>8s} {'test':>8s}   step mid / end")
    for i, n in enumerate(cn):
        s = score([i])
        s["nonzero"] = float(nzt[i])
        res["features"][n] = s
        w = s["w"][n]
        say(f"  {n:10s} {100 * nzt[i]:7.2f}% {s['exp_train']:+8.3f}% {s['train']:+7.3f}% {s['sel']:+7.3f}% "
            f"{s['test']:+7.3f}%   {w[0]:+8.1f} / {w[1]:+8.1f}")
    say()
    say("Per group (all its features together):")
    say(f"  {'group':10s} {'n':>3s} {'expected':>9s} {'train':>8s} {'sel':>8s} {'test':>8s}")
    for gn, ix in groups:
        s = score(ix)
        res["groups"][gn] = s
        say(f"  {gn:10s} {len(ix):3d} {s['exp_train']:+8.3f}% {s['train']:+7.3f}% {s['sel']:+7.3f}% "
            f"{s['test']:+7.3f}%")
    say(f"({time.time() - t0:.0f}s)")
    with open(os.path.join(a.out, "score.json"), "w", newline="\n") as fo:
        json.dump({"args": vars(a), "results": res}, fo, indent=1)
    with open(os.path.join(a.out, "report.txt"), "w", newline="\n") as fo:
        fo.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
