"""Joint fit of the HCE weights on the Texel loss and the move-choice loss (mcy, finding 72 of TUNING-HISTORY).

Objective, both parts relative to the compiled eval:
    L(w) = Ltex(w) / Ltex(w0) + lam * Lmcy(w) / Lmcy(w0)
Ltex is the loss of hv_fit.py hce-tuned on the benchmark (offset and k per source; the k of the first source stays at
the value fitted for the compiled eval: the PST is fixed, so it pins the scale of the eval). Lmcy is the mean over the
training roots of the cross entropy of the teacher's move under softmax(v / T), v the eval of the move's leaf from the
root mover's side, T free. The eval is linear in the weights: eval(w0 + dw) = v0 + dmid * (f . dw_mid) + dend *
(f . dw_end) (special evals and moves without a leaf stay fixed). A path over lam, warm started, from lam = 0 (the
plain refit of hv_fit.py).

Judged for every lam on data not used in the fit: the Texel selection and test halves of the benchmark (relative to
the compiled eval), the Texel loss on the leaves of the bsw games (offset and scale per opponent run, cross-fitted
halves, mcy_texel.py), and the move-choice loss on the bsw roots per teacher (t1 r100b's own moves, t3 the opponents'),
T refitted per teacher, with the agreement. Writes <out>/mcy-lam<lam>.cfg (all HCE weights, rounded) and report.txt.

Inputs: --train / --val the benchmark export (as hv_fit.py, with --sources and --source-k); --mcy-train the work folder
of the training roots (mcy_leaves.py prep, and features in <work>/feat); --mcy-val the work folder of the bsw roots
(index.npz, feat/, texel.npz, texel-feat/).

A new term on top of a candidate: --start <candidate.cfg> starts the weights there (columns the config lacks at their
compiled value, new columns at 0), --free <regex> leaves only the matching weights free (the others stay at the start);
all losses stay relative to the compiled eval, the start is reported as a row of its own.

--htau <cp>: a ridge around the start (Texel loss units, as hv_fit.py: prior standard deviation of the contribution
RMS of a weight change); without it rare and nearly collinear features take extreme weights under the move-choice
part (ring fit 2026-12-21: pawn cell pairs at +-5000, 1/8 cp).

Example:
    python mcy_fit.py --train C:\\Learn\\Tune\\r100fit\\exp-train --val C:\\Learn\\Tune\\r100fit\\exp-val
        --sources '^(?:[ab]_)?(.+?)-(?:tr|va)-' --source-k --mcy-train C:\\Learn\\Tune\\mcy-data\\train
        --mcy-val C:\\Learn\\Tune\\mcy-data\\work --lams 0,0.1,0.3,1,3,10 --out C:\\Learn\\Tune\\mcy-data\\fit1
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
import zlib

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
from scipy.optimize import minimize, minimize_scalar

import hv_data as hd
import hv_fit as hf
import mcy_texel

MATE = 20000.0
OPT_SCALE = 100.0


class Moves:
    """The moves of a set of roots, their leaves as linear functions of the weight changes."""

    def __init__(self, work: str, names: list[str], games: str = "", index: str = "index.npz", feat: str = "feat"):
        """games "K:i,j,..": only the roots of the games with crc32(game) % K in {i, j, ..} (whole games); feat: the
        folder of features.npz in work (its columns may be more than names: the ones of names are taken)."""
        ix = np.load(os.path.join(work, index))
        F = np.load(os.path.join(work, feat, "features.npz"))
        fnames = [str(x) for x in F["names"]]
        if not set(names) <= set(fnames):
            raise ValueError(f"{work}/{feat}: feature columns {sorted(set(names) - set(fnames))} missing")
        cols = [fnames.index(n) for n in names]
        r_keep = np.ones(len(ix["r_kind"]), bool)
        if games:
            k, parts = games.split(":")
            parts_set = {int(p) for p in parts.split(",")}
            r_keep = np.array([zlib.crc32(str(g).encode()) % int(k) in parts_set for g in ix["r_game"]])
        m_keep = r_keep[ix["m_root"]]
        self.r_kind = ix["r_kind"][r_keep]
        self.r_game = ix["r_game"][r_keep]
        self.m_root = (np.cumsum(r_keep) - 1)[ix["m_root"][m_keep]]
        self.n = len(self.r_kind)
        off = np.concatenate([[0], np.cumsum(ix["rows_per"])[:-1]])
        ch = ix["m_chunk"][m_keep]
        has = ch >= 0
        rows = (off[np.maximum(ch, 0)] + ix["m_row"][m_keep])[has]
        sign = ix["m_sign"][m_keep].astype(np.float64)[has]
        self.li = np.flatnonzero(has)
        self.fixed = np.clip(ix["m_fixed"][m_keep].astype(np.float64), -MATE, MATE)
        self.v0 = F["v0"][rows] * sign
        self.am = F["dmid"][rows] * sign
        self.ae = F["dend"][rows] * sign
        self.feats = np.ascontiguousarray(F["feats"][rows][:, cols]) if cols != list(range(len(fnames))) \
            else F["feats"][rows]
        self.starts = np.flatnonzero(np.r_[True, self.m_root[1:] != self.m_root[:-1]])
        self.tpos = np.flatnonzero(ix["m_teach"][m_keep])
        assert len(self.starts) == self.n and len(self.tpos) == self.n

    def values(self, dw: np.ndarray | None) -> np.ndarray:
        v = self.fixed.copy()
        if dw is None:
            v[self.li] = self.v0
        else:
            add = self.feats @ dw.astype(np.float32)
            v[self.li] = self.v0 + self.am * add[:, 0] + self.ae * add[:, 1]
        return np.clip(v, -MATE, MATE)

    def ce_roots(self, v: np.ndarray, temp: float) -> tuple[np.ndarray, np.ndarray]:
        """Cross entropy per root and the softmax probability per move."""
        z = v / temp
        mx = np.maximum.reduceat(z, self.starts)
        ez = np.exp(z - mx[self.m_root])
        s = np.add.reduceat(ez, self.starts)
        return mx + np.log(s) - z[self.tpos], ez / s[self.m_root]

    def loss_grad(self, dw: np.ndarray, log_t: float) -> tuple[float, np.ndarray, float]:
        """Mean cross entropy, its gradient by dw (nh x 2, engine units) and by log T."""
        temp = math.exp(log_t)
        v = self.values(dw)
        ce, p = self.ce_roots(v, temp)
        dz = p
        dz[self.tpos] -= 1.0
        dz /= self.n
        g_logt = -float(np.dot(dz, v / temp))
        dv = dz / temp
        dv[np.abs(v) >= MATE] = 0.0
        dl = dv[self.li]
        G = np.column_stack([dl * self.am, dl * self.ae]).astype(np.float32)
        return float(ce.mean()), (self.feats.T @ G).astype(np.float64), g_logt

    def fit_temp(self, v: np.ndarray, mask: np.ndarray) -> float:
        r = minimize_scalar(lambda lt: self.ce_roots(v, math.exp(lt))[0][mask].mean(),
                            bounds=(math.log(5.0), math.log(3000.0)), method="bounded", options={"xatol": 1e-4})
        return math.exp(r.x)

    def judge(self, dw: np.ndarray | None) -> dict[str, tuple[float, float]]:
        """Per teacher kind: mean cross entropy with T refitted, agreement."""
        v = self.values(dw)
        out = {}
        mx = np.maximum.reduceat(v, self.starts)
        best = v >= mx[self.m_root] - 1e-9
        agree = best[self.tpos] / np.add.reduceat(best.astype(np.float64), self.starts)
        for k in sorted(set(self.r_kind)):
            m = self.r_kind == k
            t = self.fit_temp(v, m)
            out[k] = (float(self.ce_roots(v, t)[0][m].mean()), float(agree[m].mean()))
        return out


def read_cfg(path: str) -> dict[str, float]:
    """The weight lines of a config (mid.<name> = v, end.<name> = v; comments and other lines skipped)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*((?:mid|end)\.\w+)\s*=\s*(-?\d+(?:\.\d+)?)\s*$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--sources", default="")
    ap.add_argument("--source-k", action="store_true")
    ap.add_argument("--max-score", type=float, default=2000)
    ap.add_argument("--mcy-train", required=True)
    ap.add_argument("--mcy-val", required=True)
    ap.add_argument("--mcy-index", default="index.npz", help="index file of --mcy-train (index-sf.npz: Stockfish's"
                    " moves as the teacher, mcy_sf_teacher.py)")
    ap.add_argument("--mcy-val-index", default="index.npz", help="index file of --mcy-val (with kind sf: also judged)")
    ap.add_argument("--feat", default="feat", help="folder of the leaf features in the mcy work folders (the bsw Texel"
                    " leaves: texel-<feat>), e.g. feat-evscan with candidate features (mcy_leaves.py features"
                    " --feat-set)")
    ap.add_argument("--exclude", default="", help="regex: new feature columns (weight 0) to leave out, as hv_fit.py")
    ap.add_argument("--mcy-games", default="", help="K:i,j: train on the roots of the games with crc32 %% K in {i,j}")
    ap.add_argument("--start", default="", help="config of the start weights (mid.<name> = v); columns it lacks start"
                    " at their compiled value (new columns at 0); losses stay relative to the compiled eval")
    ap.add_argument("--free", default="", help="regex: only the weights whose name (or <name>.mid / .end) matches are"
                    " free, the others stay at the start (as hv_fit.py --free)")
    ap.add_argument("--htau", type=float, default=0.0, help="ridge of the free weights around the start (or the"
                    " compiled values), as a prior standard deviation in cp RMS of a weight's contribution (as"
                    " hv_fit.py --htau; 0 = none): weakly determined weights (rare or collinear features) stay near"
                    " the start")
    ap.add_argument("--lams", default="0,0.1,0.3,1,3,10")
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    sre = a.sources or None
    train = hd.load(hd.export_files(a.train), a.max_score, source_re=sre)
    vfiles = hd.export_files(a.val)
    h = len(vfiles) // 2
    sel = hd.load(vfiles[:h], a.max_score, source_re=sre, sources=train.sources)
    test = hd.load(vfiles[h:], a.max_score, source_re=sre, sources=train.sources)
    w0 = hd.read_weights(os.path.dirname(train.files[0]))
    if a.exclude:
        gone = [n for n in train.names if re.fullmatch(a.exclude, n)]
        if not gone or any(w0[n] != (0, 0) for n in gone):
            raise SystemExit(f"--exclude {a.exclude}: no column, or not only new columns (weight 0): {gone}")
        train, sel, test = (hf.drop_features(d, gone, w0) for d in (train, sel, test))
        say(f"excluded columns: {', '.join(gone)}")
    names = train.names
    new = [n for n in names if w0[n] == (0, 0)]
    if new:
        say(f"new columns (weight 0): {len(new)}: {', '.join(new)}")
    mt = Moves(a.mcy_train, names, a.mcy_games, a.mcy_index, a.feat)
    mv = Moves(a.mcy_val, names, index=a.mcy_val_index, feat=a.feat)
    tx = mcy_texel.Texel(a.mcy_val)
    TF = dict(np.load(os.path.join(a.mcy_val, "texel-" + a.feat, "features.npz")))
    tfn = [str(x) for x in TF["names"]]
    TF["feats"] = np.ascontiguousarray(TF["feats"][:, [tfn.index(n) for n in names]])
    say(f"benchmark train {train.n:,}, selection {sel.n:,}, test {test.n:,}; move choice: train {mt.n:,} roots"
        f" ({len(mt.m_root):,} moves), validation {mv.n:,} roots; bsw Texel {len(tx.res):,} leaves"
        f" ({time.time() - t0:.0f}s)")

    def tex_eval(dw: np.ndarray | None) -> np.ndarray:
        if dw is None:
            return TF["v0"]
        add = TF["feats"] @ dw.astype(np.float32)
        return TF["v0"] + TF["dmid"] * add[:, 0] + TF["dend"] * add[:, 1]

    # baseline: offset and k of the compiled eval, then the problem with free weights
    pb = hf.Problem(hf.SPECS["hce"], train, 0.0, 200.0, source_k=a.source_k)
    xb, _ = hf.fit(pb, pb.x0(), a.maxiter)
    base_test = pb.on(test).loss(xb)
    base_sel = pb.on(sel).loss(xb)
    prob = hf.Problem(hf.SPECS["hce-tuned"], train, 0.0, 200.0, source_k=a.source_k)
    x = prob.x0()
    x[:2] = xb[:2]
    nso = prob.size - prob.io
    if nso:
        x[prob.io:] = xb[-nso:]
    lt0 = prob.loss(x)
    v_c = mt.values(None)
    temp0 = mt.fit_temp(v_c, np.ones(mt.n, bool))
    lm0 = float(mt.ce_roots(v_c, temp0)[0].mean())
    jv0 = mv.judge(None)
    tl0 = float(tx.row_loss_e(tex_eval(None)).mean())
    say(f"compiled: Texel train {lt0:.6f} sel {base_sel:.6f} test {base_test:.6f}; move choice train CE {lm0:.4f}"
        f" (T {temp0:.1f}); bsw Texel {1000 * tl0:.4f}e-3; bsw "
        + ", ".join(f"{k} CE {c:.4f} agree {100 * g:.2f}%" for k, (c, g) in jv0.items()))
    xfull = np.concatenate([x, [math.log(temp0)]])
    bounds = [(None, None)] * len(xfull)
    bounds[1] = (xfull[1], xfull[1])
    nh = prob.nh
    wc = np.array([[w0[n][0], w0[n][1]] for n in names], dtype=np.float64)
    dstart = np.zeros((nh, 2))
    if a.start:
        cfg = read_cfg(a.start)
        for i, n in enumerate(names):
            for ph, pn in ((0, "mid"), (1, "end")):
                if f"{pn}.{n}" in cfg:
                    dstart[i, ph] = cfg[f"{pn}.{n}"] - wc[i, ph]
        xfull[2:2 + 2 * nh] = (dstart / prob.hscale).T.ravel()
        unknown = sorted(set(k.split(".", 1)[1] for k in cfg) - set(names))
        say(f"start: {a.start}: {int((dstart != 0).sum())} of {2 * nh} weights differ from the compiled"
            + (f"; config names without a column (ignored): {', '.join(unknown)}" if unknown else ""))
    if a.free:
        hfree = np.array([[bool(re.fullmatch(a.free, n) or re.fullmatch(a.free, f"{n}.{pn}"))
                           for pn in ("mid", "end")] for n in names])
        if not hfree.any():
            raise SystemExit(f"--free {a.free}: no weight matches")
        for j, fr in enumerate(hfree.T.ravel()):
            if not fr:
                bounds[2 + j] = (xfull[2 + j], xfull[2 + j])
        say(f"free weights: {int(hfree.sum())} of {2 * nh}: " + ", ".join(
            f"{n}.{pn}" for i, n in enumerate(names) for ph, pn in ((0, "mid"), (1, "end")) if hfree[i, ph]))

    def judge_row(lam: float, xx: np.ndarray, nit: int) -> tuple[dict, np.ndarray]:
        xt = xx[:-1]
        _, _, wh, _ = prob.split(xt)
        whr = np.round(wc + wh) - wc        # the rounded change, as the config gives it
        ltr = prob.loss(xt)
        lsel, ltest = prob.on(sel).loss(xt), prob.on(test).loss(xt)
        lmt = mt.loss_grad(wh, xx[-1])[0]
        jv = mv.judge(whr)
        tlr = float(tx.row_loss_e(tex_eval(whr)).mean())
        r = {"lam": lam, "it": nit, "T": math.exp(xx[-1]),
             "tex_train": 100 * (ltr / lt0 - 1), "tex_sel": 100 * (lsel / base_sel - 1),
             "tex_test": 100 * (ltest / base_test - 1), "mcy_train": 100 * (lmt / lm0 - 1),
             "bsw_tex": 100 * (tlr / tl0 - 1)}
        for k, (c, g) in jv.items():
            r[f"bsw_{k}"] = 100 * (c / jv0[k][0] - 1)
            r[f"agree_{k}"] = 100 * g
        return r, wh

    def row_text(r: dict) -> str:
        lab = "start" if r["lam"] < 0 else f"{r['lam']:g}"
        return (f"{lab:>6} {r['tex_test']:+9.3f} {r['tex_sel']:+8.3f} {r['bsw_tex']:+8.3f} {r['mcy_train']:+8.3f}"
                + "".join(f" {r[f'bsw_{k}']:+8.3f}" for k in jv0)
                + "".join(f" {r[f'agree_{k}']:8.2f}" for k in jv0))

    xs_h = xfull[2:2 + 2 * nh].copy()
    ridge = 1.0 / (train.n * (a.htau / 8) ** 2) if a.htau > 0 else 0.0
    if ridge:
        say(f"ridge: htau {a.htau:g} cp around the {'start' if a.start else 'compiled'} weights")
    rows = []
    if a.start:
        r, _ = judge_row(-1.0, xfull, 0)
        rows.append(r)
        say(f"start: Texel train {r['tex_train']:+.3f}% sel {r['tex_sel']:+.3f}% test {r['tex_test']:+.3f}%;"
            f" move choice train {r['mcy_train']:+.3f}%; bsw Texel {r['bsw_tex']:+.3f}%, "
            + ", ".join(f"{k} {r[f'bsw_{k}']:+.3f}% (agree {r[f'agree_{k}']:.2f}%)" for k in jv0))
    for lam in [float(s) for s in a.lams.split(",")]:
        def fun(xx: np.ndarray):
            xt = xx[:-1]
            ft, gt = prob.fun(xt)
            ft, gt = ft / hf.F_SCALE, gt / hf.F_SCALE
            f = ft / lt0
            g = np.zeros_like(xx)
            g[:-1] = gt / lt0
            if ridge:
                dh = xx[2:2 + 2 * nh] - xs_h
                f += ridge * float(np.dot(dh, dh))
                g[2:2 + 2 * nh] += 2 * ridge * dh
            if lam > 0:
                _, _, wh, _ = prob.split(xt)
                lm, gw, glt = mt.loss_grad(wh, xx[-1])
                f += lam * lm / lm0
                g[2:2 + 2 * nh] += lam / lm0 * (gw * prob.hscale).T.ravel()
                g[-1] = lam / lm0 * glt
            return OPT_SCALE * f, OPT_SCALE * g

        tl = time.time()
        res = minimize(fun, xfull, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": a.maxiter, "maxfun": 2 * a.maxiter, "ftol": 1e-12, "gtol": 1e-9})
        xfull = res.x
        r, wh = judge_row(lam, xfull, res.nit)
        rows.append(r)
        say(f"lam {lam:6.2f}: {res.nit:4d} it, T {r['T']:.1f}; Texel train {r['tex_train']:+.3f}%"
            f" sel {r['tex_sel']:+.3f}% test {r['tex_test']:+.3f}%; move choice train {r['mcy_train']:+.3f}%;"
            f" bsw Texel {r['bsw_tex']:+.3f}%, "
            + ", ".join(f"{k} {r[f'bsw_{k}']:+.3f}% (agree {r[f'agree_{k}']:.2f}%)" for k in jv0)
            + f"  ({time.time() - tl:.0f}s)")
        tag = f"{lam:g}"
        np.save(os.path.join(a.out, f"mcy-lam{tag}-dw.npy"), wh)
        with open(os.path.join(a.out, f"mcy-lam{tag}.cfg"), "w", newline="\n") as fo:
            fo.write(f"-- HCE weights refitted by mcy_fit.py: Texel ({a.train}) + {lam:g} x move choice"
                     f" ({a.mcy_train})\n")
            for ph, pname in ((0, "mid"), (1, "end")):
                for i, n in enumerate(names):
                    fo.write(f"{pname}.{n} = {round(w0[n][ph] + wh[i, ph])}\n")
        ws = wc + dstart
        say(f"    weights ({'start' if a.start else 'compiled'} -> fitted, changes of 8+ units or 25%+): " + ", ".join(
            f"{n}.{pn} {ws[i, ph]:.0f} -> {wc[i, ph] + wh[i, ph]:.0f}"
            for i, n in enumerate(names) for ph, pn in ((0, "mid"), (1, "end"))
            if abs(wh[i, ph] - dstart[i, ph]) >= max(8, 0.25 * abs(ws[i, ph]))))
    say()
    say("Summary (changes in % of the compiled eval's loss; negative = better):")
    say(f"{'lam':>6} {'Tex test':>9} {'Tex sel':>8} {'bsw Tex':>8} {'MCY tr':>8}"
        + "".join(f" {'bsw ' + k:>8}" for k in jv0) + "".join(f" {'agr ' + k:>8}" for k in jv0))
    for r in rows:
        say(row_text(r))
    with open(os.path.join(a.out, "report.txt"), "w", newline="\n") as fo:
        fo.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
