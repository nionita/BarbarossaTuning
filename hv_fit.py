"""How much does the HCE miss? Fit additive models on top of the exported HCE eval (TuneSGD -X).

Models (each with a free constant offset c and a free sigmoid scale k, fitted on the training data;
with free HCE weights k stays at the baseline value, as eval scale and k are degenerate there):
    hce          the HCE eval as it is                                    (baseline)
    gen3         the score column of the data (gen3 static eval)          (ceiling)
    hce+pst      HCE + antisymmetric PST, 2 x 384 weights, ridge          (piece placement only)
    hce-tuned    HCE with its 92 weights refitted (exact: eval is linear in the weights)
    hce-tuned+pst    both together
Loss as TuneSGD -L 5: mean (t - sigmoid(e / k))^2 with t = (1 - q) * result / 2 + q * sigmoid(score / kq),
records with |score| > --max-score dropped. q can be given per source (--q-src, e.g. a blend for off-policy files
with search labels, 0 for the on-policy benchmark in the same fit), and the validation target can have its own
q (--val-q, e.g. 0: judged on the game results alone). The ridge prior of the PST weights is given as a standard
deviation tau in cp, lambda = sigma^2 / (N * (8 * tau)^2) with sigma^2 = baseline loss; tau is chosen on
the selection part of the validation data, the test part is only used for the report.
Validation: the files of --val are split, first half selection, second half test (one file: by rows).

Groups (--groups 'NAME=REGEX;...', with --sources): selection and test loss of every model per group of sources
(the sources whose name matches the regex), and the test loss per group relative to hce: a change that helps one
kind of data (e.g. games against stronger engines) and not the others shows there, not in the total.

Output in --out: report.txt (also printed), results.json, pst-<model>.csv, hce-tuned.cfg (TuneSGD
config with the refitted HCE weights).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, replace

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import hv_data as hd

W_SCALE = 64.0      # optimizer units of the weights: 64 / 8 = 8 cp
C_SCALE = 10.0      # optimizer units of the offset: 10 cp
K_REF = 200.0       # u = exp(rho) / K_REF
F_SCALE = 1000.0    # objective scale for the optimizer
ALL_MODELS = ["hce", "gen3", "hce+pst", "hce-tuned", "hce-tuned+pst"]


@dataclass(frozen=True)
class Spec:
    name: str
    base: str           # "eval" or "score"
    hce: bool           # free HCE weight deltas (2 x 46)
    pst: bool           # PST weights (2 x 384)


SPECS = {
    "hce": Spec("hce", "eval", False, False),
    "gen3": Spec("gen3", "score", False, False),
    "hce+pst": Spec("hce+pst", "eval", False, True),
    "hce-tuned": Spec("hce-tuned", "eval", True, False),
    "hce-tuned+pst": Spec("hce-tuned+pst", "eval", True, True),
}


class Problem:
    """Loss and gradient of one model on one data set."""

    def __init__(self, spec: Spec, d: hd.Data, q: float, kq: float, hscale: np.ndarray | None = None,
                 source_k: bool = False, sweights: np.ndarray | None = None, qsrc: np.ndarray | None = None):
        self.spec = spec
        # weight of every source in the loss (training only; None = all 1): the loss is the weighted mean
        self.sweights = sweights
        self.w = None if sweights is None else sweights[d.src]
        self.wsum = d.n if self.w is None else float(self.w.sum())
        self.d = d
        self.q = q
        self.kq = kq
        self.base = d.eval if spec.base == "eval" else d.score
        # q of every source (--q-src; None = q for all)
        self.qsrc = qsrc
        self.target = d.result / 2.0
        if qsrc is not None:
            qr = qsrc[d.src]
            self.target = (1 - qr) * self.target + qr * expit(d.score / kq)
        elif q > 0:
            self.target = (1 - q) * self.target + q * expit(d.score / kq)
        self.nh = len(d.names) if spec.hce else 0
        # free HCE weights (nh x 2, mid / end); the others stay at their compiled values (--free)
        self.hfree = None
        self.np_ = hd.N_PST if spec.pst else 0
        # per source (other than the first): an offset, and with source_k a factor of k (exp of a log)
        self.source_k = source_k
        self.ns = len(d.sources)
        self.io = 2 + 2 * self.nh + 2 * self.np_
        self.size = self.io + (self.ns - 1) * (2 if source_k else 1)
        self.lam = 0.0
        self.lamh = 0.0     # ridge of the free HCE weight deltas, in optimizer units (--htau)
        # Optimizer units of the HCE weights: one unit changes the eval by 8 cp RMS (the features have
        # very different magnitudes, a common unit makes the problem badly conditioned)
        self.hscale = hscale
        if self.nh and hscale is None:
            f2 = d.feats * d.feats
            rms = np.sqrt(np.column_stack([f2.T @ (d.dmid * d.dmid), f2.T @ (d.dend * d.dend)]) / d.n)
            self.hscale = np.where(rms > 1e-9, 8.0 / np.maximum(rms, 1e-9), W_SCALE)

    def on(self, d: hd.Data, q: float | None = None) -> "Problem":
        """The same model (and parameter units) on other data (with the same sources), unweighted; with q given
        the target uses this q for all records (--val-q), otherwise the q (or the q per source) of this one."""
        if d.sources != self.d.sources:
            raise ValueError(f"sources {d.sources} differ from {self.d.sources}")
        if q is None:
            p = Problem(self.spec, d, self.q, self.kq, self.hscale, self.source_k, qsrc=self.qsrc)
        else:
            p = Problem(self.spec, d, q, self.kq, self.hscale, self.source_k)
        p.hfree = self.hfree
        return p

    def split(self, x: np.ndarray):
        c = C_SCALE * x[0]
        u = math.exp(x[1]) / K_REF
        i = 2
        wh = x[i:i + 2 * self.nh].reshape(2, self.nh).T * self.hscale if self.nh else None
        i += 2 * self.nh
        wp = x[i:i + 2 * self.np_].reshape(2, self.np_).T * W_SCALE if self.np_ else None
        return c, u, wh, wp

    def sources(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offset (cp, added to c) and log factor of u of every source; 0 for the first."""
        co = np.zeros(self.ns)
        ro = np.zeros(self.ns)
        m = self.ns - 1
        if m:
            co[1:] = C_SCALE * x[self.io:self.io + m]
            if self.source_k:
                ro[1:] = x[self.io + m:self.io + 2 * m]
        return co, ro

    def evals(self, x: np.ndarray) -> np.ndarray:
        d = self.d
        c, u, wh, wp = self.split(x)
        add = np.zeros((d.n, 2), dtype=np.float32)
        if wh is not None:
            add += d.feats @ wh.astype(np.float32)
        if wp is not None:
            add += d.pst @ wp.astype(np.float32)
        co, _ = self.sources(x)
        return self.base + c + co[d.src] + d.dmid * add[:, 0] + d.dend * add[:, 1]

    def scales(self, x: np.ndarray) -> np.ndarray:
        """u = 1 / k of every record."""
        _, u, _, _ = self.split(x)
        _, ro = self.sources(x)
        return u * np.exp(ro)[self.d.src]

    def losses(self, x: np.ndarray) -> np.ndarray:
        """Squared error of every record (unweighted)."""
        r = self.target - expit(self.scales(x) * self.evals(x))
        return r * r

    def loss(self, x: np.ndarray) -> float:
        r = self.target - expit(self.scales(x) * self.evals(x))
        if self.w is None:
            return float(np.mean(r * r))
        return float(np.dot(self.w, r * r) / self.wsum)

    def fun(self, x: np.ndarray):
        d = self.d
        c, u, wh, wp = self.split(x)
        e = self.evals(x)
        ur = self.scales(x)
        s = expit(ur * e)
        r = self.target - s
        if self.w is None:
            f = float(np.mean(r * r))
            gz = -2.0 * r * s * (1 - s) / d.n    # dL / d(u e)
        else:
            f = float(np.dot(self.w, r * r) / self.wsum)
            gz = -2.0 * r * s * (1 - s) * self.w / self.wsum
        ge = gz * ur                             # dL / de
        grad = np.zeros_like(x)
        grad[0] = C_SCALE * ge.sum()
        gr = gz * ur * e                         # dL / d log u
        grad[1] = float(gr.sum())
        m = self.ns - 1
        if m:
            grad[self.io:self.io + m] = C_SCALE * np.bincount(d.src, weights=ge, minlength=self.ns)[1:]
            if self.source_k:
                grad[self.io + m:self.io + 2 * m] = np.bincount(d.src, weights=gr, minlength=self.ns)[1:]
        G = np.column_stack([ge * d.dmid, ge * d.dend]).astype(np.float32)
        i = 2
        if wh is not None:
            gh = (d.feats.T @ G).astype(np.float64)        # nh x 2
            grad[i:i + 2 * self.nh] = (gh * self.hscale).T.ravel()
            if self.lamh:
                xh = x[i:i + 2 * self.nh]
                f += self.lamh * float(np.dot(xh, xh))
                grad[i:i + 2 * self.nh] += 2 * self.lamh * xh
            i += 2 * self.nh
        if wp is not None:
            gp = np.asarray(d.pst.T @ G, dtype=np.float64)  # 384 x 2
            gp += 2 * self.lam * wp
            f += self.lam * float(np.sum(wp * wp))
            grad[i:i + 2 * self.np_] = W_SCALE * gp.T.ravel()
        return F_SCALE * f, F_SCALE * grad

    def x0(self) -> np.ndarray:
        x = np.zeros(self.size)
        return x


def fit(prob: Problem, x0: np.ndarray, maxiter: int) -> tuple[np.ndarray, int]:
    # With free HCE weights the scale of the eval and k are (almost) degenerate: k stays at x0
    bounds = None
    if prob.spec.hce:
        bounds = [(None, None)] * len(x0)
        bounds[1] = (x0[1], x0[1])
        if prob.hfree is not None:
            for j, free in enumerate(prob.hfree.T.ravel()):
                if not free:
                    bounds[2 + j] = (0.0, 0.0)
    res = minimize(prob.fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": 1e-11, "gtol": 1e-8})
    return res.x, res.nit


def take(d: hd.Data, idx: np.ndarray) -> hd.Data:
    return replace(d, score=d.score[idx], result=d.result[idx], eval=d.eval[idx], phase=d.phase[idx],
                   scale=d.scale[idx], m50=d.m50[idx], dmid=d.dmid[idx], dend=d.dend[idx],
                   const=d.const[idx], feats=d.feats[idx], pst=d.pst[idx], src=d.src[idx])


def drop_features(d: hd.Data, names: list[str], w0: dict[str, tuple[int, int]]) -> hd.Data:
    """The data without the given features: their contribution with the start weights w0 is subtracted from
    the eval (eval ~ sum_i f_i (wmid_i dmid + wend_i dend) + const), the columns are removed."""
    idx = [d.names.index(n) for n in names]
    contrib = np.zeros(d.n)
    for i, n in zip(idx, names):
        contrib += d.feats[:, i] * (w0[n][0] * d.dmid + w0[n][1] * d.dend)
    keep = [i for i in range(len(d.names)) if i not in idx]
    return replace(d, names=[d.names[i] for i in keep], feats=d.feats[:, keep], eval=d.eval - contrib)


def sq_name(s: int) -> str:
    return "abcdefgh"[s % 8] + str(s // 8 + 1)


def pst_boards(wp: np.ndarray, used: np.ndarray) -> list[str]:
    """PST as 8 x 8 boards in cp (owner's view, rank 8 on top), mid and end side by side."""
    out = []
    for t, pn in enumerate(hd.PIECE_NAMES):
        out.append(f"  {pn}  mid (cp){' ' * 34}end (cp)")
        for rank in range(7, -1, -1):
            cells = []
            for ph in (0, 1):
                row = []
                for f in range(8):
                    j = t * 64 + rank * 8 + f
                    row.append(f"{wp[j, ph] / 8:5.0f}" if used[j] else "    .")
                cells.append("".join(row))
            out.append(f"  {rank + 1} {cells[0]}    {cells[1]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="directory (or file) with the training export")
    ap.add_argument("--val", required=True, help="directory (or file) with the validation export")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", default=",".join(ALL_MODELS), help="comma separated, of: " + ",".join(ALL_MODELS))
    ap.add_argument("--tau", default="2.5,5,10,20,40",
                    help="PST prior standard deviations in cp to try (0 = no ridge)")
    ap.add_argument("-q", type=float, default=0.0, help="weight of the score in the target (default 0)")
    ap.add_argument("--kq", type=float, default=200.0, help="sigmoid scale of the score in the target (q > 0)")
    ap.add_argument("--q-src", action="append", default=[], metavar="REGEX=Q",
                    help="with --sources: q of the sources whose name matches REGEX (repeatable, the first matching "
                         "rule counts; other sources keep -q), e.g. --q-src '^c300=0.5' with -q 0: the off-policy "
                         "files with the blend, the benchmark sources with the result alone")
    ap.add_argument("--val-q", type=float, default=None,
                    help="q of the validation target (selection, used for tau, and test) for all sources; default: "
                         "as the training (-q and --q-src); --val-q 0 judges on game results alone")
    ap.add_argument("--max-score", type=float, default=2000, help="drop records with |score| above (0 = keep all)")
    ap.add_argument("--max-train", type=int, default=0, help="use only so many training records (0 = all)")
    ap.add_argument("--maxiter", type=int, default=3000, help="L-BFGS iterations per fit")
    ap.add_argument("--sources", default="",
                    help="regex with one group on the export file names: the source of the records (e.g. "
                         "'^([^-]+)-' for r3-tr-01-filt-exp.csv -> r3); every source gets its own offset c")
    ap.add_argument("--source-k", action="store_true",
                    help="with --sources: also a k per source (relative to the first source)")
    ap.add_argument("--drop", default="",
                    help="comma separated HCE weight names to remove: their contribution (compiled weights) is taken "
                         "out of the eval and they are written with weight 0 to the configs")
    ap.add_argument("--exclude", default="",
                    help="regex: feature columns (new ones, weight 0 in weights.csv) to leave out entirely, e.g. "
                         "to fit one set of a combined export (hv_feat.py --set evscan)")
    ap.add_argument("--htau", default="",
                    help="ridge of the free HCE weights (deltas from the compiled values, new features from 0) as "
                         "prior standard deviations in cp RMS of their contribution, e.g. '0.5,1,2,4,0' (0 = none): "
                         "hce-tuned runs the path from strong to weak, warm started, chosen on the selection part; "
                         "the PST models use the chosen value")
    ap.add_argument("--row-losses", action="store_true",
                    help="write the per row test losses of every model (test-losses-<model>.npy, file order) for "
                         "intervals by game blocks (hv_rows_ci.py)")
    ap.add_argument("--free", default="",
                    help="regex: with free HCE weights only the weights whose name matches are free, the others stay "
                         "at their compiled values; 'NAME.mid' / 'NAME.end' are matched too (e.g. 't_.*[.]end')")
    ap.add_argument("--groups", default="",
                    help="with --sources: groups of sources for the loss report, 'NAME=REGEX;...' (e.g. "
                         "'self=^so;strong=^um')")
    ap.add_argument("--weight", default="",
                    help="with --sources: loss weights of sources, 'REGEX=FACTOR;...' (e.g. '^u[gbcr]=5'), training "
                         "only (selection and test unweighted)")
    args = ap.parse_args()

    models = [m for m in args.models.split(",") if m]
    for m in models:
        if m not in SPECS:
            print(f"Unknown model {m}", file=sys.stderr)
            return 2
    # the baseline comes first: it gives the start (and for free HCE weights the fixed) c and k
    models = ["hce"] + [m for m in models if m != "hce"]
    taus = [float(t) for t in args.tau.split(",")]
    htaus = [float(t) for t in args.htau.split(",") if t]
    htau_best = None
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    sre = args.sources or None
    train = hd.load(hd.export_files(args.train), args.max_score, source_re=sre)
    if 0 < args.max_train < train.n:
        train = take(train, np.arange(args.max_train))
    vfiles = hd.export_files(args.val)
    srcs = train.sources
    if len(vfiles) > 1:
        h = len(vfiles) // 2
        sel = hd.load(vfiles[:h], args.max_score, source_re=sre, sources=srcs)
        test = hd.load(vfiles[h:], args.max_score, source_re=sre, sources=srcs)
    else:
        v = hd.load(vfiles, args.max_score, source_re=sre, sources=srcs)
        sel, test = take(v, np.arange(0, v.n, 2)), take(v, np.arange(1, v.n, 2))
    if args.exclude:
        gone = [n for n in train.names if re.fullmatch(args.exclude, n)]
        if not gone:
            raise SystemExit(f"--exclude {args.exclude}: no column matches")
        w0x = hd.read_weights(os.path.dirname(train.files[0]))
        if any(w0x[n] != (0, 0) for n in gone):
            raise SystemExit(f"--exclude: only columns with weight 0 (new features), not {gone}")
        train, sel, test = (drop_features(d, gone, w0x) for d in (train, sel, test))
        say(f"excluded columns: {', '.join(gone)}")
    dropped = [n for n in args.drop.split(",") if n]
    if dropped:
        w0d = hd.read_weights(os.path.dirname(train.files[0]))
        train, sel, test = (drop_features(d, dropped, w0d) for d in (train, sel, test))
        say(f"dropped features (contribution removed from the eval): {', '.join(dropped)}")
    used = hd.pst_used(train)
    say(f"train {train.n:,} records ({len(train.files)} files), selection {sel.n:,}, test {test.n:,}; "
        f"q = {args.q}, max score {args.max_score}; PST columns used {int(used.sum())} / {hd.N_PST} "
        f"({time.time() - t0:.0f}s)")
    if len(srcs) > 1:
        cnt = np.bincount(train.src, minlength=len(srcs))
        say(f"sources ({'offset and k' if args.source_k else 'offset'} each): "
            + ", ".join(f"{s} {c:,}" for s, c in zip(srcs, cnt)))

    qsrc = None
    if args.q_src:
        if not args.sources:
            raise SystemExit("--q-src needs --sources")
        qsrc = np.full(len(srcs), args.q)
        hit_any = np.zeros(len(srcs), dtype=bool)
        for item in args.q_src:
            pat, _, qv = item.rpartition("=")
            hit = np.array([bool(re.search(pat, s)) for s in srcs]) & ~hit_any
            if not any(re.search(pat, s) for s in srcs):
                raise SystemExit(f"--q-src {item}: no source matches")
            qsrc[hit] = float(qv)
            hit_any |= hit
        say("q per source: " + ", ".join(f"{s} {q:g}" for s, q in zip(srcs, qsrc)))
    if args.val_q is not None:
        say(f"validation target: q = {args.val_q} for all sources")

    sweights = None
    if args.weight:
        sweights = np.ones(len(srcs))
        for item in args.weight.split(";"):
            pat, _, fac = item.rpartition("=")
            hit = [j for j, s in enumerate(srcs) if re.search(pat, s)]
            if not hit:
                raise SystemExit(f"--weight {item}: no source matches")
            sweights[hit] = float(fac)
        cnt = np.bincount(train.src, minlength=len(srcs))
        share = cnt * sweights / float(np.dot(cnt, sweights))
        say("source weights (share of the training loss): "
            + ", ".join(f"{s} x{w:g} ({100 * sh:.1f}%)" for s, w, sh in zip(srcs, sweights, share)))

    groups: list[tuple[str, np.ndarray]] = []
    if args.groups:
        for item in args.groups.split(";"):
            gname, _, pat = item.partition("=")
            hit = np.array([bool(re.search(pat, s)) for s in srcs])
            if not hit.any():
                raise SystemExit(f"--groups {item}: no source matches")
            groups.append((gname, hit))
        say("groups: " + "; ".join(f"{g} = {', '.join(s for s, h in zip(srcs, hit) if h)} "
                                   f"(sel {int(hit[sel.src].sum()):,}, test {int(hit[test.src].sum()):,})"
                                   for g, hit in groups))

    def problem(spec: Spec) -> Problem:
        p = Problem(spec, train, args.q, args.kq, source_k=args.source_k, sweights=sweights, qsrc=qsrc)
        if args.free and p.nh:
            p.hfree = np.array([[bool(re.fullmatch(args.free, n) or re.fullmatch(args.free, f"{n}.{ph}"))
                                 for ph in ("mid", "end")] for n in train.names])
        return p

    results: dict[str, dict] = {}
    xs: dict[str, np.ndarray] = {}

    def evaluate(name: str, prob: Problem, x: np.ndarray, extra: dict) -> None:
        _, u, _, _ = prob.split(x)
        r = {"train": prob.loss(x),
             "sel": prob.on(sel, args.val_q).loss(x),
             "test": prob.on(test, args.val_q).loss(x),
             "k": 1 / u, "c": C_SCALE * x[0]}
        r.update(extra)
        co, ro = prob.sources(x)
        if prob.ns > 1:
            r["sources"] = {s: {"c": r["c"] + float(co[j]), "k": r["k"] / math.exp(ro[j])}
                            for j, s in enumerate(prob.d.sources)}
        if groups:
            ls, lt = prob.on(sel, args.val_q).losses(x), prob.on(test, args.val_q).losses(x)
            r["groups"] = {}
            for g, hit in groups:
                ms, mt = hit[sel.src], hit[test.src]
                r["groups"][g] = {"sel": float(ls[ms].mean()) if ms.any() else float("nan"),
                                  "test": float(lt[mt].mean()) if mt.any() else float("nan")}
        results[name] = r
        xs[name] = x
        if args.row_losses:
            np.save(os.path.join(args.out, f"test-losses-{name}.npy"),
                    prob.on(test, args.val_q).losses(x).astype(np.float32))
        say(f"{name:14s} train {r['train']:.6f}  sel {r['sel']:.6f}  test {r['test']:.6f}  "
            f"k {r['k']:6.1f}  c {r['c']:6.1f}  " + "  ".join(f"{k} {v}" for k, v in extra.items())
            + f"  ({time.time() - t0:.0f}s)")
        if prob.ns > 1:
            say("    per source: " + ", ".join(f"{s} c {v['c']:.1f} k {v['k']:.1f}"
                                               for s, v in r["sources"].items()))
        if groups:
            say("    per group (sel / test): " + ", ".join(f"{g} {v['sel']:.6f} / {v['test']:.6f}"
                                                         for g, v in r["groups"].items()))

    sigma2 = None
    for m in models:
        spec = SPECS[m]
        prob = problem(spec)
        x0 = prob.x0()
        # warm start from the fitted c, k (and source offsets) of the baseline
        if "hce" in xs and spec.base == "eval":
            x0[:2] = xs["hce"][:2]
            nso = prob.size - prob.io
            if nso:
                x0[prob.io:] = xs["hce"][-nso:]
        if sigma2 is None and m != "hce":
            sigma2 = problem(SPECS["hce"]).loss(np.concatenate([x0[:2], x0[prob.io:]]))
        if not spec.pst:
            if spec.hce and htaus:
                # ridge path of the HCE weights, as the PST path below
                hbest = None
                x = x0
                for ht in sorted(htaus, key=lambda t: t if t > 0 else math.inf):
                    prob.lamh = sigma2 / (train.n * (ht / 8) ** 2) if ht > 0 else 0.0
                    x, nit = fit(prob, x, args.maxiter)
                    lsel = prob.on(sel, args.val_q).loss(x)
                    say(f"  {m} htau {ht:5.2f} cp: train {prob.loss(x):.6f}  sel {lsel:.6f}  "
                        f"test {prob.on(test, args.val_q).loss(x):.6f}  ({nit} it, {time.time() - t0:.0f}s)")
                    if hbest is None or lsel < hbest[0]:
                        hbest = (lsel, ht, x.copy(), nit)
                htau_best = hbest[1]
                evaluate(m, prob, hbest[2], {"htau": hbest[1], "iter": hbest[3]})
                continue
            x, nit = fit(prob, x0, args.maxiter)
            evaluate(m, prob, x, {"iter": nit})
            if m == "hce":
                sigma2 = results[m]["train"]
            continue
        if spec.hce and htaus:
            hb = htau_best if htau_best is not None else min(t for t in htaus if t > 0)
            prob.lamh = sigma2 / (train.n * (hb / 8) ** 2) if hb > 0 else 0.0
            say(f"  {m}: HCE ridge htau {hb} cp")
        # ridge path from strong to weak prior, warm started, tau chosen on the selection part
        best = None
        x = x0
        for tau in sorted(taus, key=lambda t: t if t > 0 else math.inf):
            prob.lam = sigma2 / (train.n * (8 * tau) ** 2) if tau > 0 else 0.0
            x, nit = fit(prob, x, args.maxiter)
            lsel = prob.on(sel, args.val_q).loss(x)
            say(f"  {m} tau {tau:5.1f} cp: train {prob.loss(x):.6f}  sel {lsel:.6f}  ({nit} it, "
                f"{time.time() - t0:.0f}s)")
            if best is None or lsel < best[0]:
                best = (lsel, tau, x.copy(), nit)
        prob.lam = 0.0
        evaluate(m, prob, best[2], {"tau": best[1], "iter": best[3]})

    # summary relative to the baseline, gap to the ceiling
    if "hce" in results:
        say()
        say("Test loss relative to hce (negative = better); gap closed = part of the hce -> gen3 gap")
        base = results["hce"]["test"]
        gap = base - results["gen3"]["test"] if "gen3" in results else None
        for m, r in results.items():
            rel = 100 * (r["test"] - base) / base
            closed = f"  gap closed {100 * (base - r['test']) / gap:5.1f}%" if gap and m != "hce" else ""
            over = 100 * (r["test"] - r["train"]) / r["train"]
            say(f"  {m:14s} {rel:+7.3f}%{closed}   (test - train {over:+.3f}%)")
        if groups:
            say()
            say("Per group, relative to hce (negative = better): selection / test")
            for m, r in results.items():
                say(f"  {m:14s} " + "  ".join(
                    f"{g} {100 * (v['sel'] / results['hce']['groups'][g]['sel'] - 1):+.3f}% / "
                    f"{100 * (v['test'] / results['hce']['groups'][g]['test'] - 1):+.3f}%"
                    for g, v in r["groups"].items()))

    # PST and refitted HCE weights
    counts = np.asarray(abs(train.pst).sum(axis=0)).ravel()
    for m in models:
        if m not in xs:
            continue
        prob = problem(SPECS[m])
        _, _, wh, wp = prob.split(xs[m])
        if wp is not None:
            say()
            say(f"PST of {m} (cp, owner's view), occurrence weighted mean per piece (material shift):")
            for t, pn in enumerate(hd.PIECE_NAMES):
                sl = slice(t * 64, t * 64 + 64)
                w = counts[sl]
                means = [float(np.dot(w, wp[sl, ph]) / max(w.sum(), 1) / 8) for ph in (0, 1)]
                say(f"  {pn}: mid {means[0]:7.1f}  end {means[1]:7.1f}")
            for s in pst_boards(wp, used):
                say(s)
            with open(os.path.join(args.out, f"pst-{m}.csv"), "w", newline="\n") as fo:
                fo.write("piece,square,name,count,mid,end\n")
                for j in range(hd.N_PST):
                    fo.write(f"{hd.PIECE_NAMES[j // 64]},{j % 64},{sq_name(j % 64)},{int(counts[j])},"
                             f"{wp[j, 0]:.2f},{wp[j, 1]:.2f}\n")
        if wh is not None:
            w0 = hd.read_weights(os.path.dirname(train.files[0]))
            say()
            say(f"HCE weights of {m} (compiled -> refitted):")
            with open(os.path.join(args.out, f"{m}.cfg"), "w", newline="\n") as fo:
                fo.write(f"-- HCE weights refitted by hv_fit.py ({m}) on {args.train}\n")
                for ph, pname in ((0, "mid"), (1, "end")):
                    for i, n in enumerate(train.names):
                        old = w0[n][ph]
                        new = old + wh[i, ph]
                        fo.write(f"{pname}.{n} = {round(new)}\n")
                    for n in dropped:
                        fo.write(f"{pname}.{n} = 0\n")
                for i, n in enumerate(train.names):
                    say(f"  {n:18s} mid {w0[n][0]:5d} -> {w0[n][0] + wh[i, 0]:7.1f}   "
                        f"end {w0[n][1]:5d} -> {w0[n][1] + wh[i, 1]:7.1f}")

    with open(os.path.join(args.out, "results.json"), "w", newline="\n") as fo:
        json.dump({"args": vars(args), "results": results}, fo, indent=2)
    with open(os.path.join(args.out, "report.txt"), "w", newline="\n") as fo:
        fo.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
