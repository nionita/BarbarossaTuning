"""Move-choice yardstick (mcy): how well does an eval, compared over the leaves of all legal moves of a root, pick the
teacher's move?

Per root r with moves m and leaf values v_m (cp, root mover's view: the candidate's eval of the leaf of m, signed;
fixed values for moves without a leaf, see mcy_leaves.py) the loss is the cross entropy of the teacher's move under
a softmax over the moves, -log(exp(v_t / T) / sum_m exp(v_m / T)), with the temperature T (cp) fitted per candidate
(as k in the Texel yardstick). Reported per teacher kind (t1: Barbarossa's own move in play, t3: the opponent's
move): T, the mean cross entropy (CE) and the share of roots where the eval's best move is the teacher's (ties
count by share).

Pairs (--pairs csv: name,base,cand,elo,err,regime,note): CE of the candidate against the base on the same roots,
in % of the base CE (negative = the candidate picks the teacher's moves better), with a 95% interval from a
bootstrap over games (the roots of a game are not independent), and the Elo measured in play. Then the rank
correlation of the CE change with the Elo per regime.

Example:
    python mcy_eval.py --work C:\\Learn\\Tune\\mcy-data\\work --pairs pairs.csv --out report.txt
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import env_dlls  # noqa: F401  (before numpy)
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr

MATE = 20000.0


class Roots:
    def __init__(self, work: str, index: str = "index.npz"):
        ix = np.load(os.path.join(work, index))
        self.ix = ix
        self.r_kind = ix["r_kind"]
        self.r_game = ix["r_game"]
        self.r_npm = ix["r_npm"]
        self.m_root = ix["m_root"]
        self.n = len(self.r_kind)
        off = np.concatenate([[0], np.cumsum(ix["rows_per"])[:-1]])
        ch = ix["m_chunk"]
        self.has = ch >= 0
        self.grow = np.where(self.has, off[np.maximum(ch, 0)] + ix["m_row"], 0)
        self.sign = ix["m_sign"].astype(np.float64)
        self.fixed = ix["m_fixed"].astype(np.float64)
        self.teach = ix["m_teach"]
        self.capt = ix["m_capt"]
        self.starts = np.flatnonzero(np.r_[True, self.m_root[1:] != self.m_root[:-1]])
        assert len(self.starts) == self.n
        tpos = np.flatnonzero(self.teach)
        assert len(tpos) == self.n and np.all(self.m_root[tpos] == np.arange(self.n))
        self.tpos = tpos
        self.t_capt = self.capt[tpos]
        _, self.g_idx = np.unique(self.r_game, return_inverse=True)

    def values(self, ev: np.ndarray) -> np.ndarray:
        v = np.where(self.has, self.sign * ev[self.grow], self.fixed)
        return np.clip(v, -MATE, MATE)

    def ce_roots(self, v: np.ndarray, temp: float) -> np.ndarray:
        z = v / temp
        mx = np.maximum.reduceat(z, self.starts)
        s = np.add.reduceat(np.exp(z - mx[self.m_root]), self.starts)
        return mx + np.log(s) - z[self.tpos]

    def agree(self, v: np.ndarray) -> np.ndarray:
        mx = np.maximum.reduceat(v, self.starts)
        best = v >= mx[self.m_root] - 1e-9
        nbest = np.add.reduceat(best.astype(np.float64), self.starts)
        return best[self.tpos] / nbest


def fit_temp(R: Roots, v: np.ndarray, mask: np.ndarray) -> float:
    f = lambda lt: R.ce_roots(v, np.exp(lt))[mask].mean()     # noqa: E731
    r = minimize_scalar(f, bounds=(np.log(5.0), np.log(3000.0)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def boot_ci(g_idx: np.ndarray, d: np.ndarray, mask: np.ndarray, base_mean: float, B: int, rng
            ) -> tuple[float, float, float]:
    """Mean of d over the masked rows in % of base_mean, with a 95% interval from a bootstrap over games."""
    g = g_idx[mask]
    ng = g.max() + 1 if len(g) else 0
    sums = np.bincount(g, weights=d[mask], minlength=ng)
    cnts = np.bincount(g, minlength=ng).astype(np.float64)
    keep = cnts > 0
    sums, cnts = sums[keep], cnts[keep]
    est = sums.sum() / cnts.sum()
    k = len(sums)
    bs = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        bs[b] = (w * sums).sum() / (w * cnts).sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return 100 * est / base_mean, 100 * lo / base_mean, 100 * hi / base_mean


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--pairs", help="csv name,base,cand,elo,err,regime,note")
    ap.add_argument("--cands", nargs="*", default=[], help="candidates to report without pairs")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--texel", action="store_true", help="also the Texel loss of mcy_texel.py on the same games")
    ap.add_argument("--out")
    ap.add_argument("--index", default="index.npz", help="index file in --work (e.g. with kind sf, mcy_sf_teacher.py)")
    a = ap.parse_args()
    R = Roots(a.work, a.index)
    rng = np.random.default_rng(a.seed)
    pairs = []
    if a.pairs:
        with open(a.pairs) as fh:
            pairs = [r for r in csv.DictReader(fh) if not r["name"].startswith("#")]
    names = list(dict.fromkeys(a.cands + [x for p in pairs for x in (p["base"], p["cand"])]))
    lines: list[str] = []
    out = lines.append
    kinds = sorted(set(R.r_kind))
    strata = {"all": R.r_kind != "sf"}          # t1 and t3 (as in finding 72); Stockfish's roots repeat them
    for k in kinds:
        strata[k] = R.r_kind == k
    for k in kinds:
        strata[f"{k} quiet"] = (R.r_kind == k) & ~R.t_capt
        strata[f"{k} capture"] = (R.r_kind == k) & R.t_capt
        strata[f"{k} npm>=40"] = (R.r_kind == k) & (R.r_npm >= 40)
        strata[f"{k} npm<40"] = (R.r_kind == k) & (R.r_npm < 40)
    out(f"roots {R.n} ({', '.join(f'{k} {int(strata[k].sum())}' for k in kinds)}), games {R.g_idx.max() + 1},"
        f" moves {len(R.m_root)} ({len(R.m_root) / R.n:.1f} per root), teacher capture or promotion"
        f" {100 * R.t_capt.mean():.1f}%")
    out("")
    out(f"{'candidate':<16}" + "".join(f"{k + ' T':>9}{k + ' CE':>9}{k + ' agree':>10}" for k in kinds))
    ce = {}
    for nm in names:
        ev = np.load(os.path.join(a.work, "evals", f"{nm}.npy")).astype(np.float64)
        v = R.values(ev)
        row = f"{nm:<16}"
        cer = np.empty(R.n)
        for k in kinds:
            m = strata[k]
            t = fit_temp(R, v, m)
            c = R.ce_roots(v, t)
            cer[m] = c[m]
            row += f"{t:9.1f}{c[m].mean():9.4f}{100 * R.agree(v)[m].mean():9.2f}%"
        ce[nm] = cer
        out(row)
    tx = None
    if a.texel:
        import mcy_texel
        tx = mcy_texel.Texel(a.work)
        tloss = {nm: tx.row_loss(nm) for nm in names}
        out("")
        out(f"Texel on the same games: {len(tx.res)} leaves, {tx.g_idx.max() + 1} games; loss (x 1000) per candidate:"
            + "".join(f"  {nm} {1000 * tloss[nm].mean():.4f}" for nm in names))
    if pairs:
        out("")
        out("Pairs: loss change of the candidate in % of the base loss (95% by games; negative = better); Elo of the"
            " candidate in play")
        sel = kinds + ["all"] + [s for s in strata if " " in s]
        main_cols = kinds + ["all"] + (["texel"] if tx is not None else [])
        out(f"{'pair':<22}{'regime':<9}{'Elo':>14}  " + "".join(f"{s:>25}" for s in main_cols))
        res = []
        for p in pairs:
            b, c = ce[p["base"]], ce[p["cand"]]
            d = c - b
            cols = {}
            for s in sel:
                m = strata[s]
                cols[s] = boot_ci(R.g_idx, d, m, b[m].mean(), a.boot, rng)
            if tx is not None:
                tb, tc = tloss[p["base"]], tloss[p["cand"]]
                allr = np.ones(len(tb), bool)
                cols["texel"] = boot_ci(tx.g_idx, tc - tb, allr, tb.mean(), a.boot, rng)
            res.append((p, cols))
            elo = float(p["elo"]) if p["elo"] not in ("", "nan") else float("nan")
            out(f"{p['name']:<22}{p['regime']:<9}{elo:>+7.1f} +-{float(p['err'] or 0):4.1f}  "
                + "".join(f"{cols[s][0]:>+9.3f} [{cols[s][1]:+.3f},{cols[s][2]:+.3f}]" for s in main_cols))
        out("")
        out("Strata (CE change %, 95%):")
        for p, cols in res:
            out(f"  {p['name']:<20}" + "  ".join(f"{s} {cols[s][0]:+.3f} [{cols[s][1]:+.3f},{cols[s][2]:+.3f}]"
                                                 for s in sel[len(kinds) + 1:]))
        out("")
        out("Agreement with play (negative correlation = the yardstick ranks like play; signs on the clear pairs,"
            " |Elo| > err: a loss change of the other sign than the Elo):")
        played = [(p, cols) for p, cols in res if p["elo"] not in ("", "nan") and p["regime"] not in ("id", "derived")]
        regs = sorted(set(p["regime"] for p, _ in played))
        for reg in regs + ["pooled"]:
            sub = played if reg == "pooled" else [(p, cols) for p, cols in played if p["regime"] == reg]
            if len(sub) < 3:
                continue
            elo = np.array([float(p["elo"]) for p, _ in sub])
            clear = [abs(float(p["elo"])) > float(p["err"]) for p, _ in sub]
            for s in main_cols:
                x = np.array([cols[s][0] for _, cols in sub])
                rs = spearmanr(x, elo)[0]
                rp = pearsonr(x, elo)[0] if reg != "pooled" else float("nan")
                signs = sum(1 for (xx, ee, cl) in zip(x, elo, clear) if cl and np.sign(xx) == -np.sign(ee))
                out(f"  {reg:<9}{s:<6} n {len(sub):2d}  Spearman {rs:+.2f}  Pearson {rp:+.2f}"
                    f"  signs right {signs} of {sum(clear)}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w", newline="\n") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
