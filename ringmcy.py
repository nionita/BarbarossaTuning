"""Inputs of a move-choice fit (mcy_fit.py, BarbarossaTuning branch mcy) of the pure ring eval.

The HCE weights (ew*) are not part of the ring eval: their contribution is subtracted from the base value and their
columns removed (as hv_fit.py --drop); the rA* columns (excluded in the ring fits, weight 0) are removed too. So the
"compiled" eval of such a fit is the PST alone, the ring weights are new columns, the current ring weights a --start.

sub     roots of a mcy work folder whose game has crc32 % K == i (whole games), with their leaves:
        <out>/leaves/c<j>/chunk-<j>-filt.csv and <out>/<index> remapped (rows_per, m_row); texel.npz copied if there
feat    TuneSGD -X (HCE build) of every chunk folder of a leaf set, hv_feat.py ring, ring2, ring3, ring4 chained, then
        <out>/features.npz (v0, dmid, dend, feats, names) and weights.csv as mcy_leaves.py writes them, but pure ring
texel   a benchmark export (hv_feat.py output) -> the same files without ew* / rA* columns, eval reduced by the ew*
        contribution (--files n: only the first n files)
pst     the PST columns (hv_data.pst_entries: +-1 at type * 64 + square, owner's view, side to move +) of every leaf
        of a leaf set, in the row order of feat: <out>/pst.npz (indptr, cols, signs); checked against the rows of
        <out>/features.npz
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import zlib

sys.path.insert(0, r"C:\Learn\Tune\mcy-bt")
import env_dlls  # noqa: F401
import numpy as np
import pandas as pd

PY = sys.executable
HVF = r"C:\Users\Nicu\Documents\GitHub\BarbarossaTuning\hv_feat.py"
SETS = ["ring", "ring2", "ring3", "ring4"]
FIXED = ["fen", "score", "result", "eval", "phase", "scale", "m50", "dmid", "dend", "const",
         "eflat", "eend", "special", "spscore", "sknow"]


def keep_col(n: str) -> bool:
    return not (n.startswith("ew") or n.startswith("rA"))


def sub(a) -> None:
    ix = dict(np.load(os.path.join(a.src, a.index)))
    k, i = (int(x) for x in a.keep.split(":"))
    rk = np.array([zlib.crc32(str(g).encode()) % k == i for g in ix["r_game"]])
    mk = rk[ix["m_root"]]
    out = {n: v[rk] for n, v in ix.items() if n.startswith("r_")}
    for n, v in ix.items():
        if n.startswith("m_"):
            out[n] = v[mk]
    out["m_root"] = (np.cumsum(rk) - 1)[ix["m_root"][mk]]
    ch, row = out["m_chunk"], out["m_row"].copy()
    nch = len(ix["rows_per"])
    rows_per = np.zeros(nch, np.int64)
    for c in range(nch):
        sel = ch == c
        old = row[sel]
        uniq = np.unique(old)
        row[sel] = np.searchsorted(uniq, old)
        rows_per[c] = len(uniq)
        d = os.path.join(a.out, "leaves", f"c{c + 1}")
        os.makedirs(d, exist_ok=True)
        fn = f"chunk-{c + 1}-filt.csv"
        with open(os.path.join(a.src, "leaves", f"c{c + 1}", fn)) as fi:
            lines = fi.readlines()
        assert len(lines) == ix["rows_per"][c], (c, len(lines), ix["rows_per"][c])
        with open(os.path.join(d, fn), "w", newline="\n") as fo:
            fo.writelines(lines[j] for j in uniq)
    out["m_row"] = row
    out["rows_per"] = rows_per
    np.savez(os.path.join(a.out, a.index), **out)
    if os.path.exists(os.path.join(a.src, "texel.npz")):
        shutil.copy(os.path.join(a.src, "texel.npz"), a.out)
    print(f"roots {rk.sum()} of {len(rk)}, moves {mk.sum()}, leaves {rows_per.sum()}")


def run_all(cmds, workers):
    running = []
    for c in cmds:
        while len([p for p in running if p.poll() is None]) >= workers:
            time.sleep(0.3)
        running.append(subprocess.Popen(c, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    for p in running:
        _, err = p.communicate()
        if p.returncode:
            raise SystemExit(f"failed: {p.args}: {err.decode(errors='replace')[-800:]}")


def feat(a) -> None:
    t0 = time.time()
    subs = sorted((d for d in os.listdir(a.set) if d[0] == "c" and d[1:].isdigit()), key=lambda d: int(d[1:]))
    tmp = os.path.join(a.out, "exp")
    shutil.rmtree(tmp, ignore_errors=True)
    run_all([[a.exe, "-X", "-i", os.path.join(a.set, d), "-o", os.path.join(tmp, d)] for d in subs], a.workers)
    print(f"export {time.time() - t0:.0f} s", flush=True)
    prev = ""
    for s in SETS:
        run_all([[PY, HVF, "--set", s, "--src", os.path.join(tmp, d + prev), "--out", os.path.join(tmp, d + "-" + s),
                  "--workers", "1"] for d in subs], a.workers)
        if prev:
            for d in subs:
                shutil.rmtree(os.path.join(tmp, d + prev), ignore_errors=True)
        prev = "-" + s
        print(f"{s} {time.time() - t0:.0f} s", flush=True)
    w = pd.read_csv(os.path.join(tmp, subs[0] + prev, "weights.csv"))
    w0 = {r.name: (r.mid, r.end) for r in w.itertuples(index=False)}
    v0, dmid, dend, feats = [], [], [], []
    names = None
    for d in subs:
        src = os.path.join(tmp, d + prev)
        for f in sorted(x for x in os.listdir(os.path.join(a.set, d)) if x.endswith("-filt.csv")):
            x = pd.read_csv(os.path.join(src, f[:-4] + "-exp.csv"), engine="pyarrow")
            nm = [c for c in x.columns if c not in FIXED]
            if names is None:
                names = [n for n in nm if keep_col(n)]
            sp = (x["special"].to_numpy() == 1) if "special" in x else np.zeros(len(x), bool)
            e = x["eval"].to_numpy(np.float64)
            dm = x["dmid"].to_numpy(np.float64)
            de = x["dend"].to_numpy(np.float64)
            for n in nm:
                if n.startswith("ew"):
                    e -= x[n].to_numpy(np.float64) * (w0[n][0] * dm + w0[n][1] * de)
            if sp.any():
                e[sp] = x["spscore"].to_numpy(np.float64)[sp]
            v0.append(e)
            dmid.append(np.where(sp, 0.0, dm))
            dend.append(np.where(sp, 0.0, de))
            feats.append(x[names].to_numpy(np.float32))
    os.makedirs(a.out, exist_ok=True)
    w[w["name"].isin(names)].to_csv(os.path.join(a.out, "weights.csv"), index=False, lineterminator="\n")
    np.savez(os.path.join(a.out, "features.npz"), v0=np.concatenate(v0), dmid=np.concatenate(dmid),
             dend=np.concatenate(dend), feats=np.concatenate(feats), names=np.array(names))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{sum(len(v) for v in v0)} rows, {len(names)} features, {time.time() - t0:.0f} s")


def texel(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    w = pd.read_csv(os.path.join(a.src, "weights.csv"))
    w0 = {r.name: (r.mid, r.end) for r in w.itertuples(index=False)}
    files = sorted(f for f in os.listdir(a.src) if f.endswith("-exp.csv"))
    if a.files:
        files = files[:a.files]
    for f in files:
        x = pd.read_csv(os.path.join(a.src, f), engine="pyarrow")
        e = x["eval"].to_numpy(np.float64)
        for n in x.columns:
            if n.startswith("ew"):
                e -= x[n].to_numpy(np.float64) * (w0[n][0] * x["dmid"].to_numpy(np.float64)
                                                  + w0[n][1] * x["dend"].to_numpy(np.float64))
        x["eval"] = np.round(e, 4)
        x = x[[c for c in x.columns if c in FIXED or keep_col(c)]]
        x.to_csv(os.path.join(a.out, f), index=False, lineterminator="\n")
        print(f, len(x), flush=True)
    w[w["name"].map(keep_col)].to_csv(os.path.join(a.out, "weights.csv"), index=False, lineterminator="\n")


def pst(a) -> None:
    import hv_data as hd
    t0 = time.time()
    subs = sorted((d for d in os.listdir(a.set) if d[0] == "c" and d[1:].isdigit()), key=lambda d: int(d[1:]))
    fens = []
    for d in subs:
        for f in sorted(x for x in os.listdir(os.path.join(a.set, d)) if x.endswith("-filt.csv")):
            with open(os.path.join(a.set, d, f), encoding="utf-8") as fh:     # fen,score,result; no header
                fens += [line.split(",", 1)[0] for line in fh if line.strip()]
    n = len(np.load(os.path.join(a.out, "features.npz"))["v0"])
    if n != len(fens):
        raise SystemExit(f"{a.out}: features.npz has {n} rows, the leaf set {len(fens)}")
    indptr, cols, signs = hd.pst_entries(fens)
    np.savez(os.path.join(a.out, "pst.npz"), indptr=indptr, cols=cols, signs=signs)
    print(f"{len(fens)} rows, {len(cols)} entries, {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("sub")
    p.add_argument("--src", required=True)
    p.add_argument("--index", default="index-sf.npz")
    p.add_argument("--keep", required=True, help="K:i")
    p.add_argument("--out", required=True)
    p = s.add_parser("feat")
    p.add_argument("--set", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--exe", default=r"C:\astra\TuneSGD\TuneSGD-rel100.exe")
    p.add_argument("--workers", type=int, default=4)
    p = s.add_parser("texel")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--files", type=int, default=0)
    p = s.add_parser("pst")
    p.add_argument("--set", required=True, help="leaf set (folders c1, c2, ...)")
    p.add_argument("--out", required=True, help="the feature folder of the set (features.npz there)")
    a = ap.parse_args()
    {"sub": sub, "feat": feat, "texel": texel, "pst": pst}[a.cmd](a)


if __name__ == "__main__":
    main()
