"""Learning curve of the move-choice + Texel fit: held-out numbers per subset, weight noise between disjoint subsets."""
import os
import re
import sys

sys.path.insert(0, r"C:\Learn\Tune\mcy-bt")
import env_dlls  # noqa: F401
import numpy as np
import csv

names = [r["name"] for r in csv.DictReader(open(r"C:\Learn\Tune\mcy-data\train\feat\weights.csv"))]

D = sys.argv[1] if len(sys.argv) > 1 else r"C:\Learn\Tune\mcy-data\lc"
runs = [("q0", "1/4"), ("q2", "1/4'"), ("h01", "1/2"), ("h23", "1/2'"), ("all", "all")]
lams = ["0.3", "1"]
pat = re.compile(r"^\s*([\d.]+)\s+([+-][\d.]+)\s+([+-][\d.]+)\s+([+-][\d.]+)\s+([+-][\d.]+)\s+([+-][\d.]+)\s+([+-][\d.]+)"
                 r"\s+([\d.]+)\s+([\d.]+)")
print(f"{'roots':6} {'lam':>4} {'Tex test':>9} {'bsw Tex':>8} {'MCY tr':>8} {'bsw t1':>8} {'bsw t3':>8} {'agr t1':>7}"
      f" {'agr t3':>7}")
for r, lab in runs:
    fn = os.path.join(D, r, "report.txt")
    if not os.path.exists(fn):
        print(f"{lab:6} missing")
        continue
    for line in open(fn):
        m = pat.match(line)
        if m and m.group(1) in lams:
            g = m.groups()
            print(f"{lab:6} {g[0]:>4} {g[1]:>9} {g[3]:>8} {g[4]:>8} {g[5]:>8} {g[6]:>8} {g[7]:>7} {g[8]:>7}")
print()
print("weight noise: RMS of the difference of the weight changes between disjoint subsets, against the RMS of the change")
print("(engine units, 80 values; the noise of one subset is about diff / sqrt 2)")
for lam in lams:
    w = {}
    for r, _ in runs:
        fn = os.path.join(D, r, f"mcy-lam{lam}-dw.npy")
        if os.path.exists(fn):
            w[r] = np.load(fn)
    w0 = {}
    for r, _ in runs:
        fn = os.path.join(D, r, "mcy-lam0-dw.npy")
        if os.path.exists(fn):
            w0[r] = np.load(fn)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    if "all" in w:
        print(f"lam {lam}: change of all {rms(w['all']):.1f}, of the move-choice part (lam {lam} - lam 0)"
              f" {rms(w['all'] - w0['all']):.1f}")
    for a, b in (("q0", "q2"), ("h01", "h23")):
        if a in w and b in w:
            d = w[a] - w[b]
            part = (w[a] - w0[a]) - (w[b] - w0[b])
            c = np.corrcoef((w[a] - w0[a]).ravel(), (w[b] - w0[b]).ravel())[0, 1]
            print(f"  {a} vs {b}: diff {rms(d):.2f} (move-choice part {rms(part):.2f}; correlation of the move-choice"
                  f" parts {c:.3f}); largest: " + ", ".join(
                      f"{names[i]}.{('mid', 'end')[j]} {d[i, j]:+.0f}" for i, j in zip(*np.unravel_index(np.argsort(-np.abs(d).ravel())[:3],
                                                                               d.shape))))
    if "all" in w:
        for a in ("q0", "h01"):
            if a in w:
                print(f"  {a} vs all: diff {rms(w[a] - w['all']):.2f}")
