"""Held-out numbers of weight sets built from the fits: F0, the move-choice shifts alone (on the compiled weights),
F0 + shift. Texel: weights frozen (rounded as a config gives them), offset and k per source refitted on the train set.
Arguments: substrings of set names to judge (none: all); the compiled eval is always the first row."""
import math
import os
import sys

sys.path.insert(0, r"C:\Learn\Tune\mcy-bt")
import env_dlls  # noqa: F401
import numpy as np
from scipy.optimize import minimize

import hv_data as hd
import hv_fit as hf
import mcy_fit
import mcy_texel

SRC = r"^(?:[ab]_)?(.+?)-(?:tr|va)-"
own = r"C:\Learn\Tune\mcy-data\lc\all"
sfd = r"C:\Learn\Tune\mcy-data\fit-sf"
VAL = r"C:\Learn\Tune\mcy-data\work"

def main():
    global sel, test, prob, nh, xb, TF
    train = hd.load(hd.export_files(r"C:\Learn\Tune\r100fit\exp-train"), 2000, source_re=SRC)
    vfiles = hd.export_files(r"C:\Learn\Tune\r100fit\exp-val")
    h = len(vfiles) // 2
    sel = hd.load(vfiles[:h], 2000, source_re=SRC, sources=train.sources)
    test = hd.load(vfiles[h:], 2000, source_re=SRC, sources=train.sources)
    names = train.names
    w0 = hd.read_weights(os.path.dirname(train.files[0]))
    W0 = np.array([[w0[n][0], w0[n][1]] for n in names], float)
    pb = hf.Problem(hf.SPECS["hce"], train, 0.0, 200.0, source_k=True)
    xb, _ = hf.fit(pb, pb.x0(), 1000)
    prob = hf.Problem(hf.SPECS["hce-tuned"], train, 0.0, 200.0, source_k=True)
    nh = prob.nh
    mv = mcy_fit.Moves(VAL, names, index="index-sf.npz")
    tx = mcy_texel.Texel(VAL)
    TF = dict(np.load(os.path.join(VAL, "texel-feat", "features.npz")))


    def tex_eval(dw):
        add = TF["feats"] @ dw.astype(np.float32)
        return TF["v0"] + TF["dmid"] * add[:, 0] + TF["dend"] * add[:, 1]


    def texel(dw):
        x = prob.x0()
        x[:2] = xb[:2]
        nso = prob.size - prob.io
        if nso:
            x[prob.io:] = xb[-nso:]
        x[2:2 + 2 * nh] = (dw / prob.hscale).T.ravel()
        bounds = [(None, None)] * len(x)
        bounds[1] = (x[1], x[1])
        for i in range(2, 2 + 2 * nh):
            bounds[i] = (x[i], x[i])

        def fun(xx):
            f, g = prob.fun(xx)
            return f, g

        r = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        return prob.on(sel).loss(r.x), prob.on(test).loss(r.x)


    L = lambda d, lam: np.load(os.path.join(d, f"mcy-lam{lam}-dw.npy"))
    F0 = L(own, "0")
    sets = {
        "compiled": np.zeros_like(F0),
        "F0": F0,
        "F0 + own 0.3 (mcyfit-l03)": L(own, "0.3"),
        "own shift 0.3": L(own, "0.3") - F0,
        "own shift 1": L(own, "1") - F0,
        "sf shift 0.3": L(sfd, "0.3") - F0,
        "sf shift 1": L(sfd, "1") - F0,
        "sf shift 3": L(sfd, "3") - F0,
        "sf shift 10": L(sfd, "10") - F0,
        "F0 + sf 0.3": L(sfd, "0.3"),
        "dis sf shift 1": L(r"C:\Learn\Tune\mcy-data\dis\sf", "1") - F0,
        "quiet own shift 1": L(r"C:\Learn\Tune\mcy-data\quiet\own", "1") - F0,
        "quiet sf shift 1": L(r"C:\Learn\Tune\mcy-data\quiet\sf", "1") - F0,
    }
    capt = r"C:\Learn\Tune\mcy-data\capt"
    for sub, nm in (("sf", "capture sf shift 1"), ("sf-h0", "capture sf h0 shift 1"),
                    ("sf-h1", "capture sf h1 shift 1")):
        if os.path.exists(os.path.join(capt, sub, "mcy-lam1-dw.npy")):
            sets[nm] = L(os.path.join(capt, sub), "1") - F0
    if len(sys.argv) > 1:
        sets = {k: v for k, v in sets.items() if k == "compiled" or any(a in k for a in sys.argv[1:])}
    base = None
    print(f"{'set':<28}{'Tex sel':>9}{'Tex test':>9}{'bsw Tex':>9}" + "".join(f"{k:>8}" for k in ("sf", "t1", "t3"))
          + "   RMS change")
    for nm, dw in sets.items():
        dwr = np.round(W0 + dw) - W0
        ls, lt = texel(dwr)
        jv = mv.judge(dwr)
        tl = float(tx.row_loss_e(tex_eval(dwr)).mean())
        if base is None:
            base = (ls, lt, tl, jv)
        print(f"{nm:<28}{100 * (ls / base[0] - 1):+9.3f}{100 * (lt / base[1] - 1):+9.3f}{100 * (tl / base[2] - 1):+9.3f}"
              + "".join(f"{100 * (jv[k][0] / base[3][k][0] - 1):+8.3f}" for k in ("sf", "t1", "t3"))
              + f"   {math.sqrt(np.mean(dwr ** 2)):.1f}", flush=True)


if __name__ == "__main__":
    main()
