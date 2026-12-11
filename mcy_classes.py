"""Where does the eval misjudge the teacher's moves? Calibration of move classes (mcy, 2026-12-11).

classify: every move of every root of a work folder (index.npz order) gets a bit mask of move classes (piece moved,
capture, check, passed pawn push, king activity, rook to an open file, evasion of a threat, new threat, ...), from
the root position (python-chess); saved as <work>/classes.npz.

report: for a teacher index and a root subset: per class the share of the teacher's moves in the class (f) and the
share the eval gives the class under softmax(leaf value / T), T fitted (e), averaged over the roots. f > e: the eval
underrates the moves of the class; f / e is how many times more often the teacher plays them than the eval expects.
At the optimum of a term that is 1 for the moves of a class, f = e: so f - e is the score test of such a term, and
z its size against the noise (standard error by games).

Examples:
    python mcy_classes.py classify --work C:\\Learn\\Tune\\mcy-data\\train
        --roots C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.csv
    python mcy_classes.py report --work C:\\Learn\\Tune\\mcy-data\\train --index index-sf.npz
        --quiet C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.quiet.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import sys

import chess

CLASSES = [
    "capture", "check", "quiet", "promotion", "castling",
    "pawn", "knight", "bishop", "rook", "queen", "king",
    "forward", "backward", "sideways",
    "piece toward enemy king", "piece away from enemy king", "centralizing", "decentralizing",
    "development (N, B from the back rank, mg)", "rook to open file", "rook to half-open file", "rook to 7th",
    "passed pawn push", "pawn to 6th/7th", "shelter pawn push (own king's wing)", "pawn storm (enemy king's wing)",
    "pawn push, other", "king move mg (not castling)", "king toward center eg", "king away from center eg",
    "king toward pawns eg", "evasion (piece attacked by lower or undefended)",
    "new threat (attacks higher or undefended)",
    "moves into attack (to-square attacked, not defended)",
]
BIT = {c: 1 << i for i, c in enumerate(CLASSES)}
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
CENTER = [max(abs(chess.square_file(s) * 2 - 7), abs(chess.square_rank(s) * 2 - 7)) for s in chess.SQUARES]


def rel_rank(sq: int, c: bool) -> int:
    r = chess.square_rank(sq)
    return r if c == chess.WHITE else 7 - r


def is_passed(b: chess.Board, sq: int, c: bool) -> bool:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    for e in b.pieces(chess.PAWN, not c):
        ef, er = chess.square_file(e), chess.square_rank(e)
        if abs(ef - f) <= 1 and ((er > r) if c == chess.WHITE else (er < r)):
            return False
    return True


def threatened(b: chess.Board, sq: int, c: bool, pt: int) -> bool:
    """The piece of colour c on sq is attacked by a lower valued piece, or attacked and not defended."""
    att = b.attackers(not c, sq)
    if not att:
        return False
    if any(VAL[b.piece_type_at(a)] < VAL[pt] for a in att):
        return True
    return not b.attackers(c, sq)


def classify_root(fen: str, moves: list[str], npm: int) -> list[int]:
    b = chess.Board(fen)
    c = b.turn
    mg = npm >= 40
    ok = b.king(c)
    ek = b.king(not c)
    own_pawn_files = {chess.square_file(s) for s in b.pieces(chess.PAWN, c)}
    any_pawn_files = own_pawn_files | {chess.square_file(s) for s in b.pieces(chess.PAWN, not c)}
    pawns = list(b.pieces(chess.PAWN, c)) + list(b.pieces(chess.PAWN, not c))
    out = []
    for u in moves:
        m = chess.Move.from_uci(u)
        fr, to = m.from_square, m.to_square
        pt = b.piece_type_at(fr)
        k = 0
        capt = b.is_capture(m)
        chk = b.gives_check(m)
        k |= BIT["capture"] if capt else 0
        k |= BIT["check"] if chk else 0
        k |= BIT["quiet"] if not capt and not chk and not m.promotion else 0
        k |= BIT["promotion"] if m.promotion else 0
        if b.is_castling(m):
            out.append(k | BIT["castling"] | BIT["king"])
            continue
        k |= BIT[chess.piece_name(pt)]
        dr = rel_rank(to, c) - rel_rank(fr, c)
        k |= BIT["forward"] if dr > 0 else BIT["backward"] if dr < 0 else BIT["sideways"]
        if pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            d0, d1 = chess.square_distance(fr, ek), chess.square_distance(to, ek)
            k |= BIT["piece toward enemy king"] if d1 < d0 else BIT["piece away from enemy king"] if d1 > d0 else 0
            k |= BIT["centralizing"] if CENTER[to] < CENTER[fr] else \
                BIT["decentralizing"] if CENTER[to] > CENTER[fr] else 0
            if pt in (chess.KNIGHT, chess.BISHOP) and mg and rel_rank(fr, c) == 0:
                k |= BIT["development (N, B from the back rank, mg)"]
            if pt == chess.ROOK and chess.square_file(to) != chess.square_file(fr):
                tf = chess.square_file(to)
                k |= BIT["rook to open file"] if tf not in any_pawn_files else \
                    BIT["rook to half-open file"] if tf not in own_pawn_files else 0
            if pt == chess.ROOK and rel_rank(to, c) == 6:
                k |= BIT["rook to 7th"]
            if threatened(b, fr, c, pt):
                k |= BIT["evasion (piece attacked by lower or undefended)"]
        if pt == chess.PAWN and not capt:
            if is_passed(b, fr, c):
                k |= BIT["passed pawn push"]
            if rel_rank(to, c) >= 5:
                k |= BIT["pawn to 6th/7th"]
            ff = chess.square_file(fr)
            if rel_rank(ok, c) <= 1 and chess.square_file(ok) not in (3, 4) and abs(ff - chess.square_file(ok)) <= 1:
                k |= BIT["shelter pawn push (own king's wing)"]
            elif chess.square_file(ek) not in (3, 4) and abs(ff - chess.square_file(ek)) <= 1:
                k |= BIT["pawn storm (enemy king's wing)"]
            elif not k & BIT["passed pawn push"]:
                k |= BIT["pawn push, other"]
        if pt == chess.KING:
            if mg:
                k |= BIT["king move mg (not castling)"]
            else:
                k |= BIT["king toward center eg"] if CENTER[to] < CENTER[fr] else \
                    BIT["king away from center eg"] if CENTER[to] > CENTER[fr] else 0
                if pawns and min(chess.square_distance(to, p) for p in pawns) < \
                        min(chess.square_distance(fr, p) for p in pawns):
                    k |= BIT["king toward pawns eg"]
        b.push(m)
        if pt != chess.KING:
            tgt = b.attacks(to) & b.occupied_co[not c]
            for s in chess.SquareSet(tgt):
                tp = b.piece_type_at(s)
                if tp != chess.KING and (VAL[tp] > VAL[pt] or not b.attackers(not c, s)):
                    k |= BIT["new threat (attacks higher or undefended)"]
                    break
            if b.attackers(not c, to) and not b.attackers(c, to):
                k |= BIT["moves into attack (to-square attacked, not defended)"]
        b.pop()
        out.append(k)
    return out


def _job(rows):
    return [classify_root(f, ms, n) for f, ms, n in rows]


def classify(a: argparse.Namespace) -> int:
    import env_dlls  # noqa: F401
    import numpy as np

    ix = dict(np.load(os.path.join(a.work, "index.npz")))      # arrays loaded once (an NpzFile reads on every access)
    with open(a.roots, newline="") as f:
        fens = {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2}
    starts = np.flatnonzero(np.r_[True, ix["m_root"][1:] != ix["m_root"][:-1]])
    ends = np.r_[starts[1:], len(ix["m_root"])]
    mv = ix["m_move"].tolist()
    r_id, r_npm = ix["r_id"].tolist(), ix["r_npm"].tolist()
    rows = [(fens[r_id[r]], mv[starts[r]:ends[r]], int(r_npm[r])) for r in range(len(starts))]
    chunks = [rows[i:i + 500] for i in range(0, len(rows), 500)]
    res = []
    with mp.Pool(a.workers) as pool:
        for part in pool.imap(_job, chunks):
            res.extend(part)
    bits = np.array([k for r in res for k in r], dtype=np.int64)
    assert len(bits) == len(mv)
    np.savez(os.path.join(a.work, "classes.npz"), bits=bits, names=np.array(CLASSES))
    print(f"{len(rows):,} roots, {len(bits):,} moves classified")
    return 0


def report(a: argparse.Namespace) -> int:
    import env_dlls  # noqa: F401
    import numpy as np

    import mcy_fit

    names = [r["name"] for r in csv.DictReader(open(os.path.join(a.work, "feat", "weights.csv")))]
    C = np.load(os.path.join(a.work, "classes.npz"))
    full = np.load(os.path.join(a.work, "index.npz"))
    sub = np.load(os.path.join(a.work, a.index))
    # the moves of a subset index are a subset of the full index in the same order: map by (root id, move)
    rid_full = np.array([str(x).removeprefix("sf-") for x in full["r_id"]])
    key_full = {(rid_full[r], m): i for i, (r, m) in enumerate(zip(full["m_root"], full["m_move"]))}
    rid_sub = np.array([str(x).removeprefix("sf-") for x in sub["r_id"]])
    pos = np.array([key_full[(rid_sub[r], m)] for r, m in zip(sub["m_root"], sub["m_move"])])
    bits_all = C["bits"][pos]
    M = mcy_fit.Moves(a.work, names, index=a.index)
    keep = np.ones(M.n, bool)
    if a.quiet:
        with open(a.quiet, newline="") as f:
            q = {r["id"] for r in csv.DictReader(f) if r["quiet"] == "1"}
        keep = np.isin(rid_sub, list(q))
    v = M.values(None)
    t = M.fit_temp(v, keep)
    _, p = M.ce_roots(v, t)
    _, g_idx = np.unique(M.r_game, return_inverse=True)
    n = int(keep.sum())
    print(f"{a.index}{' (quiet PV)' if a.quiet else ''}: {n:,} roots, T {t:.1f}")
    print(f"{'class':<52}{'teacher f':>10}{'eval e':>9}{'f / e':>7}{'z':>7}   moves/root")
    rows = []
    for i, cname in enumerate(C["names"]):
        inc = (bits_all >> i) & 1
        if not inc.any():
            continue
        e_r = np.add.reduceat(p * inc, M.starts)
        f_r = inc[M.tpos].astype(float)
        cnt = np.add.reduceat(inc.astype(float), M.starts)
        d = (f_r - e_r)[keep]
        gs = np.bincount(g_idx[keep], weights=d)
        gn = np.bincount(g_idx[keep])
        se = math.sqrt(np.sum((gs - gn * d.mean()) ** 2)) / n
        f, e = f_r[keep].mean(), e_r[keep].mean()
        rows.append((str(cname), f, e, f / max(e, 1e-12), d.mean() / se if se > 0 else 0.0, cnt[keep].mean()))
    for cname, f, e, r, z, c in sorted(rows, key=lambda x: -x[4]):
        print(f"{cname:<52}{100 * f:9.2f}%{100 * e:8.2f}%{r:7.2f}{z:+7.1f}   {c:5.2f}")
    return 0


TACTICAL = ["capture", "check", "promotion", "new threat (attacks higher or undefended)",
            "moves into attack (to-square attacked, not defended)", "evasion (piece attacked by lower or undefended)"]
# reference categories (a conditional logit identifies only differences between the moves of a root): bishop moves,
# sideways moves, quiet moves (no capture, check or promotion)
REFERENCE = ["bishop", "sideways", "quiet"]


def seg_softmax(u, starts, counts):
    import numpy as np
    m = np.maximum.reduceat(u, starts)
    e = np.exp(u - np.repeat(m, counts))
    return e / np.repeat(np.add.reduceat(e, starts), counts)


def logit_fit(u, X, starts, counts, tpos, games, iters: int = 30):
    """Conditional logit: values u (per move, the eval's v / T) plus a bonus beta per move class (X, 0 / 1 per move),
    the teacher's move at tpos. Newton steps; returns beta, the cluster robust (by game) standard errors, the loss
    before and after."""
    import numpy as np
    n, k = len(starts), X.shape[1]
    y = np.zeros(len(u))
    y[tpos] = 1.0

    def loss(b):
        p = seg_softmax(u + X @ b, starts, counts)
        return -np.mean(np.log(p[tpos])), p

    b = np.zeros(k)
    l0, p = loss(b)
    lc = l0
    for _ in range(iters):
        g = X.T @ (p - y) / n
        Xp = X * p[:, None]
        E = np.add.reduceat(Xp, starts, axis=0)
        H = (Xp.T @ X - E.T @ E) / n + 1e-9 * np.eye(k)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            ln, pn = loss(b - t * step)
            if ln <= lc or t < 1e-4:
                break
            t /= 2
        b, p, dl = b - t * step, pn, lc - ln
        lc = ln
        if dl < 1e-10:
            break
    gr = np.add.reduceat(X * (y - p)[:, None], starts, axis=0)
    _, gi = np.unique(games, return_inverse=True)
    G = np.zeros((gi.max() + 1, k))
    np.add.at(G, gi, gr)
    Xp = X * p[:, None]
    E = np.add.reduceat(Xp, starts, axis=0)
    Hi = np.linalg.inv((Xp.T @ X - E.T @ E) / n + 1e-9 * np.eye(k))
    cov = Hi @ (G.T @ G / n ** 2) @ Hi
    return b, np.sqrt(np.diag(cov)), l0, lc


def logit(a: argparse.Namespace) -> int:
    import env_dlls  # noqa: F401
    import numpy as np

    import mcy_fit

    names = [r["name"] for r in csv.DictReader(open(os.path.join(a.work, a.feat, "weights.csv")))]
    dw = np.load(a.dw) if a.dw else None      # a fitted weight change (mcy_fit.py mcy-lam<x>-dw.npy) on a.feat
    if dw is not None and dw.shape[0] != len(names):
        raise SystemExit(f"--dw has {dw.shape[0]} weights, {a.feat} {len(names)} columns")
    C = np.load(os.path.join(a.work, "classes.npz"))
    cls = [str(c) for c in C["names"]]
    full = np.load(os.path.join(a.work, "index.npz"))
    rid_full = np.array([str(x).removeprefix("sf-") for x in full["r_id"]])
    key_full = {(rid_full[r], m): i for i, (r, m) in enumerate(zip(full["m_root"], full["m_move"]))}
    with open(a.quiet, newline="") as f:
        quiet = {r["id"] for r in csv.DictReader(f) if r["quiet"] == "1"}
    cols: dict[tuple, tuple] = {}
    for tname, index in (("own", "index.npz"), ("sf", "index-sf.npz")):
        if tname not in a.teachers.split(","):
            continue
        sub = np.load(os.path.join(a.work, index))
        rid_sub = np.array([str(x).removeprefix("sf-") for x in sub["r_id"]])
        pos = np.array([key_full[(rid_sub[r], m)] for r, m in zip(sub["m_root"], sub["m_move"])])
        bits = C["bits"][pos]
        M = mcy_fit.Moves(a.work, names, index=index, feat=a.feat)
        v = M.values(dw)
        counts_all = np.diff(np.r_[M.starts, len(v)])
        npm = sub["r_npm"]
        isq = np.isin(rid_sub, list(quiet))
        for rset in ("all", "quiet"):
            for ph, phm in (("mg", npm >= 40), ("eg", npm < 40)):
                keep = phm & (isq if rset == "quiet" else True)
                t = M.fit_temp(v, keep)
                mk = np.repeat(keep, counts_all)
                cnt = counts_all[keep]
                st = np.r_[0, np.cumsum(cnt)[:-1]]
                tp = (M.tpos - M.starts)[keep] + st
                bk = bits[mk]
                use = [i for i, c in enumerate(cls) if c not in REFERENCE and ((bk >> i) & 1).any()]
                for lab, sel in (("all classes", use), ("positional", [i for i in use if cls[i] not in TACTICAL])):
                    X = np.stack([((bk >> i) & 1).astype(np.float64) for i in sel], axis=1)
                    b, se, l0, l1 = logit_fit(v[mk] / t, X, st, cnt, tp, M.r_game[keep])
                    if lab == "all classes":
                        for i, bi, si in zip(sel, b, se):
                            cols[(tname, rset, ph, cls[i])] = (bi * t, si * t)
                    print(f"{tname:3} {rset:5} {ph}: {int(keep.sum()):6,} roots, T {t:5.1f}, {lab:11}: CE "
                          f"{l0:.4f} -> {l1:.4f} ({100 * (l1 / l0 - 1):+.2f}%)", flush=True)
    for rset in ("all", "quiet"):
        print(f"\nmove class bonus the teacher's choices ask for, cp at the leaf (z), roots: {rset}"
              f"{' (quiet PV)' if rset == 'quiet' else ''}; reference: bishop, sideways, quiet moves")
        print(f"{'class':<52}" + "".join(f"{t + ' ' + p:>14}" for t in ("own", "sf") for p in ("mg", "eg")))
        for c in cls:
            cells = [cols.get((t, rset, p, c)) for t in ("own", "sf") for p in ("mg", "eg")]
            if not any(cells):
                continue
            print(f"{c:<52}" + "".join(f"{b:+7.1f} ({b / s:+5.1f})" if x else f"{'':>14}"
                                       for x in cells for b, s in [x or (0, 1)]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("classify")
    p.add_argument("--work", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--workers", type=int, default=6)
    p = sp.add_parser("logit")
    p.add_argument("--work", required=True)
    p.add_argument("--quiet", required=True)
    p.add_argument("--feat", default="feat", help="leaf feature folder in work (e.g. feat-mcyb)")
    p.add_argument("--dw", default="", help="fitted weight change on the columns of --feat (default: compiled eval)")
    p.add_argument("--teachers", default="own,sf")
    p = sp.add_parser("report")
    p.add_argument("--work", required=True)
    p.add_argument("--index", default="index.npz")
    p.add_argument("--quiet", default="")
    a = ap.parse_args()
    return {"classify": classify, "report": report, "logit": logit}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
