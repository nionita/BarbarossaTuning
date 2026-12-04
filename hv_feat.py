#!/usr/bin/env python3
"""Candidate eval features for the fit: append feature columns to TuneSGD -X exports.

Computes features from the FEN of every row of the export files (TuneSGD -X, see hv_data.py) and writes the files
with the new columns appended into an output directory, together with weights.csv extended by the new names at
weight 0. hv_fit.py then fits them like the compiled weights (from 0, without ridge): a candidate term is tested
on the data before it is written in Haskell (skill eval-term-test). Features are counts from the view of the side
to move (mover minus other), as the eval's own feature columns; the fit gives each a mid and an end weight.

Feature sets (--set):
  pass       passed pawns as additive features (Eval/EVAL-REVIEW-EXISTING.md 2), the relative rank r of the pawn
             in classes R = 3 (ranks 2, 3), 4, 5, 6, 7:
               pBase<R>    passed pawn
               pCanAdv<R>  stop square empty
               pSafeAdv<R> stop square empty and not attacked by the opponent or defended by the owner
               pFree<R>    (R >= 5) no enemy piece and no enemy attack on the path to the promotion square
               pWeak<R>    attacked, not defended, the owner not to move (the case of epPassMin)
               pConn<R>    defended by an own pawn or with an own pawn beside it
               pOwnK<d>    own king at distance d (1..7) from the stop square, weighted by r - 1
               pOppK<d>    enemy king at distance d from the stop square, weighted by r - 1
               pRookOwn    own rook or queen behind the pawn on its file with line of sight
               pRookOpp    enemy rook or queen behind with line of sight
             The passed pawn definition and the attack maps are those of the engine (Moves/Core.hs).
  imb        material imbalances (finding 42): queen against rook (+ minor, + rook, three minors), rook against
             minor(s), +1 / -1 for the side to move having the queen (rook) side, see imb_features.
  katt       king attack (finding 44): attackers per piece (with and without queen), weighted attackers, zone
             squares attacked / undefended, safe flight squares, safe checks, see katt_features.
  ptan       tangents of the passed pawn term in its parameters: t_<P> = d(ewPassPawnLev column) / d epPass<P>,
             central difference (P - 1, P + 1) at the parameters of --ep (default the compiled ones), for P in
             KingProx, BlockO, BlockA, Min, MyCtrl, YoCtrl (A, B, C stay: with the weight they are scale
             degenerate). Fitted with hv_fit.py --free 't_.*' (only these weights free); the step of P is the
             fitted weight divided by the compiled weight of ewPassPawnLev (end phase), see ptan_features.
  kstan      tangents of the king attack term (kingSafe, Eval/Core.hs; the parameters epKs* exist from the
             branch kspar on): t_Ks<P> = d(ewKingSafe column) / d epKs<P> by central differences of KS_STEP,
             at the point of --ep (e.g. 'KsFine=1'), see kstan_features. Fit with hv_fit.py --free 't_Ks.*[.]mid'
             (ewKingSafe is a middle game weight, 1 / 0); the step of P = fitted weight / 1.
  comb       piece combinations and piece values by pawns (the material of the eval is linear, in the PST):
               cQN, cQB   queen together with at least one knight (bishop)
               cPcs       number of pieces (knights, bishops, rooks, queens)
               cNP, cBP, cRP   knights (bishops, rooks) times (own pawns - 5)
               cNPa, cBPa      knights (bishops) times (all pawns - 10)
             see comb_features.
  storm      pawn storm and shelter on the king's files (Eval/EVAL-REVIEW-MISSING.md 2): the three files around
             the king (king file clipped to b..g), ranks relative to the king's own back rank, counts of files:
               sS3, sS4, sS5, sS6   nearest enemy pawn on relative rank <= 3, 4, 5, >= 6 (no enemy pawn: none)
               sSQ3 .. sSQ6         the same when the storming side has a queen
               sBlk                 the enemy pawn stands directly in front of the own shelter pawn
               hMiss, hR3, hR4      own shelter pawn (nearest, not behind the king) missing / on rank 3 / >= 4
                                    (on rank 2: none); hEdge: missing on the a or h file; hOpen: no pawn at all
             see storm_features.
  shelq      shelter of a king while the enemy has a queen (finding 58: the blind spots against Stockfish show
             broken shelters only with the attacker's queen on the board; 51 tested shelter without that gate).
             Per king, the three files around it (king file clipped to b..g), ranks relative to the king's own
             back rank, own shelter pawn = nearest own pawn on the file not behind the king; counted only when the
             other side has a queen; mover minus other:
               qHalf    files without an own shelter pawn but with an enemy pawn
               qOpen    files without any pawn
               qKMiss   the king's own file without an own shelter pawn
               qR3, qR4 shelter pawn on relative rank 3 / >= 4 (rank 2: none)
               qUp      the king stands on relative rank >= 3
             see shelq_features.
  kcq        shape of the castle term (ewKingPlaceCent, kingMaterBonus in Eval/Core.hs; user's idea: a shelter
             value quadratic in the pawns). Per king, only while the other side has a queen, per corner block
             (files a-c, f-h): S = 2 * own pawns on relative rank 2 + own pawns on rank 3 of the block, P = the
             king's nearness to the corner (proxyBonus of the distance to b1 / g1, a quarter of it to a1 / h1),
             M = the material factor of the other side (matKCArr); mover minus other, divided by 32:
               kcP     M * P            (a constant per corner: "the king near a corner", pawns or not)
               kcS     M * S * P        (the compiled column before its shift: linear in the pawns)
               kcS2    M * S^2 * P / 6  (quadratic; 6 = S of a full shelter on rank 2)
             With --drop ewKingPlaceCent the fit chooses c0 + c1 S + c2 S^2 per phase. --check ewKingPlaceCent
             recomputes the compiled column ((mover - other) >> 5).
  wmob       mobility of the pieces in the enemy king's wing (user's idea: the room to bring an attack, before it
             touches the king zone): wing = the three files around the enemy king (king file clipped to b..g); per
             piece type, the squares of the wing a piece attacks that are not occupied by its own pieces and not
             attacked by any enemy piece, pawn or king (safe squares), summed over the pieces of the type; the
             attack of the side to move on the other king's wing minus the other's:
               wmN, wmB, wmR, wmQ   on the whole files
               whN, whB, whR, whQ   only in the enemy king's half (relative ranks 1-4 of the defender)
             see wmob_features.
  kshw       shelq and wmob together (the joint fit of the king's shelter and the wing mobility).
  threat     threatened pieces of both sides (S14; the eval's enPrise counts only the mover's): a piece is
             threatened when attacked and not defended, or attacked by a less valuable piece (values 1, 3, 3, 5, 9
             as enPrise; kings do not count as cheaper attackers). Not differences: mover (m) and other (o) apart,
             the mover can react, the other cannot:
               tM1, tM2   value of the most valuable / second most valuable threatened piece of the mover
               tM2n       1 when the mover has two or more threatened pieces
               tO1, tO2   the same for the other side's pieces (capturable by the mover), tO2n
             --check ewEnpHanging recomputes the hanging part of enPrise; see threat_features.

--check NAME recomputes a compiled feature column in Python and compares it with the export (e.g. ewPassPawnLev
with the compiled epPass* parameters): a check that the harness sees the positions as the engine does.

Example:
    python hv_feat.py --set pass --src exp-train --out exp-pass-train
    python hv_fit.py --train exp-pass-train --val exp-pass-val --out fit-pass --models hce,hce-tuned --drop ewPassPawnLev
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import chess

FILE_A = 0x0101010101010101
FILE_H = FILE_A << 7

# compiled passed pawn parameters (Struct/Params.hs) for --check ewPassPawnLev
EP = dict(A=12, B=-48, C=98, KingProx=12, BlockO=11, BlockA=17, Min=30, MyCtrl=6, YoCtrl=7)
TAN_PARAMS = ["KingProx", "BlockO", "BlockA", "Min", "MyCtrl", "YoCtrl"]
# compiled king attack parameters (Struct/Params.hs, epKs*; piece weights in 1/4) and the steps of the tangents
KS = dict(P=4, N=12, B=12, R=20, Q=28, K=12, Cnt=4, Free=4, Shift=13, Cubic=96, Fine=0)
KS_TAN = ["P", "N", "B", "R", "Q", "K", "Cnt", "Free", "Shift", "Cubic"]
KS_STEP = dict(P=2, N=2, B=2, R=2, Q=2, K=2, Cnt=2, Free=2, Shift=1, Cubic=4)
KD = [-4, -3, -3, -3, -2, -2, -1, 0, 1, 2, 2, 3, 3, 3, 4]


def shadow_up(b: int) -> int:
    s = 0
    b = (b << 8) & 0xFFFFFFFFFFFFFFFF
    while b:
        s |= b
        b = (b << 8) & 0xFFFFFFFFFFFFFFFF
    return s


def shadow_down(b: int) -> int:
    s = 0
    b >>= 8
    while b:
        s |= b
        b >>= 8
    return s


def passed_sets(wp: int, bp: int) -> tuple[int, int]:
    """whitePassed / blackPassed of Moves/Core.hs."""
    bl = ((bp & ~FILE_A) >> 1)
    br = ((bp & ~FILE_H) << 1) & 0xFFFFFFFFFFFFFFFF
    wpa = wp & ~shadow_down(bl | br | bp | wp)
    wl = ((wp & ~FILE_A) >> 1)
    wr = ((wp & ~FILE_H) << 1) & 0xFFFFFFFFFFFFFFFF
    bpa = bp & ~shadow_up(wl | wr | wp | bp)
    return wpa, bpa


def attacks(board: chess.Board, color: bool) -> int:
    a = 0
    for sq in chess.SquareSet(board.occupied_co[color]):
        a |= board.attacks_mask(sq)
    return a


def rank_class(r: int) -> int:
    return 3 if r <= 3 else r


def bits(b: int):
    while b:
        lsb = b & -b
        yield lsb.bit_length() - 1
        b ^= lsb


PASS_NAMES = ([f"pBase{r}" for r in range(3, 8)] + [f"pCanAdv{r}" for r in range(3, 8)]
              + [f"pSafeAdv{r}" for r in range(3, 8)] + [f"pFree{r}" for r in range(5, 8)]
              + [f"pWeak{r}" for r in range(3, 8)] + [f"pConn{r}" for r in range(3, 8)]
              + [f"pOwnK{d}" for d in range(1, 8)] + [f"pOppK{d}" for d in range(1, 8)]
              + ["pRookOwn", "pRookOpp"])


def passed_pawns(board: chess.Board):
    """The passed pawns as the engine sees them: (sign for the side to move, the arguments of old_per_pawn)."""
    wp = int(board.pieces(chess.PAWN, chess.WHITE))
    bp = int(board.pieces(chess.PAWN, chess.BLACK))
    wpa, bpa = passed_sets(wp, bp)
    att = {chess.WHITE: attacks(board, chess.WHITE), chess.BLACK: attacks(board, chess.BLACK)}
    rq = int(board.pieces(chess.ROOK, chess.WHITE) | board.pieces(chess.QUEEN, chess.WHITE)
             | board.pieces(chess.ROOK, chess.BLACK) | board.pieces(chess.QUEEN, chess.BLACK))
    mover = board.turn
    for color, pset in ((chess.WHITE, wpa), (chess.BLACK, bpa)):
        sgn = 1 if color == mover else -1
        mo, to = board.occupied_co[color], board.occupied_co[not color]
        moa, toa = att[color], att[not color]
        oking, yking = board.king(color), board.king(not color)
        for sq in bits(pset):
            sqbb = 1 << sq
            if color == chess.WHITE:
                way, behind, stop = shadow_up(sqbb), shadow_down(sqbb), sq + 8
            else:
                way, behind, stop = shadow_down(sqbb), shadow_up(sqbb), sq - 8
            yield sgn, (color, sq, sqbb, way, behind, stop, mo, to, moa, toa, oking, yking, rq,
                        None, toa & sqbb != 0, moa & sqbb != 0, mover)


TAN_NAMES = [f"t_{p}" for p in TAN_PARAMS]
TAN_EP = dict(EP)     # the parameters of the tangent point (--ep)


def ptan_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """t_<P>: (column with P + 1 - column with P - 1) / 2, the column = sum over passed pawns of perPassedPawn,
    side to move minus other (the unit of the ewPassPawnLev column). old = the column at TAN_EP."""
    f = {n: 0.0 for n in TAN_NAMES}
    old = 0
    eps = {p: (dict(TAN_EP, **{p: TAN_EP[p] + 1}), dict(TAN_EP, **{p: TAN_EP[p] - 1})) for p in TAN_PARAMS}
    for sgn, args in passed_pawns(board):
        args = args[:13] + (phase,) + args[14:]
        old += sgn * old_per_pawn(*args, ep=TAN_EP)
        for p in TAN_PARAMS:
            up, dn = eps[p]
            f[f"t_{p}"] += sgn * (old_per_pawn(*args, ep=up) - old_per_pawn(*args, ep=dn)) / 2
    return f, old


def pass_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    wp = int(board.pieces(chess.PAWN, chess.WHITE))
    bp = int(board.pieces(chess.PAWN, chess.BLACK))
    wpa, bpa = passed_sets(wp, bp)
    att = {chess.WHITE: attacks(board, chess.WHITE), chess.BLACK: attacks(board, chess.BLACK)}
    occ = board.occupied
    rq = int(board.pieces(chess.ROOK, chess.WHITE) | board.pieces(chess.QUEEN, chess.WHITE)
             | board.pieces(chess.ROOK, chess.BLACK) | board.pieces(chess.QUEEN, chess.BLACK))
    mover = board.turn
    f = {n: 0 for n in PASS_NAMES}
    old = 0
    for color, pset in ((chess.WHITE, wpa), (chess.BLACK, bpa)):
        sgn = 1 if color == mover else -1
        mo, to = board.occupied_co[color], board.occupied_co[not color]
        moa, toa = att[color], att[not color]
        oking = board.king(color)
        yking = board.king(not color)
        own_pawns = wp if color == chess.WHITE else bp
        for sq in bits(pset):
            sqbb = 1 << sq
            if color == chess.WHITE:
                way, behind, stop = shadow_up(sqbb), shadow_down(sqbb), sq + 8
                r = chess.square_rank(sq) + 1
            else:
                way, behind, stop = shadow_down(sqbb), shadow_up(sqbb), sq - 8
                r = 8 - chess.square_rank(sq)
            R = rank_class(r)
            stopbb = 1 << stop
            defended = moa & sqbb != 0
            attacked = toa & sqbb != 0
            f[f"pBase{R}"] += sgn
            if not occ & stopbb:
                f[f"pCanAdv{R}"] += sgn
                if not toa & stopbb or moa & stopbb:
                    f[f"pSafeAdv{R}"] += sgn
            if R >= 5 and not (to & way) and not (toa & way):
                f[f"pFree{R}"] += sgn
            if attacked and not defended and color != mover:
                f[f"pWeak{R}"] += sgn
            fl = chess.square_file(sq)
            side = 0
            if fl > 0: side |= 1 << (sq - 1)
            if fl < 7: side |= 1 << (sq + 1)
            pdef = chess.BB_PAWN_ATTACKS[not color][sq] & own_pawns
            if pdef or side & own_pawns:
                f[f"pConn{R}"] += sgn
            od = chess.square_distance(oking, stop)
            yd = chess.square_distance(yking, stop)
            if od: f[f"pOwnK{od}"] += sgn * (r - 1)
            if yd: f[f"pOppK{yd}"] += sgn * (r - 1)
            if rq & behind:
                # the first piece behind the pawn on its file is a rook or queen: line of sight
                b = behind & occ
                first = (b.bit_length() - 1) if color == chess.WHITE else ((b & -b).bit_length() - 1)
                if b and (1 << first) & rq:
                    if (1 << first) & mo: f["pRookOwn"] += sgn
                    else: f["pRookOpp"] += sgn
            if check:
                old += sgn * old_per_pawn(color, sq, sqbb, way, behind, stop, mo, to, moa, toa, oking, yking,
                                          rq, phase, attacked, defended, mover)
    return f, old


def old_per_pawn(color, sq, sqbb, way, behind, stop, mo, to, moa, toa, oking, yking, rq, gph, attacked, defended,
                 mover, ep=EP) -> int:
    """perPassedPawn / perPassedPawnOk of Eval/Core.hs with the parameters ep (default the compiled ones)."""
    EP = ep
    if attacked and not defended and color != mover:
        return EP["Min"]
    mblo = bin(mo & way).count("1")
    yblo = bin(to & way).count("1")
    rb = behind & rq
    mebehind = rb & mo != 0 and rb & to == 0
    yobehind = rb & mo == 0 and rb & to != 0
    bbmy = way if mebehind else moa & way
    bbyo = (way & ~bbmy) if yobehind else toa & (way & ~bbmy)
    myctrl, yoctrl = bin(bbmy).count("1"), bin(bbyo).count("1")
    x = 8 - bin(way).count("1")
    pmax = (EP["A"] * x + EP["B"]) * x + EP["C"]
    mdis = chess.square_distance(oking, stop)
    ydis = chess.square_distance(yking, stop)
    kingprx = (KD[7 + mdis - ydis] * EP["KingProx"] * (256 - gph)) >> 8
    val1 = (pmax * (128 - kingprx) * (128 - EP["BlockO"] * mblo)) >> 14
    val2 = (val1 * (128 - EP["BlockA"] * yblo)) >> 7
    return (val2 * (128 + EP["MyCtrl"] * myctrl) * (128 - EP["YoCtrl"] * yoctrl)) >> 14


IMB_NAMES = ["iQvR", "iQvRm", "iQvRR", "iQvmmm", "iRvm", "iRvmm", "iRmvQ2"]


def imb_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Material imbalances (finding 42): +1 when the side to move has the queen (rook) side of the pattern, -1 when
    the other side has it. Differences dq, dr, dm (queens, rooks, minors) of side to move minus other:
      iQvR    Q+1 R-1 m 0      iQvRm   Q+1 R-1 m-1      iQvRR   Q+1 R-2 m 0     iQvmmm  Q+1 R 0 m-3
      iRvm    Q 0 R+1 m-1 (the exchange)                iRvmm   Q 0 R+1 m-2      iRmvQ2  Q+1 R-1 m-2"""
    def n(p, c):
        return len(board.pieces(p, c))
    me, op = board.turn, not board.turn
    dq = n(chess.QUEEN, me) - n(chess.QUEEN, op)
    dr = n(chess.ROOK, me) - n(chess.ROOK, op)
    dm = n(chess.BISHOP, me) + n(chess.KNIGHT, me) - n(chess.BISHOP, op) - n(chess.KNIGHT, op)
    pats = {"iQvR": (1, -1, 0), "iQvRm": (1, -1, -1), "iQvRR": (1, -2, 0), "iQvmmm": (1, 0, -3),
            "iRvm": (0, 1, -1), "iRvmm": (0, 1, -2), "iRmvQ2": (1, -1, -2)}
    f = {}
    for k, p in pats.items():
        f[k] = 1 if (dq, dr, dm) == p else (-1 if (dq, dr, dm) == tuple(-x for x in p) else 0)
    return f, 0


COMB_NAMES = ["cQN", "cQB", "cPcs", "cNP", "cBP", "cRP", "cNPa", "cBPa"]


def comb_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Piece combinations and piece values by the number of pawns, side to move minus other (see the docstring)."""
    allp = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))

    def side(c):
        def n(p):
            return len(board.pieces(p, c))
        q, r, b, k, pw = n(chess.QUEEN), n(chess.ROOK), n(chess.BISHOP), n(chess.KNIGHT), n(chess.PAWN)
        return {"cQN": int(q > 0 and k > 0), "cQB": int(q > 0 and b > 0), "cPcs": q + r + b + k,
                "cNP": k * (pw - 5), "cBP": b * (pw - 5), "cRP": r * (pw - 5),
                "cNPa": k * (allp - 10), "cBPa": b * (allp - 10)}
    me, op = side(board.turn), side(not board.turn)
    return {k: me[k] - op[k] for k in COMB_NAMES}, 0


STORM_NAMES = (["sS3", "sS4", "sS5", "sS6", "sSQ3", "sSQ4", "sSQ5", "sSQ6", "sBlk"]
               + ["hMiss", "hR3", "hR4", "hEdge", "hOpen"])


def storm_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Pawn storm against the king of a side and its shelter; mover minus other (see the docstring)."""
    def side(c):
        f = dict.fromkeys(STORM_NAMES, 0)
        ksq = board.king(c)
        kf = min(6, max(1, chess.square_file(ksq)))

        def rel(sq):
            r = chess.square_rank(sq)
            return r + 1 if c == chess.WHITE else 8 - r
        krel = rel(ksq)
        own = board.pieces(chess.PAWN, c)
        opp = board.pieces(chess.PAWN, not c)
        oq = bool(board.pieces(chess.QUEEN, not c))
        for fl in (kf - 1, kf, kf + 1):
            mine = [rel(s) for s in own if chess.square_file(s) == fl and rel(s) >= krel]
            theirs = [rel(s) for s in opp if chess.square_file(s) == fl]
            sh = min(mine) if mine else 0
            st = min(theirs) if theirs else 0
            if st:
                cls = 3 if st <= 3 else min(st, 6)
                f[f"sS{cls}"] += 1
                if oq:
                    f[f"sSQ{cls}"] += 1
                if sh and st == sh + 1:
                    f["sBlk"] += 1
            if not sh:
                f["hMiss"] += 1
                if fl in (0, 7):
                    f["hEdge"] += 1
                if not st:
                    f["hOpen"] += 1
            elif sh == 3:
                f["hR3"] += 1
            elif sh >= 4:
                f["hR4"] += 1
        return f
    me, op = side(board.turn), side(not board.turn)
    return {k: me[k] - op[k] for k in STORM_NAMES}, 0


SHELQ_NAMES = ["qHalf", "qOpen", "qKMiss", "qR3", "qR4", "qUp"]


def shelq_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Shelter of each king while the enemy has a queen; mover minus other (see the docstring)."""
    def side(c):
        f = dict.fromkeys(SHELQ_NAMES, 0)
        if not board.pieces(chess.QUEEN, not c):
            return f
        ksq = board.king(c)
        kfile = chess.square_file(ksq)
        kf = min(6, max(1, kfile))

        def rel(sq):
            r = chess.square_rank(sq)
            return r + 1 if c == chess.WHITE else 8 - r
        krel = rel(ksq)
        own = board.pieces(chess.PAWN, c)
        opp = board.pieces(chess.PAWN, not c)
        if krel >= 3:
            f["qUp"] = 1
        for fl in (kf - 1, kf, kf + 1):
            mine = [rel(s) for s in own if chess.square_file(s) == fl and rel(s) >= krel]
            theirs = any(chess.square_file(s) == fl for s in opp)
            sh = min(mine) if mine else 0
            if not sh:
                f["qHalf" if theirs else "qOpen"] += 1
            elif sh == 3:
                f["qR3"] += 1
            elif sh >= 4:
                f["qR4"] += 1
        if not any(chess.square_file(s) == kfile and rel(s) >= krel for s in own):
            f["qKMiss"] = 1
        return f
    me, op = side(board.turn), side(not board.turn)
    return {k: me[k] - op[k] for k in SHELQ_NAMES}, 0


KCQ_NAMES = ["kcP", "kcS", "kcS2"]
KC_PROX = [55, 20, 8, 4, 3, 2, 1, 0]
KC_MAT = [0, 0, 0, 1, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12]


def kcq_side(board: chess.Board, c: bool) -> tuple[int, int, int]:
    """(M * P, M * S * P, M * S^2 * P) of the king of colour c, summed over both corners (see the docstring)."""
    o = not c
    nq = len(board.pieces(chess.QUEEN, o))
    if nq == 0:
        return 0, 0, 0
    mat = (len(board.pieces(chess.KNIGHT, o)) + len(board.pieces(chess.BISHOP, o))
           + 4 * len(board.pieces(chess.ROOK, o)) + 13 * nq) >> 1
    m = KC_MAT[min(mat, len(KC_MAT) - 1)]
    k = board.king(c)
    own = board.pieces(chess.PAWN, c)
    r2, r3 = (1, 2) if c == chess.WHITE else (6, 5)
    back = 0 if c == chess.WHITE else 7

    def dist(f):
        return chess.square_distance(k, chess.square(f, back))
    tp = ts = ts2 = 0
    for files, edge, near in (((0, 1, 2), 0, 1), ((5, 6, 7), 7, 6)):
        sv = sum(2 * (chess.square(f, r2) in own) + (chess.square(f, r3) in own) for f in files)
        pv = (KC_PROX[min(dist(edge), 7)] >> 2) + KC_PROX[min(dist(near), 7)]
        tp += pv
        ts += sv * pv
        ts2 += sv * sv * pv
    return m * tp, m * ts, m * ts2


def kcq_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Castle term in shapes (see the docstring); check value: the compiled ewKingPlaceCent column."""
    mp, ms, ms2 = kcq_side(board, board.turn)
    op, os_, os2 = kcq_side(board, not board.turn)
    f = {"kcP": (mp - op) / 32, "kcS": (ms - os_) / 32, "kcS2": (ms2 - os2) / 192}
    return f, (ms - os_) >> 5


WMOB_NAMES = ["wmN", "wmB", "wmR", "wmQ", "whN", "whB", "whR", "whQ"]
WMOB_TYPES = ((chess.KNIGHT, "N"), (chess.BISHOP, "B"), (chess.ROOK, "R"), (chess.QUEEN, "Q"))


def wmob_side(board: chess.Board, att: bool) -> dict:
    """Safe wing squares of the pieces of colour att around the king of the other colour."""
    dfd = not att
    k = board.king(dfd)
    kf = min(6, max(1, chess.square_file(k)))
    wing = chess.BB_FILES[kf - 1] | chess.BB_FILES[kf] | chess.BB_FILES[kf + 1]
    half = (chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4) if dfd == chess.WHITE else \
        (chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8)
    cover = 0
    for sq in chess.SquareSet(board.occupied_co[dfd]):
        cover |= board.attacks_mask(sq)
    target = wing & ~board.occupied_co[att] & ~cover
    f = {}
    for pt, ch in WMOB_TYPES:
        nw = nh = 0
        for sq in board.pieces(pt, att):
            a = board.attacks_mask(sq) & target
            nw += chess.popcount(a)
            nh += chess.popcount(a & half)
        f["wm" + ch] = nw
        f["wh" + ch] = nh
    return f


def wmob_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Mobility in the enemy king's wing, side to move minus other (see the docstring)."""
    me, op = wmob_side(board, board.turn), wmob_side(board, not board.turn)
    return {k: me[k] - op[k] for k in WMOB_NAMES}, 0


def kshw_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """shelq and wmob together."""
    f, _ = shelq_features(board, phase, check)
    g, _ = wmob_features(board, phase, check)
    f.update(g)
    return f, 0


THREAT_NAMES = ["tM1", "tM2", "tM2n", "tO1", "tO2", "tO2n"]
THREAT_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def threat_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Threatened pieces of the mover and of the other side (see the docstring); check value: the hanging
    material of the mover (ewEnpHanging column of enPrise)."""
    def side(c):
        own_att = attacks(board, c)
        vals = []
        hanging = 0
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            v = THREAT_VAL[pt]
            for sq in board.pieces(pt, c):
                atk = board.attackers(not c, sq)
                if not atk:
                    continue
                undefended = not (own_att >> sq) & 1
                if undefended:
                    hanging += v
                cheaper = any(THREAT_VAL[board.piece_type_at(a)] < v for a in atk)
                if undefended or cheaper:
                    vals.append(v)
        vals.sort(reverse=True)
        v1 = vals[0] if vals else 0
        v2 = vals[1] if len(vals) > 1 else 0
        return v1, v2, int(len(vals) > 1), hanging
    m1, m2, mn, mh = side(board.turn)
    o1, o2, on, _ = side(not board.turn)
    return {"tM1": m1, "tM2": m2, "tM2n": mn, "tO1": o1, "tO2": o2, "tO2n": on}, mh


KATT_NAMES = ([f"kaN{i}" for i in range(1, 5)] + [f"kaQN{i}" for i in range(1, 5)]
              + ["kaW", "kaZone", "kaZoneUndef", "kaFlight", "kaChk", "kaChkQ"])


def katt_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """King attack (Eval/EVAL-REVIEW-EXISTING.md 1, finding 44), the attack of the side to move on the enemy king
    minus the attack of the other side; zone = the 8 squares next to the king:
      kaN<i>      i attacking pieces (knights, bishops, rooks, queens, counted per piece) touch the zone, 4 = 4+
      kaQN<i>     the same, only when the attacker has a queen
      kaW         weighted attackers: N 2, B 2, R 3, Q 5
      kaZone      zone squares attacked by the attacker (any piece, pawns and king too)
      kaZoneUndef zone squares attacked and not defended by a piece of the defender other than its king
      kaFlight    safe flight squares of the king (empty or attacker's piece, not attacked): counts against
      kaChk       squares from which a knight, bishop, rook or queen of the attacker gives a safe check now
      kaChkQ      the same for the queen only"""
    att, by = {}, {}
    for c in (chess.WHITE, chess.BLACK):
        a, a_nok = 0, 0
        for sq in chess.SquareSet(board.occupied_co[c]):
            m = board.attacks_mask(sq)
            a |= m
            if board.piece_type_at(sq) != chess.KING:
                a_nok |= m
        att[c], by[c] = a, a_nok
    f = {n: 0 for n in KATT_NAMES}
    occ = board.occupied
    W = {chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 5}
    for s in (chess.WHITE, chess.BLACK):
        sgn = 1 if s == board.turn else -1
        e = not s
        k = board.king(e)
        zone = chess.BB_KING_ATTACKS[k]
        n = w = 0
        reach = {}
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            r = 0
            for sq in board.pieces(pt, s):
                m = board.attacks_mask(sq)
                r |= m
                if m & zone:
                    n += 1
                    w += W[pt]
            reach[pt] = r
        if n:
            f[f"kaN{min(n, 4)}"] += sgn
            if board.pieces(chess.QUEEN, s):
                f[f"kaQN{min(n, 4)}"] += sgn
        f["kaW"] += sgn * w
        za = zone & att[s]
        f["kaZone"] += sgn * bin(za).count("1")
        f["kaZoneUndef"] += sgn * bin(za & ~by[e]).count("1")
        f["kaFlight"] += sgn * bin(zone & ~board.occupied_co[e] & ~att[s]).count("1")
        chk = {chess.KNIGHT: chess.BB_KNIGHT_ATTACKS[k],
               chess.BISHOP: chess.BB_DIAG_ATTACKS[k][chess.BB_DIAG_MASKS[k] & occ],
               chess.ROOK: chess.BB_RANK_ATTACKS[k][chess.BB_RANK_MASKS[k] & occ]
               | chess.BB_FILE_ATTACKS[k][chess.BB_FILE_MASKS[k] & occ]}
        chk[chess.QUEEN] = chk[chess.BISHOP] | chk[chess.ROOK]
        free = ~board.occupied_co[s] & ~att[e]
        sc = 0
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            sc |= reach[pt] & chk[pt] & free
        f["kaChk"] += sgn * bin(sc).count("1")
        f["kaChkQ"] += sgn * bin(reach[chess.QUEEN] & chk[chess.QUEEN] & free).count("1")
    return f, 0


_ks_tabs: dict[int, list[int]] = {}


def ks_table(cub: int) -> list[int]:
    """attCoef of Eval/Core.hs (round half even as Haskell's round)."""
    if cub not in _ks_tabs:
        f = [round(4500 * 2.9296875 * (cub - x) * x * x / (cub * 4000)) for x in range(64)]
        _ks_tabs[cub] = [0] * 8 + f + [f[63]] * (284 - 72)
    return _ks_tabs[cub]


def ks_side(m: dict, ks: dict) -> int:
    """ksSide of Eval/Core.hs: the attack of one side on the other king. m: precomputed masks."""
    if m["q"] == 0:
        return 0
    c = q = 0
    for t, w in (("p", "P"), ("n", "N"), ("b", "B"), ("r", "R"), ("q", "Q"), ("k", "K")):
        y = m["y" + t]
        if y:
            c += 1
            q += ks[w] << min(y - 1, 3)
    if c == 0:
        return 0
    ixm = c * (q >> 4) if ks["Fine"] == 0 else (c * q) >> 4
    ixt = ixm + ((ks["Cnt"] * c - ks["Free"] * m["freco"]) >> 2) + ks["Shift"]
    return ks_table(ks["Cubic"])[max(0, min(283, ixt))]


def ks_masks(board: chess.Board, att: bool) -> dict:
    """The masks of ksSide for the attack of side att on the king of not att."""
    dfn = not att
    yok = board.attacks_mask(board.king(dfn))
    by = {t: 0 for t in "pnbrqk"}
    for sq in chess.SquareSet(board.occupied_co[att]):
        by[chess.piece_symbol(board.piece_type_at(sq))] |= board.attacks_mask(sq)
    mya = 0
    for v in by.values():
        mya |= v
    yop = board.occupied_co[dfn]
    m = {"q": by["q"], "freco": bin(yok & ~(yop & ~mya)).count("1")}
    for t in "pnbrqk":
        m["y" + t] = bin(yok & by[t]).count("1")
    return m


KS_NAMES = [f"t_Ks{p}" for p in KS_TAN]
KS_EP = dict(KS)      # the parameters of the tangent point (--ep)


def kstan_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """t_Ks<P>: (column at P + h - column at P - h) / (2 h), h = KS_STEP; the column = kingSafe of the side to
    move minus the other's (the unit of the ewKingSafe column). old = the column at KS_EP."""
    me, op = ks_masks(board, board.turn), ks_masks(board, not board.turn)

    def col(ks):
        return ks_side(me, ks) - ks_side(op, ks)
    f = {}
    for p in KS_TAN:
        h = KS_STEP[p]
        f[f"t_Ks{p}"] = (col(dict(KS_EP, **{p: KS_EP[p] + h})) - col(dict(KS_EP, **{p: KS_EP[p] - h}))) / (2 * h)
    return f, col(KS_EP)


SETS = {"pass": (PASS_NAMES, pass_features), "imb": (IMB_NAMES, imb_features), "katt": (KATT_NAMES, katt_features),
        "ptan": (TAN_NAMES, ptan_features), "kstan": (KS_NAMES, kstan_features),
        "comb": (COMB_NAMES, comb_features), "storm": (STORM_NAMES, storm_features),
        "threat": (THREAT_NAMES, threat_features), "shelq": (SHELQ_NAMES, shelq_features),
        "kcq": (KCQ_NAMES, kcq_features), "wmob": (WMOB_NAMES, wmob_features),
        "kshw": (SHELQ_NAMES + WMOB_NAMES, kshw_features)}


def set_ep(spec: str) -> None:
    """--ep 'BlockO=12,Min=28': the tangent point (and the parameters of --check) differ from the compiled ones."""
    for item in filter(None, spec.split(",")):
        k, _, v = item.partition("=")
        k = k.strip().removeprefix("ep")
        if k.startswith("Ks") and k[2:] in KS:
            KS_EP[k[2:]] = int(v)
            continue
        k = k.removeprefix("Pass")
        if k not in EP:
            raise SystemExit(f"--ep: unknown parameter {k}")
        TAN_EP[k] = int(v)


def do_file(job):
    src, dst, setname, check, limit, ep = job
    set_ep(ep)
    names, fn = SETS[setname]
    bad = n = 0
    first_bad = None
    with open(src, newline="") as fi:
        rd = csv.reader(fi)
        head = next(rd)
        ifen, iph = head.index("fen"), head.index("phase")
        ichk = head.index(check) if check else -1
        fo = open(dst, "w", newline="\n") if dst else None
        if fo:
            fo.write(",".join(head + names) + "\n")
        for row in rd:
            fen = row[ifen]
            bp, sp, rest = fen.partition(" ")
            board = chess.Board(bp.rstrip("/") + sp + rest)   # engine FENs may end the board with "/"
            f, old = fn(board, int(row[iph]), bool(check))
            if check:
                n += 1
                if old != int(row[ichk]):
                    bad += 1
                    if first_bad is None:
                        first_bad = (row[ifen], old, row[ichk])
                if limit and n >= limit:
                    break
            if fo:
                fo.write(",".join(row) + "," + ",".join(f"{f[k]:g}" for k in names) + "\n")
        if fo:
            fo.close()
    return os.path.basename(src), n, bad, first_bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--src", required=True, help="directory with *-exp.csv and weights.csv")
    ap.add_argument("--out", help="output directory (not with --check)")
    ap.add_argument("--check", help="compiled feature column to recompute and compare (no output)")
    ap.add_argument("--limit", type=int, default=0, help="--check: rows per file (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ep", default="", help="ptan: tangent point, e.g. 'BlockO=12,Min=28' (default compiled)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "*-exp.csv")))
    if not files:
        print(f"no *-exp.csv in {a.src}", file=sys.stderr)
        return 1
    if a.check:
        jobs = [(f, None, a.set, a.check, a.limit, a.ep) for f in files]
    else:
        if not a.out:
            ap.error("--out or --check")
        os.makedirs(a.out, exist_ok=True)
        names = SETS[a.set][0]
        with open(os.path.join(a.src, "weights.csv")) as fi:
            w = fi.read().rstrip("\n").split("\n")
        have = {l.split(",")[0] for l in w[1:]}
        clash = [n for n in names if n in have]
        if clash:
            print(f"feature names already in weights.csv: {clash}", file=sys.stderr)
            return 1
        with open(os.path.join(a.out, "weights.csv"), "w", newline="\n") as fo:
            fo.write("\n".join(w + [f"{n},0,0" for n in names]) + "\n")
        jobs = [(f, os.path.join(a.out, os.path.basename(f)), a.set, None, 0, a.ep) for f in files]
    tot = totbad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for name, n, bad, fb in ex.map(do_file, jobs):
            if a.check:
                tot += n
                totbad += bad
                print(f"{name}: {n} rows, {bad} differ" + (f", first {fb}" if fb else ""), flush=True)
            else:
                print(f"{name} done", flush=True)
    if a.check:
        print(f"check {a.check}: {tot} rows, {totbad} differ")
        return 1 if totbad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
