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

  pstr, zmob, chks, kpe, pind, fork   (finding 69, EVSCAN-REPORT.md) pawn structure (unopposed, candidate passers,
             pawn behind a passer, passer distance), low mobility (pieces with 0 / 1 safe squares, open directions),
             quiet and safe checks per piece type, king distance to weak pawns in K+P endings, pins and defence,
             forks one move away (pawn push, knight); see the functions <set>_features / <set>_side.
  evscan     all six plus comb and imb in one pass (score test: hv_score.py; one set: hv_fit.py --exclude).
  ring       relative placement (the user's idea, 2026-12-19): pieces and their attacks counted on distance rings
             around points, without the exact square; per side, mover minus other. Points: the own king, the enemy
             king (Chebyshev rings), the centre (ring 0 = d4 e4 d5 e5, rings 0..3) and the relative rank. Attacks
             are counted per piece (python-chess attack masks: own-occupied squares count, sliders stop at the
             first piece). A reference cell is left out wherever the cells add up to a piece or attack count.
               rR_<T><r>     attacks of type T (PNBRQK) on relative rank r (1..8)
               rC_<T><r>     attacks on centre ring r (0..2)
             Occupancy of the centre and the ranks is left out: it is a fixed function of the square, the PST
             holds it exactly. Variant A, plain rings d (Chebyshev):
               rAoO_<T><d>, rAxO_<T><d>   own piece of type T (PNBRQ) on ring d (1..6) of the own / enemy king
               rAoA_<T><d>   attacks on ring d (1..7) of the own king
               rAxA_<T><d>   attacks on ring d (0..6) of the enemy king (0 = check)
             Variant B, the same with cells = ring group (1, 2, 3, 4, 5+) times sector relative to the king's owner
             (F front: higher relative rank of that owner, S same rank, B behind), names rBoO_<T><g><S>, rBxO,
             rBoA, rBxA (cell 0 of rBxA = check; reference cell 5B).
             Variant C adds king zone buckets (zone = enemy king square and ring 1), one-hot:
               rZn<n>   n pieces (NBRQ) attack the zone, 4 = 4+;  rZq<n> the same when the attacker has a queen
               rZs<n>   n squares of ring 1 attacked by the attacker and not by the defender's pieces other than
                        its king, 5 = 5+
             Fit one variant with --exclude: A 'rB.*|rZ.*', B 'rA.*|rZ.*', C 'rA.*'; rank and centre alone
             'rA.*|rB.*|rZ.*'.
  ring2      additions for a pure ring eval (finding 86 ff.), meant to be appended to an export with set ring
             (--src exp-ring-...); per side, mover minus other:
               rPr<r>        passed pawn (engine definition) on relative rank r (2..7)
               rPo<r>_<g>    passer on rank r, own king at distance g (0..4; 5+ reference) from its stop square
               rPx<r>_<g>    the same for the enemy king
               rKq_<a>_<b>   products of the attack counts on the enemy king's rings 1 and 2 by type, a = <T><ring>
                             (P1 .. Q1, P2 .. Q2), all pairs a <= b (55): a quadratic king attack
               rKd_<T>_<U>   attacks of type T on rings 1 + 2 of the enemy king times the defender's pieces of
                             type U on those rings
  ring3      pawn structure and passers for a pure ring eval (2026-12-20, the user's observations in play), appended to
             an export with ring2; per side, mover minus other; rank classes rc 0..3 = relative ranks 2-3, 4, 5, 6-7:
               r3<cell><b>_<rc>  pawns of class rc with 1 (b = 1) or 2+ (b = 2) pawns in a cell around them (0 is
                             the reference: isolated = no OAdj): OAh / OBh own pawns ahead / behind on the file,
                             EAh enemy pawns ahead on the file, ESt enemy pawn on the stop square, ODf / OPh / OFw own
                             pawns on the adjacent files one rank behind / same rank / one rank ahead, OAdj own pawns
                             on the adjacent files, OSup the same on the same rank or behind, EAdjA enemy pawns
                             ahead on the adjacent files, ELev enemy pawns one rank ahead on the adjacent files
               r3Bw_<rc>     backward: no OSup, stop square attacked by an enemy pawn, not passed
               r3Pq_<i><j>   products of the numbers of passers by rank class (i <= j)
               r3Pcon, r3Pfar  pairs of connected passers (adjacent files, ranks within 1); passers 3+ files apart
               r3Pm<rc>_<mb> passers of class rc by the opponent's pieces: mb 0 none, 1 minor, 2 up to 6 points
                             (rook, two minors), 3 more; with a queen: reference
               r3Ps<x>_<rc>  passers whose stop square holds an own (OccO) / enemy (OccE) piece, is attacked by
                             the enemy (AttE) / by the own side (DefO); enemy piece (PathE) / attack (PathA) on the
                             path beyond the stop square; Free: no enemy piece and attack on the whole path
               r3Pout, r3Pout0  passers the enemy king cannot catch (square rule with the side to move); the
                             same when the enemy has no pieces
  ring4      for a pure ring eval (2026-12-20), appended to an export with ring3:
               r4Bp, r4BpP   bishop pair; the same times the number of pawns on the board (mover minus other)
               r4T<s><a><v><d>  attacks of the mover (s = m) / of the other (s = o) on the opponent's pieces: attacker
                             type a (P N B R Q K, unions per type), victim type v (P N B R Q), defended (d) by the
                             victim's side or not (u); not a difference: the two sides have their own weights
               r4M<t>        safe mobility of the pieces of type t (N B R Q): attacked squares without own pieces and
                             without squares attacked by enemy pawns (mover minus other)
               r4L<t><k>     pieces of type t with exactly k = 0, 1, 2 safe squares (trapped pieces)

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


# ---------------------------------------------------------------------------------------------------------------
# evscan (finding 69): pstr, zmob, chks, kpe, pind, fork; the set evscan computes all of them plus comb and imb in
# one pass (one export for the score test, hv_score.py; hv_fit.py --exclude picks a set out of it)

M64 = 0xFFFFFFFFFFFFFFFF


def rel_rank(sq: int, c: bool) -> int:
    """Rank 1..8 seen from the owner of colour c."""
    r = chess.square_rank(sq)
    return r + 1 if c == chess.WHITE else 8 - r


def ahead(bb: int, c: bool) -> int:
    """The squares in front of the squares of bb (own file, towards promotion of c), exclusive."""
    return shadow_up(bb) if c == chess.WHITE else shadow_down(bb)


def behind(bb: int, c: bool) -> int:
    return shadow_down(bb) if c == chess.WHITE else shadow_up(bb)


def side_files(bb: int) -> int:
    """The squares beside the squares of bb (adjacent files, same rank)."""
    return ((bb & ~FILE_A) >> 1) | (((bb & ~FILE_H) << 1) & M64)


def pawn_attacks(board: chess.Board, c: bool) -> int:
    p = int(board.pieces(chess.PAWN, c))
    if c == chess.WHITE:
        return ((((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9)) & M64)
    return ((p & ~FILE_A) >> 9) | ((p & ~FILE_H) >> 7)


def popc(b: int) -> int:
    return bin(b).count("1")


PSTR_NAMES = ["uo3", "uo4", "uo5", "uoConn", "cand3", "cand4", "cand5", "pBehind", "pDist"]


def pstr_side(board: chess.Board, c: bool, passed: int) -> dict:
    """Pawn structure of colour c: unopposed pawns (no enemy pawn ahead on the file, not passed) by relative rank
    class (<= 3, 4, >= 5); unopposed pawns with an unopposed neighbour (adjacent file, rank +-1); candidate passers
    (unopposed, own pawns on the adjacent files level or behind >= enemy pawns on the adjacent files ahead) by rank
    class; own pawns directly behind an own passer; file distance of the outermost own passers (>= 2 passers)."""
    f = dict.fromkeys(PSTR_NAMES, 0)
    own = int(board.pieces(chess.PAWN, c))
    opp = int(board.pieces(chess.PAWN, not c))
    mine_passed = own & passed
    uo = 0
    for sq in bits(own & ~passed):
        b = 1 << sq
        front = ahead(b, c)
        if front & opp:
            continue
        uo |= b
        r = rel_rank(sq, c)
        cls = 3 if r <= 3 else (4 if r == 4 else 5)
        f[f"uo{cls}"] += 1
        sentries = popc(side_files(front) & opp)
        support = popc(side_files(behind(b, c) | b) & own)
        if support >= sentries:
            f[f"cand{cls}"] += 1
    for sq in bits(uo):
        b = 1 << sq
        near = side_files(b | ((b << 8) & M64) | (b >> 8))
        if near & uo:
            f["uoConn"] += 1
    for sq in bits(mine_passed):
        back = sq - 8 if c == chess.WHITE else sq + 8
        if 0 <= back < 64 and (own >> back) & 1:
            f["pBehind"] += 1
    files = [chess.square_file(sq) for sq in bits(mine_passed)]
    if len(files) >= 2:
        f["pDist"] = max(files) - min(files)
    return f


def pstr_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, dict]:
    """Pawn structure, mover minus other (see pstr_side); check value: the isolated passed pawns (ewIsolPassed)."""
    wp = int(board.pieces(chess.PAWN, chess.WHITE))
    bp = int(board.pieces(chess.PAWN, chess.BLACK))
    wpa, bpa = passed_sets(wp, bp)
    passed = wpa | bpa
    me, op = pstr_side(board, board.turn, passed), pstr_side(board, not board.turn, passed)
    old = {}
    if check:
        def isol_passed(c):
            own = int(board.pieces(chess.PAWN, c))
            adj = side_files(own)
            cover = adj | ((adj << 8) & M64) | (adj >> 8)
            return popc(own & passed & ~cover)
        old["ewIsolPassed"] = isol_passed(board.turn) - isol_passed(not board.turn)
    return {k: me[k] - op[k] for k in PSTR_NAMES}, old


ZMOB_NAMES = (["z0N", "z1N", "z0B", "z1B", "z0R", "z1R", "z0Q", "z1Q"]
              + ["dirB", "dirR", "dirQ", "dlB", "dlR", "dlQ"])
ZMOB_TYPES = ((chess.KNIGHT, "N", "ewMobilityKnight"), (chess.BISHOP, "B", "ewMobilityBishop"),
              (chess.ROOK, "R", "ewMobilityRook"), (chess.QUEEN, "Q", "ewMobilityQueen"))
DIRS = {chess.BISHOP: ((1, 1), (1, -1), (-1, 1), (-1, -1)), chess.ROOK: ((1, 0), (-1, 0), (0, 1), (0, -1))}
DIRS[chess.QUEEN] = DIRS[chess.BISHOP] + DIRS[chess.ROOK]


def mob_area(board: chess.Board, c: bool) -> int:
    """The squares the engine's mobility counts for colour c (mobDiff, Eval/Core.hs): not an own pawn on the
    relative ranks 2, 3 or blocked (square ahead occupied), not the own king, not attacked by an enemy pawn."""
    occ = board.occupied
    own_p = int(board.pieces(chess.PAWN, c))
    if c == chess.WHITE:
        low = chess.BB_RANK_2 | chess.BB_RANK_3
        blk = occ >> 8
    else:
        low = chess.BB_RANK_7 | chess.BB_RANK_6
        blk = (occ << 8) & M64
    bad = (own_p & (low | blk)) | int(board.pieces(chess.KING, c)) | pawn_attacks(board, not c)
    return ~bad & M64


def open_dirs(board: chess.Board, sq: int, pt: int, area: int) -> int:
    """Number of the slider's directions with at least one square of area on the ray (up to the first blocker,
    which counts as attacked)."""
    n = 0
    occ = board.occupied
    f0, r0 = chess.square_file(sq), chess.square_rank(sq)
    for df, dr in DIRS[pt]:
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if (area >> s) & 1:
                n += 1
                break
            if (occ >> s) & 1:
                break
            f += df
            r += dr
    return n


def zmob_side(board: chess.Board, c: bool) -> tuple[dict, dict]:
    """Low mobility of colour c: pieces per type with 0 / exactly 1 safe square (the engine's mobility area);
    sliders: open directions summed, pieces with at most one open direction. Also the engine's mobility columns
    (union of the attacks of a type within the area)."""
    f = dict.fromkeys(ZMOB_NAMES, 0)
    area = mob_area(board, c)
    union = {}
    for pt, ch, col in ZMOB_TYPES:
        u = 0
        for sq in board.pieces(pt, c):
            a = int(board.attacks_mask(sq))
            u |= a
            m = popc(a & area)
            if m == 0:
                f[f"z0{ch}"] += 1
            elif m == 1:
                f[f"z1{ch}"] += 1
            if pt != chess.KNIGHT:
                d = open_dirs(board, sq, pt, area)
                f[f"dir{ch}"] += d
                if d <= 1:
                    f[f"dl{ch}"] += 1
        union[col] = popc(u & area)
    return f, union


def zmob_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, dict]:
    """Low mobility, mover minus other; check values: the engine's mobility columns ewMobility*."""
    me, mu = zmob_side(board, board.turn)
    op, ou = zmob_side(board, not board.turn)
    return {k: me[k] - op[k] for k in ZMOB_NAMES}, {k: mu[k] - ou[k] for k in mu}


CHKS_NAMES = ["chN", "chB", "chR", "chQ", "scN", "scB", "scR", "scQ", "scQc", "scT", "scM"]


def chks_side(board: chess.Board, att: bool, enemy_att: int, own_att_noq: int) -> dict:
    """Quiet checks of colour att against the other king: per piece type the empty squares from which a piece of
    the type (reaching it now) gives check (ch*), the safe ones (not attacked by the defender, sc*), queen contact
    checks next to the king attacked only by the king and covered by another own piece (scQc), the number of
    types with a safe check (scT)."""
    k = board.king(not att)
    occ = board.occupied
    empty = ~occ & M64
    chk = {chess.KNIGHT: chess.BB_KNIGHT_ATTACKS[k],
           chess.BISHOP: chess.BB_DIAG_ATTACKS[k][chess.BB_DIAG_MASKS[k] & occ],
           chess.ROOK: chess.BB_RANK_ATTACKS[k][chess.BB_RANK_MASKS[k] & occ]
           | chess.BB_FILE_ATTACKS[k][chess.BB_FILE_MASKS[k] & occ]}
    chk[chess.QUEEN] = chk[chess.BISHOP] | chk[chess.ROOK]
    f = {}
    nt = 0
    for pt, ch in ((chess.KNIGHT, "N"), (chess.BISHOP, "B"), (chess.ROOK, "R"), (chess.QUEEN, "Q")):
        reach = 0
        for sq in board.pieces(pt, att):
            reach |= int(board.attacks_mask(sq))
        q = reach & chk[pt] & empty
        s = q & ~enemy_att
        f[f"ch{ch}"] = popc(q)
        f[f"sc{ch}"] = popc(s)
        nt += s != 0
        if pt == chess.QUEEN:
            kz = chess.BB_KING_ATTACKS[k]
            enemy_noking = 0
            for sq in chess.SquareSet(board.occupied_co[not att] & ~chess.BB_SQUARES[k]):
                enemy_noking |= int(board.attacks_mask(sq))
            f["scQc"] = popc(q & kz & ~enemy_noking & own_att_noq)
    f["scT"] = nt
    return f


def chks_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Quiet checks, mover minus other (chks_side); scM: the mover's safe check squares alone (not a difference:
    the mover can give them now)."""
    att = {}
    noq = {}
    for c in (chess.WHITE, chess.BLACK):
        a = n = 0
        for sq in chess.SquareSet(board.occupied_co[c]):
            m = int(board.attacks_mask(sq))
            a |= m
            if board.piece_type_at(sq) != chess.QUEEN:
                n |= m
        att[c], noq[c] = a, n
    me = chks_side(board, board.turn, att[not board.turn], noq[board.turn])
    op = chks_side(board, not board.turn, att[board.turn], noq[not board.turn])
    f = {k: me[k] - op[k] for k in CHKS_NAMES if k != "scM"}
    f["scM"] = me["scN"] + me["scB"] + me["scR"] + me["scQ"]
    return f, 0


KPE_NAMES = ["kpeAtt", "kpeDef", "kpeNear"]


def weak_pawns(board: chess.Board, c: bool) -> tuple[int, int, int]:
    """(isolated, backward, isolated not passed) pawns of colour c as the engine sees them (isol, backPawns of
    Eval/Core.hs): isolated = no own pawn on the adjacent files within one rank; backward = the stop square is
    attacked by an enemy pawn and no own pawn on an adjacent file behind can cover it."""
    own = int(board.pieces(chess.PAWN, c))
    opp = int(board.pieces(chess.PAWN, not c))
    adj = side_files(own)
    cover = adj | ((adj << 8) & M64) | (adj >> 8)
    iso = own & ~cover
    wp = own if c == chess.WHITE else opp
    bp = opp if c == chess.WHITE else own
    passed = passed_sets(wp, bp)[0 if c == chess.WHITE else 1]
    fa = ahead(adj, c)
    opa = pawn_attacks(board, not c)
    if c == chess.WHITE:
        stops = (own << 8) & M64
        bstop = stops & opa & ~fa
        back = bstop >> 8
    else:
        stops = own >> 8
        bstop = stops & opa & ~fa
        back = (bstop << 8) & M64
    return iso, back, iso & ~passed


def kpe_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, dict]:
    """King and pawn endings only (no knights, bishops, rooks, queens; 0 elsewhere), mover minus other:
      kpeAtt   8 - distance of the own king to the nearest enemy weak pawn (isolated or backward; 0 if none)
      kpeDef   8 - distance of the own king to the nearest own weak pawn
      kpeNear  8 - distance of the own king to the nearest enemy pawn (any)
    check values (all rows): ewIsolPawns, ewBackPawns."""
    w = {c: weak_pawns(board, c) for c in (chess.WHITE, chess.BLACK)}
    old = {}
    if check:
        me, op = board.turn, not board.turn
        old["ewIsolPawns"] = popc(w[me][2]) - popc(w[op][2])
        old["ewBackPawns"] = popc(w[me][1]) - popc(w[op][1])
    f = dict.fromkeys(KPE_NAMES, 0)
    if board.occupied & ~(board.pawns | board.kings):
        return f, old

    def close(k, b):
        if not b:
            return 0
        return 8 - min(chess.square_distance(k, s) for s in bits(b))
    for c in (chess.WHITE, chess.BLACK):
        sgn = 1 if c == board.turn else -1
        k = board.king(c)
        f["kpeAtt"] += sgn * close(k, w[not c][0] | w[not c][1])
        f["kpeDef"] += sgn * close(k, w[c][0] | w[c][1])
        f["kpeNear"] += sgn * close(k, int(board.pieces(chess.PAWN, not c)))
    return f, old


PIND_NAMES = ["pinK", "pinQ", "dbl", "defd", "defP"]


def pind_side(board: chess.Board, c: bool, own_att: int) -> dict:
    """Pins and defence of colour c: own knights, bishops, rooks, queens pinned to the own king (by an enemy
    bishop, rook or queen); own knights, bishops, rooks pinned to an own queen by an enemy bishop or rook (one
    piece between); squares of the enemy half (relative ranks 5-8) attacked by two or more own knights, bishops,
    rooks, queens; own knights, bishops, rooks, queens defended (by any own piece), defended by an own pawn."""
    f = dict.fromkeys(PIND_NAMES, 0)
    occ = board.occupied
    pcs = int(board.knights | board.bishops | board.rooks | board.queens) & board.occupied_co[c]
    for sq in bits(pcs):
        if board.is_pinned(c, sq):
            f["pinK"] += 1
    minor_rook = int(board.knights | board.bishops | board.rooks) & board.occupied_co[c]
    for q in board.pieces(chess.QUEEN, c):
        for pt in (chess.BISHOP, chess.ROOK):
            for s in board.pieces(pt, not c):
                orth = chess.square_file(q) == chess.square_file(s) or chess.square_rank(q) == chess.square_rank(s)
                if not chess.BB_RAYS[q][s] or orth != (pt == chess.ROOK):
                    continue
                btw = chess.between(q, s) & occ
                if btw and btw & (btw - 1) == 0 and btw & minor_rook:
                    f["pinQ"] += 1
    once = twice = 0
    for sq in bits(pcs):
        a = int(board.attacks_mask(sq))
        twice |= once & a
        once |= a
    half = (chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8) if c == chess.WHITE else \
        (chess.BB_RANK_1 | chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4)
    f["dbl"] = popc(twice & half)
    f["defd"] = popc(pcs & own_att)
    f["defP"] = popc(pcs & pawn_attacks(board, c))
    return f


def pind_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Pins and defence, mover minus other (pind_side)."""
    me = pind_side(board, board.turn, attacks(board, board.turn))
    op = pind_side(board, not board.turn, attacks(board, not board.turn))
    return {k: me[k] - op[k] for k in PIND_NAMES}, 0


FORK_NAMES = ["fPM", "fPO", "ptM", "ptO", "nfM", "nfO"]


def fork_side(board: chess.Board, c: bool, att: dict, piece_att: dict) -> tuple[int, int, int]:
    """Forks one move away for colour c (Eval/FORK-TERMS.md): (a safe pawn push, single or double, attacks two
    enemy pieces (not pawns, the king counts); number of enemy pieces a safe pawn push would attack; a knight can
    go to a safe square from which it attacks two valuable targets: king, queen, rook, an undefended minor).
    Safe: not attacked by an enemy pawn, and not attacked by the enemy at all or defended."""
    e = not c
    occ = board.occupied
    own_p = int(board.pieces(chess.PAWN, c))
    tgt = board.occupied_co[e] & ~board.pawns
    epa = pawn_attacks(board, e)
    if c == chess.WHITE:
        single = (own_p << 8) & ~occ & M64
        double = ((single & chess.BB_RANK_3) << 8) & ~occ & M64
        both = ((tgt & ~FILE_A) >> 9) & ((tgt & ~FILE_H) >> 7)
    else:
        single = (own_p >> 8) & ~occ
        double = ((single & chess.BB_RANK_6) >> 8) & ~occ
        both = (((tgt & ~FILE_A) << 7) & M64) & (((tgt & ~FILE_H) << 9) & M64)
    safe = ~epa & (~att[e] | att[c]) & M64
    push = (single | double) & safe
    fp = int(push & both != 0)
    hit = 0
    for sq in bits(push):
        hit |= chess.BB_PAWN_ATTACKS[c][sq] & tgt
    pt = popc(hit)
    val = int(board.kings | board.queens | board.rooks) & board.occupied_co[e]
    val |= int(board.knights | board.bishops) & board.occupied_co[e] & ~att[e]
    nf = 0
    if popc(val) >= 2:
        for n in board.pieces(chess.KNIGHT, c):
            others = 0
            for sq, a in piece_att[c].items():
                if sq != n:
                    others |= a
            land = chess.BB_KNIGHT_ATTACKS[n] & ~board.occupied_co[c] & ~epa & (~att[e] | others) & M64
            for l in bits(land):
                if popc(chess.BB_KNIGHT_ATTACKS[l] & val & ~(1 << l)) >= 2:
                    nf = 1
                    break
            if nf:
                break
    return fp, pt, nf


def fork_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Forks one move away, mover (M) and other (O) apart, not differences (fork_side)."""
    piece_att = {c: {sq: int(board.attacks_mask(sq)) for sq in chess.SquareSet(board.occupied_co[c])}
                 for c in (chess.WHITE, chess.BLACK)}
    att = {}
    for c in (chess.WHITE, chess.BLACK):
        a = 0
        for v in piece_att[c].values():
            a |= v
        att[c] = a
    m = fork_side(board, board.turn, att, piece_att)
    o = fork_side(board, not board.turn, att, piece_att)
    return {"fPM": m[0], "fPO": o[0], "ptM": m[1], "ptO": o[1], "nfM": m[2], "nfO": o[2]}, 0


# ring features (set ring): pieces and their attacks by distance rings around the own king, the enemy king, the
# centre and by relative rank, without the exact square; see the docstring
RING_T = "PNBRQK"
RING_SEC = "FSB"    # sector relative to the king's owner: front (higher relative rank), side (same rank), behind


def _cheb(a: int, b: int) -> int:
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


def _cdist(x: int) -> int:
    return 0 if x in (3, 4) else (3 - x if x < 3 else x - 4)


RING_CHEB = [[_cheb(a, b) for b in range(64)] for a in range(64)]
RING_CENT = [max(_cdist(s & 7), _cdist(s >> 3)) for s in range(64)]
RING_RREL = [[7 - (s >> 3) for s in range(64)], [s >> 3 for s in range(64)]]   # index int(colour): 0 black, 1 white


def _bcell(o: int, k: int, s: int) -> int:
    """Cell of square s around the king k of owner o (1 = white): 0 = the king's square, else 1 + 3 * (ring
    group - 1) + sector, ring groups 1, 2, 3, 4, 5+."""
    d = RING_CHEB[k][s]
    if d == 0:
        return 0
    dy = ((s >> 3) - (k >> 3)) * (1 if o else -1)
    return 1 + 3 * (min(d, 5) - 1) + (0 if dy > 0 else 1 if dy == 0 else 2)


RING_BCELL = [[[_bcell(o, k, s) for s in range(64)] for k in range(64)] for o in (0, 1)]
RING_K1 = [sum(1 << s for s in range(64) if RING_CHEB[k][s] == 1) for k in range(64)]
RING_K01 = [m | (1 << k) for k, m in enumerate(RING_K1)]
RING_K2 = [sum(1 << s for s in range(64) if RING_CHEB[k][s] == 2) for k in range(64)]
RING_BREF = 1 + 3 * 4 + 2   # cell ring 5+, behind: the reference cell where the cells add up to a piece count


def _bname(c: int) -> str:
    return "0" if c == 0 else f"{(c - 1) // 3 + 1}{RING_SEC[(c - 1) % 3]}"


def _ring_layout():
    names = []
    maps = {}

    def add(key, t, idx, name):
        maps.setdefault(key, {}).setdefault(t, {})[idx] = len(names)
        names.append(name)
    for ti, t in enumerate(RING_T, 1):
        for r in range(8):                      # attacks by relative rank (rank 1, 2 never attacked by pawns)
            if not (t == "P" and r < 2):
                add("R", ti, r, f"rR_{t}{r + 1}")
        for r in range(3):                      # attacks on the centre rings 0..2 (ring 3: reference)
            add("C", ti, r, f"rC_{t}{r}")
    # variant A: plain rings (Chebyshev distance)
    for ti, t in enumerate(RING_T[:5], 1):
        for d in range(1, 7):                   # ring 7 reference
            add("AoO", ti, d, f"rAoO_{t}{d}")   # own piece on ring d of the own king
            add("AxO", ti, d, f"rAxO_{t}{d}")   # own piece on ring d of the enemy king
        for d in range(1, 8):
            add("AoA", ti, d, f"rAoA_{t}{d}")   # attacks on ring d of the own king
    for ti, t in enumerate(RING_T, 1):
        for d in range(0 if t != "K" else 1, 7):
            add("AxA", ti, d, f"rAxA_{t}{d}")   # attacks on ring d of the enemy king (0 = check)
    # variant B: ring groups 1..4, 5+ times sector
    for ti, t in enumerate(RING_T[:5], 1):
        for c in range(1, 16):
            if c != RING_BREF:
                add("BoO", ti, c, f"rBoO_{t}{_bname(c)}")
                add("BxO", ti, c, f"rBxO_{t}{_bname(c)}")
            add("BoA", ti, c, f"rBoA_{t}{_bname(c)}")
    for ti, t in enumerate(RING_T, 1):
        for c in range(0 if t != "K" else 1, 16):
            if c != RING_BREF:
                add("BxA", ti, c, f"rBxA_{t}{_bname(c)}")
    # variant C: king zone buckets
    zn = [f"rZn{n}" for n in range(1, 5)] + [f"rZq{n}" for n in range(1, 5)] + [f"rZs{n}" for n in range(1, 6)]
    zi = {}
    for n in zn:
        zi[n] = len(names)
        names.append(n)
    trash = len(names)
    tabs = {}
    for key, size in (("R", 8), ("C", 4), ("AoO", 8), ("AxO", 8), ("AoA", 8), ("AxA", 8),
                      ("BoO", 16), ("BxO", 16), ("BoA", 16), ("BxA", 16)):
        tabs[key] = [None] + [[maps[key].get(ti, {}).get(i, trash) for i in range(size)] for ti in range(1, 7)]
    return names, tabs, zi, trash


RING_NAMES, RING_TAB, RING_ZI, RING_TRASH = _ring_layout()


def ring_side(board: chess.Board, c: bool) -> tuple[list, int, int]:
    """Counts of side c (the trash slot at the end); returns them, the attacks of all pieces, the attacks
    of the pieces other than the king."""
    v = [0] * (RING_TRASH + 1)
    o = int(c)
    ko, kx = board.king(c), board.king(not c)
    rrel = RING_RREL[o]
    cho, chx = RING_CHEB[ko], RING_CHEB[kx]
    bo, bx = RING_BCELL[o][ko], RING_BCELL[1 - o][kx]
    cent = RING_CENT
    T = RING_TAB
    zone = RING_K01[kx]
    allatt = nkatt = natt = 0
    for t in range(1, 7):
        tR, tC = T["R"][t], T["C"][t]
        tAoA, tAxA, tBoA, tBxA = T["AoA"][t], T["AxA"][t], T["BoA"][t], T["BxA"][t]
        if t < 6:
            tAoO, tAxO, tBoO, tBxO = T["AoO"][t], T["AxO"][t], T["BoO"][t], T["BxO"][t]
        for sq in bits(board.pieces_mask(t, c)):
            if t < 6:
                v[tAoO[cho[sq]]] += 1
                v[tAxO[chx[sq]]] += 1
                v[tBoO[bo[sq]]] += 1
                v[tBxO[bx[sq]]] += 1
            att = board.attacks_mask(sq)
            allatt |= att
            if t < 6:
                nkatt |= att
                if t > 1 and att & zone:
                    natt += 1
            b = att
            while b:
                lsb = b & -b
                s = lsb.bit_length() - 1
                b ^= lsb
                v[tR[rrel[s]]] += 1
                v[tC[cent[s]]] += 1
                v[tAoA[cho[s]]] += 1
                v[tAxA[chx[s]]] += 1
                v[tBoA[bo[s]]] += 1
                v[tBxA[bx[s]]] += 1
    zi = RING_ZI
    if natt:
        v[zi[f"rZn{min(natt, 4)}"]] += 1
        if board.pieces_mask(chess.QUEEN, c):
            v[zi[f"rZq{min(natt, 4)}"]] += 1
    return v, allatt, nkatt


def ring_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """Ring features, side to move minus other (see the docstring)."""
    side = {}
    for c in (chess.WHITE, chess.BLACK):
        side[c] = ring_side(board, c)
    for c in (chess.WHITE, chess.BLACK):
        safe = (RING_K1[board.king(not c)] & side[c][1] & ~side[not c][2]).bit_count()
        if safe:
            side[c][0][RING_ZI[f"rZs{min(safe, 5)}"]] += 1
    m, x = side[board.turn][0], side[not board.turn][0]
    return {n: m[i] - x[i] for i, n in enumerate(RING_NAMES)}, 0


# set ring2: passed pawns on rings, products of the king ring attacks (see the docstring)
RING2_KV = [f"{t}{r}" for r in (1, 2) for t in "PNBRQ"]     # the attack vector on the enemy king's rings 1, 2
RING2_NAMES = ([f"rPr{r}" for r in range(2, 8)]
               + [f"rPo{r}_{g}" for r in range(2, 8) for g in range(5)]
               + [f"rPx{r}_{g}" for r in range(2, 8) for g in range(5)]
               + [f"rKq_{RING2_KV[i]}_{RING2_KV[j]}" for i in range(10) for j in range(i, 10)]
               + [f"rKd_{t}_{u}" for t in "PNBRQ" for u in "PNBRQ"])


def ring2_side(board: chess.Board, c: bool, passers: int) -> dict:
    f = dict.fromkeys(RING2_NAMES, 0)
    o = int(c)
    ko, kx = board.king(c), board.king(not c)
    for s in bits(passers):
        r = RING_RREL[o][s] + 1
        st = s + 8 if c else s - 8
        f[f"rPr{r}"] += 1
        g = min(RING_CHEB[ko][st], 5)
        if g < 5:
            f[f"rPo{r}_{g}"] += 1
        g = min(RING_CHEB[kx][st], 5)
        if g < 5:
            f[f"rPx{r}_{g}"] += 1
    chx = RING_CHEB[kx]
    a = [0] * 10
    for ti in range(5):
        for sq in bits(board.pieces_mask(ti + 1, c)):
            for s in bits(board.attacks_mask(sq) & (RING_K1[kx] | RING_K2[kx])):
                a[ti + 5 * (chx[s] - 1)] += 1
    for i in range(10):
        if a[i]:
            for j in range(i, 10):
                if a[j]:
                    f[f"rKq_{RING2_KV[i]}_{RING2_KV[j]}"] = a[i] * a[j]
    near = RING_K1[kx] | RING_K2[kx]
    dd = [(board.pieces_mask(u, not c) & near).bit_count() for u in range(1, 6)]
    for ti, t in enumerate("PNBRQ"):
        at = a[ti] + a[ti + 5]
        if at:
            for ui, u in enumerate("PNBRQ"):
                f[f"rKd_{t}_{u}"] = at * dd[ui]
    return f


def ring2_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """ring2 features, side to move minus other."""
    wpa, bpa = passed_sets(int(board.pieces(chess.PAWN, chess.WHITE)), int(board.pieces(chess.PAWN, chess.BLACK)))
    pas = {chess.WHITE: wpa, chess.BLACK: bpa}
    m, x = ring2_side(board, board.turn, pas[board.turn]), ring2_side(board, not board.turn, pas[not board.turn])
    return {n: m[n] - x[n] for n in RING2_NAMES}, 0


# set ring3: pawn structure as cells around every pawn, passer extensions (see the docstring)
R3_CELLS = ["OAh", "OBh", "EAh", "ESt", "ODf", "OPh", "OFw", "OAdj", "OSup", "EAdjA", "ELev"]
R3_PX = ["OccO", "OccE", "AttE", "DefO", "PathE", "PathA", "Free"]
RING3_NAMES = ([f"r3{c}{b}_{rc}" for c in R3_CELLS for b in (1, 2) for rc in range(4)]
               + [f"r3Bw_{rc}" for rc in range(4)]
               + [f"r3Pq_{i}{j}" for i in range(4) for j in range(i, 4)] + ["r3Pcon", "r3Pfar"]
               + [f"r3Pm{rc}_{mb}" for rc in range(4) for mb in range(4)]
               + [f"r3Ps{x}_{rc}" for x in R3_PX for rc in range(4)]
               + ["r3Pout", "r3Pout0"])
R3_RANK = [0xFF << (8 * r) for r in range(8)]
R3_FILE = [FILE_A << f for f in range(8)]


def r3_rc(rr: int) -> int:
    """Rank class of a pawn on relative rank rr (1..8): 2-3, 4, 5, 6-7."""
    return 0 if rr <= 3 else 1 if rr == 4 else 2 if rr == 5 else 3


def r3_ahead(r: int, c: bool) -> int:
    """The ranks ahead of (real) rank r for colour c."""
    m = 0
    for q in (range(r + 1, 8) if c else range(0, r)):
        m |= R3_RANK[q]
    return m


def r3_side(board: chess.Board, c: bool, passers: int) -> dict:
    f = dict.fromkeys(RING3_NAMES, 0)
    own = int(board.pieces(chess.PAWN, c))
    enp = int(board.pieces(chess.PAWN, not c))
    enpatt = pawn_attacks(board, not c)
    dr = 1 if c else -1
    for s in bits(own):
        fl, r = s & 7, s >> 3
        rr = r + 1 if c else 8 - r
        rc = r3_rc(rr)
        file = R3_FILE[fl]
        adj = (R3_FILE[fl - 1] if fl > 0 else 0) | (R3_FILE[fl + 1] if fl < 7 else 0)
        ah = r3_ahead(r, c)
        bh = ~(ah | R3_RANK[r]) & M64
        st = s + 8 * dr
        rb = R3_RANK[r - dr] if 0 <= r - dr < 8 else 0
        rf = R3_RANK[r + dr] if 0 <= r + dr < 8 else 0
        cnt = {"OAh": own & file & ah, "OBh": own & file & bh, "EAh": enp & file & ah,
               "ESt": enp & (1 << st) if 0 <= st < 64 else 0,
               "ODf": own & adj & rb, "OPh": own & adj & R3_RANK[r], "OFw": own & adj & rf,
               "OAdj": own & adj, "OSup": own & adj & (R3_RANK[r] | bh), "EAdjA": enp & adj & ah,
               "ELev": enp & adj & rf}
        for k, b in cnt.items():
            v = min(b.bit_count(), 2)
            if v:
                f[f"r3{k}{v}_{rc}"] += 1
        if not cnt["OSup"] and 0 <= st < 64 and (enpatt >> st) & 1 and not (passers >> s) & 1:
            f[f"r3Bw_{rc}"] += 1
    # passers
    if passers:
        opp = board.occupied_co[not c]
        mine = board.occupied_co[c]
        eatt = attacks(board, not c)
        oatt = attacks(board, c)
        if board.pieces_mask(chess.QUEEN, not c):
            mb = 4
        else:
            mat = 3 * (board.pieces_mask(chess.KNIGHT, not c) | board.pieces_mask(chess.BISHOP, not c)).bit_count() \
                + 5 * board.pieces_mask(chess.ROOK, not c).bit_count()
            mb = 0 if mat == 0 else 1 if mat <= 3 else 2 if mat <= 6 else 3
        kx = board.king(not c)
        enemy_moves = board.turn != c
        n = [0] * 4
        sqs = list(bits(passers))
        for s in sqs:
            fl, r = s & 7, s >> 3
            rr = r + 1 if c else 8 - r
            rc = r3_rc(rr)
            n[rc] += 1
            if mb < 4:
                f[f"r3Pm{rc}_{mb}"] += 1
            st = s + 8 * dr
            path = R3_FILE[fl] & r3_ahead(r, c)
            beyond = path & ~(1 << st)
            sb = 1 << st
            for x, cond in (("OccO", mine & sb), ("OccE", opp & sb), ("AttE", eatt & sb), ("DefO", oatt & sb),
                            ("PathE", opp & beyond), ("PathA", eatt & beyond),
                            ("Free", not (opp & path) and not (eatt & path))):
                if cond:
                    f[f"r3Ps{x}_{rc}"] += 1
            moves = 8 - rr if rr > 2 else 5
            promo = (56 if c else 0) + fl
            dk = RING_CHEB[kx][promo] - (1 if enemy_moves else 0)
            if dk > moves:
                f["r3Pout"] += 1
                if mb == 0:
                    f["r3Pout0"] += 1
        for i in range(4):
            for j in range(i, 4):
                f[f"r3Pq_{i}{j}"] = n[i] * n[j]
        files = [s & 7 for s in sqs]
        for i in range(len(sqs)):
            for j in range(i + 1, len(sqs)):
                if abs(files[i] - files[j]) == 1 and abs((sqs[i] >> 3) - (sqs[j] >> 3)) <= 1:
                    f["r3Pcon"] += 1
        if len(sqs) > 1 and max(files) - min(files) >= 3:
            f["r3Pfar"] = 1
    return f


def ring3_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """ring3 features, side to move minus other."""
    wpa, bpa = passed_sets(int(board.pieces(chess.PAWN, chess.WHITE)), int(board.pieces(chess.PAWN, chess.BLACK)))
    pas = {chess.WHITE: wpa, chess.BLACK: bpa}
    m, x = r3_side(board, board.turn, pas[board.turn]), r3_side(board, not board.turn, pas[not board.turn])
    return {n: m[n] - x[n] for n in RING3_NAMES}, 0


# set ring4: bishop pair, attacks on pieces (mover's and the other's separately), safe mobility
R4_AT = "PNBRQK"
R4_VT = "PNBRQ"
R4_MT = "NBRQ"
RING4_NAMES = (["r4Bp", "r4BpP"]
               + [f"r4T{s}{a}{v}{d}" for s in "mo" for a in R4_AT for v in R4_VT for d in "du"]
               + [f"r4M{t}" for t in R4_MT] + [f"r4L{t}{k}" for t in R4_MT for k in range(3)])
R4_PT = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def r4_type_attacks(board: chess.Board, c: bool) -> list:
    """Attack unions of the piece types P N B R Q K of colour c."""
    out = []
    for pt in R4_PT:
        a = 0
        for sq in bits(int(board.pieces(pt, c))):
            a |= board.attacks_mask(sq)
        out.append(a)
    return out


def r4_side(board: chess.Board, c: bool, ta: list, tx: list) -> dict:
    """Pair and mobility of colour c (ta: its type attacks, tx: the other's)."""
    f = {}
    nb = len(board.pieces(chess.BISHOP, c))
    pair = 1 if nb >= 2 else 0
    f["r4Bp"] = pair
    f["r4BpP"] = pair * int(board.pawns).bit_count()
    own = board.occupied_co[c]
    bad = own | tx[0]
    for t, pt in zip(R4_MT, R4_PT[1:5]):
        tot = 0
        low = [0, 0, 0]
        for sq in bits(int(board.pieces(pt, c))):
            m = (board.attacks_mask(sq) & ~bad).bit_count()
            tot += m
            if m < 3:
                low[m] += 1
        f[f"r4M{t}"] = tot
        for k in range(3):
            f[f"r4L{t}{k}"] = low[k]
    return f


def r4_threats(board: chess.Board, c: bool, s: str, ta: list, tx: list) -> dict:
    """Attacks of colour c on the other's pieces, by attacker and victim type, defended or not; s = m / o."""
    f = {}
    defd = 0
    for a in tx:
        defd |= a
    for a, aa in zip(R4_AT, ta):
        for v, pt in zip(R4_VT, R4_PT[:5]):
            vic = aa & int(board.pieces(pt, not c))
            f[f"r4T{s}{a}{v}d"] = (vic & defd).bit_count()
            f[f"r4T{s}{a}{v}u"] = (vic & ~defd).bit_count()
    return f


def ring4_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """ring4 features: pair and mobility mover minus other, threats of the mover and of the other."""
    c = board.turn
    tm, to = r4_type_attacks(board, c), r4_type_attacks(board, not c)
    m, x = r4_side(board, c, tm, to), r4_side(board, not c, to, tm)
    f = {n: m[n] - x[n] for n in m}
    f.update(r4_threats(board, c, "m", tm, to))
    f.update(r4_threats(board, not c, "o", to, tm))
    return {n: f[n] for n in RING4_NAMES}, 0


EVSCAN_PARTS =("pstr", "zmob", "chks", "kpe", "pind", "fork", "comb", "imb")


def evscan_features(board: chess.Board, phase: int, check: bool) -> tuple[dict, int]:
    """All sets of evscan in one pass."""
    f = {}
    for s in EVSCAN_PARTS:
        g, _ = SETS[s][1](board, phase, False)
        f.update(g)
    return f, 0


SETS = {"pass": (PASS_NAMES, pass_features), "imb": (IMB_NAMES, imb_features), "katt": (KATT_NAMES, katt_features),
        "ptan": (TAN_NAMES, ptan_features), "kstan": (KS_NAMES, kstan_features),
        "comb": (COMB_NAMES, comb_features), "storm": (STORM_NAMES, storm_features),
        "threat": (THREAT_NAMES, threat_features), "shelq": (SHELQ_NAMES, shelq_features),
        "kcq": (KCQ_NAMES, kcq_features), "wmob": (WMOB_NAMES, wmob_features),
        "kshw": (SHELQ_NAMES + WMOB_NAMES, kshw_features),
        "pstr": (PSTR_NAMES, pstr_features), "zmob": (ZMOB_NAMES, zmob_features),
        "chks": (CHKS_NAMES, chks_features), "kpe": (KPE_NAMES, kpe_features),
        "pind": (PIND_NAMES, pind_features), "fork": (FORK_NAMES, fork_features),
        "ring": (RING_NAMES, ring_features), "ring2": (RING2_NAMES, ring2_features),
        "ring3": (RING3_NAMES, ring3_features),
        "ring4": (RING4_NAMES, ring4_features)}
SETS["evscan"] = ([n for s in EVSCAN_PARTS for n in SETS[s][0]], evscan_features)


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
                if isinstance(old, dict):
                    old = old[check]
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
