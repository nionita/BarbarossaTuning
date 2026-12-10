"""Unit tests of the evscan feature sets of hv_feat.py (pstr, zmob, chks, kpe, pind, fork) on hand-checked FENs.

    python -m unittest tests.test_hv_feat_evscan
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess  # noqa: E402

import hv_feat as hf  # noqa: E402


def feats(setname: str, fen: str) -> dict:
    return hf.SETS[setname][1](chess.Board(fen), 128, True)[0]


def mirror(fen: str) -> str:
    return chess.Board(fen).mirror().fen()


class Pstr(unittest.TestCase):
    def test_unopposed_and_candidates(self):
        # white c4, d4 unopposed (b7, e6 sentries), connected, candidates; h2 passed
        # black e6, b7 unopposed (relative rank 3 and 2), no supporters: not candidates
        f = feats("pstr", "4k3/1p6/4p3/8/2PP4/8/7P/4K3 w - - 0 1")
        self.assertEqual((f["uo3"], f["uo4"], f["uo5"]), (-2, 2, 0))
        self.assertEqual(f["uoConn"], 2)
        self.assertEqual((f["cand3"], f["cand4"]), (0, 2))
        self.assertEqual((f["pBehind"], f["pDist"]), (0, 0))

    def test_behind_and_distance(self):
        # a4 passed with a3 behind it (a3 is not passed: own pawn ahead), h4 passed: distance 7
        f = feats("pstr", "4k3/8/8/8/P6P/P7/8/4K3 w - - 0 1")
        self.assertEqual((f["pBehind"], f["pDist"]), (1, 7))
        self.assertEqual((f["uo3"], f["cand3"]), (1, 1))

    def test_symmetry(self):
        fen = "4k3/1p6/4p3/8/2PP4/8/7P/4K3 w - - 0 1"
        self.assertEqual(feats("pstr", fen), feats("pstr", mirror(fen)))


class Zmob(unittest.TestCase):
    def test_bishop_without_squares(self):
        # bishop a1 behind its own pawn on b2 (rank 2: not in the mobility area)
        f = feats("zmob", "4k3/8/8/8/8/8/1P6/B3K3 w - - 0 1")
        self.assertEqual((f["z0B"], f["z1B"], f["dirB"], f["dlB"]), (1, 0, 0, 1))

    def test_knight_one_square(self):
        # knight a1: b3 (enemy pawn, in the area), c2 attacked by the pawn
        f = feats("zmob", "4k3/8/8/8/8/1p6/8/N3K3 w - - 0 1")
        self.assertEqual((f["z0N"], f["z1N"]), (0, 1))

    def test_check_columns(self):
        _, old = hf.zmob_features(chess.Board("4k3/8/8/8/8/1p6/8/N3K3 w - - 0 1"), 128, True)
        self.assertEqual(old["ewMobilityKnight"], 1)


class Chks(unittest.TestCase):
    def test_safe_rook_check(self):
        f = feats("chks", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
        self.assertEqual((f["chR"], f["scR"], f["scT"], f["scM"]), (1, 1, 1, 1))
        self.assertEqual((f["chN"], f["chB"], f["chQ"]), (0, 0, 0))

    def test_unsafe_rook_check(self):
        # a8 is covered by the bishop on b7
        f = feats("chks", "4k3/1b6/8/8/8/8/8/R3K3 w - - 0 1")
        self.assertEqual((f["chR"], f["scR"], f["scM"]), (1, 0, 0))

    def test_other_side(self):
        f = feats("chks", "4k3/8/8/8/8/8/8/R3K3 b - - 0 1")
        self.assertEqual((f["chR"], f["scR"], f["scM"]), (-1, -1, 0))


class Kpe(unittest.TestCase):
    def test_kp_ending(self):
        # white a2, c2 isolated; white king e1 to c2: 2; black king e8 to c2: 6; no black pawns
        f = feats("kpe", "4k3/8/8/8/8/8/P1P5/4K3 w - - 0 1")
        self.assertEqual((f["kpeAtt"], f["kpeDef"], f["kpeNear"]), (-2, 6, -2))

    def test_zero_with_pieces(self):
        f = feats("kpe", "4k3/8/8/8/8/8/P1P5/4K1N1 w - - 0 1")
        self.assertEqual((f["kpeAtt"], f["kpeDef"], f["kpeNear"]), (0, 0, 0))


class Pind(unittest.TestCase):
    def test_pin_to_king(self):
        f = feats("pind", "4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1")
        self.assertEqual((f["pinK"], f["pinQ"]), (1, 0))

    def test_pin_to_queen_and_defence(self):
        f = feats("pind", "4k3/8/8/8/1b6/8/3N4/4Q1K1 w - - 0 1")
        self.assertEqual((f["pinK"], f["pinQ"], f["defd"], f["defP"]), (0, 1, 1, 0))

    def test_double_attack(self):
        # knights d3, f3 both attack e5
        f = feats("pind", "k7/8/8/8/8/3N1N2/8/4K3 w - - 0 1")
        self.assertEqual((f["dbl"], f["defd"]), (1, 0))


class Fork(unittest.TestCase):
    def test_pawn_push_fork(self):
        f = feats("fork", "4k3/8/3n1n2/8/4P3/8/8/4K3 w - - 0 1")
        self.assertEqual((f["fPM"], f["fPO"], f["ptM"], f["ptO"]), (1, 0, 2, 0))
        f = feats("fork", "4k3/8/3n1n2/8/4P3/8/8/4K3 b - - 0 1")
        self.assertEqual((f["fPM"], f["fPO"]), (0, 1))

    def test_unsafe_push(self):
        # e5 attacked by the queen on e7 and not defended: no fork, no push threat
        f = feats("fork", "4k3/4q3/3n1n2/8/4P3/8/8/4K3 w - - 0 1")
        self.assertEqual((f["fPM"], f["ptM"]), (0, 0))
        # e5 defended by the rook h5: the push is safe again
        f = feats("fork", "4k3/4q3/3n1n2/7R/4P3/8/8/4K3 w - - 0 1")
        self.assertEqual(f["fPM"], 1)

    def test_knight_fork(self):
        # Ng4-f6 attacks the king e8 and the rook h7
        f = feats("fork", "4k3/7r/8/8/6N1/8/8/4K3 w - - 0 1")
        self.assertEqual((f["nfM"], f["nfO"]), (1, 0))

    def test_evscan_has_all(self):
        f = feats("evscan", "4k3/7r/8/8/6N1/8/8/4K3 w - - 0 1")
        self.assertEqual(sorted(f), sorted(hf.SETS["evscan"][0]))


if __name__ == "__main__":
    unittest.main()
