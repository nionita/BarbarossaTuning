"""Unit tests of the feature sets cast, kact, ract of hv_feat.py (finding 74) on hand-checked FENs.

    python -m unittest tests.test_hv_feat_mcyb
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess  # noqa: E402

import hv_feat as hf  # noqa: E402


def feats(setname: str, fen: str) -> dict:
    return hf.SETS[setname][1](chess.Board(fen), 128, False)[0]


def mirror(fen: str) -> str:
    return chess.Board(fen).mirror().fen()


class Cast(unittest.TestCase):
    def test_rights(self):
        # white has both rights, black only the king side
        f = feats("cast", "r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1")
        self.assertEqual((f["crK"], f["crQ"], f["castled"], f["kStuck"]), (0, 1, 0, 0))

    def test_castled_and_stuck(self):
        # white castled (Kg1, no rights), black king on e8 without rights: stuck; black to move
        f = feats("cast", "4k3/8/8/8/8/8/8/5RK1 b - - 0 1")
        self.assertEqual((f["castled"], f["kStuck"]), (-1, 1))

    def test_rights_kept_is_not_castled(self):
        f = feats("cast", "4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        self.assertEqual((f["crK"], f["castled"], f["kStuck"]), (1, 0, -1))


class Kact(unittest.TestCase):
    def test_distances(self):
        # white king d4 (centre: 3), black king h8 (corner: 0); pawns a2 (white), c5 (black, isolated)
        f = feats("kact", "7k/8/8/2p5/3K4/8/P7/8 w - - 0 1")
        self.assertEqual(f["kaCent"], 3)
        # nearest pawn: white c5 at 1 -> 6, black c5 at 5 -> 2 (a2 at 6 -> 1)
        self.assertEqual(f["kaNear"], 6 - 2)
        # enemy pawn: white c5 -> 6, black a2 at 7 -> 0
        self.assertEqual(f["kaOpp"], 6)
        # enemy weak pawn: c5 isolated for white -> 6; a2 isolated for black: distance 7 -> 0
        self.assertEqual(f["kaWeak"], 6)
        # pawns within 2: white c5 -> 1; black none
        self.assertEqual(f["kaMass"], 1)

    def test_no_pawns(self):
        f = feats("kact", "7k/8/8/8/3K4/8/8/8 w - - 0 1")
        self.assertEqual((f["kaNear"], f["kaOpp"], f["kaWeak"], f["kaMass"]), (0, 0, 0, 0))


class Ract(unittest.TestCase):
    def test_files_and_ranks(self):
        # white rooks d1, d3 (d-file open: rOpen 2, doubled 1), rook on the 7th: none; black rook a7 (rel rank 2)
        # with a black pawn a6 on its file: not open, not doubled; rook e2 black: relative rank 7 -> r7, fwd
        f = feats("ract", "4k3/r7/p7/8/8/3R4/4r3/3R2K1 w - - 0 1")
        self.assertEqual(f["rOpen"], 2 - 1)      # white d1, d3; black e2 (e-file open), a7 not
        self.assertEqual(f["rDbl"], 1)
        self.assertEqual(f["r7"], -1)
        self.assertEqual(f["rFwd"], -1)         # white d3 is rank 3: not beyond the own half; black e2 is


class Symmetry(unittest.TestCase):
    def test_mirror(self):
        fens = ["r3k2r/pp3ppp/2n5/3p4/3P4/2N5/PP3PPP/R3K2R w KQkq - 0 1",
                "6k1/5ppp/8/2p5/2PK4/8/r4PPP/3R4 b - - 0 1",
                "2r3k1/1R3pp1/p6p/8/3P4/6P1/5PKP/8 w - - 0 1"]
        for fen in fens:
            for s in ("cast", "kact", "ract"):
                self.assertEqual(feats(s, fen), feats(s, mirror(fen)), (s, fen))


if __name__ == "__main__":
    unittest.main()
