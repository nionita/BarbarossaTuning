from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ul = _load("uci_label")
cs = _load("chilo_sample")


class ParseInfoTests(unittest.TestCase):
    def test_barbarossa_order(self) -> None:
        r = ul.parse_info("info score cp 180 depth 16 seldepth 22 time 38 nodes 18330 nps 482000 pv g5h4 g2h3\n")
        self.assertEqual(r, (16, 180, 18330, 38))

    def test_stockfish_order(self) -> None:
        r = ul.parse_info("info depth 10 seldepth 14 multipv 1 score cp -31 nodes 12000 nps 900000 hashfull 1 "
                          "tbhits 0 time 13 pv e2e4 e7e5")
        self.assertEqual(r, (10, -31, 12000, 13))

    def test_mate(self) -> None:
        self.assertEqual(ul.parse_info("info score mate 3 depth 6 seldepth 14 time 58 nodes 66196 pv f2f6")[1], 3000)
        self.assertEqual(ul.parse_info("info depth 7 score mate -2 nodes 5 time 1 pv a1a2")[1], -3000)

    def test_clamp(self) -> None:
        self.assertEqual(ul.parse_info("info score cp 18288 depth 1 seldepth 1 time 0 nodes 1 pv g1g6")[1], 3000)
        self.assertEqual(ul.parse_info("info score cp -5000 depth 1 nodes 1")[1], -3000)

    def test_bounds_ignored(self) -> None:
        self.assertIsNone(ul.parse_info("info depth 12 seldepth 15 score cp 40 lowerbound nodes 1 time 1 pv e2e4"))
        self.assertIsNone(ul.parse_info("info score cp 40 upperbound depth 12 nodes 1 time 1 pv e2e4"))

    def test_other_lines_ignored(self) -> None:
        self.assertIsNone(ul.parse_info("info depth 1"))
        self.assertIsNone(ul.parse_info("info depth 3 currmove e2e4 currmovenumber 1"))
        self.assertIsNone(ul.parse_info("info string score cp 10 depth 3"))
        self.assertIsNone(ul.parse_info("info depth 5 multipv 2 score cp 10 nodes 1"))
        self.assertIsNone(ul.parse_info("bestmove e2e4"))
        self.assertIsNone(ul.parse_info("info score cp"))

    def test_missing_nodes(self) -> None:
        self.assertEqual(ul.parse_info("info depth 4 score cp 7"), (4, 7, -1, -1))

    def test_pick_depths(self) -> None:
        got = {1: (10, 5, 0), 2: (20, 50, 1), 4: (40, 500, 3)}
        self.assertEqual(ul.pick_depths(got, [1, 3, 4, 6]), [(10, 5, 0), (20, 50, 1), (40, 500, 3), (40, 500, 3)])
        self.assertEqual(ul.pick_depths({}, [6, 8]), [(0, 0, 0), (0, 0, 0)])


class ChiloTests(unittest.TestCase):
    def test_result_mover(self) -> None:
        self.assertEqual(cs.map_result("1", "b", "mover"), 2)
        self.assertEqual(cs.map_result("-1", "w", "mover"), 0)
        self.assertEqual(cs.map_result("0", "b", "mover"), 1)

    def test_result_white(self) -> None:
        self.assertEqual(cs.map_result("1", "w", "white"), 2)
        self.assertEqual(cs.map_result("1", "b", "white"), 0)
        self.assertEqual(cs.map_result("-1", "b", "white"), 2)
        self.assertEqual(cs.map_result("0", "w", "white"), 1)

    def test_result_bad(self) -> None:
        with self.assertRaises(ValueError):
            cs.map_result("2", "w", "mover")

    def test_pos_key(self) -> None:
        self.assertEqual(cs.pos_key("7Q/k4p2/2PK4/p4N2/P7/8/8/8/ b - - 0 1"), "7Q/k4p2/2PK4/p4N2/P7/8/8/8 b - -")
        self.assertEqual(cs.pos_key("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 12 40"), "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -")

    def test_phase(self) -> None:
        self.assertEqual(cs.game_phase("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"), 254)
        self.assertEqual(cs.game_phase("4k3/pp6/8/8/8/8/6PP/4K3"), 0)

    def test_quiet_flags(self) -> None:
        self.assertEqual(cs.quiet_flags("4k3/8/8/8/8/8/8/4KR2 b - - 0 1"), (False, False, False))
        self.assertEqual(cs.quiet_flags("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1"), (False, True, False))
        self.assertEqual(cs.quiet_flags("4k3/8/8/8/8/8/3n4/4K3 w - - 0 1"), (False, False, True))
        self.assertEqual(cs.quiet_flags("8/6R1/8/p6k/P4Q2/5K1P/1P4P1/8 b - - 0 50"), (True, False, False))

    def test_terminal_label(self) -> None:
        self.assertEqual(ul.terminal("8/6R1/8/p6k/P4Q2/5K1P/1P4P1/8 b - - 0 50"), 0)
        self.assertEqual(ul.terminal("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"), -3000)
        self.assertIsNone(ul.terminal("4k3/8/8/8/8/8/8/4KR2 b - - 0 1"))


if __name__ == "__main__":
    unittest.main()
