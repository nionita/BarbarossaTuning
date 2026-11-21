"""Shared PGN reading for the game analysis scripts (game_stats.py, time_log.py, bad_moves.py).

Reads fastchess and cutechess PGN with python-chess and parses the move comments:

    fastchess:  {+0.32/13 1.470s, n=581698, nps=395000, tbhits=0}
    cutechess:  {+0.32/13 1.5s}
    mate:       {+M5/20 0.4s}, {-M3/18 1.2s}
    book:       {book}
    last move:  {+M1/12 0.32s, White mates}   (the termination text after the numbers)

The score is the engine's own view (the side that made the move). The side to move comes from the game's FEN
(openings may start with Black to move), never from the ply parity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import chess
import chess.pgn

MATE_PAWNS = 100.0
EVAL_RE = re.compile(r"^\s*(?P<score>[+-]?M\d+|[+-]?\d+(?:\.\d+)?)/(?P<depth>\d+)\s+(?P<time>\d+(?:\.\d+)?)(?P<unit>ms|s)\b")
KV_RE = re.compile(r"\b(\w+)=(\d+)")


@dataclass
class Move:
    ply: int                # 0-based index in the game
    number: int             # full move number as printed in the PGN
    white: bool             # the mover
    engine: str             # the mover's name (White or Black tag)
    san: str
    uci: str
    fen: str                # position before the move
    score: float | None     # pawns, mover's view; mates as +-MATE_PAWNS
    score_txt: str | None   # as written, e.g. +0.32, -M3
    depth: int | None
    time: float | None      # seconds
    nodes: int | None
    nps: int | None
    book: bool = False

    def label(self) -> str:
        return f"{self.number}{'.' if self.white else '...'}{self.san}"


@dataclass
class Game:
    index: int              # 1-based position in the file
    tags: dict
    white: str
    black: str
    result: str
    moves: list = field(default_factory=list)
    reason: str = ""        # termination text of the last comment (e.g. "Black mates", "White loses on time")

    def score_of(self, name: str) -> float | None:
        r = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(self.result)
        if r is None:
            return None
        if name == self.white:
            return r
        if name == self.black:
            return 1.0 - r
        return None

    def termination(self) -> str:
        t = self.tags.get("Termination", "")
        return f"{t}: {self.reason}" if self.reason and t else (self.reason or t or "?")

    def time_loss(self) -> bool:
        return "time" in self.termination().lower()


def parse_score(s: str) -> float:
    if "M" in s:
        return -MATE_PAWNS if s.startswith("-") else MATE_PAWNS
    return float(s)


def parse_comment(c: str):
    """-> (score, score_txt, depth, time_s, nodes, nps, book, rest text)"""
    c = " ".join(c.split())
    if c.lower().startswith("book"):
        return None, None, None, None, None, None, True, c[4:].strip(" ,")
    m = EVAL_RE.match(c)
    if not m:
        return None, None, None, None, None, None, False, c
    t = float(m.group("time"))
    if m.group("unit") == "ms":
        t /= 1000.0
    kv = dict(KV_RE.findall(c))
    rest = c[m.end():]
    rest = KV_RE.sub("", rest)
    rest = ", ".join(p.strip() for p in rest.split(",") if p.strip())
    return (parse_score(m.group("score")), m.group("score"), int(m.group("depth")), t,
            int(kv["n"]) if "n" in kv else None, int(kv["nps"]) if "nps" in kv else None, False, rest)


def read_games(path: str):
    """Yields Game objects; games without moves are skipped."""
    with open(path, encoding="utf-8", errors="replace") as f:
        index = 0
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                return
            index += 1
            tags = dict(g.headers)
            game = Game(index, tags, tags.get("White", "?"), tags.get("Black", "?"), tags.get("Result", "*"))
            board = g.board()
            reason = ""
            for ply, node in enumerate(g.mainline()):
                mv = node.move
                score, txt, depth, t, nodes, nps, book, rest = parse_comment(node.comment or "")
                game.moves.append(Move(ply, board.fullmove_number, board.turn == chess.WHITE,
                                       game.white if board.turn == chess.WHITE else game.black,
                                       board.san(mv), mv.uci(), board.fen(), score, txt, depth, t, nodes, nps, book))
                if rest:
                    reason = rest
                board.push(mv)
            game.reason = reason
            if game.moves:
                yield game


def find_engine(names, pattern: str):
    """The names matching the regex pattern (case-insensitive)."""
    rx = re.compile(pattern, re.IGNORECASE)
    return sorted(n for n in set(names) if rx.search(n))


def time_control(tags: dict):
    """(base s, increment s) from a TimeControl tag like 60+1 or 240+2; None when not of that form."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)(?:\+(\d+(?:\.\d+)?))?\s*", tags.get("TimeControl", ""))
    if not m:
        return None
    return float(m.group(1)), float(m.group(2) or 0.0)


def fmt_score(x: float | None) -> str:
    if x is None:
        return "?"
    if abs(x) >= MATE_PAWNS:
        return "+M" if x > 0 else "-M"
    return f"{x:+.2f}"
