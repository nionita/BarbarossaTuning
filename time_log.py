"""Time use of Barbarossa from its UCI log (Info level), or from the move comments of a PGN."""

from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
from dataclasses import dataclass, field

HELP = """\
Input: a Barbarossa UCI log barbarossa-<version>-<branch>-<start>-<pid>.log written at Info level (branch
builds log at Info by default; -l 5 writes no search lines), or a PGN (fastchess / cutechess comments).

Log parsing: a search starts at the exact line "searchTheTree starts draft 1" (not a prefix match: "draft 1"
is also the prefix of drafts 10-19) and ends at "[Output]: bestmove". Per search:
  clock    the first "Time = <ms>" line (time left on Barbarossa's clock when the search started)
  think    log time of bestmove - log time of the draft 1 line (the GUI's overhead is not in it)
  draft    the last "Draft N Score S path [...] ms X used Y" line (N = completed draft)
  plan     compTime (ms/mx/mxr) of the first draft: ms = planned time, mx = hard limit
  factor   the last "Time factors (reds/redp)" reds value (time stretch from score drops / instability)
Games: a new game starts at an Info line "New game" or when the clock jumps up by more than --jump seconds
(--jump 0: only at "New game"; with moves-to-go time controls the clock jumps inside a game, raise it).

Output per game: moves, clock at the first and at the last move, total think time, average draft; per
block of --block moves: clock at the block start, think avg / max, draft avg, planned time avg, score of
the first and last move (centipawns, Barbarossa's view). Then the long moves (think > --long s, default
3x the log's mean think): clock, think, plan (ms of the first compTime), mx (hard limit of the last
compTime: it moves during the search), "MX" when the think reached 97% of mx (the hard limit cut it),
the time factor, the score path (first..min..last draft), the draft, move and score reached within the
planned time ("at plan"), CHANGED / same: whether the extra time changed the move played, and the best
move per draft range ("a8b8 d10-24": best from draft 10 to 24; SAN from the root FEN when python-chess
is installed).

PGN input: per game and engine (--engine regex, default barbarossa) moves, think time from the comments,
the clock left at the end estimated from the TimeControl tag (upper bound: GUI overhead not counted),
blocks and long moves as above (no plan, mx or factor: the PGN has none). Moves without a time comment
(book, cutechess at some ponder hits) are not counted, which makes the clock estimate too high."""

LINE_RE = re.compile(r"^(\d+) \[(\w*)\]: (.*)$")
DRAFT_RE = re.compile(r"^Draft (\d+) Score (-?\d+) path \[([^\]]*)\] ms (\d+) used (\d+)")
COMP_RE = re.compile(r"^compTime \(ms/mx/mxr\): (\d+) / (\d+) / (\d+)")
FACT_RE = re.compile(r"^Time factors \(reds/redp\): ([\d.]+) / ([\d.]+)")
FEN_RE = re.compile(r"^NoEval \|([^|]*)\|")


@dataclass
class Search:
    start: int
    clock: int | None = None
    drafts: list = field(default_factory=list)   # (draft, score, best move, used ms)
    comp: tuple | None = None                    # first compTime (ms, mx, mxr)
    comp_last: tuple | None = None               # last compTime
    reds: float | None = None
    end: int | None = None
    best: str = ""
    fen: str | None = None
    new_game: bool = False

    @property
    def think(self):
        return (self.end - self.start) / 1000.0

    @property
    def draft(self):
        return self.drafts[-1][0] if self.drafts else 0

    @property
    def score(self):
        return self.drafts[-1][1] if self.drafts else None


def parse_log(path):
    searches = []
    cur = None
    new_game = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE_RE.match(line.rstrip("\r\n"))
            if not m:
                continue
            t, kind, msg = int(m.group(1)), m.group(2), m.group(3)
            if msg == "New game":
                new_game = True
                continue
            if msg == "searchTheTree starts draft 1":
                cur = Search(t, new_game=new_game)
                new_game = False
                continue
            if cur is None:
                continue
            if kind == "Output" and msg.startswith("bestmove"):
                cur.end = t
                parts = msg.split()
                cur.best = parts[1] if len(parts) > 1 else ""
                searches.append(cur)
                cur = None
                continue
            if kind != "Info":
                continue
            if cur.clock is None and msg.startswith("Time = "):
                cur.clock = int(msg.split()[2])
            elif cur.fen is None and msg.startswith("NoEval |"):
                fm = FEN_RE.match(msg)
                if fm:
                    b, _, rest = fm.group(1).partition(" ")
                    cur.fen = b.rstrip("/") + " " + rest
            else:
                dm = DRAFT_RE.match(msg)
                if dm:
                    path_ = dm.group(3).split(",")
                    cur.drafts.append((int(dm.group(1)), int(dm.group(2)), path_[0] if path_ else "", int(dm.group(5))))
                    continue
                cm = COMP_RE.match(msg)
                if cm:
                    cur.comp_last = tuple(int(x) for x in cm.groups())
                    if cur.comp is None:
                        cur.comp = cur.comp_last
                    continue
                fm = FACT_RE.match(msg)
                if fm:
                    cur.reds = float(fm.group(1))
    return searches


def split_games(searches, jump_ms):
    games = []
    for s in searches:
        start = not games or s.new_game
        if not start and jump_ms > 0 and s.clock is not None:
            prev = games[-1][-1].clock
            start = prev is not None and s.clock > prev + jump_ms
        if start:
            games.append([])
        games[-1].append(s)
    return games


def best_ranges(drafts):
    """[(move, first draft, last draft)] of the best move per draft."""
    out = []
    for d, _, mv, _ in drafts:
        if out and out[-1][0] == mv:
            out[-1][2] = d
        else:
            out.append([mv, d, d])
    return out


def san_of(fen, uci):
    try:
        import chess
        b = chess.Board(fen)
        return b.san(chess.Move.from_uci(uci))
    except Exception:
        return uci


def fmt_ranges(s):
    rs = best_ranges(s.drafts)
    txt = ", ".join(f"{mv} d{a}-{b}" if a != b else f"{mv} d{a}" for mv, a, b in rs[-4:])
    if len(rs) > 4:
        txt = "... " + txt
    changed = len(rs) > 1
    last = rs[-1] if rs else None
    if last and s.fen:
        txt += f"  (best {san_of(s.fen, last[0])} since draft {last[1]})"
    return txt, changed


def report_log(args):
    searches = parse_log(args.input)
    if not searches:
        sys.exit("no searches found (Info level log needed)")
    games = split_games(searches, int(args.jump * 1000))
    thinks = [s.think for s in searches]
    long_s = args.long if args.long > 0 else 3 * statistics.mean(thinks)
    print(f"{args.input}: {len(searches)} searches, {len(games)} games, mean think {statistics.mean(thinks):.2f}s")
    for gi, g in enumerate(games, 1):
        c0, c1 = g[0].clock, g[-1].clock
        print(f"\n== game {gi}: {len(g)} moves, clock {c0 / 1000 if c0 is not None else '?'}s -> "
              f"{c1 / 1000 if c1 is not None else '?'}s at the last move, total think {sum(s.think for s in g):.0f}s, "
              f"draft avg {statistics.mean(s.draft for s in g):.1f}")
        for i in range(0, len(g), args.block):
            ch = g[i:i + args.block]
            plans = [s.comp[0] for s in ch if s.comp]
            ck = f"{ch[0].clock / 1000:6.1f}s" if ch[0].clock is not None else "     ?"
            print(f"  moves {i + 1:3}-{i + len(ch):3}: clock {ck}  think avg {statistics.mean(s.think for s in ch):5.2f}s"
                  f" max {max(s.think for s in ch):5.2f}s  draft avg {statistics.mean(s.draft for s in ch):4.1f}"
                  f"  plan avg {statistics.mean(plans) / 1000 if plans else 0:5.2f}s  score {ch[0].score}..{ch[-1].score}")
    print(f"\nLong moves (think > {long_s:.1f}s):")
    for gi, g in enumerate(games, 1):
        for i, s in enumerate(g, 1):
            if s.think <= long_s:
                continue
            ms = s.comp[0] if s.comp else None
            mx = s.comp_last[1] if s.comp_last else None
            hit = "MX" if mx and s.think * 1000 >= 0.97 * mx else "  "
            ranges, changed = fmt_ranges(s)
            sc = [d[1] for d in s.drafts]
            path = f"{sc[0]}..{min(sc)}..{sc[-1]}" if sc else "?"
            at = [d for d in s.drafts if ms is not None and d[3] <= ms]
            at_plan = f"d{at[-1][0]} {at[-1][2]} {at[-1][1]}" if at else "-"
            changed = changed and bool(at) and at[-1][2] != s.drafts[-1][2]
            print(f"  game {gi} move {i:3}: clock {s.clock / 1000 if s.clock is not None else 0:6.1f}s think {s.think:5.1f}s"
                  f" plan {ms / 1000 if ms else 0:5.1f}s mx {mx / 1000 if mx else 0:5.1f}s {hit}"
                  f" factor {s.reds if s.reds is not None else 0:4.2f} draft {s.draft} score {path}"
                  f"  at plan {at_plan} -> {'CHANGED' if changed else 'same'}: {ranges}")


def report_pgn(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also with python -I
    from pgn_games import find_engine, read_games, time_control
    games = list(read_games(args.input))
    names = {g.white for g in games} | {g.black for g in games}
    ours = find_engine(names, args.engine)
    if not ours:
        sys.exit(f"no engine matches '{args.engine}' in {sorted(names)}")
    rows = []
    for g in games:
        for name in ours:
            if name not in (g.white, g.black):
                continue
            ms = [m for m in g.moves if m.engine == name and m.time is not None]
            if ms:
                rows.append((g, name, ms))
    times = [m.time for _, _, ms in rows for m in ms]
    long_s = args.long if args.long > 0 else 3 * statistics.mean(times)
    print(f"{args.input}: {len(rows)} games of {', '.join(ours)}, mean think {statistics.mean(times):.2f}s")
    for g, name, ms in rows:
        tc = time_control(g.tags)
        used = 0.0
        clocks = []
        for k, m in enumerate(ms):
            clocks.append(tc[0] + tc[1] * k - used if tc else None)
            used += m.time
        end = f"{tc[0] + tc[1] * len(ms) - used:.1f}s" if tc else "?"
        print(f"\n== game {g.index}: {name} vs {g.black if name == g.white else g.white} {g.result}, {len(ms)} moves,"
              f" clock at the end <= {end}, total think {used:.0f}s, depth avg {statistics.mean(m.depth for m in ms):.1f}")
        for i in range(0, len(ms), args.block):
            ch = ms[i:i + args.block]
            ck = f"{clocks[i]:6.1f}s" if clocks[i] is not None else "     ?"
            print(f"  moves {i + 1:3}-{i + len(ch):3}: clock {ck}  think avg {statistics.mean(m.time for m in ch):5.2f}s"
                  f" max {max(m.time for m in ch):5.2f}s  depth avg {statistics.mean(m.depth for m in ch):4.1f}"
                  f"  score {ch[0].score_txt}..{ch[-1].score_txt}")
    print(f"\nLong moves (think > {long_s:.1f}s):")
    for g, name, ms in rows:
        for m in ms:
            if m.time > long_s:
                print(f"  game {g.index} {m.label():12} think {m.time:5.1f}s depth {m.depth} score {m.score_txt}")


def main():
    ap = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Barbarossa UCI log (Info level) or a PGN (*.pgn)")
    ap.add_argument("--block", type=int, default=10, help="moves per block (default 10)")
    ap.add_argument("--long", type=float, default=0.0, help="long move threshold in s (default 3x mean think)")
    ap.add_argument("--jump", type=float, default=20.0, help="log: clock jump up (s) that starts a new game (default 20)")
    ap.add_argument("--engine", default="barbarossa", help="PGN: regex for the engine (default barbarossa)")
    args = ap.parse_args()
    if args.input.lower().endswith(".pgn"):
        report_pgn(args)
    else:
        report_log(args)


if __name__ == "__main__":
    main()
