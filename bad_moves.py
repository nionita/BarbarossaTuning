"""Suspect moves of Barbarossa in its lost (or drawn) games of a PGN, optionally replayed with an engine."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pgn_games.py, also with python -I
from pgn_games import MATE_PAWNS, find_engine, read_games  # noqa: E402

HELP = """\
Finds the moves where the engine of interest (--engine regex, default barbarossa) went wrong, from the
evals in the PGN move comments (fastchess / cutechess; the eval is the mover's own view).

Drop: the engine's eval falls by more than --drop pawns between two of its consecutive moves, while the
first eval was above -(--lost) (not already lost). The suspect is the first of the two moves (its search
did not see what came); the line shows the suspect with its eval/depth/time, the opponent's reply with
the opponent's eval and its jump since the opponent's previous move (opponent's view), and the engine's
next move with the eval that shows the drop:

    drop -2.32  27...Nb7 +0.60/12 0.9s  ->  28.Rxg6 +4.75/13 (opp +0.65 -> +4.75)  ->  28...Kxg6 -1.72/20 7.1s

Per game a summary splits the decline of the engine's eval (from its best eval down to its first eval
<= -(--lost), or to its lowest; evals clamped to +-10) into big drops (> --drop) and small steps:
"tactical" when the big drops make at least half of it, "drift" when it came in many small steps
(positional, or a horizon too short for each step).

Replay (--engine-exe): every suspect position is analysed for --time seconds, before the move (best move,
score and PV in SAN) and after it (the played move's score from the mover's view, with the reply PV).
loss = before - after: a large loss means the replay engine finds a better move at that time ("miss
seen at more time"); a small one means the replay agrees with the move (the problem is later or beyond
its horizon too). Single PV only: Barbarossa has no MultiPV option (asking for it hangs python-chess).
An engine whose file name matches --engine gets "-l 5" (no log) unless --engine-arg is given.
Scores: pawns; mates as +M/-M (counted as +-100 in the arithmetic).

Selection: --draws adds drawn games, --games 5,15 restricts, --moves 15:27...Nb7,15:31...Kh7 replays
exactly these moves (game:label as printed) instead of the found drops.
Moves without an eval comment (book; cutechess writes none for some moves, e.g. at a ponder hit) are
skipped: a drop line then says "gap" and spans more than one opponent move."""

MOVE_SEL_RE = re.compile(r"^(\d+):(.+)$")


def fmt(x):
    if x is None:
        return "?"
    if abs(x) >= MATE_PAWNS:
        return "+M" if x > 0 else "-M"
    return f"{x:+.2f}"


def eng_label(m):
    t = f" {m.time:.1f}s" if m.time is not None else ""
    return f"{m.label()} {m.score_txt or '?'}/{m.depth if m.depth is not None else '?'}{t}"


def find_drops(g, me, drop, lost):
    """[(suspect index, next own index, delta)] in game g for engine me."""
    own = [i for i, m in enumerate(g.moves) if m.engine == me and m.score is not None]
    out = []
    for a, b in zip(own, own[1:]):
        e0, e1 = g.moves[a].score, g.moves[b].score
        if e0 > -lost and e1 - e0 < -drop:
            out.append((a, b, e1 - e0))
    return out


def opp_reply(g, a):
    """The opponent's reply after move a and its eval jump (opponent's view)."""
    if a + 1 >= len(g.moves):
        return "-"
    r = g.moves[a + 1]
    prev = g.moves[a - 1] if a >= 1 else None
    jump = ""
    if r.score is not None and prev is not None and prev.score is not None:
        jump = f" (opp {fmt(prev.score)} -> {fmt(r.score)})"
    return f"{r.label()} {r.score_txt or '?'}/{r.depth if r.depth is not None else '?'}{jump}"


def decline(g, me, drop, lost):
    """(from eval, to eval, big part, small part, n big, n small): the engine's decline from its best eval
    down to the first eval <= -lost (or to its lowest eval), evals clamped to +-10."""
    own = [max(-10.0, min(10.0, m.score)) for m in g.moves if m.engine == me and m.score is not None]
    if len(own) < 2:
        return None
    k = next((i for i, e in enumerate(own) if e <= -lost), None)
    if k is None:
        k = min(range(len(own)), key=lambda i: own[i])
    imax = max(range(k + 1), key=lambda i: own[i])
    big = small = 0.0
    nb = ns = 0
    for x, y in zip(own[imax:k], own[imax + 1:k + 1]):
        d = y - x
        if d < -drop:
            big -= d
            nb += 1
        elif d < 0:
            small -= d
            ns += 1
    return own[imax], own[k], big, small, nb, ns


def score_pawns(score):
    """python-chess PovScore (already from one side) -> pawns, mates +-MATE_PAWNS."""
    if score.is_mate():
        return MATE_PAWNS if score.mate() > 0 else -MATE_PAWNS
    return score.score() / 100.0


def score_txt(score):
    if score.is_mate():
        m = score.mate()
        return f"+M{m}" if m > 0 else f"-M{-m}"
    return f"{score.score() / 100:+.2f}"


def replay(engine, m, secs, pv_len, drop):
    import chess
    import chess.engine
    b = chess.Board(m.fen)
    mover = b.turn
    lim = chess.engine.Limit(time=secs)
    i0 = engine.analyse(b, lim)
    s0 = i0["score"].pov(mover)
    pv0 = i0.get("pv", [])
    b2 = b.copy()
    b2.push(chess.Move.from_uci(m.uci))
    if b2.is_game_over():
        print("      game over after the move")
        return
    i1 = engine.analyse(b2, lim)
    s1 = i1["score"].pov(mover)
    pv1 = i1.get("pv", [])
    best = b.san(pv0[0]) if pv0 else "?"
    loss = score_pawns(s0) - score_pawns(s1)
    print(f"      before: d{i0.get('depth')} best {best} {score_txt(s0)}  {b.variation_san(pv0[:pv_len]) if pv0 else ''}")
    print(f"      after {m.san}: d{i1.get('depth')} {score_txt(s1)} (mover's view)  {b2.variation_san(pv1[:pv_len]) if pv1 else ''}")
    same = bool(pv0) and pv0[0].uci() == m.uci
    if same:
        verdict = "replay plays the same move"
    elif loss > drop:
        verdict = f"miss: the replay prefers {best} by {loss:.2f}"
    else:
        verdict = f"replay prefers {best}, but by less than {drop}"
    print(f"      loss {loss:+.2f}  {verdict}")


def main():
    ap = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn")
    ap.add_argument("--engine", default="barbarossa", help="regex for the engine of interest (default barbarossa)")
    ap.add_argument("--drop", type=float, default=0.6, help="eval drop in pawns between own moves (default 0.6)")
    ap.add_argument("--lost", type=float, default=4.0, help="no drops from evals <= -lost (default 4.0)")
    ap.add_argument("--draws", action="store_true", help="also drawn games")
    ap.add_argument("--games", default="", help="only these game numbers, e.g. 5,15")
    ap.add_argument("--moves", default="", help="replay exactly these moves: game:label,... e.g. 15:27...Nb7")
    ap.add_argument("--engine-exe", default="", help="UCI engine for replays (none: no replay)")
    ap.add_argument("--engine-arg", action="append", default=None, help="argument for the replay engine (repeatable)")
    ap.add_argument("--engine-cwd", default="", help="working directory of the replay engine (default: a temp dir)")
    ap.add_argument("--hash", type=int, default=64, help="Hash MB for the replay engine (default 64)")
    ap.add_argument("--time", type=float, default=5.0, help="replay seconds per position (default 5)")
    ap.add_argument("--pv", type=int, default=10, help="PV moves to print (default 10)")
    ap.add_argument("--plies", action="store_true", help="also print the engine's eval/depth per move of each game")
    args = ap.parse_args()

    only = {int(x) for x in args.games.split(",") if x.strip()}
    wanted = {}
    for item in filter(None, (x.strip() for x in args.moves.split(","))):
        mm = MOVE_SEL_RE.match(item)
        if not mm:
            sys.exit(f"bad --moves item {item!r}, expected game:label like 15:27...Nb7")
        wanted.setdefault(int(mm.group(1)), set()).add(mm.group(2))
    if wanted:
        only |= set(wanted)

    engine = None
    if args.engine_exe:
        import chess.engine
        eargs = args.engine_arg
        if eargs is None:
            eargs = ["-l", "5"] if re.search(args.engine, os.path.basename(args.engine_exe), re.IGNORECASE) else []
        cwd = args.engine_cwd or tempfile.mkdtemp(prefix="bad_moves_")
        engine = chess.engine.SimpleEngine.popen_uci([args.engine_exe] + eargs, cwd=cwd)
        if "Hash" in engine.options:
            engine.configure({"Hash": args.hash})
        print(f"replay engine {engine.id.get('name', args.engine_exe)} {' '.join(eargs)}, {args.time}s per position, cwd {cwd}")

    try:
        n = 0
        for g in read_games(args.pgn):
            if only and g.index not in only:
                continue
            ours = find_engine([g.white, g.black], args.engine)
            if not ours:
                continue
            me = ours[0]
            s = g.score_of(me)
            if not wanted and not (s == 0.0 or (args.draws and s == 0.5)):
                continue
            n += 1
            print(f"\n=== game {g.index}: {g.white} - {g.black} {g.result} ({len(g.moves)} plies, {g.termination()})")
            print(f"    FEN {g.moves[0].fen}")
            if wanted:
                sel = [(i, None, None) for i, m in enumerate(g.moves) if m.label() in wanted.get(g.index, ())]
                missing = wanted.get(g.index, set()) - {g.moves[i].label() for i, _, _ in sel}
                if missing:
                    print(f"    not found: {', '.join(sorted(missing))}")
            else:
                sel = find_drops(g, me, args.drop, args.lost)
                dc = decline(g, me, args.drop, args.lost)
                if dc:
                    hi, lo, big, small, nb, ns = dc
                    tot = big + small
                    kind = "tactical" if tot > 0 and big >= tot / 2 else "drift"
                    print(f"    {me} eval {fmt(hi)} -> {fmt(lo)}: big drops {big:.2f} ({nb}), small steps {small:.2f} ({ns}) -> {kind}")
                if not sel:
                    print(f"    no drop > {args.drop} before -{args.lost}")
            for a, b, delta in sel:
                m = g.moves[a]
                if b is not None:
                    dt = f"{delta:+.2f}" if abs(g.moves[b].score) < MATE_PAWNS else "to mate"
                    gap = f"  (gap: {b - a - 2} plies without eval)" if b - a > 2 else ""
                    print(f"  drop {dt}  {eng_label(m)}  ->  {opp_reply(g, a)}  ->  {eng_label(g.moves[b])}{gap}")
                else:
                    print(f"  move {eng_label(m)}  ->  {opp_reply(g, a)}")
                if engine is not None:
                    replay(engine, m, args.time, args.pv, args.drop)
            if args.plies:
                print("    " + " ".join(f"{m.label()}[{'*' if m.engine == me else ''}{m.score_txt or '-'}/{m.depth or '-'}]"
                                         for m in g.moves))
        print(f"\n{n} games analysed")
    finally:
        if engine is not None:
            engine.quit()


if __name__ == "__main__":
    main()
