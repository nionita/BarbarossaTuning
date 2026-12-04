"""Finish a data run of run_uci_games.ps1 (gauntlet or self play): copy, check, time losses, split, join, summary.

A data run is a folder <run> as run_uci_games.ps1 writes it: command.txt (the fastchess command), openings.txt,
games.pgn, fastchess.log and one data folder per Barbarossa version (eng, eng2: the -d files). This script

1. copies the folder (--copy-from <folder>) to <raw>/<run>, after checking that the copy at the source is finished
   (total size stable for --stable seconds), or works on <raw>/<run> as it is (no --copy-from);
2. checks the games: the count in games.pgn against the rounds of command.txt, games without a result;
3. time losses: timeouts.pgn (the games lost on time) and per game the loser, the number of legal moves in the
   final position (1 = a forced move), the overrun;
4. score of every Barbarossa version per opponent (from the PGN);
5. join (uci_data.py): a gauntlet per Barbarossa version and opponent, with the PGN split by opponent into
   pgn-opp/<Opp>.pgn (two versions: pgn-<version>/<Opp>.pgn), source <prefix><Opp>; self play (only Barbarossa
   versions) per version on all games, source <prefix>. Games between two Barbarossa versions of a gauntlet are
   not joined. --prefix gives one prefix per version, in the order of command.txt;
6. writes summary.txt into the run folder (also printed): the numbers for the DATA.md and RUNS.md rows.
--root joins the roots of the searches instead of their leaves (uci_data.py --root) on a stored run (no
--copy-from): the split PGNs and the summary go to the output folder (pgn-<run>, summary-<run>.txt), the run
folder stays as it is.

Barbarossa versions are the engines started with -d (args of command.txt); their data folder is the basename of
their dir=. Paths have no defaults for shares; the raw and the output folder default to the usual places.

Examples:
    python finish_data_run.py ug-mbgp-a --copy-from <share>\\ug-mbgp-a --prefix um
    python finish_data_run.py sp-odds-a --prefix so10,so20
    python finish_data_run.py ug-mbgp-a --prefix um --no-join        (only check and summary)
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import time

import chess
import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def parse_command(path):
    """The engines (name, args, dir) and the tournament settings of a command.txt."""
    txt = open(path, encoding="utf-8-sig").read().strip()
    toks = [t[1:-1] if t.startswith('"') and t.endswith('"') else t for t in re.findall(r'"[^"]*"|\S+', txt)]
    # older command.txt files did not quote values with spaces ("args=-l 5 -d" as three tokens): inside an
    # engine, a token without "=" that is no fastchess option continues the previous value
    fc_opts = {"-engine", "-each", "-tournament", "-seeds", "-rounds", "-games", "-repeat", "-concurrency",
               "-openings", "-pgnout", "-log", "-ratinginterval", "-recover", "-sprt", "-config", "-draw",
               "-resign", "-maxmoves", "-output", "-epdout", "-variant", "-autosaveinterval", "-event", "-site"}
    engines, opts, cur, last = [], {}, None, None
    i = 1                                   # toks[0] is fastchess itself
    while i < len(toks):
        t = toks[i]
        if t == "-engine":
            cur, last = {}, None
            engines.append(cur)
        elif t in fc_opts or (cur is None and t.startswith("-")):
            cur = None
            opts[t] = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith("-") else ""
        elif cur is not None and "=" in t:
            last, v = t.split("=", 1)
            cur[last] = v
        elif cur is not None and last is not None:
            cur[last] += " " + t
        i += 1
    return engines, opts


def split_games(pgn_text):
    return [g for g in re.split(r'(?=\[Event )', pgn_text) if g.strip()]


def tag(g, name):
    m = re.search(r'\[%s "([^"]*)"\]' % name, g)
    return m.group(1) if m else None


def run_join(data_dir, pgn, engine, out, name, shards, root=False):
    cmd = [sys.executable, "-I", os.path.join(HERE, "uci_data.py"), "--data", data_dir, "--pgn", pgn,
           "--engine", engine, "--out", out, "--name", name, "--shards", str(shards)] + (["--root"] if root else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"uci_data.py failed for {name}:\n{r.stdout}\n{r.stderr}")
    res = {"name": name, "positions": 0, "moves": None, "rows": None}
    for line in r.stdout.splitlines():
        m = re.match(r"moves of .*?: (\d+), with a row: (\d+)", line)
        if m:
            res["moves"], res["rows"] = int(m.group(1)), int(m.group(2))
        m = re.match(r".*-filt\.csv: \d+ games, (\d+) positions", line)
        if m:
            res["positions"] += int(m.group(1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name (folder name)")
    ap.add_argument("--copy-from", help="the finished run folder to copy (e.g. on the transfer share)")
    ap.add_argument("--raw", default=r"C:\Learn\Data\raw\games", help="folder of the stored runs")
    ap.add_argument("--out", default=r"C:\Learn\Tune\hvar\ugdata", help="output folder of the join")
    ap.add_argument("--prefix", help="source prefix per Barbarossa version, comma separated (gauntlet: + opponent)")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--stable", type=int, default=20, help="seconds the source size must stay the same")
    ap.add_argument("--no-join", action="store_true", help="only checks, time losses and scores")
    ap.add_argument("--root", action="store_true", help="join the roots instead of the leaves (stored run only)")
    a = ap.parse_args()
    if a.root and a.copy_from:
        sys.exit("--root works on a stored run only (no --copy-from)")

    run_dir = os.path.join(a.raw, a.run)
    if a.copy_from:
        if os.path.exists(run_dir):
            sys.exit(f"{run_dir} exists already (stored before?); without --copy-from it is used as it is")
        s1 = folder_size(a.copy_from)
        time.sleep(a.stable)
        s2 = folder_size(a.copy_from)
        if s1 != s2 or s1 == 0:
            sys.exit(f"the source is still growing or empty ({s1} -> {s2} bytes): copy not finished")
        shutil.copytree(a.copy_from, run_dir)
        print(f"copied {a.copy_from} -> {run_dir} ({s2 / 1e6:.1f} MB)")
    if not os.path.isdir(run_dir):
        sys.exit(f"not found: {run_dir}")

    engines, opts = parse_command(os.path.join(run_dir, "command.txt"))
    bars = [e for e in engines if "-d" in e.get("args", "").split()]
    others = [e["name"] for e in engines if e not in bars]
    if not bars:
        sys.exit("no Barbarossa version with -d in command.txt")
    selfplay = not others
    rounds, gpr = int(opts.get("-rounds", 0)), int(opts.get("-games", 2))
    n = len(engines)
    if opts.get("-tournament") == "gauntlet":
        seeds = int(opts.get("-seeds", 1))
        pairings = seeds * (n - seeds) + seeds * (seeds - 1) // 2
    else:
        pairings = n * (n - 1) // 2
    expected = rounds * gpr * pairings

    games = split_games(open(os.path.join(run_dir, "games.pgn"), encoding="utf-8").read())
    lines = [f"run {a.run}: {len(games)} games (expected {expected}: {rounds} rounds x {gpr} x {pairings} pairings)"]
    lines.append("  " + open(os.path.join(run_dir, "openings.txt"), encoding="utf-8-sig").read().strip())
    if len(games) != expected:
        lines.append(f"  WARNING: game count differs from the command (interrupted or resumed run?)")
    nores = sum(1 for g in games if tag(g, "Result") not in ("1-0", "0-1", "1/2-1/2"))
    if nores:
        lines.append(f"  games without a result: {nores}")

    # scores per Barbarossa version and opponent
    barnames = [b["name"] for b in bars]
    score = {}
    for g in games:
        w, b, r = tag(g, "White"), tag(g, "Black"), tag(g, "Result")
        pts = {"1-0": (1, 0), "0-1": (0, 1), "1/2-1/2": (0.5, 0.5)}.get(r)
        if pts is None:
            continue
        for me, opp, p in ((w, b, pts[0]), (b, w, pts[1])):
            if me in barnames:
                s = score.setdefault((me, opp), [0, 0, 0, 0.0])
                s[0 if p == 1 else 1 if p == 0.5 else 2] += 1
                s[3] += p
    lines.append("scores (W D L, score of the Barbarossa version):")
    for me in barnames:
        tw = td = tl = tp = 0
        for (m, opp), (w_, d_, l_, p_) in sorted(score.items()):
            if m != me:
                continue
            ng = w_ + d_ + l_
            lines.append(f"  {me} vs {opp}: +{w_} ={d_} -{l_}, {100 * p_ / ng:.1f}% ({ng} games)")
            tw, td, tl, tp = tw + w_, td + d_, tl + l_, tp + p_
        if not selfplay and tw + td + tl:
            lines.append(f"  {me} overall: +{tw} ={td} -{tl}, {100 * tp / (tw + td + tl):.1f}%")

    # time losses
    lost = []
    for g in games:
        if "on time" not in g:
            continue
        gm = chess.pgn.read_game(io.StringIO(g))
        r = gm.headers.get("Result")
        loser = gm.headers["White"] if r == "0-1" else gm.headers["Black"] if r == "1-0" else "?"
        nlegal = gm.end().board().legal_moves.count()
        m = re.search(r"\((\d+)ms overrun\)", g)
        lost.append((gm.headers.get("Round", "?"), gm.headers["White"], gm.headers["Black"], loser, nlegal,
                     m.group(1) if m else "?"))
    if lost and not a.root:
        open(os.path.join(run_dir, "timeouts.pgn"), "w", encoding="utf-8", newline="\n").write(
            "".join(g for g in games if "on time" in g))
    lines.append(f"time losses: {len(lost)}" + (" (timeouts.pgn)" if lost else ""))
    for name in sorted({x[3] for x in lost}):
        mine = [x for x in lost if x[3] == name]
        forced = sum(1 for x in mine if x[4] == 1)
        lines.append(f"  {name}: {len(mine)}, {forced} on a forced move (one legal move)")
    for x in lost:
        lines.append(f"    round {x[0]}: {x[1]} - {x[2]}, loser {x[3]}, legal moves {x[4]}, overrun {x[5]} ms")

    # join
    if not a.no_join:
        prefixes = a.prefix.split(",") if a.prefix else []
        if len(prefixes) != len(bars):
            sys.exit(f"--prefix needs {len(bars)} prefix(es), one per Barbarossa version: {', '.join(barnames)}")
        joins = []
        for bar, pre in zip(bars, prefixes):
            data_dir = os.path.join(run_dir, os.path.basename(bar["dir"].rstrip("\\/")))
            if not os.path.isdir(data_dir):
                sys.exit(f"data folder not found: {data_dir}")
            if selfplay:
                joins.append((bar["name"], run_join(data_dir, os.path.join(run_dir, "games.pgn"), bar["name"],
                                                    a.out, pre, a.shards, a.root)))
                continue
            pdir = os.path.join(a.out if a.root else run_dir,
                                (f"pgn-{a.run}-" if a.root else "") + ("pgn-opp" if len(bars) == 1 else f"pgn-{bar['name']}"))
            os.makedirs(pdir, exist_ok=True)
            for opp in others:
                sel = [g for g in games if bar["name"] in (tag(g, "White"), tag(g, "Black"))
                       and opp in (tag(g, "White"), tag(g, "Black"))]
                p = os.path.join(pdir, f"{opp}.pgn")
                open(p, "w", encoding="utf-8", newline="\n").write("".join(sel))
                joins.append((bar["name"], run_join(data_dir, p, bar["name"], a.out, pre + opp, a.shards, a.root)))
        lines.append(f"join into {a.out} ({a.shards} shards each):")
        total = 0
        for me, j in joins:
            share = f", {100 * j['rows'] / j['moves']:.1f}% of {j['moves']} moves with a row" if j["moves"] else ""
            lines.append(f"  {j['name']} ({me}): {j['positions']} positions{share}")
            total += j["positions"]
        lines.append(f"  total: {total} positions")

    text = "\n".join(lines) + "\n"
    sfile = os.path.join(a.out, f"summary-{a.run}.txt") if a.root else os.path.join(run_dir, "summary.txt")
    open(sfile, "w", encoding="utf-8", newline="\n").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
