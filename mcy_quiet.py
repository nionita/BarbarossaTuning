"""Roots whose teacher PV has no capture (mcy; the user's idea, 2026-12-11: leave out the roots where the teacher's
choice rests on tactics, which no eval of a depth-1 leaf can follow).

flags: for the T1 roots of mcy_roots.py (Barbarossa's own search, `-d` data), the search line of every root is found
again (game, ply, root fen) and the piece count of its PV leaf (the position where the PV's static eval was taken, after
the quiescence search) is compared with the root's: equal = no capture on the whole PV (a promotion keeps the count).
Writes id,root_pieces,leaf_pieces,quiet.

index: index variants of a work folder with only the quiet roots: index-q-<name>.npz from index-<name>.npz (or
index.npz for "own"), e.g. own and sf; with --kind capture the roots whose PV has a capture: index-c-<name>.npz (roots
without a flag, no search line or no leaf, are in neither).

Examples:
    python mcy_quiet.py flags --meta C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.meta.csv
        --roots C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.csv --data C:\\Learn\\Data\\raw\\games
        --out C:\\Learn\\Tune\\mcy-data\\roots\\bench-t1.quiet.csv
    python mcy_quiet.py index --work C:\\Learn\\Tune\\mcy-data\\train --flags ...\\bench-t1.quiet.csv --names own,sf
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

from mcy_roots import std_fen


def pieces(fen: str) -> int:
    return sum(ch.isalpha() for ch in fen.split()[0])


def flags(a: argparse.Namespace) -> int:
    with open(a.meta, newline="") as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    with open(a.roots, newline="") as f:
        fens = {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2}
    runs = sorted({m["game"].split("/")[0] for m in meta.values()})
    want = {(m["game"], int(m["ply"])) for m in meta.values()}
    lines: dict[tuple[str, int], list[tuple[str, str]]] = {}
    for run in runs:
        for fn in sorted(glob.glob(os.path.join(a.data, run, "**", "barbarossa-*.data"), recursive=True)):
            base = os.path.basename(fn)[:-5]
            g = 0
            with open(fn) as fh:
                for line in fh:
                    if line.startswith("N"):
                        g += 1
                        continue
                    if not line.startswith("S|"):
                        continue
                    f = line.rstrip("\n").split("|")
                    if len(f) < 8:
                        continue
                    key = (f"{run}/{base}#{g}", int(f[1]))
                    if key in want:
                        lines.setdefault(key, []).append((std_fen(f[3]), f[6]))
    n_q = n_miss = n_noleaf = 0
    with open(a.out, "w", newline="\n") as fo:
        fo.write("id,root_pieces,leaf_pieces,quiet\n")
        for rid, m in meta.items():
            root = fens[rid]
            hit = [lf for rf, lf in lines.get((m["game"], int(m["ply"])), []) if rf == root]
            if not hit:
                n_miss += 1
                continue
            if not hit[0].strip():
                n_noleaf += 1
                continue
            rp, lp = pieces(root), pieces(hit[0])
            q = int(rp == lp)
            n_q += q
            fo.write(f"{rid},{rp},{lp},{q}\n")
    n = len(meta) - n_miss - n_noleaf
    print(f"{len(meta):,} roots, {n_miss:,} without their search line, {n_noleaf:,} without a leaf; quiet PV {n_q:,}"
          f" of {n:,} ({100 * n_q / max(1, n):.1f}%)")
    return 0


def index(a: argparse.Namespace) -> int:
    import env_dlls  # noqa: F401  (before numpy)
    import numpy as np

    from mcy_disagree import subset

    want = "1" if a.kind == "quiet" else "0"
    tag = "q" if a.kind == "quiet" else "c"
    with open(a.flags, newline="") as f:
        quiet = {r["id"] for r in csv.DictReader(f) if r["quiet"] == want}
    for nm in a.names.split(","):
        src = "index.npz" if nm == "own" else f"index-{nm}.npz"
        ix = dict(np.load(os.path.join(a.work, src)))
        ids = np.array([str(x).removeprefix("sf-") for x in ix["r_id"]])
        keep = np.isin(ids, list(quiet))
        out = subset(ix, keep)
        np.savez(os.path.join(a.work, f"index-{tag}-{nm}.npz"), **out)
        print(f"index-{tag}-{nm}.npz: {int(keep.sum()):,} of {len(keep):,} roots, {len(out['m_root']):,} moves")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("flags")
    p.add_argument("--meta", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--data", required=True, help="folder with the runs (<run>\\...\\barbarossa-*.data)")
    p.add_argument("--out", required=True)
    p = sp.add_parser("index")
    p.add_argument("--work", required=True)
    p.add_argument("--flags", required=True)
    p.add_argument("--names", default="own,sf")
    p.add_argument("--kind", choices=("quiet", "capture"), default="quiet")
    a = ap.parse_args()
    return flags(a) if a.cmd == "flags" else index(a)


if __name__ == "__main__":
    sys.exit(main())
