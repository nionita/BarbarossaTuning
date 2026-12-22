#!/usr/bin/env python3
"""Write the weights of a pure ring fit (hv_fit.py hce-tuned.cfg with the columns of hv_feat.py sets ring and
ring2) as the Haskell module Eval/RingWeights.hs of the engine branch ring (design: Eval/RING-EVAL-DESIGN.md).

Tables, (mid, end) per entry, in 1/8 cp as the fitted weights; piece types P N B R Q K = 0 .. 5; squares and kings
in the side's own view (black mirrored by xor 56); cells as hv_feat._bcell (0 = king square, 1 + 3 * (group - 1) +
sector, sectors front / side / behind of the king's owner):
  ringAttR   [t * 64 + s]  attack of type t on square s: rank weight rR_<T><rank> + centre weight rC_<T><ring>
  ringAttO   [t * 16 + c]  attack on cell c of the own king (rBoA)
  ringAttX   [t * 16 + c]  attack on cell c of the enemy king (rBxA; cell 0 = check)
  ringOccO, ringOccX  [t * 16 + c]  own piece in cell c of the own / enemy king (rBoO, rBxO)
  ringZn, ringZq [n] (n 0..4), ringZs [n] (n 0..5)  king zone buckets
  ringPr [r] (relative rank 1..8, index r - 1), ringPo, ringPx [(r - 1) * 6 + g] (g 0..5)  passers
  ringKq [i * 10 + j] (i <= j; a = P1 N1 B1 R1 Q1 P2 .. Q2), ringKd [t * 5 + u]  king attack products
  set ring3 (rc = rank class 0..3 = relative ranks 2-3, 4, 5, 6-7):
  ringPc [(cell * 2 + b - 1) * 4 + rc]  pawn cells, cells OAh OBh EAh ESt ODf OPh OFw OAdj OSup EAdjA ELev, b 1, 2+
  ringBw [rc]  backward; ringPq [i * 4 + j] (i <= j) passer counts by class, products; ringPcf [connected, far]
  ringPm [rc * 5 + mb]  passers by the opponent's pieces (mb 4 = with queen: 0)
  ringPs [x * 4 + rc]  stop square and path, x = OccO OccE AttE DefO PathE PathA Free; ringPout [out, out0]
  set ring4: ringBp [pair, pair * pawns]; ringT [s * 60 + a * 10 + v * 2 + d]  attacks on pieces, s = mover / other,
  attacker a = P N B R Q K, victim v = P N B R Q, d = defended / not; ringM [t], ringL [t * 3 + k]  safe mobility, t = N B R Q
  new terms (finding 87, tools ringx.py): ringXs, order XS below; all 0 when the config has none
Missing names (reference cells, never fitted) are 0.

Example:
    python ring_weights.py C:/Learn/Tune/r100fit/fit-ring2-h2/hce-tuned.cfg C:/Learn/Tune/ring/Eval/RingWeights.hs
"""
from __future__ import annotations

import sys

T = "PNBRQK"
SEC = "FSB"
XS = ["scT", "scM", "xpKN", "xpKB", "xpKR", "xpKQ", "xrK"]


def cell_name(c: int) -> str:
    return "0" if c == 0 else f"{(c - 1) // 3 + 1}{SEC[(c - 1) % 3]}"


def cdist(x: int) -> int:
    return 0 if x in (3, 4) else (3 - x if x < 3 else x - 4)


def main() -> int:
    cfg, out = sys.argv[1], sys.argv[2]
    w = {}
    for line in open(cfg):
        if "=" not in line or line.startswith("--"):
            continue
        k, _, v = line.partition("=")
        ph, _, name = k.strip().partition(".")
        w.setdefault(name, [0, 0])[0 if ph == "mid" else 1] = int(round(float(v)))
    used = set()

    def g(name: str) -> list[int]:
        if name in w:
            used.add(name)
            return w[name]
        return [0, 0]

    tabs = {}
    tabs["ringAttR"] = []
    for t in T:
        for s in range(64):
            r = g(f"rR_{t}{(s >> 3) + 1}")
            cr = max(cdist(s & 7), cdist(s >> 3))
            c = g(f"rC_{t}{cr}") if cr < 3 else [0, 0]
            tabs["ringAttR"].append([r[0] + c[0], r[1] + c[1]])
    for key, pre in (("ringAttO", "rBoA"), ("ringAttX", "rBxA"), ("ringOccO", "rBoO"), ("ringOccX", "rBxO")):
        tabs[key] = [g(f"{pre}_{t}{cell_name(c)}") for t in T for c in range(16)]
    tabs["ringZn"] = [[0, 0]] + [g(f"rZn{n}") for n in range(1, 5)]
    tabs["ringZq"] = [[0, 0]] + [g(f"rZq{n}") for n in range(1, 5)]
    tabs["ringZs"] = [[0, 0]] + [g(f"rZs{n}") for n in range(1, 6)]
    tabs["ringPr"] = [g(f"rPr{r}") for r in range(1, 9)]
    tabs["ringPo"] = [g(f"rPo{r}_{q}") for r in range(1, 9) for q in range(6)]
    tabs["ringPx"] = [g(f"rPx{r}_{q}") for r in range(1, 9) for q in range(6)]
    kv = [f"{t}{r}" for r in (1, 2) for t in "PNBRQ"]
    tabs["ringKq"] = [g(f"rKq_{kv[i]}_{kv[j]}") if i <= j else [0, 0] for i in range(10) for j in range(10)]
    tabs["ringKd"] = [g(f"rKd_{t}_{u}") for t in "PNBRQ" for u in "PNBRQ"]
    # set ring3 (absent in older fits: all 0)
    cells = ["OAh", "OBh", "EAh", "ESt", "ODf", "OPh", "OFw", "OAdj", "OSup", "EAdjA", "ELev"]
    tabs["ringPc"] = [g(f"r3{c}{b}_{rc}") for c in cells for b in (1, 2) for rc in range(4)]
    tabs["ringBw"] = [g(f"r3Bw_{rc}") for rc in range(4)]
    tabs["ringPq"] = [g(f"r3Pq_{i}{j}") if i <= j else [0, 0] for i in range(4) for j in range(4)]
    tabs["ringPcf"] = [g("r3Pcon"), g("r3Pfar")]
    tabs["ringPm"] = [g(f"r3Pm{rc}_{mb}") if mb < 4 else [0, 0] for rc in range(4) for mb in range(5)]
    tabs["ringPs"] = [g(f"r3Ps{x}_{rc}") for x in ["OccO", "OccE", "AttE", "DefO", "PathE", "PathA", "Free"]
                      for rc in range(4)]
    tabs["ringPout"] = [g("r3Pout"), g("r3Pout0")]
    # set ring4
    tabs["ringBp"] = [g("r4Bp"), g("r4BpP")]
    tabs["ringT"] = [g(f"r4T{sd}{at}{v}{d}") for sd in "mo" for at in "PNBRQK" for v in "PNBRQ" for d in "du"]
    tabs["ringM"] = [g(f"r4M{t}") for t in "NBRQ"]
    tabs["ringL"] = [g(f"r4L{t}{k}") for t in "NBRQ" for k in range(3)]
    tabs["ringXs"] = [g(n) for n in XS]
    ring_names = [n for n in w if n.startswith("r") and n[1] in "RCBZPK34" and n[:2] != "rA"]
    missing = [n for n in ring_names if n not in used]
    missing += [n for n in w if n[:2] in ("xp", "xr", "sc", "ch", "nf", "fP", "pt", "up") and n not in used]
    if missing:
        raise SystemExit(f"fitted names not placed in a table: {missing[:10]} ...")
    with open(out, "w", newline="\n") as fo:
        fo.write("-- Generated by ring_weights.py (BarbarossaTuning) from " + cfg.replace("\\", "/") + "\n")
        fo.write("-- Weights of the ring eval (1/8 cp, mid and end), layout: Eval/Ring.hs\n")
        fo.write("module Eval.RingWeights (\n    " + ", ".join(tabs) + "\n) where\n")
        for k, v in tabs.items():
            fo.write(f"\n{k} :: [(Int, Int)]\n{k} = [\n")
            rows = [", ".join(f"({m}, {e})" for m, e in v[i:i + 8]) for i in range(0, len(v), 8)]
            fo.write("    " + ",\n    ".join(rows) + "\n    ]\n")
    print(f"{out}: {sum(len(v) for v in tabs.values())} entries, {len(used)} fitted names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
