# evscan: score test of new eval feature candidates (for finding 69)

Date 2026-12-10, branch `evscan` of BarbarossaTuning (from main 55feec0). Data: the 1.0.0 benchmark of finding 40
(`C:\Learn\Tune\r100fit`: train 1,597,762 rows, selection `a_*` 270,180, test `b_*` 277,751, 22 sources), PST
fixed, offset and k per source. Python only, nothing in Haskell.

## Verdict

**No set passes the bar** (-0.8 .. -1% test loss). Each new set gains 0.01 .. 0.07% of the loss on test beyond the
plain weight refit. The best combination (the three best new sets plus `comb` (finding 49) and `imb` (finding 43),
63 weights) gives **-0.42% ± 0.22 test** and -0.19% selection against the plain refit. Against the compiled eval
that is -0.50% ± 0.29 test and -0.47% selection. Most of it is the old `imb` and `comb`: the new sets add -0.10% ±
0.09 test (-0.06% selection) on top of `comb` + `imb`. All 63 candidates together reach -0.48% test / -0.26%
selection. That is half the bar, and by finding 48 worth about 2-4 Elo at most. Implementing any of them is not
worth it. This agrees with the headroom of finding 53 (additive terms about -0.25% left).

- `kpe` (king and pawn endings) **cannot be tested on this data**: the benchmark has **0 K+P ending rows** (0 of
  1.6M training rows). They are missing before the export already (`prep\*\data-train`), so the data path drops
  positions with only kings and pawns. A test would need a data run that keeps them. In such positions the engine
  often scores by the `pawnEndGame` / KPK specials rather than the HCE.
- The score test (new `hv_score.py`) predicts the real fits closely: with one Newton step, applied exactly on the
  held-out halves, pstr gave +0.014 / -0.007% against the real fit's +0.013 / -0.008% (selection / test), chks
  -0.048 / -0.031% against -0.049 / -0.029%, zmob -0.015 / -0.063% against -0.013 / -0.065%. It also reproduces
  `comb` (test -0.143% vs finding 49's -0.144%) and `imb` (-0.223% vs 43's -0.23%). It is a usable screen for
  future candidates: one pass, about 75 s for 63 features.

## Feature sets (`hv_feat.py`, mover minus other unless stated)

| set | features |
|---|---|
| `pstr` | `uo3/4/5`: unopposed pawns (no enemy pawn ahead on the file, not passed) by relative rank class <=3, 4, >=5. `uoConn`: unopposed pawns with an unopposed neighbour (adjacent file, rank ±1). `cand3/4/5`: candidate passers (unopposed, own pawns level or behind on the adjacent files >= enemy pawns ahead on the adjacent files). `pBehind`: own pawn directly behind an own passer. `pDist`: file distance of the outermost own passers (>= 2 passers) |
| `zmob` | `z0X`, `z1X` (X = N, B, R, Q): pieces with 0 / exactly 1 safe square in the engine's mobility area (`mobDiff`: not an own pawn on ranks 2-3 or blocked, not the own king, not attacked by an enemy pawn). `dirB/R/Q`: open directions summed (a direction is open when it has at least one area square). `dlB/R/Q`: pieces with <= 1 open direction |
| `chks` | `chX`: empty squares from which a piece of type X that reaches them gives a quiet check. `scX`: the safe ones (not attacked by the defender). `scQc`: queen contact checks attacked only by the king and covered by another own piece. `scT`: types with a safe check. `scM`: the mover's safe checks alone (not a difference) |
| `kpe` | only with kings and pawns: 8 - distance of the own king to the nearest enemy weak pawn (`kpeAtt`), to the nearest own weak pawn (`kpeDef`), to the nearest enemy pawn (`kpeNear`). Weak = isolated or backward as in the engine |
| `pind` | `pinK`: own N, B, R, Q pinned to the own king. `pinQ`: own N, B, R pinned to the own queen by an enemy B or R. `dbl`: squares of the enemy half attacked by >= 2 own N, B, R, Q. `defd`: own N, B, R, Q defended. `defP`: defended by a pawn |
| `fork` | mover (M) and other (O) apart, as `FORK-TERMS.md`: `fP`: a safe pawn push (single or double) forks two pieces (not pawns; the king counts). `pt`: pieces a safe push would attack. `nf`: a knight can reach a safe square attacking two of king, queen, rook or an undefended minor |
| `evscan` | all of the above plus `comb` and `imb` in one pass (one export) |

Checks against the engine columns (`--check`, 44,000 validation rows each, 0 differences): `pstr` ->
`ewIsolPassed` (passed set), `zmob` -> `ewMobilityKnight/Bishop/Rook/Queen` (mobility area, slider attacks),
`kpe` -> `ewIsolPawns`, `ewBackPawns` (weak pawn definitions). `chks`, `pind`, `fork` have no engine column. Unit
tests on hand-checked FENs: `tests/test_hv_feat_evscan.py` (18 tests, including colour symmetry for `pstr`).
Runtime of `--set evscan` with 4 workers: validation 53 s, training 2 min 40 s (full data, no subsampling).

## Score test per set (`hv_score.py`, % of the plain refit's loss of the same half)

"expected" = -g'S⁻¹g/2 on train. Sel / test = the real loss change after that Newton step from train, applied
exactly on the held-out halves.

| set | n | expected (train) | sel | test |
|---|---|---|---|---|
| pstr | 9 | -0.081% | +0.014% | -0.007% |
| chks | 11 | -0.057% | -0.048% | -0.031% |
| zmob | 14 | -0.043% | -0.015% | -0.063% |
| pind | 5 | -0.032% | -0.048% | -0.023% |
| fork | 6 | -0.032% | -0.025% | -0.039% |
| kpe | 3 | 0 (no rows) | 0 | 0 |
| comb (49) | 8 | -0.099% | -0.038% | -0.143% |
| imb (43) | 7 | -0.080% | -0.121% | -0.223% |
| all | 63 | -0.443% | -0.269% | -0.464% |

The strongest single features (expected, sel, test): `cPcs` -0.036 / -0.038 / -0.032%, `iQvR` -0.035 / -0.103 /
-0.034%, `cand5` -0.032 / +0.035 / -0.015%, `cNP` -0.032 / -0.012 / -0.058%, `scT` -0.026 / -0.014 / -0.002%, `chR`
-0.021 / -0.013 / -0.034%, `iRvm` -0.021 / -0.013 / -0.035%, `cand4` -0.019, `ptM` -0.017 / -0.006 / -0.017%,
`z1N` -0.017 / +0.012 / -0.032%, `scR` -0.016 / -0.011 / -0.012%, `pinK` -0.011 / -0.017 / -0.003%. No single new
feature reaches -0.04% on both halves. The full per-feature table is in `r100fit\score-evscan\report.txt`.

## Real fits (`hv_fit.py`, weights + candidates, PST fixed)

Loss selection / test. The plain refit is `fit-ev-plain` (all candidates excluded): sel 0.078120, test 0.078590.
The compiled eval: sel 0.078341, test 0.078655.

| fit | sel | test | vs plain refit (sel / test) | vs compiled (sel / test) |
|---|---|---|---|---|
| plain refit | 0.078120 | 0.078590 | 0 / 0 | -0.282% / -0.083% |
| + pstr | 0.078130 | 0.078583 | +0.013% / -0.008% | -0.269% / -0.091% |
| + chks | 0.078082 | 0.078567 | -0.049% / -0.029% | -0.330% / -0.112% |
| + zmob | 0.078110 | 0.078539 | -0.013% / -0.065% | -0.295% / -0.147% |
| + comb + imb | 0.078015 | 0.078344 | -0.134% / -0.312% ± 0.197 | -0.415% / -0.395% |
| + pstr chks zmob comb imb | 0.077972 | 0.078264 | **-0.189% / -0.415% ± 0.215** | -0.471% / -0.497% ± 0.286 |
| + all 63 | 0.077914 | 0.078215 | -0.264% / -0.477% ± 0.217 | -0.546% / -0.559% |

± = 95% by game blocks (90 rows, 2000 bootstrap samples, `hv_rows_ci.py` on the per row test losses). The three
new sets on top of `comb` + `imb`: test -0.103% ± 0.087, selection -0.055%. `pind` and `fork` were not fitted alone
(expected gain below 0.05%). They are in the "all 63" fit.

## Fitted weights of the combination (cp at full mid / end phase, weight / 8), share of rows non-zero

| feature | non-zero | mid | end |
|---|---|---|---|
| `cand4` | 12.6% | +12.0 | +0.8 |
| `cand5` | 6.1% | +19.3 | +13.6 |
| `uoConn` | 2.9% | -2.9 | +6.4 |
| `pBehind` | 1.1% | +0.2 | -24.8 |
| `pDist` | 19.9% | -3.7 | -1.6 |
| `z0N` | 0.12% | +5.0 | -70.5 |
| `z1N` | 1.0% | -22.8 | -11.6 |
| `z0B` | 0.29% | -18.6 | -14.3 |
| `z0R` | 0.11% | -2.4 | -50.1 |
| `z1R` | 2.0% | -6.5 | -12.6 |
| `chR` | 34.7% | +13.8 | -4.2 |
| `chN` | 14.6% | +7.1 | -2.0 |
| `scN` | 6.1% | +8.5 | -0.1 |
| `scQ` | 13.7% | +7.3 | -4.4 |
| `scT` | 34.2% | +4.6 | -1.7 |
| `cPcs` | 23.4% | +69.1 | -9.0 |
| `cNP` | 36.4% | -1.3 | +10.6 |
| `iQvR` | 1.2% | +481 | -336 |

Other shares (training rows): `uo3` 40%, `uo4` 26%, `uo5` 9.5%, `cand3` 16%, `z0Q` 0.002%, `z1Q` 0.01%, `dlQ`
0.03%, `dirB` 55%, `dirR` 59%, `dlB` 6.6%, `dlR` 11%, `chB` 11%, `chQ` 23%, `scB` 3.7%, `scR` 22%, `scQc` 2.1%,
`scM` 30%, `pinK` 3.7%, `pinQ` 1.1%, `dbl` 47%, `defd` 56%, `defP` 37%, pawn push fork `fPM` 0.24% / `fPO` 0.19%,
push threat `ptM` 15% / `ptO` 13%, knight fork `nfM` 1.4% / `nfO` 1.3%, `kpe*` 0%.

What the fits show:
- An advanced candidate passer is worth +12 .. +19 cp in the middle game.
- A pawn directly behind its own passer, a doubled passer, is overrated by 25 cp in the end game.
- Trapped pieces cost 50-70 cp in the end game (knight, rook with 0 squares), but in 0.1% of the rows.
- A quiet rook check is worth +14 cp in the middle game, and safe checks add a few cp each.
- Forks are too rare at the leaves to matter (the pawn push fork is in 0.2% of rows).
- Pins and double attacks carry almost nothing beyond the existing weights.

`iQvR` mid / end are collinear (as in finding 43); `z0Q` and `dlQ` are unstable (almost no rows).

## Commands (in `C:\Learn\Tune\evscan`, python = `C:\Users\Nicu\miniconda3a\envs\jacob\python.exe`, R = `..\r100fit`)

```
python hv_feat.py --set pstr --src R/exp-val --check ewIsolPassed --limit 1000 --workers 4     # likewise zmob
    # (ewMobilityKnight/Bishop/Rook/Queen), kpe (ewIsolPawns, ewBackPawns): 0 of 44000 differ
python -m unittest tests.test_hv_feat_evscan
python hv_feat.py --set evscan --src R/exp-val --out R/exp-evscan-val --workers 4
python hv_feat.py --set evscan --src R/exp-train --out R/exp-evscan-train --workers 4
python hv_score.py --train R/exp-evscan-train --val R/exp-evscan-val --out R/score-evscan \
    --sources '^(?:[ab]_)?(.+?)-(?:tr|va)-' --source-k
python hv_fit.py --train R/exp-evscan-train --val R/exp-evscan-val --out R/fit-ev-<tag> --models hce,hce-tuned \
    --sources '^(?:[ab]_)?(.+?)-(?:tr|va)-' --source-k --row-losses --exclude '(?!ew)(?!(?:<names of the kept sets>)$).*'
    # tags: plain (--exclude '(?!ew).*'), pstr, chks, zmob, combimb, win (pstr chks zmob comb imb), all (no --exclude)
python hv_rows_ci.py R/fit-ev-plain/test-losses-hce-tuned.npy R/fit-ev-win/test-losses-hce-tuned.npy
```

Files in `C:\Learn\Tune\r100fit`: `exp-evscan-train`, `exp-evscan-val`, `score-evscan` (+ `.log`), `fit-ev-*` (+
`.log`), `evscan-*.log`.

## Code (commits on `evscan`)

- `hv_feat.py`: sets `pstr`, `zmob`, `chks`, `kpe`, `pind`, `fork`, `evscan`; `--check` accepts several check
  columns per set.
- `hv_score.py`: the score test.
- `hv_fit.py`: `--exclude REGEX` leaves out new columns (to fit one set of a combined export); `--row-losses` writes
  the per row test losses.
- `hv_rows_ci.py`: game-block interval of a test loss difference.
- `tests/test_hv_feat_evscan.py`.
