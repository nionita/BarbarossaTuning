# BarbarossaTuning

Tools for tuning and measuring the hand-crafted evaluation (HCE) of the chess engine
[Barbarossa](https://github.com/nionita/Barbarossa): data preparation, offline fits of the evaluation
weights (and of a piece square table) in Python, and node-limited self-play matches to measure the
strength of a candidate against the compiled weights.

The main result so far: fitted on positions from the engine's own games with the real game results
(on-policy data), the refitted weights together with a piece square table gained about +28 Elo in
node-limited self-play (see `results/hvar` and the procedure below). Findings and reasoning are in
`TUNING.md` (state, lessons, ideas) and `TUNING-HISTORY.md` (all experiments) of the Barbarossa repository.

Requirements:
- Barbarossa executables built from its `hvar` branch: `TuneSGD` (export, `-X`) and `SelfPlay`
  (matches, data collection with `--data`).
- Python 3 with numpy, scipy and pandas (pyarrow for fast CSV reading); `prep_data.py` and
  `hv_prep_sp.py` need only the standard library, `uci_data.py`, `game_stats.py`, `bad_moves.py` (and `time_log.py` on a PGN) need python-chess.
- Windows PowerShell for the match scripts (`*.ps1`).

The default paths in the scripts are those of the author's machines (working folders under
`C:\Learn\Tune`, binaries under `C:\astra`); pass your own paths as arguments.

License: MIT, see `LICENSE`.

## Scripts

| Script | Purpose |
|---|---|
| `prep_data.py` | chilo CSV files -> TuneSGD training files: skip headers, hash sample, phase >= 120, dedup, result + 1, shuffle, split into files named `*-filt.csv` (run with the miniconda python) |
| `run_tune.ps1` | one TuneSGD run (`-p` subset, `-c` start config, `-K`, `-Q`, `-Fix`); writes `tuned.cfg`, `tune.log`, `run.txt` |
| `run_group.ps1` | one candidate (a group of weights from a config, optionally `-Scale`d) against the compiled weights, fixed number of pairs, Elo +- CI |
| `run_sharded.ps1` | the same as `run_group.ps1` in 3 parallel shards over disjoint openings, merged |
| `merge_groups.ps1` | adds up the WDL of several group runs |
| `run_sweep.ps1` | sweep of weights over factors of the compiled value: Elo and loss (several loss variants) per point |
| `hv_data.py` | loads the `TuneSGD -X` export (`*-exp.csv`, cached as `.npz`): HCE eval, features, pseudo derivatives, antisymmetric PST matrix |
| `hv_fit.py` | how much the HCE misses: baseline, gen3 ceiling, HCE + PST, refitted HCE (+ PST) on held-out data |
| `env_dlls.py` | lets the conda env's `python.exe` run without activation (DLL path for numpy) |
| `hv_prep_sp.py` | SelfPlay `--data` files -> game disjoint training / validation files (whole shards held out) |
| `hv_feat.py` | candidate eval features from the FEN appended to `TuneSGD -X` exports (weights.csv extended at 0) for `hv_fit.py`: a term is tested on the data before it is written in Haskell; `--check` recomputes a compiled column (passed pawns: exact); sets: `pass`, `imb`, `katt`, `comb` (piece combinations, piece values by pawns), `storm` (pawn storm and shelter), `threat` (threatened pieces of both sides), `ptan`, `kstan` (tangents of the passed pawn and king attack constants, fitted with `hv_fit.py --free`) |
| `hv_headroom.py` | headroom of the eval: a gradient boosted correction on top of the compiled eval (offset and scale per source), free or as a scale of the eval only (`--steps scale,add`), inputs the export's columns and the FEN (`--inputs tab`) or also the board (`board`); the gain by phase, source, material: an upper bound of what new features can give |
| `hv_scale_table.py` | a scale table on top of the compiled eval: log factors by material signature, phase, pawns of the stronger side, pawn difference, one wing and crossed cells (`--desc`), offset and k per source fitted jointly; factors and the test gain per cell (TUNING-HISTORY 54) |
| `scale_table_hs.py` | a compact scale table of `hv_scale_table.py` (pawns, pdiff, wing, npc, phsp, sigl) as the Haskell module `Eval/ScaleTable.hs` (centred, 1/1024), and the check of an engine build against it (`--check-base`, `--check-new`) |
| `tb_relabel.py` | relabels the end game rows of exports (up to `--max-men`, default 5) with the Syzygy WDL tables: win / loss by the table, cursed wins and blessed losses as draws; only `result` changes (`--only-tb`: only those rows); report of game result x tablebase per number of men |
| `expand_openings.py` | more diverse openings: 2-3 random plies from every opening, duplicates out, kept when a short engine search (`--depth`; Barbarossa ignores `go nodes`) scores them within `--max-cp` |
| `blind_spots.py` | positions Barbarossa thinks about equal while a stronger opponent (its PGN eval) sees itself clearly winning, from the `-d` data and the PGN of engine games; `--select signal` (by the evals, real results) or `lost` (lost games up to Barbarossa's realization); SelfPlay `--data` format with a `.meta` |
| `hv_bias.py` | bias tables: per group of a descriptor (material, pawn structure, 50 moves counter; `--king`: shelter, open files, attackers on the king zone, safe checks) an own offset and k, fitted on training and measured on held-out games; `--joint` with forward selection |
| `hv_cfg.py` | candidate config from `hv_fit.py` output: refitted HCE weights and / or PST (`pst.*` lines), `--placement` |
| `hv_cand_eval.py` | yardstick: loss of candidate evals on held-out on-policy games with real results, game block bootstrap |
| `hv_decomp.py` | split a fitted PST into material part (per piece means) and placement, loss of each part |
| `run_uci_games.ps1` | fastchess gauntlet of Barbarossa against other engines (PGN + Barbarossa's working directory); the opponents (path, UCI options, notes, disabled ones) come from a JSON engine file per machine (`-EnginesFile`), so a new opponent needs no script change |
| `split_pgn_opp.py` | the PGN of a gauntlet split by opponent, for a join (`uci_data.py`) per opponent |
| `finish_data_run.py` | end of a `run_uci_games.ps1` run in one call: copy (only when the source stopped growing), game count against the command, time losses with the legal moves of the final position (forced or not), score per opponent, split and join per opponent (self play: per side), `summary.txt` in the run folder |
| `uci_data.py` | Barbarossa's `-d` data files (or Info logs) + fastchess PGN -> files in the format of SelfPlay `--data` |
| `game_stats.py` | fastchess / cutechess PGN: results, terminations, time losses; depth, time per move and nps per engine and game phase; `--games` per game |
| `time_log.py` | Barbarossa UCI log (Info level): clock, think time, draft and planned time per game and block of moves, long moves (hard limit, time factor, best move per draft); also from a PGN's comments |
| `bad_moves.py` | eval drops of Barbarossa in its lost (or drawn) games of a PGN: suspect move, the reply, tactical or drift; `--engine-exe` replays the positions before and after the move |
| `pgn_games.py` | shared PGN reader of the three scripts above (move comments of fastchess and cutechess, mate scores, side to move from the FEN) |

## On-policy tuning of the HCE (branch `hvar`, 2026-10-13)

Results and reasoning: `TUNING-HISTORY.md` of the Barbarossa repository (findings 24-36). Working folder
`C:\Learn\Tune\hvar`, `python` = `C:\Users\Nicu\miniconda3a\envs\jacob\python.exe`, binaries of branch `hvar`
(`SelfPlay-hvar.exe`, `TuneSGD-hvar.exe`). The steps that gave `sp-both` (+27.9 Elo):

1. Data: the compiled engine plays itself with data collection (`cand\compiled.cfg` = one weight at its
   compiled value), 10k nodes per move, two runs on disjoint openings (40k games, ~4M positions):

       .\run_sharded.ps1 -Name gen10k-a -Config C:\Learn\Tune\hvar\cand\compiled.cfg -Shards 4 -Pairs 2500 -Nodes 10000 -DataDir C:\Learn\Tune\hvar\sp-data -Root C:\Learn\Tune\hvar\groups -Exe C:\astra\SelfPlay\SelfPlay-hvar.exe
       .\run_sharded.ps1 -Name gen10k-b ... -Offset 10000 ...

2. Training / validation files (whole shards held out = game disjoint), export with the compiled weights:

       python hv_prep_sp.py --src C:\Learn\Tune\hvar\sp-data-10k --val gen10k-b-s4 --out C:\Learn\Tune\hvar\sp10k
       TuneSGD-hvar.exe -X -i C:\Learn\Tune\hvar\sp10k\data-train -o C:\Learn\Tune\hvar\sp10k\exp-train
       TuneSGD-hvar.exe -X -i C:\Learn\Tune\hvar\sp10k\data-val -o C:\Learn\Tune\hvar\sp10k\exp-val

3. Fit (q = 0: real results only; ridge prior of the PST chosen on va-01, report on va-02):

       python hv_fit.py --train C:\Learn\Tune\hvar\sp10k\exp-train --val C:\Learn\Tune\hvar\sp10k\exp-val --out C:\Learn\Tune\hvar\fit-sp10k --models hce,hce+pst,hce-tuned,hce-tuned+pst --tau 5,10,20,40,80

4. Candidates:

       python hv_cfg.py --hce fit-sp10k\hce-tuned+pst.cfg --pst fit-sp10k\pst-hce-tuned+pst.csv --out cand\sp-both.cfg
       python hv_cfg.py --hce fit-sp10k\hce-tuned.cfg --out cand\sp-tuned.cfg

5. Yardstick before playing: on-policy games never used in a fit (here gen10k-c/d, other opening file),
   exported once with the compiled weights and once per candidate:

       python hv_prep_sp.py --src C:\Learn\Tune\hvar\sp-data2-10k --val gen10k-c-s1,...,gen10k-d-s4 --out C:\Learn\Tune\hvar\yard-cd --files 1
       TuneSGD-hvar.exe -X -i yard-cd\data-val -o yard-cd\exp-val
       TuneSGD-hvar.exe -X -c cand\sp-both.cfg -i yard-cd\data-val -o yard-cd\cval-sp-both
       python hv_cand_eval.py --yard C:\Learn\Tune\hvar\yard-cd --cands sp-both,sp-tuned

6. Match against the compiled weights (1000 nodes, 20k games):

       .\run_sharded.ps1 -Name sp-both -Config C:\Learn\Tune\hvar\cand\sp-both.cfg -Shards 4 -Pairs 2500 -Root C:\Learn\Tune\hvar\groups -Exe C:\astra\SelfPlay\SelfPlay-hvar.exe

Earlier steps of the experiment (chilo data, gen3 scores as ceiling; not used for the final candidates):

    python prep_data.py --out C:\Learn\Tune\hvar\data-train --records 4000000 --files 8 --rate 0.06 --phase-min 1 --prefix tr --holdout 8 --part train --seed 1
    python prep_data.py --out C:\Learn\Tune\hvar\data-val --records 1000000 --files 2 --rate 0.1 --phase-min 1 --prefix va --holdout 8 --part val --seed 2
    python hv_fit.py --train C:\Learn\Tune\hvar\exp-train --val C:\Learn\Tune\hvar\exp-val --out C:\Learn\Tune\hvar\fit1

Typical use:

    .\run_tune.ps1 -RunDir C:\Learn\Tune\cxig\runN -K 220 -Q 0 -Fix -1
    .\run_sharded.ps1 -Name test -Source C:\Learn\Tune\cxig\runN\tuned.cfg -All -Scale 0.5
    .\run_sweep.ps1 -Name matdiff -Params ewMaterialDiff -Factors 0.5,0.75,1.25,1.5

Notes:
- SelfPlay prints the SPRT / match verdict only to stdout; the scripts keep it in `match.stdout.txt`.
- `-Scale` and `run_sweep.ps1` read the compiled values from `Struct\Weights.hs` of the Barbarossa checkout.
- Existing group / run directories are never overwritten without `-Force`.

## Data from games against other engines (branch `ucidat`, 2026-10-15)

Barbarossa built from branch `ucidat` or later writes with `-d` per UCI search the leaf position that SelfPlay
`--data` writes (the evaluated position of the last root iteration, its static score, the root score, the
start position of the GUI's position command and the ply), into
`barbarossa-<version>-<branch>-<start second>-<pid>.data` in its working directory: one file per engine
process, about 16 KB per game. The game results come from the fastchess PGN; `uci_data.py` joins both.

1. Games: Barbarossa with `"args=-l 5 -d"` (`-l 5`: no log, `-d`: data file), its own working directory per run
   (all Barbarossa processes of a run may share it), a fresh PGN file per run (fastchess appends), no
   adjudication (real results), openings with full move number 1. Template (MEMO, concurrency 8):

       fastchess.exe -engine cmd=C:\Engines\Barbarossa\Barbarossa-0.8.0-ucidat.exe name=Barbarossa "args=-l 5 -d" dir=C:\Learn\Tune\uci\<run>\eng
           -engine cmd=<opponent exe> name=<opponent> dir=<opponent dir> [-engine ... more opponents]
           -each tc=10+0.1 proto=uci -tournament gauntlet -seeds 1 -rounds <r> -games 2 -repeat -concurrency 8
           -openings file=C:\Learn\Tune\hvar\open\open-moves-uniq-fm1.fen format=epd order=sequential start=<first>
           -pgnout file=C:\Learn\Tune\uci\<run>\games.pgn -recover -ratinginterval 50

   (`run_uci_games.ps1` builds this command and keeps the opening offset between runs.)

2. Join (name = the fastchess `name=` of Barbarossa), whole games round robin into `--shards` files:

       python uci_data.py --data C:\Learn\Tune\uci\<run>\eng --pgn C:\Learn\Tune\uci\<run>\games.pgn --engine Barbarossa --out C:\Learn\Tune\uci\data --name <run>

   It prints the games, the engine's moves, the rows written and what was dropped. The searches of a process
   are cut into games (ucinewgame, start position, ply) and every game segment is matched as a whole to the
   one PGN game with the same start position and the same root positions at the same plies.

3. Then as for self-play data: `hv_prep_sp.py --src C:\Learn\Tune\uci\data --val <run>-s4 --out ...`, export
   with `TuneSGD -X`, `hv_fit.py`.

Notes:
- Moves without a row: searches without a leaf (no root iteration found a new best path), mostly mate and
  draw scores; in the test (20 games against `boas`, 10+0.1) 15% of the moves, 2.4% with normal scores
  (SelfPlay: 6%, it resigns at -1200 and stops at mate in 1).
- The games are played out to mate (no resignation): about 10% of the rows have |score| > 2000, which
  `hv_prep_sp.py` drops (`--max-score`).
- Fallback without `-d`: `--logs <dir>` reads the Info logs of a branch build started without `-l 5` (last
  Origin line before each bestmove; 1.4 MB per game). Builds before `ucidat` name the log by the start second
  only, so engines started in the same second write interleaved lines into one file: such logs give wrong
  leaves (searches cut at another process's bestmove) and are not usable.

## Move-choice yardstick and fit (branch `mcy`, 2026-12-10)

Results and reasoning: `TUNING-HISTORY.md` of the Barbarossa repository (findings 72, 73) and its register block
"Move-choice yardstick". Working folder `C:\Learn\Tune\mcy-data`; Barbarossa branch `mcy` adds
`SelfPlay --move-leaves` (the leaf of every legal move of a root, depth 1). A candidate eval is judged by how its
leaf evals pick the teacher's move (softmax cross entropy, temperature fitted); the fit adds that loss to the Texel
loss of `hv_fit.py`. Every script's docstring has the full example.

1. Roots with the teacher's move: `mcy_roots.py` (T1 from Barbarossa `-d` data, `--data-match`; T3 from a fastchess
   PGN: the opponents' moves).
2. Leaves: `SelfPlay-mcy --move-leaves <out> -i <roots> [-s skip -f limit]` (split over processes).
3. Index and chunks: `mcy_leaves.py prep`; candidate evals of the leaves: `mcy_leaves.py export` (one `TuneSGD -X` per
   candidate, `cands.csv` name,exe,cfg); linear features for the fit: `mcy_leaves.py features`.
4. Texel on the same games: `mcy_texel.py prep` / `export` (the joined leaves of the games, offset and scale per run).
5. Judge against played pairs: `mcy_eval.py --pairs pairs.csv --texel` (`--index` for another teacher).
6. Fit: `mcy_fit.py` (Texel + lam x move choice, lam path; `--mcy-games` subsets by game, `--mcy-index` teacher);
   held-out numbers of derived weight sets: `mcy_judge_sets.py`; learning curve: `mcy_lc_compare.py`.
7. Stockfish as the teacher: `mcy_sf_teacher.py run` (best move at a node limit), then `teach` (`--mode replace` for
   the fit, `--mode add` for the yardstick next to t1 and t3).
8. Where the eval misjudges the teacher's moves: `mcy_classes.py classify` (move classes of every move from the root),
   `report` (teacher share against the eval's share per class), `logit` (one bonus per class fitted next to the eval,
   in cp at the leaf, per teacher, phase and root set: classes the eval lacks).
9. Candidate eval terms in the move choice fit: `mcy_leaves.py features --feat-set <hv_feat set>` writes the leaves
   with the candidate columns (e.g. `feat-evscan`), `mcy_fit.py --feat feat-evscan` with the benchmark export of the
   same set (`--exclude` leaves out columns, as `hv_fit.py`).
10. A new term on top of a candidate: `mcy_fit.py --start <candidate.cfg> --free <regex of the new columns>` keeps the
   other weights at the candidate's values and fits only the new ones (safe checks on `mcysf-s1`:
   `results/mcy/chks-sf-report.txt`; the start row keeps the compiled offsets, `mcy_judge_sets.py` refits them).
11. Ridge and PST: `--htau <cp>` holds the free weights near the start (rare and collinear features otherwise take extreme
   values); `--pst-tau 5,10` frees the PST too, as corrections with a ridge path. It needs `pst.npz` beside the leaf
   features: `ringmcy.py pst`. Output per run: `mcy-lam<l>-tau<t>.cfg` (weights) and `-pst.cfg` (corrections, compiled in
   with the engine's `config_to_pst.py --base`).
12. Ring eval (engine branches `ring*`): `ringmcy.py` makes the ring features of the leaves, `ring_weights.py` (`main`)
   turns a fitted cfg into `Eval/RingWeights.hs`.
