# paper_repro

Minimal reproduction package for `new_v2.tex`: every generator, trainer, and
analysis script the paper's own text actually cites, and nothing else. Built
by reading the paper directly (section headers, tables, figures, inline
numbers) rather than from a broader capability inventory, after an earlier,
larger `server_package/` accumulated files that turned out not to be needed
(FB15k-237, HubStar, `apol_hard`, a γ-margin confound investigation, a
capacity/effective-dimension figure) — none of them appear in the paper.

## What's in here

```
main.py              CLI: list / generate / train / evaluate / run
src/kge_models/        vendored port of dicee 0.3.3's 6 model classes
                       (TransE/TransH/RotatE/DistMult/ComplEx/MuRE) --
                       no dicee dependency for the numerically load-bearing
                       parts (scoring, loss)
src/patternkg/         generation library (7 families) + every generator/
                       bespoke trainer new_v2.tex's experiments need
src/exp_runner/         ONE Trainer class, two engines (local/dicee), two
                       negative samplers (uniform/self_only) -- see
                       trainer.py's module docstring for why this used to
                       be three names (train_one.py + Trainer +
                       ReflexiveTrainer) and now is one
src/evaluation/          evaluator + the analysis scripts each table/figure
                       below actually calls
KGs/WN18RR/              real data (sec:res-rankone)
KGs/osm_cities/          real data (sec:res-roads)
requirements.txt
scripts/00_setup_env.sh
scripts/01..11_*.sh     one script per new_v2.tex subsection, in the
                       paper's own section order
scripts/run_all.sh      runs 01..11 in order, sequentially
```

No dispatcher, no job registry, no resource scheduling -- every script loops
over `main.py train` (or a bespoke sequential trainer for the few
experiments that need one) one run at a time. If you want parallelism,
drive `main.py` yourself with your own scheduling; nothing here assumes it.

## Setup

```bash
cd paper_repro
bash scripts/00_setup_env.sh
.venv/bin/python main.py list
```

Needs a CUDA GPU for training at any reasonable speed. CPU-only runs but is slow.

## Training straight from dicee

The generated cells are plain KG directories, so the parent repository's runner
trains them by calling the `dicee` CLI and nothing else:

```bash
cd ..
./exp_runner.sh --mode patternkg
```

It generates any missing cell, then runs one `dicee` invocation per (cell,
model, embedding dim, seed, learning rate, protocol), writing dicee's own run
directories under `../Experiments/patternkg_<protocol>_emb<dim>/`. Use this when
you want the numbers dicee itself produces. Use `main.py` below when you want
this package's evaluator, its negative-sampling intervention, or the exact
published numbers -- `../README.md` describes the split.

## Two training engines, two negative samplers

`main.py train`/`run` take `--engine local` (default) or `--engine dicee`,
and `--sampling uniform` (default) or `--sampling self_only`:

- **engine** picks which model code runs. `local` is the vendored port in
  `src/kge_models/` (line-for-line ported from dicee 0.3.3's
  `models/base_model.py` + `models/real.py` + `models/complex.py` -- see
  `kge_models/base.py`'s docstring for exactly what was and wasn't ported).
  `dicee` reuses dicee's own model/loss code directly, kept as a
  cross-check path.
- **sampling** picks the negative sampler under NegSample. `uniform` is the
  paper's own baseline (replace head or tail with a uniformly drawn entity,
  side picked by a fair coin). `self_only` is new_v2.tex's one intervention
  (sec:res-negsample): one of the fifty slots is reserved for the query's
  own opposite entity.

**Parity, measured, not assumed**: training the same (cell, model, seed) at
matched hyperparameters under both engines and diffing the resulting MRR
gives 8% of runs agreeing to 4 decimal places, 30% to 3, 80% to 2, 94% to
within 0.02, with a mean absolute difference of 0.006 (worst: TransH, mean
0.014, one pair at 0.078; tightest: MuRE, mean 0.001). This is because the
local engine's `sampling="uniform"` path is a from-scratch reimplementation
of dicee's own negative sampler, using a separate RNG stream (see
`exp_runner/hard_negative.py`'s own docstring) -- same math, different
per-step draws, so 300 epochs of gradient steps diverge from batch one even
at identical initialization. If you need literal dicee numbers, use
`--engine dicee`; if you're checking that the qualitative signature
(collapse/bounded/escape/immune) reproduces, either engine does.

## Running the experiments

```bash
bash scripts/01_realization_heatmap.sh      # sec:res-separation, fig:heatmap: 7 families x 6 models x 5 seeds
bash scripts/02_dose_response.sh            # sec:res-dose, fig:dose: vocabulary sweep, bipart/grid/triflip/apol
bash scripts/03_frequency_confound.sh       # sec:res-frequency, tab:acyclic: acyclic vocabulary sweep, 3 arms
bash scripts/04_holdout_generalization.sh   # sec:res-holdout, tab:betamatched: beta-matched chorded rings
bash scripts/05_residuals_premise.sh        # sec:res-residual, tab:slack: P_self + symmetric-pair experiment
bash scripts/06_subdivision_dial.sh         # sec:res-dial, tab:dial: diverse vs reuse subdivision, apol+outer
bash scripts/07_selfcand_rate.sh            # sec:res-rankone, fig:selfcand: self-candidate rate, + WN18RR
bash scripts/08_negsample_intervention.sh   # sec:res-negsample, tab:negsample: reserved-slot fix
bash scripts/09_capacity.sh                 # sec:res-capacity: dim x epoch x scoring sweep, MuRE ablation
bash scripts/10_realworld_roads.sh          # sec:res-roads, tab:cities: Berlin/Paris/Rome
bash scripts/11_nonplanar_discussion.sh     # Discussion: matched non-planar control
```

Or `bash scripts/run_all.sh` for all eleven in order. Several scripts share
generated data (04 and 11 both use the β=1995 chorded ring; 01's checkpoints
are reused, not retrained, by 05/07/08) -- run them in numeric order the
first time.

## Known gaps

Three pieces of new_v2.tex's methodology don't have an identified script in
this package (or in the source repo, as far as this package's construction
could establish) -- each is called out in its script with a `KNOWN GAP`
comment rather than silently skipped or guessed at:

- **sec:res-frequency**'s regression (Hits@1 on log edges-per-relation, a
  cyclic indicator, and their interaction) -- `03_frequency_confound.sh`.
- **sec:res-residual**'s exact `tab:slack` construction (P_self on each
  family's single base cell, 4 models) -- `bridge_norms.py`'s own defaults
  compute the dose-*sweep* version (4 families, 2 models) instead;
  `05_residuals_premise.sh` extends it to what tab:slack needs but this
  hasn't been verified against the table itself.
- **sec:res-rankone**'s held-out-triples self-candidate check (230 triples
  per family, drawn from top/bottom terciles of cycle-basis edge
  participation) -- `07_selfcand_rate.sh`.

If you have access to the numbers these gaps are supposed to reproduce,
that's the fastest way to close them -- work backward from the target
number to the missing script, rather than forward from a guess.
