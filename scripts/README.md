# scripts/

Each numbered script reproduces one part of the paper: it generates
whatever cells/dials it needs, trains, and evaluates into one
`eval_report.json` per run directory. Run them in numeric order the first
time -- several reuse generated data or checkpoints from an earlier script
(noted below). `run_all.sh` runs 01-11 in order. Analysis and figures are
`notebooks/analysis.ipynb`, one section per script; the scripts themselves
only generate and train.

Environment variables:

| Variable | Default | What it does |
|---|---|---|
| `JOBS` | `1` | training runs held open at once. They share one GPU, so this trades memory headroom for wall time |
| `NUM_CORE` | `2` | worker count and CPU thread cap for direct run queues; the sweep commands use their default of 2 |
| `DEVICE` | `auto` | `auto` uses the GPU when one is visible, `cpu`/`gpu` force it. A base-cell run takes ~24 s either way, so on a busy or shared GPU `cpu` costs little |
| `PYTHON` | `.venv/bin/python` | interpreter |

Every script queues its runs and hands them to `main.py queue`, which keeps
`JOBS` alive at a time, writes one log per run under `Experiments/logs/`,
and reports which failed. Runs are individually resumable: a run whose
`model.pt` exists is not retrained and one whose `eval_report.json` exists
is not rescored, so re-running an interrupted script picks up where it
stopped. Training uses the GPU when one is visible (`main.py --device`).

| Script | Reproduces |
|---|---|
| `00_setup_env.sh` | One-time venv setup |
| `01_realization_heatmap.sh` | Figure 1 -- realization Hits@1, 6 models x 7 planar families x 5 seeds |
| `02_dose_response.sh` | Figure 2 -- Hits@1 vs relation-reuse index β/\|R\| on 4 families |
| `03_frequency_confound.sh` | Table 3 -- relation frequency as a confound (tree vs Apollonian) |
| `04_holdout_generalization.sh` | Table 4 -- held-out Hits@1, β∈{1995,900,300} chorded rings |
| `05_residuals_premise.sh` | Table 5 and supplement Table 19 -- all seven symmetric-pair families; the norms/residuals half is computed from 01's checkpoints in the notebook |
| `06_subdivision_dial.sh` | Table 6 and supplement Table 12 -- diverse/reuse subdivision at k=1,2,3 |
| `07_selfcand_rate.sh` | Figure 4 -- WN18RR training; the base-cell half is computed from 01's checkpoints in the notebook |
| `08_negsample_intervention.sh` | Table 7 -- reserved-slot negative-sampling intervention (delta against 01's baseline) |
| `09_capacity.sh` | Supplement Tables 3, 16–18 -- capacity, frozen TransH normals, MuRE scaling and bias ablations |
| `10_realworld_roads.sh` | Table 8 -- Berlin/Paris/Rome road networks |
| `11_nonplanar_discussion.sh` | Supplement Table 2 -- fixed matched random graph in `KGs/nonplanar` |
| `run_all.sh` | Runs `01`-`11` in order |

`check.py` is a small CPU verification of the parameter controls and checkpoint
reader. It is independent of the numbered training scripts. Reusing an output
directory skips existing results: use a fresh directory or `--force` when
changing a run's configuration. The notebook leaves missing results visible.
