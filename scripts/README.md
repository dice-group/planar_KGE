# scripts/

Each numbered script reproduces one part of the paper: it generates
whatever cells/dials it needs, trains, and evaluates. Run them in numeric
order the first time -- several reuse generated data or checkpoints from
an earlier script (noted below). `run_all.sh` runs 01-11 in order.
`PYTHON` overrides the interpreter (defaults to `.venv/bin/python`).

| Script | Reproduces |
|---|---|
| `00_setup_env.sh` | One-time venv setup |
| `01_realization_heatmap.sh` | Figure 1 -- realization Hits@1, 6 models x 7 planar families x 5 seeds |
| `02_dose_response.sh` | Figure 2 -- Hits@1 vs relation-reuse index β/\|R\| on 4 families |
| `03_frequency_confound.sh` | Table 3 -- relation frequency as a confound (tree vs Apollonian) |
| `04_holdout_generalization.sh` | Table 4 -- held-out Hits@1, β∈{1995,900,300} chorded rings |
| `05_residuals_premise.sh` | Table 5 -- relation norms/residuals and the self-outranking premise (reuses 01's checkpoints) |
| `06_subdivision_dial.sh` | Table 6 -- distinct relations per cycle, diverse vs reuse labeling |
| `07_selfcand_rate.sh` | Figure 4 -- self-candidate rate, base cells (reuses 01's checkpoints) + WN18RR |
| `08_negsample_intervention.sh` | Table 7 -- reserved-slot negative-sampling intervention (delta against 01's baseline) |
| `09_capacity.sh` | Capacity/coverage/parameterization sweep (embedding dim, epochs, KvsAll, MuRE ablation) |
| `10_realworld_roads.sh` | Table 8 -- Berlin/Paris/Rome road networks |
| `11_nonplanar_discussion.sh` | Discussion -- matched non-planar control, β=1995 chorded ring (shares data with 04) |
| `run_all.sh` | Runs `01`-`11` in order |
