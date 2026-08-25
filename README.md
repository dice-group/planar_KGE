# paper_repro

Minimal reproduction package for the planar graph : Knowledge Graph Embeddings Under Planar Structural Constraints: A Controlled Study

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



## Running the experiments

```bash
bash scripts/01_realization_heatmap.sh      
bash scripts/02_dose_response.sh            
bash scripts/03_frequency_confound.sh      
bash scripts/04_holdout_generalization.sh   
bash scripts/05_residuals_premise.sh        
bash scripts/06_subdivision_dial.sh        
bash scripts/07_selfcand_rate.sh          
bash scripts/08_negsample_intervention.sh   
bash scripts/09_capacity.sh                
bash scripts/10_realworld_roads.sh        
bash scripts/11_nonplanar_discussion.sh  
```

Or `bash scripts/run_all.sh` for all eleven in order. Several scripts share
generated data (04 and 11 both use the β=1995 chorded ring; 01's checkpoints
are reused, not retrained, by 05/07/08) -- run them in numeric order the
first time.


