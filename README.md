# Stress-Resilient Model-Predictive Reinforcement Learning for Embedded H.264 Video Streaming over DECT NR+ in Mobile IoT Networks

This repository contains the hardware-calibrated digital testbed, budget-aware
receding-horizon planner, recurrent Proximal Policy Optimization (PPO)
controller, controlled QARC-DECT baseline, nested capability study,
long-horizon stress evaluation, publication artifacts, and IEEE manuscript.

## Reproducing the 24-page IoT manuscript

Start with the [reproduction guide](reproducibility/README.md) for a
result-by-result account, the exact commands and the remaining data gaps.
The manuscript in `paper/` is an earlier version. Table and figure numbers
in the guide refer to the 24-page manuscript.

For **Table VI**, use the [original horizon sweep](diagnostics/README.md)
(`v2.0.0`, `--protocol legacy`). At a six-second horizon, 40 of 60 episodes
meet all four limits. The 46/60 result comes from a supplementary test of
a different fallback rule. [Table XIII](diagnostics/PLANNER_COUNTS.md)
reports planner workload in a separate run. See the [verification report](reproducibility/VERIFICATION.md)
for the scope of each check.

The long-horizon stress study evaluates a simulator calibrated against
an embedded video chain. The [short-trial supplement](emulation/README.md)
documents a separate comparison with a physical system. The stress-study
outcomes are simulations. The initial calibration is archived as selected
summaries. The historical policy checkpoints and the original short-trial
executable are missing.

## Environment and tests

Use Python 3.12 with the versions in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest emulation.test_validation -v
```

## Train and evaluate the long-horizon controllers

Run a short pilot or the full study in a **new** directory. Each command
creates a separate copy of the source and configuration, trains the models,
evaluates them and compares the outputs to the archive.

```bash
python reproducibility/run_training.py --mode pilot --output tmp/pilot --workers 5
python reproducibility/run_training.py --mode full --output tmp/full --workers 5
```

The training seeds are 101, 202, 303, 404 and 505. The full study gives
QARC-DECT and each of the five nested controller variants 327,680 interactions
per seed. The pilot uses 5,120 interactions and shorter evaluation episodes.
Both use deterministic PyTorch CPU operations. Numerical differences can
accumulate across processor architectures and software builds. The restored
history helper in `src/train_shielded.py` is a reconstruction.

The proposed method uses a 160-unit gated recurrent network, an eight-epoch
history, four remaining-budget features, and a 6-s two-stage planner. Its 150
nominal actions derive from 28 profiles spanning 80--240 kbit/s, 6--10
frame/s, GOP lengths 3--15, MCS-dependent aggregation, MCS 0--4, two
distance-dependent power choices, and explicit IDR recovery.

The nested variants expose, in order: rate and frame rate; GOP structure;
MCS-compatible record aggregation; radio power; and explicit IDR recovery.
Every level retains the action set of the preceding level. QARC-DECT is trained
on the same stress distribution and with the same interaction budget.

## Recompute the published statistics from the archive

```bash
python reproducibility/check_long_horizon.py
python reproducibility/check_claims.py
```

These commands leave the published results intact. Directly invoking
`src/train_long_horizon.py`, `src/evaluate_long_horizon.py` or
`src/plot_long_horizon.py` in the reference checkout can overwrite them.

The evaluator crosses five trained policies, ten evaluation seeds, and six
1,800-s routes, producing 300 paired episodes and 150 modeled hours per
method. It reports interruption rate and duration, time to first interruption,
decoder-resynchronization delay, P95/P99 latency and queue pressure, and the
fraction of rolling 180-s windows that jointly satisfy all operating limits.
Paired confidence intervals use a 10,000-replicate two-stage hierarchical
bootstrap that resamples trained policies and then episodes within each
policy. The plotter regenerates the publication figures and LaTeX result
tables.

## Build the earlier manuscript in `paper/`

From the `paper/` directory, use an IEEE-compatible LaTeX installation:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The article is written to `paper/main.pdf`. Preserve the repository layout
because the manuscript imports generated tables from `results/`.

## Reproducibility map

- `configs/experiment.json`: seeds, budgets, planner thresholds, and optimizers.
- `src/environment.py`: radio, video, queue, decoder, and stress-route model.
- `src/budgeted_environment.py`: 29-feature budget state, 150-action catalog,
  MCS-dependent aggregation, remaining budgets, and receding-horizon planner.
- `src/agents.py`: recurrent masked PPO and QARC-DECT networks.
- `src/train_long_horizon.py`: matched multiseed training for the capability study.
- `src/evaluate_long_horizon.py`: paired 1,800-s evaluation and bootstrap analysis.
- `src/plot_long_horizon.py`: publication figures and LaTeX tables.
- `results/long_horizon_stress_episodes.csv`: final episode-level data.
- `results/long_horizon_stress_summary.csv`: aggregate method results.
- `results/long_horizon_stress_routes.csv`: route-specific results.
- `results/long_horizon_stress_paired_vs_qarc.csv`: paired intervals.
- `results/long_horizon_stress_paired_by_route.csv`: route-specific intervals.
- `results/long_horizon_stress_incremental.csv`: adjacent capability effects.
- `results/long_horizon_stress_representative_traces.csv.gz`: selected traces.
- `paper/figures/long_*.pdf`: publication vector figures.
- `paper/main.tex`: earlier IEEE manuscript with its own figure and table numbering.
