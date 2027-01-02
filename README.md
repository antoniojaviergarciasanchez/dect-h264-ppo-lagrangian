# Stress-Resilient Model-Predictive Reinforcement Learning for Embedded H.264 Video Streaming over DECT NR+ in Mobile IoT Networks

This repository contains the hardware-calibrated digital testbed, budget-aware
receding-horizon planner, recurrent Proximal Policy Optimization (PPO)
controller, controlled QARC-DECT baseline, nested capability study,
long-horizon stress evaluation, publication artifacts, and IEEE manuscript.

## IEEE IoT Journal revision and reproduction scope

Use the [IoTJ replication package v3.0.0](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/releases/tag/iotj-replication-v3.0.0) for the revised study.
Download the attached **IoTJ_Replication_v3.0.0.zip** file, extract it, install
its requirements and run `python verify_release.py` from its root.
The automatic source archives on GitHub contain the code snapshot alone.

The source and configuration for the main retraining run are pinned to
[198d51be](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/198d51bea17cf22c1a213cd61bf164dfecec9efb).
The six-method run used 30 independently trained policies and 1,800 simulated
episodes. The full controller met all four limits in 214 of 300 episodes
and QARC-DECT in 86 of 300. The earlier archive in this repository has
different numerical results. The [historical reproduction guide](reproducibility/README.md)
and [verification report](reproducibility/VERIFICATION.md) describe that
archive. The manuscript in `paper/` is also an earlier version.

The component comparison evaluates the deterministic planner once on each
of 60 **1,800-s** route and evaluation-seed pairs. It met the four limits
in 41 cases. Feasible 180-s window coverage was 50.1% with planning alone
and 58.9% with planning and the learned actor. Changing just the mean delay
limit from 459 to 458 ms reverses the episode ranking against QARC-DECT.
The head-to-head performance comparisons are simulations.

For **Table VI of the revised paper**, use the [current horizon sweep](diagnostics/runs/current.csv)
with the minimum-cost fallback (`--protocol current`). At six seconds, **46/60**
short **180-s** episodes meet all four limits. The fixed fallback
(`--protocol legacy`) gives 40/60, as reported in the earlier manuscript.
The [workload study](diagnostics/PLANNER_COUNTS.md) is a separate experiment.

The [short-trial supplement](implementation/README.md) documents a distinct
comparison with physical hardware. Agreement of nominal actions is not a
long-horizon hardware benchmark. The aggregate data do not reproduce the
original firmware, unarchived trial inputs or calibration campaign.

## Environment and tests

Use Python 3.12 with the versions in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest implementation.test_validation -v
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

## Recompute the statistics from the historical archive

```bash
python reproducibility/check_long_horizon.py
python reproducibility/check_claims.py
```

These commands leave the historical archive intact. Directly invoking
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
