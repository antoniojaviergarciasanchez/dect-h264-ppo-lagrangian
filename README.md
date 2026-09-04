# Stress-Resilient Model-Predictive RL for Embedded H.264 Video over DECT NR+

This repository contains the hardware-calibrated digital testbed, budget-aware
receding-horizon planner, recurrent Proximal Policy Optimization (PPO)
controller, controlled QARC-DECT baseline, nested capability study,
long-horizon stress evaluation, publication artifacts, and IEEE manuscript.

## Evidence boundary

The calibration campaign and reinforcement-learning evaluation are generated
by the version-controlled model. They are not over-the-air policy
measurements. The model is anchored to the embedded chain's record sizes,
queue capacities, 700-byte MCS-4 payload limit, 2.1-ms request pacing,
921600-baud UART, and measured static/dynamic video operating points. The
paper reports this distinction and the remaining propagation and hardware
limitations explicitly.

## Environment and tests

Python 3.11 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

PyTorch uses deterministic CPU execution. Every training seed writes a
checkpoint under `results/checkpoints/` and a CSV training log under
`results/`.

## Train the long-horizon study controllers

The paper uses seeds `101`, `202`, `303`, `404`, and `505`. QARC-DECT and each
of the five nested controller variants receive 327,680 environment
interactions per seed. The command below trains one seed per worker:

```bash
python src/train_long_horizon.py --workers 5
```

The proposed method uses a 160-unit gated recurrent network, an eight-epoch
history, four remaining-budget features, and a 6-s two-stage planner. Its 150
nominal actions derive from 28 profiles spanning 80--240 kbit/s, 6--10
frame/s, GOP lengths 3--15, MCS-dependent aggregation, MCS 0--4, two
distance-dependent power choices, and explicit IDR recovery.

The nested variants expose, in order: rate and frame rate; GOP structure;
MCS-compatible record aggregation; radio power; and explicit IDR recovery.
Every level retains the action set of the preceding level. QARC-DECT is trained
on the same stress distribution and with the same interaction budget.

## Evaluate and regenerate artifacts

The final evaluation uses six fixed stress protocols and ten seeds that were
not used for design or training. Each episode lasts 1,800 s:

```bash
source .venv/bin/activate
python src/evaluate_long_horizon.py --workers 5
python src/plot_long_horizon.py
```

The evaluator crosses five trained policies, ten evaluation seeds, and six
1,800-s routes, producing 300 paired episodes and 150 modeled hours per
method. It reports interruption rate and duration, time to first interruption,
decoder-resynchronization delay, P95/P99 latency and queue pressure, and the
fraction of rolling 180-s windows that jointly satisfy all operating limits.
Paired confidence intervals use a 10,000-replicate two-stage hierarchical
bootstrap that resamples trained policies and then episodes within each
policy. The plotter regenerates the publication figures and LaTeX result
tables.

## Build the manuscript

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
- `paper/main.tex`: independent IEEE manuscript.

Earlier PPO-Lagrangian, enhanced-profile, and one-step shield experiments remain
in the repository as development history. They are not the final proposed
controller and are not used for the main tables.
