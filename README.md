# Budget-Aware Model-Predictive RL for Embedded H.264 over DECT NR+

This repository contains the hardware-calibrated digital testbed, budget-aware
receding-horizon planner, recurrent Proximal Policy Optimization (PPO)
controller, controlled QARC-DECT baseline, matched ablations, evaluation
artifacts, and IEEE manuscript for the study **Budget-Aware Model-Predictive
Reinforcement Learning for Embedded H.264 Video over DECT NR+**.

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

## Train the final controllers

The paper uses seeds `101`, `202`, `303`, `404`, and `505`. Each learned method
receives 327,680 environment interactions per seed.

```bash
for seed in 101 202 303 404 505; do
  python src/train_budgeted.py --algorithm proposed --seed "$seed"
  python src/train_budgeted.py --algorithm no_planner --seed "$seed"
  python src/train_budgeted.py --algorithm qarc --seed "$seed"
done
```

The proposed method uses a 160-unit gated recurrent network, an eight-epoch
history, four remaining-budget features, and a 6-s two-stage planner. Its 150
nominal actions derive from 28 profiles spanning 80--240 kbit/s, 6--10
frame/s, GOP lengths 3--15, MCS-dependent aggregation, MCS 0--4, two
distance-dependent power choices, and explicit IDR recovery.

`no_planner` keeps the same PPO architecture, reward, state, action catalogue,
seeds, and interaction budget but removes the physical/budget planner and its
logit bias. `qarc` implements the controlled QARC-DECT rate-only baseline. The
planner-only ablation requires no training and is evaluated by the next step.

## Evaluate and regenerate artifacts

The accepted final evaluation uses three strictly held-out route functions and
ten seeds that were not used for design or training:

```bash
source .venv/bin/activate
python src/evaluate_budgeted.py \
  --output-prefix budgeted_holdout_ungated
python src/plot_budgeted.py
```

The evaluator crosses five trained policies, ten evaluation seeds, and three
180-s routes, producing 150 paired episodes per method. It writes per-step
data, episode summaries, and paired 95% bootstrap intervals based on 10,000
resamples. The plotter regenerates all publication PDF/PNG figures and the two
LaTeX result tables.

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
- `src/environment.py`: radio, video, queue, decoder, and held-out route model.
- `src/budgeted_environment.py`: 29-feature budget state, 150-action catalogue,
  MCS-dependent aggregation, remaining budgets, and receding-horizon planner.
- `src/agents.py`: recurrent masked PPO and QARC-DECT networks.
- `src/train_budgeted.py`: proposed, no-planner, and QARC-DECT training.
- `src/evaluate_budgeted.py`: paired held-out evaluation and bootstrap analysis.
- `src/plot_budgeted.py`: publication figures and LaTeX tables.
- `results/budgeted_holdout_ungated_episodes.csv`: final episode-level data.
- `results/budgeted_holdout_ungated_steps.csv.gz`: final decision-epoch data.
- `results/budgeted_holdout_ungated_summary.csv`: aggregate method results.
- `results/budgeted_holdout_ungated_paired_vs_qarc.csv`: paired intervals.
- `results/budgeted_main_results_table.tex`: generated aggregate table.
- `results/budgeted_paired_results_table.tex`: generated paired table.
- `paper/figures/budgeted_*.pdf`: publication vector figures.
- `paper/main.tex`: independent IEEE manuscript.

Earlier PPO-Lagrangian, enhanced-profile, and one-step shield experiments remain
in the repository as development history. They are not the final proposed
controller and are not used for the main tables.
