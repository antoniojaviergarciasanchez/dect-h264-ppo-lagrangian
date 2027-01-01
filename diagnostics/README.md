# Planner-only sensitivity to the prediction horizon

Use Python 3.12 and NumPy 2.3.5. Download and unpack the relevant repository
snapshot, then point `--repo` at its root (containing `src/` and `configs/`).

- [Legacy model, v2.0.0](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/fb866829ad902302012e064408f2b205f5b0deab)
- [Current diagnostic, commit 76ffeddd](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/76ffeddd7ea803ac5daaee763136c4690ed44d04)

The script checks both model files and the configuration against their
expected digests. It uses no actor, PyTorch installation or trained weights.

> **Revised IoTJ study.** Use the [IoTJ replication package](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/releases/tag/iotj-replication-v3.0.0) for the retrained results and the additional component comparisons. Table VI reports **46/60** feasible 180-s episodes at six seconds with the minimum-cost fallback (`--protocol current`). The fixed fallback gives **40/60** on matched inputs. The separate planner-only comparison in Table IV has 41/60 feasible **1,800-s** episodes.

## Which results enter the paper?

| Result | Reference file | Protocol |
|---|---|---|
| Earlier edition, Table VI | [legacy.csv](runs/legacy.csv) | v2.0.0, fixed fallback. At 6 s, 40/60 episodes meet all four limits. |
| Revised Table VI, Section VI.F | [current.csv](runs/current.csv) | 76ffeddd, minimum-cost fallback and a different scene-burst route. At 6 s, 46/60 episodes meet all four limits. |
| Fallback comparison in Code Availability | [fixed_fallback.csv](runs/fixed_fallback.csv) and [matched.csv](runs/matched.csv) | 76ffeddd, same six routes and ten seeds, changing only the fallback at 6 s. |
| Table XIII, Section VI.H | [planner_counts.csv](runs/planner_counts.csv) | Separate workload diagnostic at 6 s using 76ffeddd. See [planner counts](PLANNER_COUNTS.md). |

## Commands

Run from the directory containing `horizon_sweep.py`. Use a new output name
for each run. Each command prints the per-horizon summary as CSV.
The second command reproduces the revised Table VI. The first is historical.
The last two isolate the fallback change on matched inputs.

    python horizon_sweep.py --repo /path/to/v2 --protocol legacy --workers 4 --output legacy.csv
    python horizon_sweep.py --repo /path/to/76ffeddd --protocol current --workers 4 --output current.csv
    python horizon_sweep.py --repo /path/to/76ffeddd --protocol current --burst-route final-burst-motion --horizons 6 --workers 4 --output matched.csv
    python horizon_sweep.py --repo /path/to/76ffeddd --protocol current --burst-route final-burst-motion --fixed-fallback --horizons 6 --workers 4 --output fixed_fallback.csv

Each full sweep covers 360 episodes. Use, for example, `--horizons 3 6` for
a subset. Both protocols use the five TEST_ROUTES and seeds 4101 through
4110. The sixth route is final-burst-motion for legacy and stress-complexity-bursts
for current. The third command holds all six routes fixed relative to legacy.
It compares model versions on matched inputs. Other changes between versions
may also affect the results, so this comparison alone does not isolate a
specific code change. The legacy fallback selects the first eligible profile
B01, MCS 3, forced-IDR action. The current model minimizes a weighted
forecast cost when the physical mask is empty.

## Metrics

Each episode lasts 180 one-second epochs. At epoch t (starting at zero),
the model uses NumPy default_rng([seed, t]) and selects the highest scoring
retained action, breaking ties by the lowest index. H is the planner horizon
in seconds. The continuation weight is the sum of 0.94 to powers 1 through H−1.

The episode CSV reports arithmetic means of all 180 epoch values for loss
(frame loss, percent), lat (latency, ms), queue (queue overload, percent)
and psnr (PSNR-Y, dB). All epochs receive equal weight. Gaps are summed
interruptions longer than 500 ms. An episode is feasible when loss is at
most 0.5%, latency at most 459 ms, queue overload at most 0.2% and the gap
count at most one. These thresholds apply before rounding. Each summary
averages all five metrics across 60 episodes and sums the feasibility flags.
For comparison with archived CSVs, match rows by route, seed and H, allowing
for floating-point rounding in the last decimal places.


## Six-second comparison

The fourth command uses the same simulator and route set as the third
command. It replaces the sole fallback action with the first B01, MCS 3
forced-IDR action when no action passes the physical tests. Compare
fixed_fallback.csv with matched.csv to isolate this change. Compare
matched.csv with the H = 6 rows of current.csv to examine the route change.
The fallback change raises the feasible count from 40 to 46. Switching the
sixth route preserves that total but changes the outcome for two seeds.

The reference episode files are under runs/. The original sweep was
reconstructed from the versioned simulator. The diagnostic runner provided
here does not require the training module, does not reproduce the trained
policy experiments, and does not change either repository checkout.


## Planner workload

See [PLANNER_COUNTS.md](PLANNER_COUNTS.md) for the calculation of admissible
pair counts and the independent checks against the six-second sweep. These
files support the embedded resource analysis. The actor is disabled in this
diagnostic.

## Verify the manuscript results

Run from the root of a full Git checkout with the dependencies installed.

```sh
python diagnostics/verify.py
git worktree add --detach ../dect-v2 fb866829ad902302012e064408f2b205f5b0deab
python diagnostics/verify.py --rerun tmp/diagnostic-run --legacy-repo ../dect-v2 --workers 4
```

The verifier retains the original labels in its output. For the revised paper, read the current sweep in `runs/current.csv`.
The first command checks the archived rows, episode keys, thresholds,
matched contrasts and printed statistics. The last command requires a new
output directory. It recomputes 720 sweep episodes, 120 matched controls
and 60 workload episodes, then compares them to the five reference files
at an absolute tolerance of 1e-10. To recheck completed outputs without
simulating them again, run `python diagnostics/verify.py --inputs tmp/diagnostic-run`.
The current model and configuration must match the digests of 76ffeddd.
The training repairs leave these files unchanged.
