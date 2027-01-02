# Reproducing the earlier 24-page IoT manuscript

> **Revised IoTJ study.** Use the [IoTJ replication package](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/releases/tag/iotj-replication-v3.0.0) for the retrained results and the additional component comparisons. Table VI reports **46/60** feasible 180-s episodes at six seconds with the minimum-cost fallback (`--protocol current`). The fixed fallback gives **40/60** on matched inputs. The separate planner-only comparison in Table IV has 41/60 feasible **1,800-s** episodes.
>
> The report below preserves the historical results and the names printed by the original verification programs.

See [the verification results](VERIFICATION.md) for the completed runs,
training differences and evidence gaps.

The reference data are the stress results and calibration summaries in
[76ffeddd](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/76ffeddd7ea803ac5daaee763136c4690ed44d04).
The figure, table and section numbers below refer to the 24-page manuscript.
The older manuscript under `paper/` has a different scope and numbering.

**A complete, independent reproduction of every simulation is still unavailable.**
The following steps separate recomputing statistics from generating new
episodes and recovering historical policies.

| Results | What the scripts do | Limitation |
|---|---|---|
| Fig. 2 and Section III.C | Rebuild the plotted C0 series from 1,440 grid summaries. Check the selection criteria, the 80 ranges and the 1-km data. | The 69,120 original calibration trials cannot be regenerated. |
| Tables II and III | Enumerate the profiles, MCS combinations and nested action counts. | These are design checks. |
| Fig. 4 and Section VI.A | Check the five full-controller learning curves and the reported training statistics. Check the update grids in all 30 logs. | The logs do not contain the original network tensors. |
| Tables IV–V, Figs. 5–7, Sections VI.B–E and VII | Recompute means, empirical distributions, paired contrasts and bootstrap intervals from 1,800 archived episode summaries. Regenerate the tables and plots. | Twelve episodes have one-second action traces. The other 1,788 are released at episode resolution. |
| Table VI, Section VI.F | Run the planner alone with v2.0.0 and `--protocol legacy`. Check [legacy.csv](../diagnostics/runs/legacy.csv). | The fixed fallback gives 40/60 feasible episodes at 6 s. |
| Supplementary fallback analysis in Code Availability | Compare [fixed_fallback.csv](../diagnostics/runs/fixed_fallback.csv) with [matched.csv](../diagnostics/runs/matched.csv) at 6 s. | Both runs use the same simulator and routes. The minimum-cost fallback gives 46/60. |
| Table VII and the short trials in Section VI.G, Tables VIII–XI | Check protocol metadata, grouped means and action counts. The supplement can analyze new paired logs. | Historical receiver replay, the 599-picture IDR pilot, source fitting, command replay and closed-loop trials cannot be reconstructed from the group summaries. |
| Table XII | Recalculate the recurrent actor dimensions, parameters, storage, matrix operations and conditional timing examples. | There is no new device profiling in these checks. |
| Table XIII, Section VI.H | Follow the [planner workload instructions](../diagnostics/PLANNER_COUNTS.md) to run `planner_counts.py` against `76ffeddd` with the actor disabled. Check [planner_counts.csv](../diagnostics/runs/planner_counts.csv). | The 87.54% figure concerns the number of candidate pairs. Device timing was not measured. |

## Environment and checks

Use a full checkout, Python 3.12 and the packages pinned in
[`requirements.txt`](../requirements.txt). Run the following commands at the
repository root. Choose a CPU build of PyTorch 2.8.0 for CPU-only systems.
A full installation is only needed for training, evaluating checkpoints,
the integration tests and the optional episode-summary check.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest discover -s tests -v
python -m unittest implementation.test_validation -v
python reproducibility/check_screening.py
python reproducibility/plot_screening.py --output tmp/figure2.pdf
python reproducibility/compare_training.py --mode archive
python reproducibility/check_claims.py
python reproducibility/check_short_trials.py
python diagnostics/verify.py
python reproducibility/check_long_horizon.py
python reproducibility/replay_traces.py --check-mask --check-summary
```

The archive checks do not modify `results/`. Use a new path for the Fig. 2
plot. See [the screening notes](SCREENING.md) for the source data and
[the validation supplement](../implementation/README.md) for the required log format.

### Stress statistics and action replay

The archive has 300 episodes per method, with five training seeds, ten
evaluation seeds and six routes. Each episode lasts 1,800 seconds.
`check_long_horizon.py` recomputes 143 paired comparisons, each with
10,000 hierarchical bootstrap samples. It preserves the original RNG order
and seed 20260904. This step may take several minutes. Tables and plots are
built in a temporary directory. If you have the 24-page LaTeX source, add
`--manuscript-dir /path/to/source` to check its table files, figure drawing
commands and inclusions in `main.tex`. Numerical checks and PDF checks are
separate. Matplotlib and font versions may affect page geometry.

`check_claims.py` checks the printed results at their stated precision.
It reads the archived CI endpoints. The separate bootstrap step recomputes
them. In Section VI.D, zero feasible-window coverage includes all 50
decoder-recovery episodes per method and also 30 of the 50 UART-congestion
episodes for QARC-DECT.

`replay_traces.py` replays the executed actions for the full controller and
QARC-DECT on every route for training seed 101 and evaluation seed 4101.
It compares 21,600 seconds and 1,112,400 numeric fields. The optional
`--check-mask` checks whether the planner admitted each recorded PPO action.
The optional `--check-summary` compares 40 episode fields for each of the
12 traces. Replaying a known action does not test which action the historical
actor would have selected.

### Planner-only simulations

```sh
git worktree add --detach ../dect-v2 fb866829ad902302012e064408f2b205f5b0deab
python diagnostics/verify.py --rerun tmp/diagnostic-run --legacy-repo ../dect-v2 --workers 4
```

These simulations require a fresh output directory and the v2 history.
An unpacked copy of that revision can be used instead of the worktree.
The archived-data command `python diagnostics/verify.py` alone does not run
the simulator. Read the line labelled `Table VI` for the manuscript’s horizon
sweep. The supplementary sweep uses the minimum-cost fallback and changes
one route. The [matched-route comparison](../diagnostics/README.md#six-second-comparison)
isolates the effect of the fallback rule.

## Training and evaluation in an isolated directory

`src/train_shielded.py` reconstructs the missing imports used by the
budgeted training and evaluation programs. It reuses the repository seed
and configuration functions. At reset it repeats the first 29-feature
observation eight times. The next observation replaces the oldest sample
in a new FP32 sequence. This initialization is consistent with the early
training logs, but its original implementation was unavailable.

Choose one of the following runs, using a fresh directory each time.

```sh
python reproducibility/run_training.py --mode pilot --output tmp/pilot --workers 5
python reproducibility/run_training.py --mode full --output tmp/full --workers 5
```

| Protocol | Models | Interactions per model | Evaluation seeds | Episodes | Seconds per episode |
|---|---:|---:|---|---:|---:|
| Pilot | 30 | 5,120 | 4101 | 180 | 180 |
| Full | 30 | 327,680 | 4101–4110 | 1,800 | 1,800 |

Each run trains five PPO capability levels and QARC-DECT for seeds 101,
202, 303, 404 and 505 on `train-stress`. The pilot uses five complete PPO
updates and 32 QARC-DECT updates per seed and method. The full protocol
requires 9,830,400 training interactions plus 3,240,000 evaluation steps.
Use fewer workers on a small computer. Worker count controls the number
of seeds processed concurrently. Only the full evaluation runs the
publication bootstrap and regenerates the long-horizon figures and tables.

To separate the expensive stages, use the same directory for both commands.

```sh
python reproducibility/run_training.py --mode full --stage train --output tmp/staged --workers 5
python reproducibility/run_training.py --mode full --stage evaluate --output tmp/staged --workers 5
```

The runner copies the code and configuration, records the software versions
and file hashes in `protocol.json`, validates each checkpoint and records
its digest in `checkpoint_sha256.json`. Preserve these files alongside
`results/checkpoints/`. A repeat evaluation checks the configuration and
weight hashes. Existing evaluation outputs are protected from replacement.
Running the low-level training scripts directly in the reference checkout
can replace the archived logs.

### Interpreting the comparison

The runner writes `comparison.json` and `training_deltas.csv` in the run
directory. To repeat the comparison on an existing run, use
`python reproducibility/compare_training.py --mode full --run tmp/full`
or substitute the pilot mode and path. The archive is never the target of
a training run.

- Pilot mode compares the first 5,120 interactions of each log, reports
  numerical differences and checks the pilot episode grid. A successful
  pilot establishes that the pipeline runs. It cannot certify the study
  results. The pilot has a different episode length and training budget.
- Full mode checks every numeric training metric and compares the 40
  episode fields after matching by controller, training seed, evaluation
  seed and route. The reports `episode_deltas.csv` and `method_mean_deltas.csv`
  distinguish individual discrepancies from changes in method averages.
  A discrepancy above the numerical tolerances returns a nonzero exit
  status after writing the reports.
- The elementwise test is `abs(new - ref) <= 1e-10 + 1e-10 * abs(ref)`.
  This strict agreement check is separate from tests at printed precision.
  A change in the floating-point environment may alter optimization and
  ultimately action selection. Preserve the precise software build and CPU
  details for each new run.

## Inputs still needed

1. The original 30 trained checkpoints and execution environment, or a full
   retraining run that independently matches the archived observations.
   Newly trained checkpoints must retain their own provenance.
2. The original screening generator, all input models and seeds, and the
   per-repetition records or equivalent reference outputs for all 16
   configurations. See [SCREENING.md](SCREENING.md).
3. The short-trial simulator and fitted source data, the A–C picture and
   timing samples, D/E event schedules, policy weights, receiver and IDR
   command traces and paired output logs. The 1,765/1,800 agreement count
   can be summed directly. Rounded group means cannot independently
   establish the historical per-run MAEs.
