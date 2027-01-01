# Verification of the earlier 24-page IoT manuscript

> **Revised IoTJ study.** Use the [IoTJ replication package](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/releases/tag/iotj-replication-v3.0.0) for the retrained results and the additional component comparisons. Table VI reports **46/60** feasible 180-s episodes at six seconds with the minimum-cost fallback (`--protocol current`). The fixed fallback gives **40/60** on matched inputs. The separate planner-only comparison in Table IV has 41/60 feasible **1,800-s** episodes.
>
> The report below preserves the historical results and the names printed by the original verification programs.

**Stress-Resilient Model-Predictive Reinforcement Learning for Embedded H.264 Video Streaming over DECT NR+ in Mobile IoT Networks**

**Verdict.** The planner-only results can be regenerated. The long-horizon
statistics can be reproduced from the archived episode summaries. A short
training run works across all six methods and all five training seeds.
A complete retraining and independent replication of the historical calibration
and short trials have not been established.

The [reproduction guide](README.md) lists the commands and required data.
The audit used the original results in [76ffeddd](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/76ffeddd7ea803ac5daaee763136c4690ed44d04)
and the [repaired code](https://github.com/antoniojaviergarciasanchez/dect-h264-ppo-lagrangian/tree/7ffb26d40fe9d8e4ea4873263ae3a531c176be5e).
The historical CSV files, simulator and experiment configuration are unchanged.

## Independent simulator runs

| Experiment | Recomputed | Outcome |
|---|---:|---|
| Table VI, original sweep (v2.0.0, `legacy`) | 360 episodes | 41, 40, 40, 40, 40, 39 feasible out of 60 at horizons 3, 6, 9, 12, 18, 24 s |
| Supplementary horizon sweep (`current`, 76ffeddd) | 360 episodes | 46, 46, 46, 46, 46, 45 feasible out of 60 in the same order |
| Matched routes at 6 s | 60 + 60 episodes | Changing the fallback alone moved six episodes from infeasible to feasible |
| Table XIII, planner workload (76ffeddd) | 60 episodes | 30,267,978 eligible pairs across 10,800 decisions. Potential reduction of 87.54% relative to evaluating all pairs. |

Only the [original sweep](../diagnostics/runs/legacy.csv) supplies Table VI.
At 6 s, its fixed B01/MCS 3 fallback requests an IDR picture when screening
leaves no candidate. The [matched controls](../diagnostics/README.md#six-second-comparison)
hold the simulator, routes and seeds fixed. Switching to the minimum-cost
fallback raises the feasible count from 40 to 46 out of 60. The supplementary
sweep also changes one route, so the two full sweeps alone cannot isolate
the effect of the fallback.

All 900 planner-only rows matched the five reference files with absolute
tolerance 1e-10. These are counts of simulated decisions and candidate
pairs. No processor timing or battery consumption was measured.

## Replay of recorded actions

For the twelve released traces, the simulator matched 1,112,400 numeric
fields over 21,600 one-second steps. The planner admitted every one of
the 10,800 logged PPO actions. The 40 summary fields for each episode
also matched. These tests use recorded actions as inputs, so they cannot
establish that a newly trained actor will make the same choices.

## Checks using archived measurements and simulation outputs

- **Fig. 2.** The two panels can be regenerated from 1,440 C0 aggregate
  rows. Only the design and selected C0 outputs can be checked for the
  original 69,120-episode grid.
- **Tables II, III and XII.** The catalogue has 28 profiles and 150 actions.
  The deployed network excluding the critic has 209,590 parameters,
  838,360 FP32 bytes and 1,315,520 matrix MACs per decision.
- **Long-horizon study.** The grid has 1,800 unique 1,800-second episodes,
  300 per method. The five aggregate CSV files matched at absolute and
  relative tolerances of 1e-10. This included 143 paired comparisons with
  10,000 two-stage bootstrap samples each. Every printed entry in Tables
  IV and V matched. The training summaries, distributions, increments,
  effects by route and confidence interval signs agreed at printed precision.
- **Figs. 4–7.** Regenerated figures 4, 5 and 7 matched the PDF drawing
  instructions. Figure 6 had a vertical layout difference of at most
  0.4 pt. No numerical data difference was found.
- **Tables VIII–XI.** The six groups sum to 889/900 agreements on D and
  876/900 on E, or 1,765/1,800 overall. Their rounded summaries are
  consistent with the reported totals. The trial-level MAEs cannot be
  independently verified without the paired observations.

## Training check

The reference archive contains 30 training logs, 18,240 updates and
96,960 numerical metric values. The test environment used Python 3.12.16,
PyTorch 2.8.0+cpu, NumPy 2.3.5 and pandas 2.2.3 on an AVX512 CPU.
The code and emulation test suites passed 18 and 3 tests, respectively.

The pilot used 5,120 interactions for each of the 30 policies, or 153,600
in total. This is 1/64 of the study budget. For PPO it covers the first
five updates per policy. For QARC-DECT it covers the first 32 updates.

| Log fields | Matched | Checked |
|---|---:|---:|
| Mean reward, all methods | 285 | 285 |
| Mean PSNR-Y, PPO | 125 | 125 |
| Mean frame loss, PPO | 125 | 125 |
| Mean number of admissible actions, PPO | 125 | 125 |
| Optimizer losses and entropy, all methods | 85 | 855 |

The pilot confirms exact agreement for all 660 simulation metrics in these
prefixes. Of the 855 loss and entropy values, 770 differed beyond absolute
and relative tolerances of 1e-10. The largest absolute differences in PPO
policy and value loss were 3.48e-7 and 1.84e-4 or less, respectively.
The largest QARC-DECT critic loss difference was 0.01041 or less. The
available records do not identify the cause of the numerical differences.
The [per-model comparison](pilot_training_deltas.csv) gives the first
differing interaction and maximum absolute change for each metric.

The pilot started from the reference trainer with the reconstructed history
functions and a budget override. A second training run with the repaired
release reproduced the full-controller and QARC-DECT pilot training logs
and model tensors exactly for seed 101. All 30 pilot networks were loaded
with the released evaluator. The pilot evaluation used seed 4101, six routes
and 180 seconds per episode. After reloading the models, the second
evaluation reproduced all 7,200 fields across the 180 pilot episodes
exactly and yielded identical representative action traces. The pilot
does not reproduce the 1,800-second evaluation in the manuscript.

## Remaining evidence gaps

An independent run of the entire 9,830,400-interaction training budget and
the subsequent 3,240,000 evaluation steps has not been completed. The
original policy files are missing. The pilot cannot substitute for them.
The [full protocol](README.md#training-and-evaluation-in-an-isolated-directory)
can generate new weights and measure differences against the released
archive. The original screening generator, per-trial source data, event
schedules and short-trial logs remain necessary for the other experiments.
