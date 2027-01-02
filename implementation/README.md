# Simulation and hardware comparison supplement

This directory documents the physical comparison in Section VI.G of the
24-page IoT manuscript (Tables VII–XI). The existing model, trained-policy evaluation procedures and
long-horizon results are described in the [root README](../README.md).
The scripts here are additional implementations for checking the published
protocol. The original short-trial executable and raw observations were
unavailable when preparing this supplement.

## Run from the repository root

Use Python 3.11 and the dependencies in the root requirements file.
The aggregate checks and calibration helpers use only the standard library.

    python implementation/validation.py
    python -m unittest implementation.test_validation -v
    python implementation/run_model.py --route static-near --seed 4101 --horizon 6 > planner.csv

The last command runs 180 one-second epochs of the existing event model.
It selects the retained action with the highest planner score, without a
learned actor. The diagnostic uses NumPy default_rng([seed, epoch]) to align
random draws. Run with `--help` for routes and horizon choices.
For Table VI in Section VI.F, use the [original horizon sweep](../diagnostics/README.md)
with v2.0.0 and `--protocol legacy` (40/60 feasible episodes at 6 s).
The minimum-cost fallback gives 46/60 in a separate matched-route diagnostic.
The single-route diagnostic cannot replay the short D/E trials. For the PPO
and QARC-DECT campaigns follow the [training guide](../reproducibility/README.md).

## Data provenance

- receiver_replay.csv contains the reported controlled-loss diagnostic
  (Table VIII). The 120 injected-loss tests are separate from physical RF losses.
- captures.csv and protocol.json transcribe Table IX. A–C calibrate the source.
  D and E are held out. The channel events describe simulation only. Their
  start times are unavailable. The 3-, 6- and 9-picture GOPs are initial values.
- closed_loop.csv contains the six reported groups in Tables X and XI. Each
  covers five policies and 60 epochs per policy. Summing matches gives
  889/900 on D and 876/900 on E, or 1,765/1,800 (98.1%) overall.
- bitrate_mae.csv records the baseline and refined bitrate errors for
  command replay and independent closed loops from Section VI.G.

These are manuscript aggregates. Each MAE is the average of absolute paired
run differences. Rounded group means alone cannot reconstruct the MAEs.
Matching nominal action indices does not imply matching RF events.

## Source model and independent paired analysis

source_model.py implements the nominal 10 fps acquisition gate and the
picture-size fit. Pass fit() an iterable of pre-transmission records with
capture, bitrate_kbps, gop_length, picture_position (one-based), gop_order
(one-based since a rate change), and encoded_bytes. Use captures A–C with
explicit recovery enabled. Orders 5 and above are pooled. At least five
samples are required. predict() selects the nearest eligible order, using
the earlier order to break ties as an implementation choice, or the supplied
baseline if the stratum has no eligible order.

For access to independently recorded logs, use the following interface.

    python implementation/validation.py --reference /path/to/reference --simulator /path/to/simulator

Each directory must contain these two CSV files with headers.

    runs.csv       capture,initial_gop,training_seed,received_kbps,mean_recovery_ms
    actions.csv    capture,initial_gop,training_seed,epoch,action_index

Use 30 runs per branch, epochs 0–59 and nominal indices 0–149 in the same
catalog. Use received NAL bits including repeated parameter sets and excluding
UART framing, divided by 60,000 for kbit/s. Measure recovery from the first
lost H4DX unit to UART completion of the next valid IDR. Pair independent
closed loops only. Command replay would force action agreement by design.

The physical reference uses ESP32-P4 hardware encoding and local planner
and actor inference, an open-space DECT NR+ link and measured UART timing.
The short simulator models packet delivery and UART service with queue
pressure inputs set to zero. Full replay would require the original source
samples, exact event schedules, controller checkpoints and paired logs.
This supplement contains no firmware, raw captures or reconstructed trial logs.
