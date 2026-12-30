# Calibration screening and actor resource checks

This check targets the 24-page IoT manuscript and repository snapshot
`76ffeddd7ea803ac5daaee763136c4690ed44d04`. Run from the repository root
with Python 3.10+ and NumPy.

```sh
python reproducibility/check_screening.py
```

The check requires no PyTorch installation, trained weights or network access.
A discrepancy raises an exception and returns a nonzero exit status.

## Evidence and limits

- **Campaign design.** In `data/source_campaign/`, the files
  `free_space_campaign_metadata.csv` and `video_configurations.csv` establish
  the grid size and the split into 12 initial and four held-out configurations.
  The product 16 × 9 × 5 × 16 × 2 × 3 gives 69,120 scheduled episodes.
  Only C0 has archived grid summaries. The design alone cannot establish
  that every 60-second repetition ran.
- **Fig. 2.** The script checks the 1,440 unique C0 grid points in
  `free_space_power_summary_c0.csv`. It recomputes SNR and link margin and
  applies the three criteria to each aggregate row before comparing the
  archived flags. Loss must be at most 5%, mean latency at most 600 ms and
  the mean count of interruptions longer than 500 ms at most one. Missing
  latency fails the test. The 89 dynamic and 500 static qualifying points
  are counts of grid cells. For each of the 80 dynamic power–MCS pairs, the
  maximum qualifying distance (zero if none) must match
  `operational_range_dynamic.csv`. The nine MCS-4 points at 1 km and
  nonnegative power must match `mcs4_1km_power_table.tex` at its printed precision.
  The RF energy per delivered Mbit is undefined at 0 dBm because no bits arrive.
  The script also checks the simulator's instantaneous BLER formula at five
  SNR offsets per MCS. These spot checks do not recover per-fragment trials.
- **Tables II and III.** The script enumerates the 28 adaptive video profiles,
  payload limits, effective aggregations, 69 ordinary profile–MCS pairs, power
  offsets, 12 IDR actions and nested masks from the environment modules.
  These 28 profiles form a separate catalogue from the 16 screening settings.
- **Table XII.** The script checks the layer declarations and final-step
  readout in `src/agents.py`, the constructor in `src/train_budgeted.py`,
  the dimensions in `configs/experiment.json` and the environment. It
  derives actor parameters, FP32 bytes and matrix MACs for eight observations.
  The critic is excluded. The matrix count omits bias additions, normalization,
  nonlinearities and gate arithmetic. The storage and throughput examples
  are estimates. They do not measure peak RAM, CPU load or inference latency.

To redraw Fig. 2 from the checked summaries, install pandas and Matplotlib
and run the following command. This writes the figure in `paper/figures/`.

```sh
python -c "from src.plot_results import configure, campaign_screening_plot; configure(); campaign_screening_plot()"
```

## Material needed for a full replay

The archived summaries do not provide the original sweep driver, complete
campaign inputs, per-repetition seeds, raw outcomes or aggregation procedure.
Releasing these would permit independent replay and comparison of all 69,120
episodes, including the other 15 configurations and the handling of zero
deliveries. Actor arithmetic alone cannot validate a policy's performance.
