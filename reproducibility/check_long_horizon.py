"""Recompute the archived stress statistics and check Tables IV–V and Figs. 4–7.

Run from the repository root with Python, NumPy, pandas and Matplotlib.
Optionally pass --manuscript-dir PATH to also read the 24-page source package.
This checks postprocessing of simulation summaries and training logs. It does
not replay policies or reconstruct within-episode metrics from one-second traces.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate_long_horizon as evaluation

RESULTS = ROOT / "results"
PREFIX = "long_horizon_stress"
TRAINING_SEEDS = (101, 202, 303, 404, 505)
ROUTES = evaluation.LONG_STRESS_ROUTES
SHAPES = {
    "summary": (6, 26),
    "routes": (36, 10),
    "paired_vs_qarc": (13, 6),
    "paired_by_route": (78, 7),
    "incremental": (52, 6),
}

# Data rows from the two input tables in the 24-page manuscript. Retain the
# printed precision, signs, units and method order, independent of captions.
TABLE_IV = r"""QARC-DECT & 34.55 & 0.508 & 27.91 & 483.1 & 0.028 & 44.7 & 7.11 & 28.7
Rate + FPS & 34.26 & 0.442 & 23.07 & 474.1 & 0.017 & 56.8 & 7.27 & 42.7
+ GOP & 34.42 & 0.491 & 24.64 & 480.1 & 0.039 & 53.2 & 7.27 & 40.7
+ MCS/aggregation & 34.46 & 0.458 & 22.35 & 481.7 & 0.043 & 56.1 & 6.67 & 46.7
+ power & 34.75 & 0.377 & 16.29 & 484.8 & 0.053 & 56.8 & 9.15 & 66.3
\textbf{+ IDR recovery (full)} & 34.74 & 0.351 & 14.22 & 484.7 & 0.053 & 57.1 & 9.09 & 72.0"""
TABLE_V = """PSNR-Y (dB) & +0.194 & [+0.039, +0.357]
Decoded-frame loss (pp) & -0.157 & [-0.189, -0.122]
Interruptions (/h) & -13.687 & [-15.860, -11.360]
P99 latency (ms) & +1.607 & [-3.156, +6.462]
Feasible 180-s windows (pp) & +12.424 & [+4.859, +20.128]
RF output energy (mJ/Mbit) & +1.987 & [+1.581, +2.386]"""

# SHA-256 of the decompressed page drawing commands in the four manuscript
# PDFs. This excludes changing PDF metadata and separately embedded fonts.
FIGURES = {
    "long_training_convergence": "58a0f05534023b0cc6a009a806658ea531097fdc334eb0373b06adc33fd538e7",
    "long_scenario_comparison": "ecb0bfcd9a1a780bf214db12982834efacc5ba707583141eebada7c963d71942",
    "long_capability_ladder": "6502ea287f8d08f0b7ea1147a718940fea068076b477e6ea18a83978033848b3",
    "long_reliability_distributions": "b64c228c43ba6a19c2618f4d81247a71b85be5f51528cf744e1cb604a3ddb76f",
}
# In the Linux reproduction of Fig. 6 only vertical coordinates and panel
# heights differ from the manuscript, by at most 0.4 PDF points.
FIG6_LINUX = "0549b05ddcb047febd038199824155015cc0df6433a7866017d563c1faf0e4b7"


def check_inputs(frame: pd.DataFrame) -> None:
    keys = ["algorithm", *evaluation.PAIR_KEYS]
    expected = pd.MultiIndex.from_product(
        [evaluation.METHOD_ORDER, TRAINING_SEEDS, range(4101, 4111), ROUTES], names=keys
    )
    actual = pd.MultiIndex.from_frame(frame[keys])
    pd.testing.assert_index_equal(actual.sort_values(), expected.sort_values())
    if not frame.episode_horizon_s.eq(1800).all() or not np.isfinite(
        frame.drop(columns=["algorithm", "route"]).to_numpy()
    ).all():
        raise ValueError("Invalid episode horizon or non-finite episode data")

    np.testing.assert_allclose(
        frame.frame_loss_rate, frame.total_lost_frames / frame.total_generated_frames,
        atol=1e-12, rtol=0,
    )
    np.testing.assert_array_equal(frame.interruptions_per_hour, 2 * frame.gap_count_gt_500ms)
    feasible = (
        (frame.frame_loss_rate <= 0.005)
        & (frame.mean_latency_ms <= 459)
        & (frame.queue_violation_rate <= 0.002)
        & (frame.gap_count_gt_500ms <= 10)
    )
    np.testing.assert_array_equal(frame.feasible, feasible.astype(float))
    if not frame.rolling_feasible_fraction.between(0, 1).all():
        raise ValueError("Invalid feasible-window fraction")
    window_counts = 1621 * frame.rolling_feasible_fraction
    np.testing.assert_allclose(window_counts, window_counts.round(), atol=1e-10, rtol=0)
    print("PASS  1,800 unique episodes, 300 per method, 900 modeled hours")

    logs = []
    for seed in TRAINING_SEEDS:
        log = pd.read_csv(RESULTS / f"training_budgeted_dmprl_stress_full_seed{seed}.csv")
        np.testing.assert_array_equal(log.interactions, np.arange(1, 321) * 1024)
        logs.append(log)
    training = pd.concat(logs)
    first, last = training.loc[training.index < 80], training.loc[training.index >= 240]
    entropy = training.loc[training.index == 319, "entropy"]
    values = (
        f"{first.mean_reward.mean():.3f}", f"{last.mean_reward.mean():.3f}",
        f"{first.mean_psnr_y_db.mean():.2f}", f"{last.mean_psnr_y_db.mean():.2f}",
        f"{entropy.min():.2f}", f"{entropy.max():.2f}",
        f"{training.mean_admissible_actions.mean():.1f}",
    )
    if values != ("3.599", "3.657", "33.84", "33.86", "1.05", "1.32", "10.9"):
        raise ValueError(f"Training summaries differ from the manuscript {values}")
    print("PASS  5 training logs, 320 updates each, training summaries")


def check_statistics(frame: pd.DataFrame, output: Path) -> None:
    print("Running 143 paired comparisons, 10,000 replicates each, seed 20260904", flush=True)
    evaluation.write_statistics(frame, list(ROUTES), output, PREFIX)
    for name, shape in SHAPES.items():
        filename = f"{PREFIX}_{name}.csv"
        generated = pd.read_csv(output / filename)
        if generated.shape != shape:
            raise ValueError(f"{filename} has unexpected dimensions {generated.shape}")
        pd.testing.assert_frame_equal(
            generated, pd.read_csv(RESULTS / filename), obj=filename,
            check_exact=False, atol=1e-10, rtol=1e-10,
        )
        print(f"PASS  {filename} ({shape[0]} rows, {shape[1]} columns)")


def table_rows(path: Path) -> str:
    table = path.read_text(encoding="utf-8")
    body = table.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].strip()
    return "\n".join(row.strip().removesuffix(r"\\").strip() for row in body.splitlines())


def page_commands(path: Path) -> bytes:
    # These single-page Matplotlib PDFs put the Flate-compressed page first.
    # This is deliberately limited to the four files under test.
    return zlib.decompress(path.read_bytes().split(b"\nstream\n", 1)[1])


def check_figures(output: Path, manuscript: Path | None) -> None:
    for number, (name, expected) in enumerate(FIGURES.items(), start=4):
        commands = page_commands(output / f"{name}.pdf")
        digest = hashlib.sha256(commands).hexdigest()
        if manuscript:
            reference = page_commands(manuscript / "figures" / f"{name}.pdf")
            if hashlib.sha256(reference).hexdigest() != expected:
                raise ValueError(f"Figure {number} differs from the reference manuscript")
        if digest == expected:
            print(f"PASS  Fig. {number} matches manuscript page drawing commands")
        elif number == 6 and digest == FIG6_LINUX:
            if manuscript:
                # Match commands and text exactly. Check differing coordinates.
                for left, right in zip(commands.split(), reference.split(), strict=True):
                    if left != right and abs(float(left) - float(right)) > 0.400001:
                        raise ValueError("Figure 6 geometry differs by more than 0.4 pt")
            print("PASS  Fig. 6 matches the known Linux layout (up to 0.4 pt vertical shift)")
        else:
            raise ValueError(
                f"Fig. {number} drawing commands differ ({digest}). "
                "Check the data, Matplotlib version, fonts and rendering environment."
            )


def check_outputs(frame: pd.DataFrame, output: Path, manuscript: Path | None) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(output / "mpl")
    import plot_long_horizon as plots

    if plots.ORDER != evaluation.METHOD_ORDER or plots.ROUTES != ROUTES:
        raise ValueError("Method or route order differs between evaluator and plots")
    plots.RESULTS = RESULTS
    plots.FIGURES = output
    plots.configure()
    plots.training_figure()  # Reads the five archived training logs.
    plots.scenario_figure(frame)
    plots.capability_figure(frame)
    plots.reliability_distribution_figure(frame)
    plots.RESULTS = output
    paired = pd.read_csv(output / f"{PREFIX}_paired_vs_qarc.csv")
    plots.latex_tables(frame, paired)
    for number, name, expected in (("IV", "main", TABLE_IV), ("V", "paired", TABLE_V)):
        filename = f"long_horizon_{name}_table.tex"
        if table_rows(output / filename) != expected:
            raise ValueError(f"Table {number} differs from the manuscript")
        if (RESULTS / filename).is_file() and table_rows(RESULTS / filename) != expected:
            raise ValueError(f"Archived Table {number} differs from the manuscript")
        if manuscript and table_rows(manuscript / "results" / filename) != expected:
            raise ValueError(f"Table {number} in the supplied source differs")
        print(f"PASS  Table {number}, all six data rows at printed precision")
    check_figures(output, manuscript)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-dir", type=Path, help="directory with main.tex, results/ and figures/")
    args = parser.parse_args()
    if args.manuscript_dir:
        source = (args.manuscript_dir / "main.tex").read_text(encoding="utf-8")
        tables = ["results/long_horizon_main_table.tex", "results/long_horizon_paired_table.tex"]
        for filename in tables + [f"{name}.pdf" for name in FIGURES]:
            if "{" + filename + "}" not in source:
                raise ValueError(f"main.tex does not reference {filename}")
    frame = pd.read_csv(RESULTS / f"{PREFIX}_episodes.csv")
    check_inputs(frame)
    with tempfile.TemporaryDirectory(prefix="long-horizon-") as directory:
        output = Path(directory)
        check_statistics(frame, output)
        check_outputs(frame, output, args.manuscript_dir)
    print("Scope limited to archived logs and episode summaries. No training or policy replay.")


if __name__ == "__main__":
    main()
