"""Generate publication figures and LaTeX tables for budget-aware MP-PPO."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"
ORDER = (
    "budgeted_dmprl",
    "qarc_dect_extended",
    "dynamic_planner_only",
    "recurrent_ppo_no_planner",
)
LABELS = {
    "budgeted_dmprl": "Budget-aware MP-PPO",
    "qarc_dect_extended": "QARC-DECT",
    "dynamic_planner_only": "Planner only",
    "recurrent_ppo_no_planner": "PPO without planner",
}
SHORT_LABELS = {
    "budgeted_dmprl": "MP-PPO",
    "qarc_dect_extended": "QARC",
    "dynamic_planner_only": "Planner",
    "recurrent_ppo_no_planner": "PPO",
}
COLORS = {
    "budgeted_dmprl": "#147D64",
    "qarc_dect_extended": "#2F6DAE",
    "dynamic_planner_only": "#B56B1F",
    "recurrent_ppo_no_planner": "#7A568F",
}


def configure() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "figure.dpi": 180,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def mean_ci(values: pd.Series) -> tuple[float, float]:
    array = values.to_numpy(dtype=float)
    return float(array.mean()), 1.96 * float(array.std(ddof=1)) / np.sqrt(len(array))


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}")
    plt.close(fig)


def training_figure() -> None:
    frames = []
    for seed in (101, 202, 303, 404, 505):
        frame = pd.read_csv(RESULTS / f"training_budgeted_dmprl_proposed_seed{seed}.csv")
        frame["seed"] = seed
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.8))
    series = (
        ("mean_reward", "Mean training reward"),
        ("mean_psnr_y_db", "Training PSNR-Y (dB)"),
        ("entropy", "Policy entropy"),
    )
    for axis, (metric, title) in zip(axes, series):
        pivot = data.pivot(index="interactions", columns="seed", values=metric)
        pivot = pivot.rolling(4, min_periods=1).mean()
        mean = pivot.mean(axis=1)
        ci = 1.96 * pivot.std(axis=1, ddof=1) / np.sqrt(pivot.shape[1])
        x = mean.index.to_numpy() / 1000.0
        axis.plot(x, mean, color=COLORS[ORDER[0]], lw=1.5)
        axis.fill_between(x, mean - ci, mean + ci, color=COLORS[ORDER[0]], alpha=0.18)
        axis.set_title(title)
        axis.set_xlabel("Environment interactions (thousands)")
        axis.grid(axis="y", alpha=0.23)
    save(fig, "budgeted_training_convergence")


def aggregate_figure(episodes: pd.DataFrame) -> None:
    metrics = (
        ("psnr_y_db", "PSNR-Y (dB)", 1.0),
        ("frame_loss_rate", "Decoded-frame loss (%)", 100.0),
        ("mean_latency_ms", "Mean latency (ms)", 1.0),
        ("gap_count_gt_500ms", "Interruptions per 180 s", 1.0),
        ("rf_energy_per_delivered_mbit_mj", "RF output energy (mJ/Mbit)", 1.0),
        ("feasible", "Jointly feasible episodes (%)", 100.0),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.1))
    x = np.arange(len(ORDER))
    for axis, (metric, title, scale) in zip(axes.flat, metrics):
        means, errors = [], []
        for algorithm in ORDER:
            mean, ci = mean_ci(episodes.loc[episodes.algorithm == algorithm, metric])
            means.append(scale * mean)
            errors.append(scale * ci)
        axis.bar(
            x,
            means,
            yerr=errors,
            color=[COLORS[name] for name in ORDER],
            capsize=2.5,
            width=0.70,
        )
        axis.set_title(title)
        axis.set_xticks(x, [SHORT_LABELS[name] for name in ORDER])
        axis.grid(axis="y", alpha=0.23)
        if metric == "psnr_y_db":
            axis.set_ylim(min(means) - 0.15, max(means) + 0.15)
        if metric == "mean_latency_ms":
            axis.axhline(459.0, color="#A33A4A", ls="--", lw=0.9)
    save(fig, "budgeted_aggregate_comparison")


def action_distribution_figure(steps: pd.DataFrame) -> None:
    proposed = steps[steps.algorithm == "budgeted_dmprl"]
    fields = (
        ("target_bitrate_kbps", "Target bitrate (kbit/s)"),
        ("gop", "GOP length (frames)"),
        ("mcs", "DECT NR+ MCS"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.9))
    for axis, (field, title) in zip(axes, fields):
        counts = proposed[field].value_counts(normalize=True).sort_index() * 100.0
        axis.bar(
            [str(int(x)) for x in counts.index],
            counts.values,
            color=COLORS["budgeted_dmprl"],
            width=0.72,
        )
        axis.set_title(title)
        axis.set_ylabel("Action share (%)")
        axis.grid(axis="y", alpha=0.23)
    save(fig, "budgeted_action_distribution")


def trace_figure(steps: pd.DataFrame) -> None:
    selected = steps[
        (steps.training_seed == 101)
        & (steps.evaluation_seed == 3101)
        & (steps.route == "holdout-asymmetric-climb")
        & steps.algorithm.isin(("budgeted_dmprl", "qarc_dect_extended"))
    ]
    proposed = selected[selected.algorithm == "budgeted_dmprl"]
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 7.1), sharex=True)
    axes[0].plot(proposed.time_s, proposed.distance_m, color="#4B4B4B", lw=1.2)
    axes[0].set_ylabel("Distance (m)")
    twin = axes[0].twinx()
    twin.plot(proposed.time_s, proposed.scene_complexity, color="#8A5AA3", ls="--", lw=1.0)
    twin.set_ylabel("Complexity", color="#6F477F")
    for algorithm in ("budgeted_dmprl", "qarc_dect_extended"):
        group = selected[selected.algorithm == algorithm]
        axes[1].step(
            group.time_s,
            group.target_bitrate_kbps,
            where="post",
            color=COLORS[algorithm],
            lw=1.0,
            label=LABELS[algorithm],
        )
        axes[3].plot(
            group.time_s,
            group.mean_latency_ms,
            color=COLORS[algorithm],
            lw=1.0,
        )
        failed = group[group.frame_loss_rate > 0.0]
        axes[3].scatter(
            failed.time_s,
            failed.mean_latency_ms,
            color=COLORS[algorithm],
            marker="x",
            s=13,
            zorder=4,
        )
    axes[2].step(
        proposed.time_s,
        proposed.mcs,
        where="post",
        color=COLORS["budgeted_dmprl"],
        lw=1.0,
        label="MCS",
    )
    mcs_twin = axes[2].twinx()
    mcs_twin.step(
        proposed.time_s,
        proposed.gop,
        where="post",
        color="#B24C63",
        lw=0.9,
        alpha=0.82,
        label="GOP",
    )
    axes[1].set_ylabel("Target bitrate\n(kbit/s)")
    axes[2].set_ylabel("MCS")
    mcs_twin.set_ylabel("GOP", color="#9B3D55")
    axes[3].set_ylabel("Latency (ms)")
    axes[3].set_xlabel("Time (s)")
    axes[3].axhline(459.0, color="#A33A4A", ls="--", lw=0.8)
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    save(fig, "budgeted_holdout_trace")


def latex_tables(summary: pd.DataFrame, paired: pd.DataFrame) -> None:
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Mean performance over 150 paired episodes on three strictly held-out routes.}",
        "\\label{tab:main_results}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.1pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & PSNR-Y & Frame rate & Loss & Mean lat. & P95 lat. & Interrupt. & RF energy & Feasible \\\\",
        " & (dB) & (frame/s) & (\\%) & (ms) & (ms) & (/180 s) & (mJ/Mbit) & (\\%) \\\\",
        "\\midrule",
    ]
    for algorithm in ORDER:
        row = summary[summary.algorithm == algorithm].iloc[0]
        label = (
            f"\\textbf{{{LABELS[algorithm]}}}"
            if algorithm == "budgeted_dmprl"
            else LABELS[algorithm]
        )
        lines.append(
            f"{label} & {row.psnr_y_db:.2f} & {row.decoded_fps:.3f} & "
            f"{100 * row.frame_loss_rate:.3f} & {row.mean_latency_ms:.2f} & "
            f"{row.p95_latency_ms:.2f} & {row.gap_count_gt_500ms:.2f} & "
            f"{row.rf_energy_per_delivered_mbit_mj:.2f} & {100 * row.feasible:.1f} \\\\"
        )
    lines.extend(("\\bottomrule", "\\end{tabular}", "\\end{table*}"))
    (RESULTS / "budgeted_main_results_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    chosen = {
        "psnr_y_db": ("PSNR-Y", "dB", 1.0),
        "frame_loss_rate": ("Frame loss", "pp", 100.0),
        "mean_latency_ms": ("Mean latency", "ms", 1.0),
        "gap_count_gt_500ms": ("Interruptions", "/180 s", 1.0),
        "rf_energy_per_delivered_mbit_mj": ("RF output energy", "mJ/Mbit", 1.0),
        "feasible": ("Feasible episodes", "pp", 100.0),
    }
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{Paired difference: proposed minus QARC-DECT.}",
        "\\label{tab:paired}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Metric & Difference & 95\\% CI \\\\",
        "\\midrule",
    ]
    for key, (label, unit, scale) in chosen.items():
        row = paired[paired.metric == key].iloc[0]
        lines.append(
            f"{label} ({unit}) & {scale * row.mean_difference:+.3f} & "
            f"[{scale * row.ci95_low:+.3f}, {scale * row.ci95_high:+.3f}] \\\\"
        )
    lines.extend(("\\bottomrule", "\\end{tabular}", "\\end{table}"))
    (RESULTS / "budgeted_paired_results_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    configure()
    episodes = pd.read_csv(RESULTS / "budgeted_holdout_ungated_episodes.csv")
    steps = pd.read_csv(RESULTS / "budgeted_holdout_ungated_steps.csv.gz")
    summary = pd.read_csv(RESULTS / "budgeted_holdout_ungated_summary.csv")
    paired = pd.read_csv(RESULTS / "budgeted_holdout_ungated_paired_vs_qarc.csv")
    training_figure()
    aggregate_figure(episodes)
    action_distribution_figure(steps)
    trace_figure(steps)
    latex_tables(summary, paired)


if __name__ == "__main__":
    main()
