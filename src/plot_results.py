"""Generate paper figures and report-ready result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
CAMPAIGN = ROOT / "data" / "source_campaign"

COLORS = {
    "fixed": "#5B6470",
    "qarc_dect": "#D97706",
    "ppo_unconstrained": "#2B6CB0",
    "ppo_lagrangian": "#1B7F5A",
}
LABELS = {
    "fixed": "Fixed",
    "qarc_dect": "QARC-DECT",
    "ppo_unconstrained": "PPO",
    "ppo_lagrangian": "PPO-Lagrangian",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def training_plot() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.35))
    selected_seeds = {101, 202, 303, 404, 505}
    for algorithm in ("ppo_unconstrained", "ppo_lagrangian"):
        files = [
            path
            for path in sorted(RESULTS.glob(f"training_{algorithm}_seed*.csv"))
            if int(path.stem.split("seed")[-1]) in selected_seeds
        ]
        if not files:
            continue
        frames = [pd.read_csv(path).set_index("update") for path in files]
        common = sorted(set.intersection(*(set(frame.index) for frame in frames)))
        reward = np.stack([frame.loc[common, "mean_reward"].to_numpy() for frame in frames])
        mean = pd.Series(reward.mean(axis=0)).rolling(10, min_periods=1).mean().to_numpy()
        raw_ci = 1.96 * reward.std(axis=0, ddof=1) / np.sqrt(len(reward)) if len(reward) > 1 else np.zeros_like(mean)
        ci = pd.Series(raw_ci).rolling(10, min_periods=1).mean().to_numpy()
        axes[0].plot(common, mean, color=COLORS[algorithm], label=LABELS[algorithm])
        axes[0].fill_between(common, mean - ci, mean + ci, color=COLORS[algorithm], alpha=0.18)
    lag_files = [
        path
        for path in sorted(RESULTS.glob("training_ppo_lagrangian_seed*.csv"))
        if int(path.stem.split("seed")[-1]) in selected_seeds
    ]
    for cost, label, color in (
        ("loss_cost", "Frame loss", "#B91C1C"),
        ("latency_cost", "Normalized latency", "#7C3AED"),
        ("queue_cost", "Queue", "#2563EB"),
        ("continuity_cost", "Continuity", "#111827"),
    ):
        frames = [pd.read_csv(path).set_index("update") for path in lag_files]
        common = sorted(set.intersection(*(set(frame.index) for frame in frames)))
        values = np.stack([frame.loc[common, cost].to_numpy() for frame in frames])
        mean = pd.Series(values.mean(axis=0)).rolling(10, min_periods=1).mean()
        axes[1].plot(common, mean, label=label, color=color)
    axes[0].set(title="Policy training", xlabel="Update", ylabel="Mean reward")
    axes[1].set(title="PPO-Lagrangian costs", xlabel="Update", ylabel="Mean per-step cost")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, ncol=2)
    axes[0].grid(alpha=0.2)
    axes[1].grid(alpha=0.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "training_convergence")


def campaign_screening_plot() -> None:
    range_data = pd.read_csv(CAMPAIGN / "operational_range_dynamic.csv")
    cut_data = pd.read_csv(CAMPAIGN / "free_space_power_summary_c0.csv")
    cut_data = cut_data[
        (cut_data.scene == "dynamic")
        & (cut_data.distance_m == 1000.0)
        & (cut_data.mcs == 4)
        & (cut_data.tx_power_dbm >= 0)
    ].sort_values("tx_power_dbm")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55))
    colors = ("#64748B", "#0F766E", "#D97706", "#B91C1C", "#111827")
    for mcs, color in zip(range(5), colors):
        axes[0].plot(
            range_data.tx_power_dbm,
            range_data[f"mcs_{mcs}"] / 1000.0,
            marker="o",
            markersize=2.6,
            color=color,
            label=f"MCS {mcs}",
        )
    axes[0].set(
        xlabel="Transmit power (dBm)",
        ylabel="Maximum operational distance (km)",
        title="Dynamic-scene feasibility screening",
        ylim=(-0.03, 1.07),
    )
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(alpha=0.2)

    loss_axis = axes[1]
    energy_axis = loss_axis.twinx()
    loss_axis.plot(
        cut_data.tx_power_dbm,
        100.0 * cut_data.frame_loss_rate,
        color="#B91C1C",
        marker="o",
        label="Frame loss",
    )
    energy_axis.plot(
        cut_data.tx_power_dbm,
        cut_data.rf_energy_per_delivered_mbit_mj,
        color="#1B7F5A",
        marker="s",
        label="RF energy",
    )
    loss_axis.axhline(5.0, color="#B91C1C", linestyle=":", linewidth=1.0)
    loss_axis.set(
        xlabel="Transmit power (dBm)",
        ylabel="Decoded-frame loss (%)",
        title="MCS 4 at 1 km",
    )
    energy_axis.set_ylabel("RF output energy (mJ/Mbit)", color="#1B7F5A")
    loss_axis.grid(alpha=0.2)
    handles_a, labels_a = loss_axis.get_legend_handles_labels()
    handles_b, labels_b = energy_axis.get_legend_handles_labels()
    loss_axis.legend(handles_a + handles_b, labels_a + labels_b, frameon=False, loc="upper center")
    fig.tight_layout(w_pad=2.2)
    save(fig, "campaign_feasibility_screening")


def aggregate_plot() -> None:
    summary = pd.read_csv(RESULTS / "evaluation_summary.csv")
    dynamic = summary[summary.route.isin(["outbound-dynamic", "roundtrip-dynamic", "step-stress"])]
    numeric = dynamic.groupby("algorithm", as_index=False).mean(numeric_only=True)
    algorithms = [name for name in ("fixed", "qarc_dect", "ppo_unconstrained", "ppo_lagrangian") if name in set(numeric.algorithm)]
    metrics = (
        ("psnr_y_db", "PSNR-Y (dB)"),
        ("mean_latency_ms", "Latency (ms)"),
        ("frame_loss_rate", "Frame loss (%)"),
        ("gap_count_gt_500ms", "Gaps per 180 s"),
        ("rf_energy_per_delivered_mbit_mj", "RF energy (mJ/Mbit)"),
        ("constraint_satisfaction_rate", "Feasible episodes (%)"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.0))
    for axis, (metric, ylabel) in zip(axes.flat, metrics):
        values = []
        for algorithm in algorithms:
            value = float(numeric.loc[numeric.algorithm == algorithm, metric].iloc[0])
            if metric in ("frame_loss_rate", "constraint_satisfaction_rate"):
                value *= 100.0
            values.append(value)
        positions = np.arange(len(algorithms))
        axis.bar(positions, values, color=[COLORS[name] for name in algorithms], width=0.68)
        axis.set_xticks(positions, [LABELS[name] for name in algorithms], rotation=18, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout(h_pad=1.2, w_pad=1.3)
    save(fig, "dynamic_aggregate_comparison")


def trace_plot() -> None:
    steps = pd.read_csv(RESULTS / "evaluation_steps.csv")
    route = "outbound-dynamic"
    evaluation_seed = 1101
    fig, axes = plt.subplots(4, 1, figsize=(7.05, 6.2), sharex=True)
    for algorithm in ("fixed", "qarc_dect", "ppo_lagrangian"):
        subset = steps[
            (steps.algorithm == algorithm)
            & (steps.route == route)
            & (steps.evaluation_seed == evaluation_seed)
        ]
        if algorithm != "fixed":
            first_seed = subset.training_seed.min()
            subset = subset[subset.training_seed == first_seed]
        subset = subset.sort_values("time_s")
        axes[0].plot(subset.time_s, subset.target_bitrate_kbps, label=LABELS[algorithm], color=COLORS[algorithm])
        axes[1].plot(subset.time_s, subset.mean_latency_ms, color=COLORS[algorithm])
        axes[2].plot(subset.time_s, 100.0 * subset.frame_loss_rate, color=COLORS[algorithm])
        axes[3].plot(subset.time_s, subset.tx_power_dbm, color=COLORS[algorithm])
    distance = steps[(steps.algorithm == "fixed") & (steps.route == route) & (steps.evaluation_seed == evaluation_seed)].sort_values("time_s")
    twin = axes[3].twinx()
    twin.plot(distance.time_s, distance.distance_m, color="#6B7280", linestyle="--", alpha=0.8)
    twin.set_ylabel("Distance (m)", color="#6B7280")
    axes[0].set_ylabel("Target rate\n(kbit/s)")
    axes[1].set_ylabel("Latency\n(ms)")
    axes[2].set_ylabel("Frame loss\n(%)")
    axes[3].set_ylabel("Power\n(dBm)")
    axes[3].set_xlabel("Time (s)")
    axes[1].axhline(600.0, color="#991B1B", linestyle=":", linewidth=1.0)
    axes[2].axhline(5.0, color="#991B1B", linestyle=":", linewidth=1.0)
    axes[0].legend(frameon=False, ncol=3, loc="upper center")
    for axis in axes:
        axis.grid(alpha=0.18)
    fig.tight_layout(h_pad=0.35)
    save(fig, "outbound_trace")


def latex_table() -> None:
    summary = pd.read_csv(RESULTS / "evaluation_summary.csv")
    dynamic = summary[summary.route.isin(["outbound-dynamic", "roundtrip-dynamic", "step-stress"])]
    table = dynamic.groupby("algorithm", as_index=False).mean(numeric_only=True)
    order = [name for name in ("fixed", "qarc_dect", "ppo_unconstrained", "ppo_lagrangian") if name in set(table.algorithm)]
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Performance over the held-out dynamic route profiles. Values are means over training seeds, evaluation seeds, and routes.}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Method & PSNR-Y (dB) & FPS & Loss (\\%) & Latency (ms) & Gaps & RF energy (mJ/Mbit) & Feasible (\\%) \\\\",
        "\\midrule",
    ]
    for algorithm in order:
        row = table[table.algorithm == algorithm].iloc[0]
        lines.append(
            f"{LABELS[algorithm]} & {row.psnr_y_db:.2f} & {row.decoded_fps:.2f} & "
            f"{100 * row.frame_loss_rate:.2f} & {row.mean_latency_ms:.1f} & "
            f"{row.gap_count_gt_500ms:.2f} & {row.rf_energy_per_delivered_mbit_mj:.1f} & "
            f"{100 * row.constraint_satisfaction_rate:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (RESULTS / "main_results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure()
    campaign_screening_plot()
    training_plot()
    aggregate_plot()
    trace_plot()
    latex_table()


if __name__ == "__main__":
    main()
