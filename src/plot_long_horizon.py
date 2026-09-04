"""Generate long-horizon stress figures and IEEE LaTeX tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"
PREFIX = "long_horizon_stress"
T_CRITICAL_95_DF4 = 2.776445

CAPABILITIES = (
    "rate_fps",
    "rate_fps_gop",
    "rate_fps_gop_radio",
    "rate_fps_gop_radio_power",
    "full",
)
ORDER = ("qarc_dect",) + CAPABILITIES
LABELS = {
    "qarc_dect": "QARC-DECT",
    "rate_fps": "Rate + FPS",
    "rate_fps_gop": "+ GOP",
    "rate_fps_gop_radio": "+ MCS/aggregation",
    "rate_fps_gop_radio_power": "+ power",
    "full": "+ IDR recovery (full)",
}
COLORS = {
    "qarc_dect": "#356DA4",
    "rate_fps": "#8E8E8E",
    "rate_fps_gop": "#C08B33",
    "rate_fps_gop_radio": "#8770A5",
    "rate_fps_gop_radio_power": "#C85D52",
    "full": "#167C64",
}
ROUTES = (
    "stress-range-sweep",
    "stress-shadowing-outages",
    "stress-complexity-bursts",
    "stress-decoder-recovery",
    "stress-uart-congestion",
    "stress-mixed-mobile",
)
ROUTE_LABELS = {
    "stress-range-sweep": "Range sweep",
    "stress-shadowing-outages": "RF attenuation",
    "stress-complexity-bursts": "Scene bursts",
    "stress-decoder-recovery": "Decoder recovery",
    "stress-uart-congestion": "UART congestion",
    "stress-mixed-mobile": "Mixed mobile",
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


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def mean_ci(frame: pd.DataFrame, metric: str) -> tuple[float, float]:
    policy_means = frame.groupby("training_seed")[metric].mean().to_numpy(dtype=float)
    return (
        float(policy_means.mean()),
        T_CRITICAL_95_DF4
        * float(policy_means.std(ddof=1))
        / np.sqrt(len(policy_means)),
    )


def training_figure() -> None:
    frames = []
    for seed in (101, 202, 303, 404, 505):
        frame = pd.read_csv(
            RESULTS / f"training_budgeted_dmprl_stress_full_seed{seed}.csv"
        )
        frame["seed"] = seed
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.75))
    series = (
        ("mean_reward", "Training reward"),
        ("mean_psnr_y_db", "Training PSNR-Y (dB)"),
        ("entropy", "Policy entropy"),
    )
    for axis, (metric, title) in zip(axes, series):
        pivot = data.pivot(index="interactions", columns="seed", values=metric)
        pivot = pivot.rolling(20, min_periods=1).mean()
        mean = pivot.mean(axis=1)
        ci = T_CRITICAL_95_DF4 * pivot.std(axis=1, ddof=1) / np.sqrt(pivot.shape[1])
        x = mean.index.to_numpy(dtype=float) / 1000.0
        axis.plot(x, mean, color=COLORS["full"], lw=1.4)
        axis.fill_between(x, mean - ci, mean + ci, color=COLORS["full"], alpha=0.18)
        axis.set_title(title)
        axis.set_xlabel("Environment interactions (thousands)")
        axis.grid(axis="y", alpha=0.24)
    save(fig, "long_training_convergence")


def scenario_figure(episodes: pd.DataFrame) -> None:
    metrics = (
        ("psnr_y_db", "PSNR-Y (dB)", 1.0),
        ("frame_loss_rate", "Decoded-frame loss (%)", 100.0),
        ("interruptions_per_hour", "Interruptions per hour", 1.0),
        ("p99_latency_ms", "P99 latency (ms)", 1.0),
        ("rolling_feasible_fraction", "Feasible 180-s windows (%)", 100.0),
        ("rf_energy_per_delivered_mbit_mj", "RF output energy (mJ/Mbit)", 1.0),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 5.5))
    x = np.arange(len(ROUTES))
    methods = ("qarc_dect", "full")
    for axis, (metric, title, scale) in zip(axes.flat, metrics):
        plotted_means = []
        for offset, method, marker in zip((-0.10, 0.10), methods, ("o", "s")):
            means, errors = [], []
            for route in ROUTES:
                values = episodes.loc[
                    (episodes.algorithm == method) & (episodes.route == route)
                ]
                mean, ci = mean_ci(values, metric)
                means.append(scale * mean)
                errors.append(scale * ci)
            yerr: list[float] | np.ndarray = errors
            if metric == "rolling_feasible_fraction":
                yerr = np.vstack(
                    [np.minimum(errors, means), np.minimum(errors, 100.0 - np.asarray(means))]
                )
            axis.errorbar(
                x + offset,
                means,
                yerr=yerr,
                color=COLORS[method],
                fmt=marker,
                linestyle="none",
                markersize=4.5,
                capsize=2,
                label=LABELS[method],
            )
            plotted_means.extend(means)
        axis.set_title(title)
        axis.set_xticks(
            x,
            [ROUTE_LABELS[route] for route in ROUTES],
            rotation=24,
            ha="right",
        )
        axis.tick_params(axis="x", labelsize=7)
        axis.grid(axis="y", alpha=0.24)
        if metric == "psnr_y_db":
            axis.set_ylim(min(plotted_means) - 0.35, max(plotted_means) + 0.35)
        if metric == "rolling_feasible_fraction":
            axis.set_ylim(-3, 100)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center")
    fig.subplots_adjust(top=0.90)
    save(fig, "long_scenario_comparison")


def capability_figure(episodes: pd.DataFrame) -> None:
    metrics = (
        ("frame_loss_rate", "Decoded-frame loss (%)", 100.0),
        ("interruptions_per_hour", "Interruptions per hour", 1.0),
        ("rolling_feasible_fraction", "Feasible 180-s windows (%)", 100.0),
        ("psnr_y_db", "PSNR-Y (dB)", 1.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.6))
    x = np.arange(len(ORDER))
    for axis, (metric, title, scale) in zip(axes.flat, metrics):
        means, errors = [], []
        for method in ORDER:
            mean, ci = mean_ci(episodes.loc[episodes.algorithm == method], metric)
            means.append(scale * mean)
            errors.append(scale * ci)
        lower = np.asarray(errors)
        upper = np.asarray(errors)
        if metric == "rolling_feasible_fraction":
            lower = np.minimum(lower, means)
            upper = np.minimum(upper, 100.0 - np.asarray(means))
        axis.errorbar(
            x[0], means[0], yerr=np.asarray([[lower[0]], [upper[0]]]), color=COLORS["qarc_dect"],
            marker="o", linestyle="none", markersize=4.8, capsize=2.5,
        )
        axis.errorbar(
            x[1:], means[1:], yerr=np.vstack([lower[1:], upper[1:]]), color="#343434",
            marker="o", markersize=4.8, capsize=2.5, lw=1.1,
        )
        axis.scatter(x[1:], means[1:], c=[COLORS[name] for name in CAPABILITIES], s=30, zorder=3)
        axis.axvline(0.5, color="#777777", ls=":", lw=0.7)
        axis.set_title(title)
        axis.set_xticks(x, [LABELS[name] for name in ORDER], rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.24)
    save(fig, "long_capability_ladder")


def reliability_distribution_figure(episodes: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for method in ("qarc_dect", "full"):
        group = episodes[episodes.algorithm == method]
        for axis, metric, scale in (
            (axes[0], "interruptions_per_hour", 1.0),
            (axes[1], "rolling_feasible_fraction", 100.0),
        ):
            values = np.sort(scale * group[metric].to_numpy(dtype=float))
            probability = np.arange(1, len(values) + 1) / len(values)
            axis.step(values, probability, where="post", color=COLORS[method], label=LABELS[method])
    axes[0].set_xlabel("Interruptions per hour")
    axes[1].set_xlabel("Feasible 180-s windows (%)")
    for axis in axes:
        axis.set_ylabel("Empirical CDF")
        axis.grid(alpha=0.24)
    axes[0].legend(frameon=False)
    save(fig, "long_reliability_distributions")


def recovery_trace_figure(traces: pd.DataFrame) -> None:
    selected = traces[
        (traces.route == "stress-decoder-recovery")
        & traces.algorithm.isin(("qarc_dect", "full"))
    ]
    full = selected[selected.algorithm == "full"]
    fig, axes = plt.subplots(4, 1, figsize=(7.25, 7.0), sharex=True)
    axes[0].plot(full.time_s, full.distance_m, color="#4A4A4A", lw=1.0)
    axes[0].set_ylabel("Distance (m)")
    for start, stop in _contiguous_intervals(full, "forced_radio_outage"):
        for axis in axes:
            axis.axvspan(start, stop, color="#CB5A4B", alpha=0.12, lw=0)
            axis.axvline(start, color="#CB5A4B", alpha=0.38, lw=0.55)
    for method in ("qarc_dect", "full"):
        group = selected[selected.algorithm == method]
        axes[1].step(group.time_s, group.target_bitrate_kbps, where="post", color=COLORS[method], lw=0.9, label=LABELS[method])
        rolling_loss = 100.0 * group.frame_loss_rate.rolling(10, min_periods=1).mean()
        axes[2].plot(group.time_s, rolling_loss, color=COLORS[method], lw=0.9)
        axes[3].step(group.time_s, group.decoder_synchronized, where="post", color=COLORS[method], lw=0.9)
    idr = full[full.force_idr > 0]
    axes[3].scatter(idr.time_s, np.full(len(idr), 0.5), color=COLORS["full"], marker="|", s=24, label="Explicit IDR")
    axes[1].set_ylabel("Rate (kbit/s)")
    axes[2].set_ylabel("10-s loss (%)")
    axes[3].set_ylabel("Decoder sync.")
    axes[3].set_xlabel("Time (s)")
    axes[1].legend(frameon=False, ncol=2)
    axes[3].legend(frameon=False, loc="lower right")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    save(fig, "long_recovery_trace")


def _contiguous_intervals(frame: pd.DataFrame, column: str) -> list[tuple[float, float]]:
    times = frame.loc[frame[column] > 0, "time_s"].to_numpy(dtype=float)
    if len(times) == 0:
        return []
    intervals: list[tuple[float, float]] = []
    start = previous = times[0]
    for current in times[1:]:
        if current > previous + 1.01:
            intervals.append((start, previous + 1.0))
            start = current
        previous = current
    intervals.append((start, previous + 1.0))
    return intervals


def latex_tables(episodes: pd.DataFrame, paired: pd.DataFrame) -> None:
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Long-horizon stress performance. Values are means over 300 paired 1,800-s episodes per method.}",
        "\\label{tab:long-main}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.6pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & PSNR-Y & Loss & Interrupt. & P99 lat. & P99 queue & Feasible & RF energy & Episode feasible \\\\",
        " & (dB) & (\\%) & (/h) & (ms) & pressure & windows (\\%) & (mJ/Mbit) & (\\%) \\\\",
        "\\midrule",
    ]
    for method in ORDER:
        group = episodes[episodes.algorithm == method]
        label = f"\\textbf{{{LABELS[method]}}}" if method == "full" else LABELS[method]
        lines.append(
            f"{label} & {group.psnr_y_db.mean():.2f} & {100 * group.frame_loss_rate.mean():.3f} & "
            f"{group.interruptions_per_hour.mean():.2f} & {group.p99_latency_ms.mean():.1f} & "
            f"{group.p99_queue_pressure.mean():.3f} & {100 * group.rolling_feasible_fraction.mean():.1f} & "
            f"{group.rf_energy_per_delivered_mbit_mj.mean():.2f} & {100 * group.feasible.mean():.1f} \\\\"
        )
    lines.extend(("\\bottomrule", "\\end{tabular}", "\\end{table*}"))
    (RESULTS / "long_horizon_main_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    chosen = {
        "psnr_y_db": ("PSNR-Y", "dB", 1.0),
        "frame_loss_rate": ("Decoded-frame loss", "pp", 100.0),
        "interruptions_per_hour": ("Interruptions", "/h", 1.0),
        "p99_latency_ms": ("P99 latency", "ms", 1.0),
        "rolling_feasible_fraction": ("Feasible 180-s windows", "pp", 100.0),
        "rf_energy_per_delivered_mbit_mj": ("RF output energy", "mJ/Mbit", 1.0),
    }
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{Paired difference: full controller minus QARC-DECT.}",
        "\\label{tab:long-paired}",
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
    (RESULTS / "long_horizon_paired_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure()
    episodes = pd.read_csv(RESULTS / f"{PREFIX}_episodes.csv")
    paired = pd.read_csv(RESULTS / f"{PREFIX}_paired_vs_qarc.csv")
    traces = pd.read_csv(RESULTS / f"{PREFIX}_representative_traces.csv.gz")
    training_figure()
    scenario_figure(episodes)
    capability_figure(episodes)
    reliability_distribution_figure(episodes)
    recovery_trace_figure(traces)
    latex_tables(episodes, paired)


if __name__ == "__main__":
    main()
