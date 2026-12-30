"""Regenerate Fig. 2 from the archived C0 aggregates with NumPy and Matplotlib.

    python reproducibility/plot_screening.py --output tmp/figure2.pdf

Choose a new PDF, PNG or SVG path. No manuscript figure is read. Each range
is the largest sampled distance meeting all three criteria, or zero when no
point qualifies. At 1 km, RF energy per delivered Mbit is undefined at 0 dBm.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import check_screening


def panel_data():
    """Compute unrounded plot coordinates from the reference summary."""
    check_screening.screening()
    powers = check_screening.POWERS
    ranges = {m: dict.fromkeys(powers, 0.0) for m in check_screening.MCS}
    cut = {}
    for row in check_screening.read_csv("free_space_power_summary_c0.csv"):
        if row["scene"] != "dynamic":
            continue
        p, m = int(row["tx_power_dbm"]), int(row["mcs"])
        d = float(row["distance_m"])
        loss = float(row["frame_loss_rate"])
        latency = float(row["mean_latency_ms"] or "nan")
        gaps = float(row["gap_count_gt_500ms"])
        if loss <= 0.05 and latency <= 600 and gaps <= 1:
            ranges[m][p] = max(ranges[m][p], d / 1000)
        if m == 4 and d == 1000 and p >= 0:
            # NaN leaves a gap instead of inventing a zero-energy observation.
            energy = float(row["rf_energy_per_delivered_mbit_mj"] or "nan")
            cut[p] = 100 * loss, energy
    absent = [p for p, (_, energy) in cut.items() if not math.isfinite(energy)]
    check_screening.check("missing RF energy at 1 km (dBm)", absent, [0])
    return powers, ranges, sorted(cut.items())


def plot(output):
    powers, ranges, cut = panel_data()
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt

    style = {
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
        "legend.fontsize": 7.4, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "axes.linewidth": 0.7, "lines.linewidth": 1.4, "figure.dpi": 180,
        "pdf.fonttype": 42,
    }
    colors = ("#64748b", "#0f766e", "#d97706", "#b91c1c", "#111827")
    with mpl.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.55))
        for m, distance in ranges.items():
            left.plot(powers, [distance[p] for p in powers], "-o", ms=2.6,
                      color=colors[m], label=f"MCS {m}")
        left.set(title="Dynamic-scene feasibility screening",
                 ylabel="Maximum operational distance (km)", ylim=(-0.03, 1.07))
        left.legend(ncol=2, frameon=False)
        x = [p for p, _ in cut]
        energy_axis = right.twinx()
        loss_line, = right.plot(x, [v[0] for _, v in cut], "-o", color=colors[3], label="Frame loss")
        energy_line, = energy_axis.plot(x, [v[1] for _, v in cut], "-s", color="#1b7f5a", label="RF energy")
        right.axhline(5, ls=":", lw=1, color=colors[3])
        right.set(title="MCS 4 at 1 km", ylabel="Decoded-frame loss (%)")
        energy_axis.set_ylabel("RF output energy (mJ/Mbit)", color=energy_line.get_color())
        right.legend(handles=[loss_line, energy_line], frameon=False, loc="upper center")
        for axis in (left, right):
            axis.set_xlabel("Transmit power (dBm)")
            axis.grid(alpha=0.2)
        fig.tight_layout(w_pad=2.2)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            fig.savefig(stream, format=output.suffix[1:].lower(), dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved {output}. RF energy is undefined at 0 dBm and is omitted there.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New .pdf, .png or .svg file")
    path = parser.parse_args().output
    if path.suffix.lower() not in {".pdf", ".png", ".svg"}:
        parser.error("Choose a PDF, PNG or SVG output path.")
    if path.exists():
        parser.error(f"{path} already exists. Choose a new path.")
    plot(path)
