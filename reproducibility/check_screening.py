"""Audit the archived screening aggregates, action catalogue and actor arithmetic.

Run with Python 3.10+ and NumPy. No training, hardware or network access.
The 69,120 original calibration episodes cannot be replayed from these summaries.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "source_campaign"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import budgeted_environment as budget
from environment import DectH264Env, MCS_TABLE, POWER_LEVELS_DBM, VIDEO_PROFILES

DISTANCES = (5, 10, 20, 50, 100, 200, 500, 750, 1000)
POWERS = (-40, -30, -20, -16, -12, -8, -4, 0, 4, 7, 10, 13, 16, 19, 21, 23)
SCENES = ("dynamic", "static")
MCS = range(5)


def check(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name}: got {actual!r}, expected {expected!r}")


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def campaign_design():
    meta, = read_csv("free_space_campaign_metadata.csv")
    configs = read_csv("video_configurations.csv")
    splits = {f"C{i}": "train" for i in range(12)}
    splits.update({f"H{i}": "test" for i in range(1, 5)})
    check("configuration count", len(configs), len(splits))
    check("video splits", {r["config_id"]: r["split"] for r in configs}, splits)
    for r in configs:
        if r["split"] == "train":
            c = r["config_id"]
            p = next(p for p in VIDEO_PROFILES if p.name == c)
            fields = ("target_bitrate_kbps", "target_fps", "gop", "aggregation")
            check(c, (*[int(r[k]) for k in fields], r["drop_mode"]),
                  (p.bitrate_kbps, p.fps, p.gop, p.aggregation, p.drop_mode))
    sizes = [len(c) for c in (configs, DISTANCES, MCS, POWERS, SCENES)] + [3]
    fields = ("video_configurations", "distances", "mcs_values", "power_levels", "scenes", "replicates")
    check("grid dimensions", [int(meta[k]) for k in fields], sizes)
    check("distance limits", (float(meta["minimum_distance_m"]), float(meta["maximum_distance_m"])),
          (min(DISTANCES), max(DISTANCES)))
    check("frequency (MHz)", float(meta["frequency_mhz"]), 1893.888)
    check("episode count", (math.prod(sizes), int(meta["episode_count"])), (69120, 69120))
    print("Design only: 12 + 4 configurations, 69,120 episodes by factorization.")


def screening():
    """Reconstruct both panels from C0 summaries, ignoring archived flags as inputs."""
    rows = read_csv("free_space_power_summary_c0.csv")
    pending = set(product(SCENES, DISTANCES, MCS, POWERS))
    check("C0 grid size", len(rows), len(pending))
    ranges = {(p, m): 0 for p, m in product(POWERS, MCS)}
    cut = {}
    counts = dict.fromkeys(SCENES, 0)
    noise = -174 + 10 * math.log10(1.728e6) + 7
    thresholds = (-2.5, 0.5, 3.5, 6.5, 9.5)
    check("MCS thresholds", tuple(MCS_TABLE[m].snr_threshold_db for m in MCS), thresholds)
    for m in MCS:
        for delta in (-20, -1.35, 0, 1.35, 20):
            snr = thresholds[m] + delta
            expected = min(0.999, 1e-6 + (1 - 1e-6) / (1 + math.exp(delta / 1.35)))
            check(f"BLER at MCS {m}, SNR {snr}", math.isclose(DectH264Env._bler(snr, m), expected), True)
    for r in rows:
        scene, d, m, p = r["scene"], float(r["distance_m"]), int(r["mcs"]), int(r["tx_power_dbm"])
        key = scene, d, m, p
        if key not in pending:
            raise ValueError(f"Unexpected or duplicate grid point {key}")
        pending.remove(key)
        check("reference", (r["config_id"], r["split"]), ("C0", "train"))
        snr = p - 32.4 - 20 * math.log10(1893.888 * d / 1000) - noise
        for field, value in (("mean_link_snr_db", snr), ("link_margin_db", snr - thresholds[m])):
            check(f"{key} {field}", r[field], f"{value:.8f}")
        check(f"{key} simulated SNR", f"{DectH264Env._mean_snr_db(d, p):.8f}", r["mean_link_snr_db"])
        loss, gaps = float(r["frame_loss_rate"]), float(r["gap_count_gt_500ms"])
        # If no pictures arrive, latency is undefined and the point is infeasible.
        latency = float(r["mean_latency_ms"] or "nan")
        ok = loss <= 0.05 and latency <= 600 and gaps <= 1
        check(f"{key} operational", r["operational"], str(ok))
        counts[scene] += ok
        if scene == "dynamic" and ok:
            ranges[p, m] = max(ranges[p, m], d)
        if scene == "dynamic" and d == 1000 and m == 4 and p >= 0:
            energy = r["rf_energy_per_delivered_mbit_mj"]
            cut[p] = [str(p), f"{snr:.1f}", f"{100 * loss:.1f}", f"{float(r['decoded_fps']):.2f}",
                      f"{latency:.1f}" if math.isfinite(latency) else "--",
                      f"{float(energy):.2f}" if energy else "--"]
    check("operational C0 points", counts, {"dynamic": 89, "static": 500})
    archived = read_csv("operational_range_dynamic.csv")
    check("range rows", len(archived), len(POWERS))
    check("dynamic ranges", ranges,
          {(int(r["tx_power_dbm"]), m): float(r[f"mcs_{m}"]) for r in archived for m in MCS})
    for m in range(4):
        check(f"MCS {m} maximum", max(ranges[p, m] for p in POWERS), 0)
    check("MCS 4 reach (m)", [ranges[p, 4] for p in POWERS if p >= 10],
          [500, 750, 1000, 1000, 1000, 1000])
    tex = (DATA / "mcs4_1km_power_table.tex").read_text(encoding="utf-8")
    table = [[s.strip() for s in line.rstrip(" \\").split("&")] for line in tex.splitlines() if "&" in line]
    check("MCS 4 at 1 km", [cut[p] for p in sorted(cut)], table)
    check("loss (%), frames/s, RF mJ/Mbit", [(cut[p][2], cut[p][3], cut[p][5]) for p in (10, 16, 23)],
          [("8.4", "7.42", "5.51"), ("0.8", "8.03", "20.60"), ("0.8", "8.03", "103.27")])
    print(f"Fig. 2: {len(rows):,} C0 flags, SNRs and margins match. Operational points: {counts}.")
    print(f"  {len(ranges)} ranges match. MCS 4 at 10/13/16 dBm reaches 500/750/1,000 m.")
    print("  MCS 4 at 1 km: dBm, SNR dB, loss %, frames/s, latency ms, RF mJ/Mbit")
    for p in sorted(cut):
        print("   ", ", ".join(cut[p]))


def catalogue(settings):
    profiles, actions = budget.BUDGETED_VIDEO_PROFILES, budget.BUDGETED_ACTIONS
    dimensions = {"bitrate_kbps": list(range(80, 241, 20)), "fps": [6, 8, 10],
                  "gop": [3, 6, 9, 15], "aggregation": [7, 10], "drop_mode": ["fresh_idr"]}
    check("distinct profiles", len({tuple(getattr(p, k) for k in dimensions) for p in profiles}), 28)
    for field, levels in dimensions.items():
        check(field, sorted({getattr(p, field) for p in profiles}), levels)
    check("160 kbit/s example", sorted(p.gop for p in profiles if
          (p.bitrate_kbps, p.fps, p.aggregation) == (160, 10, 10)), [3, 6, 9])
    ceilings = [math.floor(700 * e / 3) for e in (0.5, 1, 1.5, 2, 3)]
    check("MCS payload limits", [DectH264Env._payload_limit(m) for m in MCS], ceilings)
    limits = [max(1, (size - 8) // 64) for size in ceilings]
    check("aggregation limits", limits, [1, 3, 5, 7, 10])
    check("adaptive power levels", tuple(POWER_LEVELS_DBM), tuple(p for p in POWERS if p >= 0))
    check("margin", settings["base_margin_db"], 11.5)
    pairs = {(a.profile_index, a.mcs) for a in actions if not a.force_idr}
    check("ordinary pairs per MCS", [sum(m == j for _, m in pairs) for j in MCS], [3, 6, 14, 18, 28])
    expected = {(i, m, o, False) for (i, m), o in product(pairs, (0, 1))}
    recovery = [i for i, p in enumerate(profiles) if
                80 <= p.bitrate_kbps <= 120 and p.fps == 8 and p.gop == 3]
    expected.update((i, m, o, True) for i, m, o in product(recovery, (3, 4), (0, 1)))
    check("catalogue length", len(actions), 150)
    check("power offsets and IDR actions",
          {(a.profile_index, a.mcs, a.power_offset, a.force_idr) for a in actions}, expected)
    for a in actions:
        check(a.name, a.effective_profile().aggregation, min(a.profile.aggregation, limits[a.mcs]))
    masks = [budget.capability_action_mask(level) for level in budget.CAPABILITY_LEVELS]
    check("nested masks", all((lo <= hi).all() for lo, hi in zip(masks, masks[1:])), True)
    sizes = [len(budget.BUDGETED_QARC_BITRATES_KBPS)] + [int(mask.sum()) for mask in masks]
    check("action counts", sizes, [8, 6, 20, 69, 138, 150])
    print(f"Tables II-III: {len(profiles)} profiles, {len(pairs)} ordinary pairs, "
          f"{sum(a.force_idr for a in actions)} recovery actions. Counts: {sizes}.")


def actor(settings):
    """Check the calculation against the architecture without importing torch."""
    tree = ast.parse((SRC / "agents.py").read_text(encoding="utf-8"))
    model = next(c for c in tree.body if isinstance(c, ast.ClassDef)
                 and c.name == "RecurrentMaskedActorCritic")
    methods = {n.name: n for n in model.body if isinstance(n, ast.FunctionDef)}
    # Match syntax trees rather than source formatting or random model parameters.
    expected = """
self.encoder = nn.Sequential(nn.Linear(observation_dim, hidden_size), nn.ReLU(), nn.LayerNorm(hidden_size))
self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
self.actor = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, action_dim))
"""
    actual = {ast.dump(n) for n in methods["__init__"].body}
    for node in ast.parse(expected).body:
        check(ast.unparse(node), ast.dump(node) in actual, True)
    readout = """
encoded = self.encoder(observation_sequence)
recurrent, _ = self.recurrent(encoded)
hidden = recurrent[:, -1]
return self.actor(hidden), self.critic(hidden).squeeze(-1)
"""
    check("last-step readout", list(map(ast.dump, methods["forward"].body)),
          list(map(ast.dump, ast.parse(readout).body)))
    training = ast.parse((SRC / "train_budgeted.py").read_text(encoding="utf-8"))
    assignments = {ast.dump(n) for n in ast.walk(training) if isinstance(n, ast.Assign)}
    for stmt in ('settings = dict(config["budgeted_dmprl"])', 'action_dim = len(BUDGETED_ACTIONS)',
                 'history_length = settings["history_length"]',
                 'model = RecurrentMaskedActorCritic(BUDGETED_OBSERVATION_DIM, action_dim, settings["hidden_size"])'):
        check(stmt, ast.dump(ast.parse(stmt).body[0]) in assignments, True)
    env = budget.BudgetedDectH264Env(seed=0)
    d, h = len(env.budgeted_observation()), settings["hidden_size"]
    k, a = settings["history_length"], len(budget.BUDGETED_ACTIONS)
    check("input size", d, budget.BUDGETED_OBSERVATION_DIM)
    check("d, h, K, A", (d, h, k, a), (29, 160, 8, 150))
    params = [d*h + 3*h, 6*h*h + 6*h, h*h + h + h*a + a]
    macs = [k*d*h, k*6*h*h, h*h + h*a]
    result = [(p, 4*p, m) for p, m in zip(params, macs)]
    result.append(tuple(map(sum, zip(*result))))
    check("actor", result, [(5120, 20480, 37120), (154560, 618240, 1228800),
                            (49910, 199640, 49600), (209590, 838360, 1315520)])
    print("Table XII: parameters, FP32 bytes, dense matrix MACs per decision")
    for name, row in zip(("Encoder", "GRU", "Actor head", "Total"), result):
        print(f"  {name:12}", ", ".join(f"{n:,}" for n in row))
    forecasts = {len(env._predict_action(i, settings)) for i in range(a)}
    check("forecasts per action", forecasts, {9})
    storage = (4*k*d, 4*forecasts.pop()*a, 4*(3+2*4)*a*a, (4+1)*a)
    check("illustrative storage", storage, (928, 5400, 990000, 750))
    print("  Bytes for history, forecasts, dense FP32 arrays and packed row maxima:", storage)
    print(f"  GRU share: {100*macs[1]/sum(macs):.1f}%. Illustrative matrix-only times:")
    for rate in (50, 100):
        ms = sum(macs) / (rate * 1000)
        print(f"  {rate} MMAC/s: {ms:.2f} ms ({ms/10:.2f}% of 1 s).")


if __name__ == "__main__":
    config = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
    campaign_design()
    screening()
    catalogue(config["budgeted_dmprl"])
    actor(config["budgeted_dmprl"])
    print("PASS: aggregate checks and static arithmetic only. No campaign replay or hardware profiling.")
