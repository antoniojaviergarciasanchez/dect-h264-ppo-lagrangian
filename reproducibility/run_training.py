"""Rebuild policies in a fresh directory, without modifying archived results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (101, 202, 303, 404, 505)
PROTOCOLS = {
    # interactions per method per seed, evaluation seeds, evaluated seconds
    "pilot": (5120, (4101,), 180),
    "full": (327680, tuple(range(4101, 4111)), 1800),
}


def call(directory, program, *args):
    cmd = [sys.executable, "-u", str(directory / "src" / program), *map(str, args)]
    print("+", *cmd, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run(cmd, cwd=directory, env=env, check=True)


def names(seed):
    cfg = ("rate_fps", "rate_fps_gop", "rate_fps_gop_radio",
           "rate_fps_gop_radio_power", "full")
    for level in cfg:
        yield f"budgeted_dmprl_stress_{level}_seed{seed}"
    yield f"budgeted_stress_qarc_seed{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PROTOCOLS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    out = args.output.resolve()
    if out == ROOT or any(path == out or path in out.parents for path in
                          (ROOT / f for f in ("src", "configs", "results", "paper"))):
        parser.error("Use a separate run directory")
    interactions, test_seeds, horizon = PROTOCOLS[args.mode]
    import numpy as np
    import pandas as pd
    import torch

    if args.stage != "evaluate":
        out.mkdir(parents=True, exist_ok=False)
        for folder in ("src", "configs"):
            shutil.copytree(ROOT / folder, out / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (out / "results").mkdir()
        (out / "paper" / "figures").mkdir(parents=True)
        files = list((out / "src").glob("*.py")) + [out / "configs" / "experiment.json"]
        meta = dict(mode=args.mode, training_seeds=SEEDS, evaluation_seeds=test_seeds,
                    interactions=interactions, horizon=horizon, python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                    cpu_capability=torch.backends.cpu.get_cpu_capability(),
                    source_sha256={str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in files})
        (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        call(out, "train_long_horizon.py", "--workers", args.workers, "--interactions", interactions)
    else:
        meta = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        if meta["mode"] != args.mode or meta["interactions"] != interactions:
            parser.error("Mode mismatch, use the same protocol as training")
        for path, digest in meta["source_sha256"].items():
            if hashlib.sha256((out / path).read_bytes()).hexdigest() != digest:
                parser.error(f"Changed training environment: {path}")
    fingerprints = {}
    for seed in SEEDS:
        for stem in names(seed):
            checkpoint = out / "results" / "checkpoints" / (stem + ".pt")
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (data["seed"] != seed or data["configuration"]["interaction_budget"] != interactions
                    or data["configuration"]["training_route"] != "train-stress"):
                raise ValueError(f"Incorrect training setup in {checkpoint}")
            if "qarc" in stem:
                if data["algorithm"] != "budgeted_qarc":
                    raise ValueError(f"Incorrect baseline in {checkpoint}")
            elif (data["algorithm"] != "budgeted_dmprl_proposed"
                  or stem != f"budgeted_dmprl_stress_{data['configuration']['capability_level']}_seed{seed}"):
                raise ValueError(f"Incorrect capability in {checkpoint}")
            fingerprints[checkpoint.name] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            log = pd.read_csv(out / "results" / ("training_" + stem + ".csv"))
            if int(log.interactions.iloc[-1]) != interactions:
                raise ValueError(f"Incomplete training for {stem}")
    manifest = out / "checkpoint_sha256.json"
    if manifest.exists():
        if fingerprints != json.loads(manifest.read_text(encoding="utf-8")):
            raise ValueError("Checkpoints have changed since training")
    else:
        manifest.write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 30 trained checkpoints ({args.mode})", flush=True)
    if args.stage == "train":
        return
    prefix = "long_horizon_stress" if args.mode == "full" else "pilot"
    if list((out / "results").glob(prefix + "_*")):
        parser.error("Evaluation outputs already exist in this run")
    call(out, "evaluate_long_horizon.py", "--workers", args.workers,
         "--evaluation-seeds", ",".join(map(str, test_seeds)), "--horizon", horizon,
         "--output-prefix", prefix, *(["--episodes-only"] if args.mode == "pilot" else []))
    if args.mode == "full":
        call(out, "plot_long_horizon.py")
    subprocess.run([sys.executable, str(ROOT / "reproducibility" / "compare_training.py"),
                    "--mode", args.mode, "--run", str(out)], check=True)


if __name__ == "__main__":
    main()
