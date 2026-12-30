"""Train the nested capability policies used by the long-horizon study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from budgeted_environment import CAPABILITY_LEVELS
from train_budgeted import train_budgeted_ppo, train_budgeted_qarc


def train_seed(
    seed: int,
    capabilities: list[str],
    interactions: int | None,
    skip_qarc: bool,
) -> list[str]:
    outputs: list[str] = []
    for capability in capabilities:
        tag = f"stress_{capability}"
        path = train_budgeted_ppo(
            seed,
            interactions_override=interactions,
            variant="proposed",
            training_route="train-stress",
            capability_level=capability,
            output_tag=tag,
        )
        outputs.append(str(path))
    if not skip_qarc:
        path = train_budgeted_qarc(
            seed,
            interactions_override=interactions,
            training_route="train-stress",
            output_tag="stress_qarc",
        )
        outputs.append(str(path))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--interactions", type=int)
    parser.add_argument(
        "--capabilities",
        default=",".join(CAPABILITY_LEVELS),
        help="Comma-separated nested MP-PPO capability levels.",
    )
    parser.add_argument("--skip-qarc", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value]
    capabilities = [value for value in args.capabilities.split(",") if value]
    unknown = sorted(set(capabilities) - set(CAPABILITY_LEVELS))
    if unknown:
        raise ValueError(f"unknown capability levels: {unknown}")

    if not seeds or len(set(seeds)) != len(seeds) or args.workers < 1:
        parser.error("Provide distinct seeds and a positive worker count")
    if len(set(capabilities)) != len(capabilities) or (not capabilities and args.skip_qarc):
        parser.error("Provide distinct capabilities and at least one controller")
    if args.interactions is not None:
        from train_shielded import load_config
        cfg = load_config()
        batches = []
        if capabilities:
            ppo = cfg["budgeted_dmprl"]
            batches.append(ppo["parallel_environments"] * ppo["rollout_steps"])
        if not args.skip_qarc:
            qarc = cfg["budgeted_qarc"]
            batches.append(qarc["parallel_agents"] * qarc["n_step"])
        if args.interactions <= 0 or any(args.interactions % b for b in batches):
            parser.error(f"--interactions must be positive and divisible by {batches}")
    if args.workers <= 1:
        for seed in seeds:
            for path in train_seed(
                seed, capabilities, args.interactions, args.skip_qarc
            ):
                print(path, flush=True)
        return

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as executor:
        futures = {
            executor.submit(
                train_seed,
                seed,
                capabilities,
                args.interactions,
                args.skip_qarc,
            ): seed
            for seed in seeds
        }
        for future in as_completed(futures):
            seed = futures[future]
            for path in future.result():
                print(f"seed={seed} {path}", flush=True)


if __name__ == "__main__":
    main()
