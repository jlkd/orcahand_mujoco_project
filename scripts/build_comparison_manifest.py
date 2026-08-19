#!/usr/bin/env python3
"""Build reproducible manifests for the matched PPO/FlashSAC checkpoint runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_SEEDS = (11, 23, 37, 53, 71)
CHECKPOINT_EVERY = 10_240
TOTAL_STEPS = 102_400
NUM_ENVS = 8


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ppo-root",
        type=Path,
        default=Path("runs/orcahand_comparison_20260813/ppo"),
    )
    parser.add_argument(
        "--flashsac-root",
        type=Path,
        default=Path(
            "~/FlashSAC/models/orcahand_comparison_20260813/flashsac"
        ).expanduser(),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--include-prior", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    steps = (
        [TOTAL_STEPS]
        if args.final_only
        else list(range(0, TOTAL_STEPS + 1, CHECKPOINT_EVERY))
    )
    policies: list[dict[str, object]] = []
    for algorithm in ("ppo", "flashsac"):
        for seed in args.seeds:
            for environment_steps in steps:
                if algorithm == "ppo":
                    checkpoint = (
                        args.ppo_root
                        / f"seed{seed}"
                        / "checkpoints"
                        / f"step_{environment_steps:09d}"
                        / "model.zip"
                    )
                else:
                    interaction_step = environment_steps // NUM_ENVS
                    checkpoint = (
                        args.flashsac_root / f"seed{seed}" / f"step{interaction_step}"
                    )
                checkpoint = checkpoint.expanduser().resolve()
                if not checkpoint.exists():
                    raise FileNotFoundError(checkpoint)
                policies.append(
                    {
                        "label": f"{algorithm}_seed{seed}_step{environment_steps}",
                        "algorithm": algorithm,
                        "checkpoint": str(checkpoint),
                        "train_seed": seed,
                        "environment_steps": environment_steps,
                    }
                )
    if args.include_prior:
        policies.append(
            {
                "label": "motion_prior",
                "algorithm": "prior",
                "environment_steps": 0,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"policies": policies}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(policies)} policies to {args.output.resolve()}")


if __name__ == "__main__":
    main()
