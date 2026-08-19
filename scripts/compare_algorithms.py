#!/usr/bin/env python3
"""Run a matched PPO/FlashSAC robustness and checkpoint comparison."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from orca_hand_rl.comparison import (
    PolicySpec,
    checkpoint_policy_spec,
    evaluate_comparison,
    load_policy_manifest,
    validate_policy_specs,
    write_comparison_outputs,
)
from orca_hand_rl.envs import TASK_NAMES


DEFAULT_TASK = "physical_grasp_right_residual"
DEFAULT_JITTERS = (0.0, 0.002, 0.005, 0.01)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate PPO and external FlashSAC checkpoints on the same ORCA "
            "Hand reset seeds and object-jitter conditions."
        )
    )
    parser.add_argument("--task", choices=TASK_NAMES, default=DEFAULT_TASK)
    parser.add_argument(
        "--manifest",
        type=Path,
        help=(
            "JSON policy manifest. Relative checkpoint paths are resolved from "
            "the manifest directory."
        ),
    )
    parser.add_argument(
        "--ppo-checkpoint",
        type=Path,
        action="append",
        default=[],
        help="SB3 PPO .zip checkpoint; repeat for training seeds/checkpoint steps.",
    )
    parser.add_argument(
        "--flashsac-checkpoint",
        type=Path,
        action="append",
        default=[],
        help=(
            "FlashSAC checkpoint directory or actor.pt; repeat for training "
            "seeds/checkpoint steps."
        ),
    )
    parser.add_argument(
        "--include-prior",
        action="store_true",
        help="Also evaluate zero residual (the fixed motion prior alone).",
    )
    parser.add_argument(
        "--flashsac-root",
        type=Path,
        default=Path("~/FlashSAC").expanduser(),
        help="Read-only external FlashSAC checkout used for actor layer definitions.",
    )
    parser.add_argument(
        "--eval-seeds",
        type=int,
        nargs="+",
        help="Explicit matched reset seeds. Overrides --seed-start/--episodes.",
    )
    parser.add_argument("--seed-start", type=int, default=20_000)
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of consecutive reset seeds when --eval-seeds is omitted.",
    )
    parser.add_argument(
        "--object-jitters",
        type=float,
        nargs="+",
        default=list(DEFAULT_JITTERS),
        metavar="METERS",
        help="Matched uniform XY reset-jitter radii.",
    )
    parser.add_argument(
        "--reference-label",
        help="Policy label used for paired deltas. Defaults to the first PPO.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch/SB3 inference device. CPU is the reproducible default.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of CPU policy-evaluation processes. Each worker loads one "
            "checkpoint at a time and evaluates its complete seed/jitter grid "
            "(default: 1, serial)."
        ),
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        help=(
            "Optional evaluator-side cap for smoke tests. Omit for benchmark "
            "runs so the environment's complete grasp/lift horizon is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Artifact directory (default: runs/comparisons/<timestamp>).",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _collect_specs(args: argparse.Namespace) -> list[PolicySpec]:
    specs: list[PolicySpec] = []
    if args.manifest is not None:
        specs.extend(load_policy_manifest(args.manifest))
    specs.extend(
        checkpoint_policy_spec("ppo", checkpoint) for checkpoint in args.ppo_checkpoint
    )
    specs.extend(
        checkpoint_policy_spec("flashsac", checkpoint)
        for checkpoint in args.flashsac_checkpoint
    )
    if args.include_prior:
        specs.append(
            PolicySpec(
                label="motion_prior",
                algorithm="prior",
                environment_steps=0,
            )
        )
    validate_policy_specs(specs)
    return specs


def _default_reference(specs: list[PolicySpec]) -> str:
    for spec in specs:
        if spec.algorithm == "ppo":
            return spec.label
    return specs[0].label


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.workers > 1 and args.device.lower() != "cpu":
        parser.error("--workers greater than 1 requires --device cpu")
    try:
        specs = _collect_specs(args)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    eval_seeds = (
        args.eval_seeds
        if args.eval_seeds is not None
        else list(range(args.seed_start, args.seed_start + args.episodes))
    )
    reference = args.reference_label or _default_reference(specs)
    output_dir = args.output_dir or (
        Path("runs") / "comparisons" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    if reference not in {spec.label for spec in specs}:
        parser.error(f"--reference-label {reference!r} does not match a policy label")
    if any(spec.algorithm == "flashsac" for spec in specs):
        layer_path = (
            args.flashsac_root.expanduser()
            / "flash_rl"
            / "agents"
            / "flashSAC"
            / "layer.py"
        )
        if not layer_path.is_file():
            parser.error(f"--flashsac-root has no actor layer file: {layer_path}")
    existing_outputs = [
        output_dir.expanduser() / name
        for name in ("results.json", "episodes.csv", "summary.csv", "paired.csv")
        if (output_dir.expanduser() / name).exists()
    ]
    if existing_outputs and not args.overwrite:
        parser.error(
            "output artifacts already exist; choose another --output-dir or pass "
            f"--overwrite: {existing_outputs[0]}"
        )

    episodes, policy_metadata = evaluate_comparison(
        specs,
        task=args.task,
        eval_seeds=eval_seeds,
        object_jitters=args.object_jitters,
        flashsac_root=args.flashsac_root,
        device=args.device,
        max_episode_steps=args.max_episode_steps,
        progress=lambda message: print(f"[compare] {message}", flush=True),
        workers=args.workers,
    )
    outputs = write_comparison_outputs(
        output_dir,
        task=args.task,
        specs=specs,
        eval_seeds=eval_seeds,
        object_jitters=args.object_jitters,
        episodes=episodes,
        policy_metadata=policy_metadata,
        reference_label=reference,
        make_plots=not args.no_plots,
        overwrite=args.overwrite,
    )
    print(json.dumps({"episodes": len(episodes), "outputs": outputs}, indent=2))


if __name__ == "__main__":
    main()
