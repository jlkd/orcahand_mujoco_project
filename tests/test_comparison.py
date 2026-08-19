from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from orca_hand_rl.comparison import (
    PolicySpec,
    aggregate_results,
    checkpoint_policy_spec,
    evaluate_comparison,
    infer_flashsac_actor_shape,
    load_policy_manifest,
    paired_results,
    run_matched_episode,
    write_comparison_outputs,
)


class _FakeMatchedEnv:
    """Small deterministic Gym-like environment for evaluator unit tests."""

    object_jitter = 0.0
    unwrapped: "_FakeMatchedEnv"

    def __init__(self) -> None:
        self.unwrapped = self
        self._position = np.zeros(3, dtype=np.float64)
        self._step = 0

    def _object_pos(self) -> np.ndarray:
        return self._position.copy()

    def reset(self, *, seed: int, options: dict[str, float]):
        rng = np.random.default_rng(seed)
        jitter = options["object_jitter"]
        self._position[:] = [
            0.7 + rng.uniform(-jitter, jitter),
            -0.1 + rng.uniform(-jitter, jitter),
            0.455,
        ]
        self._step = 0
        return np.array([self._position[0], self._position[1]]), {
            "is_success": False,
            "dropped": False,
            "object_height": self._position[2],
        }

    def step(self, action: np.ndarray):
        self._step += 1
        self._position[2] += 0.01 * max(float(action[0]), 0.0)
        success = self._step == 3 and action[0] > 0.5
        info = {
            "is_success": success,
            "dropped": False,
            "object_height": self._position[2],
            "contact_count": self._step,
            "residual_action_norm": float(np.linalg.norm(action)),
            "physical_closure": 0.2 * self._step,
            "reach_distance": 1.0 / self._step,
            "action_prior_score": 1.0 - 0.1 * abs(float(action[0])),
            "robot_right_margin": 0.2 - 0.01 * self._step,
        }
        return (
            np.array([self._position[0], self._position[1]]),
            float(action[0]),
            success,
            self._step >= 3 and not success,
            info,
        )


def _episode_row(
    *,
    label: str,
    algorithm: str,
    seed: int,
    success: bool,
    episode_return: float,
    steps: int,
    jitter: float = 0.002,
) -> dict[str, object]:
    return {
        "task": "physical_grasp_right_residual",
        "algorithm": algorithm,
        "policy_label": label,
        "checkpoint": None,
        "train_seed": 0,
        "environment_steps": steps,
        "object_jitter": jitter,
        "eval_seed": seed,
        "initial_object_x": 0.7 + seed * 1e-7,
        "initial_object_y": -0.1,
        "initial_object_z": 0.455,
        "success": success,
        "dropped": not success,
        "episode_return": episode_return,
        "episode_length": 10,
        "final_object_height": 0.50,
        "max_object_height": 0.55 if success else 0.49,
        "max_height_gain": 0.095 if success else 0.035,
        "max_contacts": 4 if success else 1,
        "mean_contacts": 2.0,
        "contact_step_fraction": 0.5,
        "three_contact_step_fraction": 0.2,
        "mean_residual_norm": 0.1,
        "max_residual_norm": 0.2,
        "mean_action_norm": 0.1,
        "max_physical_closure": 0.8,
        "min_reach_distance": 0.02,
        "min_robot_right_margin": 0.1,
        "episode_wall_seconds": 0.01,
    }


def test_run_matched_episode_records_diagnostics_and_is_seeded() -> None:
    first = run_matched_episode(
        _FakeMatchedEnv(),
        lambda obs: np.array([1.0, 0.0], dtype=np.float32),
        reset_seed=17,
        object_jitter=0.01,
        action_dim=2,
    )
    repeated = run_matched_episode(
        _FakeMatchedEnv(),
        lambda obs: np.array([1.0, 0.0], dtype=np.float32),
        reset_seed=17,
        object_jitter=0.01,
        action_dim=2,
    )

    assert first["success"]
    assert not first["dropped"]
    assert first["termination_reason"] == "success"
    assert first["episode_return"] == 3.0
    assert first["max_contacts"] == 3.0
    assert first["mean_residual_norm"] == 1.0
    assert first["max_height_gain"] == pytest.approx(0.03)
    assert first["initial_object_x"] == repeated["initial_object_x"]
    assert first["initial_object_y"] == repeated["initial_object_y"]


def test_parallel_evaluation_matches_serial_grid_and_output_order() -> None:
    specs = [
        PolicySpec("prior_second", "prior", environment_steps=0),
        PolicySpec("prior_first", "prior", environment_steps=0),
    ]
    kwargs = {
        "task": "physical_grasp_right_residual",
        "eval_seeds": [19, 7],
        "object_jitters": [0.002, 0.0],
        "flashsac_root": Path("/unused-for-prior"),
        "max_episode_steps": 2,
    }
    serial_rows, serial_metadata = evaluate_comparison(specs, workers=1, **kwargs)
    parallel_rows, parallel_metadata = evaluate_comparison(specs, workers=2, **kwargs)

    expected_cells = [
        (label, jitter, seed)
        for label in ("prior_second", "prior_first")
        for jitter in (0.002, 0.0)
        for seed in (19, 7)
    ]
    assert [
        (row["policy_label"], row["object_jitter"], row["eval_seed"])
        for row in parallel_rows
    ] == expected_cells
    assert list(parallel_metadata) == ["prior_second", "prior_first"]
    assert parallel_metadata == serial_metadata

    # Episode duration is deliberately measured and will differ across
    # processes; every deterministic environment/policy field must match.
    def without_timing(row: dict[str, object]) -> dict[str, object]:
        return {
            key: value for key, value in row.items() if key != "episode_wall_seconds"
        }

    assert [without_timing(row) for row in parallel_rows] == [
        without_timing(row) for row in serial_rows
    ]


def test_parallel_evaluation_validates_worker_count_and_cpu_device() -> None:
    spec = PolicySpec("prior", "prior", environment_steps=0)
    kwargs = {
        "task": "physical_grasp_right_residual",
        "eval_seeds": [1],
        "object_jitters": [0.0],
        "flashsac_root": Path("/unused-for-prior"),
        "max_episode_steps": 1,
    }
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        evaluate_comparison([spec], workers=0, **kwargs)
    with pytest.raises(ValueError, match="requires device='cpu'"):
        evaluate_comparison([spec], workers=2, device="cuda", **kwargs)


def test_flashsac_shape_inference_handles_compiled_prefix() -> None:
    state = {
        "_orig_mod.embedder.w.w.weight": np.zeros((128, 43)),
        "_orig_mod.predictor.mean_bias": np.zeros(8),
        "_orig_mod.encoder.0.w1.w.weight": np.zeros((512, 128)),
        "_orig_mod.encoder.1.w1.w.weight": np.zeros((512, 128)),
    }
    assert infer_flashsac_actor_shape(state) == (43, 8, 128, 2)


def test_manifest_resolves_paths_and_metadata(tmp_path: Path) -> None:
    checkpoint = tmp_path / "models" / "seed7-run" / "step100"
    checkpoint.mkdir(parents=True)
    (checkpoint / "actor.pt").write_bytes(b"test")
    manifest = tmp_path / "comparison.json"
    manifest.write_text(
        json.dumps(
            {
                "policies": [
                    {
                        "label": "flash_seed7_step100",
                        "algorithm": "flashsac",
                        "checkpoint": "models/seed7-run/step100",
                        "train_seed": 7,
                        "environment_steps": 800,
                    },
                    {"label": "prior", "algorithm": "prior"},
                ]
            }
        ),
        encoding="utf-8",
    )

    specs = load_policy_manifest(manifest)
    assert specs[0].checkpoint == checkpoint.resolve()
    assert specs[0].train_seed == 7
    assert specs[0].environment_steps == 800
    assert specs[1].algorithm == "prior"

    inferred = checkpoint_policy_spec("flashsac", checkpoint)
    assert inferred.train_seed == 7


def test_aggregation_and_paired_deltas_use_same_seed_cells() -> None:
    episodes = [
        _episode_row(
            label="ppo",
            algorithm="ppo",
            seed=1,
            success=False,
            episode_return=1.0,
            steps=100,
        ),
        _episode_row(
            label="ppo",
            algorithm="ppo",
            seed=2,
            success=True,
            episode_return=3.0,
            steps=100,
        ),
        _episode_row(
            label="flash",
            algorithm="flashsac",
            seed=1,
            success=True,
            episode_return=4.0,
            steps=100,
        ),
        _episode_row(
            label="flash",
            algorithm="flashsac",
            seed=2,
            success=True,
            episode_return=5.0,
            steps=100,
        ),
    ]
    summaries = aggregate_results(episodes)
    ppo_summary = next(
        row
        for row in summaries
        if row["scope"] == "checkpoint" and row["policy_label"] == "ppo"
    )
    assert ppo_summary["success_rate"] == 0.5
    assert ppo_summary["mean_return"] == 2.0

    paired = paired_results(episodes, "ppo")
    assert len(paired) == 1
    assert paired[0]["pair_count"] == 2
    assert paired[0]["mean_success_rate_delta"] == 0.5
    assert paired[0]["mean_return_delta"] == 2.5
    assert paired[0]["resets_match"]


def test_algorithm_summary_uses_between_checkpoint_variation() -> None:
    episodes = [
        _episode_row(
            label="ppo_seed0",
            algorithm="ppo",
            seed=seed,
            success=False,
            episode_return=1.0,
            steps=100,
        )
        for seed in (1, 2)
    ] + [
        _episode_row(
            label="ppo_seed1",
            algorithm="ppo",
            seed=seed,
            success=True,
            episode_return=3.0,
            steps=100,
        )
        for seed in (1, 2)
    ]
    summary = next(
        row for row in aggregate_results(episodes) if row["scope"] == "algorithm_step"
    )

    assert summary["checkpoint_count"] == 2
    assert summary["checkpoint_mean_success_rate"] == 0.5
    assert summary["between_checkpoint_sem_success_rate"] == pytest.approx(0.5)


def test_writes_json_csv_and_plots(tmp_path: Path) -> None:
    episodes = [
        _episode_row(
            label="ppo100",
            algorithm="ppo",
            seed=1,
            success=False,
            episode_return=1.0,
            steps=100,
        ),
        _episode_row(
            label="ppo200",
            algorithm="ppo",
            seed=1,
            success=True,
            episode_return=3.0,
            steps=200,
        ),
        _episode_row(
            label="flash100",
            algorithm="flashsac",
            seed=1,
            success=True,
            episode_return=4.0,
            steps=100,
        ),
        _episode_row(
            label="flash200",
            algorithm="flashsac",
            seed=1,
            success=True,
            episode_return=5.0,
            steps=200,
        ),
    ]
    specs = [
        PolicySpec(
            "ppo100",
            "ppo",
            tmp_path / "ppo100.zip",
            train_seed=0,
            environment_steps=100,
        ),
        PolicySpec(
            "ppo200",
            "ppo",
            tmp_path / "ppo200.zip",
            train_seed=0,
            environment_steps=200,
        ),
        PolicySpec(
            "flash100",
            "flashsac",
            tmp_path / "flash100_checkpoint",
            train_seed=0,
            environment_steps=100,
        ),
        PolicySpec(
            "flash200",
            "flashsac",
            tmp_path / "flash200_checkpoint",
            train_seed=0,
            environment_steps=200,
        ),
    ]
    outputs = write_comparison_outputs(
        tmp_path / "out",
        task="physical_grasp_right_residual",
        specs=specs,
        eval_seeds=[1],
        object_jitters=[0.002],
        episodes=episodes,
        policy_metadata={spec.label: {} for spec in specs},
        reference_label="ppo100",
    )

    assert set(outputs) == {
        "results_json",
        "episodes_csv",
        "summary_csv",
        "paired_csv",
        "robustness_plot",
        "convergence_plot",
    }
    payload = json.loads(Path(outputs["results_json"]).read_text(encoding="utf-8"))
    assert payload["format_version"] == 1
    assert len(payload["episodes"]) == 4
    with Path(outputs["episodes_csv"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["policy_label"] for row in rows} == {
        "ppo100",
        "ppo200",
        "flash100",
        "flash200",
    }
    assert Path(outputs["robustness_plot"]).stat().st_size > 0
    assert Path(outputs["convergence_plot"]).stat().st_size > 0
