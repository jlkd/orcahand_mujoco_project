# ORCA Hand MuJoCo RL Project

This project runs the official ORCA Hand models in MuJoCo and trains continuous-control policies with Stable-Baselines3. It keeps the upstream repositories unchanged in `orcahand_description/` and `orca_sim/`.

Ten tasks are available:

- `pose`: a small dense-reward benchmark created here. The right hand starts open and learns a flexed finger pose. Its reward combines physical joint error with commanded-target error, making it the recommended end-to-end sanity check on CPU.
- `cylinder`: a project-owned grasp-and-hold task using a native MuJoCo cylinder. Success requires active finger flexion, contacts from at least two hand bodies, position/velocity stability, and a 30-step continuous hold. This is the recommended object-manipulation demonstration.
- `cube`: the official `OrcaHandRightCubeOrientation` task. The policy must rotate a cube until its red face points upward without dropping it. It is substantially harder and needs much longer training and tuning.
- `arm_grasp`: the original assisted Panda + ORCA curriculum. It uses a soft
  weld and is retained only to reproduce the earlier reference checkpoint; its
  success rate is not a physical-grasp metric.
- `physical_grasp`: the contact-only Panda + ORCA tabletop task. A validated
  collision-free controller reaches a vertical cylinder, visibly curls the
  thumb and fingers, establishes six hand-body contacts, and lifts without any
  weld or object attachment.
- `physical_grasp_residual`: the trainable version of `physical_grasp`. PPO
  learns bounded corrections around the validated motion prior, a standard
  residual-RL formulation that avoids destructive whole-workspace exploration.
- `physical_grasp_right`: a separate, contact-only directional variant. From
  the robot base looking toward the cylinder, the wrist approaches on the
  robot's right with a positive signed lateral margin, wraps the fingers, and
  lifts. Its high approach pose is the actuator configuration validated in the
  manual MuJoCo Control panel, and this definition is independent of camera view.
- `physical_grasp_right_residual`: PPO learns bounded corrections around the
  new right-side motion prior. The original physical-grasp tasks and their
  checkpoints are unchanged.
- `openarm_physical_grasp`: a contact-only OpenArm v2 right arm + ORCA task.
  It descends to the table, approaches from the robot-right side, forms a
  six-body lateral power grasp, and lifts a vertical cylinder without a weld.
- `openarm_physical_grasp_residual`: PPO learns eight bounded corrections
  (seven arm targets plus coordinated hand closure) around that motion prior.

## Arm and hand model sources

The exact OpenArm description from the ORCA organization is in
`third_party/openarm_description/` (commit
`794e9095e2c72b3a732c76d08a47aecc67cc654b`). The newer official native
MuJoCo repository is also downloaded to `third_party/openarm_mujoco/` (commit
`9eadf86d5b9a0713fdc097019302e02e4b303083`).

`build_openarm_hand_model()` composes the official OpenArm v2 right arm with
ORCA: it removes the unused left arm and stock parallel gripper, mounts ORCA at
the documented right end-effector site through a collision-clear adapter, and
produces a 24-actuator model with no active grasp equality. The OpenArm task's
right-side IK trajectory and lateral power-grasp orientation are calibrated,
physically verified, and trained with residual PPO.

The first working training task therefore uses Google DeepMind's maintained Franka Panda MJCF from MuJoCo Menagerie, downloaded to `third_party/mujoco_menagerie/franka_emika_panda/` (commit `71f066ad0be9cd271f7ed58c030243ef157af9f4`). Panda has seven arm DoFs and a documented flange attachment site. `MjSpec` attaches the official ORCA Hand subtree to that flange at load time without modifying either upstream checkout.

The ORCA arm adapter explicitly declares radians. This is essential: without
that declaration, MuJoCo's independent MjSpec compilation reduced the ORCA
joint limits by 57.3x and made the fingers appear frozen. The physical task has
no equality/weld element, and success requires measured joint flexion, at
least three distinct hand-body contacts, and a sustained object lift.

## Installed environment

The lightweight MuJoCo environment is `.venv/` and uses Python 3.10. On this
machine, PPO training and saved-policy replay use the existing Isaac Lab Python
environment because it already contains PyTorch, Stable-Baselines3,
Gymnasium, and MuJoCo together:

```bash
cd /home/jykd/orcahand_mujoco_project
source .venv/bin/activate

# PPO training/replay interpreter used by the OpenArm reference run
/home/jykd/env_isaaclab/bin/python -c \
  "import torch, stable_baselines3, mujoco; print(torch.__version__, mujoco.__version__)"
```

Installed core versions are recorded in each training run's `metadata.json`. NumPy is pinned below 2 because this machine's system OpenCV binary was compiled against the NumPy 1.x ABI.

To recreate the environment on a machine where `python3 -m venv` works:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Verify MuJoCo and render the hand

Run both Gymnasium/SB3 checks and write a PNG snapshot:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/check_env.py \
  --task pose --snapshot artifacts/pose_random.png

MUJOCO_GL=egl .venv/bin/python scripts/check_env.py \
  --task cube --snapshot artifacts/cube_random.png

MUJOCO_GL=egl .venv/bin/python scripts/check_env.py \
  --task cylinder --snapshot artifacts/cylinder_random.png

MUJOCO_GL=egl .venv/bin/python scripts/check_env.py \
  --task arm_grasp --snapshot artifacts/arm_grasp_random.png
```

For the interactive MuJoCo viewer on a desktop session:

```bash
.venv/bin/python scripts/check_env.py --task cube --steps 500 --human
```

The check script itself is headless unless `--snapshot` or `--human` is supplied. Use `scripts/evaluate.py --human` to replay a trained policy interactively.

## Train

Train the cylinder grasp using the validated grasp-command bootstrap followed by PPO fine-tuning:

```bash
.venv/bin/python scripts/train.py \
  --task cylinder --algo ppo --bootstrap-cylinder \
  --timesteps 10000
```

Train the arm reach-grasp-lift task from demonstration warm-starts followed by PPO updates:

```bash
.venv/bin/python scripts/train.py \
  --task arm_grasp --algo ppo --bootstrap-arm \
  --timesteps 10000
```

Train the contact-only residual grasp policy:

```bash
.venv/bin/python scripts/train.py \
  --task physical_grasp_residual --algo ppo \
  --timesteps 10240
```

Train the separate right-side physical-grasp policy:

```bash
.venv/bin/python scripts/train.py \
  --task physical_grasp_right_residual --algo ppo \
  --timesteps 10240
```

Train the OpenArm + ORCA contact-only residual policy:

```bash
PYTHONPATH=src:orca_sim/src /home/jykd/env_isaaclab/bin/python scripts/train.py \
  --task openarm_physical_grasp_residual --algo ppo --bootstrap-arm \
  --timesteps 10240 --run-dir runs/openarm_orca_physical_grasp_ppo
```

The arm bootstrap is state-dependent: it demonstrates reach, close, and lift phases, then fits the PPO actor to those observations before normal on-policy updates. `bootstrap_model.zip` preserves that warm-start separately from `final_model.zip`.

The bootstrap initializes PPO's deterministic action mean with the known successful 17-actuator grasp command. PPO then trains normally in MuJoCo. Both the untrained, post-bootstrap, and post-training metrics are written to `metadata.json` so the contribution of each stage remains explicit.

Quick CPU training on the pose task:

```bash
.venv/bin/python scripts/train.py \
  --task pose --algo ppo --timesteps 50000
```

Longer experimental run on the official cube task:

```bash
.venv/bin/python scripts/train.py \
  --task cube --algo sac --timesteps 1000000
```

Each run creates `runs/<task>_<algorithm>_<timestamp>/` containing:

- `final_model.zip`: saved policy
- `metadata.json`: task, versions, settings, and before/after metrics
- `monitor.csv`: episode returns, lengths, and successes
- `tensorboard/`: TensorBoard event logs

### Included reference run

`runs/physical_grasp_residual_ppo_reference/` is the completed unassisted
tabletop-grasp run:

- PPO performed 10,240 simulator steps using bounded residual actions.
- saved-policy evaluation: 100% success across 10 episodes
- independent evaluation with ±2 mm cylinder jitter: 100% across 20 episodes
- minimum final hand-body contacts: 6
- mean final physical finger-closure score: 0.937
- mean final cylinder height: 0.557 m (from 0.455 m)
- grasp weld/equality: absent

The trained checkpoint is
`runs/physical_grasp_residual_ppo_reference/final_model.zip`. Its rendered
replay is `artifacts/physical_grasp_ppo_trained.mp4`; the independent scripted
validation replay is `artifacts/physical_grasp_scripted.mp4`.

`runs/physical_grasp_right_residual_ppo_reference/` is the completed right-side
variant. PPO performed 10,240 simulator steps and its deterministic saved-policy
evaluation succeeded in 5/5 episodes. The final contact-only grasp uses six hand
bodies and no equality/weld. The wrist remains at least 0.118 m on the
robot-base-relative right during deterministic evaluation, while the task
requires a minimum signed margin of 0.08 m. Its replay is
`artifacts/physical_grasp_right_ppo_trained.mp4`.

`runs/openarm_orca_physical_grasp_ppo/` is the completed OpenArm v2 right arm +
ORCA run. PPO performed 10,240 simulator steps and retained 100% success during
training and in the final 5-episode evaluation with $\pm2$ mm object-position
randomization. The physical grasp uses six distinct hand-body contacts, raises
the cylinder from 0.455 m to about 0.526 m, and never enables a weld. Its replay
is `artifacts/openarm_orca_physical_grasp_ppo.mp4`.

`runs/arm_grasp_ppo_reference/` is the legacy assisted arm-plus-hand run. Its
numbers measure weld-assisted lift completion, not physical grasping:

- untrained PPO: 0% success across 10 evaluation episodes
- demonstration warm-start: 100% across 10 episodes
- after 10,240 PPO simulator steps: 90% across 10 held-out episodes
- independent replay on 30 new randomized episodes: 90% success
- verified video episode: 100% success in 72 control steps

The RL-updated checkpoint is `runs/arm_grasp_ppo_reference/final_model.zip`; the preserved warm-start is `runs/arm_grasp_ppo_reference/bootstrap_model.zip`. The successful headless video is `artifacts/arm_grasp_ppo_trained.mp4`.

`runs/cylinder_ppo_bootstrap_reference/` is the primary completed object-grasp run:

- untrained PPO: 0% success across 10 evaluation episodes
- after the explicit grasp bootstrap: 100% success, mean return 36.39
- after 10,240 PPO steps: 100% success, mean return 41.85
- independent replay on 20 new randomized episodes: 100% success, mean return 43.20
- mean final cylinder-target distance after training: 0.0181 m

The trained checkpoint is `runs/cylinder_ppo_bootstrap_reference/final_model.zip`. Its video is `artifacts/cylinder_ppo_trained.mp4`.

`runs/pose_ppo_reference/` is a completed CPU smoke run. PPO performed 10,240 simulator steps (the requested 10,000 steps are rounded to full rollout batches), improved mean return from 125.84 to 126.52, and reduced mean final normalized pose error from 0.1554 to 0.1415. It proves the complete train/save/load path; it is intentionally short and does not meet the strict success threshold. Use the default 50,000-step command for a substantive run.

The matching 100-frame video is `artifacts/pose_ppo_reference.mp4`.

Inspect logs with:

```bash
.venv/bin/tensorboard --logdir runs
```

## Matched PPO vs FlashSAC comparison

`scripts/compare_algorithms.py` evaluates any number of PPO and FlashSAC
checkpoints on the same reset seeds and object-jitter grid. FlashSAC remains an
external, read-only checkout: the evaluator loads only `actor.pt` and the actor
layer definitions under `--flashsac-root`; it does not import the FlashSAC
training stack or modify that repository. Use one Python environment for the
whole comparison so both algorithms see the same MuJoCo version and contact
settings.

A quick final-checkpoint comparison, including the fixed motion prior, is:

```bash
PYTHONPATH=src:orca_sim/src /home/jykd/env_isaaclab/bin/python \
  scripts/compare_algorithms.py \
  --task physical_grasp_right_residual \
  --ppo-checkpoint runs/physical_grasp_right_residual_ppo_reference/final_model.zip \
  --flashsac-checkpoint /path/to/orcahand/flashsac/seed0/final \
  --include-prior \
  --eval-seeds 20000 20001 20002 20003 20004 \
  --object-jitters 0 0.002 0.005 0.01 \
  --workers 4 \
  --output-dir runs/comparisons/right_grasp_final
```

`--workers N` parallelizes across policy checkpoints on CPU. Each process loads
one checkpoint at a time and evaluates all of its jitter/seed cells, so policy
objects are not transferred between processes. Results are still written in
manifest, jitter, then seed order, independent of worker completion order. The
default is `--workers 1`, which retains serial evaluation; parallel evaluation
requires `--device cpu`.

For multiple training seeds and convergence checkpoints, use a JSON manifest:

```json
{
  "policies": [
    {
      "label": "ppo_seed0_10240",
      "algorithm": "ppo",
      "checkpoint": "../physical_grasp_right_residual_ppo_reference/final_model.zip",
      "train_seed": 0,
      "environment_steps": 10240
    },
    {
      "label": "flashsac_seed0_10240",
      "algorithm": "flashsac",
      "checkpoint": "/path/to/orcahand/flashsac/seed0/step1280",
      "train_seed": 0,
      "environment_steps": 10240
    },
    {"label": "motion_prior", "algorithm": "prior"}
  ]
}
```

Run it with `--manifest comparison.json`. `environment_steps` must be simulator
transitions in the same units for both algorithms; do not enter FlashSAC
optimizer-update or vector-interaction counts there. A convergence plot is only
created when at least two comparable environment-step values are available.

Each run writes:

- `episodes.csv`: one row per policy, jitter, and reset seed, including return,
  success/drop, height, contacts, closure, reach, action and residual norms,
  termination reason, and the realized initial object position.
- `summary.csv`: checkpoint-level and algorithm/step-level mean, standard
  deviation, and standard error for all metrics.
- `paired.csv`: per-seed deltas against the reference policy, success
  wins/losses/ties, approximate 95% intervals, and a reset-position match check.
- `results.json`: complete machine-readable configuration, versions, load
  metadata, episode rows, summaries, and paired results.
- `robustness.png` and, when step metadata permits, `convergence.png`.

Use several independent training seeds for algorithm claims. Reusing the same
evaluation seeds reduces reset variance, but it does not replace training-seed
replication. The optional `--max-episode-steps` flag is intended only for smoke
tests because it can stop before the scripted lift phase.

## Evaluate, record, and show

The evaluator reads the task and algorithm from the run metadata:

```bash
.venv/bin/python scripts/evaluate.py \
  runs/cylinder_ppo_bootstrap_reference/final_model.zip \
  --episodes 20
```

Record a headless video:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py \
  runs/cylinder_ppo_bootstrap_reference/final_model.zip \
  --episodes 1 --video artifacts/cylinder_ppo_trained.mp4
```

Show the trained hand in the interactive viewer:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/evaluate.py \
  runs/cylinder_ppo_bootstrap_reference/final_model.zip \
  --episodes 5 --human
```

Show the trained arm and ORCA Hand task:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/evaluate.py \
  runs/arm_grasp_ppo_reference/final_model.zip \
  --episodes 5 --human
```

Show the trained physical-grasp policy:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/evaluate.py \
  runs/physical_grasp_residual_ppo_reference/final_model.zip \
  --episodes 1 --human
```

Show the deterministic contact-only baseline without loading PPO:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/demo_physical_grasp.py --human
```

Show the trained right-side policy:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/evaluate.py \
  runs/physical_grasp_right_residual_ppo_reference/final_model.zip \
  --episodes 1 --human
```

Show the trained OpenArm + ORCA policy:

```bash
cd /home/jykd/orcahand_mujoco_project
env -u MUJOCO_GL PYTHONPATH=src:orca_sim/src \
  /home/jykd/env_isaaclab/bin/python scripts/evaluate.py \
  runs/openarm_orca_physical_grasp_ppo/final_model.zip \
  --episodes 1 --human
```

Record the same policy headlessly:

```bash
MUJOCO_GL=egl PYTHONPATH=src:orca_sim/src \
  /home/jykd/env_isaaclab/bin/python scripts/evaluate.py \
  runs/openarm_orca_physical_grasp_ppo/final_model.zip \
  --episodes 1 --video artifacts/openarm_orca_physical_grasp_ppo.mp4
```

Show its deterministic right-side motion prior without PPO:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/demo_right_side_grasp.py --human
```

Human-mode scripts launch the native viewer in an isolated child process. The
parent publishes results first and reaps the child if a GLX driver hangs during
window destruction, so completing an episode or closing the window returns
control to the terminal.

If GLFW/NVIDIA closes unexpectedly on this machine, it is a native human-viewer graphics issue rather than a Python 3.10 or MuJoCo simulation failure. The reliable alternative is EGL video output:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py \
  runs/arm_grasp_ppo_reference/final_model.zip \
  --episodes 1 --video artifacts/arm_grasp_ppo_trained.mp4
```

If automatic OpenGL selection fails, replace `env -u MUJOCO_GL` with `MUJOCO_GL=glfw`.

The successful deterministic controller used for curriculum validation can also be viewed independently:

```bash
env -u MUJOCO_GL .venv/bin/python scripts/demo_cylinder.py --human
```

## Tests

This system has ROS pytest plugins inherited through system site-packages. Disable their auto-loading so they do not conflict with the project pytest version:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
cd orca_sim
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../.venv/bin/python -m pytest -q
```

The upstream `orca_sim` scene-path tests assume their current working directory is the `orca_sim` checkout, which is why the second command changes directory first.

## Project layout

```text
orca_hand_rl/                    # project package under src/
assets/scene_right_cylinder_grasp.xml
assets/scene_arm_table_grasp.xml # table and cylinder task
assets/scene_arm_physical_grasp.xml # weld-free vertical-cylinder task
assets/orca_right_attachment.xml # ORCA-to-arm adapter
scripts/check_env.py             # API and rendering smoke check
scripts/demo_cylinder.py         # validated deterministic grasp controller
scripts/demo_physical_grasp.py   # arm reach, physical grasp, and lift replay
scripts/train.py                 # PPO/SAC training
scripts/evaluate.py              # metrics, video, interactive replay
scripts/compare_algorithms.py    # matched PPO/FlashSAC benchmark and plots
tests/                           # local environment tests
orca_sim/                        # official simulation repository
orcahand_description/            # official MJCF, URDF, and STL repository
third_party/openarm_description/ # OpenArm URDF/xacro and CAD meshes
third_party/openarm_mujoco/      # official native OpenArm v2 MJCF and meshes
third_party/mujoco_menagerie/    # native Panda MJCF and meshes
```

Training runs use CPU because the installed NVIDIA driver is not currently functional. MuJoCo itself is fully usable through the official Python wheel and does not require a separate proprietary installation or license.
