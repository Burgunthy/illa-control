"""Task constants of the SO-101 dual-arm towel half-fold (one source of truth for data, model, scoring, rollouts)."""

from __future__ import annotations

# ── task ────────────────────────────────────────────────────────────────────────────────────────────────────
FAMILY = "FoldTowel"  # the task family of every episode in the stores
TASK = "Fold the towel in half"  # LeRobot task string
TASK_FAMILIES = (FAMILY,)
TASK_TO_ID = {FAMILY: 0}  # -> row 0 of the model's task embedding (RoboEval's table has 8 rows; 1-7 stay unused)

# Towel-pose scenarios of the scripted dataset (gen_towel_dataset.SCENARIOS): RoboEval's "variations".
VARIATIONS = ("jitter_small", "jitter_range", "yaw_centered", "combined")

# ── action / state space ───────────────────────────────────────────────────────────────────────────────────
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MOTOR_NAMES = tuple(f"{side}_{joint}" for side in ("left", "right") for joint in JOINT_NAMES)
STATE_DIM = 12  # joint angles [rad]: left arm (6), right arm (6)
ACTION_DIM = 12  # absolute joint position targets [rad], same order
GRIPPER_DIMS = (5, 11)
ARM_DIMS = tuple(d for d in range(ACTION_DIM) if d not in GRIPPER_DIMS)
ACTION_HORIZON = 30  # 1.0 s at 30 fps (lehome_solution pi_modified_bc_rl)
# State dims the model treats as "velocities" (PiModified state_velocity_dims: a second continuous state token, and
# the group the training-time velocity dropout hides). The joint state has none, and "none" ((12, 12)) makes the
# model build an empty Linear that orbax cannot write to a checkpoint: so one dim (the right gripper) sits in the
# group. Every dim keeps its 256-bin token; the dropout (p = 0.3) is off at inference. Decided 2026-12-25.
STATE_VELOCITY_DIMS = (11, 12)

FPS = 30  # dataset and policy control rate
SIM_FPS = 60  # the Newton sim steps at 60 Hz: one policy action is held for SIM_FPS // FPS sim steps
BUDGET_SECONDS = 10.0  # one rollout episode at most (the scripted fold takes 7.1 s)
BUDGET_STEPS = int(BUDGET_SECONDS * FPS)

# ── cameras ────────────────────────────────────────────────────────────────────────────────────────────────
# Store / LeRobot names (observation.images.<cam>) and the model-side keys. RoboEval's naming is kept: a key without
# "left" / "right" is a static camera (training-time crop / rotate only there, models/observation.py).
CAMERAS = ("left_top", "left_wrist", "right_wrist")
IMAGE_KEYS = ("top_rgb", "left_rgb", "right_rgb")
CAMERA_MAP = tuple(zip(IMAGE_KEYS, CAMERAS, strict=True))  # model key -> store camera
IMAGE_SIZE = (480, 640)  # (H, W) of the dataset renders
MODEL_IMAGE_RESOLUTION = (256, 256)  # SigLIP So400m/16 input of the pi05_roboeval recipe

# ── score ───────────────────────────────────────────────────────────────────────────────────────────────────
# Task stages, in order: task progression tp = (stages reached) / 5. Five is also the width of the model's stage
# head (RoboEval score_reward.MAX_STAGES), so the towel keeps the pi05_roboeval head shapes.
STAGES = ("grasp", "lift", "flip", "release", "rest")
