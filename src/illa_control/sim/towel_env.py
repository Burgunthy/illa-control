"""The Newton towel simulator as a step API at the dataset rate. Runs in the simulator venv (in-hand).

Wraps gen_towel_dataset.EpisodeSim / CameraRig (the validated scripted-fold scene, imported, never modified) the way
RoboEvalSolution's rollout.py wraps the official evaluator:

* `reset(sample)` puts the arms at READY and the towel at the sampled pose, lets it settle, measures the fold plan
  (fold line, span before) and starts the metric recorder;
* `observe()` is one frame of the dataset: the 12 joint angles and the three camera renders of the same state;
* `step(targets)` holds 12 joint position targets for SIM_FPS / FPS = 2 simulator frames and records the frame
  (stage flags, running metrics, slips) from the privileged state;
* `run_scripted()` runs the validated scripted fold through gen_towel_dataset.run_episode, with a hook at every
  recorded frame: the scripted "full-reward" episodes of the RL mix and the reference of the score.

Terminations: "success" (the dataset's success rule holds), "fail" (the towel leaves the table / the physics blow
up), "budget" (BUDGET_STEPS without a fold).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import paths
from illa_control.sim import metrics as M

SUBSTEPS = C.SIM_FPS // C.FPS  # simulator frames per policy step


def load_generator():
    """gen_towel_dataset (and newton_dual_so101_towel through it), from antigravity-robotics; warp initialised."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    root = str(paths.antigravity_dir())
    if root not in sys.path:
        sys.path.insert(0, root)
    import gen_towel_dataset as gen

    gen.wp.init()
    return gen


class _HookRecorder:
    """Stands in for gen_towel_dataset.EpisodeRecorder in run_episode: hands every recorded frame to a callback."""

    def __init__(self, on_frame: Callable[[dict, np.ndarray, int, dict | None], None]):
        self.on_frame, self.n = on_frame, 0

    def add(self, obs, action, phase, images):
        self.on_frame(obs, action, phase, images)
        self.n += 1

    def finish(self, meta):  # run_episode writes arrays.npz / meta.json only here: we keep the frames ourselves
        self.meta = meta


class TowelSimEnv:
    """One simulator instance (GPU memory: build once, reset per episode)."""

    def __init__(self, *, render: bool = True, wrist_preset: str = "rig", gen=None):
        self.gen = gen or load_generator()
        self.sim = self.gen.EpisodeSim(self.gen.TOWEL_STD, render=render)
        self.rig = None
        if render:
            if self.sim.viewer is None:
                raise RuntimeError("render=True but the simulator built no viewer")
            fb = (self.sim.viewer.renderer._screen_width, self.sim.viewer.renderer._screen_height)
            if fb != (self.gen.IMG_WIDTH, self.gen.IMG_HEIGHT):
                raise RuntimeError(f"framebuffer is {fb}, expected {(self.gen.IMG_WIDTH, self.gen.IMG_HEIGHT)}")
            self.rig = self.gen.CameraRig(self.sim, wrist_preset=wrist_preset)
        self.t = 0
        self.recorder: M.TowelMetricRecorder | None = None
        self.plan = None
        self.sample = None

    # ── state helpers ────────────────────────────────────────────────────────────────────────────────────────────
    def _offsets(self) -> tuple[int, int]:
        return int(self.sim.arm_info["L"]["q_offset"]), int(self.sim.arm_info["R"]["q_offset"])

    def state(self) -> np.ndarray:
        """The dataset's observation.state: 12 joint angles, left arm then right arm."""
        ql, qr = self._offsets()
        q = self.sim.state_0.joint_q.numpy()
        return np.concatenate([q[ql:ql + 6], q[qr:qr + 6]]).astype(np.float32)

    def full_targets(self, targets: np.ndarray) -> np.ndarray:
        """A 12-dim policy target -> the simulator's joint target vector (the other joints hold where they are)."""
        ql, qr = self._offsets()
        q = self.sim.state_0.joint_q.numpy().copy()
        q[ql:ql + 6] = np.asarray(targets, np.float32)[:6]
        q[qr:qr + 6] = np.asarray(targets, np.float32)[6:12]
        return q

    def privileged(self) -> dict[str, np.ndarray]:
        """What only the simulator knows: joint angles / velocities, hand poses, cloth particles (cm)."""
        obs = self.sim.observation()
        obs["particles_cm"] = self.sim.state_0.particle_q.numpy()
        obs["state"] = self.state()
        return obs

    def observe(self) -> dict[str, Any]:
        """One policy observation: the joint state and the three cameras of the current state."""
        out: dict[str, Any] = {"state": self.state()}
        out["images"] = self.rig.render(self.sim) if self.rig is not None else {}
        return out

    # ── episode ──────────────────────────────────────────────────────────────────────────────────────────────────
    def start_recorder(self, rule: M.SuccessRule = M.SuccessRule()) -> M.TowelMetricRecorder:
        """Fold plan from the towel as it lies now (flat, settled) and a fresh metric recorder."""
        plan = self.gen.relativize_plan(self.sim.towel_pose_from_particles())
        before = self.sim.towel_metrics(plan)
        self.plan = plan
        self.recorder = M.TowelMetricRecorder(
            center_cm=plan.center_cm, u=plan.u, v=plan.v, span_before_m=before["span_u_m"],
            table_z_cm=self.gen.base.TABLE_TOP_Z_CM, rule=rule)
        return self.recorder

    def reset(self, sample, rule: M.SuccessRule = M.SuccessRule()) -> dict[str, Any]:
        """Arms at READY, towel at `sample`'s pose, settled (gen_towel_dataset.run_episode's start)."""
        sim = self.sim
        sim.reset_episode(sample)
        for _ in range(int(round(self.gen.SETTLE_S * sim.fps))):
            sim.step_with_q_target(sim.ready_q)
        self.sample, self.t = sample, 0
        self.start_recorder(rule)
        return self.observe()

    def record(self, targets: np.ndarray) -> dict[str, Any]:
        """One frame of the current state, after `targets` was commanded (the metric recorder's step `self.t`)."""
        priv = self.privileged()
        return self.recorder.on_step(
            t=self.t, q=priv["state"], ee_pos=priv["ee_pos"], ee_quat=priv["ee_quat"],
            gripper_cmd=np.asarray(targets)[list(C.GRIPPER_DIMS)], particles_cm=priv["particles_cm"])

    def termination(self, record: dict[str, Any] | None = None) -> str | None:
        """Why the episode is over at this frame, or None to go on."""
        rec = self.recorder
        stats = (record or {"stats": rec.stats})["stats"]
        if "z_min_m" in stats and (not stats.get("finite", True) or stats["z_min_m"] < rec.rule.z_min_m):
            return "fail"  # (no stats yet: an unrecorded prefix replay; only the budget can end it)
        if rec.success:
            return "success"
        if rec.steps >= C.BUDGET_STEPS:
            return "budget"
        return None

    def step(self, targets: np.ndarray, *, record: bool = True) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
        """Hold `targets` for SUBSTEPS simulator frames. -> (observation, termination or None, frame record)."""
        full = self.full_targets(targets)
        for _ in range(SUBSTEPS):
            self.sim.step_with_q_target(full)
        frame = self.record(targets) if record else None
        self.t += 1
        return self.observe(), self.termination(frame), frame

    def close(self) -> None:
        if self.sim.viewer is not None:
            self.sim.viewer.close()

    # ── the scripted fold ────────────────────────────────────────────────────────────────────────────────────────
    def run_scripted(self, sample, *, heading: str = "none", rule: M.SuccessRule = M.SuccessRule(),
                     on_frame: Callable[[dict, np.ndarray, int, dict | None, dict | None], None] | None = None
                     ) -> dict[str, Any]:
        """The validated scripted fold of gen_towel_dataset.run_episode, every recorded frame passed to `on_frame`
        (obs, joint targets, phase, images, metric record). Returns run_episode's record (stats incl. success)."""
        gen = self.gen
        if heading == "full":
            self.sim.prepare_heading()
        pending: list | None = None  # the last frame seen, waiting for the state after its action

        def flush(prev, frame) -> None:
            if on_frame is not None and prev is not None:
                on_frame(prev[0], prev[1], prev[2], prev[3], frame)

        def hook(obs, action, phase, images):
            nonlocal pending
            targets = self._targets_of(action)  # the frame's 12 joint targets (run_episode records before stepping)
            if self.recorder is None:  # frame 0 is the settled state with the towel flat: measure the fold plan now
                self.t = 0
                self.start_recorder(rule)
            if pending is not None:  # the simulator is now in the state after the previous frame's action
                flush(pending, self.record(pending[1]))
                self.t += 1
            pending = [obs, targets, phase, images]

        gen_rule = gen.SuccessRule(rule.ratio_min, rule.ratio_max, rule.z_min_m, rule.z_max_m, rule.folded_fraction_min)
        recorder = _HookRecorder(hook)
        record = gen.run_episode(self.sim, self.rig, sample, recorder, gen_rule, heading=heading, verbose=False)
        if pending is not None:  # the last frame's action has been stepped: the simulator is in its after-state
            flush(pending, self.record(pending[1]))
            self.t += 1
        record["n_frames"] = recorder.n
        record["metric_record"] = self.recorder.metrics if self.recorder.steps else None
        return record

    def _targets_of(self, action: np.ndarray) -> np.ndarray:
        ql, qr = self._offsets()
        return np.concatenate([action[ql:ql + 6], action[qr:qr + 6]]).astype(np.float32)
