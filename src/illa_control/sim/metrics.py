"""Per-step stage flags and running metrics of a towel episode, from the simulator's privileged state.

The RL signal needs, for every recorded frame, what RoboEval's evaluator records for its tasks (data/score_reward):
the 13 running metrics in METRIC13 order, the stage flags, and the per-step collision / slip counts. The Newton
simulator gives it through the cloth particles and the robot state:

  stages (sticky flags, task progression tp = reached / 5)
    grasp    both hands carry the cloth (a particle within `hold_radius_cm` of each hand, higher than the table
             by `hold_height_cm`) -- gen_towel_dataset's `holds_at_arc` test, on the measured hand positions
    lift     both hands carry it and the cloth's highest point is `lift_height_cm` above the table
    flip     three quarters of the cloth are past the fold line (`flip_fraction`; an unfolded towel centred on the
             line already has one half there)
    release  both grippers are open with >= 90 % of the cloth on the far half and the cloth back on the table
    rest     the dataset's success rule holds and both grippers are open (the fold lies there on its own)
  sc       slips: a closed gripper that had the cloth at its fingers loses it, or closes on nothing
  cpl/opl  path length of the hands (position / rotation), jpl of the arm joints; ct the time so far
  mjj/mcj  mean joint / Cartesian jerk, bavd / bgvd the bimanual speed / gripper-height differences
  scc/ecc  self / environment collisions: not instrumented in this simulator (always 0; `collisions=` hook)

The exact formulas are ours (RoboEval's official definitions are not re-implemented); the reference values of the
scripted fold (illa_control.towel_score) normalise them the same way. Numpy only.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import refs

sr = refs.roboeval_module("data.score_reward")
StallDetector = refs.roboeval_module("tuning.stall").StallDetector

METRIC13: tuple[str, ...] = sr.METRIC13
MI: dict[str, int] = dict(sr.MI)
NUM_STAGES = len(C.STAGES)
GRASP, LIFT, FLIP, RELEASE, REST = range(NUM_STAGES)
MISS_STEPS = 8  # a gripper closed this many steps, lifted, and never carried cloth: it closed on nothing
HOLD_STEPS = 3  # cloth must be carried this many steps before losing it is a slip
LOST_STEPS = 3  # ... and be gone this many steps (a flap passing the hand is neither)
START_GRACE = 15  # slips in the first steps (the grippers settle after the reset) are not counted
_ARM = np.asarray(C.ARM_DIMS)


@dataclasses.dataclass(frozen=True)
class SuccessRule:
    """gen_towel_dataset.SuccessRule: the episode ends in a fold when ..."""

    ratio_min: float = 0.35  # task spec: fold_ratio < 0.35 is a failure
    ratio_max: float = 0.60  # unfolded towel scores ~1.0, a half fold ~0.43-0.53
    z_min_m: float = -0.01  # towel fell off the table
    z_max_m: float = 0.06  # towel still hangs from a gripper at the end
    folded_fraction_min: float = 0.90  # share of the cloth that ends up on the far half


@dataclasses.dataclass(frozen=True)
class StageThresholds:
    hold_radius_cm: float = 4.5  # gen_towel_dataset: particles within 4.5 cm of the arc target
    hold_height_cm: float = 6.0  # the hand carries cloth when such a particle is higher than the table by this much
    slip_drop_height_cm: float = 6.0  # losing carried cloth while the hand is still this high is a slip, not a set-down
    lift_height_cm: float = 10.0  # the scripted "Lift & Arc" goes to 14.5 cm
    flip_fraction: float = 0.75  # an unfolded towel centred on the fold line already has 0.5 of its cloth past it
    gripper_open: float = 0.3  # gripper joint / target above this is open (pinch is -0.17, open >= 0.65)


def towel_stats(particles_cm: np.ndarray, center_cm, u, v, table_z_cm: float) -> dict[str, Any]:
    """Towel extent along / across the fold direction, folded share, height (m above the table), finiteness
    (gen_towel_dataset: EpisodeSim.towel_metrics)."""
    p = np.asarray(particles_cm, np.float64)
    if not np.isfinite(p).all():
        return {"span_u_m": np.nan, "span_v_m": np.nan, "folded_fraction": 0.0, "z_min_m": np.nan, "z_max_m": np.nan,
                "finite": False}
    d = p[:, :2] - np.asarray(center_cm, np.float64)
    a = d @ np.asarray(u, np.float64)
    b = d @ np.asarray(v, np.float64)
    z = p[:, 2] * 0.01 - table_z_cm * 0.01
    return {
        "span_u_m": float(a.max() - a.min()) * 0.01,
        "span_v_m": float(b.max() - b.min()) * 0.01,
        "folded_fraction": float(np.mean(a >= -0.5)),  # particles on the far half of the fold line
        "z_min_m": float(z.min()),
        "z_max_m": float(z.max()),
        "finite": True,
    }


def evaluate_success(stats: dict, rule: SuccessRule = SuccessRule()) -> tuple[bool, str | None]:
    """gen_towel_dataset.evaluate_success (`stats` carries the episode's `fold_ratio`)."""
    if not stats["finite"]:
        return False, "physics_nonfinite"
    if stats["z_min_m"] < rule.z_min_m:
        return False, "towel_off_table"
    if stats["z_max_m"] > rule.z_max_m:
        return False, "towel_not_released"
    ratio = stats["fold_ratio"]
    if not np.isfinite(ratio):
        return False, "physics_nonfinite"
    if stats["folded_fraction"] < rule.folded_fraction_min:
        return False, "fold_incomplete"
    if ratio < rule.ratio_min:
        return False, "fold_ratio_below_min"
    if ratio > rule.ratio_max:
        return False, "fold_ratio_above_max"
    return True, None


def _quat_mul(a, b) -> tuple[float, float, float, float]:
    ax, ay, az, aw = (float(x) for x in a)
    bx, by, bz, bw = (float(x) for x in b)
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _rot_angle(q0, q1) -> float:
    """Angle of the rotation R1 R0^-1 between two (x, y, z, w) quaternions, in radians."""
    rel = _quat_mul(q1, (-q0[0], -q0[1], -q0[2], q0[3]))
    return float(2.0 * np.arctan2(np.linalg.norm(rel[:3]), abs(rel[3])))


def resample_targets(chunk: np.ndarray, k: int, n: int) -> np.ndarray:
    """Play the first k joint targets of a chunk over n policy steps (speed k / n, `exec_speed`): linearly
    interpolated at j * k / n, ending exactly at target k - 1 so the chunk tail stays a valid continuation
    (RoboEval: action_repr.resample_deltas on end-effector deltas)."""
    k = max(1, min(int(k), len(chunk)))
    n = max(1, int(n))
    if n == k:
        return np.asarray(chunk[:k], np.float32).copy()
    src = np.asarray(chunk[:k], np.float64)
    xp = np.arange(k, dtype=np.float64)
    t_dst = np.minimum(np.arange(1, n + 1, dtype=np.float64) * k / n, k - 1)
    t_dst[-1] = float(k - 1)  # exact end target (no rounding drift)
    return np.stack([np.interp(t_dst, xp, src[:, d]) for d in range(src.shape[1])], 1).astype(np.float32)


class TowelMetricRecorder:
    """Stage flags and running metrics of one episode: one `on_step` per policy step, with the state after it."""

    def __init__(self, *, center_cm, u, v, span_before_m: float, table_z_cm: float,
                 rule: SuccessRule = SuccessRule(), th: StageThresholds = StageThresholds(), control_hz: int = C.FPS):
        self.center_cm = np.asarray(center_cm, np.float64)
        self.u, self.v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        self.span_before_m, self.table_z_cm = float(span_before_m), float(table_z_cm)
        self.rule, self.th, self.hz = rule, th, float(control_hz)
        self.flags = np.zeros(NUM_STAGES, bool)
        self.stage_flags: list[np.ndarray] = []
        self.m_run: list[np.ndarray] = []
        self.ev_acc: list[np.ndarray] = []
        self.rb_counts: list[np.ndarray] = []
        self.acc = np.zeros(8, np.float64)  # RoboEval ev_acc layout: sums and counts of the averaged metrics
        self.counts = np.zeros(3, np.float64)  # scc, ecc, sc
        self.closed = np.zeros(2, bool)  # the gripper command is closed
        self.since_close = np.zeros(2, int)
        self.carry_run = np.zeros(2, int)  # consecutive frames carrying cloth
        self.empty_run = np.zeros(2, int)  # consecutive closed frames carrying nothing
        self.carried = np.zeros(2, bool)  # carried cloth (debounced) since the gripper closed
        self.slip_fired = np.zeros(2, bool)
        self.prev: dict | None = None
        self.prev_vel: dict | None = None
        self.success_t: int | None = None
        self.reason: str | None = None
        self.stats: dict[str, Any] = {}

    def on_step(self, *, t: int, q, ee_pos, ee_quat, gripper_cmd, particles_cm,
                collisions: tuple[int, int] = (0, 0)) -> dict[str, Any]:
        """Record the state after action `t` (t = 0 for the first action).
        q [12] joint angles, ee_pos [2, 3] hand positions [m], ee_quat [2, 4] (x, y, z, w), gripper_cmd [2] gripper
        joint targets, particles_cm [N, 3] cloth particles, collisions (self, environment) on this step."""
        particles_cm = np.asarray(particles_cm, np.float64)
        q = np.asarray(q, np.float64)
        ee_pos = np.asarray(ee_pos, np.float64).reshape(2, 3)
        ee_quat = np.asarray(ee_quat, np.float64).reshape(2, 4)
        gripper_cmd = np.asarray(gripper_cmd, np.float64).ravel()[:2]

        # increments (first differences at the control rate)
        if self.prev is None:
            dq, dp, dang = np.zeros_like(q), np.zeros((2, 3)), np.zeros(2)
        else:
            dq = q - self.prev["q"]
            dp = ee_pos - self.prev["ee_pos"]
            dang = np.array([_rot_angle(self.prev["ee_quat"][h], ee_quat[h]) for h in (0, 1)])
        vel_q, vel_p = dq * self.hz, dp * self.hz
        jerk_q = (vel_q - self.prev_vel["q"]) * self.hz if self.prev_vel is not None else np.zeros_like(q)
        jerk_p = (vel_p - self.prev_vel["p"]) * self.hz if self.prev_vel is not None else np.zeros((2, 3))
        self.acc += [
            float(np.linalg.norm(jerk_q[_ARM])),                                    # 0 sum |joint jerk|
            float(np.linalg.norm(jerk_p, axis=1).sum()),                            # 1 sum |hand jerk|
            1.0,                                                                     # 2 n
            float(abs(np.linalg.norm(vel_p[0]) - np.linalg.norm(vel_p[1]))),        # 3 bimanual speed difference
            1.0,                                                                     # 4 n
            float(abs(ee_pos[0, 2] - ee_pos[1, 2])),                                 # 5 gripper height difference
            1.0,                                                                     # 6 n
            0.0,
        ]

        # carried cloth and slips. A hand carries cloth when a particle within `hold_radius_cm` of it is higher
        # than the table by `hold_height_cm` (gen_towel_dataset's holds_at_arc test on the measured hand position);
        # the scripted pinch is marginal, so the cloth hangs a few cm below the fingers and flaps -- contact at the
        # fingertips is not a stable signal, lifted cloth near the hand is. Both edges are debounced.
        hand_cm = ee_pos * 100.0
        lifted = self.table_z_cm + self.th.hold_height_cm
        carrying = np.array([
            bool(((np.hypot(particles_cm[:, 0] - hand_cm[h, 0], particles_cm[:, 1] - hand_cm[h, 1]) < self.th.hold_radius_cm)
                  & (particles_cm[:, 2] > lifted)).any()) for h in (0, 1)])
        closed = gripper_cmd < self.th.gripper_open
        slip = 0
        for h in (0, 1):
            if not closed[h]:
                self.since_close[h] = self.carry_run[h] = self.empty_run[h] = 0
                self.carried[h] = False
                self.slip_fired[h] = False  # the next close can fail again
                continue
            self.since_close[h] += 1
            hand_high = hand_cm[h, 2] - self.table_z_cm
            if carrying[h]:
                self.carry_run[h] += 1
                self.empty_run[h] = 0
                if self.carry_run[h] >= HOLD_STEPS:
                    self.carried[h] = True
            else:
                self.carry_run[h], self.empty_run[h] = 0, self.empty_run[h] + 1
            # lost: it carried the cloth and no longer does while still high above the table (setting the cloth
            # down is not a slip); missed: it closed, rose with the lift, and never carried anything
            lost = (self.carried[h] and self.empty_run[h] >= LOST_STEPS
                    and hand_high > self.th.slip_drop_height_cm)
            missed = (not self.carried[h] and self.since_close[h] >= MISS_STEPS
                      and hand_high > self.th.lift_height_cm)
            if t >= START_GRACE and not self.slip_fired[h] and (lost or missed):
                self.slip_fired[h] = True
                slip += 1
        self.closed = closed
        self.counts += (int(collisions[0]), int(collisions[1]), slip)

        # stages
        stats = towel_stats(particles_cm, self.center_cm, self.u, self.v, self.table_z_cm)
        if self.flags[GRASP] or carrying.all():
            self.flags[GRASP] = True
        if self.flags[LIFT] or (carrying.all() and stats["z_max_m"] > self.th.lift_height_cm * 0.01):
            self.flags[LIFT] = True
        if self.flags[FLIP] or stats["folded_fraction"] >= self.th.flip_fraction:
            self.flags[FLIP] = True
        open_all = bool((gripper_cmd >= self.th.gripper_open).all())
        if self.flags[RELEASE] or (open_all and stats["folded_fraction"] >= self.rule.folded_fraction_min
                                   and stats["z_max_m"] <= self.th.hold_height_cm * 0.01):
            self.flags[RELEASE] = True
        full = {**stats, "fold_ratio": stats["span_u_m"] / max(self.span_before_m, 1e-9)}
        ok, reason = evaluate_success(full, self.rule)
        if ok and not open_all:  # the fold counts once it lies there on its own: no gripper still closed on it
            ok, reason = False, "towel_still_held"
        if ok:
            self.flags[REST] = True
            if self.success_t is None:
                self.success_t = int(t)
        self.reason = None if ok else reason
        self.stats = full

        # running arrays (RoboEval: rollout.py frame arrays, metric_recorder.m_run_row / stage_row)
        prev = self.m_run[-1] if self.m_run else np.zeros(13, np.float64)
        m = prev.copy()
        m[MI["success"]] = 1.0 if (ok and self.success_t == t) else 0.0  # indicator on the success step
        m[MI["tp"]] = self.flags.mean()
        m[MI["cpl"]] += float(np.linalg.norm(dp, axis=1).sum())
        m[MI["jpl"]] += float(np.linalg.norm(dq[_ARM]))
        m[MI["opl"]] += float(dang.sum())
        m[MI["ct"]] = (t + 1) / self.hz
        m[MI["scc"]], m[MI["ecc"]], m[MI["sc"]] = self.counts
        m[MI["mjj"]], m[MI["mcj"]] = self.acc[0] / max(self.acc[2], 1.0), self.acc[1] / max(self.acc[2], 1.0)
        m[MI["bavd"]], m[MI["bgvd"]] = self.acc[3] / max(self.acc[4], 1.0), self.acc[5] / max(self.acc[6], 1.0)
        self.m_run.append(m)
        self.ev_acc.append(self.acc.copy())
        self.rb_counts.append(np.array([collisions[0], collisions[1], slip], np.float32))
        self.stage_flags.append(self.flags.astype(np.float32))
        self.prev, self.prev_vel = {"q": q, "ee_pos": ee_pos, "ee_quat": ee_quat}, {"q": vel_q, "p": vel_p}
        return {"stage_flags": self.flags.copy(), "slip": slip, "success": ok, "reason": self.reason, "stats": full}

    # ── results ────────────────────────────────────────────────────────────────────────────────────────────────
    @property
    def success(self) -> bool:
        return self.success_t is not None

    @property
    def steps(self) -> int:
        return len(self.m_run)

    @property
    def metrics(self) -> dict[str, float]:
        """The 13 episode metrics so far (RoboEval layout): success 0 / 1, tp = task progression, ..."""
        if not self.m_run:
            raise RuntimeError("no step recorded")
        m = self.m_run[-1].copy()
        m[MI["success"]] = 1.0 if self.success else 0.0
        return {k: float(m[i]) for i, k in enumerate(METRIC13)}

    def arrays(self) -> dict[str, np.ndarray]:
        """Per-frame arrays of the episode in the store layout score functions read."""
        return {"m_run": np.stack(self.m_run), "ev_acc": np.stack(self.ev_acc),
                "stage_flags": np.stack(self.stage_flags), "rb_counts": np.stack(self.rb_counts),
                "sc": np.cumsum([r[2] for r in self.rb_counts]).astype(np.int32)}


class TowelStallDetector(StallDetector):
    """RoboEval's StallDetector for a joint-target policy: "old" from the served P(success) (inherited `on_call`),
    "motion" when the commanded arm targets net no displacement over MOTION_STEPS steps with no gripper change,
    "empty" when the metric recorder sees a slip."""

    MOTION_EPS_RAD, MOTION_STEPS = 0.02, 60  # 2 s at 30 Hz

    def __init__(self):
        super().__init__(C.FAMILY)
        self.targets: list[tuple[np.ndarray, bool]] = []
        self.grip_prev: np.ndarray | None = None
        self.motion_fired = False

    def on_step(self, targets: np.ndarray, t: int, slip: bool = False) -> list[str]:
        """Events after a policy step: the executed joint targets and whether the recorder saw a slip on it."""
        out: list[str] = []
        if slip:
            self._event("empty", t, out)
        closed = np.asarray(targets)[list(C.GRIPPER_DIMS)] < StageThresholds().gripper_open
        changed = self.grip_prev is not None and bool((closed != self.grip_prev).any())
        self.grip_prev = closed
        self.targets.append((np.asarray(targets, np.float64)[_ARM], changed))
        win = self.targets[-self.MOTION_STEPS:]
        if len(win) == self.MOTION_STEPS:
            net = float(np.linalg.norm(win[-1][0] - win[0][0]))
            if net < self.MOTION_EPS_RAD and not any(w[1] for w in win):
                if not self.motion_fired:
                    self.motion_fired = True
                    self._event("motion", t, out)
            elif net >= 2 * self.MOTION_EPS_RAD:
                self.motion_fired = False  # moving again: a later stall counts again
        return out
