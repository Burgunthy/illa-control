"""Towel rollouts against the policy server: evaluation, data collection, scripted generations, recovery branches.

Runs in the Newton simulator venv (illa_control/sim: numpy, msgpack, websockets, cv2). RoboEvalSolution's
scripts/rollout.py, one episode at a time per simulator (a 16 GB card runs the simulator next to the policy server;
its multi-slot worker loop and batched server are what to port for a bigger card):

* `policy_episode`: every `replan` executed actions the policy is asked for a 30-step chunk of joint targets; the
  request carries the unexecuted tail of the previous chunk as inpainting anchors (`keep`) and this episode's
  server-side inference settings. The chunk's head is played over round(replan / exec_speed) steps
  (metrics.resample_targets). Stall events (the served P(success) drops, a gripper closes on nothing or loses the
  cloth, the commanded targets stop moving) can boost the next calls: 1.5x noise temperature, best of all candidates.
* `scripted_episode`: the validated scripted fold, asking the server only for its head outputs (training the value
  heads needs the policy's own predictions on these frames too).
* `replay`: a recovery branch replays a failed episode's recorded targets from its seed (unrecorded), then the
  policy takes over. Newton on the GPU is not bit-exact between runs, so the replayed state is close, not identical
  (RoboEval replays bit-exactly in MuJoCo).

With `record`, every frame goes into an rbe store (RoboEvalSolution data/store.py) under <out>/stores/w00, in the
layout the training dataset and scripts/compute_advantages.py read.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import refs
from illa_control import towel_score as ts
from illa_control.sim import metrics as M
from illa_control.sim import protocol as P
from illa_control.sim.towel_env import TowelSimEnv

_stall = refs.roboeval_module("tuning.stall")
STALL_BOOST_CALLS = _stall.STALL_BOOST_CALLS  # 3
BOOST_TEMP, BOOST_TEMP_CAP = 1.5, 1.2

# Per-call head outputs, held constant over the frames executed from that call (RoboEval: rollout.PRED_ARRAYS).
PRED_ARRAYS = ("pred_success", "pred_stage", "pred_togo", "pred_completion")
_PRED_SRC = {"pred_success": ("success_pred", 1), "pred_stage": ("stage_pred", 5),
             "pred_togo": ("togo_pred", 11), "pred_completion": ("completion_pred", 1)}
FRAME_ARRAYS = ("state", "state_gripper", "state_ee", "joint_qd", "actions")
HEADING_MODES = ("none", "full", "yaw")  # gen_towel_dataset.DEFAULT_HEADING_ORDER


def pred_from_values(values: dict | None) -> dict:
    """Server `values` -> fixed-width float32 per-call predictions (NaN where the model has no such head)."""
    out = {}
    for name, (key, width) in _PRED_SRC.items():
        x = np.full(width, np.nan, np.float32)
        if values and key in values:
            a = np.ravel(np.asarray(values[key], np.float32))[:width]
            x[: len(a)] = a
        out[name] = x[0] if width == 1 else x
    return out


def _stack(frames: dict, arrays: dict) -> dict:
    """Per-frame lists -> the store's arrays (all of one episode have the same length)."""
    out = {k: np.stack(v) for k, v in frames.items()}
    out.update({k: np.stack(v) for k, v in arrays.items()})
    out["sc"] = out["sc"].astype(np.int32)
    n = len(out["actions"])
    bad = sorted(k for k, v in out.items() if len(v) != n)
    if bad:
        raise RuntimeError(f"recorded arrays of different length: {bad} (actions has {n})")
    return out


class PolicyClient:
    """One websocket connection to the policy server; requests answered in order."""

    def __init__(self, url: str, timeout: float = 600.0):
        from websockets.sync.client import connect

        deadline = time.time() + timeout
        while True:
            try:
                self._ws = connect(url, compression=None, max_size=None, open_timeout=30)
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(2.0)
        self._ws.send(P.pack({"type": "ping"}))
        self.metadata: dict = P.unpack(self._ws.recv())
        if not self.metadata.get("ok"):
            raise RuntimeError(f"policy server did not answer the ping: {self.metadata}")
        self.metadata = self.metadata["metadata"]

    def infer(self, request: dict) -> dict:
        self._ws.send(P.pack(request))
        resp = P.unpack(self._ws.recv())
        if "error" in resp:
            raise RuntimeError(f"policy server error: {resp['error']}")
        return resp

    def close(self) -> None:
        self._ws.close()


@dataclasses.dataclass
class RolloutArgs:
    record: bool = True  # frames -> a store
    jpeg_quality: int = 95
    store_success_only: bool = False  # keep successful episodes only (scripted generations, recovery)
    scripted: str = "none"  # scripted mode of a scripted generation when a job names none
    prescreen: bool = True  # scripted: try the heading modes physics-only, render the one that folds
    policy: str = ""  # identity of the served checkpoint (stored with every episode)
    reference: dict | None = None  # score reference (illa_control.towel_score); default placeholders
    aux_every: int = 5  # scripted with a server: ask for its head outputs every n frames


class RolloutWorker:
    """One simulator, one connection: `run(job)` -> (episode summary, (arrays, images) when recorded and kept)."""

    def __init__(self, env: TowelSimEnv, client: PolicyClient | None, args: RolloutArgs | None = None):
        self.env, self.client, self.args = env, client, args or RolloutArgs()
        self.gen = env.gen
        self.reference = self.args.reference or ts.default_reference()

    # ── jobs ──────────────────────────────────────────────────────────────────────────────────────────────────────
    def sample(self, job: dict):
        name = job.get("variation") or "combined"
        return self.gen.sample_episode(self.gen.SCENARIOS[name], int(job["seed"]))

    def run(self, job: dict) -> tuple[dict, tuple[dict, dict] | None]:
        if job.get("scripted") or self.args.scripted != "none":
            return self.scripted_episode(job)
        return self.policy_episode(job)

    # ── the policy ────────────────────────────────────────────────────────────────────────────────────────────────
    def _overrides(self, job: dict, boosting: bool) -> dict:
        ov = dict(job.get("overrides") or {})
        if not boosting:
            return ov
        ov["noise_temperature"] = min(BOOST_TEMP_CAP, BOOST_TEMP * float(ov.get("noise_temperature") or 1.0))
        ov["num_candidates"] = 64  # the server takes the best of all its candidates
        return ov

    def policy_episode(self, job: dict) -> tuple[dict, tuple[dict, dict] | None]:
        env, args, rec_store = self.env, self.args, refs.roboeval_module("data.store")
        record = args.record
        self.env.reset(self.sample(job))
        prefix = np.asarray(job["prefix"], np.float32) if job.get("prefix") is not None else np.zeros((0, C.ACTION_DIM))
        for i, act in enumerate(prefix):  # a recovery branch: the failed episode's targets, unrecorded
            _, term, _ = env.step(act, record=False)
            if term is not None:
                raise RuntimeError(f"branch replay ended the episode at step {i + 1}/{len(prefix)}")
        t0 = env.t
        if len(prefix):
            env.start_recorder()  # recorded arrays cover the policy steps only

        cp = job.get("client") or {}  # rollout-side inference settings of this episode
        replan = int(cp.get("replan", 8))
        keep = int(cp.get("keep", 0))
        n_exec = max(1, int(round(replan / float(cp.get("exec_speed", 1.0)))))
        stall_mode = int(cp.get("stall_boost") or 0)
        det = M.TowelStallDetector()
        boost_left, n_boost = 0, 0
        frames: dict[str, list] = {k: [] for k in (*FRAME_ARRAYS, *PRED_ARRAYS)}
        arrays: dict[str, list] = {k: [] for k in ("m_run", "ev_acc", "stage_flags", "rb_counts", "sc")}
        images: dict[str, list] = {c: [] for c in C.CAMERAS}
        obs = env.observe()
        plan_model, plan_exec, executed, pred = None, None, 0, None
        n_calls, infer_ms = 0, 0.0
        t_wall = time.time()

        def request() -> None:
            nonlocal plan_model, plan_exec, executed, pred, n_calls, infer_ms, boost_left, n_boost
            boosting = boost_left > 0
            resp = self.client.infer(P.make_request(
                obs["state"], obs["images"], env.t, inpaint=P.make_inpaint(plan_model, executed, keep),
                overrides=self._overrides(job, boosting)))
            if boosting:
                boost_left, n_boost = boost_left - 1, n_boost + 1
            plan_model, values = P.response_arrays(resp)
            plan_exec = M.resample_targets(plan_model, replan, n_exec)
            executed = 0
            n_calls += 1
            infer_ms += float(resp.get("infer_ms", 0.0))
            if record:
                pred = pred_from_values(values)
            events = det.on_call(values, env.t, boosting)
            if boost_left == 0 and det.boosts(stall_mode, events):
                boost_left = STALL_BOOST_CALLS

        term = None
        while True:
            if plan_exec is None or executed >= n_exec:
                request()
            action = np.asarray(plan_exec[executed], np.float32).copy()
            if record:
                priv = env.privileged()
                frames["state"].append(priv["state"])
                frames["state_gripper"].append(priv["state"][list(C.GRIPPER_DIMS)])
                frames["state_ee"].append(np.r_[priv["ee_pos"].ravel(), priv["ee_quat"].ravel()])
                frames["joint_qd"].append(priv["joint_qd"])
                frames["actions"].append(action)
                for k in PRED_ARRAYS:
                    frames[k].append(pred[k])
                for cam in C.CAMERAS:
                    images[cam].append(rec_store.encode_jpeg(obs["images"][cam], args.jpeg_quality))
            obs, term, frame = env.step(action)
            executed += 1
            events = det.on_step(action, env.t, slip=bool(frame["slip"]))
            if boost_left == 0 and det.boosts(stall_mode, events):
                boost_left = STALL_BOOST_CALLS
            if record:
                arr = env.recorder.arrays()
                for k in arrays:
                    arrays[k].append(arr[k][-1])
            if term is not None:
                break

        steps = env.t - t0
        metrics = env.recorder.metrics
        score = ts.episode_score(metrics, term, env.t, C.BUDGET_STEPS, self.reference)
        ep: dict[str, Any] = {
            "family": C.FAMILY, "variation": job.get("variation", ""), "seed": int(job["seed"]),
            "termination": term, "steps": steps, "success": term == "success", "metrics": metrics,
            "score_ep": score, "failure_reason": None if term == "success" else env.recorder.reason,
            "stats": {k: env.recorder.stats.get(k) for k in ("fold_ratio", "folded_fraction", "z_min_m", "z_max_m", "span_u_m")},
            "policy_calls": n_calls, "boosted_calls": n_boost, "stall": det.summary(),
            "infer_ms_mean": infer_ms / max(1, n_calls), "wall_s": time.time() - t_wall,
            "overrides": job.get("overrides") or {}, "client": cp, "policy": args.policy,
            "t0": int(t0), "budget_steps": C.BUDGET_STEPS, "stage_count": M.NUM_STAGES, "recording_ok": True,
            "source": job.get("source", "rollout"),
            **{k: job[k] for k in ("origin", "scenario", "branch_t", "job_id") if k in job},
        }
        if not record:
            return ep, None
        return ep, (_stack(frames, arrays), images)

    # ── the scripted fold ────────────────────────────────────────────────────────────────────────────────────────
    def scripted_episode(self, job: dict) -> tuple[dict, tuple[dict, dict] | None]:
        """The validated scripted fold (gen_towel_dataset.run_episode). `job["heading"]` forces a mode; else the modes
        are tried in order, physics-only first when `prescreen`, and the one that folds is rendered and recorded."""
        env, args, rec_store = self.env, self.args, refs.roboeval_module("data.store")
        modes = [job["heading"]] if job.get("heading") else list(HEADING_MODES)
        rule = M.SuccessRule()
        sample = self.sample(job)
        t_wall = time.time()
        if args.prescreen and len(modes) > 1:
            rig, env.rig = env.rig, None  # no rendering: the physics-only screen
            try:
                kept = []
                for mode in modes:
                    env.recorder = None
                    stats = env.run_scripted(sample, heading=mode, rule=rule)["stats"]
                    if stats["success"]:
                        kept = [mode]
                        break
                modes = kept
            finally:
                env.rig = rig
        aux = self.client is not None and args.record  # ask the served policy for its head outputs
        frames: dict[str, list] = {k: [] for k in (*FRAME_ARRAYS, *PRED_ARRAYS)}
        arrays: dict[str, list] = {k: [] for k in ("m_run", "ev_acc", "stage_flags", "rb_counts", "sc")}
        images: dict[str, list] = {c: [] for c in C.CAMERAS}
        state = {"pred": pred_from_values({}), "t": -10**9, "calls": 0, "infer_ms": 0.0}

        def on_frame(obs, targets, phase, imgs, frame):
            if imgs is None:  # a simulator without cameras (physics-only screen)
                return
            q = obs["state"]
            frames["state"].append(q)
            frames["state_gripper"].append(q[list(C.GRIPPER_DIMS)])
            frames["state_ee"].append(np.r_[np.asarray(obs["ee_pos"]).ravel(), np.asarray(obs["ee_quat"]).ravel()])
            frames["joint_qd"].append(obs["joint_qd"])
            frames["actions"].append(targets)
            if aux and env.t - state["t"] >= args.aux_every:
                resp = self.client.infer(P.make_request(q, imgs, env.t, overrides=job.get("overrides") or {}))
                state["pred"], state["t"] = pred_from_values(resp.get("values")), env.t
                state["calls"] += 1
                state["infer_ms"] += float(resp.get("infer_ms", 0.0))
            for k in PRED_ARRAYS:
                frames[k].append(state["pred"][k])
            for cam in C.CAMERAS:
                images[cam].append(rec_store.encode_jpeg(imgs[cam], args.jpeg_quality))
            arr = env.recorder.arrays()
            for k in arrays:
                arrays[k].append(arr[k][-1])

        record: dict[str, Any] = {}
        for mode in modes:
            env.recorder = None
            record = env.run_scripted(sample, heading=mode, rule=rule, on_frame=on_frame)
            if record["stats"]["success"]:
                break
        if not record:  # no heading mode folds this pose (the dataset's generator rejects such candidates too)
            return {"family": C.FAMILY, "variation": job.get("variation", ""), "seed": int(job["seed"]),
                    "termination": "skipped", "skip_reason": "no scripted mode folds this pose", "success": False,
                    "steps": 0, "metrics": {k: 0.0 for k in ts.METRIC13}, "score_ep": {"score": 0.0},
                    "wall_s": time.time() - t_wall, "source": job.get("source", "scripted"),
                    **{k: job[k] for k in ("job_id",) if k in job}}, None
        stats = record["stats"]
        term = "success" if stats["success"] else "fail"
        metrics = env.recorder.metrics
        ep: dict[str, Any] = {
            "family": C.FAMILY, "variation": job.get("variation", ""), "seed": int(job["seed"]),
            "termination": term, "steps": env.t, "success": stats["success"], "metrics": metrics,
            "score_ep": ts.episode_score(metrics, term, env.t, C.BUDGET_STEPS, self.reference),
            "failure_reason": stats.get("failure_reason"), "stats": {k: stats.get(k) for k in ("fold_ratio", "folded_fraction", "towel_z_max_m", "span_after_m", "holds_at_arc")},
            "heading_mode": modes[0] if len(modes) == 1 else record.get("heading_mode"),
            "policy_calls": state["calls"], "infer_ms_mean": state["infer_ms"] / max(1, state["calls"]),
            "wall_s": time.time() - t_wall, "overrides": job.get("overrides") or {},
            "t0": 0, "budget_steps": C.BUDGET_STEPS, "stage_count": M.NUM_STAGES, "recording_ok": True,
            "source": job.get("source", "scripted"), "policy": args.policy,
            **{k: job[k] for k in ("origin", "scenario", "branch_t", "job_id") if k in job},
        }
        if not (args.record and env.rig is not None):
            return ep, None
        return ep, (_stack(frames, arrays), images)


def episode_to_store(writer, ep: dict, arrays: dict, images: dict) -> int:
    """Append one recorded episode to an rbe store; returns its index."""
    return writer.add_episode(arrays, images, {k: v for k, v in ep.items() if k not in ("overrides", "client", "stats")}
                              | {"overrides": ep.get("overrides") or {}, "client_params": ep.get("client") or {}})
