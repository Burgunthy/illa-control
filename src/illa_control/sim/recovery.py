"""Hard-case recovery from recorded rollouts: RoboEvalSolution's sim/recovery.py for the towel fold.

A failed rollout (or a success that skipped a stage) is branched where things went wrong, and the policy continues
from there; only complete continuations (success with every stage reached, `counts`) are kept and trained on as
their own source -- "recovery" episodes: BC only, no value targets (not the served policy's behaviour from the
start). Branch points, from the episode's own recorded head outputs and stall events:

  drop      at t_drop: the first frame where the served P(success) has fallen `drop` below its running maximum
  peak      at t_peak: the P(success) maximum within PEAK_WINDOW frames before the drop
  back2s    BACK_STEPS before t_drop
  reverse   at t_drop, the last REVERSE_STEPS joint targets undone in reverse order
  perturb   at t_drop, then a random joint offset (up to PERTURB_RAD per arm joint) ramped in over PERTURB_STEPS

A branch replays the episode's recorded targets from its seed up to the branch frame (unrecorded), then the policy
takes over. RoboEval also has `retry` (a scripted controller takes over the failed state) and `track` (steer back
onto a scripted reference path); both need a scripted fold that starts from an arbitrary state, which
gen_towel_dataset's controller (it plans from the reset pose) does not give: not implemented here.

Numpy only (used by the simulator venv).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from illa_control import constants as C
from illa_control import refs
from illa_control import tuning
from illa_control.sim import metrics as M

find_drop = refs.roboeval_module("sim.recovery").find_drop  # the same drop / peak detection, pure numpy

AT_FAILURE = ("drop", "perturb", "reverse")  # stages that start at the failure point
REVERSE_STEPS = 30  # reverse: 1 s of targets undone
BACK_STEPS = 60  # back2s: branch 2 s before the drop
PERTURB_RAD, PERTURB_STEPS = 0.15, 10  # perturb: joint offset per arm joint, ramped over 10 steps
PEAK_WINDOW = 90  # peak: t_peak is the P̂ argmax within the 3 s before the drop
MIN_LEFT = 60  # at least 2 s of budget left at the branch
STAGES = ("drop", "peak", "back2s", "reverse", "perturb")
CASCADES = (("drop", "perturb", "reverse"), ("peak", "back2s"))  # independent chains per target, RoboEval's "|"


def complete(ep: dict) -> bool:
    """Success with every stage reached (task progression 1): the full outcome reward."""
    return bool(ep.get("success")) and float(ep.get("metrics", {}).get("tp", ep.get("tp", 1.0))) >= 1.0 - 1e-6


def counts(ep: dict) -> bool:
    """Does a recovery try count (get stored)? Only when complete: a stored success short of a stage would
    reinforce the commonest partial outcome."""
    return complete(ep)


def _stall_frame(ep: dict) -> int | None:
    """First stall event (a gripper closed on nothing / lost the cloth, the targets stopped moving) of an episode."""
    first = (ep.get("stall") or {}).get("first") or {}
    return min(first.values()) if first else None


def find_failures(collect: str | Path, drop: float = 0.25, min_peak: float = 0.6, min_drop_t: int = 30,
                  min_left: int = MIN_LEFT) -> list[dict]:
    """Recovery targets of a collect's recorded rollouts: failures (a P̂(success) drop, "success"; else the earliest
    drop of P̂(stage j reached) for a stage j never reached, "stage<j>") and successes that skipped a stage
    ("stage<j>"); an earlier stall event moves the branch there. Each target: origin, the recorded joint targets,
    t_peak / t_drop and their detector."""
    store = refs.roboeval_module("data.store")
    out = []
    for root in store.list_stores([Path(collect) / "stores"]):
        r = store.StoreReader(root)
        for i, e in enumerate(r.episodes):
            if e.get("recording_ok") is False or complete(e):
                continue
            st, n = int(e["start"]), int(e["length"])
            budget = int(e["budget_steps"])
            max_t = min(n - 1, budget - min_left)
            acts = np.asarray(r.arrays["actions"][st: st + n], np.float32)
            found, detector = None, None
            if not e.get("success"):
                ps = np.asarray(r.arrays["pred_success"][st: st + n], np.float64).ravel()
                found = find_drop(ps, drop, min_drop_t, max_t, min_peak, PEAK_WINDOW)
                detector = "success" if found else None
            if found is None:  # the earliest drop of P̂(stage j) for a stage j never reached
                flags = np.asarray(r.arrays["stage_flags"][st: st + n], np.float64)
                pst = np.asarray(r.arrays["pred_stage"][st: st + n], np.float64)
                for j in range(min(flags.shape[1], pst.shape[1])):
                    if flags[-1, j] > 0.5:
                        continue
                    d = find_drop(pst[:, j], drop, min_drop_t, max_t, min_peak, PEAK_WINDOW)
                    if d is not None and (found is None or d[1] < found[1]):
                        found, detector = d, f"stage{j}"
            ev = _stall_frame(e)
            if ev is not None and min_drop_t // 2 <= ev <= max_t and (found is None or ev < found[1]):
                ps = np.asarray(r.arrays["pred_success"][st: st + n], np.float64).ravel()
                lo = max(ev - PEAK_WINDOW, 0)
                found, detector = (lo + int(np.nanargmax(ps[lo: ev + 1])), int(ev)), "stall"
            if found is None:
                continue
            t_peak, t_drop = int(found[0]), int(found[1])
            out.append({
                "variation": e.get("variation", ""), "seed": int(e["seed"]), "budget": budget, "actions": acts,
                "t_peak": t_peak, "t_drop": t_drop, "detector": detector,
                "origin": {"collect": Path(collect).name, "store": root.name, "episode": i, "t_peak": t_peak,
                           "t_drop": t_drop, "length": n, "detector": detector, "success": bool(e.get("success")),
                           "tp": float((e.get("metrics") or {}).get("tp", 0.0)), "target": "failure" if not e.get("success") else "stages"},
            })
    return out


def reverse_prefix(acts: np.ndarray, t: int, k: int = REVERSE_STEPS) -> np.ndarray:
    """`acts[:t]`, then the last k targets before t undone: played back in reverse order (each held one step)."""
    seg = acts[max(t - k, 0): t]
    return np.concatenate([acts[:t], seg[::-1]], 0).astype(np.float32)


def perturb_prefix(rng: np.random.Generator, acts: np.ndarray, t: int, steps: int = PERTURB_STEPS,
                   max_rad: float = PERTURB_RAD) -> np.ndarray:
    """`acts[:t]`, then `steps` targets that ramp a random arm-joint offset in on the last target (grippers held)."""
    last = acts[t - 1].copy()
    off = np.zeros(C.ACTION_DIM, np.float32)
    off[list(C.ARM_DIMS)] = rng.uniform(-max_rad, max_rad, len(C.ARM_DIMS))
    ramp = np.linspace(1.0 / steps, 1.0, steps)[:, None]
    return np.concatenate([acts[:t], np.tile(last, (steps, 1)) + ramp * off], 0).astype(np.float32)


def stage_prefix(f: dict, stage: str, rng: np.random.Generator, min_left: int = 30) -> tuple[np.ndarray, int] | None:
    """(non-policy joint targets to replay, branch frame) for one target and stage, or None if it does not apply."""
    if stage not in STAGES:
        raise ValueError(f"unknown recovery stage {stage!r} (scripted takeover stages retry / track: not implemented)")
    acts, t_drop, t_peak = f["actions"], f["t_drop"], f["t_peak"]
    if stage == "drop":
        pre, t_b = acts[:t_drop], int(t_drop)
    elif stage == "back2s":
        t_b = max(t_drop - BACK_STEPS, 1)
        pre = acts[:t_b]
    elif stage == "peak":
        if t_drop - t_peak < 10:
            return None
        t_b = max(t_peak, 1)
        pre = acts[:t_b]
    elif stage == "reverse":
        t_b = int(t_drop)
        pre = reverse_prefix(acts, t_b)
    else:  # perturb
        t_b = int(t_drop)
        pre = perturb_prefix(rng, acts, t_b)
    if len(pre) > f["budget"] - min_left:
        return None
    return pre, int(t_b)


def make_job(f: dict, stage: str, settings: dict, prefix: np.ndarray, t_b: int, **extra) -> dict:
    """A rollout job for one recovery try (source "recovery", paired with its collect through origin)."""
    client, server = tuning.split(settings or {})
    return {"family": C.FAMILY, "variation": f["variation"], "seed": f["seed"], "overrides": server, "client": client,
            "prefix": np.asarray(prefix, np.float32), "source": "recovery", "scenario": stage, "branch_t": int(t_b),
            "origin": f["origin"], **extra}


def best_settings_by_variation(path) -> dict[str, dict]:
    """{variation: tuned settings} from a param_search_best.json / configs/settings.json ({} without the file)."""
    path = Path(path) if path else None
    if not path or not path.exists():
        return {}
    best = json.loads(path.read_text()).get("best", {})
    return {v: dict(s) for v, s in best.items()}


__all__ = ["AT_FAILURE", "BACK_STEPS", "CASCADES", "MIN_LEFT", "PEAK_WINDOW", "PERTURB_RAD", "PERTURB_STEPS",
           "REVERSE_STEPS", "STAGES", "best_settings_by_variation", "complete", "counts", "find_drop", "find_failures",
           "make_job", "perturb_prefix", "reverse_prefix", "stage_prefix", "M"]
