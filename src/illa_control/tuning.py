"""Online inference tuning: the towel's search space for RoboEvalSolution's Thompson sampling.

Every rollout draws its inference settings (noise temperature, flow steps, CFG scale, best-of-N, inpainting, how many
actions of a chunk to execute, ...) and the per-scenario posterior `roboeval_solution.tuning.param_search.ParamSearch`
learns which settings score best -- tasks share evidence through the hierarchy, there across RoboEval's eight task
families, here across the four towel-pose scenarios. The space is RoboEval's DEFAULT_SPACE with the towel's cameras:
`hide_front` / `hide_external` become `hide_top` / `hide_left` / `hide_right`, `hide_velocity` goes (the state has no
velocities), and so does `gripper_threshold`: the gripper is a joint target here, not a 0 / 1 command to binarise.

Numpy (+ scipy) only: imported from the training venv and the simulator venv.
"""

from __future__ import annotations

from typing import Any

from illa_control import constants as C
from illa_control import refs

_ps = refs.roboeval_module("tuning.param_search")
Param = _ps.Param
ParamSearch = _ps.ParamSearch

_INPAINT = (("keep", ">", 0),)

# Ranges are caps, not a grid (RoboEval). Defaults = the prior's preferred value and what an episode runs that did
# not draw the parameter; they must lie inside the range. `server` params are per-request overrides of the policy
# server; `client` params are applied by the rollout worker.
TOWEL_SPACE: tuple[Param, ...] = (
    # inpainting params only act with anchors (keep > 0)
    Param("inpaint_snap", "binary", default=0, active_if=_INPAINT),  # 1 = hard pin of the anchors (alpha 1)
    Param("inpaint_pin_alpha", "continuous", 0.3, 1.0, 0.7, active_if=_INPAINT + (("inpaint_snap", "==", 0),)),
    Param("inpaint_correction_step_cap", "continuous", 0.01, 0.5, 0.1, log=True, active_if=_INPAINT),
    Param("time_threshold_inpaint", "continuous", 0.0, 0.8, 0.3, active_if=_INPAINT),
    Param("noise_temperature", "continuous", 0.05, 0.7, 0.3),
    # correlated flow-noise shrinkage beta (Σ = beta C + (1 - beta) I; trained with 0.5)
    Param("correlation_beta", "continuous", 0.0, 0.9, 0.5),
    Param("num_steps", "integer", 3, 20, 10),
    Param("cfg_scale", "continuous", 2.6, 10.0, 5.0, log=True),
    # best-of-k chunk among the server's candidates (ranked by the Q head)
    Param("num_candidates", "integer", 2, 8, 4),
    # a camera dropped at inference (as camera dropout in training)
    Param("hide_top", "binary", default=0),
    Param("hide_left", "binary", default=0),
    Param("hide_right", "binary", default=0),
    # the flow time grid t_i = u_i^p (1 = uniform)
    Param("time_warp", "continuous", 0.15, 1.0, 0.3, log=True),
    # 1 = best-of-N ranked by the score-weighted Q residual instead of Δsuccess
    Param("rank_full", "binary", default=0, active_if=(("num_candidates", ">", 1),)),
    # actions executed per policy call
    Param("replan", "integer", 6, 25, 8, where="client"),
    # inpainted anchors carried into the next chunk (0 = none)
    Param("keep", "integer", 0, 8, 4, where="client"),
    # replan actions executed over round(replan / exec_speed) env steps
    Param("exec_speed", "continuous", 0.7, 1.4, 1.0, log=True, where="client"),
    # 0 off, 1 boost on the P(success) trigger, 2 on any stall event
    Param("stall_boost", "integer", 0, 2, 1, where="client"),
)
SERVER_KEYS: tuple[str, ...] = tuple(p.name for p in TOWEL_SPACE if p.where == "server")
CLIENT_KEYS: tuple[str, ...] = tuple(p.name for p in TOWEL_SPACE if p.where == "client")
ALL_KEYS: tuple[str, ...] = tuple(p.name for p in TOWEL_SPACE)
assert set(SERVER_KEYS) == {
    "inpaint_snap", "inpaint_pin_alpha", "inpaint_correction_step_cap", "time_threshold_inpaint", "noise_temperature",
    "correlation_beta", "num_steps", "cfg_scale", "num_candidates", "hide_top", "hide_left", "hide_right", "time_warp",
    "rank_full",
}

# Settings every request must carry (TowelPolicy reads them unconditionally); they are tuned through the ranges above.
REQUIRED_DEFAULTS: dict[str, float] = {"time_threshold_inpaint": 0.3, "noise_temperature": 0.3, "cfg_scale": 5.0}


def make_search(seed: int = 0, tasks: tuple[str, ...] = C.VARIATIONS, **kwargs: Any) -> ParamSearch:
    """The Thompson sampler over TOWEL_SPACE, one posterior curve set per scenario."""
    return ParamSearch(TOWEL_SPACE, tuple(tasks), seed=seed, **kwargs)


def default_settings() -> dict[str, Any]:
    """The untuned configuration: every parameter at its default (inactive ones None)."""
    return ParamSearch(TOWEL_SPACE, tuple(C.VARIATIONS))._apply_conditions(
        {p.name: (int(p.default) if p.kind == "binary" else p.default) for p in TOWEL_SPACE})


def split(settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A drawn / best configuration -> (rollout-side params, server overrides), without the inactive (None) ones."""
    s = settings or {}
    return ({k: s[k] for k in CLIENT_KEYS if s.get(k) is not None},
            {k: s[k] for k in SERVER_KEYS if s.get(k) is not None})


def best_settings(path, variation: str) -> dict[str, Any]:
    """A scenario's tuned settings from a param_search_best.json / configs/settings.json ({"best": {variation: {...}}});
    the defaults when there is none."""
    import json
    from pathlib import Path

    path = Path(path) if path else None
    if path and path.exists():
        best = json.loads(path.read_text()).get("best", {})
        if variation in best:
            return dict(best[variation])
    return default_settings()
