"""The RL signal of the towel fold: score, per-step rewards, value targets, baseline and advantages.

RoboEvalSolution's `data/score_reward.py` is the single source of truth of its RL signal (dataset head targets,
compute_advantages.py, the policy server's candidate ranking, the rollout workers), written around the challenge's
eight task families, their human reference and a 20 Hz control rate. This module is the same construction for one
task at 30 Hz. The generic pieces are imported from the reference (``sr``: gae, fit_alpha, ema_hold, stage targets,
...); the family-bound ones are restated here with the towel's reference values, the same formulas.

The objective. RoboEval's Diagnostic Score, applied to the towel fold: per episode

    S = w_outcome * O + O * B,   O = 0.7 success + 0.3 tp        (tp = task progression = stages reached / 5)
    B = sum_k w_k * phi_k(m_k),   phi_k(v) = 1 if v <= ref_k else (ref_k + c_k) / (v + c_k)

over the 13 metrics of RoboEval's METRIC13 layout (success, tp, cpl, jpl, opl, ct, scc, ecc, sc, mjj, mcj, bavd,
bgvd), each behaviour metric normalised by a reference value: there the median of the human demonstrations, here the
median of the successful scripted folds (``reference.json``, written by a scripted round in the simulator). Every
metric is a sum of per-step increments, so r_t = g . dm_t with g = dS at the current policy's behaviour means, and
the return-to-go is exact. Numpy only: imported from the training venv and the simulator venv.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import refs

sr = refs.roboeval_module("data.score_reward")

CONTROL_HZ = C.FPS
METRIC13: tuple[str, ...] = sr.METRIC13
MI: dict[str, int] = dict(sr.MI)
BEHAVIOUR: tuple[str, ...] = sr.BEHAVIOUR
TOGO_KEYS: tuple[str, ...] = sr.TOGO_KEYS
TOGO_METRIC: tuple[str, ...] = sr.TOGO_METRIC
MAX_STAGES: int = sr.MAX_STAGES
TOGO_CAP: float = sr.TOGO_CAP
WM_VECTOR_DIM: int = sr.WM_VECTOR_DIM  # [success, stage x 5, togo x 11] = 17
OUTCOME_SPLIT: dict[str, float] = dict(sr.OUTCOME_SPLIT)
WEIGHTS: dict[str, float] = dict(sr.WEIGHTS)
FAMILIES: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in sr.FAMILIES.items()}
COUNT_METRICS: tuple[str, ...] = sr.COUNT_METRICS
RELATIVE_FLOOR: float = sr.RELATIVE_FLOOR
STAGE_COUNT = {C.FAMILY: len(C.STAGES)}
BUDGET_SECONDS = {C.FAMILY: C.BUDGET_SECONDS}
assert len(C.STAGES) == MAX_STAGES, "the stage head has RoboEval's width"
assert WM_VECTOR_DIM == 1 + MAX_STAGES + len(TOGO_KEYS)

# ── generic pieces of the reference ───────────────────────────────────────────────────────────────────────────
gae = sr.gae
fit_alpha = sr.fit_alpha
ema_hold = sr.ema_hold
returns_to_go = sr.returns_to_go
step_rewards = sr.step_rewards
stage_first_reach = sr.stage_first_reach
stage_frame_targets = sr.stage_frame_targets
flags_before = sr.flags_before
completion_rewards = sr.completion_rewards
_diff = sr._diff


# ── score and gradient ────────────────────────────────────────────────────────────────────────────────────────
def _floor_c(key: str, ref: float) -> float:
    return max(RELATIVE_FLOOR * ref, 1.0 if key in COUNT_METRICS else 0.0, 1e-9)


def _phi(key: str, v, ref: float):
    c = _floor_c(key, ref)
    v = np.asarray(v, np.float64)
    return np.where(v <= ref, 1.0, (ref + c) / (v + c))


def _dphi(key: str, v, ref: float):
    c = _floor_c(key, ref)
    v = np.asarray(v, np.float64)
    return np.where(v <= ref, 0.0, -(ref + c) / (v + c) ** 2)


def as_vec(m) -> np.ndarray:
    """A metrics dict (or vector) -> [13] in METRIC13 order; missing entries count as 0."""
    if isinstance(m, dict):
        return np.array([float(m.get(k, 0.0) or 0.0) for k in METRIC13], np.float64)
    return np.asarray(m, np.float64)


def task_score_and_grad(ref: dict[str, float], mbar, outcome_override: float | None = 1.0):
    """S(m̄) and ∇S [13] at the metric means `mbar` (RoboEval: score_reward.task_score_and_grad, `ref` = the
    task's reference instead of the human reference). Vectorised over leading dims."""
    m = as_vec(mbar)
    o = OUTCOME_SPLIT["success"] * m[..., MI["success"]] + OUTCOME_SPLIT["tp"] * m[..., MI["tp"]]
    b, grad = 0.0, np.zeros(m.shape, np.float64)
    for fam, keys in FAMILIES.items():
        w = WEIGHTS[fam] / len(keys)
        for k in keys:
            b = b + w * _phi(k, m[..., MI[k]], ref[k])
            grad[..., MI[k]] = w * _dphi(k, m[..., MI[k]], ref[k])
    s = WEIGHTS["outcome"] * o + o * b
    o_b = o if outcome_override is None else outcome_override
    grad *= np.asarray(o_b)[..., None] if np.ndim(o_b) else o_b
    grad[..., MI["success"]] = OUTCOME_SPLIT["success"] * (WEIGHTS["outcome"] + b)
    grad[..., MI["tp"]] = OUTCOME_SPLIT["tp"] * (WEIGHTS["outcome"] + b)
    return (float(s) if np.ndim(s) == 0 else s), grad


def episode_score(metrics, termination: str, steps: int, budget_steps: int, ref: dict[str, float]) -> dict:
    """S of one finished episode (its official metrics plus the fail fine), with its outcome and behaviour blocks."""
    m = fined_official(metrics, termination, steps, budget_steps)
    s, _ = task_score_and_grad(ref, m, outcome_override=None)
    o = OUTCOME_SPLIT["success"] * m[MI["success"]] + OUTCOME_SPLIT["tp"] * m[MI["tp"]]
    return {"score": s, "outcome": float(o),
            "behaviour": float(sum(WEIGHTS[f] / len(ks) * float(_phi(k, m[MI[k]], ref[k]))
                                   for f, ks in FAMILIES.items() for k in ks))}


def score_weights(eps: list[dict], ref: dict[str, float], *, n_eval: int = 50, n_boot: int = 2000,
                  min_success: int = 10, prev: np.ndarray | None = None, ema: float = 0.5, seed: int = 0,
                  info: dict | None = None) -> np.ndarray:
    """g [13]: mean over `n_boot` resamples of `n_eval` episodes of ∇S at their means (O := 1), on the pool's
    successful episodes (newest run first until `min_success`; else all episodes; with none, at 1.2x the reference);
    then g = ema * g_prev + (1 - ema) * g_new (RoboEval: score_reward.score_weights, one task).

    Episodes: dicts with "metrics" (13 metrics of the finished episode), "success" and optional "run_order"."""
    rng = np.random.default_rng(seed)
    ok = [e for e in eps if e.get("termination") != "error"]
    succ = sorted((e for e in ok if e.get("success")), key=lambda e: e.get("run_order", 0))
    chosen, source = [], "success"
    if succ:
        for order in sorted({e.get("run_order", 0) for e in succ}):
            chosen += [e for e in succ if e.get("run_order", 0) == order]
            if len(chosen) >= min_success:
                break
    if len(chosen) < min_success:
        chosen, source = ok, "all"
    if not chosen:
        if prev is not None:
            if info is not None:
                info.update(source="prev", n_eps=0)
            return np.asarray(prev, np.float64)
        mbar = np.array([1.0, 1.0] + [1.2 * ref[k] for k in BEHAVIOUR], np.float64)
        _, g_new = task_score_and_grad(ref, mbar)
        m, source = mbar[None], "reference"
    else:
        m = np.stack([as_vec(e["metrics"]) for e in chosen])
        means = m[rng.integers(0, len(m), size=(n_boot, n_eval))].mean(1)
        _, grads = task_score_and_grad(ref, means)
        g_new, mbar = grads.mean(0), m.mean(0)
    g = g_new if prev is None else ema * np.asarray(prev, np.float64) + (1.0 - ema) * g_new
    if info is not None:
        info.update(source=source, n_eps=len(m), mbar=mbar.tolist(),
                    behaviour=sum(WEIGHTS[f] / len(ks) * float(_phi(k, mbar[MI[k]], ref[k]))
                                  for f, ks in FAMILIES.items() for k in ks))
    return g


# ── per-step decomposition ────────────────────────────────────────────────────────────────────────────────────
def step_increments(arrays: dict, ep: dict) -> np.ndarray:
    """[T, 13] per-step increments Δm_t whose column sums are the episode's metrics; collision / slip channels as
    their per-step (Rao-Blackwellised) counts when `rb_counts` is given; the fail fine on the last frame of a fail /
    unhealthy episode cut short. RoboEval: score_reward.step_increments, at CONTROL_HZ with the episode's own
    `stage_count` and `budget_steps`.

    arrays: one episode's slices of m_run [T,13], ev_acc [T,8], stage_flags [T,5] and (optionally) rb_counts [T,3].
    ep: termination, budget_steps, stage_count (J); optional stage_flags_reset [5]; for an episode branched
    mid-episode (recovery), t0, m_run_reset [13] and ev_acc_reset [8]."""
    if int(ep.get("stage_count") or 0) <= 0 or int(ep.get("budget_steps") or 0) <= 0:
        raise ValueError("towel episodes carry their stage_count and budget_steps (the store writer sets both)")
    m_run = np.asarray(arrays["m_run"], np.float64)
    t_len = len(m_run)
    m0 = np.asarray(ep.get("m_run_reset") or np.zeros(13), np.float64)
    a0 = np.asarray(ep.get("ev_acc_reset") or np.zeros(8), np.float64)
    j = int(ep["stage_count"])
    incr = np.zeros((t_len, 13), np.float64)
    incr[:, MI["success"]] = m_run[:, MI["success"]]  # indicator on the success step
    flags = np.asarray(arrays["stage_flags"], np.float64)[:, :j]
    reset = np.asarray(ep.get("stage_flags_reset") or [0] * MAX_STAGES, np.float64)[:j]
    incr[:, MI["tp"]] = _diff(flags, reset).sum(1) / j
    for k in ("cpl", "jpl", "opl"):
        incr[:, MI[k]] = _diff(m_run[:, MI[k]], m0[MI[k]])
    incr[:, MI["ct"]] = 1.0 / CONTROL_HZ
    if "rb_counts" in arrays:
        rb = np.asarray(arrays["rb_counts"], np.float64)
        incr[:, MI["scc"]], incr[:, MI["ecc"]], incr[:, MI["sc"]] = rb[:, 0], rb[:, 1], rb[:, 2]
    else:
        for k in ("scc", "ecc", "sc"):
            incr[:, MI[k]] = _diff(m_run[:, MI[k]], m0[MI[k]])
    acc = np.asarray(arrays["ev_acc"], np.float64)
    n_jerk, n_vel, n_z = acc[-1, 2], acc[-1, 4], acc[-1, 6]
    if n_jerk > 0:
        incr[:, MI["mjj"]] = _diff(acc[:, 0], a0[0]) / n_jerk
        incr[:, MI["mcj"]] = _diff(acc[:, 1], a0[1]) / n_jerk
    if n_vel > 0:
        incr[:, MI["bavd"]] = _diff(acc[:, 3], a0[3]) / n_vel
    if n_z > 0:
        incr[:, MI["bgvd"]] = _diff(acc[:, 5], a0[5]) / n_z
    _add_fail_fine(incr, ep, t_len)
    return incr


def _add_fail_fine(incr: np.ndarray, ep: dict, t_len: int) -> None:
    """A fail / unhealthy episode cut short is charged the remaining budget's time and its average path / counts."""
    budget = int(ep["budget_steps"])
    steps = t_len + int(ep.get("t0") or 0)  # env clock at the end (a replayed prefix included)
    if ep.get("termination") in ("fail", "unhealthy") and steps < budget:
        rest = budget - steps
        incr[-1, MI["ct"]] += rest / CONTROL_HZ
        for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc"):
            incr[-1, MI[k]] += rest * incr[:, MI[k]].sum() / t_len


def fined_official(metrics, termination: str, steps: int, budget_steps: int) -> np.ndarray:
    """[13] metrics of a finished episode plus the fail fine (unrecorded runs, Thompson-sampling rewards)."""
    m = as_vec(metrics)
    if termination in ("fail", "unhealthy") and 0 < steps < budget_steps:
        rest = budget_steps - steps
        m[MI["ct"]] += rest / CONTROL_HZ
        for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc"):
            m[MI[k]] += rest * m[MI[k]] / steps
    return m


# ── head targets ──────────────────────────────────────────────────────────────────────────────────────────────
def togo_scale(ref: dict[str, float]) -> np.ndarray:
    """[11] metric units per head unit: togo_target = metric-to-go / scale."""
    out = []
    for k in TOGO_KEYS:
        if k == "time":
            out.append(BUDGET_SECONDS[C.FAMILY])
        elif k in COUNT_METRICS:
            out.append(max(ref[k], 1.0))
        else:
            out.append(max(ref[k], 1e-9))
    return np.array(out, np.float64)


def togo_targets(incr: np.ndarray, ref: dict[str, float]) -> np.ndarray:
    """[T+1, 11] normalised behaviour-to-go (incl. the fail fine); row T = 0; clipped to [0, TOGO_CAP]."""
    cols = [MI[k] for k in TOGO_METRIC]
    t_len = len(incr)
    out = np.zeros((t_len + 1, len(TOGO_KEYS)), np.float64)
    out[:t_len] = np.cumsum(np.asarray(incr, np.float64)[::-1, cols], 0)[::-1]
    return np.clip(out / togo_scale(ref)[None], 0.0, TOGO_CAP)


def togo_td_targets(incr: np.ndarray, ref: dict[str, float], pred_togo: np.ndarray, lam: float = 0.9) -> np.ndarray:
    """[T, 11] TD(λ) behaviour-to-go targets (γ = 1): y_t = c_t + (1 − λ)·ĥ_{t+1} + λ·y_{t+1}, y_T = 0, with ĥ the
    recorded head predictions; λ = 1 is the Monte-Carlo togo_targets[:T]."""
    cols = [MI[k] for k in TOGO_METRIC]
    c = np.asarray(incr, np.float64)[:, cols] / togo_scale(ref)[None]
    h = np.nan_to_num(np.asarray(pred_togo, np.float64))
    t_len = len(c)
    out = np.zeros((t_len, len(TOGO_KEYS)), np.float64)
    y = np.zeros(len(TOGO_KEYS))
    for t in range(t_len - 1, -1, -1):
        h_next = h[t + 1] if t + 1 < t_len else np.zeros(len(TOGO_KEYS))
        y = c[t] + (1.0 - lam) * h_next + lam * y
        out[t] = y
    return np.clip(out, 0.0, TOGO_CAP)


# ── value and episode targets ─────────────────────────────────────────────────────────────────────────────────
def value_blocks(preds: dict, flags_before_: np.ndarray, g: np.ndarray, j: int, ref: dict[str, float],
                 completion_weight: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Outcome and behaviour value blocks from the head predictions (RoboEval: score_reward.value_blocks):
        Vo_t = (g_succ + w_c)·P̂_t + g_tp·(1/J)·Σ_{j<J, not reached before t} P̂stage_{t,j}
        Vb_t = Σ_k g_k·scale_k·ĥ_{t,k}      (preds: "success" [T], "stage" [T,5], "togo" [T,11])"""
    g = np.asarray(g, np.float64)
    vo = (g[MI["success"]] + completion_weight) * np.nan_to_num(np.asarray(preds["success"], np.float64))
    st = np.nan_to_num(np.asarray(preds["stage"], np.float64))[:, :j]
    open_ = 1.0 - np.asarray(flags_before_, np.float64)[:, :j]
    vo = vo + g[MI["tp"]] / j * (st * open_).sum(1)
    coef = np.array([g[MI[k]] for k in TOGO_METRIC]) * togo_scale(ref)
    return vo, np.nan_to_num(np.asarray(preds["togo"], np.float64)) @ coef


def episode_values(arrays: dict, ep: dict, ref: dict[str, float]) -> dict | None:
    """Value targets of one recorded rollout episode, or None without a usable recording (RoboEval:
    value_targets.episode_value_arrays): togo [T+1, 11] (TD(λ) when arrays has togo_td), stage_first [5],
    stage_mask [5], success, completion_T and completion_zero."""
    if ep.get("termination") == "error" or ep.get("recording_ok") is False:
        return None
    st, n = int(ep["start"]), int(ep["length"])
    sl = {k: np.asarray(arrays[k][st: st + n]) for k in ("m_run", "ev_acc", "stage_flags", "rb_counts")}
    incr = step_increments(sl, ep)
    j = int(ep.get("stage_count") or STAGE_COUNT[C.FAMILY])
    stage_first = stage_first_reach(sl["stage_flags"], j, ep.get("stage_flags_reset"))
    success = float(bool(ep.get("success")))
    togo = togo_targets(incr, ref)
    if "togo_td" in arrays:  # TD(λ) targets written by compute_advantages
        td = np.asarray(arrays["togo_td"][st: st + n], np.float64)
        if np.isfinite(td).all():
            togo = np.vstack([td, np.zeros((1, td.shape[1]))])
    return {
        "success": success,
        "togo": togo.astype(np.float32),
        "stage_first": stage_first,
        "stage_mask": np.arange(MAX_STAGES) < j,
        "completion_T": n if success > 0.5 else 0,
        "completion_zero": bool(success < 0.5),
    }


# ── the reference ─────────────────────────────────────────────────────────────────────────────────────────────
def reference_path(assets_dir: str | Path, asset_id: str) -> Path:
    return Path(assets_dir) / asset_id / "reference.json"


def reference_from_episodes(episodes: list[dict]) -> dict[str, float]:
    """{metric: median over the successful episodes' metrics}: the scripted folds play the role of RoboEval's
    human demonstrations. Count metrics are floored at 1 by _floor_c anyway."""
    succ = [as_vec(e["metrics"]) for e in episodes if e.get("success") and e.get("termination") != "error"]
    if not succ:
        raise ValueError("no successful episode to take the reference from")
    med = np.median(np.stack(succ), 0)
    return {k: float(v) for k, v in zip(METRIC13, med, strict=True)}


def save_reference(ref: dict[str, float], path: str | Path, **meta: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: float(v) for k, v in ref.items()}
    for k in METRIC13:
        if k not in payload:
            raise KeyError(f"reference lacks metric {k!r}")
    payload.update(_meta=dict(meta))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def load_reference(assets_dir: str | Path, asset_id: str) -> dict[str, float]:
    """The saved reference; without one, `default_reference()` (placeholders for the metrics the dataset cannot give)."""
    path = reference_path(assets_dir, asset_id)
    if path.exists():
        d = json.loads(path.read_text())
        return {k: float(d[k]) for k in METRIC13}
    return default_reference()


def default_reference(jpl_rad: float = 6.0, seconds: float | None = None) -> dict[str, float]:
    """Placeholder reference until a scripted round in the simulator measures the scripted fold: joint path length
    and time come from the dataset if given; the end-effector metrics are rough stand-ins (a scripted fold moves each
    hand ~0.35 m and turns ~180 deg, ~2 rad/s peak, ~0.05 rad/s2 jerk, hands within 0.15 m/s and 3 cm of each other)."""
    ref = {
        "success": 1.0, "tp": 1.0,
        "cpl": 0.35, "jpl": float(jpl_rad), "opl": math.pi, "ct": float(seconds if seconds is not None else 7.1),
        "scc": 0.0, "ecc": 0.0, "sc": 0.0,
        "mjj": 50.0, "mcj": 5.0, "bavd": 0.15, "bgvd": 0.03,
    }
    return {k: ref[k] for k in METRIC13}
