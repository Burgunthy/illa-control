"""The training dataset over the towel stores: RoboEvalSolution's RoboEvalDataset / RoboEvalDataConfig, one task.

What changes from the reference (everything else -- weighted sampling, value targets, importance weights, the
transform pipeline, the torch loader -- is inherited and runs unmodified):

* state = the 12 joint angles (RoboEval: 14 arm qpos + 2 grippers + 14 velocities from `state` / `state_gripper`);
* the action chunk is the store's absolute joint targets, padding past the episode end holds the last target;
* task id is always 0 (FoldTowel) and episodes are weighted per towel-pose scenario (`variation`), not per family;
* "static" frames are measured on commanded joint motion (rad) instead of end-effector translation (m);
* value targets use the towel score (illa_control.towel_score: 30 Hz, the towel's reference metrics).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import paths, refs
from illa_control import towel_score as ts

_rbe_dataset = refs.roboeval_module("data.dataset")
RoboEvalDataset = _rbe_dataset.RoboEvalDataset
StoreSource = _rbe_dataset.StoreSource
SamplingConfig = _rbe_dataset.SamplingConfig
value_targets = refs.roboeval_module("data.value_targets")
_rbe_training_config = refs.roboeval_module("training.config")
RoboEvalDataConfig = _rbe_training_config.RoboEvalDataConfig

logger = logging.getLogger(__name__)

# Per-frame store arrays __getitem__ reads (the loader workers keep only these).
ITEM_ARRAYS = ("actions", "state", "episode_index", "advantage")

# Thresholds of the static-frame down-weight, in radians of commanded joint motion over `static_horizon` actions
# (RoboEval: 1 mm .. 4 mm of end-effector travel).
STATIC_LO_RAD, STATIC_HI_RAD = 0.01, 0.04
GRIPPER_CLOSED = 0.3  # gripper target below this = closed (pinch is -0.17, open >= 0.65)


def towel_sampling(**overrides: Any) -> SamplingConfig:
    """RoboEval's SamplingConfig for the towel stores."""
    base = SamplingConfig(static_lo=STATIC_LO_RAD, static_hi=STATIC_HI_RAD, variation_weights=())
    return dataclasses.replace(base, **overrides) if overrides else base


def demo_sources(root: str | Path | None = None) -> tuple[StoreSource, ...]:
    """The converted scripted dataset as the one source of a BC run (advantage 1.0 on every frame)."""
    return (StoreSource(paths=(str(root or paths.DEMO_STORES),), share=1.0, default_advantage=1.0, name="demos"),)


def future_joint_motion(actions: np.ndarray, episode_index: np.ndarray, horizon: int) -> np.ndarray:
    """Per frame: the largest commanded joint motion over the next `horizon` actions of the same episode,
    max_j max_k |q_target[t + k − 1, j] − q_target[t, j]| (k = 1 .. horizon) over the arm joints; inf where a
    gripper target toggles (RoboEval: dataset._future_motion on end-effector deltas)."""
    n = len(actions)
    a = np.asarray(actions, np.float64)
    arm = np.asarray(C.ARM_DIMS)
    closed = a[:, C.GRIPPER_DIMS] < GRIPPER_CLOSED
    next_ep = np.concatenate([episode_index, [-1]])  # the frame after an episode's last belongs to no episode
    out = np.zeros(n)
    for k in range(1, horizon + 1):
        idx = np.minimum(np.arange(n) + k - 1, n - 1)
        same = next_ep[idx] == episode_index
        m = np.abs(a[idx][:, arm] - a[:n][:, arm]).max(1)
        toggled = np.any(closed[idx] != closed, axis=1)
        out = np.where(same, np.maximum(out, np.where(toggled, np.inf, m)), out)
    return out


class TowelDataset(RoboEvalDataset):
    """RoboEvalDataset over towel stores: items in the "raw LeRobot-like" layout the repack transform expects
    (observation.state [12], observation.images.<model key> uint8 [H, W, 3], action [30, 12], action_is_pad [30],
    task_id, episode_step, is_demo, is_scripted, advantage, value-head targets)."""

    def __init__(
        self,
        sources: Sequence[StoreSource],
        action_horizon: int,
        camera_map: Sequence[tuple[str, str]] = C.CAMERA_MAP,
        sampling: SamplingConfig = None,  # type: ignore[assignment]
        use_value_targets: bool = False,
        reference: dict[str, float] | None = None,
    ):
        if int(action_horizon) != C.ACTION_HORIZON:
            raise ValueError(f"action_horizon {action_horizon}: the towel policy uses {C.ACTION_HORIZON}")
        self.action_dim = C.ACTION_DIM
        # read by _episode_values, which the base constructor calls
        self.reference = dict(reference) if reference else ts.default_reference()
        super().__init__(
            sources,
            int(action_horizon),
            camera_map=tuple(camera_map),
            sampling=sampling or towel_sampling(),
            use_value_targets=use_value_targets,
        )

    # ── sampling weights (per scenario, advantage-prioritised, static frames down-weighted) ─────────────────────
    def _compute_weights(self, cfg: SamplingConfig) -> np.ndarray:
        var_w = dict(cfg.variation_weights)
        w = np.zeros(self._total, np.float64)
        for si, src in enumerate(self.sources):
            parts = []
            for i, s in enumerate(self.reader_source):
                if s != si:
                    continue
                r = self.readers[i]
                fw = np.zeros(len(r), np.float64)
                motion = future_joint_motion(r.arrays["actions"], r.arrays["episode_index"], cfg.static_horizon)
                static_w = np.clip((motion - cfg.static_lo) / max(cfg.static_hi - cfg.static_lo, 1e-9),
                                   cfg.static_min_weight, 1.0)
                rew = r.arrays.get("reward")
                for e in r.episodes:
                    if src.success_only and not e.get("success", False):
                        continue
                    st, n = e["start"], e["length"]
                    sw = static_w[st: st + n].copy()
                    if e.get("success", False):  # the approach to success is never "static"
                        sw[max(0, n - cfg.static_horizon):] = 1.0
                    fw[st: st + n] = var_w.get(e.get("variation", ""), 1.0) * sw
                    if rew is not None:
                        # frames after the first success frame are never chunk anchors (the completion frame stays)
                        hit = np.flatnonzero(rew[st: st + n] > 0)
                        if len(hit):
                            fw[st + int(hit[0]) + 1: st + n] = 0.0
                if "advantage" in r.arrays:
                    adv = r.arrays["advantage"].astype(np.float64)
                    bad = ~np.isfinite(adv)  # compute_advantages leaves NaN for episodes it skips
                    if bad.any():
                        fw[bad] = 0.0
                        logger.info("%s: %d frames with non-finite advantage get sampling weight 0", r.root.name, int(bad.sum()))
                    if src.prioritized:
                        fw *= np.exp(np.clip(np.where(bad, 0.0, adv), *cfg.advantage_clip))
                elif src.prioritized:
                    logger.warning("!!! %s: prioritized source without advantages: its %d frames get sampling weight 0 "
                                   "(run scripts/compute_advantages.py over the pool)", r.root, len(fw))
                    fw[:] = 0.0
                parts.append((i, fw))
            total, share = sum(fw.sum() for _, fw in parts), src.share
            if total <= 0:
                logger.warning("source %s has zero sampling mass", src.name or si)
                continue
            for i, fw in parts:
                w[self._offsets[i]: self._offsets[i + 1]] = fw / total * share * src.weight_scale
        w /= w.sum()
        mix: dict[str, float] = {}
        for i, r in enumerate(self.readers):
            for e in r.episodes:
                a = self._offsets[i] + e["start"]
                mix[e.get("variation", "")] = mix.get(e.get("variation", ""), 0.0) + float(w[a: a + e["length"]].sum())
        logger.info("sampling mass per scenario: %s", {k: round(v, 3) for k, v in sorted(mix.items())})
        kinds: dict[str, float] = {}
        for i, r in enumerate(self.readers):
            k = (self.sources[self.reader_source[i]].name or "demos").partition("_")[0]
            kinds[k] = kinds.get(k, 0.0) + float(w[self._offsets[i]: self._offsets[i + 1]].sum())
        logger.info("sampling mass per source kind: %s", {k: round(v, 3) for k, v in sorted(kinds.items())})
        return w.astype(np.float64)

    # ── value targets (the towel score at 30 Hz) ────────────────────────────────────────────────────────────────
    def _episode_values(self, r, shift: int, counts: dict[str, int]) -> list[dict | None]:
        out = []
        reward = r.arrays.get("reward")
        for e in r.episodes:
            st, n = int(e["start"]), int(e["length"])
            source = e.get("source", "demo")
            if source in ("recovery", "scripted"):
                # branched hard-case episodes and the privileged scripted policy: BC only (not the served policy's behaviour)
                v, kind = None, source
            elif source == "rollout":
                v = ts.episode_values(r.arrays, e, self.reference)
                kind = "rollout_ok"
                if v is None:
                    v = value_targets.success_only_values(e)
                    kind = "rollout_error" if e.get("termination") == "error" else "rollout_no_recording"
            elif reward is not None:
                v = value_targets.demo_values(e, reward[st: st + n], n, shift)
                kind = "demo_completion" if v is not None else "demo_masked"
            else:
                v, kind = None, "demo_masked"
            counts[kind] = counts.get(kind, 0) + 1
            out.append(v)
        return out

    # ── item access ──────────────────────────────────────────────────────────────────────────────────────────────
    def action_chunk(self, ri: int, fi: int, ei: int) -> tuple[np.ndarray, np.ndarray]:
        """[30, 12] absolute joint targets from this anchor's frame, zero-padded past the episode end with the last
        target held; [30] pad mask."""
        r = self.readers[ri]
        start, length = int(self._ep_start[ri][ei]), int(self._ep_len[ri][ei])
        end = start + length
        h = self.action_horizon
        a0 = min(fi + self._shift[ri], end)  # first action of this anchor's chunk
        hi = min(a0 + h, end)
        raw = np.zeros((h, C.ACTION_DIM), np.float32)
        raw[: hi - a0] = r.arrays["actions"][a0:hi]
        pad = np.zeros(h, bool)
        if hi - a0 < h:
            pad[hi - a0:] = True
            raw[hi - a0:] = r.arrays["actions"][max(hi - 1, start)]
        return raw, pad

    def state(self, ri: int, fi: int) -> np.ndarray:
        return np.asarray(self.readers[ri].arrays["state"][fi], np.float32)

    def __getitem__(self, index: int) -> dict:
        index = int(index)
        ri, fi, ei = self.locate(index)
        r = self.readers[ri]
        ep = r.episodes[ei]
        actions, pad = self.action_chunk(ri, fi, ei)
        st, n = int(ep["start"]), int(ep["length"])
        source = ep.get("source", "demo")
        src = self.sources[self.reader_source[ri]]
        item = {
            # env steps since the reset at this row's observation (a branched episode starts after its replayed prefix)
            "episode_step": np.float32(fi - st + self._shift[ri] + int(ep.get("t0", 0))),
            "observation.state": self.state(ri, fi),
            "action": actions,
            "action_is_pad": pad,
            "task_id": np.int32(C.TASK_TO_ID.get(ep["family"], 0)),
            "is_demo": np.float32(src.name == "demos" or source == "demo"),
            # scripted actions: a scripted generation, or a recovery run's scripted takeover (retry / track)
            "is_scripted": np.float32(source == "scripted" or (
                source == "recovery" and ep.get("scenario") in ("retry", "track"))),
        }
        for model_key, cam in self.camera_map:
            item[f"observation.images.{model_key}"] = r.image(cam, fi)
        if self.use_value_targets:
            item.update(value_targets.frame_targets(self._values[ri][ei], fi - st, n,
                                                    is_weight=float(self._is_weight[index])))
        if src.fixed_advantage is not None:
            adv = float(src.fixed_advantage)
        elif "advantage" in r.arrays:
            adv = float(r.arrays["advantage"][fi])
        else:
            adv = src.default_advantage if src.default_advantage is not None else 0.0
        item["advantage"] = np.float32(adv if np.isfinite(adv) else 0.0)
        return item


@dataclasses.dataclass(frozen=True)
class TowelDataConfig(RoboEvalDataConfig):
    """RoboEvalDataConfig over the towel stores: the demo, rollout, recovery and scripted sources of the RL mix.
    `create()` is the reference's (repack -> towel policy transforms -> normalise -> model transforms)."""

    repo_id: str = "towel"
    camera_map: tuple[tuple[str, str], ...] = C.CAMERA_MAP
    sampling: SamplingConfig = dataclasses.field(default_factory=towel_sampling)

    def create(self, assets_dirs, model_config):
        from openpi import transforms as _transforms

        from illa_control.policies import towel_policy

        data_config = super().create(assets_dirs, model_config)
        image_keys = tuple(k for k, _ in self.camera_map)
        return dataclasses.replace(data_config, data_transforms=_transforms.Group(
            inputs=[towel_policy.TowelInputs(image_keys=image_keys)],
            outputs=[towel_policy.TowelOutputs()],
        ))

    def make_dataset(self, action_horizon: int) -> TowelDataset:
        return TowelDataset(
            use_value_targets=self.use_value_targets,
            sources=self.sources,
            action_horizon=action_horizon,
            camera_map=self.camera_map,
            sampling=self.sampling,
        )
