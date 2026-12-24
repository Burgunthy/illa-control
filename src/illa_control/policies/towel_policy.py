"""SO-101 towel policy I/O: lehome_solution's policies/lehome_policy.py pattern (12-D joint state, three cameras)
on RoboEvalSolution's PiModified policy (policies/pi_modified_policy.py, policies/roboeval_policy.py).

Model input (TowelInputs)        observation/state [12] joint angles; observation/{top,left,right}_rgb uint8
                                [H, W, 3] (CHW / float [0, 1] accepted); actions [30, 12]; the passthrough keys of
                                RoboEval (action_is_pad, advantage, task_id, episode_step, value-head targets).
Model output (TowelOutputs)      actions [30, 12] absolute joint targets + the value / Q head predictions.

Actions are absolute joint position targets end to end (the dataset's `action`): no delta transform. One joint of
the scripted data does not track its target (left wrist roll: target and measured angle differ by 0.35-1.75 rad in
76 % of the frames), which makes "target minus state" meaningless for it, and absolute targets are what
RoboEval's inpainting anchors and Q-head ranking are written for (its cumulative end-effector poses).
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import openpi.models.model as _model
import openpi.shared.download as download

from illa_control import constants as C
from illa_control import refs
from illa_control import towel_score as ts

roboeval_policy = refs.roboeval_module("policies.roboeval_policy")
PiModifiedPolicy = refs.roboeval_module("policies.pi_modified_policy").PiModifiedPolicy
_normalize = refs.roboeval_module("transforms_normalize")
_rbe_transforms = refs.roboeval_module("transforms")
_checkpoints = refs.roboeval_module("training.checkpoints")
_weight_loaders = refs.roboeval_module("training.weight_loaders")

logger = logging.getLogger(__name__)

# Keys passed from the dataset / server sample to the model besides state / images / actions, and the model
# outputs returned to the rollout worker besides the actions (RoboEval: policies/roboeval_policy.py).
PASSTHROUGH_KEYS = roboeval_policy.PASSTHROUGH_KEYS
OUTPUT_KEYS = roboeval_policy.OUTPUT_KEYS

# Inference settings a rollout may override per request (RoboEval: serve_policy.PER_REQUEST_OVERRIDES; the towel's
# cameras replace the front / external ones and there are no velocities to hide).
PER_REQUEST_OVERRIDES = (
    "num_steps", "noise_temperature", "time_threshold_inpaint", "cfg_scale", "inpaint_snap", "inpaint_pin_alpha",
    "inpaint_correction_step_cap", "correlation_beta", "num_candidates",
    "hide_top", "hide_left", "hide_right", "time_warp", "rank_full",
)
# The three PiModifiedPolicy reads unconditionally: the server always sends them (its defaults + the request's).
REQUIRED_OVERRIDES = ("time_threshold_inpaint", "noise_temperature", "cfg_scale")
# Correlated-noise shrinkage values a request can choose (correlation_beta snaps to the nearest).
BETA_GRID = tuple(round(0.1 * i, 1) for i in range(10))


def _parse_image(image) -> np.ndarray:
    """uint8 [H, W, C]: LeRobot stores float [0, 1] CHW, the stores and the simulator give uint8 HWC."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).round().clip(0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    return np.ascontiguousarray(image, np.uint8)


@dataclasses.dataclass(frozen=True)
class TowelInputs(roboeval_policy.RoboEvalInputs):
    """dataset / simulator sample -> model inputs (an allowlist: any other key is dropped)."""

    image_keys: tuple[str, ...] = C.IMAGE_KEYS

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (C.STATE_DIM,):
            raise ValueError(f"observation/state has shape {state.shape}, expected ({C.STATE_DIM},)")
        inputs = {
            "state": state,
            "image": {k: _parse_image(data[f"observation/{k}"]) for k in self.image_keys},
            "image_mask": {k: np.True_ for k in self.image_keys},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], np.float32)
        for key in PASSTHROUGH_KEYS:
            if key in data:
                inputs[key] = data[key]
        return inputs


@dataclasses.dataclass(frozen=True)
class TowelOutputs(roboeval_policy.RoboEvalOutputs):
    """Model outputs -> the joint-target chunk + the value / Q head predictions (RoboEval: OUTPUT_KEYS)."""


class TowelPolicy(PiModifiedPolicy):
    """PiModifiedPolicy for the towel model: the same batched, per-request-parameter sampling, with the chunk /
    action dimensions and the hideable cameras read from the model config instead of RoboEval's module constants.
    Inpainting anchors are absolute joint targets (the unexecuted tail of the previous chunk)."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self._horizon = int(model.config.action_horizon)
        self._action_dim = int(model.config.action_dim)
        self.hideable = tuple(k.removesuffix("_rgb") for k in model.config.image_keys)
        # per-request correlated-noise shrinkage (RoboEval's server sets this on the policy): needs
        # model.load_correlation_matrix() first
        self.beta_tables = model.precompute_beta_grid(BETA_GRID)

    def transform_one(self, obs: dict, initial_actions: np.ndarray | None, overrides: dict | None) -> dict:
        """Per-request CPU part of a batch: input transforms, inpainting anchors -> mask format, inference params."""
        horizon, dim = self._horizon, self._action_dim
        overrides = overrides or {}
        inp = jax.tree.map(lambda x: x, obs)
        inp = self._input_transform(inp)
        mcfg = self._model.config

        def ov(key, default):
            v = overrides.get(key)
            return default if v is None else v

        out = {
            "inp": inp,
            "tti": float(overrides["time_threshold_inpaint"]),
            "noise_temp": float(overrides["noise_temperature"]),
            "cfg_scale": float(overrides["cfg_scale"]),
            "num_steps": int(ov("num_steps", self._sample_kwargs["num_steps"])),
            # inpaint_snap = hard pin of the anchors (alpha 1); otherwise the soft-pin fraction
            "pin_alpha": 1.0 if int(ov("inpaint_snap", 0)) else float(ov("inpaint_pin_alpha", mcfg.inpaint_pin_alpha)),
            "step_cap": float(ov("inpaint_correction_step_cap", mcfg.inpaint_correction_step_cap)),
            "corr_beta": float(ov("correlation_beta", mcfg.correlation_beta)),
            # best-of-k among the server's candidates (ranked by the Q head), selected after the call
            "num_candidates": int(ov("num_candidates", 1)),
            "hide_velocity": False,  # the towel state carries no velocities
            "hide_cameras": tuple(c for c in self.hideable if int(ov(f"hide_{c}", 0))),
            "time_warp": float(ov("time_warp", 1.0)),  # flow time grid t_i = u_i^p
        }
        if initial_actions is not None:
            # anchors are absolute joint targets: through the same input transforms as the training actions
            ia = np.asarray(initial_actions, np.float32)
            training_obs = {k: v for k, v in obs.items() if k.startswith("observation/") or k == "task_id"}
            transformed = self._input_transform({**training_obs, "actions": ia.copy()})
            norm_ia = np.asarray(transformed["actions"], np.float32)
            clip = mcfg.inpaint_anchor_clip
            if clip:
                norm_ia = np.clip(norm_ia, -clip, clip)
            n = min(norm_ia.shape[0], horizon)
            padded = np.zeros((horizon, dim), np.float32)
            padded[:n, :dim] = norm_ia[:n, :dim]
            mask = np.zeros(horizon * dim, np.float32)
            for t in range(n):
                mask[t * dim: (t + 1) * dim] = 1.0
            out.update(inpaint_target=padded, inpaint_mask=mask, inpaint_length=n)
        else:
            out.update(inpaint_target=np.zeros((horizon, dim), np.float32),
                       inpaint_mask=np.zeros(horizon * dim, np.float32), inpaint_length=0)
        return out

    def infer_request(self, obs: dict, *, initial_actions: np.ndarray | None = None, overrides: dict | None = None,
                      num_candidates: int | None = None, rank_coef: np.ndarray | None = None) -> dict:
        """One simulator request -> TowelOutputs dict (+ "best_of_n" when k > 1 candidates were ranked).

        `num_candidates` (>= the request's own k) flow samples share one prefix pass; the best of the request's first
        k by the WM-flow Q head is returned: by its Δsuccess, or with `rank_coef` the score-weighted Q - V residual
        when the request sets rank_full (RoboEval: serve_policy.BatchedPolicy._finish / _select)."""
        overrides = dict(overrides or {})
        for key in REQUIRED_OVERRIDES:
            if key not in overrides:
                raise KeyError(f"inference overrides lack {key!r} (merge the server defaults first)")
        k = int(overrides.get("num_candidates") or 1)
        n = max(1, int(num_candidates or k), k)
        outs = self.infer_batched([obs], [initial_actions], [overrides], num_candidates=n)
        best, bon = select_candidate(outs, k, rank_coef if overrides.get("rank_full") else None)
        return {**best, "best_of_n": bon} if bon else best


def merge_overrides(defaults: dict, overrides: dict | None) -> dict:
    """Server defaults + the request's values, checked against the towel's per-request space."""
    ov = {k: v for k, v in (defaults or {}).items() if v is not None}
    ov.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = sorted(set(ov) - set(PER_REQUEST_OVERRIDES))
    if unknown:
        raise ValueError(f"not per-request inference settings: {unknown}")
    for key in REQUIRED_OVERRIDES:
        if key not in ov:
            raise KeyError(f"inference settings lack {key!r}")
    return ov


def rank_coefficients(score_weights_json: pathlib.Path | str | None, ref: dict[str, float]) -> np.ndarray | None:
    """[17] weights of the WM-flow Q - V residual [Δsucc, Δstage x 5, Δtogo x 11] giving the change of the
    score-weighted value under the current score weights g (the export's score_weights.json; RoboEval:
    serve_policy.rank_coefficients). None without the file: rank_full then ranks candidates by Δsuccess."""
    import json

    if not score_weights_json or not pathlib.Path(score_weights_json).exists():
        return None
    g = np.asarray(json.loads(pathlib.Path(score_weights_json).read_text())["g"], np.float64)
    j = ts.STAGE_COUNT[C.FAMILY]
    c = np.zeros(ts.WM_VECTOR_DIM)
    c[0] = g[ts.MI["success"]] + 0.3
    c[1:1 + j] = g[ts.MI["tp"]] / j
    c[1 + ts.MAX_STAGES:] = np.array([g[ts.MI[k]] for k in ts.TOGO_METRIC]) * ts.togo_scale(ref)
    return c


def select_candidate(cands: list[dict], k: int, coef: np.ndarray | None = None) -> tuple[dict, dict]:
    """Best of the first k candidates by the WM-flow Q head: its Δsuccess (wm_flow_resid[0]), or with `coef` the
    score-weighted Q - V residual (RoboEval: serve_policy.BatchedPolicy._select)."""
    k = max(1, min(int(k), len(cands)))
    if k == 1 or "wm_flow_resid" not in cands[0]:
        return cands[0], {}
    resid = [np.ravel(np.asarray(c["wm_flow_resid"], np.float32)) for c in cands[:k]]
    if coef is None:
        scores = [float(r[0]) for r in resid]
    else:
        scores = [float(r @ coef) for r in resid]
    best = int(np.argmax(scores))
    return cands[best], {"k": k, "chosen": best, "scores": np.asarray(scores, np.float32)}


def _policy_transforms(train_config, norm_stats: dict, *, training: bool) -> tuple[list, list]:
    """The policy's input / output transforms from the config's data config (as in training; at inference the
    FAST tokenisation, a training-only target, is dropped)."""
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    model_inputs = list(data_config.model_transforms.inputs)
    if not training:
        model_inputs = [t for t in model_inputs if not isinstance(t, _rbe_transforms.TokenizeFASTActions)]
    return (
        [*data_config.data_transforms.inputs, _normalize.Normalize(norm_stats), *model_inputs],
        [*data_config.model_transforms.outputs, _normalize.Unnormalize(norm_stats), *data_config.data_transforms.outputs],
    )


def create_trained_policy(
    train_config,
    checkpoint_dir: pathlib.Path | str,
    *,
    sample_kwargs: dict[str, Any] | None = None,
) -> TowelPolicy:
    """TowelPolicy from `<checkpoint_dir>/params` (+ `assets/<asset_id>/norm_stats.json`), bf16 like the reference's
    policy server (RoboEval: policies/policy_config.create_trained_policy)."""
    checkpoint_dir = pathlib.Path(download.maybe_download(str(checkpoint_dir)))
    loaded_params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    model = train_config.model.load(loaded_params)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    norm_stats = load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
    model.load_correlation_matrix(norm_stats)
    logger.info("Loaded correlation matrix for inference")
    inputs, outputs = _policy_transforms(train_config, norm_stats, training=False)
    return TowelPolicy(model, transforms=inputs, output_transforms=outputs, sample_kwargs=sample_kwargs)


def load_norm_stats(assets_dir, asset_id: str | None):
    if asset_id is None:
        raise ValueError("Asset id is required to load norm stats.")
    norm_stats = _checkpoints.load_norm_stats(assets_dir, asset_id)
    if norm_stats is None:
        raise ValueError(f"no norm stats in {assets_dir}/{asset_id} (scripts/prepare_assets.py)")
    return norm_stats


@dataclasses.dataclass(frozen=True)
class TowelWeightLoader(_weight_loaders.PiModifiedWeightLoader):
    """PiModifiedWeightLoader that restores the checkpoint onto the CPU in bf16.

    The reference restores with orbax's default placement and the stored dtype: the pi0.5 base lands on the first
    accelerator as 12.4 GB of float32 before it is adapted -- fine on the H200 / B300 it was written for, out of
    memory on a 16 GB card. Everything after the restore is the reference's: the same tree handling and
    `weight_loaders._adapt_pi05` (/14 -> /16 vision stem, action projections cut to the model's dims, 1-row vocab
    dummy), cast to the dtype of the model's param tree it is given."""

    def load(self, params):
        import flax.traverse_util
        import orbax.checkpoint as ocp

        cpu = jax.devices("cpu")[0]
        with ocp.PyTreeCheckpointer() as ckptr:
            path = download.maybe_download(self.params_path)
            metadata = ckptr.metadata(path)
            if hasattr(metadata, "item_metadata"):  # orbax >= 0.11: StepMetadata wrapping the tree metadata
                metadata = metadata.item_metadata.tree
            item = {"params": metadata["params"]}
            restored = ckptr.restore(path, ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(
                    sharding=jax.sharding.SingleDeviceSharding(cpu), dtype=jnp.bfloat16), item),
            ))
        flat_loaded = flax.traverse_util.flatten_dict(restored["params"])
        if all(kp[-1] == "value" for kp in flat_loaded if len(kp) >= 2):  # nnx.State layout (PiModified saves)
            flat_loaded = {kp[:-1]: v for kp, v in flat_loaded.items() if len(kp) >= 2}
        flat_loaded = {"/".join(map(str, k)): v for k, v in flat_loaded.items()}
        flat_ref = {k: v for k, v in flax.traverse_util.flatten_dict(params, sep="/").items()
                    if k.split("/")[0] not in _weight_loaders.INTERMEDIATES}

        def _as(leaf, target):  # bf16 leaves are no numpy arrays: convert through jax
            return jnp.asarray(leaf).astype(target)

        if any(k.split("/")[0] not in _weight_loaders.PI05_MODULES for k in flat_loaded):
            # a PiModified checkpoint: every param of the current tree must be present with its shape
            missing = sorted(k for k in flat_ref if k not in flat_loaded)
            wrong = sorted(k for k in flat_ref if k in flat_loaded and tuple(np.shape(flat_loaded[k])) != tuple(flat_ref[k].shape))
            if missing or wrong:
                raise ValueError(f"{self.params_path} is not a checkpoint of this model: {len(missing)} params missing "
                                 f"(e.g. {missing[:5]}), {len(wrong)} with another shape (e.g. {wrong[:5]})")
            logger.info("Loading a PiModified checkpoint (%d params)", len(flat_ref))
            return flax.traverse_util.unflatten_dict({k: _as(flat_loaded[k], flat_ref[k].dtype) for k in flat_ref}, sep="/")
        logger.info("Loading the pi0.5 base checkpoint (PiModified-only modules keep their init)")
        result = {}
        for k, ref in flat_ref.items():
            if k.split("/")[0] not in _weight_loaders.PI05_MODULES:
                continue
            if k not in flat_loaded:
                raise ValueError(f"checkpoint {self.params_path} has no '{k}'")
            # the reference adapts numpy float32 leaves; the result goes straight to the caller's dtype, so only
            # one leaf is float32 at a time (a float32 tree of the whole checkpoint would not fit next to the init)
            v = _weight_loaders._adapt_pi05(k, np.asarray(flat_loaded[k], np.float32), tuple(ref.shape), np.float32)
            if v is not None:
                result[k] = v if v.dtype == ref.dtype else _as(v, ref.dtype)
        logger.info("Modules at their fresh init: %s", sorted({k.split("/")[0] for k in flat_ref if k not in result}))
        return flax.traverse_util.unflatten_dict(result, sep="/")


def fresh_run_model(train_config, params_path: str | None = None):
    """The model of a fresh run: `config.model`'s init, with the config's weight loader (the pi0.5 base, adapted by
    RoboEvalSolution's PiModifiedWeightLoader: /14 -> /16 vision stem, action projections cut to 12 dims) replacing
    what it provides; the value / Q heads and the conditioning embeddings stay at their init. Params in bf16, as a
    checkpoint is served with. What training starts from -- and all there is before the first checkpoint.

    Evaluated on the CPU (needs ~20 GB of RAM while the float32 init and the checkpoint coexist)."""
    loader = train_config.weight_loader if params_path is None else dataclasses.replace(train_config.weight_loader, params_path=params_path)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        shape = jax.eval_shape(lambda rng: nnx.state(train_config.model.create(rng)).to_pure_dict(), jax.random.key(0))
        shape = jax.tree.map(lambda s: jax.ShapeDtypeStruct(s.shape, jnp.bfloat16), shape)  # no upcast to float32
        partial = loader.load(shape)
        graphdef, state = nnx.split(train_config.model.create(jax.random.key(1)))
        state.replace_by_pure_dict(partial)
        del partial
        state.replace_by_pure_dict(jax.tree.map(lambda x: jnp.asarray(x, jnp.bfloat16), state.to_pure_dict()))
    return nnx.merge(graphdef, state)


def create_base_policy(train_config, assets_dir, *, params_path: str | None = None,
                       sample_kwargs: dict[str, Any] | None = None) -> TowelPolicy:
    """A policy at a fresh run's init (pi0.5 base + untrained heads) with the assets' norm stats: for smoke tests of
    the model / serving path before any checkpoint exists. Its actions are not a trained towel policy."""
    norm_stats = load_norm_stats(assets_dir, train_config.data.assets.asset_id or train_config.data.repo_id)
    model = fresh_run_model(train_config, params_path)
    # one transfer to the accelerator: module_jit would otherwise copy the params there on every call
    model = jax.device_put(model, jax.devices()[0])
    model.load_correlation_matrix(norm_stats)
    inputs, outputs = _policy_transforms(train_config, norm_stats, training=False)
    return TowelPolicy(model, transforms=inputs, output_transforms=outputs, sample_kwargs=sample_kwargs)
