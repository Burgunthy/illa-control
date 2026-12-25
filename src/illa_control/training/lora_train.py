"""LoRA fine-tuning of the towel policy within 16 GB (Config A: openpi / JAX).

openpi's LoRA lives in the model: with the `gemma_2b_lora` / `gemma_300m_lora` variants, every attention and
feed-forward weight of the VLM and of the action expert gets a rank-16 / rank-32 adapter next to it (openpi
models/lora.py, models/gemma.py). 50 M adapter parameters for the towel model; the other 2.80 B stay where they are.
Besides the adapters, what RoboEval added to pi0.5 is trained too (20.7 M parameters: the value / Q heads, the
advantage and task tokens, the camera and state projections, the FAST head): they start from a random init, and
with only the adapters trained the FAST loss stays at its 8.0 of a random head and the Q heads never learn to rank
chunks. This module builds the training state and the step the way openpi's own scripts/train.py does, which the
RoboEval trainer dropped:

* frozen parameters in bfloat16 (openpi train.py:104, `nnx_utils.state_map(params, freeze_filter, ...)`),
* no EMA on the device (`ema_decay=None`, openpi train.py:113 and :169),
* optimizer state for the trainable parameters only (`tx.init(params.filter(trainable_filter))`, openpi train.py:111),
* gradient accumulation: `optax.MultiSteps` over micro-batches, all inside one jitted step.

RoboEval's loss is kept as it is (the flow-matching loss with its value / Q head terms, scripts/train.py
train_step.loss_fn). Activation checkpointing is already unconditional in the model (gemma.py:359, siglip.py:127).

Nothing here is used by inference, scoring or recovery: a trained run is exported by `export_merged()`, which folds
the adapters into the base weights, so the existing policy server loads it like any other checkpoint.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
from collections.abc import Callable
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax

import openpi.models.gemma as _gemma
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.utils as _training_utils

from illa_control import refs

_roboeval_config = refs.roboeval_module("training.config")
_loss_weights = refs.roboeval_module("training.loss_weights")
_param_groups = refs.roboeval_module("training.param_groups")

logger = logging.getLogger("illa.lora")

# openpi's own filters (models/pi0_config.py get_freeze_filter): everything under the LLM, and the action expert.
# PathRegex is a full match on the "/"-joined path, so every pattern spans the whole path.
_LLM = nnx_utils.PathRegex(".*llm.*")
_EXPERT = nnx_utils.PathRegex(".*llm.*_1.*")
_LORA = nnx_utils.PathRegex(".*lora.*")
_EXPERT_PROJ = nnx_utils.PathRegex(r"(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)/.*")
# The modules of the towel model that come from the pi0.5 base checkpoint (weight_loaders.PI05_MODULES); everything
# else starts from a random init.
_PI05_MODULES = tuple(refs.roboeval_module("training.weight_loaders").PI05_MODULES)

VLM_VARIANT, VLM_LORA = "gemma_2b", "gemma_2b_lora"
EXPERT_VARIANT, EXPERT_LORA = "gemma_300m", "gemma_300m_lora"

GRAD_GROUPS = ("vlm_lora", "expert_lora", "expert_full", "fresh", "other")


@dataclasses.dataclass(frozen=True)
class FreshModules:
    """The parameters RoboEval added to pi0.5: every top-level module the base checkpoint does not provide and that
    is not an adapter (heads, token embeddings, camera / state projections, FAST head, kv_transform)."""

    def __call__(self, path, x) -> bool:
        return str(path[0]) not in _PI05_MODULES and "lora" not in str(path[-1])


_FRESH = FreshModules()


@dataclasses.dataclass(frozen=True)
class LoRASpec:
    """What is trained and how (the memory knobs of the 16 GB check)."""

    micro_batch: int = 2  # samples per forward / backward
    accum_steps: int = 8  # micro-batches per weight update (optax.MultiSteps)
    lora_vlm: bool = True  # adapters on the VLM (needed later: the advantage token's CFG runs through the VLM)
    lora_expert: bool = True  # adapters on the action expert
    fresh_modules: bool = True  # RoboEval's new modules (20.7 M parameters) at their random init
    expert_full: bool = False  # the action expert fully fine-tuned instead of / besides its adapters
    optimizer: str = "adamw"  # "adamw" (RoboEval's AdamWWithAuxDecay) | "adafactor"

    @property
    def batch_size(self) -> int:
        """Samples per weight update."""
        return self.micro_batch * self.accum_steps

    def describe(self) -> str:
        parts = []
        if self.lora_vlm or self.lora_expert:
            which = "+".join(n for n, on in (("VLM", self.lora_vlm), ("ActionExpert", self.lora_expert)) if on)
            parts.append(f"{which} LoRA")
        if self.fresh_modules:
            parts.append("new modules")
        if self.expert_full:
            parts.append("ActionExpert full FT")
        return " + ".join(parts) or "nothing trainable"


@dataclasses.dataclass(frozen=True)
class LoRAModel:
    """The policy config with adapters, and which of its parameters are trained."""

    config: Any  # the TrainConfig whose `model` is the adapter variant of pi05_towel
    trainable: Any  # nnx filter
    trainable_params: int
    trainable_bytes: int
    frozen_bytes: int
    lora_params: int
    fresh_init_params: int = 0  # what the pi0.5 base does not provide: RoboEval's heads, token embeddings, ...
    frozen_fresh_params: int = 0  # ... of those, the ones left at their random init (not trained)

    @property
    def freeze(self) -> Any:
        return nnx.All(nnx.Param, nnx.Not(self.trainable))


def lora_model_config(base_model_config, spec: LoRASpec):
    """pi05_towel's PiModifiedConfig with the adapter variants (everything else as pi05_towel: the merged export
    is served with the plain `pi05_towel` config)."""
    return dataclasses.replace(
        base_model_config,
        paligemma_variant=VLM_LORA if spec.lora_vlm else VLM_VARIANT,
        action_expert_variant=EXPERT_LORA if spec.lora_expert else EXPERT_VARIANT,
    )


def trainable_filter(spec: LoRASpec):
    """The trained parameters: the adapters, with `fresh_modules` everything RoboEval added to pi0.5, and with
    `expert_full` the whole action expert."""
    parts = []
    if spec.lora_vlm and spec.lora_expert:
        parts.append(_LORA)
    elif spec.lora_vlm:
        parts.append(nnx.All(_LORA, nnx.Not(_EXPERT)))
    elif spec.lora_expert:
        parts.append(nnx.All(_LORA, _EXPERT))
    if spec.fresh_modules:
        parts.append(_FRESH)
    if spec.expert_full:
        parts += [_EXPERT, _EXPERT_PROJ]
    return nnx.All(nnx.Param, nnx.Any(*parts)) if parts else nnx.Nothing


_EXPERT_PROJ_PREFIXES = ("action_in_proj/", "action_out_proj/", "time_mlp_in/", "time_mlp_out/")


def is_expert_path(path: str) -> bool:
    """An action-expert parameter: the `_1` modules under the LLM, or the action / time projections."""
    if path.startswith("PaliGemma/llm/"):
        return "_1" in path[len("PaliGemma/llm/"):]
    return path.startswith(_EXPERT_PROJ_PREFIXES)


def is_fresh_path(path: str) -> bool:
    """A parameter of a module the pi0.5 base does not provide and that is not an adapter."""
    return path.split("/")[0] not in _PI05_MODULES and "lora" not in path


def grad_group(path: str) -> str:
    """vlm_lora | expert_lora | expert_full | fresh | other"""
    if "lora" in path:
        return "expert_lora" if is_expert_path(path) else "vlm_lora"
    if is_expert_path(path):
        return "expert_full"
    return "fresh" if is_fresh_path(path) else "other"


def grad_norms(grads) -> dict[str, jax.Array]:
    """Global gradient norm per group (0 where the group has no parameters)."""
    groups: dict[str, list] = {}
    for kp, g in jax.tree_util.tree_flatten_with_path(grads)[0]:
        if g is not None:
            groups.setdefault(grad_group(_param_groups.path_string(kp)), []).append(g)
    return {f"grad_norm_{name}": optax.global_norm(groups[name]) if groups.get(name) else jnp.zeros((), jnp.float32)
            for name in GRAD_GROUPS}


def build_lora_model(config, spec: LoRASpec) -> LoRAModel:
    """Count the parameters of the adapter model (abstract: nothing is allocated)."""
    model_config = lora_model_config(config.model, spec)
    trainable = trainable_filter(spec)
    _, state = nnx.split(nnx.eval_shape(model_config.create, jax.random.key(0)))
    # parameters only (the state also holds norm-stat Intermediates, which are never trained)
    n = {"/".join(map(str, kp)): int(np.prod(x.value.shape))
         for kp, x in state.filter(nnx.Param).flat_state()}
    trained = {k: _is_trained(k, spec) for k in n}
    fresh = {k: c for k, c in n.items() if is_fresh_path(k)}
    return LoRAModel(
        config=dataclasses.replace(config, model=model_config),
        trainable=trainable,
        trainable_params=sum(c for k, c in n.items() if trained[k]),
        trainable_bytes=sum(c for k, c in n.items() if trained[k]) * 4,  # float32
        frozen_bytes=sum(c for k, c in n.items() if not trained[k]) * 2,  # bfloat16
        lora_params=sum(c for k, c in n.items() if "lora" in k),
        fresh_init_params=sum(fresh.values()),
        frozen_fresh_params=sum(c for k, c in fresh.items() if not trained[k]),
    )


def _is_trained(path: str, spec: LoRASpec) -> bool:
    if "lora" in path:
        return spec.lora_expert if is_expert_path(path) else spec.lora_vlm
    if is_expert_path(path):
        return bool(spec.expert_full)
    return bool(spec.fresh_modules and is_fresh_path(path))


def build_optimizer(config, spec: LoRASpec, every_k: int) -> optax.GradientTransformation:
    """RoboEval's optimizer (AdamWWithAuxDecay with the per-group LR multipliers), or Adafactor, wrapped in
    `optax.MultiSteps(every_k)`: `update` is called once per micro-batch, the parameters move every `every_k` calls."""
    lr = config.lr_schedule.create()
    mask = _roboeval_config.aux_head_weight_decay_mask
    opt = config.optimizer
    if spec.optimizer == "adamw":
        base = opt.create(lr, weight_decay_mask=mask)
    elif spec.optimizer == "adafactor":
        # factored second moments instead of AdamW's: one momentum instead of two moments per parameter
        # (no aux-head weight decay here: optax.adafactor scales its own update by the learning rate)
        base = optax.chain(optax.clip_by_global_norm(opt.clip_gradient_norm),
                           optax.adafactor(learning_rate=lr, momentum=opt.b1))
    else:
        raise ValueError(f"unknown optimizer {spec.optimizer!r}")
    multi = optax.MultiSteps(_param_groups.with_lr_multipliers(base, config.lr_multipliers), every_k_schedule=every_k)
    # TrainState.tx is typed as a plain GradientTransformation; MultiSteps is the extra-args flavour
    return optax.GradientTransformation(
        multi.init, lambda updates, state, params=None, **extra: multi.update(updates, state, params, **extra))


def _state_map(state: nnx.State, filter_: nnx.filterlib.Filter, fn) -> nnx.State:
    """Every variable of `state` that matches `filter_` through `fn`.

    This is openpi's `nnx_utils.state_map` (frozen parameters -> bfloat16, train.py:104), restated: that one puts
    the variables themselves into a set, which flax 0.12 no longer allows (the reference's stack never calls it)."""
    keys = {key for key, _ in state.filter(filter_).flat_state()}
    return state.map(lambda key, value: fn(value) if key in keys else value)


def init_train_state(config, spec: LoRASpec, init_rng, *, norm_stats: dict) -> tuple[_training_utils.TrainState, LoRAModel]:
    """The training state of a fresh LoRA run, built on the CPU: the adapter model with the pi0.5 base in its
    frozen (bfloat16) parameters, the trainable parameters in float32 at their init, optimizer state for the
    trainable parameters only, no EMA. Move it to the accelerator with `jax.device_put`."""
    lora = build_lora_model(config, spec)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        rng, model_rng = jax.random.split(init_rng)
        model = lora.config.model.create(model_rng)
        graphdef, state = nnx.split(model)
        del model  # the float32 init (11 GB) is not needed once split
        # frozen parameters -> bfloat16 (openpi train.py:104); trainable ones stay float32
        state = _state_map(state, lora.freeze, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        # the pi0.5 base into every parameter it provides -- frozen or trainable (an action expert that is being
        # fine-tuned must also start from the base) -- straight in each parameter's dtype; adapters keep their init
        flat = traverse_util.flatten_dict(state.to_pure_dict())
        abstract = traverse_util.unflatten_dict({
            k: jax.ShapeDtypeStruct(v.shape, v.dtype if _is_trained("/".join(map(str, k)), spec) else jnp.bfloat16)
            for k, v in flat.items() if "lora" not in k[-1]})
        state.replace_by_pure_dict(config.weight_loader.load(abstract))
        # the norm-stat-derived state of the flow loss and noise (also sets the module globals the training
        # loss reads: pi_modified._sigma_raw / _noise_scale)
        model = nnx.merge(graphdef, state)
        model.load_correlation_matrix(norm_stats)
        graphdef, state = nnx.split(model)
        del model
        tx = build_optimizer(lora.config, spec, spec.accum_steps)
        train_state = _training_utils.TrainState(
            step=0,
            params=state,
            model_def=graphdef,
            tx=tx,
            opt_state=tx.init(state.filter(lora.trainable)),  # trainable parameters only (openpi train.py:111)
            ema_decay=None,
            ema_params=None,  # nothing on the device (openpi train.py:113)
        )
    return train_state, lora


# ── the step ──────────────────────────────────────────────────────────────────────────────────────────────────────
def accumulated_update(loss_fn, grad_info, model_def, params, trainable, tx, opt_state, batch_mb, rngs):
    """One weight update from the micro-batches `batch_mb` (every leaf with a leading axis of length k = len(rngs))
    through `tx` = optax.MultiSteps(k): `tx.update` once per micro-batch, the parameters move on the last.

    loss_fn(model, rng, *batch) -> (scalar loss, dict of scalars); grad_info(grads) -> dict of scalars.
    Returns (new trainable parameters, new optimizer state, per-micro-batch losses [k], per-micro-batch info)."""
    params_t = params.filter(trainable)
    k = int(rngs.shape[0])
    is_last = jnp.arange(k) == k - 1
    zeros = jax.tree.map(jnp.zeros_like, params_t)

    def micro(carry, xs):
        # the parameters ride in the carry: inside the scan's trace they are its own tracers, which is what
        # nnx.merge needs (a module merged from an outer trace level is rejected)
        opt_state, last, params_c = carry
        mb, rng, last_flag = xs
        model = nnx.merge(model_def, params_c)
        model.train()
        (loss, info), grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable), has_aux=True)(
            model, rng, *mb)
        grads = jax.tree.map(lambda g, p: g if g is not None else jnp.zeros_like(p), grads, params_t)
        updates, opt_state = tx.update(grads, opt_state, params_t)
        # MultiSteps returns zeros until the last micro-batch: carry that one's update out (never stack k of them)
        last = jax.tree.map(lambda u, l: jnp.where(last_flag, u, l), updates, last)
        return (opt_state, last, params_c), (loss, {**info, **grad_info(grads)})

    (opt_state, last, _), (losses, infos) = jax.lax.scan(
        micro, (opt_state, zeros, params), (batch_mb, rngs, is_last))
    return optax.apply_updates(params_t, last), opt_state, losses, infos


def make_loss_fn(config: Callable[[], Any]):
    """RoboEval's training loss on a (model, rng, observation, actions): the flow-matching action loss + FAST loss
    of PiModified.compute_detailed_loss, plus the value / Q head losses, importance-weighted and task-balanced
    (scripts/train.py train_step.loss_fn). Returns (total, {policy, action, fast, aux losses})."""
    model_cfg = config().model
    num_flow_samples = config().num_flow_samples

    def loss_fn(model, rng, observation, actions):
        losses = model.compute_detailed_loss(rng, observation, actions, num_flow_samples=num_flow_samples)
        policy_loss = jnp.mean(losses["total_loss"])  # action flow loss + FAST, per sample averaged
        is_w, gt_id = observation.is_weight, observation.task_id

        def aux(key, valid, weights, scale):
            return scale * _loss_weights.type_balanced_weighted_mean(losses[key], weights, valid, gt_id)

        wm_t_valid = losses["_wm_flow_t_valid_per_sample"]
        total = policy_loss
        total = total + aux("success_loss", jnp.isfinite(observation.success_target), is_w, model_cfg.success_loss_weight)
        total = total + aux("completion_loss", jnp.isfinite(observation.completion_target),
                            is_w * observation.completion_weight_scale, model_cfg.completion_loss_weight)
        total = total + aux("stage_loss", observation.stage_mask.any(axis=-1), is_w, model_cfg.stage_loss_weight)
        total = total + aux("togo_loss", observation.togo_mask.any(axis=-1), is_w, model_cfg.togo_loss_weight)
        total = total + aux("wm_fast_success_loss", jnp.isfinite(observation.success_future_target), is_w,
                            model_cfg.wm_fast_success_loss_weight)
        total = total + aux("wm_fast_completion_loss", jnp.isfinite(observation.completion_future_target), is_w,
                            model_cfg.wm_fast_completion_loss_weight)
        total = total + aux("wm_fast_togo_loss", observation.togo_future_mask.any(axis=-1), is_w,
                            model_cfg.wm_fast_togo_loss_weight)
        total = total + aux("wm_flow_vector_loss", observation.wm_vector_mask.any(axis=-1) & wm_t_valid, is_w,
                            model_cfg.wm_flow_vector_loss_weight)
        total = total + aux("wm_flow_success_loss", observation.wm_vector_mask[:, 0] & wm_t_valid, is_w,
                            model_cfg.wm_flow_success_loss_weight)
        total = total + aux("wm_flow_completion_loss", jnp.isfinite(observation.completion_future_target) & wm_t_valid,
                            is_w, model_cfg.wm_flow_completion_loss_weight)
        return total, {"policy_loss": policy_loss, "action_loss": jnp.mean(losses["action_loss"]),
                       "fast_loss": jnp.mean(losses["fast_loss"]), "aux_loss": total - policy_loss}

    return loss_fn


def make_train_step(config, spec: LoRASpec):
    """train_step(rng, state, batch) -> (state, info): one weight update on the `spec.batch_size` samples of
    `batch`, in `spec.accum_steps` micro-batches of `spec.micro_batch`."""
    trainable = trainable_filter(spec)
    loss_fn = make_loss_fn(lambda: config)
    k, m = spec.accum_steps, spec.micro_batch

    def train_step(rng, state, batch):
        observation, actions = batch
        if actions.shape[0] != k * m:
            raise ValueError(f"batch of {actions.shape[0]} samples, but {k} micro-batches of {m}")
        obs_mb = jax.tree.map(lambda x: x.reshape((k, m, *x.shape[1:])), observation)
        act_mb = actions.reshape((k, m, *actions.shape[1:]))
        rngs = jax.random.split(jax.random.fold_in(rng, state.step), k)
        params_t = state.params.filter(trainable)
        new_t, opt_state, losses, infos = accumulated_update(
            loss_fn, grad_norms, state.model_def, state.params, trainable, state.tx, state.opt_state,
            (obs_mb, act_mb), rngs)
        # A non-finite loss or gradient skips the update (RoboEval): the parameters and the optimizer state stay.
        finite = jnp.isfinite(losses).all()
        for name in GRAD_GROUPS:
            finite = finite & jnp.isfinite(infos[f"grad_norm_{name}"]).all()
        new_t = jax.tree.map(lambda n, o: jnp.where(finite, n, o), new_t, params_t)
        opt_state = jax.tree.map(lambda n, o: jnp.where(finite, n, o), opt_state, state.opt_state)
        model = nnx.merge(state.model_def, state.params)
        nnx.update(model, new_t)
        info = jax.tree.map(jnp.mean, infos)
        info["loss"] = jnp.mean(losses)
        info["nonfinite_step"] = (~finite).astype(jnp.float32)
        return dataclasses.replace(state, step=state.step + 1, params=nnx.state(model), opt_state=opt_state), info

    return train_step


# ── checkpoints ────────────────────────────────────────────────────────────────────────────────────────────────────
def without_empty_arrays(tree) -> dict:
    """The parameter tree as a plain dict, minus any zero-size leaf (a guard: pi05_towel has none, and orbax
    cannot write empty arrays -- an empty `velocity_continuous_proj` kernel is what `state_velocity_dims = (12, 12)`
    would build)."""
    return traverse_util.unflatten_dict({k: v for k, v in _flat(tree).items() if int(np.prod(v.shape)) > 0})


def save_checkpoint(manager, state: _training_utils.TrainState, data_loader, step: int) -> None:
    """The reference layout (<step>/{assets, train_state, params}) with openpi's no-EMA split (training/
    checkpoints.py:149): `params` holds the parameters, `train_state` the optimizer state and the step."""
    from etils import epath

    from roboeval_solution.shared import normalize as _normalize

    def save_assets(directory: epath.Path):
        data_config = data_loader.data_config()
        if data_config.norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, data_config.norm_stats)
        ckpt = epath.Path(manager.directory).parts
        base = epath.Path(*(ckpt[:ckpt.index("checkpoints")] + ("assets",) + ckpt[ckpt.index("checkpoints") + 1:]))
        fast = base / data_config.asset_id / "fast_tokenizer"
        if fast.exists():
            shutil.copytree(fast, directory / data_config.asset_id / "fast_tokenizer", dirs_exist_ok=True)

    with at.disable_typechecking():
        train_state = dataclasses.replace(state, params={})
    manager.save(step, {"assets": save_assets, "train_state": train_state,
                        "params": {"params": without_empty_arrays(state.params)}})
    manager.wait_until_finished()
    logger.info("saved checkpoint step %d to %s", step, manager.directory / str(step))


def lora_scaling(path: str, model_config) -> float:
    """alpha / rank of the Einsum adapter at `path` (the feed-forward adapters are not scaled). 1.0 for both of
    openpi's variants (16 / 16 and 32 / 32)."""
    variant = model_config.action_expert_variant if is_expert_path(path) else model_config.paligemma_variant
    return _gemma.get_config(variant).lora_configs.get("attn", _gemma.lora.LoRAConfig(rank=1)).scaling_value


# (base weight, adapter a, adapter b, scaled by alpha / rank): the attention einsums and the MLP of gemma.py
_ADAPTERS = (
    ("w", "lora_a", "lora_b", True),
    ("gating_einsum", "gating_einsum_lora_a", "gating_einsum_lora_b", False),
    ("linear", "linear_lora_a", "linear_lora_b", False),
)


def _flat(params) -> dict:
    """{tuple path: array} of a parameter tree: an nnx.State, a nested dict, or already flat."""
    if hasattr(params, "to_pure_dict"):
        params = params.to_pure_dict()
    return params if all(isinstance(k, tuple) for k in params) else traverse_util.flatten_dict(params)


def adapter_base_keys(params) -> list[tuple]:
    """Leaf paths (tuples) of the base weights that carry an adapter."""
    flat = _flat(params)
    return [k for k in flat if any(k[-1] == a and k[:-1] + (an,) in flat for a, an, _, _ in _ADAPTERS)]


def _merge_leaf(w, a, b, scale, dtype):
    """W + scale * A @ B over the adapter's rank axis, in float32 on the host, rounded to `dtype`."""
    w, a, b = (np.asarray(jax.device_get(x)) for x in (w, a, b))
    return (w.astype(np.float32) + scale * np.einsum("...dl,...lh->...dh", a.astype(np.float32),
                                                        b.astype(np.float32))).astype(dtype)


def merge_lora(params, model_config, dtype=jnp.bfloat16, scaling_fn=None, keys=None) -> dict:
    """The adapter model's parameters with every adapter folded into its base weight, in the layout of the model
    without adapters (the tree `PiModifiedConfig.load` and the policy server expect):

        Einsum (attention q / kv / out):   W + scale * A @ B     scale = alpha / rank of the variant's adapter
        FeedForward (MLP):                 W + A @ B             (openpi models/lora.py: no scaling)

    Base weights are bfloat16 (frozen), adapters float32: the sum is float32, rounded to `dtype` at the end.
    One leaf at a time on the host: the largest weight (a VLM gating einsum, 1.2 GiB in bfloat16) would need
    3.6 GiB more on the device next to a training state. `scaling_fn(path)` replaces `lora_scaling` (tests);
    `keys` returns only those merged leaves (the adapter base keys of `adapter_base_keys`), else the whole tree."""
    flat = _flat(params)
    scaling_fn = scaling_fn or lora_scaling
    out = {}
    for key in (flat if keys is None else keys):
        merged = None
        if "lora" in key[-1]:  # the adapters themselves are not part of the merged tree
            continue
        for adapter, a_name, b_name, scaled in _ADAPTERS:
            if key[-1] == adapter and key[:-1] + (a_name,) in flat:
                scale = scaling_fn("/".join(map(str, key)), model_config) if scaled else 1.0
                merged = _merge_leaf(flat[key], flat[key[:-1] + (a_name,)], flat[key[:-1] + (b_name,)], scale, dtype)
                break
        if merged is not None:
            out[key] = merged
        elif keys is None:
            out[key] = flat[key]
    return traverse_util.unflatten_dict(out)


def export_merged(params, model_config, out_dir, assets_from) -> None:
    """A servable policy dir (params in bfloat16 + assets, the layout of distributed.export.export_policy) holding
    the adapters merged into the base weights: `scripts/serve_policy.py --checkpoint-dir <out_dir>` loads it with
    the plain `pi05_towel` config."""
    import os
    import pathlib

    import orbax.checkpoint as ocp

    out_dir, assets_from = pathlib.Path(out_dir), pathlib.Path(assets_from)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save((tmp / "params").resolve(), {"params": merge_lora(params, model_config)})
    shutil.copytree(assets_from, tmp / "assets")
    (tmp / "EXPORT_INFO").write_text(f"source={assets_from.resolve()}\ndtype=bfloat16\nlora=merged\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)


def memory_profile(lora: LoRAModel, optimizer: str, accum_steps: int) -> dict[str, float]:
    """What the step must hold on the device, by arithmetic (GiB): parameters, gradients, optimizer state,
    accumulation buffer. Activations and compile temporaries come on top (measured peak minus this)."""
    g = 2 ** 30
    t = lora.trainable_bytes
    opt = {"adamw": 2 * t, "adafactor": t}[optimizer]  # AdamW: two moments; Adafactor (factored): one momentum
    parts = {"frozen_params_bf16": lora.frozen_bytes / g, "trainable_params_f32": t / g, "grads_f32": t / g,
             "optimizer_state": opt / g, "grad_accumulator_f32": t / g, "ema": 0.0}
    parts["total_static"] = sum(parts.values()) - parts["ema"]
    return parts
