"""LoRA training step (illa_control.training.lora_train) on toy modules and on the towel config: CPU only, no
checkpoint.

    .venv/bin/python -m pytest -q tests/test_lora_train.py

What the 16 GB check rests on, before anything touches the accelerator: the micro-batch step with
`optax.MultiSteps` equals a full-batch optimizer step and keeps optimizer state off frozen parameters, the adapter
merge reproduces openpi's LoRA modules, the trainable filter selects the adapters plus RoboEval's new modules and
nothing else, and the model has no parameter orbax cannot write.
"""

import dataclasses

import flax.linen as nn
import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax

import openpi.models.lora as openpi_lora
import openpi.shared.nnx_utils as nnx_utils

from illa_control import refs
from illa_control.configs import get_config
from illa_control.training import lora_train as L

_roboeval_config = refs.roboeval_module("training.config")
_param_groups = refs.roboeval_module("training.param_groups")

# the toy's `a` (PathRegex is a full match on the "/"-joined path); `b` and `n` stay frozen
TRAINABLE = nnx.All(nnx.Param, nnx_utils.PathRegex(r"a/.*"))

ADAPTERS = {"lora_a", "lora_b", "gating_einsum_lora_a", "gating_einsum_lora_b", "linear_lora_a", "linear_lora_b"}


class Toy(nnx.Module):
    def __init__(self, rngs):
        self.a = nnx.Linear(4, 4, rngs=rngs)
        self.b = nnx.Linear(4, 4, rngs=rngs)
        self.n = nnx.Param(jnp.ones(4))

    def __call__(self, x):
        return jnp.mean((self.a(x) + self.b(x)) ** 2) + jnp.sum(self.n)


def _toy_loss(model, rng, x):
    return model(x), {"sq": jnp.sum(model.a.kernel ** 2)}


class _ConstSchedule:
    """A constant learning rate where the reference configs have their warm-up + cosine schedule."""

    def __init__(self, lr):
        self.lr = lr

    def create(self):
        return optax.constant_schedule(self.lr)


def _paths(tree):
    return [_param_groups.path_string(kp) for kp, _ in jax.tree_util.tree_flatten_with_path(tree)[0]]


def _leaves(model_config):
    """{"/"-joined path: (shape, is a parameter)} of a model's state (abstract)."""
    graphdef, state = nnx.split(nnx.eval_shape(model_config.create, jax.random.key(0)))
    params = {tuple(str(x) for x in kp) for kp, _ in state.filter(nnx.Param).flat_state()}
    return {"/".join(map(str, kp)): (tuple(v.shape), tuple(map(str, kp)) in params)
            for kp, v in traverse_util.flatten_dict(state.to_pure_dict()).items()}


def _trained_paths(model_config, trainable):
    _, state = nnx.split(nnx.eval_shape(model_config.create, jax.random.key(0)))
    return _paths(state.filter(trainable))


def test_accumulated_step_equals_full_batch_step():
    """k micro-batches through MultiSteps == one AdamW step on the full batch (same parameters, same loss, the loss
    being a mean over samples); optimizer state exists for the trained parameters only."""
    graphdef, params = nnx.split(Toy(nnx.Rngs(0)))
    x = jax.random.uniform(jax.random.key(1), (8, 4))
    k = 4
    config = dataclasses.replace(  # the real builder, with a constant LR and no weight decay
        _roboeval_config.get_config("pi05_roboeval"), lr_schedule=_ConstSchedule(1e-3),
        optimizer=_roboeval_config.AdamWWithAuxDecay(weight_decay=0.0, aux_head_weight_decay=0.0))
    for step in range(3):
        tx = L.build_optimizer(config, L.LoRASpec(micro_batch=2, accum_steps=k), every_k=k)
        state = jax.jit(tx.init)(params.filter(TRAINABLE))
        opt = config.optimizer.create(_ConstSchedule(1e-3).create(), weight_decay_mask=None)
        rngs = jax.random.split(jax.random.key(step), k)

        def accumulated(params, state, rngs, x):
            return L.accumulated_update(_toy_loss, L.grad_norms, graphdef, params, TRAINABLE, tx, state,
                                        (x.reshape(k, 2, 4),), rngs)

        new_t, new_state, losses, infos = jax.jit(accumulated)(params, state, rngs, x)

        def full(params, x):
            state = opt.init(params.filter(TRAINABLE))
            model = nnx.merge(graphdef, params)
            (loss, _), grads = nnx.value_and_grad(_toy_loss, argnums=nnx.DiffState(0, TRAINABLE), has_aux=True)(
                model, None, x)
            grads = jax.tree.map(lambda g, p: g if g is not None else jnp.zeros_like(p), grads, params.filter(TRAINABLE))
            updates, state = opt.update(grads, state, params.filter(TRAINABLE))
            return optax.apply_updates(params.filter(TRAINABLE), updates), loss

        full_t, full_loss = jax.jit(full)(params, x)
        for got, want in zip(jax.tree.leaves(new_t), jax.tree.leaves(full_t), strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(losses.mean(), full_loss, rtol=1e-6)
        assert losses.shape == (k,)
        assert len(jax.tree.leaves(new_t)) == 2  # a / bias and a / kernel: the update is not vacuous
        state_paths = _paths(new_state.inner_opt_state)
        # moments for `a` only (nothing for `b` or `n`), besides the optimizer's step counters
        assert state_paths and all("/a/" in p or p.endswith("/count") for p in state_paths), state_paths
        # the toy's gradients all land in one group (the toy module is no pi0.5 module: "fresh"); the others stay 0
        assert float(infos["grad_norm_fresh"].mean()) > 0.0
        assert all(float(infos[f"grad_norm_{g}"].mean()) == 0.0 for g in L.GRAD_GROUPS if g != "fresh")
        params = nnx.State.merge(params.filter(nnx.Not(TRAINABLE)), new_t)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(params))


def test_trainable_filter_adapters_and_new_modules():
    """Default: the adapters plus RoboEval's new modules, nothing else (no pi0.5 weight unless it is adapted). With
    `fresh_modules=False` the adapters alone; with `expert_full` the action expert and its projections too."""
    base = get_config("pi05_towel")
    all_leaves = _leaves(base.model)
    for spec, n_expert in ((L.LoRASpec(), 10), (L.LoRASpec(lora_expert=False), 0), (L.LoRASpec(lora_vlm=False), 10)):
        lora = L.build_lora_model(base, spec)
        trained = _trained_paths(lora.config.model, lora.trainable)
        # the 10 adapter pairs + every parameter of the modules RoboEval added (31 modules, 60 kernel / bias leaves)
        fresh_leaves = {p for p, (_, is_param) in all_leaves.items() if is_param and L.is_fresh_path(p)}
        assert len(fresh_leaves) == 60
        adapter_leaves = {p for p in _leaves(lora.config.model) if "lora" in p}
        assert len(adapter_leaves) == (20 if spec.lora_vlm and spec.lora_expert else 10)
        assert {p.removesuffix("/value") for p in trained} == adapter_leaves | fresh_leaves
        assert sum(L.is_expert_path(p) for p in trained if "lora" in p) == n_expert
        # adapters + every fresh-init parameter, and nothing else: no pi0.5 parameter that has no adapter, and no
        # norm-stat Intermediate
        assert all(("lora" in p) or L.is_fresh_path(p) for p in trained), sorted(
            p for p in trained if "lora" not in p and not L.is_fresh_path(p))
        assert not any("action_correlation_cholesky" in p or "action_loss_weight" in p for p in trained)
        assert lora.trainable_params == lora.lora_params + lora.fresh_init_params
        assert lora.frozen_fresh_params == 0 and 20_000_000 < lora.fresh_init_params < 21_500_000
    adapters_only = L.build_lora_model(base, L.LoRASpec(fresh_modules=False))
    trained = _trained_paths(adapters_only.config.model, adapters_only.trainable)
    assert all("lora" in p for p in trained)
    assert adapters_only.trainable_params == adapters_only.lora_params
    assert adapters_only.frozen_fresh_params == adapters_only.fresh_init_params > 0  # what the 16 GB check measured first
    full = L.build_lora_model(base, L.LoRASpec(lora_expert=False, expert_full=True))
    trained = [p.removesuffix("/value") for p in _trained_paths(full.config.model, full.trainable)]
    # ... plus the pi0.5 parameters of the expert and its projections (the base tree also holds the new modules)
    pi05_trained = sum(int(np.prod(all_leaves[p][0])) for p in trained if p in all_leaves and not L.is_fresh_path(p))
    assert full.trainable_params == full.lora_params + full.fresh_init_params + pi05_trained == 478_598_349
    assert any(p.startswith("action_in_proj/") for p in trained) and any(p.startswith("time_mlp_out/") for p in trained)
    assert any(L.is_expert_path(p) and "lora" not in p and "_1" in p for p in trained)
    assert not any(L.is_expert_path(p) and "lora" in p for p in trained)  # the expert's adapters are off


def test_grad_groups():
    assert L.grad_group("PaliGemma/llm/layers/attn/q_einsum/lora_a/value") == "vlm_lora"
    assert L.grad_group("PaliGemma/llm/layers/mlp_1/linear_lora_b/value") == "expert_lora"
    assert L.grad_group("PaliGemma/llm/layers/mlp_1/linear/value") == "expert_full"
    assert L.grad_group("time_mlp_out/bias/value") == "expert_full"
    assert L.grad_group("camera_proj_top_rgb/kernel/value") == "fresh"
    assert L.grad_group("success_head/bias/value") == "fresh"
    assert L.grad_group("fast_token_proj/kernel/value") == "fresh"
    assert L.grad_group("velocity_continuous_proj/kernel/value") == "fresh"
    assert L.grad_group("PaliGemma/img/Transformer/encoderblock/Dense_0/kernel/value") == "other"
    assert L.grad_group("PaliGemma/llm/layers/attn/q_einsum/w/value") == "other"


def test_merge_reproduces_openpi_lora_modules():
    """W + scale * A @ B (attention einsums) and W + A @ B (MLP) give openpi's lora.Einsum / lora.FeedForward."""
    key = jax.random.PRNGKey(0)

    @dataclasses.dataclass(frozen=True)
    class ModelConfig:  # scaling comes from the variant of each adapter
        paligemma_variant = "gemma_2b_lora"
        action_expert_variant = "gemma_300m_lora"

    shape = (2, 5, 8, 6)  # the kv_einsum layout (2, K, D, H)
    module = openpi_lora.Einsum(shape, lora_config=openpi_lora.LoRAConfig(rank=3, alpha=6.0))
    x = jax.random.normal(key, (4, 7, 8))
    params = module.init(key, "BSD,2KDH->2BSKH", x)["params"]
    want = module.apply({"params": params}, "BSD,2KDH->2BSKH", x)
    tree = {"PaliGemma": {"llm": {"attn": {"kv_einsum": dict(params)}}}}
    merged = L.merge_lora(tree, ModelConfig, dtype=jnp.float32, scaling_fn=lambda path, cfg: 2.0)[  # alpha / rank
        "PaliGemma"]["llm"]["attn"]["kv_einsum"]
    assert set(merged) == {"w"}
    w = params["w"] + 2.0 * jnp.einsum("...dl,...lh->...dh", params["lora_a"], params["lora_b"])
    np.testing.assert_allclose(np.asarray(merged["w"]), np.asarray(w), rtol=1e-5)
    # (x A) B against x (A B): equal up to float32 association (outputs ~1e-6, intermediates ~1e-2)
    np.testing.assert_allclose(np.asarray(jnp.einsum("BSD,2KDH->2BSKH", x, merged["w"])), np.asarray(want),
                               rtol=1e-3, atol=1e-9)
    assert L.lora_scaling("PaliGemma/llm/layers/attn/q_einsum/w", ModelConfig) == 1.0  # openpi's variants: alpha == rank

    ff = openpi_lora.FeedForward(features=8, hidden_dim=11, lora_config=openpi_lora.LoRAConfig(rank=3, alpha=99.0))
    p_ff = ff.init(key, x)["params"]
    merged_ff = L.merge_lora({"mlp": dict(p_ff)}, ModelConfig, dtype=jnp.float32, scaling_fn=lambda p, c: 1.0)["mlp"]
    assert set(merged_ff) == {"gating_einsum", "linear"}
    gate = jnp.dot(x, merged_ff["gating_einsum"][0])  # the feed-forward adapters are not scaled by alpha
    act = nn.gelu(gate) * jnp.dot(x, merged_ff["gating_einsum"][1])
    np.testing.assert_allclose(np.asarray(jnp.dot(act, merged_ff["linear"])), np.asarray(ff.apply({"params": p_ff}, x)),
                               rtol=1e-4, atol=1e-6)


def test_model_is_checkpointable():
    """No parameter of pi05_towel or of its adapter variant is zero-size (orbax cannot write one), the velocity group
    is the one dim decided on, and the merged adapters give exactly pi05_towel's parameter layout."""
    base = get_config("pi05_towel").model
    assert tuple(base.state_velocity_dims) == (11, 12)
    leaves = _leaves(base)
    assert all(int(np.prod(shape)) > 0 for shape, _ in leaves.values())
    assert leaves["state_continuous_proj/kernel"][0] == (11, 2048)  # nnx.Linear kernels are (in, out)
    assert leaves["velocity_continuous_proj/kernel"][0] == (1, 2048)
    lora_cfg = L.lora_model_config(base, L.LoRASpec())
    assert lora_cfg.state_velocity_dims == base.state_velocity_dims  # one model, with or without adapters
    lora_leaves = _leaves(lora_cfg)
    assert all(int(np.prod(shape)) > 0 for shape, _ in lora_leaves.values())
    merged_layout = {p for p in lora_leaves if p.rsplit("/", 1)[-1] not in ADAPTERS}
    assert merged_layout == set(leaves)
    assert all(lora_leaves[p] == leaves[p] for p in leaves)  # same shapes, same parameter / Intermediate status
    assert not L.without_empty_arrays({k: np.zeros((0, 2)) for k in [("a",)]}) and len(L.without_empty_arrays(
        {"a": np.ones(3), "b": np.zeros((0, 2))})) == 1


def test_optimizer_state_excludes_frozen_parameters():
    """MultiSteps' state is sized by the trainable parameters only (the frozen ones never enter optax)."""
    _, params = nnx.split(Toy(nnx.Rngs(0)))
    tx = L.build_optimizer(_roboeval_config.get_config("pi05_roboeval"), L.LoRASpec(), every_k=8)
    state = tx.init(params.filter(TRAINABLE))
    n_opt = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state))
    n_trained = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(params.filter(TRAINABLE)))
    assert 0 < n_trained < sum(int(np.prod(x.shape)) for x in jax.tree.leaves(params))
    # AdamW: two moments + MultiSteps' accumulator = 3 x trainable elements, plus the step counters
    assert 3 * n_trained <= n_opt < 3.5 * n_trained
    paths = _paths(state)
    assert paths and all(p.endswith("/count") or p in ("mini_step", "gradient_step") or "/a/" in p for p in paths), paths
