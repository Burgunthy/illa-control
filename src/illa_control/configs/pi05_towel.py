"""`pi05_towel`: RoboEvalSolution's `pi05_roboeval` training config (training/config.py), re-parameterized for the
towel fold.

Kept from the reference, unmodified: the model recipe (PiModifiedConfig defaults: pi0.5 with SigLIP So400m/16 on
native 256 px, advantage token + AdaRMS, success / completion / stage / togo heads, WM-FAST and WM-flow Q heads,
correlated flow noise, FAST auxiliary loss), AdamWWithAuxDecay, CosineDecayWithCooldown, the per-group LR
multipliers, EMA, the checkpointing and the in-process data refresh of the RL loop.

Changed for this task:
  model        action_dim 14 -> 12, state_dim 30 -> 12 (one dim in the velocity group, none are velocities), 3
               cameras, time input over the 10 s budget
  data         TowelDataConfig over the towel stores (one task family, scenarios as variations)
  weight loader  the pi0.5 base checkpoint, local copy or the public GCS bucket
  paths, names   assets / checkpoints under this repo's outputs/
  task id       always 0 (the model's task tables keep RoboEval's 8 rows; rows 1-7 are unused)
"""

from __future__ import annotations

import dataclasses
import difflib
from typing import Any

from illa_control import constants as C
from illa_control import paths, refs
from illa_control.data import dataset as towel_dataset
from illa_control.policies import towel_policy

_roboeval_config = refs.roboeval_module("training.config")
_pi_modified_config = refs.roboeval_module("models.pi_modified_config")

TrainConfig = _roboeval_config.TrainConfig
AssetsConfig = _roboeval_config.AssetsConfig

CONFIG_NAME = "pi05_towel"
ASSET_ID = "towel"


def towel_model_config():
    """PiModifiedConfig: the pi05_roboeval recipe (the dataclass defaults) with the towel's dimensions."""
    return dataclasses.replace(
        _pi_modified_config.PiModifiedConfig(),
        action_dim=C.ACTION_DIM,
        action_horizon=C.ACTION_HORIZON,
        fast_encoded_dims=f"0:{C.ACTION_DIM}",
        max_fast_tokens=96,  # RoboEval's value: the towel chunks need ~65 tokens at p99 (scripts/prepare_assets.py), so
        #                       lehome_solution's 50 would truncate them
        image_keys=C.IMAGE_KEYS,
        image_resolution=C.MODEL_IMAGE_RESOLUTION,
        state_dim=C.STATE_DIM,
        state_velocity_dims=C.STATE_VELOCITY_DIMS,  # see constants: one dim in the group, so no empty Linear
        aux_time_max_steps=float(C.BUDGET_STEPS),  # elapsed-time input of the value / Q heads: 10 s at 30 Hz
    )


def build_config(**overrides: Any) -> TrainConfig:
    """The `pi05_towel` TrainConfig (BC on the scripted demos by default; the RL pipeline replaces the sources),
    with any TrainConfig field overridden."""
    base = _roboeval_config.get_config("pi05_roboeval")
    cfg = dataclasses.replace(
        base,
        name=CONFIG_NAME,
        project_name="illa-control",
        exp_name="bc_v1",
        assets_base_dir=str(paths.ASSETS_DIR),
        checkpoint_base_dir=str(paths.CHECKPOINT_DIR),
        model=towel_model_config(),
        data=towel_dataset.TowelDataConfig(
            repo_id=ASSET_ID,
            assets=AssetsConfig(asset_id=ASSET_ID),
            # Demos at advantage 1.0 (positives) when trained on alone; the RL loop sets every demo frame to
            # --demo-advantage (default -1).
            sources=towel_dataset.demo_sources(),
        ),
        # the reference's PiModifiedWeightLoader, restoring onto the CPU in bf16 (a 16 GB card cannot hold the
        # float32 checkpoint next to the model); same adaptation of the pi0.5 base
        weight_loader=towel_policy.TowelWeightLoader(paths.pi05_base_params()),
        bucket_upload=False,  # single machine: policies and rollouts are exchanged through runs/<name>/
        wandb_enabled=False,
    )
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


_CONFIGS = {CONFIG_NAME: build_config()}


def get_config(config_name: str = CONFIG_NAME) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS:
        closest = difflib.get_close_matches(config_name, _CONFIGS, n=1, cutoff=0.0)
        raise ValueError(f"Config '{config_name}' not found.{f" Did you mean '{closest[0]}'? " if closest else ''}")
    return _CONFIGS[config_name]


def cli() -> TrainConfig:
    """tyro CLI over the config (RoboEval: training.config.cli): every field can be overridden on the command line."""
    import tyro

    return tyro.extras.overridable_config_cli(_CONFIGS)
