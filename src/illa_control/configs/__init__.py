"""Training / policy configs (`configs/pi05_towel.py`)."""

from __future__ import annotations

from illa_control.configs import pi05_towel as _pi05_towel
from illa_control.refs import roboeval_module

TrainConfig = roboeval_module("training.config").TrainConfig

CONFIG_NAME = _pi05_towel.CONFIG_NAME
build_config = _pi05_towel.build_config
get_config = _pi05_towel.get_config
cli = _pi05_towel.cli
towel_model_config = _pi05_towel.towel_model_config

__all__ = ["CONFIG_NAME", "TrainConfig", "build_config", "cli", "get_config", "towel_model_config"]
