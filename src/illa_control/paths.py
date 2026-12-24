"""Where things live. Everything this project writes stays inside the repo (gitignored) or under $OPENPI_DATA_HOME."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # illa-control/
HUB = REPO.parent  # robot-gymnasium/

DATA = REPO / "data"
OUTPUTS = REPO / "outputs"
RUNS = REPO / "runs"
LOGS = REPO / "logs"
ASSETS_DIR = OUTPUTS / "assets"  # <config>/<asset_id>/{norm_stats.json, fast_tokenizer/, reference.json}
CHECKPOINT_DIR = OUTPUTS / "checkpoints"  # <config>/<exp_name>/<step>/
DEMO_STORES = DATA / "stores" / "demos"  # fold_towel_scripted_v1 converted (scripts/convert_dataset.py)
PI05_BASE_LOCAL = DATA / "openpi_cache" / "openpi-assets" / "checkpoints" / "pi05_base" / "params"
PI05_BASE_GS = "gs://openpi-assets/checkpoints/pi05_base/params"


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ[name]).expanduser().resolve() if os.environ.get(name) else default


def dataset_root() -> Path:
    """The LeRobot v3 dataset of scripted folds (fold_towel_scripted_v1)."""
    return _env_path("ILLA_TOWEL_DATASET", HUB / "antigravity-robotics" / "data" / "fold_towel_scripted_v1")


def antigravity_dir() -> Path:
    """antigravity-robotics: gen_towel_dataset.py (episode loop, cameras, success rule) and newton_dual_so101_towel.py."""
    return _env_path("ILLA_ANTIGRAVITY_DIR", HUB / "antigravity-robotics")


def newton_python() -> Path:
    """Python of the Newton simulator venv (in-hand). Never install into it: scripts only run there."""
    return _env_path("ILLA_NEWTON_PYTHON", HUB.parent / "in-hand" / "isaac-newton" / ".venv" / "bin" / "python")


def pi05_base_params() -> str:
    """The pi0.5 base checkpoint every fresh run starts from: the local copy if scripts/fetch_pi05_base.py ran, else
    the public GCS path (openpi.shared.download.maybe_download caches it under $OPENPI_DATA_HOME)."""
    local = _env_path("ILLA_PI05_BASE", PI05_BASE_LOCAL)
    return str(local) if (local / "_METADATA").exists() else PI05_BASE_GS


def set_openpi_data_home() -> None:
    """Keep openpi's download cache off the small system disk unless the caller chose a place."""
    os.environ.setdefault("OPENPI_DATA_HOME", str(DATA / "openpi_cache"))


def ensure_dirs() -> None:
    for d in (DATA, OUTPUTS, RUNS, LOGS, ASSETS_DIR, CHECKPOINT_DIR):
        d.mkdir(parents=True, exist_ok=True)
