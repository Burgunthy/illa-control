#!/usr/bin/env python3
"""Import / accelerator smoke test of the training environment (setup.sh runs it last).

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_env.py

Checks: the locked versions, JAX on the GPU (a bf16 matmul), torch / CUDA (lerobot's video decoding runs through
torch), the patched openpi, RoboEvalSolution imported from ../third_party, and that the reference clones are clean.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path


def main() -> int:
    import jax
    import jax.numpy as jnp
    import numpy as np

    ok = True
    backend = jax.default_backend()
    x = jnp.ones((1024, 1024), jnp.bfloat16)
    y = float((x @ x).sum())
    print(f"jax {jax.__version__}: backend {backend}, devices {[str(d) for d in jax.devices()]}, bf16 matmul {y:.0f}")
    ok &= backend == "gpu" and y > 0.0

    import torch

    print(f"torch {torch.__version__}: cuda {torch.cuda.is_available()}")
    ok &= torch.cuda.is_available()
    import av
    import cv2
    import lerobot
    import transformers

    print(f"lerobot {lerobot.__version__}, av {av.__version__}, transformers {transformers.__version__}, "
          f"numpy {np.__version__}, cv2 {cv2.__version__}")

    import openpi

    print(f"openpi: {Path(openpi.__file__).parents[1]}")
    import flax
    import flax.nnx  # noqa: F401  (the model stack: `import flax` alone does not load it)

    print(f"flax {flax.__version__}")

    from illa_control import refs

    roboeval = refs.use_roboeval()
    print(f"roboeval_solution: {Path(roboeval.__file__).parent}")
    for name in ("models.pi_modified", "training.config", "training.data_loader", "tuning.param_search"):
        importlib.import_module(f"roboeval_solution.{name}")
    from illa_control import configs, towel_score  # noqa: F401

    cfg = configs.get_config()
    print(f"illa_control: config {cfg.name} (action {cfg.model.action_dim} x {cfg.model.action_horizon}, "
          f"state {cfg.model.state_dim}, images {list(cfg.model.image_keys)})")

    tp = refs.third_party_dir()
    for repo in (refs.ROBOEVAL, "lehome_solution"):
        status = subprocess.run(["git", "-C", str(tp / repo), "status", "--porcelain"], capture_output=True, text=True).stdout
        print(f"{repo}: {'clean' if not status.strip() else 'MODIFIED'}")
        ok &= not status.strip()

    print("environment OK" if ok else "environment SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
