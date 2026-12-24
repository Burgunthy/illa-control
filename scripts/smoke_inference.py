#!/usr/bin/env python3
"""pi0.5 inference smoke test: the towel model at a fresh run's init (pi0.5 base + untrained heads), on the GPU.

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_inference.py
    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_inference.py --save runs/smoke/inference.npz

Checks the whole model / serving path on this machine with real data, before any training run: the checkpoint is
restored (12.4 GB), adapted into the towel model (2.85 B params, bf16 5.7 GB), and the policy answers two requests
built from a frame of the converted demos -- plain, and with inpainting anchors and other per-request inference
settings (the knobs the Thompson search tunes). The actions are not a trained towel policy; what is checked is
that everything runs and has the right shapes / ranges.

Needs ~20 GB of RAM (float32 init and checkpoint coexist on the CPU) and ~7 GB of VRAM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def observation_from_item(item: dict) -> dict:
    """A dataset item -> the request layout of TowelInputs (what RepackTransform produces in training)."""
    from illa_control import constants as C

    obs = {"observation/state": item["observation.state"], "task_id": item["task_id"],
           "episode_step": item["episode_step"]}
    for key in C.IMAGE_KEYS:
        obs[f"observation/{key}"] = item[f"observation.images.{key}"]
    return obs


def run_smoke(config_name: str = "pi05_towel", index: int = 100, save: str = "", candidates: int = 4) -> dict:
    import jax

    from illa_control import constants as C
    from illa_control.configs import get_config
    from illa_control.data import dataset as towel_dataset
    from illa_control.policies import towel_policy as tp

    report: dict = {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
    cfg = get_config(config_name)
    item = towel_dataset.TowelDataset(towel_dataset.demo_sources(), cfg.model.action_horizon)[index]
    obs = observation_from_item(item)

    t0 = time.time()
    policy = tp.create_base_policy(cfg, cfg.assets_dirs, sample_kwargs={"num_steps": 10})
    report["load_s"] = round(time.time() - t0, 1)
    import flax.nnx as nnx

    leaves = jax.tree.leaves(nnx.state(policy._model).filter(nnx.Param))
    report["params"] = int(sum(int(np.prod(p.shape)) for p in leaves))
    report["param_bytes"] = int(sum(p.nbytes for p in leaves))
    report["param_devices"] = sorted({str(next(iter(p.devices()))) for p in leaves})

    defaults = {"time_threshold_inpaint": 0.3, "noise_temperature": 1.0, "cfg_scale": 1.0}
    t0 = time.time()
    out = policy.infer_request(obs, overrides=defaults)
    report["first_call_s"] = round(time.time() - t0, 1)  # includes the JIT compile
    actions = np.asarray(out["actions"], np.float32)
    assert actions.shape == (C.ACTION_HORIZON, C.ACTION_DIM), actions.shape
    assert np.isfinite(actions).all()
    report["actions"] = {"shape": list(actions.shape), "min": float(actions.min()), "max": float(actions.max()),
                         "mean": float(actions.mean()), "finite": True}
    report["values"] = {k: (list(np.asarray(v, np.float32).shape) if np.ndim(v) else float(np.asarray(v, np.float32)))
                        for k, v in out.items() if k in tp.OUTPUT_KEYS}
    report["demo_action_mae"] = float(np.abs(actions - item["action"]).mean())  # untrained heads: not a quality metric

    # second request: inpainting anchors (the unexecuted tail of the first chunk) + other inference settings
    executed, keep = 8, 4
    t0 = time.time()
    out2 = policy.infer_request(
        obs, initial_actions=actions[executed: executed + keep],
        overrides={**defaults, "num_steps": 6, "noise_temperature": 0.5, "cfg_scale": 4.0, "time_warp": 0.5,
                   "correlation_beta": 0.3, "inpaint_pin_alpha": 0.9, "num_candidates": candidates},
        num_candidates=candidates)
    report["second_call_s"] = round(time.time() - t0, 1)
    actions2 = np.asarray(out2["actions"], np.float32)
    assert actions2.shape == actions.shape and np.isfinite(actions2).all()
    report["actions_inpaint"] = {"shape": list(actions2.shape), "min": float(actions2.min()), "max": float(actions2.max()),
                                 "best_of_n": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                               for k, v in out2.get("best_of_n", {}).items()},
                                 "mean_abs_change_vs_first": float(np.abs(actions2 - actions).mean())}
    t0 = time.time()
    policy.infer_request(obs, overrides=defaults)
    report["warm_call_s"] = round(time.time() - t0, 2)
    try:
        import subprocess

        report["vram_used_mib"] = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
    except Exception:  # noqa: BLE001
        pass
    if save:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, obs_state=item["observation.state"], demo_action=item["action"], actions=actions,
                 actions_inpaint=actions2, success_pred=np.asarray(out["success_pred"]))
        report["saved"] = str(path)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="pi0.5 inference smoke test on the towel model.")
    p.add_argument("--config-name", default="pi05_towel")
    p.add_argument("--index", type=int, default=100, help="dataset frame of the request")
    p.add_argument("--save", default="", help="npz path for the two action chunks")
    p.add_argument("--candidates", type=int, default=4, help="best-of-N candidates of the second request")
    a = p.parse_args(argv)
    report = run_smoke(a.config_name, a.index, a.save, a.candidates)
    print(json.dumps(report, indent=1, default=str))
    print("OK: pi0.5 base -> towel model -> policy inference ran on", report["devices"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
