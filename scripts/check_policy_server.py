#!/usr/bin/env python3
"""Ask a running towel policy server for a few dataset frames and check what it answers.

    .venv/bin/python scripts/check_policy_server.py --server ws://127.0.0.1:8792 --frames 3 --save runs/x/answers.npz
    .venv/bin/python scripts/check_policy_server.py --compare runs/x/answers_a.npz runs/x/answers_b.npz

The server is whatever `scripts/serve_policy.py --checkpoint-dir <dir>` loaded; this only sends requests (the
protocol of illa_control/sim/protocol.py): each answer must be a finite [30, 12] chunk of joint targets inside a
few standard deviations of the demonstrations, plus the value / Q head outputs. Two servers' answers are compared
with --compare (the same frames, the same inference settings, the server's seed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def ask(server: str, frames: list[int], save: str, overrides: dict | None = None) -> dict:
    from illa_control import constants as C
    from illa_control import refs
    from illa_control.data import dataset as towel_dataset
    from illa_control.sim import protocol as P
    from illa_control.sim.rollout import PolicyClient

    from illa_control.configs import get_config

    ds = towel_dataset.TowelDataset(towel_dataset.demo_sources(), C.ACTION_HORIZON)
    config = get_config("pi05_towel")
    norm = refs.roboeval_module("shared.normalize").load(Path(config.assets_dirs) / "towel")["actions"]
    mean, std = np.asarray(norm.mean, np.float64), np.asarray(norm.std, np.float64)
    client = PolicyClient(server)
    answers, values = [], []
    try:
        for index in frames:
            item = ds[index]
            request = P.make_request(item["observation.state"], {c: item[f"observation.images.{k}"] for k, c in C.CAMERA_MAP},
                                     int(item["episode_step"]), overrides=client.metadata["defaults"])
            response = client.infer(request)
            actions, vals = P.response_arrays(response)  # raises on a server error or a non-finite chunk
            answers.append(actions)
            values.append({k: np.asarray(v, np.float32) for k, v in vals.items()})
    finally:
        client.close()
    actions = np.stack(answers)
    z = np.abs((actions.astype(np.float64) - mean) / std)
    report = {
        "server": server, "policy_id": client.metadata.get("policy_id"), "frames": frames, "shape": list(actions.shape),
        "finite": bool(np.isfinite(actions).all()),
        "action_min": float(actions.min()), "action_max": float(actions.max()),
        "max_abs_z_vs_demo_stats": float(z.max()), "share_beyond_3sd": float((z > 3).mean()),
        "values": {k: [np.ravel(v[k]).round(4).tolist() if np.size(v[k]) > 1 else float(np.ravel(v[k])[0])
                       for v in values] for k in values[0]} if values else {},
    }
    if save:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, actions=actions, frames=np.asarray(frames))
        report["saved"] = str(path)
    return report


def compare(a: str, b: str) -> dict:
    x, y = np.load(a)["actions"], np.load(b)["actions"]
    if x.shape != y.shape:
        return {"error": f"shapes {x.shape} vs {y.shape}"}
    diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
    return {"a": a, "b": b, "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "rms_a": float(np.sqrt((x.astype(np.float64) ** 2).mean())), "identical": bool(diff.max() == 0.0)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Check a running towel policy server on dataset frames.")
    p.add_argument("--server", default="ws://127.0.0.1:8765")
    p.add_argument("--frames", type=int, nargs="+", default=[100, 5000, 12000])
    p.add_argument("--save", default="")
    p.add_argument("--compare", nargs=2, default=None, metavar=("A_NPZ", "B_NPZ"))
    a = p.parse_args(argv)
    if a.compare:
        print(json.dumps(compare(*a.compare), indent=1))
        return 0
    report = ask(a.server, a.frames, a.save)
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
