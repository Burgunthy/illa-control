#!/usr/bin/env python3
"""Websocket policy server for towel rollouts (RoboEvalSolution scripts/serve_policy.py, synchronous).

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py --checkpoint-dir outputs/checkpoints/pi05_towel/<exp>/<step>
    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py --base        # pi0.5 base + untrained heads
    .venv/bin/python scripts/serve_policy.py --stub hold                                     # no model (plumbing tests)
    .venv/bin/python scripts/serve_policy.py --stub replay                                   # a demo episode's recorded targets

Protocol: illa_control/sim/protocol.py. `--base` serves what a fresh run starts from: everything but the actions
(the value / Q head outputs, the per-request inference settings, inpainting) is the trained policy's path.
XLA_PYTHON_CLIENT_PREALLOCATE=false leaves the rest of the card to the Newton simulator (~6.3 GB for the model).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Towel policy server.")
    p.add_argument("--config-name", default="pi05_towel")
    p.add_argument("--checkpoint-dir", default="", help="a saved step or a policy export (params/ + assets/)")
    p.add_argument("--base", action="store_true", help="serve the fresh-run init (pi0.5 base + untrained heads)")
    p.add_argument("--stub", choices=["hold", "replay"], default="", help="no model: a fixed / replayed chunk")
    p.add_argument("--stub-stores", default="", help="--stub replay: the demo stores (default data/stores/demos)")
    p.add_argument("--stub-episode", type=int, default=0)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--num-steps", type=int, default=10, help="default flow steps")
    p.add_argument("--noise-temperature", type=float, default=0.3)
    p.add_argument("--time-threshold-inpaint", type=float, default=0.3)
    p.add_argument("--cfg-scale", type=float, default=5.0)
    p.add_argument("--max-candidates", type=int, default=4, help="flow samples per request (requests pick k <= this)")
    p.add_argument("--score-weights", default="", help="the run's score_weights.json: rank_full ranks by it")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    from illa_control import paths, towel_score as ts
    from illa_control.serving import ServedPolicy, StubPolicy, serve_forever

    if a.stub:
        policy = StubPolicy(a.stub, stores=a.stub_stores or paths.DEMO_STORES, episode_index=a.stub_episode)
        print(f"stub policy {a.stub!r} on {a.host}:{a.port}", flush=True)
        serve_forever(policy, a.host, a.port)
        return 0

    from illa_control.configs import get_config
    from illa_control.policies import towel_policy as tp

    cfg = get_config(a.config_name)
    jax = __import__("jax")
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax"))
    defaults = {"num_steps": a.num_steps, "noise_temperature": a.noise_temperature,
                "time_threshold_inpaint": a.time_threshold_inpaint, "cfg_scale": a.cfg_scale}
    if a.base:
        policy_id = f"base:{cfg.weight_loader.params_path}"
        towel = tp.create_base_policy(cfg, cfg.assets_dirs, sample_kwargs={"num_steps": a.num_steps})
    else:
        if not a.checkpoint_dir:
            raise SystemExit("--checkpoint-dir <dir> (or --base / --stub)")
        policy_id = a.checkpoint_dir
        towel = tp.create_trained_policy(cfg, a.checkpoint_dir, sample_kwargs={"num_steps": a.num_steps})
    ref = ts.load_reference(cfg.assets_dirs, cfg.data.assets.asset_id or cfg.data.repo_id)
    rank_coef = tp.rank_coefficients(a.score_weights, ref)
    served = ServedPolicy(towel, defaults=defaults, max_candidates=a.max_candidates, rank_coef=rank_coef,
                          policy_id=policy_id, config_name=cfg.name)
    serve_forever(served, a.host, a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
