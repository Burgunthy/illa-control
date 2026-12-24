#!/usr/bin/env python3
"""Train the towel policy: BC warm-up on the scripted demos, and any later training round.

RoboEvalSolution's scripts/train.py (loaded from ../third_party, run unmodified) on the `pi05_towel` config:

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_bc.py --exp_name bc_v1            # BC on the demos
    ... scripts/train_bc.py --exp_name bc_v1 --max-steps 2000 --batch-size 32 --num-workers 8 --wandb
    ... scripts/train_bc.py --dry-run                                                                   # no model: data loader + first batch
    ... scripts/train_bc.py --sources-json '{"demos": "data/stores/demos", "rollouts": ["runs/x/rollouts/c0_0001_step_002000"], "recovery": [], "scripted": []}

--dry-run is what fits on a 16 GB card: it builds the data set, the transform pipeline and the torch loader and
prints the first batch. Training itself (float32 params + AdamW state of a 2.85 B model) needs an 80 GB-class GPU
(docs/limits.md); on this machine use --dry-run, run the real thing where the card is.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def apply_sets(cfg, sets: list[str]):
    """`--set a.b.c=value` on a nested frozen-dataclass config (numbers / bools parsed, the rest left as str)."""
    import ast

    for item in sets:
        key, _, raw = item.partition("=")
        if not raw:
            raise SystemExit(f"--set {item}: expected key=value")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        parts = key.split(".")

        def rep(obj, path):
            if len(path) == 1:
                if not hasattr(obj, path[0]):
                    raise SystemExit(f"--set {item}: {type(obj).__name__} has no field {path[0]!r}")
                return dataclasses.replace(obj, **{path[0]: value})
            return dataclasses.replace(obj, **{path[0]: rep(getattr(obj, path[0]), path[1:])})

        cfg = rep(cfg, parts)
    return cfg


def sources_from_json(text: str):
    """A data mix: {"demos": <stores>, "rollouts": [<collect dirs>], "recovery": [<run dirs>], "scripted": [<run dirs>]}."""
    from illa_control import refs
    from illa_control.data import dataset as towel_dataset

    src = refs.roboeval_module("data.dataset").StoreSource
    mix = json.loads(text)
    out = list(towel_dataset.demo_sources(mix["demos"]) if mix.get("demos") else [])
    for kind, prioritized, advantage in (("rollouts", True, None), ("recovery", True, None), ("scripted", False, 1.0)):
        for path in mix.get(kind) or []:
            out.append(src(paths=(str(Path(path) / "stores"),), prioritized=prioritized, success_only=kind == "scripted",
                          default_advantage=advantage, name=f"{kind}_{Path(path).name}"))
    return tuple(out)


def build(argv: list[str] | None = None):
    from illa_control.configs import build_config, get_config

    p = argparse.ArgumentParser(description="Train the towel policy (RoboEvalSolution's trainer on pi05_towel).")
    p.add_argument("--config_file", "--config-file", default="",
                   help="a pickled TrainConfig (what scripts/rl_pipeline.py writes per training round); other flags are ignored")
    p.add_argument("--config-name", default="pi05_towel")
    p.add_argument("--exp_name", default="bc_v1")
    p.add_argument("--max-steps", type=int, default=0, help="num_train_steps (0 = the config's)")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--sources-json", default="", help="a data mix (see sources_from_json); default the scripted demos")
    p.add_argument("--dry-run", action="store_true", help="build the data loader and show the first batch, no model")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="any TrainConfig field, dotted paths allowed")
    a = p.parse_args(argv)
    if a.config_file:
        import pickle

        with open(a.config_file, "rb") as f:
            return pickle.load(f), a
    overrides = {"exp_name": a.exp_name, "wandb_enabled": bool(a.wandb)}
    for key, val in (("num_train_steps", a.max_steps), ("batch_size", a.batch_size), ("num_workers", a.num_workers), ("seed", a.seed)):
        if val:
            overrides[key] = val
    if a.resume:
        overrides["resume"] = True
    if a.overwrite:
        overrides["overwrite"] = True
    if a.sources_json:
        overrides["data"] = dataclasses.replace(get_config(a.config_name).data, sources=sources_from_json(a.sources_json))
    return apply_sets(build_config(**overrides) if a.config_name == "pi05_towel" else get_config(a.config_name), a.set), a


def dry_run(cfg, batch_size: int = 4) -> dict:
    """Everything of a training run but the model: data set, transforms, normalisation, FAST tokens, one batch."""
    import time

    import jax

    from illa_control import refs

    cfg = dataclasses.replace(cfg, batch_size=batch_size, num_workers=0, seed=0)
    mesh = jax.sharding.Mesh(jax.devices(), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))
    loader = refs.roboeval_module("training.data_loader").create_data_loader(cfg, sharding=sharding)
    try:
        t0 = time.time()
        observation, actions = next(iter(loader))
        dt = time.time() - t0
        tree = {k: (tuple(v.shape), str(v.dtype)) for k, v in dataclasses.asdict(observation).items() if hasattr(v, "shape")}
        tree.update({f"images.{k}": (tuple(v.shape), str(v.dtype)) for k, v in observation.images.items()})
        return {"batch_seconds": round(dt, 3), "actions": (tuple(actions.shape), str(actions.dtype)), "observation": tree}
    finally:
        loader.close()


def main(argv=None) -> int:
    cfg, a = build(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.dry_run:
        print(json.dumps({"config": cfg.name, "exp_name": cfg.exp_name, "sources": [s.name for s in cfg.data.sources],
                          "model": {"action_dim": cfg.model.action_dim, "action_horizon": cfg.model.action_horizon,
                                    "state_dim": cfg.model.state_dim, "image_keys": list(cfg.model.image_keys)},
                          "first_batch": dry_run(cfg)}, indent=1, default=str))
        return 0
    from illa_control import refs

    trainer = refs.load_script(refs.ROBOEVAL, "train")  # RoboEvalSolution/scripts/train.py, as imported
    trainer.main(cfg)  # XLA_PYTHON_CLIENT_PREALLOCATE=false on a shared card; it sets its own memory fraction
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
