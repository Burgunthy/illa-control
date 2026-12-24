#!/usr/bin/env python3
"""The RL flywheel of the towel policy on one machine (RoboEvalSolution's scripts/rl_loop.py, roles collapsed).

    .venv/bin/python scripts/rl_pipeline.py --config configs/rl_pipeline_towel.yaml                  # the whole loop
    .venv/bin/python scripts/rl_pipeline.py --config configs/rl_pipeline_towel.yaml --dry-run           # plan + checks, runs nothing
    .venv/bin/python scripts/rl_pipeline.py --config configs/rl_pipeline_towel.yaml --max-iterations 1  # warm-up + one collect

Stages of an iteration: (warm-up) train -> export the policy -> collect (policy server + Newton rollouts with
Thompson-sampled inference settings) -> recovery branches -> scripted round -> advantages -> next training round.
Stops and resumes on runs/<name>/state.json. Full training rounds need an 80 GB-class GPU (docs/limits.md).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illa_control import paths  # noqa: E402
from illa_control.rl.pipeline import Pipeline, PipelineConfig, load_yaml_defaults  # noqa: E402


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RL flywheel of the towel policy (BC -> collect -> recover -> advantages -> train).")
    p.add_argument("--config", default="", help="YAML of flag defaults (configs/rl_pipeline_towel.yaml)")
    p.add_argument("--dry-run", action="store_true", help="check the setup and print this iteration's plan, run nothing")
    p.add_argument("--max-iterations", type=int, default=0, help="stop after this many iterations (0 = the config's)")
    for f in dataclasses.fields(PipelineConfig):
        flag = f"--{f.name.replace('_', '-')}"
        if isinstance(f.default, Path):
            p.add_argument(flag, type=Path, default=f.default)
        elif isinstance(f.default, bool):
            p.add_argument(flag, action="store_true", default=f.default)
            p.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name, action="store_false")
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    return p


def main(argv=None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    known, _ = pre.parse_known_args(argv)
    p = make_parser()
    load_yaml_defaults(p, known.config or None)
    a = p.parse_args(argv)
    cfg = PipelineConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(PipelineConfig)})
    pipe = Pipeline(cfg)
    state = pipe.load_state()
    k = len(state["collected"])
    step = pipe.latest_step()
    print(f"run {cfg.name}: iteration {k}, checkpoint step {step}, {len(state['collected'])} collects, "
          f"{len(state['recovered'])} recoveries, {len(state['scripted'])} scripted rounds on disk")

    problems = []
    for label, path in (("training python", cfg.train_python), ("simulator python", cfg.sim_python),
                        ("demo stores", paths.DEMO_STORES), ("norm stats", paths.ASSETS_DIR / cfg.config_name / "towel" / "norm_stats.json"),
                        ("FAST tokenizer", paths.ASSETS_DIR / cfg.config_name / "towel" / "fast_tokenizer")):
        if not Path(path).exists():
            problems.append(f"{label}: {path} is missing")
    if step == 0 and not (paths.DEMO_STORES / "conversion.json").exists():
        problems.append("no checkpoint and no demo stores: run scripts/convert_dataset.py first")
    sources, pool, rec = pipe.data_mix(step)
    print(f"data mix at step {step}: {len(pool)} collect(s), {len(rec)} recovery run(s), {len(sources)} source(s)")
    if a.dry_run:
        export = pipe.newest_export() or pipe.policies / f"step_{step:06d}"
        plan = pipe.plan(k, step, export)
        print(f"iteration {k} trains to step {pipe.train_target(k)} on:")
        for s in sources:
            print(f"  {s.name}: share x scale {s.share * s.weight_scale:.0f}, prioritized {s.prioritized}, "
                  f"advantage {s.fixed_advantage if s.fixed_advantage is not None else s.default_advantage}")
        print(f"then, from {export}:")
        for name, cmd in plan.items():
            print(f"  {name:10s} {shlex.join(map(str, cmd))}")
        for line in problems:
            print("PROBLEM:", line)
        print("dry run:", "ready" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    for line in problems:
        print("PROBLEM:", line)
    if problems:
        return 1
    for res in pipe.run(a.max_iterations):
        print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
