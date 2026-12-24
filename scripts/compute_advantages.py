#!/usr/bin/env python3
"""Recompute score-exact advantages over the rollout pool (RoboEvalSolution scripts/compute_advantages.py).

    .venv/bin/python scripts/compute_advantages.py --pool runs/<name>/rollouts/c0_0003_step_000200 [...] \
        --newest runs/<name>/rollouts/c0_0005_step_000400 --state runs/<name> --round 5
    .venv/bin/python scripts/compute_advantages.py --pool <collects> --newest <collect> --state <dir> \
        --extra runs/<name>/recovery/r0_0003_step_000200      # recovery runs get advantages from the pool's fits

Writes arrays/advantage.npy (+ togo_td.npy) into every pool store, <run>/alpha.json, <run>/adv_meta.json and
<state>/advantages_round_<K>.json. The RL pipeline (scripts/rl_pipeline.py) calls this before every training round.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pool", nargs="+", required=True, help="rollout run dirs, oldest first")
    p.add_argument("--newest", required=True, help="the newest collect (added / moved last)")
    p.add_argument("--extra", nargs="*", default=[], help="recovery runs: advantages from the pool's fits only")
    p.add_argument("--state", required=True, help="runs/<name>: score_weights.jsonl + advantages_round_<K>.json")
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.95, help="GAE lambda (0.95 ~ 1 s: local credit)")
    p.add_argument("--ema", type=float, default=0.2, help="EMA of the held head predictions")
    p.add_argument("--clip", type=float, default=2.0)
    p.add_argument("--tp-weight", type=float, default=3.0, help="multiplier on the task-progression weight")
    p.add_argument("--pos-threshold", type=float, default=0.2,
                   help="subtracted from the normalised advantage: frames below it get the neutral advantage token")
    p.add_argument("--completion-weight", type=float, default=0.3, help="completion shaping reward weight")
    p.add_argument("--togo-lam", type=float, default=0.995, help="lambda of the TD togo targets")
    p.add_argument("--alpha-prior-episodes", type=int, default=30)
    p.add_argument("--g-ema", type=float, default=0.5)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--reference", default="", help="assets dir holding reference.json (default: the towel assets)")


def main(argv=None) -> int:
    from illa_control import paths, towel_score as ts
    from illa_control.rl.advantages import compute_advantages

    p = argparse.ArgumentParser(description="Score-exact advantages over recorded rollout runs.")
    add_arguments(p)
    a = p.parse_args(argv)
    kw = {k: v for k, v in vars(a).items()
          if k not in ("pool", "newest", "extra", "state", "round", "reference", "n_boot")}
    diag = compute_advantages(a.pool, a.newest, a.state, round_no=a.round, extra=a.extra, n_boot=a.n_boot,
                              reference=ts.load_reference(a.reference or paths.ASSETS_DIR / "pi05_towel", "towel"), **kw)
    print(f"{'run':40s} {'eps':>5s} {'succ':>5s} {'alpha':>6s} {'%A>=0':>6s} {'meanA':>7s}")
    for k, v in diag.items():
        if isinstance(v, dict) and "episodes" in v:
            print(f"{k:40s} {v['episodes']:5d} {v['success']:5.2f} {v['alpha']:6.3f} "
                  f"{100 * v['pct_positive_frames']:6.1f} {v['mean_adv']:+7.3f}")
    print(f"sigma = {diag['sigma']:.4f}; recovery {diag['recovery']}; diagnostics -> {Path(a.state) / f'advantages_round_{a.round}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
