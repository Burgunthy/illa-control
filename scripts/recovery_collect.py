#!/usr/bin/env python3
"""Collect hard-case recovery episodes: a collect's failures branched, the policy continuing from the branch.

RoboEvalSolution's recovery cascade (scripts/rollout.py --recover, sim/recovery.py), on scripts/run_eval.py:

    # what would be branched (no simulator): per target its branch point and detector
    <sim venv python> scripts/recovery_collect.py --collect runs/<name>/rollouts/c0_0003_step_001000 --list

    # with the policy server running (scripts/serve_policy.py --checkpoint-dir <export>)
    PYGLET_HEADLESS=1 <sim venv python> scripts/recovery_collect.py \
        --collect runs/<name>/rollouts/c0_0003_step_001000 --out runs/<name>/recovery/r0_0003_step_001000 --server ws://localhost:8765

Targets are the collect's failed rollouts and its successes that skipped a stage; each is branched at the drop of
its own recorded P(success) (or of P(stage j reached) for a stage it never reached, or earlier at a stall event).
Stages: drop, peak (the P(success) maximum before the drop), back2s, reverse (the last second of joint targets
undone), perturb (a random joint offset). A branch replays the recorded targets up to the branch frame, then the
policy takes over; only complete continuations (success with every stage) are stored. The run dir gets DONE and
recovery.json (the collect it branched), which is how scripts/rl_pipeline.py finds it for training.

Runs in the Newton simulator venv. The scripted-takeover stages of the reference (retry / track) are not
implemented: the scripted fold plans from the reset pose only (docs/limits.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Hard-case recovery collection over a collect's failures.")
    p.add_argument("--collect", required=True, help="a collect dir (run_eval.py --record --out ...)")
    p.add_argument("--out", default="", help="run dir of the recovery run (default <collect>/../recovery/<name>)")
    p.add_argument("--server", default="ws://localhost:8765")
    p.add_argument("--stages", default="drop,perturb,reverse,peak,back2s")
    p.add_argument("--max-targets", type=int, default=0, help="failures per collect (0 = all)")
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--list", action="store_true", help="only list the targets that would be branched")
    a = p.parse_args(argv)

    from illa_control.sim import recovery

    if a.list:
        targets = recovery.find_failures(a.collect)
        print(f"{len(targets)} recovery target(s) in {a.collect}")
        for n, f in enumerate(targets):
            reach = {stage: recovery.stage_prefix(f, stage, None) is not None for stage in a.stages.split(",")
                     if stage in ("drop", "peak", "back2s")}  # the deterministic ones
            print(f"  [{n}] {f['variation']:13s} seed {f['seed']:>9d} {f['origin']['target']:8s} "
                  f"detector {f['detector']:8s} t_peak {f['t_peak']:4d} t_drop {f['t_drop']:4d} of {len(f['actions'])} "
                  f"tp {f['origin']['tp']:.2f} | applicable: {[s for s, ok in reach.items() if ok]} (+ reverse, perturb)")
        return 0

    import run_eval

    out = a.out or str(Path(a.collect).resolve().parent.parent / "recovery" / Path(a.collect).name.replace("c0_", "r0_", 1))
    args = ["--server", a.server, "--out", out, "--recover", a.collect, "--recover-stages", a.stages]
    args += ["--no-record"] if a.no_record else ["--record", "--store-success-only"]
    if a.max_targets:
        args += ["--recover-max", str(a.max_targets)]
    return run_eval.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
