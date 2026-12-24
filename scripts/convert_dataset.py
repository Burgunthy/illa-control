#!/usr/bin/env python3
"""Convert the scripted towel-fold dataset (LeRobot v3) into towel stores for training.

    .venv/bin/python scripts/convert_dataset.py                     # ../antigravity-robotics/data/fold_towel_scripted_v1 -> data/stores/demos
    .venv/bin/python scripts/convert_dataset.py --src <lerobot_root> --out <dir> [--episodes-per-store 20] [--jpeg-quality 95]
    .venv/bin/python scripts/convert_dataset.py --verify-only      # read the stores back and compare with the dataset

Mirrors RoboEvalSolution/scripts/convert_dataset.py (released demos -> rbe stores). The result is what
`pi05_towel` trains its BC warm-up on (TowelDataConfig.sources) and what scripts/prepare_assets.py computes the
normalization statistics from. Re-running is a no-op unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illa_control import paths  # noqa: E402
from illa_control.data.convert import convert_dataset, verify_stores  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Convert fold_towel_scripted_v1 (LeRobot v3) into towel stores.")
    p.add_argument("--src", default="", help="LeRobot dataset root (default: the antigravity-robotics dataset)")
    p.add_argument("--out", default=str(paths.DEMO_STORES), help="output directory (default data/stores/demos)")
    p.add_argument("--episodes-per-store", type=int, default=20)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--block", type=int, default=10, help="episodes decoded per video pass")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="only run the read-back check on --out")
    a = p.parse_args(argv)

    if not a.verify_only:
        summary = convert_dataset(a.src or paths.dataset_root(), a.out, episodes_per_store=a.episodes_per_store,
                                  jpeg_quality=a.jpeg_quality, block=a.block, overwrite=a.overwrite)
        print(json.dumps(summary, indent=1))
    problems = verify_stores(a.out)
    for line in problems:
        print("MISMATCH:", line)
    print("verify:", "stores match the dataset (state, action, decoded frames)" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
