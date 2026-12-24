"""fold_towel_scripted_v1 (LeRobot v3) -> towel stores in RoboEvalSolution's rbe format.

RoboEvalSolution converts every LeRobot dataset it trains on into "rbe stores" (roboeval_solution.data.store: numpy
arrays + JPEG blobs, random access to any frame without video decoding) and its whole RL loop -- dataset, advantage
recompute, recovery, flywheel -- reads and writes that format. We keep it, so those parts run unmodified:

    <out>/part_000/      one store per `episodes_per_store` episodes
        meta.json       format, fps, cameras, array specs, info
        episodes.json   per episode: start, length, family, variation (the towel-pose scenario), success, source ...
        arrays/state.npy [N, 12]   observation.state, joint angles
        arrays/state_gripper.npy [N, 2]   the two gripper joints (columns 5 and 11)
        arrays/actions.npy [N, 12]  the commanded joint targets = the model's action (absolute; no delta transform)
        arrays/reward.npy [N]       1 on the frame the fold is complete (episode end), else 0
        images/<cam>.bin + offsets  JPEG frames of the three cameras

Demos carry no per-frame metrics / stage flags (the LeRobot dataset has none), so like RoboEval's released demos
they train the action loss and the completion target only (roboeval_solution.data.value_targets.demo_values).
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import refs
from illa_control.data.lerobot_source import LeRobotTowelSource

SOURCE = "fold_towel_scripted_v1"
SUMMARY = "conversion.json"


def _store_module():
    return refs.roboeval_module("data.store")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and value != value:
        return None
    return value


def episode_info(episode, root: Path) -> dict[str, Any]:
    """The store's episodes.json entry of a scripted demo (before start / length are added by the writer)."""
    labels = episode.labels
    return {
        "family": C.FAMILY,
        "variation": str(labels.get("scenario", "")),
        "success": bool(labels.get("success", True)),
        "source": "demo",
        "src_dataset": str(root),
        "src_episode_index": int(episode.index),
        "seed": int(labels["seed"]) if "seed" in labels else None,
        "fold_ratio": float(labels.get("fold_ratio", np.nan)),
        "heading_mode": labels.get("heading_mode"),
        "budget_steps": C.BUDGET_STEPS,
    }


def episode_arrays(episode) -> dict[str, np.ndarray]:
    T = len(episode)
    reward = np.zeros(T, np.float32)
    if episode.labels.get("success", True):
        reward[-1] = 1.0  # the fold is complete at the episode's last frame
    return {
        "state": np.asarray(episode.state, np.float32),
        "state_gripper": np.asarray(episode.state[:, C.GRIPPER_DIMS], np.float32),
        "actions": np.asarray(episode.action, np.float32),
        "reward": reward,
    }


def convert_dataset(
    src_root: str | Path,
    out_dir: str | Path,
    *,
    episodes_per_store: int = 20,
    jpeg_quality: int = 95,
    episode_indices: Sequence[int] | None = None,
    cameras: Sequence[str] = C.CAMERAS,
    block: int = 10,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write the demo stores under `out_dir` and return the summary (also written to <out_dir>/conversion.json)."""
    store = _store_module()
    src = LeRobotTowelSource(src_root, cameras)
    out = Path(out_dir)
    if (out / SUMMARY).exists() and not overwrite:
        summary = json.loads((out / SUMMARY).read_text())
        if summary.get("source_episodes") == len(src) and summary.get("episodes") == len(episode_indices or src):
            print(f"{out}: already converted ({summary['episodes']} episodes); pass --overwrite to redo")
            return summary
    out.mkdir(parents=True, exist_ok=True)
    for old in sorted(out.glob("part_*")):  # a previous conversion: replaced
        if old.is_dir():
            shutil.rmtree(old)
    t0 = time.time()
    stores: list[Path] = []
    episodes, frames, n_bytes = 0, 0, 0
    writer = None
    for episode in src.iter_episodes(episode_indices, block=block):
        if writer is None:
            part = len(stores)
            root = out / f"part_{part:03d}"
            writer = store.StoreWriter(root.with_name(root.name + ".partial"), cameras=cameras, fps=C.FPS, info={
                "source": SOURCE, "family": C.FAMILY, "task": C.TASK, "robot_type": "so101_dual",
                "model_image_keys": dict(zip(cameras, C.IMAGE_KEYS, strict=True)),
                "joint_names": list(C.MOTOR_NAMES), "dataset_root": str(src.root),
            })
        images = {cam: [store.encode_jpeg(img, jpeg_quality) for img in episode.images[cam]] for cam in cameras}
        writer.add_episode(episode_arrays(episode), images, episode_info(episode, src.root))
        episodes, frames = episodes + 1, frames + len(episode)
        n_bytes += sum(len(b) for cam in cameras for b in images[cam])
        if episodes % episodes_per_store == 0:
            writer.close()
            final = root.with_name(root.name)
            root.with_name(root.name + ".partial").rename(final)
            stores.append(final)
            writer = None
            print(f"  {final.name}: {episodes} episodes, {frames} frames, {n_bytes / 1e9:.2f} GB of JPEG "
                  f"({time.time() - t0:.0f}s)", flush=True)
    if writer is not None:  # the last, smaller store
        root = out / f"part_{len(stores):03d}"
        writer.close()
        root.with_name(root.name + ".partial").rename(root)
        stores.append(root)
    summary = {
        "source": SOURCE, "dataset_root": str(src.root), "episodes": episodes, "frames": frames,
        "source_episodes": len(src), "stores": [s.name for s in stores], "cameras": list(cameras),
        "image_size": list(C.IMAGE_SIZE), "jpeg_quality": jpeg_quality, "jpeg_bytes": n_bytes,
        "variations": {v: int(sum(src.variation(i) == v for i in (episode_indices or range(len(src))))) for v in C.VARIATIONS},
        "seconds": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / SUMMARY).write_text(json.dumps(_jsonable(summary), indent=1))
    return summary


def verify_stores(out_dir: str | Path, n: int = 8, seed: int = 0) -> list[str]:
    """Read back the stores and compare state / action / one decoded image per sampled episode with the LeRobot
    dataset. Returns the problems (empty = ok)."""
    store = _store_module()
    roots = store.list_stores([Path(out_dir)])
    if not roots:
        return [f"{out_dir}: no stores"]
    first = store.StoreReader(roots[0], load_arrays=False)
    src = LeRobotTowelSource(Path(first.meta["info"]["dataset_root"]), tuple(first.meta["cameras"]))
    problems = []
    rng = np.random.default_rng(seed)
    readers = [store.StoreReader(r) for r in roots]
    eps = [(ri, ei) for ri, r in enumerate(readers) for ei in range(len(r.episodes))]
    for k in rng.choice(len(eps), size=min(n, len(eps)), replace=False).tolist():
        ri, ei = eps[k]
        r, e = readers[ri], readers[ri].episodes[ei]
        st, n = int(e["start"]), int(e["length"])
        want = src.episode_arrays(int(e["src_episode_index"]))  # LeRobot names: state, action
        for key in ("state", "actions"):
            theirs = want["action" if key == "actions" else key]
            got = r.arrays[key][st:st + n]
            if got.shape != theirs.shape or not np.array_equal(got, theirs):
                problems.append(f"{r.root.name} ep {ei}: {key} differs from the dataset")
        t = int(rng.integers(n))
        ours = r.image(src.cameras[0], st + t)
        theirs = next(src.iter_episodes([int(e["src_episode_index"])], block=1)).images[src.cameras[0]][t]
        err = float(np.abs(ours.astype(np.float32) - theirs.astype(np.float32)).mean())
        if err > 1.5:
            problems.append(f"{r.root.name} ep {ei} frame {t}: {src.cameras[0]} mean abs error {err:.2f}")
    return problems
