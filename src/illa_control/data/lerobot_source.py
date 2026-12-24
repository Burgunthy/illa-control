"""Reading fold_towel_scripted_v1 (LeRobot v3.0), the way lehome_solution reads its LeRobot datasets.

lehome_solution trains straight off `lerobot.datasets.lerobot_dataset.LeRobotDataset` (one per source, wrapped in
MultiDataset). We do the same for the structure -- episode table, features and video locations come from lerobot's
`LeRobotDatasetMetadata` -- and decode the three camera videos ourselves in sequential windows: at this commit lerobot
serves a slice as one `__getitem__` per frame (a video seek each), which is ~50x slower than decoding an episode
block in presentation order. `check_against_lerobot()` shows both give the same frames.

Conventions of this dataset (its README): frame t holds, at one instant, `observation.state` (12 joint angles), the
`action` commanded at that instant (12 joint position targets) and the three camera images of that state. 30 fps.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from illa_control import constants as C

STATE_KEY = "observation.state"
ACTION_KEY = "action"


def to_hwc_u8(x) -> np.ndarray:
    """An image tensor / array (torch or numpy, uint8 or float [0, 1], CHW or HWC) -> HWC uint8."""
    a = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    if np.issubdtype(a.dtype, np.floating):
        a = np.clip(np.round(a * 255.0 if a.max() <= 1.0 else a), 0, 255).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.transpose(a, (1, 2, 0))
    return np.ascontiguousarray(a)


@dataclasses.dataclass
class TowelEpisode:
    """One episode of the dataset in LeRobot layout (arrays only, no torch)."""

    index: int
    state: np.ndarray  # [T, 12] float32
    action: np.ndarray  # [T, 12] float32
    images: dict[str, np.ndarray]  # camera -> [T, H, W, 3] uint8
    labels: dict[str, Any]  # success, fold_ratio, scenario, heading_mode, ... (episode-level)

    def __len__(self) -> int:
        return len(self.state)

    def validate(self, cameras: Sequence[str] = C.CAMERAS) -> None:
        T = len(self)
        if self.state.shape != (T, C.STATE_DIM) or self.action.shape != (T, C.ACTION_DIM):
            raise ValueError(f"episode {self.index}: state {self.state.shape}, action {self.action.shape}")
        for cam in cameras:
            img = self.images[cam]
            if img.shape != (T, *C.IMAGE_SIZE, 3) or img.dtype != np.uint8:
                raise ValueError(f"episode {self.index}: image {cam} has shape {img.shape} ({img.dtype})")


def decode_window(path: Path, first: int, last: int, fps: float) -> np.ndarray:
    """Frames `first` .. `last - 1` (indices on the file's own timeline, frame i at i / fps seconds) of one video
    file, decoded from the key frame before `first`: [last - first, H, W, 3] uint8, RGB."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        if first > 0:
            container.seek(int(first / fps / time_base), stream=stream)
        out = np.zeros((last - first, stream.height, stream.width, 3), np.uint8)
        seen = np.zeros(last - first, bool)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            i = int(round(float(frame.pts * time_base) * fps))
            if i < first:
                continue
            if i >= last:
                break
            out[i - first] = frame.to_ndarray(format="rgb24")
            seen[i - first] = True
    if not seen.all():
        raise RuntimeError(f"{path.name}: frames {np.flatnonzero(~seen)[:5] + first} missing between {first} and {last}")
    return out


class LeRobotTowelSource:
    """Random access to the episodes of a fold_towel LeRobot v3 dataset."""

    def __init__(self, root: str | Path, cameras: Sequence[str] = C.CAMERAS):
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        self.root = Path(root).expanduser().resolve()
        if not (self.root / "meta" / "info.json").exists():
            raise FileNotFoundError(f"{self.root} is not a LeRobot dataset (no meta/info.json)")
        self.meta = LeRobotDatasetMetadata(str(self.root))
        info = self.meta.info
        if info.get("codebase_version") != "v3.0":
            raise ValueError(f"{self.root}: LeRobot codebase {info.get('codebase_version')}, expected v3.0")
        if int(info.get("fps", 0)) != C.FPS:
            raise ValueError(f"{self.root}: {info.get('fps')} fps, the policy runs at {C.FPS}")
        feats = self.meta.features
        for key, dim in ((STATE_KEY, C.STATE_DIM), (ACTION_KEY, C.ACTION_DIM)):
            if list(feats[key]["shape"]) != [dim]:
                raise ValueError(f"{self.root}: {key} has shape {feats[key]['shape']}, expected [{dim}]")
        self.cameras = tuple(cameras)
        for cam in self.cameras:
            if f"observation.images.{cam}" not in self.meta.camera_keys:
                raise ValueError(f"{self.root}: no video feature observation.images.{cam}")
        self.fps = int(info["fps"])
        self.episodes: list[dict] = [dict(e) for e in self.meta.episodes]
        self.tables = self._read_tables()
        self.metrics = self._read_episode_metrics()
        self._check_lengths()

    # ── construction ────────────────────────────────────────────────────────────────────────────────────────
    def _read_tables(self) -> dict[str, np.ndarray]:
        files = sorted((self.root / "data").glob("chunk-*/*.parquet"))
        if not files:
            raise FileNotFoundError(f"{self.root}: no data/chunk-*/file-*.parquet")
        cols = [STATE_KEY, ACTION_KEY, "episode_index", "frame_index"]
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{self.root}: parquet is missing columns {missing}")
        if len(df) != self.meta.total_frames:
            raise ValueError(f"{self.root}: {len(df)} parquet rows, meta says {self.meta.total_frames} frames")
        return {
            "state": np.stack(df[STATE_KEY].to_numpy()).astype(np.float32),
            "action": np.stack(df[ACTION_KEY].to_numpy()).astype(np.float32),
            "episode_index": df["episode_index"].to_numpy().astype(np.int64),
            "frame_index": df["frame_index"].to_numpy().astype(np.int64),
            **{k: np.asarray(df[k].to_numpy().tolist(), np.float32).reshape(len(df))
               for k in ("success", "fold_ratio") if k in df.columns},
        }

    def _read_episode_metrics(self) -> pd.DataFrame:
        """meta/episode_metrics.parquet (written by the dataset's packer): scenario, heading mode, towel pose, ..."""
        path = self.root / "meta" / "episode_metrics.parquet"
        return pd.read_parquet(path).set_index("episode_index") if path.exists() else pd.DataFrame()

    def _check_lengths(self) -> None:
        if len(self.episodes) != self.meta.total_episodes:
            raise ValueError(f"{self.root}: {len(self.episodes)} episodes in the meta table, info says {self.meta.total_episodes}")
        for i, ep in enumerate(self.episodes):
            a, n = int(ep["dataset_from_index"]), int(ep["length"])
            if a != int(ep["dataset_to_index"]) - n:
                raise ValueError(f"{self.root}: episode {i} is not contiguous ({a} .. {ep['dataset_to_index']})")
            if not (self.tables["episode_index"][a:a + n] == i).all():
                raise ValueError(f"{self.root}: parquet rows {a}..{a + n} are not episode {i}")

    # ── access ──────────────────────────────────────────────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.episodes)

    def labels(self, episode_index: int) -> dict[str, Any]:
        """Episode-level labels: the metrics row (scenario, heading_mode, fold_ratio, ...) and the frame columns."""
        a, n = self._slice(episode_index)
        out: dict[str, Any] = {}
        if len(self.metrics) and episode_index in self.metrics.index:
            out.update({k: v for k, v in self.metrics.loc[episode_index].items() if v == v})
        for key in ("success", "fold_ratio"):
            if key in self.tables:
                vals = np.unique(self.tables[key][a:a + n])
                out[key] = bool(vals[0]) if key == "success" else float(vals[0]) if len(vals) == 1 else vals.tolist()
        return out

    def variation(self, episode_index: int) -> str:
        """RoboEval's `variation`: here the towel-pose scenario the episode was drawn from."""
        return str(self.labels(episode_index).get("scenario", ""))

    def _slice(self, episode_index: int) -> tuple[int, int]:
        ep = self.episodes[episode_index]
        return int(ep["dataset_from_index"]), int(ep["length"])

    def episode_arrays(self, episode_index: int) -> dict[str, np.ndarray]:
        a, n = self._slice(episode_index)
        return {"state": self.tables["state"][a:a + n].copy(), "action": self.tables["action"][a:a + n].copy()}

    def video_file(self, episode_index: int, camera: str) -> Path:
        return self.root / self.meta.get_video_file_path(episode_index, f"observation.images.{camera}")

    def _video_spans(self, episode_indices: Sequence[int], camera: str) -> list[tuple[Path, int, list[tuple[int, int, int]]]]:
        """Per video file touched by `episode_indices`: (path, first frame on the file's timeline,
        [(row in the decoded block, episode, length)])."""
        key = f"observation.images.{camera}"
        spans: dict[tuple, dict] = {}
        for i in episode_indices:
            ep = self.episodes[i]
            part = (int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"]))
            first = int(round(float(ep[f"videos/{key}/from_timestamp"]) * self.fps))
            length = int(ep["length"])
            s = spans.setdefault(part, {"first": first, "last": first + length, "eps": []})
            s["first"], s["last"] = min(s["first"], first), max(s["last"], first + length)
            s["eps"].append((i, first, length))
        out = []
        for part, s in spans.items():
            ep = self.episodes[s["eps"][0][0]]
            path = self.root / self.meta.get_video_file_path(s["eps"][0][0], key)
            out.append((path, s["first"], [(i, first - s["first"], n) for i, first, n in s["eps"]]))
        return out

    def iter_episodes(self, episode_indices: Sequence[int] | None = None, block: int = 10) -> Iterator[TowelEpisode]:
        """Episodes in order, decoding `block` episodes of video at a time (bounded memory)."""
        indices = list(range(len(self))) if episode_indices is None else [int(i) for i in episode_indices]
        if block < 1:
            raise ValueError("block must be >= 1")
        for b in range(0, len(indices), block):
            chunk = indices[b:b + block]
            images: dict[int, dict[str, np.ndarray]] = {i: {} for i in chunk}
            for cam in self.cameras:
                for path, first, eps in self._video_spans(chunk, cam):
                    last = first + max(off + n for _, off, n in eps)
                    frames = decode_window(path, first, last, self.fps)
                    for i, off, n in eps:
                        images[i][cam] = frames[off:off + n]
            for i in chunk:
                arrays = self.episode_arrays(i)
                episode = TowelEpisode(i, arrays["state"], arrays["action"], images[i], self.labels(i))
                episode.validate(self.cameras)
                yield episode

    # ── cross-check against lerobot's own decoder ────────────────────────────────────────────────────────────
    def read_frame_lerobot(self, index: int) -> dict:
        """`LeRobotDataset(root)[index]`: lerobot's per-frame path (video seek per frame)."""
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if not hasattr(self, "_ds"):
            self._ds = LeRobotDataset(str(self.root))
        return self._ds[int(index)]

    def check_against_lerobot(self, indices: Sequence[int], atol: float = 1.5) -> list[str]:
        """Compare our frames / arrays with lerobot's at `indices` (global frame indices). Returns the problems."""
        problems = []
        by_episode: dict[int, list[int]] = {}
        for idx in indices:
            by_episode.setdefault(int(self.tables["episode_index"][idx]), []).append(int(idx))
        for ep_idx, idxs in by_episode.items():
            frames = {int(self.tables["frame_index"][idx]): idx for idx in idxs}
            episode = next(self.iter_episodes([ep_idx], block=1))
            for t, idx in frames.items():
                ref = self.read_frame_lerobot(idx)
                for name, ours in (("state", episode.state[t]), ("action", episode.action[t])):
                    theirs = np.asarray(ref[f"observation.{name}" if name == "state" else name], np.float32)
                    if not np.allclose(ours, theirs, atol=1e-5):
                        problems.append(f"frame {idx}: {name} differs (max {np.abs(ours - theirs).max():.2e})")
                for cam in self.cameras:
                    theirs = to_hwc_u8(ref[f"observation.images.{cam}"])
                    err = float(np.abs(episode.images[cam][t].astype(np.float32) - theirs.astype(np.float32)).mean())
                    if err > atol:
                        problems.append(f"frame {idx}: image {cam} mean abs error {err:.2f} > {atol}")
        return problems
