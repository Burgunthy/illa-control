"""Wire protocol between the Newton rollout workers (simulator venv) and the policy server (training venv).

msgpack frames carrying numpy arrays, the format of openpi's `openpi_client.msgpack_numpy` (restated here because
the simulator venv does not have openpi-client); one request -> one response per websocket connection.

  {"type": "ping"}  ->  {"ok": true, "metadata": {...}}                 (first thing a worker sends)
  request   {"state": f32[12], "images": {cam: u8[H, W, 3]}, "task_id": int,
              "episode_step": int (policy steps since the reset; the value / Q heads' time input),
              "inpaint": None | {"chunk": f32[n, 12] absolute joint targets, "executed": int, "keep": int},
              "overrides": {server-side inference settings (ILLA tuning.SERVER_KEYS)}}
  response  {"actions_env": f32[30, 12] absolute joint targets, "values": {success_pred, completion_pred, stage_pred,
              togo_pred, wm_flow_resid}, "infer_ms": float, "best_of_n": {...} when candidates were ranked}
            or {"error": "<repr>"}

Workers only send raw simulator observations; all representation logic is the server's (RoboEval:
scripts/serve_policy.py). The simulator venv has numpy + msgpack + websockets, nothing else of the training stack.
"""

from __future__ import annotations

import functools

import msgpack
import numpy as np


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


pack = functools.partial(msgpack.packb, default=pack_array)
unpack = functools.partial(msgpack.unpackb, object_hook=unpack_array)


def make_request(state: np.ndarray, images: dict[str, np.ndarray], episode_step: int, *, inpaint: dict | None = None,
                 overrides: dict | None = None, task_id: int = 0) -> dict:
    """A policy request from a simulator observation (images uint8 HWC; CHW / float are accepted by the server)."""
    if np.asarray(state).shape != (12,):
        raise ValueError(f"state has shape {np.asarray(state).shape}, expected (12,)")
    return {
        "state": np.asarray(state, np.float32),
        "images": {cam: np.asarray(img) for cam, img in images.items()},
        "task_id": int(task_id),
        "episode_step": int(episode_step),
        "inpaint": inpaint,
        "overrides": dict(overrides or {}),
    }


def make_inpaint(chunk: np.ndarray, executed: int, keep: int) -> dict | None:
    """The anchors of the next request: the unexecuted tail of the previous chunk (absolute joint targets)."""
    keep = int(keep)
    if chunk is None or keep <= 0:
        return None
    tail = np.asarray(chunk, np.float32)[int(executed): int(executed) + keep]
    return None if len(tail) == 0 else {"chunk": tail, "executed": int(executed), "keep": len(tail)}


def response_arrays(resp: dict) -> tuple[np.ndarray, dict]:
    """(actions [30, 12] float32, values) of a response; raises on a server error or a malformed chunk."""
    if "error" in resp:
        raise RuntimeError(f"policy server error: {resp['error']}")
    actions = np.asarray(resp["actions_env"], np.float32)
    if actions.ndim != 2 or actions.shape[1] != 12 or not np.isfinite(actions).all():
        raise RuntimeError(f"malformed action chunk from the policy server: {actions.shape}")
    return actions, {k: v for k, v in (resp.get("values") or {}).items()}
