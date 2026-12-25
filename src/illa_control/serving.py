"""Policy server for towel rollouts: websocket, msgpack frames carrying numpy (sim/protocol.py).

RoboEvalSolution's scripts/serve_policy.py with one request -> one response per connection. There, requests from all
connected workers are batched into one forward pass per GPU free-up (BatchedPolicy: a dispatcher thread, compiled
batch buckets, best-of-N over `outs[i*N:(i+1)*N]`); with a single simulator next to the server on a 16 GB card there
is one request in flight, so the batch is always 1 and the same pieces run synchronously:

  defaults + the request's overrides -> `TowelPolicy.infer_request` (input transforms, inpainting anchors, the
  per-request flow settings, best-of-k by the Q head) -> actions_env + the value / Q head outputs.

No JAX import at module level: `StubPolicy` lets the simulator side be exercised without a model.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import numpy as np

from illa_control import constants as C
from illa_control import refs
from illa_control.sim import protocol as P

logger = logging.getLogger("serve")

VALUE_KEYS = ("success_pred", "completion_pred", "stage_pred", "togo_pred", "wm_flow_resid")


def _obs(req: dict, image_keys=C.IMAGE_KEYS) -> dict:
    """A request -> the TowelInputs layout (what training's RepackTransform produces)."""
    cam_to_key = {cam: key for key, cam in C.CAMERA_MAP}  # requests carry camera names (sim/protocol.py)
    obs = {"observation/state": np.asarray(req["state"], np.float32), "task_id": np.int32(req.get("task_id", 0)),
           "episode_step": np.float32(req.get("episode_step", 0))}
    for cam, img in (req.get("images") or {}).items():
        if cam in cam_to_key:
            obs[f"observation/{cam_to_key[cam]}"] = img
    missing = [k for k in image_keys if f"observation/{k}" not in obs]
    if missing:
        raise ValueError(f"request carries no image for {missing}")
    return obs


class ServedPolicy:
    """A TowelPolicy behind the protocol."""

    def __init__(self, policy, *, defaults: dict | None = None, max_candidates: int = 4, rank_coef=None,
                 policy_id: str = "", config_name: str = ""):
        from illa_control import tuning
        from illa_control.policies import towel_policy as tp

        self._tp = tp
        self.policy, self.max_candidates, self.rank_coef = policy, max(1, int(max_candidates)), rank_coef
        # the settings every request must carry (illa_control.tuning), then the server's defaults
        self.defaults = {**tuning.REQUIRED_DEFAULTS, **{k: v for k, v in (defaults or {}).items() if v is not None}}
        self.policy_id, self.config_name = policy_id, config_name

    def metadata(self) -> dict:
        return {"config": self.config_name, "action_horizon": int(self.policy._horizon), "cameras": list(C.CAMERAS),
                "defaults": dict(self.defaults), "per_request_overrides": list(self._tp.PER_REQUEST_OVERRIDES),
                "max_candidates": self.max_candidates, "policy_id": self.policy_id}

    def infer(self, req: dict) -> dict:
        t0 = time.monotonic()
        overrides = self._tp.merge_overrides(self.defaults, req.get("overrides"))
        inp = req.get("inpaint")
        initial = None if not inp else np.asarray(inp["chunk"], np.float32)
        out = self.policy.infer_request(_obs(req), initial_actions=initial, overrides=overrides,
                                        num_candidates=self.max_candidates, rank_coef=self.rank_coef)
        return {"actions_env": np.asarray(out["actions"], np.float32),
                "values": {k: np.asarray(out[k], np.float32) for k in VALUE_KEYS if k in out},
                "infer_ms": (time.monotonic() - t0) * 1000.0,
                "best_of_n": out.get("best_of_n", {})}


class StubPolicy:
    """Answers like a policy server, without a model: for exercising the simulator side.

    "hold": the chunk repeats the current joint state (the arms stay where they are).
    "replay": the recorded targets of a demo episode, from the frame index `episode_step` -- the validated scripted
    fold played through the policy interface."""

    def __init__(self, mode: str = "hold", stores=None, episode_index: int = 0):
        if mode not in ("hold", "replay"):
            raise ValueError(f"unknown stub mode {mode!r}")
        self.mode = mode
        self._horizon = C.ACTION_HORIZON
        if mode == "replay":
            store = refs.roboeval_module("data.store")
            roots = store.list_stores([str(stores)])
            if not roots:
                raise FileNotFoundError(f"no stores under {stores}")
            r = store.StoreReader(roots[0])
            e = r.episodes[int(episode_index)]
            st, n = int(e["start"]), int(e["length"])
            self._actions = np.asarray(r.arrays["actions"][st:st + n], np.float32)

    def metadata(self) -> dict:
        return {"config": f"stub:{self.mode}", "action_horizon": self._horizon, "cameras": list(C.CAMERAS),
                "defaults": {k: 0.0 for k in ("time_threshold_inpaint", "noise_temperature", "cfg_scale")},
                "per_request_overrides": [], "max_candidates": 1, "policy_id": f"stub:{self.mode}"}

    def infer(self, req: dict) -> dict:
        t0 = time.monotonic()
        state = np.asarray(req["state"], np.float32)
        if self.mode == "replay":
            t = min(int(req.get("episode_step", 0)), len(self._actions) - 1)  # past the demo: hold its last target
            chunk = np.zeros((self._horizon, C.ACTION_DIM), np.float32)
            hi = min(t + self._horizon, len(self._actions))
            chunk[: hi - t] = self._actions[t:hi]
            if hi < t + self._horizon:
                chunk[hi - t:] = self._actions[hi - 1]
        else:
            chunk = np.tile(state, (self._horizon, 1)).astype(np.float32)
        values = {"success_pred": np.float32(np.nan), "completion_pred": np.float32(np.nan),
                  "stage_pred": np.full(len(C.STAGES), np.nan, np.float32),
                  "togo_pred": np.full(11, np.nan, np.float32), "wm_flow_resid": np.full(17, np.nan, np.float32)}
        return {"actions_env": chunk, "values": values, "infer_ms": (time.monotonic() - t0) * 1000.0, "best_of_n": {}}


async def serve(policy, host: str, port: int) -> None:
    """Serve until cancelled: `{"type": "ping"}` -> metadata, anything else -> one inference (serialized)."""
    import websockets.asyncio.server as ws_server

    lock = asyncio.Lock()
    loop = asyncio.get_running_loop()

    async def handler(ws):
        logger.info("connection from %s opened", ws.remote_address)
        try:
            async for msg in ws:
                req = P.unpack(msg)
                if req.get("type") == "ping":
                    resp: dict[str, Any] = {"ok": True, "metadata": policy.metadata()}
                else:
                    async with lock:  # one accelerator: one forward pass at a time
                        try:
                            resp = await loop.run_in_executor(None, policy.infer, req)
                        except Exception as e:  # noqa: BLE001 -- reported to the worker, the server stays up
                            logger.exception("inference failed")
                            resp = {"error": repr(e)}
                await ws.send(P.pack(resp))
        except ws_server.ConnectionClosed:
            pass  # the worker went away (an error is reported to it before the close, see above)
        finally:
            logger.info("connection from %s closed", ws.remote_address)

    async with ws_server.serve(handler, host, port, compression=None, max_size=None, ping_interval=None) as server:
        logger.info("serving on %s:%d", host, port)
        await server.serve_forever()


def serve_forever(policy, host: str = "0.0.0.0", port: int = 8765) -> None:
    asyncio.run(serve(policy, host, port))
