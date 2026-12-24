#!/usr/bin/env python3
"""Towel rollouts in the Newton simulator against a policy server: evaluation, data collection, scripted rounds,
recovery branches. Runs in the simulator venv (in-hand), like RoboEvalSolution's scripts/rollout.py in its .venv-sim:

    PYGLET_HEADLESS=1 /media/jth/p31/projects/in-hand/isaac-newton/.venv/bin/python scripts/run_eval.py \
        --server ws://localhost:8765 --out runs/eval_x --episodes 10 --scenario all            # evaluate / collect
    ... scripts/run_eval.py --server ws://localhost:8765 --out runs/<name>/rollouts/c0_0001_step_000500 \
        --episodes 50 --record --param-search runs/<name>/param_search.json                     # a collect
    ... scripts/run_eval.py --out runs/<name>/scripted/g0001_00 --scripted --episodes 20                       # scripted round
    ... scripts/run_eval.py --server ... --out runs/<name>/recovery/r0_0001_step_000500 --recover <collect> --record

* every episode: the dataset's success rule from the privileged state (sim/metrics.py), the 13 metrics, the score
  (towel_score.episode_score); with --record its frames go into an rbe store under <out>/stores/w00 for training
* --param-search: each episode's inference settings are a Thompson draw for its scenario (illa_control/tuning.py) and
  its score feeds the posterior; --best / --settings run fixed settings
* <out>/episodes.jsonl, <out>/summary.json, the DONE marker; an episode that crashes counts as a failure ("error")

One simulator per process (the policy server shares the GPU); `--episodes` counts per scenario.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illa_control import constants as C  # noqa: E402
from illa_control import paths, refs, towel_score as ts, tuning  # noqa: E402


def _json_or_none(text: str) -> dict | None:
    return json.loads(text) if text else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Towel rollouts in Newton against a policy server.")
    p.add_argument("--server", default="ws://localhost:8765")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=10, help="per scenario")
    p.add_argument("--scenario", default="all", help="all | a scenario of gen_towel_dataset.SCENARIOS")
    p.add_argument("--seed-start", type=int, default=1_000_000)
    p.add_argument("--record", dest="record", action="store_true", default=True)
    p.add_argument("--no-record", dest="record", action="store_false", help="metrics only: no stores")
    p.add_argument("--store-success-only", action="store_true")
    p.add_argument("--scripted", action="store_true", help="the validated scripted fold (no policy actions)")
    p.add_argument("--heading", default="", help="scripted: force one heading mode (else none, full, yaw in order)")
    p.add_argument("--no-prescreen", action="store_true", help="scripted: no physics-only screen of the modes")
    p.add_argument("--recover", default="", help="a collect dir: recovery branches of its failures")
    p.add_argument("--recover-max", type=int, default=0, help="failures per collect (0 = all)")
    p.add_argument("--recover-stages", default="drop,perturb,reverse,peak,back2s")
    p.add_argument("--param-search", default="", help="json path: Thompson sampling over the inference settings")
    p.add_argument("--best", default="", help="json path: fixed per-scenario settings ({\"best\": {scenario: {...}}})")
    p.add_argument("--settings", default="", help="json: fixed settings for every episode")
    p.add_argument("--client", default="", help="json: rollout-side settings, overriding (replan, keep, exec_speed, stall_boost)")
    p.add_argument("--serve", default="", help="json: server-side settings, overriding")
    p.add_argument("--reference", default="", help="assets dir holding reference.json (default: the towel assets)")
    p.add_argument("--max-episodes-total", type=int, default=0)
    a = p.parse_args(argv)

    from illa_control.sim import recovery, rollout
    from illa_control.sim.towel_env import TowelSimEnv

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("DONE", "summary.json"):
        (out / stale).unlink(missing_ok=True)
    scenarios = list(C.VARIATIONS) if a.scenario == "all" else [s for s in a.scenario.split(",") if s]
    unknown = [s for s in scenarios if s not in C.VARIATIONS]
    if unknown:
        raise SystemExit(f"unknown scenario(s) {unknown}; choose from {C.VARIATIONS}")
    if a.scripted:
        client = None if a.server == "none" else rollout.PolicyClient(a.server)
    elif a.server != "none":
        client = rollout.PolicyClient(a.server)
    else:
        client = None
    env = TowelSimEnv(render=a.record)
    reference = ts.load_reference(a.reference or paths.ASSETS_DIR / "pi05_towel", "towel")
    args = rollout.RolloutArgs(record=a.record, store_success_only=a.store_success_only, prescreen=not a.no_prescreen,
                               policy=(client.metadata.get("policy_id", "") if client else "scripted"), reference=reference)
    worker = rollout.RolloutWorker(env, client, args)

    search = tuning.make_search(seed=a.seed_start) if a.param_search else None
    ps_path = Path(a.param_search) if a.param_search else None
    if search is not None and ps_path.exists():
        search = tuning.ParamSearch.load(ps_path, seed=a.seed_start)
    fixed = tuning.default_settings()
    if a.settings:
        fixed.update(_json_or_none(a.settings) or {})
    best = recovery.best_settings_by_variation(a.best)
    client_fixed = _json_or_none(a.client) or {}
    serve_fixed = _json_or_none(a.serve) or {}

    # jobs
    jobs: list[dict] = []
    if a.recover:
        targets = recovery.find_failures(a.recover)
        if a.recover_max:
            targets = targets[: a.recover_max]
        rng = np.random.default_rng(a.seed_start)
        for chain_i, f in enumerate(targets):
            for stage in a.recover_stages.split(","):
                sp = recovery.stage_prefix(f, stage, rng)
                if sp is None:
                    continue
                s = {**tuning.default_settings(), **best.get(f["variation"], {})}
                job = recovery.make_job(f, stage, s, sp[0], sp[1], job_id=f"r{chain_i}_{stage}")
                job["overrides"] = {**job["overrides"], **serve_fixed}
                job["client"] = {**job["client"], **client_fixed}
                jobs.append(job)
    else:
        k = 0
        while k < a.episodes:
            for v in scenarios:
                jobs.append({"variation": v, "seed": a.seed_start + k, "job_id": f"{v}_{k}", "heading": a.heading or None,
                             **({"scripted": "fold"} if a.scripted else {})})
            k += 1
    if a.max_episodes_total:
        jobs = jobs[: a.max_episodes_total]

    store_mod = refs.roboeval_module("data.store")
    writer = None
    if a.record:
        writer = store_mod.StoreWriter(out / "stores" / "w00", cameras=C.CAMERAS, fps=C.FPS,
                                       info={"source": "scripted" if a.scripted else ("recovery" if a.recover else "rollout"),
                                             "server_metadata": client.metadata if client else None, "run": str(out)})
    episodes: list[dict] = []
    t_all = time.time()
    for n_done, job in enumerate(jobs):
        # the episode's inference settings (a recovery job brings its own)
        if not a.recover:
            if search is not None:  # a Thompson draw for this episode's scenario
                settings = search.sample(job["variation"])
            else:
                settings = {**fixed, **best.get(job["variation"], {})}
            client_p, server_p = tuning.split(settings)
            job["client"] = {**client_p, **client_fixed}
            job["overrides"] = {**server_p, **serve_fixed}
        if client is not None:  # the server's defaults for the settings every request must carry
            job["overrides"] = {k: v for k, v in job["overrides"].items() if v is not None}
            for k in ("time_threshold_inpaint", "noise_temperature", "cfg_scale"):
                job["overrides"].setdefault(k, client.metadata["defaults"][k])
        t0 = time.time()
        try:
            ep, rec = worker.run(job)
        except Exception:  # noqa: BLE001 -- an error episode counts as a failure, the run goes on
            ep = {"family": C.FAMILY, "variation": job.get("variation", ""), "seed": job.get("seed"),
                  "termination": "error", "success": False, "steps": 0, "error": traceback.format_exc(limit=8),
                  "metrics": {k: 0.0 for k in ts.METRIC13}, "score_ep": {"score": 0.0}, "job_id": job.get("job_id"),
                  "overrides": job.get("overrides") or {}, "client": job.get("client") or {}}
            rec = None
            print(f"[{n_done + 1}/{len(jobs)}] {job.get('job_id')}: ERROR\n{ep['error']}", flush=True)
        ep["wall_total_s"] = time.time() - t0
        ep["overrides"] = job.get("overrides") or {}
        if "client" not in ep:
            ep["client"] = job.get("client") or {}
        keep = not a.store_success_only or bool(ep.get("success"))
        if a.recover and keep:
            keep = recovery.counts(ep)
        if writer is not None and rec is not None and keep and len(rec[0]["actions"]) > 0:
            ep["store"] = str(writer.root)
            ep["store_episode_index"] = rollout.episode_to_store(writer, ep, rec[0], rec[1])
            writer.flush()
        episodes.append(ep)
        if search is not None and ep.get("termination") != "error":
            search.update(job["variation"], {**(job.get("overrides") or {}), **(job.get("client") or {})},
                          reward=float(ep["score_ep"]["score"]), weight=1.0)
        with open(out / "episodes.jsonl", "a") as f:
            f.write(json.dumps(_jsonable(ep), allow_nan=True) + "\n")
        m = ep.get("metrics") or {}
        print(f"[{n_done + 1}/{len(jobs)}] {job.get('job_id')}: {ep['termination']:8s} score {ep['score_ep']['score']:.3f} "
              f"tp {m.get('tp', 0):.2f} steps {ep.get('steps', 0)} calls {ep.get('policy_calls', 0)} "
              f"{ep.get('wall_total_s', 0):.1f}s", flush=True)
    if writer is not None:
        writer.close()
    if client is not None:
        client.close()
    env.close()
    if a.recover:  # pairs the run with the collect it branched (training: flywheel.recovery_runs)
        (out / "recovery.json").write_text(json.dumps(
            {"collect": Path(a.recover).resolve().name, "stages": [s for s in a.recover_stages.split(",") if s]}, indent=1))

    ok = [e for e in episodes if e.get("termination") not in ("error", "skipped")]
    summary = {
        "episodes": len(episodes), "usable": len(ok),
        "errors": sum(e.get("termination") == "error" for e in episodes),
        "skipped": sum(e.get("termination") == "skipped" for e in episodes),
        "success_rate": float(np.mean([e["success"] for e in ok])) if ok else None,
        "score": float(np.mean([e["score_ep"]["score"] for e in ok])) if ok else None,
        "per_variation": {v: {"episodes": len([e for e in ok if e["variation"] == v]),
                              "success_rate": float(np.mean([e["success"] for e in ok if e["variation"] == v]))
                              if any(e["variation"] == v for e in ok) else None}
                          for v in scenarios},
        "recorded": a.record, "policy": args.policy, "server": a.server if client else None,
        "recovery": a.recover, "scripted": a.scripted, "wall_s": time.time() - t_all, "run": str(out),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    if search is not None:
        search.save(out / "param_search.json")
        (out / "param_search_best.json").write_text(json.dumps(
            {"best": {v: _jsonable(search.best(v)) for v in C.VARIATIONS}}, indent=1))
    (out / "DONE").touch()
    print(json.dumps(_jsonable(summary), indent=1))
    return 0


def _jsonable(value):
    import dataclasses as _dc

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if _dc.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(_dc.asdict(value))
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
