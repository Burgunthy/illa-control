"""The RL flywheel of the towel policy: BC warm-up -> collect -> recovery -> scripted round -> advantages -> train -> ...

RoboEvalSolution's scripts/rl_loop.py + training/flywheel.py, with the roles of its two machines collapsed into one
sequential loop, because a 16 GB card runs either the trainer or (a 5.7 GB policy + the Newton simulator), not both:

    for k in range(num_iterations):
        warm-up (k = 0)   train.py on the scripted demos to warmup_steps                      [whole GPU]
        export            the newest checkpoint step -> runs/<name>/policies/step_<S>          (bf16 + assets)
        collect k         policy server + run_eval.py --record --param-search (Thompson draws) [server ~55 % + sim]
        recovery k        the collect's failures branched (run_eval.py --recover)
        scripted round    a generation of scripted folds (run_eval.py --scripted), full-reward successes
        stop the server
        advantages        scripts/compute_advantages.py over the pool (+ recovery runs)
        train k           train.py to warmup + (k + 1) * steps_per_iteration on the new mix    [whole GPU]

What is the reference's and runs unmodified: the data mix (flywheel.build_sources: demos at a fixed advantage,
one advantage-prioritised source per collect and per recovery run, one per scripted generation, LeHome share
decay), the policy export (distributed.export), the trainer (scripts/train.py), the Thompson sampler
(tuning.param_search). What is ours: the rollouts (illa_control.sim), the score and advantages
(towel_score, rl.advantages), the inference search space (tuning) and this loop's bookkeeping.

State is runs/<name>/state.json, so the loop stops and resumes anywhere. With a second GPU / machine run the
reference's trainer + collector roles instead (same directory layout: runs/<name>/{rollouts,recovery,scripted}).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from illa_control import paths

SCRIPTS = paths.REPO / "scripts"


@dataclasses.dataclass
class PipelineConfig:
    """Every field is a flag of scripts/rl_pipeline.py; configs/rl_pipeline_towel.yaml holds the defaults."""

    name: str = "towel_rl"
    config_name: str = "pi05_towel"
    runs_dir: Path = paths.RUNS
    # warm-up (the first training round: BC on the scripted demos)
    warmup_steps: int = 2000
    # RL cycle
    num_iterations: int = 20
    steps_per_iteration: int = 1000
    batch_size: int = 96  # RoboEval's H200 batch; peak LR scales with sqrt(batch / 96) when it is changed
    peak_lr: float = 0.0  # 0 = the config's (for 96); with another batch scale it by sqrt(new / 96), the Adam rule
    num_workers: int = 12
    # rollout collection (one simulator next to the policy server)
    episodes_per_scenario: int = 25  # per collect; four scenarios -> 100 episodes
    scenario: str = "all"
    seed_base: int = 1_000_000
    # scripted round between collects (0 = off)
    scripted_episodes: int = 5
    # recovery of the previous collect's failures
    recover: bool = True
    recover_stages: str = "drop,perturb,reverse,peak,back2s"
    # data mix (RoboEval flywheel.DataRefreshConfig)
    demo_weight: float = 0.5  # the demos' sample share (0 = demos not trained on)
    demo_advantage: float = -1.0  # every demo frame at this advantage: a low-advantage behaviour CFG steers away from
    rollout_decay: float = 0.8  # sample share of a collect / recovery run / generation x this per round
    pool_window: int = 6  # newest N collects
    recovery_window: int = 6
    scripted_window: int = 8
    # advantages (scripts/compute_advantages.py)
    adv_lam: float = 0.95
    tp_weight: float = 3.0
    pos_threshold: float = 0.2
    completion_weight: float = 0.3
    # online inference tuning: every rollout a Thompson draw for its scenario
    param_search: bool = True
    # serving (the simulator gets the rest of the card)
    port: int = 8765
    serve_mem_fraction: float = 0.55
    max_candidates: int = 4
    server_timeout_s: float = 1800.0
    # logging
    wandb_enabled: bool = False
    sim_python: Path = paths.newton_python()
    train_python: Path = paths.REPO / ".venv" / "bin" / "python"


def load_yaml_defaults(parser, path: str | None) -> None:
    """`--config <yaml>`: its keys (flag names with underscores) become the parser's defaults; unknown keys error."""
    import yaml

    if not path:
        return
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    actions = {a.dest: a for a in parser._actions}
    unknown = sorted(set(cfg) - set(actions))
    if unknown:
        raise SystemExit(f"{path}: unknown keys {unknown}")
    for key, value in cfg.items():
        actions[key].required = False
    parser.set_defaults(**{k: (Path(v) if isinstance(actions[k].default, Path) else v) for k, v in cfg.items()})


class Server:
    """scripts/serve_policy.py as a background process with a log file, stopped with its process group."""

    def __init__(self, cfg: PipelineConfig, export: Path, log_path: Path, score_weights: Path | None):
        self.cfg, self.log_path = cfg, log_path
        self.export = export
        self.cmd = [str(cfg.train_python), str(SCRIPTS / "serve_policy.py"), "--config-name", cfg.config_name,
                    "--checkpoint-dir", str(export), "--host", "127.0.0.1", "--port", str(cfg.port),
                    "--max-candidates", str(cfg.max_candidates)]
        if score_weights is not None:
            self.cmd += ["--score-weights", str(score_weights)]
        self.env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="true",  # cap JAX: the simulator shares the card
                        XLA_PYTHON_CLIENT_MEM_FRACTION=str(cfg.serve_mem_fraction))
        self.p: subprocess.Popen | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        self.p = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env=self.env, start_new_session=True)
        deadline = time.time() + self.cfg.server_timeout_s
        while True:
            if self.p.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"policy server failed to start, see {self.log_path}")
            if "serving on" in self.log_path.read_text(errors="replace"):
                return
            time.sleep(2.0)

    def stop(self) -> None:
        if self.p is not None and self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
        self.p = None


class Pipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.run_dir = Path(cfg.runs_dir) / cfg.name
        self.policies = self.run_dir / "policies"
        self.checkpoints = paths.CHECKPOINT_DIR / cfg.config_name / cfg.name
        (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "configs").mkdir(parents=True, exist_ok=True)

    # ── state ────────────────────────────────────────────────────────────────────────────────────────────────────
    @property
    def state_path(self) -> Path:
        return self.run_dir / "state.json"

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"exports": [], "collected": [], "recovered": [], "scripted": [], "trained": []}

    def save_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, self.state_path)

    def latest_step(self) -> int:
        steps = [int(p.name) for p in self.checkpoints.glob("[0-9]*") if p.is_dir() and (p / "params").exists()]
        return max(steps) if steps else 0

    def newest_export(self) -> Path | None:
        exports = sorted(p for p in self.policies.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp")
                         and (p / "params").exists())
        return exports[-1] if exports else None

    # ── the pieces of an iteration ──────────────────────────────────────────────────────────────────────────────
    def collect_dir(self, k: int, step: int) -> Path:
        return self.run_dir / "rollouts" / f"c0_{k:04d}_step_{step:06d}"

    def recovery_dir(self, k: int, step: int) -> Path:
        return self.run_dir / "recovery" / f"r0_{k:04d}_step_{step:06d}"

    def scripted_dir(self, k: int) -> Path:
        return self.run_dir / "scripted" / f"g{k:04d}_00"

    def sim_cmd(self, *args) -> list[str]:
        return [str(self.cfg.sim_python), str(SCRIPTS / "run_eval.py"), *(str(a) for a in args)]

    def train_target(self, k: int) -> int:
        """Iteration k trains to this step before it collects: k = 0 is the warm-up, then one round per iteration."""
        return self.cfg.warmup_steps + k * self.cfg.steps_per_iteration

    def data_mix(self, step: int):
        """The training sources at `step`: the reference's flywheel mix over the collects, recovery runs and
        scripted generations on disk -> (sources, pool, recovery runs)."""
        from illa_control import refs

        flywheel = refs.roboeval_module("training.flywheel")
        refresh = flywheel.DataRefreshConfig(
            run_dir=str(self.run_dir), pool_window=self.cfg.pool_window, steps_per_decay=self.cfg.steps_per_iteration,
            demo_weight=self.cfg.demo_weight, demo_advantage=self.cfg.demo_advantage, rollout_decay=self.cfg.rollout_decay,
            python=str(self.cfg.train_python), recovery_window=self.cfg.recovery_window,
            scripted_window=self.cfg.scripted_window)
        pool = flywheel.current_pool(self.run_dir, self.cfg.pool_window)
        rec = flywheel.recovery_runs(self.run_dir, self.cfg.recovery_window)
        scr = flywheel.scripted_runs(self.run_dir)

        from illa_control.configs import get_config

        base = list(get_config(self.cfg.config_name).data.sources)  # the scripted demos
        return flywheel.build_sources(base, refresh, pool, step, rec, scr), pool, rec

    def plan(self, k: int, step: int, export: Path) -> dict[str, list[str]]:
        """The commands of iteration k after the policy of `step` was exported."""
        cfg, out = self.cfg, {}
        out["export"] = ["<python>", f"export_policy({self.checkpoints / str(step)}, {export})"]
        sim = f"ws://127.0.0.1:{cfg.port}"
        collect = self.collect_dir(k, step)
        cmd = self.sim_cmd("--server", sim, "--out", collect, "--episodes", cfg.episodes_per_scenario, "--scenario",
                           cfg.scenario, "--seed-start", cfg.seed_base + k * 1000, "--record")
        if cfg.param_search:
            cmd += ["--param-search", self.run_dir / "param_search.json"]
        out["collect"] = cmd
        if cfg.recover:
            out["recovery"] = self.sim_cmd("--server", sim, "--out", self.recovery_dir(k, step), "--recover", collect,
                                           "--record", "--store-success-only", "--recover-stages", cfg.recover_stages)
        if cfg.scripted_episodes:
            out["scripted"] = self.sim_cmd("--server", "none", "--out", self.scripted_dir(k), "--scripted", "--record",
                                           "--store-success-only", "--episodes", cfg.scripted_episodes)
        out["advantages"] = [str(cfg.train_python), str(SCRIPTS / "compute_advantages.py"), "--pool", "<pool>",
                             "--newest", collect, "--extra", "<recovery runs>", "--state", self.run_dir, "--round", k]
        out["train"] = [str(cfg.train_python), str(SCRIPTS / "train_bc.py"), "--config_file",
                        self.run_dir / "configs" / f"train_r{k:03d}.pkl"]
        return out

    def run_logged(self, name: str, cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> None:
        log_path = self.run_dir / "logs" / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(f"\n$ {shlex.join(map(str, cmd))}\n")
            f.flush()
            r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               env={**os.environ, **(env or {})}, cwd=cwd)
        if r.returncode != 0:
            raise RuntimeError(f"{name} failed with exit {r.returncode} (see {log_path})")

    # ── stages ────────────────────────────────────────────────────────────────────────────────────────────────────
    def export(self, step: int) -> Path:
        from illa_control import refs

        out = self.policies / f"step_{step:06d}"
        if not (out / "params").exists():
            refs.roboeval_module("distributed.export").export_policy(self.checkpoints / str(step), out)
        return out

    def train(self, k: int, target_step: int, resume: bool) -> None:
        """One train.py run from the newest checkpoint to `target_step` on the current data mix."""
        import pickle

        from illa_control import refs
        from illa_control.configs import build_config

        step = self.latest_step()
        sources, pool, _ = self.data_mix(step)  # a fresh run's pool is empty: the scripted demos only
        lr = {"peak_lr": self.cfg.peak_lr} if self.cfg.peak_lr > 0 else {}
        cfg = build_config(exp_name=self.cfg.name, num_train_steps=target_step, resume=resume,
                           data=dataclasses.replace(build_config().data, sources=tuple(sources)),
                           batch_size=self.cfg.batch_size, num_workers=self.cfg.num_workers,
                           wandb_enabled=self.cfg.wandb_enabled, **lr)
        path = self.run_dir / "configs" / f"train_r{k:03d}.pkl"
        path.write_bytes(pickle.dumps(cfg))
        env = {"PYTHONPATH": str(refs.reference_dir(refs.ROBOEVAL) / "src")}  # the trainer imports roboeval_solution
        self.run_logged(f"train_r{k:03d}", [self.cfg.train_python, SCRIPTS / "train_bc.py", "--config_file", path], env=env)

    def advantages(self, k: int, collect: Path) -> None:
        from illa_control import refs

        flywheel = refs.roboeval_module("training.flywheel")
        pool = flywheel.current_pool(self.run_dir, self.cfg.pool_window)
        rec = flywheel.recovery_runs(self.run_dir, self.cfg.recovery_window)
        self.run_logged(f"advantages_r{k:03d}", [
            self.cfg.train_python, SCRIPTS / "compute_advantages.py", "--pool", *pool, "--newest", collect,
            *(["--extra", *rec] if rec else []), "--state", self.run_dir, "--round", k,
            "--lam", self.cfg.adv_lam, "--tp-weight", self.cfg.tp_weight, "--pos-threshold", self.cfg.pos_threshold,
            "--completion-weight", self.cfg.completion_weight])

    def iteration(self, k: int) -> dict[str, Any]:
        state = self.load_state()
        resume = self.latest_step() > 0
        target = self.train_target(k)
        if self.latest_step() < target:  # train (the warm-up round included) unless this round is already done
            self.train(k, target, resume)
            state["trained"].append({"round": k, "step": self.latest_step(), "time": time.time()})
            self.save_state(state)
        step = self.latest_step()
        export = self.export(step)
        state["exports"].append({"round": k, "step": step, "path": str(export), "time": time.time()})
        self.save_state(state)
        collect = self.collect_dir(k, step)
        server = Server(self.cfg, export, self.run_dir / "logs" / f"serve_c{k:03d}.log",
                        self.run_dir / "score_weights.json" if (self.run_dir / "score_weights.json").exists() else None)
        server.start()
        try:
            sim_env = {"PYGLET_HEADLESS": "1"}
            if not (collect / "DONE").exists():
                cmd = self.plan(k, step, export)["collect"]
                self.run_logged(f"rollout_c{k:03d}", cmd, env=sim_env)
                state["collected"].append({"collect": k, "policy": str(export), "run": str(collect), "time": time.time()})
                self.save_state(state)
            if self.cfg.recover:
                rdir = self.recovery_dir(k, step)
                if not (rdir / "DONE").exists():
                    self.run_logged(f"recovery_c{k:03d}", self.plan(k, step, export)["recovery"], env=sim_env)
                    state["recovered"].append(str(collect))
                    self.save_state(state)
        finally:
            server.stop()  # the scripted round runs with no policy server: one GPU job at a time
        if self.cfg.scripted_episodes and not (self.scripted_dir(k) / "DONE").exists():
            self.run_logged(f"scripted_g{k:04d}", self.plan(k, step, export)["scripted"], env={"PYGLET_HEADLESS": "1"})
            state["scripted"].append(str(self.scripted_dir(k)))
            self.save_state(state)
        self.advantages(k, collect)
        summary = json.loads((collect / "summary.json").read_text()) if (collect / "summary.json").exists() else {}
        return {"round": k, "policy_step": step, "collect": str(collect), "success_rate": summary.get("success_rate"),
                "score": summary.get("score")}

    def run(self, max_iterations: int = 0) -> list[dict[str, Any]]:
        state = self.load_state()
        k0 = len([c for c in state["collected"]])  # resumes after the last finished collect
        results = []
        for k in range(k0, max_iterations or self.cfg.num_iterations):
            res = self.iteration(k)
            print(f"iteration {k}: policy step {res['policy_step']}, success {res['success_rate']}, score {res['score']}",
                  flush=True)
            results.append(res)
        return results
