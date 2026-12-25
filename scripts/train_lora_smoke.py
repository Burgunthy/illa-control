#!/usr/bin/env python3
"""N-step LoRA training smoke test of the towel policy on a 16 GB card (Config A: openpi / JAX).

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_lora_smoke.py                      # LoRA, 20 steps
    ... scripts/train_lora_smoke.py --micro-batch 1 --optimizer adafactor --set lr_schedule.peak_lr=1e-4      # fallbacks / overrides
    ... scripts/train_lora_smoke.py --lora-expert 0 --expert-full --steps 10                             # VLM LoRA + expert full FT

One run is two processes, as the reference keeps its trainer and its exports apart:

  1. `--phase train` (accelerator): build the LoRA training state on the CPU (frozen parameters bfloat16, no EMA,
     optimizer state for the trained parameters only), run `--steps` weight updates of `--micro-batch x
     --accum-steps` samples each through optax.MultiSteps, record loss / gradient norms per step / seconds per
     step / device memory (nvidia-smi sampled in a thread, and JAX's memory_stats) / host memory, save one
     checkpoint, write <out>/report.json.
  2. `--phase export` (CPU, after the training process is gone: orbax's save leaves ~12 GiB of shared memory in
     the process): read the checkpoint, fold the adapters into the base weights, write <out>/export_merged for the
     existing policy server, and record how much of the update survives that bfloat16 export.

Memory settings come from the environment (they must precede JAX): XLA_PYTHON_CLIENT_PREALLOCATE=false is the
default here; XLA_PYTHON_CLIENT_ALLOCATOR=platform is tried when the default allocator fragments.
Exit codes: 0 ok, 2 out of video memory (the XLA error is printed), 1 anything else.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_bc import apply_sets  # noqa: E402  (TrainConfig overrides: --set a.b.c=value)

GIB = float(2 ** 30)
HERE = str(Path(__file__).resolve())


class GpuMemoryWatcher(threading.Thread):
    """Peak `memory.used` of nvidia-smi while the run is alive (the whole device: JAX, cuDNN workspaces, context)."""

    def __init__(self, every_s: float = 0.25):
        super().__init__(daemon=True)
        self.every_s, self._stop, self.peak_mib = every_s, threading.Event(), 0
        self.marks: dict[str, int] = {}

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.split()
                self.peak_mib = max(self.peak_mib, int(out[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.every_s)

    def mark(self, name: str) -> None:
        """The peak so far (device memory is only released slowly, so marks tell when the peak was reached)."""
        self.marks[name] = self.peak_mib

    def stop(self) -> int:
        self._stop.set()
        return self.peak_mib


def host_mem() -> dict:
    """This process's resident memory (GiB: total, anonymous, shared) and what the system still has."""
    info = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "RssAnon", "RssShmem"):
                info[key] = int(value.split()[0]) / 2 ** 20
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                info["system_available"] = int(line.split()[1]) / 2 ** 20
    return {k: round(v, 2) for k, v in info.items()}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="N-step LoRA training smoke test (Config A).")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--accum-steps", type=int, default=8, help="micro-batches per weight update (optax.MultiSteps)")
    p.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    p.add_argument("--lora-vlm", type=int, default=1, help="adapters on the VLM (0 = off)")
    p.add_argument("--lora-expert", type=int, default=1, help="adapters on the action expert (0 = off)")
    p.add_argument("--fresh-modules", type=int, default=1,
                   help="also train RoboEval's new modules: heads, token embeddings, projections (0 = adapters only)")
    p.add_argument("--expert-full", action="store_true", help="fine-tune the whole action expert (+ projections)")
    p.add_argument("--attention", choices=["reference", "vanilla"], default="reference",
                   help="reference: RoboEval's attention backend (cuDNN if its self-test passes, else flash)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="any TrainConfig field (dotted paths)")
    p.add_argument("--out", default="", help="default runs/lora_smoke/<spec>")
    p.add_argument("--no-save", action="store_true", help="no checkpoint / export")
    p.add_argument("--tag", default="", help="distinguishes runs of the same spec in the default output dir")
    p.add_argument("--phase", choices=["all", "train", "export"], default="all", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _spec(a):
    from illa_control import paths
    from illa_control.training import lora_train as L

    spec = L.LoRASpec(micro_batch=a.micro_batch, accum_steps=a.accum_steps, lora_vlm=bool(a.lora_vlm),
                      lora_expert=bool(a.lora_expert), fresh_modules=bool(a.fresh_modules),
                      expert_full=a.expert_full, optimizer=a.optimizer)
    name = (spec.describe().replace(" ", "").replace("+", "_") + f"_{a.optimizer}"
            + f"_mb{a.micro_batch}x{a.accum_steps}" + (f"_{a.tag}" if a.tag else ""))
    out = Path(a.out) if a.out else paths.RUNS / "lora_smoke" / name
    return spec, name, out


def _leaves(tree):
    """{path string: array} of a pytree (the reference's path syntax, as its LR-group rules use it)."""
    import jax

    from illa_control import refs

    path_string = refs.roboeval_module("training.param_groups").path_string
    return {path_string(kp): v for kp, v in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _trained_flat(state_params, trainable):
    """{tuple path: array} of the trained parameters (the paths of the parameter tree on disk, no `value` suffix)."""
    import flax.traverse_util as traverse_util

    return traverse_util.flatten_dict(state_params.filter(trainable).to_pure_dict())


# ── phase 1: training on the accelerator ─────────────────────────────────────────────────────────────────────────
def run_training(a) -> int:
    import jax
    import numpy as np

    from illa_control import paths, refs
    from illa_control.configs import get_config
    from illa_control.training import lora_train as L

    spec, name, out = _spec(a)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log", mode="w")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log = logging.getLogger("lora_smoke")
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise SystemExit(f"not running on the GPU: first device is {device} (JAX_PLATFORMS="
                         f"{os.environ.get('JAX_PLATFORMS')!r}) -- this test is about video memory")
    log.info("spec: %s | optimizer %s | %d micro-batches of %d = batch %d | steps %d", spec.describe(), a.optimizer,
             spec.accum_steps, spec.micro_batch, spec.batch_size, a.steps)
    log.info("XLA: PREALLOCATE=%s ALLOCATOR=%s | jax %s | devices %s", os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
             os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"), jax.__version__, [str(d) for d in jax.devices()])

    config = apply_sets(get_config("pi05_towel"), a.set)
    config = dataclasses.replace(config, batch_size=spec.batch_size, num_workers=a.num_workers, seed=a.seed,
                                wandb_enabled=False)
    backend = "vanilla"
    if a.attention == "reference":
        backend = refs.roboeval_module("training.attention_backend").install()  # what the reference trainer installs
    log.info("attention backend: %s", backend)

    lora = L.build_lora_model(config, spec)
    profile = L.memory_profile(lora, spec.optimizer, spec.accum_steps)
    log.info("model: %s | trainable %.2fM params | fresh-init modules %.1fM params, %.1fM of them frozen at "
             "their random init | static device memory by arithmetic: %s", spec.describe(),
             lora.trainable_params / 1e6, lora.fresh_init_params / 1e6, lora.frozen_fresh_params / 1e6,
             {k: f"{v:.2f} GiB" for k, v in profile.items()})

    mesh = jax.sharding.Mesh(jax.devices(), ("x",))
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))
    loader = refs.roboeval_module("training.data_loader").create_data_loader(config, sharding=data_sharding)
    norm_stats = loader.data_config().norm_stats
    if norm_stats is None:
        raise SystemExit("no norm stats: run scripts/prepare_assets.py first")

    def device_mem():
        stats = device.memory_stats() or {}
        keep = [k for k in stats if isinstance(stats[k], int) and (k.startswith("peak_") or k == "bytes_in_use")]
        return {k: round(stats[k] / GIB, 3) for k in keep}

    watcher = GpuMemoryWatcher()
    watcher.start()
    records: list[dict] = []
    try:
        t0 = time.time()
        train_rng, init_rng = jax.random.split(jax.random.key(a.seed))
        state, lora = L.init_train_state(config, spec, init_rng, norm_stats=norm_stats)
        trainable = lora.trainable
        init_trained = _trained_flat(state.params, trainable)  # the trained parameters before the first update
        opt_elements = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state.opt_state))
        log.info("init on the CPU in %.0fs | %d parameter leaves | optimizer state %d elements for %.2fM trained "
                 "parameters (x %.1f)", time.time() - t0, len(jax.tree.leaves(state.params)), opt_elements,
                 lora.trainable_params / 1e6, opt_elements / lora.trainable_params)
        log.info("host memory after init: %s", host_mem())
        state = jax.device_put(state, device)
        jax.block_until_ready(state)
        time.sleep(1.0)
        watcher.mark("after_init")
        log.info("train state on %s: %s | host %s", device, device_mem(), host_mem())

        train_step = jax.jit(L.make_train_step(config, spec), donate_argnums=(1,))
        data_iter = iter(loader)
        batch = next(data_iter)
        log.info("compiling the step (%d micro-batches of %d, %d flow samples each) ...", spec.accum_steps,
                 spec.micro_batch, config.num_flow_samples)
        for step in range(a.steps):
            t_step = time.perf_counter()
            state, info = train_step(train_rng, state, batch)
            jax.block_until_ready(info)
            seconds = time.perf_counter() - t_step
            rec = {k: float(np.asarray(v)) for k, v in info.items()}
            rec.update(step=step, seconds=round(seconds, 3), mem=device_mem(), host=host_mem())
            records.append(rec)
            grads = {k.replace("grad_norm_", ""): f"{rec[k]:.3e}" for k in rec if k.startswith("grad_norm_")}
            log.info("step %2d | loss %.4f (policy %.4f action %.4f fast %.4f aux %+.4f) | grad %s | %.1fs | %s | "
                     "host %s", step, rec["loss"], rec["policy_loss"], rec["action_loss"], rec["fast_loss"],
                     rec["aux_loss"], grads, seconds, rec["mem"], rec["host"])
            batch = next(data_iter)
            if step == 0:
                time.sleep(1.0)
                watcher.mark("after_first_step")
        final_mem = device_mem()
    except jax.errors.JaxRuntimeError as e:
        log.error("JAX runtime error after %d steps: %s", len(records), str(e)[-3000:])
        return 2 if "RESOURCE_EXHAUSTED" in str(e) else 1
    finally:
        watcher.stop()

    warm = [r["seconds"] for r in records[1:]] or [records[0]["seconds"]]
    grad_keys = [k for k in records[0] if k.startswith("grad_norm_")]
    schedule = config.lr_schedule.create()
    summary = {
        "what": spec.describe(), "spec": dataclasses.asdict(spec), "steps": len(records), "attention_backend": backend,
        "env": {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR")},
        "overrides": a.set,
        "lr": {"peak_lr": config.lr_schedule.peak_lr, "warmup_steps": config.lr_schedule.warmup_steps,
               "lr_first_step": float(schedule(0)), "lr_last_step": float(schedule(len(records) - 1))},
        "num_flow_samples": config.num_flow_samples, "trainable_params": lora.trainable_params,
        "lora_params": lora.lora_params, "fresh_init_params": lora.fresh_init_params,
        "fresh_init_params_frozen": lora.frozen_fresh_params, "static_memory_gib": profile,
        "peak_vram_gib": {"nvidia_smi": round(watcher.peak_mib / 1024, 3), "jax": final_mem,
                          "nvidia_smi_marks": {k: round(v / 1024, 3) for k, v in watcher.marks.items()}},
        "seconds": {"first_step": records[0]["seconds"], "warm_mean": float(np.mean(warm)),
                    "warm_min": float(np.min(warm)), "warm_max": float(np.max(warm))},
        "loss": {"first": records[0]["loss"], "last": records[-1]["loss"],
                 "min": float(min(r["loss"] for r in records)), "max": float(max(r["loss"] for r in records)),
                 "all_finite": bool(all(np.isfinite(r["loss"]) for r in records))},
        "grad_norm": {g: {"first": records[0][g], "last": records[-1][g], "min": float(min(r[g] for r in records)),
                          "max": float(max(r[g] for r in records)),
                          "all_finite": bool(all(np.isfinite(r[g]) for r in records)),
                          "all_nonzero": bool(all(r[g] > 0 for r in records))} for g in grad_keys},
        "nonfinite_steps": int(sum(r["nonfinite_step"] for r in records)),
        "host_memory_gib": {"after_init": records[0]["host"], "after_last_step": records[-1]["host"]},
        "records": records,
    }
    report_path = out / "report.json"

    def write_report():
        report_path.write_text(json.dumps(summary, indent=1, default=str))

    write_report()  # the step measurements survive a failure of the checkpoint below

    if not a.no_save:
        t0 = time.time()
        ckpt_dir = paths.CHECKPOINT_DIR / "pi05_towel_lora_smoke" / name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        manager, _ = refs.roboeval_module("training.checkpoints").initialize_checkpoint_dir(
            ckpt_dir, keep_period=None, overwrite=True, resume=False)
        log.info("host memory before the checkpoint: %s", host_mem())
        L.save_checkpoint(manager, state, loader, len(records))
        step_dir = ckpt_dir / str(len(records))
        # the trained parameters against their init (float32), and that init for the export phase
        # the trained parameters against their init (float32), and that init for the export phase
        trained = _trained_flat(state.params, trainable)
        delta: dict[str, dict] = {}
        for path, t in trained.items():
            i = np.asarray(init_trained[path], np.float64)
            d = delta.setdefault(L.grad_group("/".join(path)), {"sq": 0.0, "norm": 0.0, "params": 0})
            d["sq"] += float(np.sum((np.asarray(t, np.float64) - i) ** 2))
            d["norm"] += float(np.sum(i ** 2))
            d["params"] += i.size
        np.savez(out / "init_trained.npz",
                 **{".".join(path): np.asarray(v) for path, v in init_trained.items()})
        summary["trained_vs_init"] = {
            g: {"params": d["params"], "rel_change": (d["sq"] / d["norm"]) ** 0.5 if d["norm"] else None,
                "abs_change_norm": d["sq"] ** 0.5} for g, d in delta.items()}
        summary["checkpoint"] = {"dir": str(step_dir), "save_seconds": round(time.time() - t0, 1)}
        log.info("saved checkpoint %s in %.0fs | trained vs init: %s | host %s", step_dir, time.time() - t0,
                 {g: f"rel {v['rel_change']:.2e}" for g, v in summary["trained_vs_init"].items()}, host_mem())
    loader.close()  # its worker processes hold a CUDA context each
    summary["host_memory_gib"]["end"] = host_mem()
    write_report()
    log.info("summary: peak VRAM %.2f GiB (nvidia-smi) | first step %.1fs, warm %.2f s/step | loss %.4f -> %.4f, "
             "finite %s | report %s", summary["peak_vram_gib"]["nvidia_smi"], summary["seconds"]["first_step"],
             summary["seconds"]["warm_mean"], summary["loss"]["first"], summary["loss"]["last"],
             summary["loss"]["all_finite"], report_path)
    return 0


# ── phase 2: fold the adapters into the base weights (CPU) ───────────────────────────────────────────────────────
def run_export(a) -> int:
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import numpy as np
    import orbax.checkpoint as ocp

    from illa_control import refs
    from illa_control.configs import get_config
    from illa_control.training import lora_train as L

    spec, name, out = _spec(a)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log", mode="a")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log = logging.getLogger("lora_smoke.export")
    report = json.loads((out / "report.json").read_text())
    step_dir = Path(report["checkpoint"]["dir"])
    config = apply_sets(get_config("pi05_towel"), a.set)
    lora = L.build_lora_model(config, spec)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        _, abstract = nnx.split(nnx.eval_shape(lora.config.model.create, jax.random.key(0)))
        template = {"params": L.without_empty_arrays(abstract)}  # ShapeDtypeStruct leaves: what was saved
        with ocp.PyTreeCheckpointer() as ckptr:
            trained = ckptr.restore(step_dir / "params", ocp.args.PyTreeRestore(
                item=template, restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=jax.sharding.SingleDeviceSharding(cpu)), template)))["params"]
    log.info("restored the checkpoint parameters from %s | host %s", step_dir, host_mem())
    t0 = time.time()
    export = out / "export_merged"
    L.export_merged(trained, lora.config.model, export, assets_from=step_dir / "assets")
    # how much of the update is left after folding the adapters into the bfloat16 base weights: only the weights
    # with an adapter can change; one leaf at a time (the VLM gating einsums alone are 2.2 GiB in bfloat16).
    # The frozen parameters are the same at init and after training; the trained ones come from the init the
    # training phase saved.
    flat_trained = traverse_util.flatten_dict(trained)
    flat_init = dict(flat_trained)
    with np.load(out / "init_trained.npz") as z:
        for dotted in z.files:
            flat_init[tuple(dotted.split("."))] = z[dotted]
    init_params = traverse_util.unflatten_dict(flat_init)
    path_string = refs.roboeval_module("training.param_groups").path_string
    changed = total = 0
    for key in L.adapter_base_keys(trained):
        path = path_string(key)
        now_k = np.asarray(_leaves(L.merge_lora(flat_trained, lora.config.model, keys=[key]))[path])
        init_k = np.asarray(_leaves(L.merge_lora(init_params, lora.config.model, keys=[key]))[path])
        changed += int(np.sum(now_k != init_k))
        total += int(now_k.size)
    report["export"] = {"merged_export": str(export), "bf16_adapter_weights_changed_by_training": changed,
                        "bf16_adapter_weights_total": total, "fraction_changed": changed / max(total, 1),
                        "export_seconds": round(time.time() - t0, 1), "host_memory_gib": host_mem()}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    log.info("merged export %s in %.0fs | bfloat16 weights with an adapter, changed by training after the merge: "
             "%d / %d (%.3f%%) | host %s", export, time.time() - t0, changed, total, 100 * changed / max(total, 1),
             host_mem())
    return 0


def orchestrate(argv) -> int:
    """`train` on the accelerator, then `export` in a fresh CPU process (no JAX is imported in this process)."""
    own, skip = [], False
    for x in argv:  # the same command line minus --phase
        if skip:
            skip = False
        elif x == "--phase":
            skip = True
        elif not x.startswith("--phase="):
            own.append(x)
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    train_cmd = [sys.executable, HERE, *own, "--phase", "train"]
    print(f"[train] {' '.join(train_cmd)}", flush=True)
    rc = subprocess.call(train_cmd, env=env)
    if rc != 0:
        return rc
    if "--no-save" in own:
        return 0
    export_cmd = [sys.executable, HERE, *own, "--phase", "export"]
    print(f"[export] {' '.join(export_cmd)}", flush=True)
    return subprocess.call(export_cmd, env=dict(env, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""))


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.phase == "all":
        return orchestrate(list(sys.argv[1:]) if argv is None else list(argv))
    if a.phase == "train":
        return run_training(a)
    return run_export(a)


if __name__ == "__main__":
    raise SystemExit(main())
