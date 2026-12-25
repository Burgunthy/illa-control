# Limits of this setup (RTX 4060 Ti 16 GB) and the training options

## What fits on this machine — measured

| | Measurement |
| --- | --- |
| π0.5 base checkpoint | 12.44 GB float32 on disk (`data/openpi_cache/`, fetched from the public GCS bucket); the reference loader restores it onto the first accelerator, which is out of memory here, so `TowelWeightLoader` restores to the CPU in bf16 |
| Towel model | 2,847,626,685 params, bf16 = 5.70 GB; inference **6.3 GB of VRAM**, warm call 0.26 s, load 42 s (`scripts/smoke_inference.py`; re-verified after the velocity-group change of 2026-12-25) |
| **LoRA weight update** (openpi/JAX; adapters + RoboEval's new modules, 70.66 M trainable) | micro-batch 2 x 8 through `optax.MultiSteps`: **peak 11.78 GB** by nvidia-smi (9.27 GB JAX in-use), **7.0 s per 16-sample update**, no EMA, frozen parameters bfloat16 (`scripts/train_lora_smoke.py`) |
| Full fine-tuning | **does not fit**: float32 params 11.4 GB + gradients 11.4 GB + AdamW moments 22.8 GB ≈ 46 GB before activations |
| "VLM LoRA + action expert full FT" (458 M trainable) | **does not fit**: out of memory in the first step with AdamW and with Adafactor, at micro-batch 2 and 1 |
| Host RAM | 30 GB on this machine: training 6 GiB; **20 GiB after the first checkpoint** (orbax's save leaves ~12 GiB of shared memory in the process); export process peak 17 GiB |

What was run here: data conversion, statistics, the tokenizer, policy inference with the base weights, one training
batch, Newton rollouts against a stub policy, a scripted round, advantages on recorded frames, recovery branches, and
**20-step LoRA training with a checkpoint, a merged export and inference from it**. **No real training run and no
rollout of a trained policy has been run.** Everything downstream of a first checkpoint (collection with a real policy,
advantages on real rollouts, recovery of real failures, the Thompson posteriors) is built and exercised with synthetic
or stub inputs only.

## Option A — LoRA training on this machine (verified to the step level)

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/train_lora_smoke.py --steps 20
```

`illa_control/training/lora_train.py` trains what RoboEval added to pi0.5 with a small memory budget the way
openpi's own `scripts/train.py` does: the `gemma_2b_lora` / `gemma_300m_lora` variants put rank-16 / rank-32 adapters
(50 M parameters) next to every attention and feed-forward weight of the VLM and of the action expert; frozen
parameters stay in bfloat16, there is no EMA, the optimizer sees only the trained parameters, and one weight update
is 8 micro-batches of 2 samples through `optax.MultiSteps` in a single jitted step. Activation checkpointing is
already unconditional in the model (gemma.py:359, siglip.py:127), so nothing had to be turned on.

The run is two processes: training on the GPU, then — after that process is gone — a CPU process that reads the
checkpoint and writes `runs/lora_smoke/<run>/export_merged` with the adapters folded into the base weights.
`scripts/serve_policy.py --checkpoint-dir <that dir>` serves it like any other checkpoint.

What a real run still needs before it is a recipe:

- **Learning rate.** With the reference schedule the 20 steps are in its warm-up (2.5e-8 → 5.0e-7): the weights
  barely move and the loss is flat within batch noise (1.94 → 1.99 in means of steps 0-9 and 10-19, FAST loss
  8.04 → 7.89). A smoke run with lr 1e-4 and no warm-up (not a recipe, 20 steps only): loss 1.90 → 0.95, FAST loss
  8.04 → 6.58 (5-step means 7.64 → 7.14 → 6.90 → 6.67), all finite, same 11.9 GB peak.
- **RoboEval's new modules must be trainable.** With the adapters alone the 20.7 M parameters RoboEval added (value /
  Q heads, advantage and task tokens, camera and state projections, FAST head) stay at their random init: the FAST
  loss does not leave 8.0 and the Q heads never learn to rank chunks. They are trained by default
  (`--fresh-modules 0` gives the adapters-only run) and cost about 0.5 GB of the peak.

Throughput: 7.0 s per 16 samples, so 2,000 updates ≈ 3.9 h. The RL pipeline (`scripts/rl_pipeline.py`) still calls the
reference trainer through `train_bc.py`; it is not wired to the LoRA trainer, and the LoRA checkpoint has no resume.

## Option B — cloud GPU, the reference's recipe

Full fine-tuning of the same `PiModified` model with the same trainer, on an 80 GB-class GPU (H100 / A100 80 GB) or
larger. This keeps the whole method in the reference's form: every parameter, including the heads, trained together.

1. Install this repository and the two reference clones on the GPU box, then `bash setup.sh` (same `uv.lock`; with a
   driver older than 580 use `bash setup.sh --cuda12`).
2. `scripts/fetch_pi05_base.py` (12.4 GB), `scripts/convert_dataset.py`, `scripts/prepare_assets.py`.
3. BC warm-up: `scripts/train_bc.py --exp_name bc_v1 --batch-size 32 --set lr_schedule.peak_lr=1.44e-5` — the
   reference's batch 96 / 2.5e-5 is sized for an H200 (141 GB); its stated rule for another batch is LR × sqrt(batch / 96),
   which gives 1.44e-5 for 32. **These numbers are derived from the reference's rule, not measured here.**
4. Rollouts need the Newton simulator next to the policy (two processes, one card) or on a second card / machine;
   `configs/rl_pipeline_towel.yaml` holds the loop's settings. With a second GPU the reference's concurrent
   trainer + collector roles (`../third_party/RoboEvalSolution/scripts/rl_loop.py`) are the higher-throughput layout.

Two things the cloud path inherits from the 16 GB work: the reference trainer saves its checkpoint inside the training
process, which on a 30 GB host is out of memory after the first save (give the machine ≥ 64 GB, or move the export
to its own process as the LoRA smoke does); and the parameters must all be float32, so the model's zero-size-free
parameter tree (velocity group `(11, 12)`, below) is what makes those checkpoints writable at all.

Disk: the converted demos are 2.5 GB; each recorded rollout frame is 156 kB (three 480×640 cameras, JPEG q95),
~22 MB per 140-frame episode; a full checkpoint is ~42 GB (reference figure: float32 params + optimizer state).

## Option C — QLoRA on this machine

Not needed for LoRA: the JAX LoRA above fits the card. openpi's LoRA for the **PyTorch** port
(`third_party/openpi/scripts/train_pytorch.py`) asks for "> 22.5 GB" and has none of RoboEval's additions (value / Q
heads, advantage token), so it gives plain π0.5 behaviour cloning, not the method this repository ports.

## Option D — what can be done locally right now

LoRA training steps, inference and evaluation of any checkpoint, data generation in the simulator, scoring, the
tuning sampler. `scripts/train_bc.py --dry-run` checks the reference trainer's data path without the model.

## Fixed on 2026-12-25 (found by the LoRA check)

1. **The towel model could not be checkpointed.** `state_velocity_dims = (12, 12)` ("no velocities") made
   PiModified build an empty `velocity_continuous_proj` Linear, a (0, width) kernel; orbax cannot write a zero-size
   array in any form, and every loader rejects a tree without the leaf — the reference trainer would have died at its
   first checkpoint. **Decided 2026-12-25: the group is `(11, 12)`** (`constants.STATE_VELOCITY_DIMS`). Every
   dimension keeps its bin token and the state still gets two continuous tokens (11-D + 1-D instead of 12-D + none);
   the group's velocity dropout (p = 0.3) applies to that one dimension and is off at inference. The data assets
   (norm stats, FAST tokenizer, score reference) do not depend on it: recomputing the norm stats with the changed
   config gives the saved file exactly.
2. **Orbax's async save leaves ~12 GiB of shared memory in the training process.** On this host the next export
   then ran out of memory. Exports run in their own process now (the smoke's `--phase export`).
3. **The real-policy server had never run** (only its stub had): `serving.py` read the default settings from the
   wrong module and expected model key names where the rollout protocol sends camera names. Both fixed.

## Other limits worth knowing

- **Dataset**: the left wrist roll of the scripted demonstrator does not track its target (target − measured angle:
  median 0.45 rad, up to 1.75 rad, in 76 % of the frames), and the gripper targets are step-like. Actions are
  therefore absolute joint targets. Worth a look in `antigravity-robotics/newton_dual_so101_towel.py` before any
  transfer to the real arms.
- **Marginal pinch**: the scripted fold itself loses the cloth from one gripper once in most episodes (measured slip
  median 1.0 over 5 scripted folds) and still completes; the slip count is normalised by that reference.
- **Success is judged online**: an episode ends as soon as the fold lies complete on the table with both grippers
  open (≈ 4.3 s), while the scripted demos run on to 7.1 s (settle, clear up, retreat).
- **Replay is not bit-exact**: Newton on the GPU is not deterministic between runs, so a recovery branch replays a
  failed episode's targets to a nearby state (RoboEval replays bit-exactly in MuJoCo).
- **Reference values** in `outputs/assets/pi05_towel/towel/reference.json` come from 5 scripted folds of one short
  round; a longer scripted round (`scripts/run_eval.py --scripted`, then `scripts/prepare_assets.py --reference-run`)
  should replace them before a real RL run.
- **Cameras**: the 480×640 renders are pad-resized to 256×256 for the model; the towel is small in the top view. A
  crop around the workspace would help resolution and is not implemented.
- **Tests**: one file, `tests/test_lora_train.py` (the LoRA step on toy modules, the trainable filter, the adapter
  merge, the parameter tree). The rest was validated by running the pipeline (see README).
- **Pipeline settings** in `configs/rl_pipeline_towel.yaml` are starting values, not a tuned recipe.
