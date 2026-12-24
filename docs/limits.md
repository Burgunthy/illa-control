# Limits of this setup (RTX 4060 Ti 16 GB) and the training options

## What fits on this machine — measured

| | Measurement |
| --- | --- |
| π0.5 base checkpoint | 12.44 GB float32 on disk (`data/openpi_cache/`, fetched from the public GCS bucket); the reference loader restores it onto the first accelerator, which is out of memory here, so `TowelWeightLoader` restores to the CPU in bf16 |
| Towel model | 2,847,626,685 params, bf16 = 5.70 GB; inference **6.3 GB of VRAM**, warm call 0.26 s, first call 8.8 s (JIT), load 42 s (`scripts/smoke_inference.py`) |
| Host RAM while loading | 23.4 GB peak (float32 init and the checkpoint coexist); the machine has 30 GB |
| Simulator + policy server | not measured together with the real model; the pipeline reserves 55 % of the card for JAX (`serve_mem_fraction`) and leaves the rest to Newton — a starting value to check with `nvidia-smi` |
| Training step | **does not fit**: float32 params 11.4 GB + gradients 11.4 GB + AdamW moments 22.8 GB ≈ 46 GB before activations |

What was run here: data conversion, statistics, the tokenizer, policy inference with the base weights, one training
batch, and Newton rollouts against a stub policy server. **No training step and no rollout of a trained policy has
been run.** Everything downstream of a first checkpoint (collect with a real policy, advantages on real rollouts,
recovery of real failures, the Thompson posteriors) is built and exercised with synthetic or stub inputs only.

## Option A — cloud GPU, the reference's recipe (recommended)

Full fine-tuning of the same `PiModified` model with the same trainer, on an 80 GB-class GPU (H100 / A100 80 GB) or
larger. This keeps the whole method: value / Q heads, advantage token with classifier-free guidance, RL loop.

1. Install this repository and the two reference clones on the GPU box, then `bash setup.sh` (same `uv.lock`; with a
   driver older than 580 use `bash setup.sh --cuda12`).
2. `scripts/fetch_pi05_base.py` (12.4 GB), `scripts/convert_dataset.py`, `scripts/prepare_assets.py`.
3. BC warm-up: `scripts/train_bc.py --exp_name bc_v1 --batch-size 32 --set lr_schedule.peak_lr=1.44e-5` — the
   reference's batch 96 / 2.5e-5 is sized for an H200 (141 GB); its stated rule for another batch is LR × sqrt(batch / 96),
   which gives 1.44e-5 for 32. **These numbers are derived from the reference's rule, not measured here.**
4. Rollouts need the Newton simulator next to the policy (two processes, one card) or on a second card / machine;
   `configs/rl_pipeline_towel.yaml` holds the loop's settings. With a second GPU the reference's concurrent
   trainer + collector roles (`../third_party/RoboEvalSolution/scripts/rl_loop.py`) are the higher-throughput layout.

Disk: the converted demos are 2.5 GB; each recorded rollout frame is 156 kB (three 480×640 cameras, JPEG q95),
~22 MB per 140-frame episode; a full checkpoint is ~42 GB (reference figure: float32 params + optimizer state).

## Option B — QLoRA / LoRA on this machine

openpi's LoRA fine-tuning is the **PyTorch** port (`third_party/openpi/scripts/train_pytorch.py`), whose documented
requirement is "> 22.5 GB" (its README) — already more than this card has. To go below it one would need batch size 1 with gradient
accumulation and activation checkpointing, or a 4-bit quantised base (e.g. `peft` + `bitsandbytes` on the
Transformers port of π0.5). None of this is set up or verified here, and two things speak against it for this
project:

- the PyTorch port has none of RoboEval's additions (value / Q heads, advantage token, correlated noise), so it
  gives plain π0.5 behaviour cloning, not the method this repository ports;
- the Hugging Face copies of the weights (`physical-intelligence/pi05`, `lerobot/pi05`) are not accessible to the
  account logged in here (404); only the JAX checkpoint on the public GCS bucket is.

A JAX LoRA exists in openpi (`models/lora.py`) but is not wired into the reference's trainer; using it would be new
work on the training path.

## Option C — what can be done locally right now

Inference and evaluation of a checkpoint trained elsewhere, data generation in the simulator, scoring, the tuning
sampler. `scripts/train_bc.py --dry-run` checks the data path without the model.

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
- **No automated test suite**: the modules were validated by running the pipeline (see README); `tests/` is empty.
- **Pipeline settings** in `configs/rl_pipeline_towel.yaml` are starting values, not a tuned recipe.
