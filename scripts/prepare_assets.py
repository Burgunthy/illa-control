#!/usr/bin/env python3
"""Norm stats (+ chunk correlation Cholesky), the FAST tokenizer and the score reference of the towel config.

    .venv/bin/python scripts/prepare_assets.py                        # from the converted demos (data/stores/demos)
    .venv/bin/python scripts/prepare_assets.py --reference-run runs/<name>/scripted/<run>   # re-measure the reference
    .venv/bin/python scripts/prepare_assets.py --no-fast

Mirrors RoboEvalSolution/scripts/prepare_assets.py. Statistics are computed over action chunks in the model action
representation, padded timesteps excluded:
  state   mean / std; q01 / q99 := min / max widened by --state-margin (the state is quantile-mapped to [-1, 1])
  actions global mean / std / q01 / q99 (z-score), per-timestep std, and the Cholesky factor of the per-timestep-
          normalised chunk correlation matrix (correlated flow noise)
Writes outputs/assets/pi05_towel/towel/{norm_stats.json, fast_tokenizer/, reference.json}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illa_control import refs, towel_score as ts  # noqa: E402
from illa_control.constants import FPS  # noqa: E402
from illa_control.data import dataset as towel_dataset  # noqa: E402

_reference_prepare = refs.load_script(refs.ROBOEVAL, "prepare_assets")
correlation_cholesky = _reference_prepare.correlation_cholesky
normalize = refs.roboeval_module("shared.normalize")


def compute_norm_stats(ds, num_chunks: int | None = None, seed: int = 0, state_margin: float = 0.02) -> dict:
    """Norm stats over `num_chunks` (state, action chunk, pad) triples drawn with the training distribution
    (all anchors of the dataset by default)."""
    states, acts, pads = [], [], []
    for s, a, pad in ds.iter_chunks(num_chunks or len(ds), seed=seed):
        states.append(s)
        acts.append(a)
        pads.append(pad)
    s_arr, a_arr, p_arr = np.stack(states), np.stack(acts), np.stack(pads)
    valid = ~p_arr  # [n, H]
    a_masked = np.where(valid[..., None], a_arr, np.nan)
    per_ts_std = np.nanstd(a_masked, axis=0)
    flat = a_arr[valid]  # [m, D]
    q01, q99 = np.quantile(flat, 0.01, axis=0), np.quantile(flat, 0.99, axis=0)
    chol = correlation_cholesky(a_arr[~p_arr.any(1)])
    # min/max envelope + margin (RoboEval): rollout states outside it saturate the 256 state bins but still reach
    # the model unclipped through the sincos / continuous encodings.
    s_lo, s_hi = s_arr.min(0), s_arr.max(0)
    return {
        "state": normalize.NormStats(mean=s_arr.mean(0), std=s_arr.std(0),
                                     q01=s_lo - state_margin * (s_hi - s_lo),
                                     q99=s_hi + state_margin * (s_hi - s_lo)),
        "actions": normalize.NormStats(
            mean=flat.mean(0), std=flat.std(0), q01=q01, q99=q99,
            per_timestamp_std=per_ts_std,
            action_correlation_cholesky=chol,
        ),
    }, {"chunks": int(len(s_arr)), "pad_frac": float(p_arr.mean()),
        "state_min": s_arr.min(0), "state_max": s_arr.max(0)}


def fit_fast_tokenizer(ds, stats, *, num_chunks: int = 100_000, scale: float = 10.0, vocab_size: int = 1024) -> tuple:
    """FAST tokenizer of the action chunks (the auxiliary FAST loss / WM-FAST head target): the globally z-scored
    chunk mapped back to raw actions and re-scaled with the global q01 / q99 to [-1, 1], as for the fit."""
    from transformers import AutoProcessor

    horizon, dim = ds.action_horizon, ds.action_dim
    enc = []
    for _, a, pad in ds.iter_chunks(num_chunks, seed=1):
        if pad.any():
            continue
        enc.append(a)
    a_arr = np.stack(enc)  # [n, H, D] raw joint targets
    s = stats["actions"]
    lo, hi = np.asarray(s.q01), np.asarray(s.q99)
    enc = 2.0 * (np.clip(a_arr, lo, hi) - lo) / np.maximum(hi - lo, 1e-6) - 1.0
    base = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    tok = base.fit(list(enc), scale=scale, vocab_size=vocab_size, time_horizon=horizon, action_dim=dim)
    lens = np.array([len(tok(c[None])[0]) for c in enc[:2000]])
    return tok, {"vocab_size": vocab_size, "scale": scale, "encoded_dim_ranges": [[0, dim]],
                 "action_horizon": horizon, "num_training_chunks": int(len(enc)),
                 "tokens_mean": float(lens.mean()), "tokens_p99": float(np.percentile(lens, 99)), "tokens_max": int(lens.max())}


def measure_reference(ds) -> dict[str, float]:
    """What the scripted folds give without the simulator: joint path length and time over their episodes; the
    end-effector metrics are placeholders until a scripted round measures them (--reference-run)."""
    jpl, secs = [], []
    for r in ds.readers:
        for e in r.episodes:
            q = r.arrays["state"][e["start"]: e["start"] + e["length"]]
            jpl.append(float(np.abs(np.diff(q, axis=0)).sum()))
            secs.append(e["length"] / FPS)
    return ts.default_reference(jpl_rad=float(np.median(jpl)), seconds=float(np.median(secs)))


def reference_from_run(run_dir: Path) -> dict[str, float]:
    """Median metrics of a scripted round's successful episodes (episodes.jsonl of scripts/run_eval.py --scripted)."""
    path = Path(run_dir) / "episodes.jsonl"
    eps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return ts.reference_from_episodes(eps)


def main(argv=None) -> int:
    from illa_control.configs import get_config

    p = argparse.ArgumentParser(description="Norm stats, FAST tokenizer and score reference of the towel config.")
    p.add_argument("--config-name", default="pi05_towel")
    p.add_argument("--stores", default="", help="stores to compute from (default: the config's demo sources)")
    p.add_argument("--num-chunks", type=int, default=0, help="0 = every anchor of the stores")
    p.add_argument("--state-margin", type=float, default=0.02, help="fraction of the range added on both sides")
    p.add_argument("--no-fast", action="store_true", help="skip the FAST tokenizer")
    p.add_argument("--reference-run", default="", help="a scripted run dir: its episodes' median metrics as reference")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)

    cfg = get_config(a.config_name)
    ds = towel_dataset.TowelDataset(towel_dataset.demo_sources(a.stores) if a.stores else cfg.data.sources,
                                    cfg.model.action_horizon, sampling=cfg.data.sampling)
    asset_id = cfg.data.assets.asset_id or cfg.data.repo_id
    out = Path(cfg.data.assets.assets_dir or cfg.assets_dirs) / asset_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stats, info = compute_norm_stats(ds, a.num_chunks or None, state_margin=a.state_margin)
    normalize.save(out, stats)
    np.set_printoptions(precision=4, suppress=True, linewidth=180)
    print(f"norm stats from {info['chunks']} chunks (pad frac {info['pad_frac']:.3f}) in {time.time() - t0:.0f}s -> {out}")
    print("state  min", info["state_min"], "\nstate  max", info["state_max"])
    print("state  q01", np.asarray(stats["state"].q01), "\nstate  q99", np.asarray(stats["state"].q99))
    print("action mean", np.asarray(stats["actions"].mean), "\naction std ", np.asarray(stats["actions"].std))
    print("action std t=0 ", np.asarray(stats["actions"].per_timestamp_std)[0],
          "\naction std t=-1", np.asarray(stats["actions"].per_timestamp_std)[-1])
    chol = np.asarray(stats["actions"].action_correlation_cholesky)
    print(f"correlation Cholesky {chol.shape}, min diag {np.diag(chol).min():.3f}")

    if a.reference_run:
        ref, source = reference_from_run(a.reference_run), f"scripted run {a.reference_run}"
    else:
        ref = measure_reference(ds)
        source = "placeholder: joint path / time from the demos, end-effector metrics estimated"
    ts.save_reference(ref, ts.reference_path(cfg.assets_dirs, asset_id), source=source)
    print("score reference:", {k: round(v, 4) for k, v in ref.items()}, "|", source)

    if not a.no_fast:
        tok_dir = out / "fast_tokenizer"
        if tok_dir.exists() and not a.overwrite:
            print(f"FAST tokenizer already in {tok_dir} (--overwrite to refit)")
        else:
            t1 = time.time()
            tok, meta = fit_fast_tokenizer(ds, stats, vocab_size=cfg.model.fast_vocab_size)
            lens = (meta["tokens_mean"], meta["tokens_p99"], meta["tokens_max"])
            if meta["tokens_p99"] > cfg.model.max_fast_tokens:
                raise SystemExit(f"FAST tokens per chunk p99 {meta['tokens_p99']:.0f} > max_fast_tokens "
                                 f"{cfg.model.max_fast_tokens}: raise max_fast_tokens")
            tok_dir.mkdir(parents=True, exist_ok=True)
            tok.save_pretrained(tok_dir)
            (tok_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
            print(f"FAST fit in {time.time() - t1:.0f}s; tokens/chunk mean {lens[0]:.1f} p99 {lens[1]:.0f} max {lens[2]} "
                  f"(max_fast_tokens {cfg.model.max_fast_tokens}) -> {tok_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
