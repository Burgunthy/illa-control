"""Score-exact advantages over recorded rollout runs: RoboEvalSolution's scripts/compute_advantages.py with the
towel score (illa_control.towel_score). Numpy only, so it runs in either venv.

    .venv/bin/python scripts/compute_advantages.py --pool runs/<name>/rollouts/<c0_0003_...> [...] \
        --newest runs/<name>/rollouts/<c0_0005_...> --state runs/<name> --round 5

Per pool run (oldest -> newest as given; --newest is added or moved last):
  reward    r_t = g . dm_t: the towel score linearised at the current policy (g re-estimated from the pool's
            successful episodes, newest first, and EMA'd once per newest collect: <state>/score_weights.jsonl), the
            task-progression weight x --tp-weight (successes that skip a stage rank below complete ones), plus the
            completion shaping F_t = Phi_{t+1} - Phi_t (Phi = w . C-hat, Phi_T = w . success).
  value     the dampened baseline b_t = alpha . V-hat_t of the shaped return-to-go G, from the collecting policy's
            own (EMA'd, out-of-sample) head predictions; one alpha = Cov(G, V-hat) / Var(V-hat) per run (ridge toward
            the previous run's alpha, <run>/alpha.json).
  advantage A = GAE_lambda(r, b) with b_T = 0; centred and scaled by the newest run's frames, minus --pos-threshold
            (A >= 0 marks the frames the advantage token labels positive), clipped to +-(--clip).
Writes arrays/advantage.npy (NaN for skipped episodes) and arrays/togo_td.npy into every pool store,
<run>/adv_meta.json and <state>/advantages_round_<K>.json. --extra runs (recovery) get advantage.npy only, from the
pool's fits and normalisation, never entering them.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from illa_control import constants as C
from illa_control import refs
from illa_control import towel_score as ts

store = refs.roboeval_module("data.store")
log = logging.getLogger("advantages")
FAMILY = C.FAMILY


class Episode:
    """One episode of a pool run, with its store slices."""

    __slots__ = ("run", "reader", "meta", "order", "start", "length", "ok", "arrays", "out")

    def __init__(self, run: Path, reader, meta: dict, order: int):
        self.run, self.reader, self.meta, self.order = run, reader, meta, order
        self.start, self.length = int(meta["start"]), int(meta["length"])
        term = meta.get("termination")
        self.ok = term not in ("error", "skipped") and bool(meta.get("recording_ok")) and self.length > 0
        self.arrays, self.out = None, {}

    def slice(self) -> dict:
        if self.arrays is None:
            sl = slice(self.start, self.start + self.length)
            self.arrays = {k: v[sl] for k, v in self.reader.arrays.items()}
        return self.arrays

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success"))

    @property
    def metrics(self) -> dict:
        return self.meta.get("metrics") or {}


def load_pool(runs: list[Path]) -> tuple[list[Episode], dict]:
    episodes, readers, skipped = [], {}, defaultdict(int)
    n = len(runs)
    for i, run in enumerate(runs):
        roots = store.list_stores([run / "stores"])
        if not roots:
            log.warning("%s: no stores", run)
        for root in roots:
            r = store.StoreReader(root)
            readers[root] = r
            for e in r.episodes:
                ep = Episode(run, r, e, order=n - 1 - i)  # 0 = newest run
                if not ep.ok:
                    skipped["error" if e.get("termination") == "error" else "not_recorded"] += 1
                episodes.append(ep)
    return episodes, {"skipped": dict(skipped), "readers": readers}


def per_episode(ep: Episode, g: np.ndarray, ema: float, completion_weight: float = 0.3, togo_lam: float = 0.995,
                ref: dict | None = None) -> None:
    """Reward, return-to-go, value blocks and togo targets of one usable episode."""
    a, m = ep.slice(), ep.meta
    ref = ref or ts.default_reference()
    incr = ts.step_increments(a, m)
    r = ts.step_rewards(incr, g)
    c = ts.ema_hold(a["pred_completion"], ema)
    r = r + ts.completion_rewards(c, ep.success, completion_weight)  # completion shaping is reward: in G, the fit, the GAE
    g_ret = ts.returns_to_go(r)
    preds = {"success": ts.ema_hold(a["pred_success"], ema), "stage": ts.ema_hold(a["pred_stage"], ema),
             "togo": ts.ema_hold(a["pred_togo"], ema)}
    fb = ts.flags_before(a["stage_flags"], m.get("stage_flags_reset"))
    j = int(m.get("stage_count") or ts.STAGE_COUNT[FAMILY])
    vo, vb = ts.value_blocks(preds, fb, g, j, ref, completion_weight)
    fined = (m.get("termination") in ("fail", "unhealthy")
             and int(m.get("t0") or 0) + ep.length < int(m["budget_steps"]))
    ep.out = {"incr": incr, "r": r, "G": g_ret, "Vo": vo - completion_weight * np.nan_to_num(np.asarray(c, np.float64)),
              "Vb": vb, "C": c, "fined": fined, "preds": preds, "J": j,
              "togo_td": ts.togo_td_targets(incr, ref, a["pred_togo"], togo_lam)}


def compute_advantages(
    pool: list[str | Path], newest: str | Path, state_dir: str | Path, *, round_no: int = 0,
    extra: list[str | Path] = (), lam: float = 0.95, ema: float = 0.2, clip: float = 2.0, tp_weight: float = 3.0,
    pos_threshold: float = 0.2, completion_weight: float = 0.3, togo_lam: float = 0.995,
    alpha_prior_episodes: int = 30, g_ema: float = 0.5, n_boot: int = 2000, reference: dict | None = None,
) -> dict:
    """Advantages of every usable episode of the pool -> arrays/advantage.npy in the stores. Returns diagnostics."""
    t0 = time.time()
    runs = [Path(r).resolve() for r in pool]
    newest = Path(newest).resolve()
    runs = ([r for r in runs if r != newest] + [newest]) if newest in runs else runs + [newest]
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    reference = reference or ts.default_reference()
    episodes, info = load_pool(runs)
    ok = [e for e in episodes if e.ok]
    if not ok:
        raise SystemExit("no usable episodes in the pool")
    log.info("%d episodes (%d usable) in %d runs; skipped %s", len(episodes), len(ok), len(runs), info["skipped"])

    # score weights: one EMA step per newest collect (a recompute for the same newest reuses its g)
    sw_path = state / "score_weights.jsonl"
    lines = [json.loads(line) for line in sw_path.read_text().splitlines() if line.strip()] if sw_path.exists() else []
    last = lines[-1] if lines else None
    prev_g = np.asarray(last["g"], np.float64) if last and "g" in last else None  # the previous round's g (EMA)
    g_new = ts.score_weights(
        [{"metrics": e.metrics, "success": e.success, "run_order": e.order, "termination": e.meta.get("termination")}
         for e in ok], reference, n_boot=n_boot, prev=prev_g, ema=g_ema, seed=round_no)
    with open(sw_path, "a") as f:
        f.write(json.dumps({"round": round_no, "newest": str(newest), "time": time.time(), "tp_weight": tp_weight,
                            "g": g_new.tolist()}) + "\n")
    g_exact = np.asarray(g_new, np.float64)
    g = g_exact.copy()
    g[ts.MI["tp"]] *= tp_weight  # leaderboard-exact g is logged; the reward up-weights task progression
    for e in ok:
        per_episode(e, g, ema, completion_weight, togo_lam, reference)

    # alpha per run, oldest -> newest; the ridge prior is the previous run's fit
    prior, alphas = {"alpha": 0.5}, {}
    for run in runs:
        sel = [e for e in ok if e.run == run]
        if not sel:
            continue
        fit = ts.fit_alpha(np.concatenate([e.out["G"] for e in sel]), np.concatenate([e.out["Vo"] for e in sel]),
                           np.concatenate([e.out["Vb"] for e in sel]),
                           np.concatenate([np.full(e.length, i) for i, e in enumerate(sel)]),
                           prior=prior, prior_episodes=alpha_prior_episodes, n_boot=500, seed=round_no)
        fit["g"] = g.tolist()
        alphas[str(run)] = fit
        prior = {"a": fit["a"], "alpha": fit["alpha"]}
        (run / "alpha.json").write_text(json.dumps({FAMILY: fit}, indent=1))

    # advantages, normalised by the newest run's frames (else the pool's)
    for e in ok:
        o = e.out
        o["V"] = alphas[str(e.run)]["alpha"] * (o["Vo"] + o["Vb"])  # the fit's intercept a only centred it
        o["A"] = ts.gae(o["r"], o["V"], lam)
    newest_eps = [e for e in ok if e.run == newest] or ok
    a_new = np.concatenate([e.out["A"] for e in newest_eps])
    mu, sd = float(a_new.mean()), float(a_new.std())
    if sd <= 1e-12:
        sd = 1.0
    for e in ok:
        e.out["A_norm"] = np.clip((e.out["A"] - mu) / sd - pos_threshold, -clip, clip).astype(np.float32)

    # recovery runs (--extra): the pool's fits and normalisation, never fitted on
    rec_eps, rec_info = load_pool([Path(r).resolve() for r in extra]) if extra else ([], {"readers": {}})
    rec_ok = [e for e in rec_eps if e.ok and alphas]
    by_name = {Path(r).name: r for r in runs}
    for e in rec_ok:
        per_episode(e, g, ema, completion_weight, togo_lam, reference)
        src = e.run / "recovery.json"  # names the collect a recovery run branched
        src_name = json.loads(src.read_text())["collect"] if src.exists() else None
        fit = alphas.get(str(by_name.get(src_name, "")), alphas[str(newest)])
        e.out["A"] = ts.gae(e.out["r"], fit["alpha"] * (e.out["Vo"] + e.out["Vb"]), lam)
        e.out["A_norm"] = np.clip((e.out["A"] - mu) / sd - pos_threshold, -clip, clip).astype(np.float32)

    def write(reader, eps, with_td: bool) -> None:
        root = Path(reader.root)
        adv = np.full(len(reader), np.nan, np.float32)
        for e in eps:
            if e.reader is reader:
                adv[e.start: e.start + e.length] = e.out["A_norm"]
        store.write_array(root, "advantage", adv)
        if with_td:
            td = np.full((len(reader), len(ts.TOGO_KEYS)), np.nan, np.float32)
            for e in eps:
                if e.reader is reader:
                    td[e.start: e.start + e.length] = e.out["togo_td"]
            store.write_array(root, "togo_td", td)

    for reader in rec_info["readers"].values():
        write(reader, rec_ok, False)
    for reader in info["readers"].values():
        write(reader, ok, True)
    meta = {"sigma": sd, "lam": lam, "round": round_no, "clip": clip, "ema": ema, "tp_weight": tp_weight,
            "pos_threshold": pos_threshold, "completion_weight": completion_weight, "togo_lam": togo_lam,
            "norm": {"mean": mu, "std": sd}}
    for run in runs:
        (run / "adv_meta.json").write_text(json.dumps(meta, indent=1))
    (state / "score_weights.json").write_text(json.dumps({"round": round_no, "g": g_exact.tolist()}, indent=1))

    diag: dict = {"round": round_no, "newest": str(newest), "pool": [str(r) for r in runs], "skipped": info["skipped"],
                  "sigma": sd, "g": g_exact.tolist(), "tp_weight": tp_weight, "pos_threshold": pos_threshold,
                  "seconds": time.time() - t0, "recovery": {}}
    for run in runs:
        sel = [e for e in ok if e.run == run]
        if sel:
            a_all = np.concatenate([e.out["A_norm"] for e in sel])
            diag[Path(run).name] = {"episodes": len(sel), "success": float(np.mean([e.success for e in sel])),
                                    "alpha": alphas[str(run)]["alpha"], "pct_positive_frames": float((a_all >= 0).mean()),
                                    "mean_adv": float(a_all.mean())}
    if rec_ok:
        a_rec = np.concatenate([e.out["A_norm"] for e in rec_ok])
        diag["recovery"] = {"episodes": len(rec_ok), "mean_adv": float(a_rec.mean()),
                            "pct_positive_frames": float((a_rec >= 0).mean())}
    out = state / f"advantages_round_{round_no}.json"
    out.write_text(json.dumps(diag, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)))
    log.info("advantages round %d: sigma %.4f, %d usable episodes, recovery %d, %.0fs -> %s", round_no, sd, len(ok),
             len(rec_ok), time.time() - t0, out)
    return diag
