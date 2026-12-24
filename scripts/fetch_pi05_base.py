#!/usr/bin/env python3
"""Fetch the openpi pi0.5 base weights (public GCS bucket, no Hugging Face gating).

    .venv/bin/python scripts/fetch_pi05_base.py [--params-only]

The RoboEval / LeHome solutions start every run from `gs://openpi-assets/checkpoints/pi05_base/params`
(weight_loaders.PiModifiedWeightLoader); the bucket is public and readable anonymously, unlike the Hugging Face
copies (physical-intelligence/pi05, lerobot/pi05), which need gated access.

Files land in the layout openpi.shared.download.maybe_download uses, so that function (and every loader behind it)
finds them locally afterwards:

    $OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/{params,assets}

OPENPI_DATA_HOME defaults to <repo>/data/openpi_cache here (this partition has room; ~/.cache sits on the small
system disk). Re-running resumes: a file whose size already matches is skipped.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUCKET = "openpi-assets"
PREFIX = "checkpoints/pi05_base"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fetch the pi0.5 base weights from the public openpi-assets bucket")
    p.add_argument("--data-home", default=str(REPO / "data" / "openpi_cache"),
                   help="cache root (default <repo>/data/openpi_cache; honours $OPENPI_DATA_HOME if you pass it)")
    p.add_argument("--params-only", action="store_true", help="skip assets/ (per-robot norm stats, tiny)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)

    import gcsfs

    fs = gcsfs.GCSFileSystem(token="anon")
    parts = ["params"] if a.params_only else ["params", "assets"]
    home = Path(a.data_home).expanduser().resolve()
    jobs = []
    for part in parts:
        remote = f"{BUCKET}/{PREFIX}/{part}"
        try:
            listing = fs.ls(remote, detail=True)
        except Exception as e:  # noqa: BLE001
            print(f"cannot list {remote}: {e!r}", file=sys.stderr)
            return 2
        stack, files = [e["name"] for e in listing if e["type"] == "directory"], []
        files += [e for e in listing if e["type"] == "file"]
        while stack:
            for e in fs.ls(stack.pop(), detail=True):
                (stack if e["type"] == "directory" else files).append(e["name"] if e["type"] == "directory" else e)
        for f in files:
            jobs.append((f["name"], home / f["name"], int(f["size"])))

    total = sum(s for _, _, s in jobs) / 1e9
    todo = [(r, d, s) for r, d, s in jobs if not (d.exists() and d.stat().st_size == s)]
    print(f"{len(jobs)} files, {total:.2f} GB; {len(todo)} to download ({sum(s for _, _, s in todo)/1e9:.2f} GB) -> {home}")
    for d in {j[1].parent for j in jobs}:
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    done = [0]

    def pull(job):
        remote, dest, size = job
        tmp = dest.with_name(dest.name + ".part")
        fs.get(remote, str(tmp))
        if tmp.stat().st_size != size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{remote}: got {tmp.stat().st_size if tmp.exists() else 0} bytes, expected {size}")
        os.replace(tmp, dest)
        done[0] += 1
        print(f"  [{done[0]}/{len(todo)}] {dest.name} {size/1e6:.0f} MB  ({time.time() - t0:.0f}s)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(pull, todo))
    dt = time.time() - t0
    print(f"done: {len(jobs)} files, {total:.2f} GB in {dt:.0f}s" + (f" ({sum(s for _, _, s in todo)/1e6/max(dt, 1e-6):.0f} MB/s)" if todo else ""))
    print(f"params: {home / BUCKET / PREFIX / 'params'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
