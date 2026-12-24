#!/usr/bin/env bash
# One-shot setup of illa-control on a new machine. Mirrors RoboEvalSolution/setup.sh --no-sim: the policy / training
# environment only (the Newton simulator keeps its own venv: ../../in-hand/isaac-newton/.venv).
#
#   bash setup.sh              # openpi export + patches, .venv (uv sync), import smoke test
#   bash setup.sh --no-smoke   # skip the smoke test
#   bash setup.sh --cuda12     # NVIDIA driver < 580 (no CUDA 13): JAX with its CUDA 12 plugin instead of CUDA 13
#
# Nothing under ../third_party is written. openpi @ c23745b is exported from the reference clone (git archive,
# read-only) into third_party/openpi (gitignored), where the reference's patches/openpi/*.patch are applied
# idempotently. RoboEvalSolution and lehome_solution are imported from ../third_party by src/illa_control/refs.py
# (sys.path only; never pip-installed from there, which would write build files into them).
#
# Layout: data/, outputs/, runs/, logs/ live next to nothing -- inside this repo, all gitignored.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$PWD
SMOKE=1; CUDA12=0
for arg in "$@"; do
  case "$arg" in
    --no-smoke) SMOKE=0 ;;
    --cuda12) CUDA12=1 ;;
    *) echo "unknown option $arg"; exit 1 ;;
  esac
done

THIRD_PARTY=${ILLA_THIRD_PARTY_DIR:-"$REPO/../third_party"}
REF="$THIRD_PARTY/RoboEvalSolution"
OPENPI_COMMIT=c23745b5ad24e98f66967ea795a07b2588ed6c79   # the commit both reference repos pin
OPENPI_SRC="$REPO/third_party/openpi"

command -v uv >/dev/null || { echo "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

echo "== reference clones (read-only): $THIRD_PARTY"
[ -d "$REF/openpi" ] || { echo "missing $REF/openpi (git clone --recurse-submodules https://github.com/IliaLarchenko/RoboEvalSolution.git)"; exit 1; }
[ -d "$THIRD_PARTY/lehome_solution" ] || { echo "missing $THIRD_PARTY/lehome_solution (git clone --recurse-submodules https://github.com/IliaLarchenko/lehome_solution.git)"; exit 1; }
git -C "$REF/openpi" cat-file -e "${OPENPI_COMMIT}^{commit}" || { echo "$REF/openpi has no commit $OPENPI_COMMIT"; exit 1; }

echo "== openpi export -> third_party/openpi @ ${OPENPI_COMMIT:0:7}"
if [ -f "$OPENPI_SRC/src/openpi/shared/array_typing.py" ]; then
  echo "already exported"
else
  mkdir -p "$OPENPI_SRC"
  git -C "$REF/openpi" archive "$OPENPI_COMMIT" | tar -x -C "$OPENPI_SRC"
fi
echo "$OPENPI_COMMIT" > "$OPENPI_SRC/OPENPI_COMMIT"

echo "== patches (patches/openpi/*.patch of the reference, applied idempotently)"
for p in "$REF"/patches/openpi/*.patch; do
  [ -e "$p" ] || continue
  if (cd "$OPENPI_SRC" && patch -p1 -R --dry-run -s < "$p" >/dev/null 2>&1); then
    echo "already applied: $(basename "$p")"
  else
    (cd "$OPENPI_SRC" && patch -p1 -s < "$p") && echo "applied: $(basename "$p")"
  fi
done

mkdir -p "$REPO"/data "$REPO"/outputs "$REPO"/runs "$REPO"/logs

echo "== training / inference env (.venv, python 3.12)"
# The uv cache holds the CUDA wheels twice over (torch cu130 + jax cuda13, ~20 GB): keep it on this repo's
# filesystem unless the caller already chose one (UV_CACHE_DIR).
export UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO/.uv-cache}"
export UV_HTTP_TIMEOUT=300
uv sync   # uv.lock is committed: the reference's resolution (same versions for every shared package)
if [ "$CUDA12" = 1 ]; then  # NVIDIA driver < 580: the same JAX with its CUDA 12 plugin instead of CUDA 13
  JAXV=$(.venv/bin/python -c "import jax; print(jax.__version__)")
  VIRTUAL_ENV=.venv uv pip uninstall -q jax-cuda13-plugin jax-cuda13-pjrt
  VIRTUAL_ENV=.venv uv pip install -q "jax[cuda12]==$JAXV"
fi

cat <<EOF

Done. Useful environment:
  .venv/bin/python ...                                        # not \`uv run\` (it re-syncs to the lockfile)
  export XLA_PYTHON_CLIENT_PREALLOCATE=false                  # share the GPU with the Newton simulator
  export PATH=$REPO/.venv/lib/python3.12/site-packages/nvidia/cu13/bin:\$PATH   # ptxas for Blackwell GPUs
Assets:   .venv/bin/python scripts/convert_dataset.py --src ../antigravity-robotics/data/fold_towel_scripted_v1 --out data/stores/demos
          .venv/bin/python scripts/prepare_assets.py
Training: .venv/bin/python scripts/train_bc.py --exp_name <name>
Tests:    .venv/bin/python -m pytest -q tests
EOF
if [ "$CUDA12" = 1 ]; then
  echo "--cuda12: run the training env with UV_NO_SYNC=1 (uv run ...) or .venv/bin/python: a syncing 'uv run'"
  echo "          reinstalls the locked CUDA 13 JAX plugin next to the CUDA 12 one."
fi
[ "$SMOKE" = 1 ] || exit 0

echo "== smoke test"
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/smoke_env.py
