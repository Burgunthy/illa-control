"""Access to the reference solutions under `../third_party` -- import only.

RoboEvalSolution and lehome_solution are read from where they were cloned; nothing is written there and neither is
pip-installed (an editable install would drop build files into them). `use_roboeval()` puts `<repo>/src` on sys.path
and imports `roboeval_solution`; `load_script()` runs one of their `scripts/*.py` as a module.

The simulator venv imports `illa_control.sim.*` too, so this module must not import JAX / openpi itself.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from illa_control import paths

ROBOEVAL = "RoboEvalSolution"
LEHOME = "lehome_solution"


def third_party_dir() -> Path:
    return Path(os.environ.get("ILLA_THIRD_PARTY_DIR", paths.HUB / "third_party")).expanduser().resolve()


def reference_dir(name: str) -> Path:
    d = third_party_dir() / name
    if not (d / "src").is_dir():
        raise FileNotFoundError(
            f"{d / 'src'} not found: clone the reference with its submodules, e.g.\n"
            f"  git clone --recurse-submodules https://github.com/IliaLarchenko/{name}.git {d}\n"
            "(or point ILLA_THIRD_PARTY_DIR at the folder that holds the reference clones)"
        )
    return d


def _add_src(name: str) -> None:
    src = str(reference_dir(name) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def use_roboeval() -> ModuleType:
    """Import and return `roboeval_solution` (RoboEvalSolution/src on sys.path first)."""
    _add_src(ROBOEVAL)
    return importlib.import_module("roboeval_solution")


def roboeval_module(submodule: str) -> ModuleType:
    """Import and return `roboeval_solution.<submodule>` (the package does not import its submodules itself)."""
    use_roboeval()
    return importlib.import_module(submodule if submodule.startswith("roboeval_solution") else f"roboeval_solution.{submodule}")


def load_script(repo: str, script: str) -> ModuleType:
    """`scripts/<script>.py` of a reference repo, executed as module `_ref_<repo>_<script>`."""
    name = f"_ref_{repo}_{script}"
    if name in sys.modules:
        return sys.modules[name]
    path = reference_dir(repo) / "scripts" / f"{script}.py"
    if not path.exists():
        raise FileNotFoundError(path)
    _add_src(repo)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module
