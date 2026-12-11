"""Bridge to the shared cold-start optimal-transport blocks.

The vendored M14 tree ships its own ``bioisostere_pipeline`` package, so
``from bioisostere_pipeline.coldstart.ot import ...`` would resolve to this
tree and fail.  The shared package lives at the repository root and is loaded
under a unique name instead; ``sys.path`` is never modified.

Baseline (``interaction_module="attention"``) never calls this module, so old
M14 checkpoints and runs do not depend on the repository-root ``src`` tree.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_OT_PACKAGE = "bioisostere_coldstart_ot"
_OT_RELATIVE = Path("src/bioisostere_pipeline/coldstart/ot")


def _find_ot_dir() -> Path:
    override = os.environ.get("COLDSTART_OT_DIR")
    if override:
        directory = Path(override).expanduser().resolve()
        if (directory / "__init__.py").is_file():
            return directory
        raise ImportError(
            f"COLDSTART_OT_DIR={override!r} does not contain __init__.py"
        )
    for parent in Path(__file__).resolve().parents:
        candidate = parent / _OT_RELATIVE
        if (candidate / "__init__.py").is_file():
            return candidate
    raise ImportError(
        "cannot locate src/bioisostere_pipeline/coldstart/ot; "
        "set COLDSTART_OT_DIR to that directory"
    )


def load_ot_package() -> ModuleType:
    """Load (once) the shared OT package under a collision-free name."""
    module = sys.modules.get(_OT_PACKAGE)
    if module is not None:
        return module
    directory = _find_ot_dir()
    spec = importlib.util.spec_from_file_location(
        _OT_PACKAGE,
        directory / "__init__.py",
        submodule_search_locations=[str(directory)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {directory}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_OT_PACKAGE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_OT_PACKAGE, None)
        raise
    return module


def make_ot_cross_block(
    baseline_cls,
    dimension: int,
    heads: int,
    dropout: float,
    ffn_dim: int,
    *,
    interaction_module: str = "attention",
    **ot_kwargs,
):
    """Build an OT interaction block using the shared implementation."""
    package = load_ot_package()
    return package.make_cross_block(
        baseline_cls,
        dimension,
        heads,
        dropout,
        ffn_dim,
        interaction_module=interaction_module,
        **ot_kwargs,
    )


__all__ = ["load_ot_package", "make_ot_cross_block"]
