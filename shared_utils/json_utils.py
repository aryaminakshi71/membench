"""
JSON helpers that can serialize common ML objects (numpy, torch, Path, etc.).

Use these for writing experiment artifacts so runs don't fail due to
"Object of type ndarray is not JSON serializable".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, IO, Optional


def _default(o: Any) -> Any:
    # Local imports to avoid hard deps.
    try:
        import numpy as np  # type: ignore
    except Exception:  # pragma: no cover
        np = None

    if np is not None:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)

    try:
        import torch  # type: ignore
    except Exception:  # pragma: no cover
        torch = None

    if torch is not None:
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, torch.device):
            return str(o)

    if isinstance(o, Path):
        return str(o)

    if isinstance(o, set):
        return sorted(list(o))

    # Last resort: string representation.
    return str(o)


def dumps(obj: Any, *, indent: int = 2, sort_keys: bool = False) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, default=_default)


def dump(
    obj: Any,
    fp: IO[str],
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> None:
    json.dump(obj, fp, indent=indent, sort_keys=sort_keys, default=_default)


def dump_path(
    obj: Any,
    path: str | Path,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        dump(obj, f, indent=indent, sort_keys=sort_keys)
    return path

