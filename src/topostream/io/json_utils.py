"""
src/topostream/io/json_utils.py
===============================
Shared JSON serialization fallback for NumPy and Python container types.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def json_default(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Python sets for ``json.dump(s)``."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
