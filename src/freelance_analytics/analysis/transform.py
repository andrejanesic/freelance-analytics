"""Pure data-shaping helpers used by the analysis notebook (and tested)."""

from __future__ import annotations

import hashlib
from typing import Any


def flatten(d: dict[str, Any], parent_key: str = "") -> dict[str, Any]:
    """Flatten a nested dict into a single level.

    Nested keys are concatenated with the first letter of each child key
    upper-cased, e.g. ``{"a": {"b": 1}}`` -> ``{"aB": 1}``. Raises if two
    different paths would collide on the same flattened key.
    """
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        if parent_key:
            k = k[0].upper() + k[1:]
        new_key = f"{parent_key}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten(v, new_key).items())
        else:
            items.append((new_key, v))
    if len({x[0] for x in items}) != len(items):
        raise ValueError("Flattened keys collide")
    return dict(items)


def content_hash(payload: str) -> str:
    """Stable MD5 of a payload, used by the pollers to dedupe snapshots."""
    return hashlib.md5(payload.encode("utf-8")).hexdigest()
