"""Marks every collected test with its layer, from the directory it lives in.

    tests/unit/**, ../dishmatch-core/tests/**  -> unit
    tests/integration/**                       -> integration
    tests/system/**                            -> system
    tests/http/**                              -> http (needs API_BASE_URL: a running deployment)

so `pytest -m unit` / `-m integration` / `-m system` select one layer (the CI runs them as
separate steps). The markers are registered in pyproject.toml.
"""

from __future__ import annotations

from pathlib import Path

import pytest

LAYERS = ("unit", "integration", "system", "http")


def _layer(path: Path) -> str | None:
    parts = path.parts
    for layer in LAYERS:
        if layer in parts:
            return layer
    if "dishmatch-core" in parts:      # the shared package's tests are all pure-function unit tests
        return "unit"
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        layer = _layer(Path(str(item.path)))
        if layer:
            item.add_marker(getattr(pytest.mark, layer))
