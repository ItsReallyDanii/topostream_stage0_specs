"""Tests for packaged JSON schema and repository-root schema parity."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ROOT_SCHEMAS_DIR = _REPO_ROOT / "schemas"
_PACKAGED_SCHEMAS_DIR = _REPO_ROOT / "src" / "topostream" / "schemas"


def test_packaged_schemas_match_repo_root_schemas() -> None:
    """Bundled schemas under src/topostream/schemas/ stay in sync with schemas/."""
    root_files = sorted(p.name for p in _ROOT_SCHEMAS_DIR.glob("*.schema.json"))
    packaged_files = sorted(p.name for p in _PACKAGED_SCHEMAS_DIR.glob("*.schema.json"))

    assert root_files == ["topology_event_stream.schema.json"]
    assert packaged_files == root_files

    for filename in root_files:
        root_text = (_ROOT_SCHEMAS_DIR / filename).read_text(encoding="utf-8")
        packaged_text = (_PACKAGED_SCHEMAS_DIR / filename).read_text(encoding="utf-8")
        assert packaged_text == root_text, (
            f"Packaged schema {filename} drifted from repo-root schemas/{filename}"
        )


def test_importlib_resources_loads_packaged_schema() -> None:
    """Runtime schema is readable via importlib.resources."""
    resource = resources.files("topostream").joinpath(
        "schemas", "topology_event_stream.schema.json"
    )
    assert resource.is_file()
    with resource.open("r", encoding="utf-8") as f:
        parsed = json.load(f)
    assert isinstance(parsed, dict)
    assert "$schema" in parsed
