"""The website's CLI reference matches the CLI.

Regenerate it with: uv run python scripts/export_cli_docs.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cli_reference_is_up_to_date():
    spec = importlib.util.spec_from_file_location(
        "export_cli_docs", ROOT / "scripts" / "export_cli_docs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    committed = (ROOT / "website" / "lib" / "cli-reference.json").read_text(encoding="utf-8")
    assert committed == module.render(), "run: uv run python scripts/export_cli_docs.py"
