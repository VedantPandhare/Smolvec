"""Every place that names the release version agrees (checked again by release.yml)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import smolvec

ROOT = Path(__file__).resolve().parents[1]

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def test_versions_agree():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    assert smolvec.__version__ == version
    plugin = json.loads((ROOT / "plugin" / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    assert plugin["version"] == version
    first = re.search(r"^## \[?(\d+\.\d+\.\d+)", (ROOT / "CHANGELOG.md").read_text("utf-8"), re.M)
    assert first and first.group(1) == version


def test_plugin_installs_the_tagged_release():
    version = smolvec.__version__
    args = json.loads((ROOT / "plugin" / ".mcp.json").read_text("utf-8"))["mcpServers"]["smolvec"]
    spec = args["args"][args["args"].index("--from") + 1]
    # Until the first PyPI upload the plugin installs the git tag; after it, the PyPI version.
    assert spec.endswith(f"@v{version}") or spec.endswith(f"=={version}")
