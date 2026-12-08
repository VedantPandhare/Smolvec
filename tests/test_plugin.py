"""The Claude Code plugin and marketplace files are consistent (`claude plugin validate` runs
locally; CI has no claude CLI)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugin"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_manifest_and_marketplace_agree():
    manifest = _json(PLUGIN / ".claude-plugin" / "plugin.json")
    market = _json(ROOT / ".claude-plugin" / "marketplace.json")
    (entry,) = market["plugins"]
    assert entry["name"] == manifest["name"] == "smolvec"
    assert (ROOT / entry["source"]).resolve() == PLUGIN
    assert manifest["license"] == "Apache-2.0"
    # only plugin.json lives in .claude-plugin/
    assert [p.name for p in (PLUGIN / ".claude-plugin").iterdir()] == ["plugin.json"]


def test_mcp_server_entry():
    server = _json(PLUGIN / ".mcp.json")["mcpServers"]["smolvec"]
    assert server["command"] == "uvx"
    assert server["args"][-2:] == ["smolvec", "mcp"]
    spec = server["args"][server["args"].index("--from") + 1]
    extras = re.search(r"\[(.*?)\]", spec).group(1).split(",")
    assert {"mcp", "chroma", "qdrant", "pgvector", "pinecone"} <= set(extras)
    assert "env" not in server  # secrets come from the user's environment, never from here


def test_skills_have_frontmatter_and_rules():
    skills = sorted(p.parent.name for p in (PLUGIN / "skills").glob("*/SKILL.md"))
    assert skills == ["index-checkup", "shrink"]
    for name in skills:
        text = (PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
        front = re.match(r"---\n(.*?)\n---\n", text, re.S)
        assert front, name
        assert f"name: {name}" in front.group(1)
        assert re.search(r"^description: .{40,}", front.group(1), re.M)
        assert "confirm" in text and "never" in text.lower()
