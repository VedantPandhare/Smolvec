from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from smolvec.mcp_server import build_server, scrub  # noqa: E402
from tests.adapters.export import to_files  # noqa: E402
from tests.checks.helpers import snapshot_of  # noqa: E402
from tests.fixtures.synthetic import make_index  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A planted snapshot in tmp_path/snaps; reports land in tmp_path/.smolvec/reports."""
    index = make_index()
    snap = snapshot_of(index, tmp_path / "x", name="planted")
    monkeypatch.chdir(tmp_path)
    return index, snap, snap.path.parent


async def _call(server, tool, **args):
    async with Client(server) as client:
        result = await client.call_tool(tool, args)
    if result.is_error:
        return {"error": " ".join(c.text for c in result.content)}
    data = result.structured_content
    return data["result"] if isinstance(data, dict) and set(data) == {"result"} else data


async def _checkup(server, **extra):
    return await _call(
        server, "run_checkup", snapshot="planted", embedder="none", sample_queries=500, **extra
    )


async def test_checkup_needs_confirm_then_reports(work, tmp_path):
    _, _, root = work
    server = build_server(root)
    est = await _checkup(server)
    assert est["status"] == "needs_confirmation" and est["estimated_time"]
    assert not (tmp_path / ".smolvec" / "reports").exists()

    done = await _checkup(server, confirm=True)
    assert done["status"] == "done", done
    assert {c["check"] for c in done["checks"]} >= {"broken", "duplicates", "hubs", "shrink"}
    assert done["mode"] == "full" and done["queries"] == 500
    assert json.loads(open(done["report_json"], encoding="utf-8").read())["schema_version"]

    listed = await _call(server, "list_snapshots")
    assert listed[0]["name"] == "planted" and listed[0]["report"]


async def test_findings_and_text_switch(work):
    _, _, root = work
    server = build_server(root)
    missing = await _call(server, "get_findings", snapshot="planted")
    assert "run_checkup first" in missing["error"]
    await _checkup(server, confirm=True)

    got = await _call(server, "get_findings", snapshot="planted", limit=5)
    conf = [f["confidence"] for f in got["findings"]]
    assert len(conf) == 5 and conf == sorted(conf, key=["high", "medium", "low"].index)
    assert got["more"] > 0 and any(f["previews"] for f in got["findings"])

    bare = await _call(server, "get_findings", snapshot="planted", include_text=False)
    assert all(not f["previews"] for f in bare["findings"])
    dup = await _call(server, "get_findings", snapshot="planted", check="duplicates")
    assert {f["check"] for f in dup["findings"]} == {"duplicates"}
    assert "error" in await _call(server, "get_findings", snapshot="planted", check="nope")


async def test_explain_chunk(work):
    index, snap, root = work
    server = build_server(root)
    await _checkup(server, confirm=True)
    group = index.planted.duplicate_groups[0]
    got = await _call(server, "explain_chunk", snapshot="planted", chunk_id=group[1])
    assert any(f["check"] == "duplicates" for f in got["findings"])
    assert any(c.startswith("duplicate") for c in got["likely_causes"])
    assert len(got["neighbours"]) == 10 and got["text"]
    assert group[0] in [n["id"] for n in got["neighbours"]][:3]
    assert group[1] not in [n["id"] for n in got["neighbours"]]

    bare = await _call(
        server, "explain_chunk", snapshot="planted", chunk_id=group[1], include_text=False
    )
    assert "text" not in bare and all("text" not in n for n in bare["neighbours"])
    assert "error" in await _call(server, "explain_chunk", snapshot="planted", chunk_id="nope")


async def test_recommend_compression(work):
    _, _, root = work
    server = build_server(root)
    est = await _call(server, "recommend_compression", snapshot="planted", sample_queries=300)
    assert est["status"] == "needs_confirmation"
    done = await _call(
        server, "recommend_compression", snapshot="planted", sample_queries=300, confirm=True
    )
    assert done["status"] == "done" and done["recommended"]["met_target"] is not None
    assert done["query_source"] == "pseudo" and done["config_files"]


async def test_take_snapshot_from_config(tmp_path, monkeypatch):
    index = make_index(n=400, plant=False)
    src = tmp_path / "src"
    src.mkdir()
    vectors, records = to_files(index, src)
    cfg = tmp_path / "smolvec.toml"
    cfg.write_text(
        f'[source]\ntype = "files"\nvectors = "{vectors.as_posix()}"\n'
        f'records = "{records.as_posix()}"\nmetric = "{index.metric}"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "snaps"
    server = build_server(root)
    est = await _call(server, "take_snapshot", config=str(cfg), name="s1")
    assert est["status"] == "needs_confirmation" and not root.exists()
    done = await _call(server, "take_snapshot", config=str(cfg), name="s1", confirm=True)
    assert done["status"] == "done" and done["chunks"] == len(index.ids)
    assert (root / "s1" / "meta.json").exists()


async def test_diff_snapshots(work):
    _, _, root = work
    server = build_server(root)
    est = await _call(server, "diff_snapshots", a="planted", b="planted")
    assert est["status"] == "needs_confirmation"
    done = await _call(server, "diff_snapshots", a="planted", b="planted", confirm=True)
    assert done["status"] == "done" and done["gate_failed"] is False


async def test_remote_models_need_the_users_config(work, monkeypatch):
    _, _, root = work
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    server = build_server(root)
    for confirm in (False, True):
        got = await _call(
            server,
            "run_checkup",
            snapshot="planted",
            embedder="gemini:gemini-embedding-001",
            confirm=confirm,
        )
        assert "allow_remote = true" in got["error"]
        assert "test-key-not-real" not in got["error"]


async def test_tools_are_read_only_and_take_no_secrets(work):
    _, _, root = work
    async with Client(build_server(root)) as client:
        tools = (await client.list_tools()).tools
    names = {t.name for t in tools}
    assert names == {
        "list_snapshots",
        "get_findings",
        "explain_chunk",
        "take_snapshot",
        "run_checkup",
        "recommend_compression",
        "diff_snapshots",
    }
    for t in tools:
        assert not t.annotations.destructive_hint
        params = set(t.input_schema.get("properties", {}))
        assert not params & {"api_key", "key", "password", "url", "dsn", "token", "allow_remote"}
        assert "ctx" not in params


def test_scrub(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "pcsk_secret123")
    text = "failed: postgresql://me:hunter2@db:5432/x and key pcsk_secret123"
    out = scrub(text)
    assert "hunter2" not in out and "pcsk_secret123" not in out
    assert "postgresql://***@db:5432/x" in out


async def test_smolvec_mcp_over_stdio(work, tmp_path):
    import os
    import sys

    from mcp import StdioServerParameters

    _, _, root = work
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from smolvec.cli import app; app()", "mcp", "--root", str(root)],
        cwd=str(tmp_path),
        env=dict(os.environ),
    )
    async with Client(params) as client:
        result = await client.call_tool("list_snapshots", {})
    assert not result.is_error
    assert result.structured_content["result"][0]["name"] == "planted"
