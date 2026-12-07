import hashlib
import json

import pytest

from smolvec.errors import ConfigError
from smolvec.manifest import (
    build_manifest,
    match_ids,
    normalise_id,
    read_manifest,
    scan_folder,
)


def _tree(tmp_path):
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_bytes(b"alpha")
    (tmp_path / "docs" / "sub" / "b.md").write_bytes(b"beta")
    (tmp_path / "docs" / ".hidden").write_bytes(b"x")
    (tmp_path / "docs" / ".git").mkdir()
    (tmp_path / "docs" / ".git" / "c").write_bytes(b"x")
    return tmp_path / "docs"


def test_build_manifest(tmp_path):
    m = build_manifest(_tree(tmp_path))
    assert m == {
        "a.md": hashlib.sha256(b"alpha").hexdigest()[:16],
        "sub/b.md": hashlib.sha256(b"beta").hexdigest()[:16],
    }
    assert scan_folder(tmp_path / "docs") == (2, 9)
    with pytest.raises(ConfigError, match="not a folder"):
        build_manifest(tmp_path / "nope")


def test_read_formats(tmp_path):
    j = tmp_path / "m.json"
    j.write_text(json.dumps({"a.md": "h1"}), encoding="utf-8")
    assert read_manifest(j) == {"a.md": "h1"}
    jl = tmp_path / "m.jsonl"
    jl.write_text('{"source": "a.md", "hash": "h1"}\n\n{"source": "b", "hash": "h2"}\n')
    assert read_manifest(jl) == {"a.md": "h1", "b": "h2"}
    c = tmp_path / "m.csv"
    c.write_text("source,hash\na.md,h1\n", encoding="utf-8")
    assert read_manifest(c) == {"a.md": "h1"}


@pytest.mark.parametrize(
    ("name", "body", "msg"),
    [
        ("m.json", "[1]", "object of source id"),
        ("m.json", "{bad", "not valid JSON"),
        ("m.jsonl", '{"source": "a", "hash": "h"}\n{"source": 1}\n', ":2: needs"),
        ("m.csv", "id,h\na,b\n", "'source' and 'hash' columns"),
        ("m.csv", "source,hash\na,\n", ":2: empty"),
        ("m.txt", "", ".json, .jsonl or .csv"),
    ],
)
def test_read_errors(tmp_path, name, body, msg):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigError, match=msg):
        read_manifest(p)
    with pytest.raises(ConfigError, match="not found"):
        read_manifest(tmp_path / "missing.json")


def test_normalise_and_match():
    assert normalise_id(r".\docs\a.md").endswith("docs/a.md")
    manifest = ["a.md", "sub/b.md", "x/readme.md", "y/readme.md"]
    m = match_ids(["a.md", "./a.md", "/home/me/docs/sub/b.md", "readme.md", "gone.md"], manifest)
    assert m.mapping["a.md"] == "a.md" and m.mapping["./a.md"] == "a.md"
    assert m.mapping["/home/me/docs/sub/b.md"] == "sub/b.md"
    assert "readme.md" in m.unmatched  # ambiguous: two readme.md
    assert "gone.md" in m.unmatched
    assert m.exact == 2 and m.suffix == 1 and m.rate == pytest.approx(3 / 5)
