import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from smolvec import cli, service
from smolvec.preflight import GB
from smolvec.snapshot import Snapshot

runner = CliRunner()


def _files_config(tmp_path):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "v.npy", rng.standard_normal((120, 16)).astype(np.float32))
    pq.write_table(
        pa.table({"id": [f"c{i}" for i in range(120)], "text": ["t"] * 120}), tmp_path / "r.parquet"
    )
    cfg = tmp_path / "smolvec.toml"
    cfg.write_text(
        '[source]\ntype = "files"\n'
        f'vectors = "{(tmp_path / "v.npy").as_posix()}"\n'
        f'records = "{(tmp_path / "r.parquet").as_posix()}"\n'
        'metric = "cosine"\n'
    )
    return cfg


def _run(*args):
    return runner.invoke(cli.app, list(args))


def test_version():
    result = _run("--version")
    assert result.exit_code == 0 and "smolvec" in result.output


def test_init_writes_config_and_gitignore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("node_modules/")
    assert _run("init").exit_code == 0
    assert (tmp_path / "smolvec.toml").exists()
    assert ".smolvec/" in (tmp_path / ".gitignore").read_text().splitlines()
    assert _run("init").exit_code == 2  # refuses to overwrite
    assert _run("init", "--force").exit_code == 0
    assert (tmp_path / ".gitignore").read_text().count(".smolvec/") == 1


def test_snapshot_from_files(tmp_path):
    cfg = _files_config(tmp_path)
    result = _run("snapshot", "--config", str(cfg), "--out", str(tmp_path / "s"), "--name", "x")
    assert result.exit_code == 0, result.output
    assert "Pre-flight" in result.output and "Snapshot written" in result.output
    snap = Snapshot.open(tmp_path / "s" / "x")
    assert snap.meta.count == 120 and snap.meta.mode == "full"


def test_snapshot_within_mode_flag(tmp_path):
    cfg = _files_config(tmp_path)
    result = _run(
        "snapshot",
        "--config",
        str(cfg),
        "--out",
        str(tmp_path / "s"),
        "--name",
        "w",
        "--mode",
        "within",
    )
    assert result.exit_code == 0, result.output
    assert Snapshot.open(tmp_path / "s" / "w").meta.mode == "within"


def test_preflight_disk_stop_exits_4(tmp_path, monkeypatch):
    cfg = _files_config(tmp_path)
    monkeypatch.setattr(service, "machine_resources", lambda _: (10, 16 * GB))
    result = _run("snapshot", "--config", str(cfg), "--out", str(tmp_path / "s"))
    assert result.exit_code == 4
    assert "not enough disk" in result.output
    assert not (tmp_path / "s").exists()


def test_declined_confirmation_writes_nothing(tmp_path, monkeypatch):
    cfg = _files_config(tmp_path)
    monkeypatch.setattr(service, "machine_resources", lambda _: (50_000, 16 * GB))
    result = runner.invoke(
        cli.app, ["snapshot", "--config", str(cfg), "--out", str(tmp_path / "s")], input="n\n"
    )
    assert result.exit_code == 0
    assert "Cancelled" in result.output
    assert not (tmp_path / "s").exists()


def test_yes_skips_confirmation(tmp_path, monkeypatch):
    cfg = _files_config(tmp_path)
    monkeypatch.setattr(service, "machine_resources", lambda _: (50_000, 16 * GB))
    result = _run("snapshot", "--config", str(cfg), "--out", str(tmp_path / "s"), "--yes")
    assert result.exit_code == 0, result.output


def test_bad_config_exits_2(tmp_path):
    cfg = tmp_path / "smolvec.toml"
    cfg.write_text('[source]\ntype = "files"\n')
    result = _run("snapshot", "--config", str(cfg))
    assert result.exit_code == 2
    assert "source.vectors" in result.output


def _pinecone_cfg(tmp_path, cap):
    cfg = tmp_path / "smolvec.toml"
    cfg.write_text(
        f'[source]\ntype = "pinecone"\ncollection = "docs"\n[pinecone]\nmax_read_units = {cap}\n'
    )
    return cfg


def _fake_pinecone(monkeypatch, n):
    from smolvec.adapters.pinecone import PineconeAdapter
    from tests.adapters.fake_pinecone import fake_from_synthetic
    from tests.fixtures.synthetic import make_index

    index = make_index(seed=5, n=n, dim=16, n_topics=5, plant=False)
    client, fake = fake_from_synthetic(index)

    def factory(src, max_read_units=None):
        return PineconeAdapter(src.collection, max_read_units=max_read_units, client=client)

    monkeypatch.setattr(service, "open_source", factory)
    return fake


def test_pinecone_asks_before_spending(tmp_path, monkeypatch):
    fake = _fake_pinecone(monkeypatch, 500)
    cfg = _pinecone_cfg(tmp_path, 10_000)
    result = runner.invoke(
        cli.app, ["snapshot", "--config", str(cfg), "--out", str(tmp_path / "s")], input="n\n"
    )
    assert result.exit_code == 0
    assert "Pinecone read units" in result.output and "Cancelled" in result.output
    assert fake.read_units == 0  # nothing was read before the user said yes


def test_pinecone_sample_lowered_to_fit_cap(tmp_path, monkeypatch):
    fake = _fake_pinecone(monkeypatch, 3000)
    cfg = _pinecone_cfg(tmp_path, 100)
    result = _run(
        "snapshot",
        "--config",
        str(cfg),
        "--out",
        str(tmp_path / "s"),
        "--name",
        "p",
        "--mode",
        "full",
        "--yes",
    )
    assert result.exit_code == 0, result.output
    assert "lowered to fit max_read_units" in result.output
    snap = Snapshot.open(tmp_path / "s" / "p")
    assert snap.meta.mode == "within" and snap.meta.complete
    assert fake.read_units <= 100


def test_pinecone_stops_when_listing_alone_is_over_cap(tmp_path, monkeypatch):
    fake = _fake_pinecone(monkeypatch, 3000)
    cfg = _pinecone_cfg(tmp_path, 20)
    result = _run("snapshot", "--config", str(cfg), "--out", str(tmp_path / "s"), "--yes")
    assert result.exit_code == 4
    assert "listing the index alone" in result.output
    assert fake.read_units == 0
