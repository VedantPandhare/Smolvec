import pytest

from smolvec.errors import ConfigError
from smolvec.preflight import (
    GB,
    check,
    choose_mode,
    estimate_snapshot,
    human_bytes,
    human_seconds,
    machine_resources,
    tier_of,
)


@pytest.mark.parametrize(
    ("count", "dim", "tier"),
    [
        (100_000, 768, "small"),
        (1_000_000, 768, "small"),
        (5_000_000, 768, "medium"),
        (20_000_000, 768, "large"),
        (5_000_000, 3072, "large"),
    ],
)
def test_tiers_follow_vector_volume(count, dim, tier):
    assert tier_of(count, dim) == tier


def test_auto_mode_full_for_small_and_medium():
    d = choose_mode("qdrant", 5_000_000, 768)
    assert (d.mode, d.sample_p, d.tier) == ("full", 1.0, "medium")


def test_auto_mode_within_for_large():
    d = choose_mode("qdrant", 20_000_000, 768, within_chunks=200_000)
    assert d.mode == "within"
    assert d.sample_p == pytest.approx(0.01)


def test_pinecone_defaults_to_within_even_when_small():
    d = choose_mode("pinecone", 1_000_000, 768)
    assert d.mode == "within"
    assert d.sample_p == pytest.approx(0.2)


def test_requested_mode_wins_and_bad_mode_rejected():
    assert choose_mode("qdrant", 20_000_000, 768, "full").mode == "full"
    assert choose_mode("chroma", 1000, 8, "within", within_chunks=100).sample_p == 0.1
    with pytest.raises(ConfigError):
        choose_mode("chroma", 1000, 8, "sometimes")


def test_within_p_capped_at_one():
    assert choose_mode("chroma", 1000, 8, "within", within_chunks=5000).sample_p == 1.0


def _est(count=1_000_000, dim=768, source="qdrant", p=1.0):
    return estimate_snapshot(source, count, dim, p, 1000)


def test_estimate_scales_with_sample():
    full, within = _est(), _est(p=0.1)
    assert within.disk_bytes == pytest.approx(full.disk_bytes / 10, rel=0.01)
    assert within.rows_read == full.rows_read  # non-Pinecone sources read everything


def test_stop_when_disk_insufficient():
    pf = check(_est(), free_disk=1 * GB, available_ram=16 * GB, batch_size=1000, dim=768)
    assert pf.stop and "not enough disk" in pf.stop


def test_confirm_when_over_half_of_free_disk():
    e = _est()
    pf = check(
        e, free_disk=int(e.disk_bytes * 1.5), available_ram=16 * GB, batch_size=1000, dim=768
    )
    assert pf.stop is None and pf.needs_confirm
    assert any("half" in w for w in pf.warnings)


def test_confirm_when_slow():
    pf = check(
        _est(count=50_000_000),
        free_disk=10_000 * GB,
        available_ram=16 * GB,
        batch_size=1000,
        dim=768,
    )
    assert pf.needs_confirm
    assert any("take about" in w for w in pf.warnings)


def test_no_questions_for_small_fast_runs():
    pf = check(
        _est(count=10_000), free_disk=100 * GB, available_ram=16 * GB, batch_size=1000, dim=768
    )
    assert pf.stop is None and not pf.needs_confirm and pf.warnings == []
    assert len(pf.lines()) == 3


def test_low_ram_shrinks_batch_size():
    pf = check(_est(), free_disk=100 * GB, available_ram=20 * 1024**2, batch_size=1000, dim=768)
    assert pf.batch_size < 1000
    assert pf.estimate.peak_ram_bytes <= 0.5 * 20 * 1024**2
    assert any("batch size" in w for w in pf.warnings)


def test_machine_resources_for_missing_dir(tmp_path):
    free, ram = machine_resources(tmp_path / "does" / "not" / "exist")
    assert free > 0 and ram > 0


def test_human_formats():
    assert human_bytes(512) == "512 B"
    assert human_bytes(3 * GB) == "3.0 GB"
    assert human_seconds(30) == "30 s"
    assert human_seconds(600) == "10 min"
    assert human_seconds(4000) == "1 h 6 min"
