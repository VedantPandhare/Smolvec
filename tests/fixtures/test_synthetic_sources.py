from tests.fixtures.synthetic import content_hash, make_index


def _actual_hashes(index):
    by_source: dict[str, list[str]] = {}
    for _, text, source in sorted(zip(index.ids, index.texts, index.sources, strict=True)):
        by_source.setdefault(source, []).append(text)
    return {s: content_hash(t) for s, t in by_source.items()}


def test_planted_source_problems_are_exactly_as_listed():
    index = make_index(seed=3)
    actual = _actual_hashes(index)
    manifest = index.manifest
    p = index.planted

    stale = {s for s in actual if s in manifest and manifest[s] != actual[s]}
    orphan = {s for s in actual if s not in manifest}
    missing = {s for s in manifest if s not in actual}

    assert stale == set(p.stale_sources)
    assert orphan == set(p.orphan_sources)
    assert missing == set(p.missing_sources)
    assert len(stale) == len(orphan) == len(missing) == 5


def test_source_problem_sets_are_disjoint():
    p = make_index(seed=3).planted
    all_sources = p.stale_sources + p.orphan_sources + p.missing_sources
    assert len(all_sources) == len(set(all_sources))


def test_every_other_source_matches_manifest():
    index = make_index(seed=3)
    actual = _actual_hashes(index)
    p = index.planted
    planted = set(p.stale_sources) | set(p.orphan_sources)
    for source, digest in actual.items():
        if source not in planted:
            assert index.manifest[source] == digest
