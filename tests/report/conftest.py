from __future__ import annotations

import pytest

from smolvec.checks.run import VectorCheckOptions, run_vector_checks
from smolvec.checks.staleness import check_staleness
from smolvec.checks.text import TextCheckOptions, run_reachability
from smolvec.shrink.run import ShrinkOptions, run_shrink
from tests.checks.helpers import snapshot_of
from tests.fixtures.synthetic import make_index


@pytest.fixture(scope="session")
def planted(tmp_path_factory):
    """A full checkup of the planted fixture: vector checks, reachability estimate,
    staleness and Shrink. Returns (index, snapshot, checkup, shrink outcome)."""
    tmp = tmp_path_factory.mktemp("report")
    index = make_index()
    snap = snapshot_of(index, tmp, hashes=True)
    checkup = run_vector_checks(snap, VectorCheckOptions())
    reach = run_reachability(
        snap,
        checkup,
        embedder=None,
        verification=None,
        plan=None,
        factory=None,
        opts=TextCheckOptions(),
    )
    checkup.results.append(reach.result)
    checkup.results.append(
        check_staleness(snap.ids, snap.metadata(), index.manifest, hash_field="content_hash")
    )
    outcome = run_shrink(snap, ShrinkOptions(queries=300), checkup=checkup)
    checkup.results.append(outcome.result)
    return index, snap, checkup, outcome
