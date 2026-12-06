"""Phase 2 acceptance on a 1M-chunk index. Run with SMOLVEC_SLOW=1."""

import numpy as np
import pytest

from smolvec.checks.base import wilson_interval
from smolvec.checks.duplicates import check_duplicates
from smolvec.engine.neighbours import exact_search
from smolvec.sampling import pick_queries
from tests.fixtures.large import write_large_index


@pytest.mark.slow
def test_duplicate_rate_on_1m_index(tmp_path):
    n, dim, q = 1_000_000, 128, 5000
    truth_rows = write_large_index(tmp_path / "v.npy", n, dim, dup_pairs=15_000)
    corpus = np.load(tmp_path / "v.npy", mmap_mode="r")
    ids = [str(i) for i in range(n)]
    q_rows = pick_queries(ids, q)
    ns = exact_search(corpus, np.asarray(corpus[q_rows]), 10, "cosine", query_rows=q_rows)
    result = check_duplicates(ids, ns, n, 0.98)

    # Deterministic part: every sampled chunk with a twin is found, nothing else is.
    truth = set(truth_rows["duplicate_rows"].tolist())
    in_sample = sum(int(r) in truth for r in q_rows)
    assert result.summary["duplicate_rate"] == pytest.approx(in_sample / q)

    # Statistical part: the population rate lies inside a 99.9% interval. (A 95%
    # interval misses about 1 sample in 20 by design; the default sample is one.)
    lo, hi = wilson_interval(in_sample, q, z=3.29)
    assert lo <= len(truth) / n <= hi, (lo, len(truth) / n, hi)
