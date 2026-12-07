"""Phase 4 acceptance: on SciFact, e5 with its prefixes finds more relevant documents than
without (manual; needs scripts/scifact.py --models e5-small,e5-small-noprefix)."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(".smolvec/datasets/scifact")


def hit_at_10(model_key: str) -> float:
    d = ROOT / model_key
    if not (d / "corpus.npy").exists():
        pytest.skip(f"SciFact cache missing for {model_key}")
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    corpus, queries = np.load(d / "corpus.npy"), np.load(d / "queries.npy")
    qrels: dict[str, set[str]] = {}
    with (ROOT / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            q, c, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(q, set()).add(c)
    qpos = {q: i for i, q in enumerate(info["query_ids"])}
    cids = info["corpus_ids"]
    test = sorted(qrels)
    top = np.argsort(-(queries[[qpos[q] for q in test]] @ corpus.T), axis=1)[:, :10]
    return float(np.mean([bool({cids[j] for j in top[i]} & qrels[q]) for i, q in enumerate(test)]))


def test_e5_prefix_beats_no_prefix():
    with_prefix, without = hit_at_10("e5-small"), hit_at_10("e5-small-noprefix")
    print(f"e5-small-v2 hit@10: with prefix {with_prefix:.3f}, without {without:.3f}")
    assert with_prefix > without
