"""Print the Shrink grid for the SciFact embeddings (run scripts/scifact.py first).

    uv run python scripts/scifact_shrink.py

Two query sources per model: pseudo (1,000 sampled documents, what `smolvec` uses by
default) and the real SciFact test queries. Also recall@10 against SciFact's relevance
judgments, so overlap can be compared with actual retrieval quality.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from smolvec.engine.neighbours import exact_search
from smolvec.sampling import pick_queries
from smolvec.shrink.grid import default_grid
from smolvec.shrink.recommend import make_rows, recommend
from smolvec.shrink.run import ShrinkOptions, measure

ROOT = Path(".smolvec") / "datasets" / "scifact"


def _qrels(info):
    rel: dict[str, set[str]] = {}
    with (ROOT / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                rel.setdefault(row["query-id"], set()).add(row["corpus-id"])
    qpos = {q: i for i, q in enumerate(info["query_ids"])}
    return {qpos[q]: docs for q, docs in rel.items() if q in qpos}


def main() -> None:
    opts = ShrinkOptions()
    for model in ("bge-small", "nomic"):
        path = ROOT / model
        if not (path / "corpus.npy").exists():
            print(f"{model}: missing, run scripts/scifact.py")
            continue
        corpus = np.load(path / "corpus.npy")
        real_q = np.load(path / "queries.npy")
        info = json.loads((path / "info.json").read_text(encoding="utf-8"))
        ids = info["corpus_ids"]
        cells = default_grid(corpus.shape[1])
        rows = pick_queries(ids, 1000)
        qrels = _qrels(info)
        test_q = np.array(sorted(qrels))
        print(f"\n## {model} ({info['model']}, {corpus.shape[1]} dims, {len(ids):,} docs)")
        for label, queries, q_rows in (
            ("pseudo", corpus[rows], rows),
            ("real (test queries)", real_q[test_q], None),
        ):
            t0 = time.perf_counter()
            res = measure(corpus, queries, "cosine", cells, opts, renorm=True, query_rows=q_rows)
            secs = time.perf_counter() - t0
            table = make_rows(res, len(ids), corpus.shape[1])
            # same rule as smolvec: pseudo-queries need target + 0.04
            rec = recommend(table, 0.99 if q_rows is not None else 0.95).row
            print(f"\n### query source: {label} ({len(queries)} queries, {secs:.1f} s)\n")
            recall = {}
            if q_rows is None:
                ex = exact_search(corpus, queries, 10, "cosine")
                hits = [
                    len({ids[j] for j in ex.indices[i]} & qrels[q]) / len(qrels[q])
                    for i, q in enumerate(test_q)
                ]
                recall["exact"] = float(np.mean(hits))
                print(f"recall@10 vs relevance judgments, exact float32: {recall['exact']:.3f}\n")
            print("| dims | precision | oversample | overlap@10 | strict | size |")
            print("|---|---|---|---|---|---|")
            for r in sorted(table, key=lambda r: (-r.cell.dims, r.relative_size, r.oversample)):
                mark = " **(recommended)**" if r == rec else ""
                print(
                    f"| {r.cell.dims} | {r.cell.precision} | {r.oversample} | "
                    f"{r.tolerant:.3f} | {r.strict:.3f} | {r.relative_size:.1%}{mark} |"
                )


if __name__ == "__main__":
    main()
