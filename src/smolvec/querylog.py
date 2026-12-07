"""Query log input (`--queries log.jsonl`, SPEC §7).

One JSON object per line: {"query": "...", "vector": [optional floats], "retrieved_ids": [...]}.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from smolvec.embedders.base import Embedder
from smolvec.engine.neighbours import exact_search
from smolvec.errors import ConfigError


@dataclass
class QueryLog:
    queries: list[str | None]
    vectors: list[list[float] | None]
    retrieved_ids: list[list[str] | None]
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.queries)


def read_query_log(path: Path, dim: int) -> QueryLog:
    if not path.exists():
        raise ConfigError(f"query log not found: {path}")
    log = QueryLog([], [], [])
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{n}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ConfigError(f"{where}: not valid JSON ({e.msg})") from e
            if not isinstance(row, dict):
                raise ConfigError(f"{where}: each line must be a JSON object")
            query, vector, retrieved = row.get("query"), row.get("vector"), row.get("retrieved_ids")
            if query is not None and not isinstance(query, str):
                raise ConfigError(f"{where}: 'query' must be a string")
            if vector is not None:
                if not isinstance(vector, list) or len(vector) != dim:
                    raise ConfigError(f"{where}: 'vector' must be a list of {dim} numbers")
                if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector):
                    raise ConfigError(f"{where}: 'vector' has non-numeric or non-finite values")
            if retrieved is not None and (
                not isinstance(retrieved, list) or not all(isinstance(x, str) for x in retrieved)
            ):
                raise ConfigError(f"{where}: 'retrieved_ids' must be a list of strings")
            if not (query and query.strip()) and vector is None and retrieved is None:
                raise ConfigError(f"{where}: needs 'query', 'vector' or 'retrieved_ids'")
            log.queries.append(query)
            log.vectors.append(vector)
            log.retrieved_ids.append(retrieved)
    if not log.queries:
        raise ConfigError(f"{path}: the query log is empty")
    return log


def log_vectors(log: QueryLog, dim: int, embedder: Embedder | None) -> np.ndarray:
    """[n, dim] float32, NaN rows for queries we could not get a vector for. Texts without a
    vector are embedded only by a verified (or trusted) embedder."""
    out = np.full((len(log), dim), np.nan, np.float32)
    todo = []
    for i, (q, v) in enumerate(zip(log.queries, log.vectors, strict=True)):
        if v is not None:
            out[i] = v
        elif q and q.strip():
            todo.append(i)
    if todo and embedder is not None:
        got = embedder.embed_queries([log.queries[i] for i in todo])  # type: ignore[misc]
        if got.shape[1] == dim:
            out[todo] = got
    elif todo:
        log.notes.append(
            f"{len(todo)} log queries have no vector and no usable embedder: left out."
        )
    return out


def hit_counts(
    log: QueryLog,
    ids: Sequence[str],
    vectors: np.ndarray,
    valid: np.ndarray,
    metric: str,
    qv: np.ndarray | None,
    *,
    k: int = 10,
    max_block_mb: int = 256,
) -> np.ndarray:
    """How many log queries retrieved each chunk: from `retrieved_ids` when the log has them,
    else from an exact top-k search of the query vectors."""
    counts = np.zeros(len(ids), np.int64)
    pos = {c: i for i, c in enumerate(ids)}
    unknown = 0
    search = []
    for i, got in enumerate(log.retrieved_ids):
        if got is not None:
            for c in got[:k]:
                r = pos.get(c)
                if r is None:
                    unknown += 1
                else:
                    counts[r] += 1
        elif qv is not None and np.isfinite(qv[i]).all():
            search.append(i)
    if search:
        ns = exact_search(vectors, qv[search], k, metric, valid=valid, max_block_mb=max_block_mb)
        rows = ns.indices[ns.indices >= 0]
        np.add.at(counts, rows, 1)
    if unknown:
        log.notes.append(
            f"{unknown} retrieved ids in the log are not in this snapshot (deleted chunks, or a "
            "within-mode sample); they were ignored."
        )
    return counts
