"""pgvector (PostgreSQL). Every transaction is READ ONLY; rows stream through a server cursor.

The connection string comes only from the DATABASE_URL environment variable.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from typing import Any

import numpy as np

from smolvec.adapters.base import Batch, SourceInfo
from smolvec.errors import ConfigError, SourceError

_OPCLASS_METRICS = {"l2_ops": "l2", "ip_ops": "dot", "cosine_ops": "cosine", "l1_ops": "l1"}


def metrics_from_indexdefs(indexdefs: list[str], column: str) -> set[str]:
    """Metrics implied by the opclasses of vector indexes on `column`."""
    found = set()
    pattern = re.compile(rf'\(\s*"?{re.escape(column)}"?\s+(\w+)')
    for definition in indexdefs:
        for opclass in pattern.findall(definition):
            for suffix, metric in _OPCLASS_METRICS.items():
                if opclass.endswith(suffix):
                    found.add(metric)
    return found


class PgvectorAdapter:
    source_type = "pgvector"

    def __init__(
        self,
        table: str,
        vector_field: str = "embedding",
        id_field: str = "",
        text_field: str = "text",
        metric: str = "",
        dsn: str | None = None,
    ) -> None:
        try:
            import psycopg
        except ImportError as e:
            msg = "pgvector support is not installed: pip install smolvec[pgvector]"
            raise ConfigError(msg) from e
        from smolvec.adapters import normalize_metric

        if not table:
            raise ConfigError("source.collection (the table name) is required for pgvector")
        dsn = dsn or os.environ.get("DATABASE_URL")
        if not dsn:
            raise ConfigError("set the DATABASE_URL environment variable for pgvector")
        try:
            self.conn = psycopg.connect(dsn, autocommit=False)
        except psycopg.Error as e:
            raise SourceError(f"cannot connect to PostgreSQL: {type(e).__name__}") from None
        self.conn.read_only = True  # every transaction psycopg opens is READ ONLY
        self.vector_field = vector_field
        self.id_field = id_field or "id"
        self.text_field = text_field

        row = self.conn.execute(
            "SELECT n.nspname, c.relname FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.oid = to_regclass(%s)",
            (table,),
        ).fetchone()
        if row is None:
            raise SourceError(f"table {table!r} not found")
        self.schema, self.table = row
        columns = dict(
            self.conn.execute(
                "SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped",
                (table,),
            ).fetchall()
        )
        vtype = columns.get(vector_field)
        if vtype is None:
            raise ConfigError(f"no column {vector_field!r} in {table!r} (set source.vector_field)")
        if not re.match(r"^(vector|halfvec)\b", vtype):
            raise SourceError(f"column {vector_field!r} has type {vtype}; need vector or halfvec")
        if self.id_field not in columns:
            raise ConfigError(f"no id column {self.id_field!r} in {table!r} (set source.id_field)")
        self.has_text = text_field in columns
        size = re.search(r"\((\d+)\)", vtype)
        self.dim = int(size.group(1)) if size else self._dim_from_data()

        if metric:
            self.metric = normalize_metric(metric)
        else:
            defs = [
                r[0]
                for r in self.conn.execute(
                    "SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
                    (self.schema, self.table),
                ).fetchall()
            ]
            found = metrics_from_indexdefs(defs, vector_field)
            if len(found) != 1:
                why = "no vector index" if not found else f"indexes for {sorted(found)}"
                raise ConfigError(f"{why} on {vector_field!r}: set source.metric")
            self.metric = found.pop()
        self.conn.commit()

    def _sql_names(self) -> dict[str, Any]:
        from psycopg import sql

        return {
            "t": sql.Identifier(self.schema, self.table),
            "v": sql.Identifier(self.vector_field),
            "id": sql.Identifier(self.id_field),
            "txt": sql.Identifier(self.text_field),
        }

    def _dim_from_data(self) -> int:
        from psycopg import sql

        n = self._sql_names()
        q = sql.SQL("SELECT array_length({v}::real[], 1) FROM {t} WHERE {v} IS NOT NULL LIMIT 1")
        row = self.conn.execute(q.format(**n)).fetchone()
        if row is None:
            raise SourceError("cannot infer the vector dimension: the table has no vectors")
        return int(row[0])

    def describe(self) -> SourceInfo:
        from psycopg import sql

        q = sql.SQL("SELECT count(*) FROM {t}").format(**self._sql_names())
        count = self.conn.execute(q).fetchone()[0]
        self.conn.commit()
        return SourceInfo(
            "pgvector", f"{self.schema}.{self.table}", int(count), self.dim, self.metric
        )

    def iter_batches(self, batch_size: int) -> Iterator[Batch]:
        from psycopg import sql

        n = self._sql_names()
        text = sql.SQL("{txt}::text").format(**n) if self.has_text else sql.SQL("NULL::text")
        drop = [self.id_field, self.vector_field] + ([self.text_field] if self.has_text else [])
        meta = sql.SQL("to_jsonb(r) - {drop}::text[]").format(drop=sql.Literal(drop))
        query = sql.SQL("SELECT {id}::text, {v}::real[], {text}, {meta} FROM {t} AS r").format(
            text=text, meta=meta, **n
        )
        try:
            with self.conn.cursor(name="smolvec_snapshot") as cur:
                cur.itersize = batch_size
                cur.execute(query)
                while rows := cur.fetchmany(batch_size):
                    vectors = np.full((len(rows), self.dim), np.nan, dtype=np.float32)
                    for i, r in enumerate(rows):
                        if r[1] is not None:  # NULL vector stays NaN: reported as broken
                            if len(r[1]) != self.dim:
                                raise SourceError(f"wrong dimension for id {r[0]!r}")
                            vectors[i] = r[1]
                    yield Batch(
                        ids=[r[0] for r in rows],
                        vectors=vectors,
                        metadata=[dict(r[3] or {}) for r in rows],
                        texts=[r[2] for r in rows],
                    )
        finally:
            self.conn.rollback()  # read-only anyway; never leaves a transaction open

    def close(self) -> None:
        self.conn.close()
