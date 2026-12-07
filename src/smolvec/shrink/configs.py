"""Config files for the recommended Shrink setting (SPEC §5.4 F1, §5.5 `fixes/`).

Every file is something the user reviews and runs themselves. smolvec never connects to a
database to apply them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from smolvec.shrink.recommend import ShrinkRow

HEADER = "Review before running. smolvec never changes your database."
_QDRANT_DISTANCE = {"cosine": "Cosine", "dot": "Dot", "l2": "Euclid", "l1": "Manhattan"}
_PG_OPS = {
    "cosine": ("<=>", "cosine_ops"),
    "dot": ("<#>", "ip_ops"),
    "l2": ("<->", "l2_ops"),
    "l1": ("<+>", "l1_ops"),
}
_FAISS_METRIC = {
    "cosine": "faiss.METRIC_INNER_PRODUCT",
    "dot": "faiss.METRIC_INNER_PRODUCT",
    "l2": "faiss.METRIC_L2",
    "l1": "faiss.METRIC_L1",
}


@dataclass(frozen=True)
class Target:
    metric: str
    full_dims: int
    renorm: bool  # truncated vectors must be renormalised to unit length
    source_type: str = "files"
    collection: str = "items"  # Qdrant collection / pgvector table / Pinecone index
    vector_name: str = ""  # Qdrant named vector
    vector_field: str = "embedding"  # pgvector column


def _rebuild(row: ShrinkRow, t: Target) -> bool:
    return row.cell.dims < t.full_dims or row.cell.precision == "float16"


def _is_original(row: ShrinkRow, t: Target) -> bool:
    return row.cell.dims == t.full_dims and row.cell.precision == "float32"


# --- Qdrant -----------------------------------------------------------------------------


def _qdrant_quantization(precision: str) -> dict | None:
    if precision == "int8":
        return {"scalar": {"type": "int8", "always_ram": True}}
    if precision == "binary":
        return {"binary": {"always_ram": True}}
    return None


def qdrant_config(row: ShrinkRow, t: Target) -> dict:
    """Request bodies for Qdrant's REST API (PATCH / PUT /collections/{name}, query params)."""
    p, dims = row.cell.precision, row.cell.dims
    quant = _qdrant_quantization(p)
    named = t.vector_name

    def per_vector(body: dict) -> dict:
        return {named: body} if named else body

    out: dict = {
        "smolvec": HEADER,
        "setting": row.to_dict(),
        "collection": t.collection,
        "rebuild_required": _rebuild(row, t),
        "update_collection": None,
        "create_collection": None,
        "search_params": {},
        "notes": [],
    }
    if _is_original(row, t):
        out["notes"].append("Recommended setting is the original: nothing to change.")
        return out
    if _rebuild(row, t):
        params: dict = {"size": dims, "distance": _QDRANT_DISTANCE[t.metric]}
        if p == "float16":
            params["datatype"] = "float16"
        if quant:
            params["quantization_config"] = quant
        out["create_collection"] = {"vectors": per_vector(params)}
        out["notes"].append(
            "Create a new collection with this body (PUT /collections/{new_name}) and re-upload."
        )
        if dims < t.full_dims:
            how = " and renormalise to unit length" if t.renorm else ""
            out["notes"].append(
                f"Upload only the first {dims} numbers of each vector{how}; send queries the "
                "same way. Only meaningful for Matryoshka-trained models."
            )
    else:
        body = (
            {"vectors": {named: {"quantization_config": quant}}}
            if named
            else {"quantization_config": quant}
        )
        out["update_collection"] = body
        out["notes"].append(
            f"PATCH /collections/{t.collection} with `update_collection`. Qdrant builds the "
            "quantized copy in the background; the original vectors are kept."
        )
    if p in ("int8", "binary"):
        out["search_params"] = {
            "quantization": {"rescore": row.oversample > 1, "oversampling": float(row.oversample)}
        }
        out["notes"].append("Send `search_params` as `params` with each query.")
    return out


# --- pgvector ---------------------------------------------------------------------------


def _ident(name: str) -> str:
    return ".".join('"' + part.replace('"', '""') + '"' for part in name.split("."))


def _pg_base(value: str, row: ShrinkRow, t: Target) -> str:
    """`value` truncated to the setting's dims (renormalised when needed), as float32."""
    dims = row.cell.dims
    if dims == t.full_dims:
        return value
    base = f"subvector({value}, 1, {dims})"
    return f"l2_normalize({base})" if t.renorm else base


def _pg_expr(value: str, row: ShrinkRow, t: Target) -> tuple[str, str]:
    """(expression over `value`, type) for the stored form of the setting."""
    dims, p = row.cell.dims, row.cell.precision
    base = _pg_base(value, row, t)
    if p == "binary":
        return f"binary_quantize({base})::bit({dims})", "bit"
    if p in ("float16", "int8"):
        return f"({base})::halfvec({dims})", "halfvec"
    return f"({base})::vector({dims})", "vector"


def pgvector_sql(row: ShrinkRow, t: Target) -> str:
    table, col = _ident(t.collection), _ident(t.vector_field)
    lines = [
        f"-- smolvec: {HEADER}",
        f"-- Setting: {row.cell.dims} dims, {row.cell.precision}, oversample {row.oversample}.",
        "-- Adds an expression index; your table and its data are not changed.",
        "-- On a large, busy table use CREATE INDEX CONCURRENTLY (outside a transaction).",
        "-- Needs pgvector >= 0.7 (halfvec, bit, subvector, binary_quantize).",
    ]
    if _is_original(row, t):
        lines.append("-- Recommended setting is the original: nothing to change.")
        return "\n".join(lines) + "\n"
    if row.cell.precision == "int8":
        lines.append(
            "-- pgvector has no int8 type. This uses halfvec (float16) at the same dims; "
            "check the float16 row of the Shrink table for its overlap."
        )
    op, ops = _PG_OPS[t.metric]
    expr, kind = _pg_expr(col, row, t)
    q_expr, _ = _pg_expr("$1", row, t)
    if kind == "bit":
        op, opclass = "<~>", "bit_hamming_ops"
    else:
        opclass = f"{kind}_{ops}"
    index = f"{t.collection.split('.')[-1]}_{t.vector_field}_smolvec".replace('"', "")
    lines.append(
        f"CREATE INDEX IF NOT EXISTS {_ident(index)} ON {table} USING hnsw (({expr}) {opclass});"
    )
    lines.append("")
    lines.append("-- Search (top 10). Run: EXECUTE smolvec_search('[0.1, 0.2, ...]');")
    if kind == "bit" and row.oversample > 1:
        exact_op = _PG_OPS[t.metric][0]
        inner = f"SELECT * FROM {table} ORDER BY {expr} {op} {q_expr} LIMIT {row.oversample * 10}"
        rescore_expr = f"{_pg_base(col, row, t)} {exact_op} {_pg_base('$1', row, t)}"
        lines.append(
            "PREPARE smolvec_search(vector) AS\n"
            f"SELECT * FROM ({inner}) AS shortlist\nORDER BY {rescore_expr} LIMIT 10;"
        )
    else:
        lines.append(
            "PREPARE smolvec_search(vector) AS\n"
            f"SELECT * FROM {table} ORDER BY {expr} {op} {q_expr} LIMIT 10;"
        )
    return "\n".join(lines) + "\n"


# --- FAISS ------------------------------------------------------------------------------


def faiss_snippet(row: ShrinkRow, t: Target) -> str:
    dims, p, o = row.cell.dims, row.cell.precision, row.oversample
    metric = _FAISS_METRIC[t.metric]
    rescore = p in ("int8", "binary") and o > 1
    if p == "binary":
        build = (
            "    index = faiss.IndexBinaryFlat(DIMS)\n    index.add(np.packbits(x > 0, axis=1))\n"
        )
    elif p == "float32":
        build = f"    index = faiss.IndexFlat(DIMS, {metric})\n    index.add(x)\n"
    elif t.metric == "l1":
        # FAISS's scalar-quantizer index supports only L2 and inner product. Keep the
        # compact codes and decode them into a flat L1 index when searching.
        qt = "QT_fp16" if p == "float16" else "QT_8bit"
        build = (
            "    # FAISS has no compressed L1 index: the codes are stored, decoded to search.\n"
            f"    sq = faiss.ScalarQuantizer(DIMS, faiss.ScalarQuantizer.{qt})\n"
            "    sq.train(x)\n"
            "    index = _DecodedL1(sq, sq.compute_codes(x))\n"
        )
    else:
        qt = "QT_fp16" if p == "float16" else "QT_8bit"
        build = (
            f"    index = faiss.IndexScalarQuantizer(DIMS, faiss.ScalarQuantizer.{qt}, {metric})\n"
            "    index.train(x)\n"
            "    index.add(x)\n"
        )
    keep = "x" if rescore else "None"
    query = "np.packbits(q > 0, axis=1)" if p == "binary" else "q"
    if rescore:
        if t.metric in ("cosine", "dot"):
            score = "np.einsum('qd,qmd->qm', q, cand)"
        elif t.metric == "l2":
            score = "-((cand - q[:, None, :]) ** 2).sum(axis=2)"
        else:
            score = "-np.abs(cand - q[:, None, :]).sum(axis=2)"
        search = (
            f"    _, ids = built['index'].search({query}, k * OVERSAMPLE)\n"
            "    cand = built['vectors'][np.maximum(ids, 0)]\n"
            f"    scores = {score}\n"
            "    scores[ids < 0] = -np.inf\n"
            "    best = np.argsort(-scores, axis=1)[:, :k]\n"
            "    return np.take_along_axis(ids, best, axis=1)\n"
        )
    else:
        search = f"    _, ids = built['index'].search({query}, k)\n    return ids\n"
    helper = ""
    if t.metric == "l1" and p in ("float16", "int8"):
        helper = """

class _DecodedL1:
    def __init__(self, sq, codes):
        self.sq, self.codes = sq, codes

    def search(self, q, k):
        flat = faiss.IndexFlat(DIMS, faiss.METRIC_L1)
        flat.add(self.sq.decode(self.codes))
        return flat.search(q, k)
"""
    return f'''"""FAISS index for the setting smolvec recommended.

{dims} dims, {p}, oversample {o}. {HEADER}
"""

import faiss
import numpy as np

DIMS = {dims}
RENORMALISE = {t.renorm or t.metric == "cosine"}
OVERSAMPLE = {o}{helper}


def prepare(vectors):
    x = np.ascontiguousarray(np.asarray(vectors, dtype="float32")[:, :DIMS])
    if RENORMALISE:
        faiss.normalize_L2(x)
    return x


def build_index(vectors):
    x = prepare(vectors)
{build}    return {{"index": index, "vectors": {keep}}}


def search(built, queries, k=10):
    q = prepare(queries)
{search}'''


# --- Pinecone ---------------------------------------------------------------------------


def pinecone_note(row: ShrinkRow, t: Target) -> str:
    dims = row.cell.dims
    if dims == t.full_dims:
        body = (
            "Pinecone stores vectors as float32; precision is not configurable. Fewer "
            "dimensions did not keep enough of your results, so there is nothing to change."
        )
    else:
        body = (
            f"Pinecone stores vectors as float32; the only saving is fewer dimensions. "
            f"Keeping the first {dims} of {t.full_dims} numbers kept "
            f"{row.tolerant:.1%} of your top-10 results.\n\n"
            "This needs a **new index** with `dimension = "
            f"{dims}` and a re-upload of every vector (first {dims} numbers"
            + (", renormalised to unit length" if t.renorm else "")
            + "). It is only meaningful for Matryoshka-trained embedding models."
        )
    return f"# Pinecone: Shrink recommendation\n\n{HEADER}\n\n{body}\n"


def write_configs(out_dir: Path, row: ShrinkRow, t: Target) -> list[Path]:
    """Write the files that apply to this source. FAISS is always written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {"compression_config.faiss.py": faiss_snippet(row, t)}
    if t.source_type == "qdrant":
        files["compression_config.qdrant.json"] = json.dumps(qdrant_config(row, t), indent=2)
    elif t.source_type == "pgvector":
        files["compression_config.pgvector.sql"] = pgvector_sql(row, t)
    elif t.source_type == "pinecone":
        files = {"compression_config.pinecone.md": pinecone_note(row, t)}
    paths = []
    for name, text in files.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths
