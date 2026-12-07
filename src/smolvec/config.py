"""`smolvec.toml` loading and validation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from smolvec.errors import ConfigError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

SourceType = Literal["files", "chroma", "qdrant", "pgvector", "pinecone"]
Mode = Literal["auto", "full", "within"]


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: SourceType = "files"
    url: str = ""  # server URL (Chroma, Qdrant). Secrets come from env vars, never here.
    path: str = ""  # local DB folder (Chroma, Qdrant local mode)
    collection: str = ""  # collection / table (pgvector) / index name (Pinecone)
    vector_name: str = ""  # Qdrant named vectors
    vector_field: str = "embedding"  # pgvector: vector column
    namespace: str = ""  # Pinecone namespace ("" = default)
    metric: str = ""  # auto-detected; required for type = "files"
    text_field: str = "text"
    id_field: str = ""  # payload/column holding the chunk id; default: the DB's own id
    source_id_field: str = "source"
    content_hash_field: str = ""
    vectors: str = ""  # files: path to a .npy of shape [N, D]
    records: str = ""  # files: optional .parquet or .jsonl, one row per vector


class SampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Mode = "auto"
    queries: int = Field(5000, gt=0)
    shrink_queries: int = Field(1000, gt=0)
    reachability_chunks: int = Field(500, gt=0)
    chunks: int = Field(200_000, gt=0)  # within mode only
    max_block_mb: int = Field(256, gt=0)


class ThresholdsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duplicate_cosine: float = Field(0.98, gt=0, le=1)
    hub_p_value: float = Field(1e-4, gt=0, lt=1)
    hub_min_count: int = Field(5, gt=0)
    hub_ratio: float = Field(10.0, gt=1)  # times the average k-occurrence
    target_overlap: float = Field(0.95, gt=0, le=1)  # Shrink: results to keep
    overlap_tolerance: float = Field(1e-3, ge=0, lt=1)  # Shrink: near-ties count as kept


class PineconeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_read_units: int = Field(200_000, gt=0)  # hard cap per snapshot


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")  # later phases add sections

    source: SourceConfig = SourceConfig()
    sample: SampleConfig = SampleConfig()
    pinecone: PineconeConfig = PineconeConfig()
    thresholds: ThresholdsConfig = ThresholdsConfig()


def load_config(path: Path | None) -> Config:
    """Read and validate a config file. No file means all defaults."""
    if path is None or not path.exists():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return Config.model_validate(data)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e


TEMPLATE = """\
# smolvec configuration. Secrets never go here: they come from env vars
# (QDRANT_API_KEY, PINECONE_API_KEY, DATABASE_URL, GEMINI_API_KEY).

[source]
type = "chroma"                 # files | chroma | qdrant | pgvector | pinecone
path = "./chroma"               # local DB folder (Chroma / Qdrant local mode)
url = ""                        # or a server URL, e.g. http://localhost:6333
collection = "docs"             # collection, pgvector table, or Pinecone index name
vector_name = ""                # Qdrant named vectors
vector_field = "embedding"      # pgvector vector column (connection string: DATABASE_URL env)
namespace = ""                  # Pinecone namespace (key: PINECONE_API_KEY env)
metric = ""                     # auto-detected; required for type = "files": cosine | dot | l2 | l1
text_field = "text"             # where chunk text lives, if stored
id_field = ""                   # payload field with your chunk id (default: the DB's own id)
source_id_field = "source"      # for staleness checks
content_hash_field = ""
vectors = ""                    # files: path to vectors.npy
records = ""                    # files: optional .parquet / .jsonl with id, text, metadata

[sample]
mode = "auto"                   # auto | full | within
queries = 5000
chunks = 200000                 # within mode only

[pinecone]
max_read_units = 200000         # hard cap per snapshot (Starter plan: 1M read units/month)

[thresholds]
duplicate_cosine = 0.98
hub_p_value = 1e-4
hub_min_count = 5
hub_ratio = 10                  # a hub appears in >= 10x the average number of result lists
target_overlap = 0.95           # Shrink recommends the cheapest setting keeping 95% of top-10
overlap_tolerance = 0.001        # results within this score of the 10th count as kept
"""
