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
    embedder_verify_cosine: float = Field(0.99, gt=0, le=1)  # verification gate


class EmbedderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # auto: st:<model> when the snapshot records its embedding model, else none
    kind: str = "auto"  # auto | st:<model> | gemini:<model> | none
    preset: str = "auto"  # auto | e5 | bge | nomic | gemini | none
    query_prefix: str = ""
    document_prefix: str = ""
    document_template: str = "{text}"
    output_dimensionality: int = Field(0, ge=0)  # Gemini only; must match the index
    verify: bool = True
    trust_remote_code: bool = False  # some models (e.g. nomic) run code from their repo
    requests_per_minute: float = Field(10, gt=0)  # remote embedders


class QuestionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "auto"  # auto | local:<model> | gemini:<model> | sentence
    allow_remote: bool = False
    requests_per_minute: float = Field(10, gt=0)  # remote writers
    max_local_minutes: float = Field(30, gt=0)  # slower: prefer Gemini if remote is allowed
    # local LLM writer: sample as many chunks as fit in this budget, but at least min_chunks
    local_budget_minutes: float = Field(15, gt=0)
    local_min_chunks: int = Field(200, gt=0)


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_hit_drop: float = Field(0.02, ge=0, le=1)  # own-question hit rate, if measured
    min_overlap: float = Field(0.90, ge=0, le=1)  # mean top-10 overlap of shared chunks
    max_new_hubs: int = Field(10, ge=0)
    max_new_duplicates: float = Field(0.01, ge=0, le=1)  # duplicate-rate increase
    max_new_broken: int = Field(0, ge=0)


class PineconeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_read_units: int = Field(200_000, gt=0)  # hard cap per snapshot


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")  # later phases add sections

    source: SourceConfig = SourceConfig()
    sample: SampleConfig = SampleConfig()
    pinecone: PineconeConfig = PineconeConfig()
    thresholds: ThresholdsConfig = ThresholdsConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    questions: QuestionsConfig = QuestionsConfig()
    gate: GateConfig = GateConfig()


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
reachability_chunks = 500       # own-question test sample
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
embedder_verify_cosine = 0.99   # re-embedded chunks must match the stored vectors this well

[embedder]                      # the model that built the index, used the same way
kind = "auto"                   # auto | none | st:BAAI/bge-small-en-v1.5 | gemini:<model>
preset = "auto"                 # auto | e5 | bge | nomic | gemini | none
query_prefix = ""               # overrides the preset
document_prefix = ""
document_template = "{text}"    # e.g. "{title}\\n{text}" if your pipeline embedded titles
output_dimensionality = 0       # Gemini only; must match the index

[gate]                          # smolvec diff --gate: exit 1 when a limit is crossed
max_hit_drop = 0.02             # own-question hit rate may drop 2 points (if measured)
min_overlap = 0.90              # mean top-10 overlap of chunks in both snapshots
max_new_hubs = 10
max_new_duplicates = 0.01       # duplicate-rate increase
max_new_broken = 0

[questions]                     # who writes each chunk's "own question"
kind = "auto"                   # auto | local:<model> | gemini:<model> | sentence
allow_remote = false            # Gemini needs this (or --allow-remote); key: GEMINI_API_KEY env
requests_per_minute = 10        # remote rate limit (free tiers are low)
local_budget_minutes = 15       # local LLM: as many chunks as fit in 15 min on this machine,
local_min_chunks = 200          # but at least 200 (a CPU laptop writes ~1 question per 5 s)
"""
