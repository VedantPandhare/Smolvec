"""Download BEIR SciFact and embed it for the Shrink benchmarks (manual, dev only).

    uv sync --group bench
    uv run --group bench python scripts/scifact.py [--yes] [--models bge-small,nomic]

Writes to .smolvec/datasets/scifact/ (gitignored; SciFact is CC BY-NC, never committed):
    corpus.jsonl, queries.jsonl, qrels/test.tsv      the dataset
    <model>/corpus.npy, queries.npy, info.json       float32 unit-length embeddings

nomic-embed-text-v1.5 runs code from its Hugging Face repo (trust_remote_code). The model
revision is pinned to the commit resolved on first run and recorded in info.json.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(".smolvec") / "datasets" / "scifact"
DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MODELS = {
    "bge-small": {
        "name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "trust_remote_code": False,
        "approx_mb": 135,
        "max_seq_length": 512,
        "approx_minutes": 25,
    },
    "nomic": {
        "name": "nomic-ai/nomic-embed-text-v1.5",
        "query_prefix": "search_query: ",
        "doc_prefix": "search_document: ",
        "trust_remote_code": True,
        "approx_mb": 550,
        "max_seq_length": 256,  # owner decision 2026-12-07: ~1 h on a laptop CPU instead of ~2 h
        "approx_minutes": 60,
    },
    # Phase 4 acceptance: e5 hit rate with prefixes > without (owner decision: 256 tokens)
    "e5-small": {
        "name": "intfloat/e5-small-v2",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "trust_remote_code": False,
        "approx_mb": 135,
        "max_seq_length": 256,
        "approx_minutes": 12,
    },
    "e5-small-noprefix": {
        "name": "intfloat/e5-small-v2",
        "query_prefix": "",
        "doc_prefix": "",
        "trust_remote_code": False,
        "approx_mb": 0,
        "max_seq_length": 256,
        "approx_minutes": 12,
    },
}


def _confirm(models: list[str], yes: bool) -> None:
    need_data = not (ROOT / "corpus.jsonl").exists()
    todo = [m for m in models if not (ROOT / m / "corpus.npy").exists()]
    if not need_data and not todo:
        return
    lines = []
    if need_data:
        lines.append("  SciFact dataset (~3 MB) from public.ukp.informatik.tu-darmstadt.de")
    for m in todo:
        spec = MODELS[m]
        extra = " (runs code from its model repo)" if spec["trust_remote_code"] else ""
        lines.append(
            f"  {spec['name']} (~{spec['approx_mb']} MB, unless cached){extra}; embedding "
            f"5,183 documents + 1,109 queries takes ~{spec['approx_minutes']} min on a laptop CPU"
        )
    print("Pre-flight: this will download and run\n" + "\n".join(lines))
    if not yes and input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Cancelled.")


def _download() -> None:
    if (ROOT / "corpus.jsonl").exists():
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            rel = Path(name).relative_to("scifact") if name.startswith("scifact/") else None
            if rel is None or name.endswith("/") or ".." in rel.parts:
                continue
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _embed(model_key: str) -> None:
    out = ROOT / model_key
    if (out / "corpus.npy").exists():
        print(f"{model_key}: cached")
        return
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer

    spec = MODELS[model_key]
    revision = HfApi().model_info(spec["name"]).sha
    model = SentenceTransformer(
        spec["name"],
        revision=revision,
        trust_remote_code=spec["trust_remote_code"],
        device="cpu",
    )
    model.max_seq_length = spec["max_seq_length"]
    corpus = _read_jsonl(ROOT / "corpus.jsonl")
    queries = _read_jsonl(ROOT / "queries.jsonl")
    docs = [spec["doc_prefix"] + (d.get("title", "") + " " + d["text"]).strip() for d in corpus]
    qs = [spec["query_prefix"] + q["text"] for q in queries]
    t0 = time.perf_counter()
    kw = {"batch_size": 32, "normalize_embeddings": True, "convert_to_numpy": True}
    c = model.encode(docs, show_progress_bar=True, **kw).astype(np.float32)
    q = model.encode(qs, show_progress_bar=True, **kw).astype(np.float32)
    seconds = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "corpus.npy", c)
    np.save(out / "queries.npy", q)
    info = {
        "model": spec["name"],
        "revision": revision,
        "query_prefix": spec["query_prefix"],
        "doc_prefix": spec["doc_prefix"],
        "max_seq_length": spec["max_seq_length"],
        "corpus_ids": [d["_id"] for d in corpus],
        "query_ids": [x["_id"] for x in queries],
        "embed_seconds": round(seconds, 1),
    }
    (out / "info.json").write_text(json.dumps(info), encoding="utf-8")
    print(f"{model_key}: {c.shape} corpus, {q.shape} queries in {seconds:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default="bge-small,nomic")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(models) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model(s): {', '.join(sorted(unknown))}")
    _confirm(models, args.yes)
    _download()
    for m in models:
        _embed(m)


if __name__ == "__main__":
    main()
