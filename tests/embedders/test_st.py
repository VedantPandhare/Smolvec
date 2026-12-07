import json
from pathlib import Path

import numpy as np
import pytest

from smolvec.embedders.st import load_st
from smolvec.embedders.verify import verify_embedder


class FakeST:
    """Hashes each text to a vector; records what it was asked to encode."""

    def __init__(self, dim=16, prompts=None):
        self.dim, self.prompts, self.seen = dim, prompts or {}, []

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, **kw):
        self.seen.extend(texts)
        assert kw["normalize_embeddings"] is False
        return np.stack([np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(self.dim)
                         for t in texts])


def test_st_applies_preset_prefixes():
    fake = FakeST()
    emb = load_st("intfloat/e5-small-v2", model=fake)
    assert emb.name == "st:intfloat/e5-small-v2" and emb.dim == 16
    q = emb.embed_queries(["a"])
    emb.embed_documents(["b"])
    assert fake.seen == ["query: a", "passage: b"]
    assert q.dtype == np.float32 and q.shape == (1, 16)
    assert emb.embed_documents([]).shape == (0, 16)


def test_st_uses_model_prompts_for_unknown_models():
    fake = FakeST(prompts={"query": "Q: ", "document": "D: "})
    emb = load_st("me/custom", model=fake)
    emb.embed_queries(["a"])
    assert fake.seen == ["Q: a"] and emb.prefixes.source == "model prompts"


def test_missing_extra_is_a_config_error(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_st(name, *a, **kw):
        if name.startswith("sentence_transformers"):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_st)
    from smolvec.errors import ConfigError

    with pytest.raises(ConfigError, match=r"smolvec\[st\]"):
        load_st("BAAI/bge-small-en-v1.5")


# --- real models on SciFact (manual; needs scripts/scifact.py output and the bench group) ---

SCIFACT = Path(".smolvec/datasets/scifact")


def _scifact(model_key):
    if not (SCIFACT / model_key / "corpus.npy").exists():
        pytest.skip("SciFact cache missing: run scripts/scifact.py")
    pytest.importorskip("sentence_transformers")
    vectors = np.load(SCIFACT / model_key / "corpus.npy", mmap_mode="r")
    info = json.loads((SCIFACT / model_key / "info.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (SCIFACT / "corpus.jsonl").open(encoding="utf-8")]
    return vectors, info, rows


def _load(info, **kw):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(info["model"], revision=info["revision"], device="cpu")
    model.max_seq_length = info["max_seq_length"]
    return load_st(info["model"], model=model, **kw)


def test_real_bge_passes_and_catches_mistakes():
    vectors, info, rows = _scifact("bge-small")
    ids = [r["_id"] for r in rows]
    full = [(r.get("title", "") + " " + r["text"]).strip() for r in rows]
    bge = _load(info)
    ok = verify_embedder(bge, ids, vectors, full)
    assert ok.status == "passed", ok.causes
    # template mismatch: the index embedded "title text"; we only have the text + metadata
    meta = [{"title": r.get("title", "")} for r in rows]
    bad = verify_embedder(bge, ids, vectors, [r["text"] for r in rows], meta)
    assert bad.status == "failed", bad.causes
    assert bad.suggested_template in ("{title}
{text}", "{title} {text}")


def test_real_wrong_model_fails():
    vectors, _, rows = _scifact("bge-small")
    _, e5_info, _ = _scifact("e5-small")
    ids = [r["_id"] for r in rows]
    full = [(r.get("title", "") + " " + r["text"]).strip() for r in rows]
    v = verify_embedder(_load(e5_info), ids, vectors, full)
    assert v.status == "failed" and any("wrong model" in c for c in v.causes)
