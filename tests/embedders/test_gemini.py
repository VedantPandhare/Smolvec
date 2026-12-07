from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("google.genai")

from smolvec.embedders.gemini import BATCH, load_gemini  # noqa: E402


class FakeModels:
    def __init__(self, dim=8):
        self.dim, self.requests = dim, []

    def embed_content(self, model, contents, config):
        self.requests.append(
            (model, list(contents), config.task_type, config.output_dimensionality)
        )
        rows = [np.random.default_rng(len(t)).standard_normal(self.dim) for t in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=list(r)) for r in rows])


def _emb(tmp_path=None, **kw):
    models = FakeModels()
    client = SimpleNamespace(models=models)
    emb = load_gemini("gemini-embedding-001", client=client, rpm=1000, cache_dir=tmp_path, **kw)
    return emb, models


def test_task_types_and_dims():
    emb, m = _emb(output_dimensionality=768)
    emb.embed_queries(["q"])
    emb.embed_documents(["d"])
    assert [(r[2], r[3]) for r in m.requests] == [
        ("RETRIEVAL_QUERY", 768),
        ("RETRIEVAL_DOCUMENT", 768),
    ]
    assert m.requests[0][1] == ["q"]  # no text prefix for Gemini


def test_batching_and_cache(tmp_path):
    emb, m = _emb(tmp_path)
    texts = [f"text {i}" for i in range(BATCH + 30)]
    out = emb.embed_documents(texts)
    assert out.shape == (BATCH + 30, 8) and out.dtype == np.float32
    assert [len(r[1]) for r in m.requests] == [BATCH, 30]
    emb.embed_documents(texts[:5])
    assert len(m.requests) == 2  # cached
    again, m2 = _emb(tmp_path)  # cache survives a new run
    np.testing.assert_array_equal(again.embed_documents(texts[:3]), out[:3])
    assert m2.requests == []
    assert emb.remote and emb.name == "gemini:gemini-embedding-001"


def test_needs_key_without_fake_client(monkeypatch):
    from smolvec.errors import ConfigError

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_gemini("gemini-embedding-001")
