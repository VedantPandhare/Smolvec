import numpy as np
import pytest

from smolvec.embedders.base import EmbedderSettings, fill_template, template_fields
from smolvec.embedders.presets import BGE_QUERY, preset_for_model, resolve_prefixes
from tests.fixtures.stub_models import StubEmbedder, StubWriter
from tests.fixtures.synthetic import make_index


@pytest.mark.parametrize(
    ("model", "preset"),
    [
        ("intfloat/e5-small-v2", "e5"),
        ("intfloat/multilingual-e5-large", "e5"),
        ("BAAI/bge-small-en-v1.5", "bge"),
        ("nomic-ai/nomic-embed-text-v1.5", "nomic"),
        ("gemini-embedding-001", "gemini"),
        ("intfloat/e5-mistral-7b-instruct", None),
        ("BAAI/bge-m3", None),
        ("sentence-transformers/all-MiniLM-L6-v2", None),
    ],
)
def test_preset_by_model_name(model, preset):
    p = preset_for_model(model)
    assert (p.name if p else None) == preset


def test_resolve_prefixes_order():
    s = resolve_prefixes("BAAI/bge-small-en-v1.5")
    assert (s.query_prefix, s.document_prefix, s.source) == (BGE_QUERY, "", "bge")
    s = resolve_prefixes("intfloat/e5-small-v2", query_prefix="q: ", document_prefix="d: ")
    assert (s.query_prefix, s.document_prefix, s.source) == ("q: ", "d: ", "config")
    s = resolve_prefixes("my/model", preset="nomic")
    assert s.document_prefix == "search_document: "
    s = resolve_prefixes("my/model", model_prompts={"query": "Q: ", "document": "D: "})
    assert (s.query_prefix, s.document_prefix, s.source) == ("Q: ", "D: ", "model prompts")
    s = resolve_prefixes("my/model")
    assert s.source == "none" and "set query_prefix" in s.warning
    g = resolve_prefixes("gemini-embedding-001")
    assert (g.query_task_type, g.document_task_type) == ("RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT")
    with pytest.raises(ValueError, match="unknown preset"):
        resolve_prefixes("x", preset="nope")


def test_template_fills_metadata():
    assert fill_template("{text}", "body") == "body"
    t = "{title}\n{text}"
    assert template_fields(t) == ["title", "text"]
    assert fill_template(t, "body", {"title": "Head"}) == "Head\nbody"
    assert fill_template(t, "body", {}) == "\nbody"
    assert fill_template(t, "body", {"title": None}) == "\nbody"


def test_settings_kind():
    s = EmbedderSettings(kind="st:BAAI/bge-small-en-v1.5")
    assert (s.backend, s.model) == ("st", "BAAI/bge-small-en-v1.5")
    assert EmbedderSettings().backend == "none"


def test_stub_embedder_returns_fixture_vectors():
    index = make_index(n=200, plant=False)
    emb = StubEmbedder(index, document_prefix="passage: ", query_prefix="query: ")
    docs = emb.embed_documents(index.texts[:5])
    assert np.allclose(docs, index.vectors[:5])
    qs = emb.embed_queries(StubWriter().write(index.texts[:5]))
    assert np.allclose(qs, index.questions[:5])
