import numpy as np

from smolvec.embedders.verify import FAILED, UNVERIFIED, verify_embedder
from tests.fixtures.stub_models import StubEmbedder
from tests.fixtures.synthetic import make_index


def _index():
    return make_index(n=300, plant=False)


def test_correct_embedder_passes():
    idx = _index()
    v = verify_embedder(StubEmbedder(idx), idx.ids, idx.vectors, idx.texts)
    assert v.status == "passed" and v.usable and v.label is None
    assert v.checked == 20 and v.median_cosine > 0.999


def test_wrong_model_fails_with_causes():
    idx = _index()
    v = verify_embedder(StubEmbedder(idx, rotate=True), idx.ids, idx.vectors, idx.texts)
    assert v.status == "failed" and not v.usable and v.label == FAILED
    assert any("wrong model" in c for c in v.causes)


def test_wrong_dimension():
    idx = _index()
    v = verify_embedder(StubEmbedder(idx, dim=128), idx.ids, idx.vectors, idx.texts)
    assert v.status == "failed" and "wrong dimension" in v.causes[0]


def test_template_mismatch_suggests_template():
    idx = _index()
    emb = StubEmbedder(idx)
    titles = [f"Doc {i}" for i in range(len(idx.ids))]
    # the pipeline embedded "title\ntext"
    emb.docs = {f"{t}\n{x}": v for t, x, v in zip(titles, idx.texts, idx.vectors, strict=True)}
    meta = [{"title": t} for t in titles]
    v = verify_embedder(emb, idx.ids, idx.vectors, idx.texts, meta)
    assert v.status == "failed"
    assert v.suggested_template == "{title}\n{text}"
    assert "template mismatch" in v.causes[0]
    ok = verify_embedder(emb, idx.ids, idx.vectors, idx.texts, meta, template="{title}\n{text}")
    assert ok.status == "passed"


def test_trust_and_no_text():
    idx = _index()
    t = verify_embedder(StubEmbedder(idx, rotate=True), idx.ids, idx.vectors, idx.texts, trust=True)
    assert t.status == "trusted" and t.usable and t.label == UNVERIFIED
    u = verify_embedder(StubEmbedder(idx), idx.ids, idx.vectors, None)
    assert u.status == "unverified" and u.usable and u.label == UNVERIFIED


def test_quantized_store_hint():
    idx = _index()
    q = np.sign(idx.vectors).astype(np.float32)  # binary codes stored as floats
    v = verify_embedder(StubEmbedder(idx), idx.ids, q, idx.texts)
    assert v.status == "failed" and "quantized" in v.causes[0]


def test_sample_is_deterministic_and_skips_invalid():
    idx = _index()
    vec = idx.vectors.copy()
    valid = np.ones(len(vec), bool)
    valid[:150] = False
    vec[:150] = np.nan
    emb = StubEmbedder(idx)
    a = verify_embedder(emb, idx.ids, vec, idx.texts, valid=valid)
    b = verify_embedder(emb, idx.ids, vec, idx.texts, valid=valid)
    assert a.status == "passed" and a.median_cosine == b.median_cosine
