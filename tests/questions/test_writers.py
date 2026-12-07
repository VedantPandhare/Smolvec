import json
from types import SimpleNamespace

import pytest

from smolvec.questions.base import LLMWriter, clean_question, copied_span
from smolvec.questions.cache import CachedWriter
from smolvec.questions.local import LocalWriter, prompt_messages
from smolvec.questions.resolve import plan_writers, write_questions
from smolvec.questions.sentence import SentenceWriter, best_sentence
from smolvec.remote import QuotaExhausted, RemoteCaller, RemoteNotAllowed

TEXT = (
    "Aspirin reduces the risk of heart attack in adults over fifty. It was first made in 1897. "
    "The drug inhibits cyclooxygenase enzymes and lowers prostaglandin production in tissue."
)


def test_copied_span():
    assert (
        copied_span("does it inhibit cyclooxygenase enzymes and lower prostaglandin?", TEXT)
        is False
    )
    copy = "The drug inhibits cyclooxygenase enzymes and lowers prostaglandin production?"
    assert copied_span(copy, TEXT)
    assert not copied_span("aspirin heart attack?", TEXT)  # shorter than 8 tokens


def test_clean_question():
    assert clean_question('"Question: What does aspirin do?"\nextra') == "What does aspirin do?"
    assert clean_question("1. Why take aspirin?") == "Why take aspirin?"
    assert clean_question("  \n ok") is None


def test_sentence_writer_picks_informative_sentence():
    assert best_sentence(TEXT).startswith("The drug inhibits")
    w = SentenceWriter()
    assert w.label == "optimistic lower bound"
    assert w.write(["", "One. Two words here please."]) == [None, "Two words here please."]


class Scripted(LLMWriter):
    name, model = "scripted", "m"

    def __init__(self, first, second):
        super().__init__()
        self.first, self.second, self.calls = first, second, []

    def generate(self, texts, sample):
        self.calls.append((list(texts), sample))
        return [self.second if sample else self.first for _ in texts]


def test_llm_rejects_copies_and_retries_once():
    copy = "The drug inhibits cyclooxygenase enzymes and lowers prostaglandin production?"
    w = Scripted(copy, "How does aspirin act on the body?")
    assert w.write([TEXT]) == ["How does aspirin act on the body?"]
    assert [s for _, s in w.calls] == [False, True] and w.rejected == 1 and w.failed == 0
    w2 = Scripted(copy, copy)
    assert w2.write([TEXT]) == [None] and w2.failed == 1


def test_local_writer_uses_generator_and_prompt():
    seen = []

    def gen(texts, sample):
        seen.append(sample)
        return ["What lowers heart attack risk?"] * len(texts)

    w = LocalWriter("tiny/model", gen)
    assert w.write([TEXT]) == ["What lowers heart attack risk?"] and seen == [False]
    msgs = prompt_messages("abc")
    assert "without reusing distinctive phrases" in msgs[0]["content"]
    assert msgs[1]["content"].endswith("abc")


def test_cache_hit_miss_and_persist(tmp_path):
    w = Scripted("What is aspirin for?", "x")
    c = CachedWriter(w, tmp_path / "q.jsonl")
    assert c.write([TEXT, TEXT, "Other text about kidneys and blood."])[0] == "What is aspirin for?"
    assert len(w.calls) == 1 and len(w.calls[0][0]) == 2  # duplicates asked once
    c.write([TEXT])
    assert len(w.calls) == 1 and c.hits >= 1
    fresh = Scripted("never", "never")
    c2 = CachedWriter(fresh, tmp_path / "q.jsonl")  # a new run reads the file
    assert c2.write([TEXT]) == ["What is aspirin for?"] and fresh.calls == []
    lines = (tmp_path / "q.jsonl").read_text(encoding="utf-8").splitlines()
    assert all("aspirin" not in json.loads(x)["k"] for x in lines)  # key is a hash, not text


def test_plan_writers():
    p = plan_writers("auto", allow_remote=False, local_installed=True, gemini_ready=True)
    assert [c.split(":")[0] for c in p.chain] == ["local", "sentence"]
    p = plan_writers("auto", allow_remote=True, local_installed=True, gemini_ready=True)
    assert [c.split(":")[0] for c in p.chain] == ["local", "gemini", "sentence"]
    p = plan_writers(
        "auto", allow_remote=True, local_installed=True, gemini_ready=True, local_minutes=90
    )
    assert [c.split(":")[0] for c in p.chain] == ["gemini", "local", "sentence"]
    assert "~90 min" in p.notes[0]
    p = plan_writers("auto", allow_remote=False, local_installed=False, gemini_ready=False)
    assert p.chain == ["sentence"] and "optimistic lower bound" in p.notes[0]
    with pytest.raises(RemoteNotAllowed):
        plan_writers(
            "gemini:gemini-2.5-flash", allow_remote=False, local_installed=False, gemini_ready=True
        )
    assert plan_writers(
        "sentence", allow_remote=True, local_installed=True, gemini_ready=True
    ).chain == ["sentence"]


def test_fallback_when_local_fails_to_load():
    def factory(spec):
        if spec.startswith("local"):
            raise OSError("model files missing")
        return SentenceWriter()

    plan = plan_writers("auto", allow_remote=False, local_installed=True, gemini_ready=False)
    qs = write_questions(plan, [TEXT], factory)
    assert qs.writers == ["sentence"] and qs.label == "optimistic lower bound"
    assert "could not start" in qs.notes[0]


class QuotaAfter(LLMWriter):
    name, model, remote = "gemini", "g", True

    def __init__(self, n):
        super().__init__()
        self.n = n

    def generate(self, texts, sample):
        if self.n <= 0:
            raise QuotaExhausted("Gemini daily quota is used up")
        self.n -= len(texts)
        return ["What is described here, roughly?"] * len(texts)


def test_quota_exhausted_hands_rest_to_next_writer(tmp_path):
    texts = [f"Chunk number {i}. Some content words about topic {i}." for i in range(40)]
    plan = plan_writers("gemini:g", allow_remote=True, local_installed=False, gemini_ready=True)
    gem = QuotaAfter(16)
    qs = write_questions(
        plan,
        texts,
        lambda s: gem if s.startswith("gemini") else SentenceWriter(),
        cache_dir=tmp_path,
    )
    assert qs.by_writer == {"gemini": 16, "sentence": 24}
    assert any("daily quota" in n for n in qs.notes)
    assert qs.label == "optimistic lower bound" and 0.39 < qs.llm_share < 0.41


class FakeGenModels:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def generate_content(self, model, contents, config):
        self.requests.append((model, contents, config.temperature))
        return SimpleNamespace(text=self.replies.pop(0))


def test_gemini_writer_batches_and_parses_json():
    pytest.importorskip("google.genai")
    from smolvec.questions.gemini import GeminiWriter

    replies = [json.dumps(["Q one here?", "Q two here?"]), "not json", json.dumps(["Q three?"])]
    models = FakeGenModels(replies)
    w = GeminiWriter(
        "gemini-x",
        client=SimpleNamespace(models=models),
        caller=RemoteCaller("Gemini", 1000),
        per_request=2,
    )
    out = w.write(["text a about apples", "text b about pears", "text c about plums"])
    assert out == ["Q one here?", "Q two here?", "Q three?"]
    assert "Text 1:" in models.requests[0][1] and "Text 2:" in models.requests[0][1]
    assert models.requests[0][2] == 0.0


def test_budget_chunks():
    from smolvec.questions.local import budget_chunks

    # 5 s/question -> 15 min fits ~163 -> floor at 200
    assert budget_chunks("Qwen/Qwen2.5-0.5B-Instruct", 500, 15, 200) == 200
    assert budget_chunks("Qwen/Qwen2.5-0.5B-Instruct", 500, 60, 200) == min(500, int(3600 / 5.5))
    assert budget_chunks("Qwen/Qwen2.5-0.5B-Instruct", 120, 15, 200) == 120  # small index
    assert budget_chunks("unknown/model", 500, 15, 200) == 200
